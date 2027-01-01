from __future__ import annotations

import math

import pytest
import torch

from mean_conc_beta import Beta, LeakyTanh, is_fused_kernel_available, is_mps_kernel_available, leaky_tanh
from mean_conc_beta.kernels import (
    can_use_mps,
    mps_beta_entropy,
    mps_beta_kl,
    mps_beta_log_prob,
    mps_beta_mean,
    mps_beta_mode,
    mps_beta_rsample,
    mps_beta_sample,
    mps_beta_variance,
    mps_leaky_tanh,
    mps_out_of_bounds_loss,
    mps_params_to_ab,
    mps_params_to_mean,
    mps_params_to_transformed,
    mps_to_concentrations,
)
from mean_conc_beta.kernels.common import dummy_buf

pytestmark = pytest.mark.skipif(
    not is_mps_kernel_available(),
    reason = 'MPS Metal shader compilation not available'
)

param = pytest.mark.parametrize
DEV = torch.device('mps')

def assert_close_with_grad(
    fn_fused,
    fn_ref,
    inputs,
    *,
    atol = 2e-5,
    rtol = 2e-5
):
    in_f = tuple(t.detach().clone().requires_grad_(True) for t in inputs)
    in_r = tuple(t.detach().clone().requires_grad_(True) for t in inputs)

    out_f = fn_fused(*in_f)
    out_r = fn_ref(*in_r)

    if not isinstance(out_f, tuple):
        out_f, out_r = (out_f,), (out_r,)

    grad_outs = []
    for yf, yr in zip(out_f, out_r):
        assert yf.shape == yr.shape and yf.dtype == yr.dtype
        assert torch.isfinite(yf).all()
        assert torch.allclose(yf, yr, atol = atol, rtol = rtol), f'fwd max err: {(yf - yr).abs().max().item()}'
        grad_outs.append(torch.randn_like(yf))

    torch.autograd.backward(out_f, grad_outs)
    torch.autograd.backward(out_r, grad_outs)

    for xf, xr in zip(in_f, in_r):
        if xr.grad is None:
            assert xf.grad is None or torch.all(xf.grad == 0.)
        else:
            assert xf.grad is not None and torch.isfinite(xf.grad).all()
            assert torch.allclose(xf.grad, xr.grad, atol = atol, rtol = rtol), f'bwd max err: {(xf.grad - xr.grad).abs().max().item()}'

# 1. leaky_tanh

@param('leak', (0.0, 0.01, 0.2, 1.0))
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_mps_leaky_tanh_parity(leak, dtype):
    torch.manual_seed(0)
    x = torch.cat([
        torch.randn(128, 8, device = DEV),
        torch.tensor([[10., -10., 1e4, -1e4, 0., 1e-6, -1e-6, 2.5]], device = DEV)
    ], dim = 0).to(dtype)

    tol = 2e-5 if dtype == torch.float32 else (2e-3 if dtype == torch.float16 else 2e-2)
    assert_close_with_grad(
        lambda t: leaky_tanh(t, leak = leak, use_fused_kernel = True),
        lambda t: leaky_tanh(t, leak = leak, use_fused_kernel = False),
        (x,),
        atol = tol,
        rtol = tol
    )

    lt_f = LeakyTanh(leak = leak, use_fused_kernel = True)
    lt_r = LeakyTanh(leak = leak, use_fused_kernel = False)
    assert_close_with_grad(lt_f, lt_r, (x,), atol = tol, rtol = tol)

# 2. params -> transformed / ab / mean across all modes

@param('pos_fn', ('exp', 'softplus', 'elu'))
@param('squash_fn', ('tanh', 'softsign', 'algebraic', 'leaky_tanh', LeakyTanh(0.2)))
@param('param_with_alpha_beta', (False, True))
@param('unimodal', (True, False))
@param('detach_unimodal', (True, False))
@param('bounds', ((-1., 1.), (0., 1.), [(-1., 1.), (0., 1.), (-2., 2.), (-0.5, 1.5)]))
def test_mps_params_transform_parity(pos_fn, squash_fn, param_with_alpha_beta, unimodal, detach_unimodal, bounds):
    if param_with_alpha_beta and squash_fn != 'tanh':
        pytest.skip('squash_fn unused in alpha_beta parameterization')
    if not unimodal and not detach_unimodal:
        pytest.skip('detach_unimodal unused when unimodal=False')

    torch.manual_seed(1)
    kw = dict(
        bounds = bounds,
        pos_fn = pos_fn,
        squash_fn = squash_fn,
        param_with_alpha_beta = param_with_alpha_beta,
        unimodal = unimodal,
        detach_unimodal = detach_unimodal,
        max_unimodal_floor = 25. if unimodal else None
    )
    beta_f = Beta(**kw, use_fused_kernel = True).to(DEV)
    beta_r = Beta(**kw, use_fused_kernel = False).to(DEV)

    params = torch.randn(32, 4, 2, device = DEV) * 2.5

    # to_transformed
    assert_close_with_grad(
        lambda p: tuple(beta_f.to_transformed(p, temperature = 0.7)),
        lambda p: tuple(beta_r.to_transformed(p, temperature = 0.7)),
        (params,),
        atol = 5e-5, rtol = 5e-5
    )

    # forward -> concentrations (ab)
    assert_close_with_grad(
        lambda p: (beta_f(p, temperature = 1.3).base_dist.concentration1, beta_f(p, temperature = 1.3).base_dist.concentration0),
        lambda p: (beta_r(p, temperature = 1.3).base_dist.concentration1, beta_r(p, temperature = 1.3).base_dist.concentration0),
        (params,),
        atol = 5e-5, rtol = 5e-5
    )

    # mean (both regular and temperature = 0)
    assert_close_with_grad(
        lambda p: beta_f.mean(p),
        lambda p: beta_r.mean(p),
        (params,),
        atol = 5e-5, rtol = 5e-5
    )
    assert_close_with_grad(
        lambda p: beta_f(p, temperature = 0.).mean,
        lambda p: beta_r(p, temperature = 0.).mean,
        (params,),
        atol = 5e-5, rtol = 5e-5
    )

@param('apply_unimodal', (False, True))
@param('detach_unimodal', (True, False))
@param('bounds', ((-1., 1.), [(-1., 1.), (0., 1.), (-2., 2.), (-0.5, 1.5)]))
def test_mps_from_transformed_parity(apply_unimodal, detach_unimodal, bounds):
    torch.manual_seed(2)
    beta_f = Beta(bounds = bounds, detach_unimodal = detach_unimodal, use_fused_kernel = True).to(DEV)
    beta_r = Beta(bounds = bounds, detach_unimodal = detach_unimodal, use_fused_kernel = False).to(DEV)

    um = torch.rand(16, 4, device = DEV) * 0.96 + 0.02
    conc = torch.rand(16, 4, device = DEV) * 15. + 0.5

    assert_close_with_grad(
        lambda u, c: (beta_f.from_transformed((u, c), apply_unimodal = apply_unimodal).base_dist.concentration1,
                      beta_f.from_transformed((u, c), apply_unimodal = apply_unimodal).base_dist.concentration0),
        lambda u, c: (beta_r.from_transformed((u, c), apply_unimodal = apply_unimodal).base_dist.concentration1,
                      beta_r.from_transformed((u, c), apply_unimodal = apply_unimodal).base_dist.concentration0),
        (um, conc),
        atol = 5e-5, rtol = 5e-5
    )

# 3. log_prob (with value grads, sample_shape broadcast, bounds clamping, sum_action_dim)

@param('bounds', ((-1., 1.), (-512., 512.), [(-1., 1.), (0., 1.), (-2., 2.), (-0.5, 1.5)]))
@param('sum_action_dim', (False, True))
@param('sample_k', (0, 8, 80))
def test_mps_log_prob_parity(bounds, sum_action_dim, sample_k):
    torch.manual_seed(3)
    beta_f = Beta(bounds = bounds, use_fused_kernel = True).to(DEV)
    beta_r = Beta(bounds = bounds, use_fused_kernel = False).to(DEV)

    params = torch.randn(16, 4, 2, device = DEV)
    with torch.no_grad():
        actions = beta_r(params).sample((sample_k,) if sample_k > 0 else ())
        # also inject boundary & out-of-bounds actions
        if sample_k == 0:
            low, high = beta_r.bounds
            actions[0] = low
            actions[1] = high
            actions[2] = low - 1.5
            actions[3] = high + 1.5

    assert_close_with_grad(
        lambda p, a: beta_f.log_prob(p, a, sum_action_dim = sum_action_dim),
        lambda p, a: beta_r.log_prob(p, a, sum_action_dim = sum_action_dim),
        (params, actions),
        atol = 2e-4, rtol = 2e-4
    )

def test_mps_log_prob_broadcast_and_wide_action_dim():
    torch.manual_seed(31)
    beta_f = Beta(bounds = (-2., 2.), use_fused_kernel = True).to(DEV)
    beta_r = Beta(bounds = (-2., 2.), use_fused_kernel = False).to(DEV)

    # scalar dist with 1d actions (like test_log_prob_at_bounds)
    p0 = torch.randn(2, device = DEV)
    acts0 = torch.tensor([-2., 2., -3., 3., 0.1], device = DEV)
    assert_close_with_grad(
        lambda p, a: beta_f(p).log_prob(a),
        lambda p, a: beta_r(p).log_prob(a),
        (p0, acts0),
        atol = 2e-4, rtol = 2e-4
    )

    # wide action_dim > 64 (exercises parallel unfused sum fallback)
    pw = torch.randn(12, 96, 2, device = DEV)
    aw = torch.rand(12, 96, device = DEV) * 3.6 - 1.8
    assert_close_with_grad(
        lambda p, a: beta_f.log_prob(p, a, sum_action_dim = True),
        lambda p, a: beta_r.log_prob(p, a, sum_action_dim = True),
        (pw, aw),
        atol = 2e-4, rtol = 2e-4
    )

# 4. entropy & kl_uniform (near / exact uniform / far regimes, detach_mean True/False)

@param('detach_mean', (True, False))
@param('sum_action_dim', (False, True))
@param('bounds', ((-1., 1.), (0., 1.), [(-1., 1.), (0., 1.), (-2., 2.), (-0.5, 1.5)]))
@param('param_with_alpha_beta', (False, True))
def test_mps_entropy_and_kl_uniform_parity(detach_mean, sum_action_dim, bounds, param_with_alpha_beta):
    torch.manual_seed(4)
    beta_f = Beta(bounds = bounds, unimodal = False, param_with_alpha_beta = param_with_alpha_beta, detach_entropy_mean = detach_mean, use_fused_kernel = True).to(DEV)
    beta_r = Beta(bounds = bounds, unimodal = False, param_with_alpha_beta = param_with_alpha_beta, detach_entropy_mean = detach_mean, use_fused_kernel = False).to(DEV)

    # mix near-uniform (a,b ~ 1), moderate, and high concentrations
    params = torch.cat([
        torch.randn(12, 4, 2, device = DEV) * 1.5,
        torch.zeros(4, 4, 2, device = DEV),
        torch.tensor([[[0., -3.0], [0.1, -2.5], [3.0, 2.0], [-3.0, 4.0]]], device = DEV).expand(4, 4, 2),
    ], dim = 0)

    assert_close_with_grad(
        lambda p: beta_f.entropy(p, sum_action_dim = sum_action_dim, detach_mean = detach_mean),
        lambda p: beta_r.entropy(p, sum_action_dim = sum_action_dim, detach_mean = detach_mean),
        (params,),
        atol = 1e-4, rtol = 1e-4
    )

    assert_close_with_grad(
        lambda p: beta_f.kl_uniform(p, sum_action_dim = sum_action_dim, detach_mean = detach_mean),
        lambda p: beta_r.kl_uniform(p, sum_action_dim = sum_action_dim, detach_mean = detach_mean),
        (params,),
        atol = 1e-4, rtol = 1e-4
    )

    # kl_uniform must be strictly non-negative, and exact zero at alpha = beta = 1
    kl_u = beta_f.kl_uniform(params, sum_action_dim = False)
    assert (kl_u >= 0.).all()

    ab_uniform = torch.ones(8, 4, 2, device = DEV, requires_grad = True)
    kl_zero = mps_beta_entropy(ab_uniform, include_log_scale = False, negate = True)
    assert torch.all(kl_zero == 0.)
    kl_zero.sum().backward()
    assert torch.all(ab_uniform.grad == 0.)

# 5. kl_divergence (near, exact identity, far, mixed regimes, grads wrt both p and q)

@param('sum_action_dim', (False, True))
@param('bounds', ((-1., 1.), [(-1., 1.), (0., 1.), (-2., 2.), (-0.5, 1.5)]))
def test_mps_kl_divergence_parity(sum_action_dim, bounds):
    torch.manual_seed(5)
    beta_f = Beta(bounds = bounds, unimodal = False, use_fused_kernel = True).to(DEV)
    beta_r = Beta(bounds = bounds, unimodal = False, use_fused_kernel = False).to(DEV)

    # mix identical, near (0.5 <= q/p <= 2), and far pairs
    p_base = torch.randn(16, 4, 2, device = DEV)
    q_near = p_base + torch.randn_like(p_base) * 0.15
    q_far = torch.randn(16, 4, 2, device = DEV) * 2.5

    p = torch.cat([p_base, p_base, p_base], dim = 0)
    q = torch.cat([p_base, q_near, q_far], dim = 0)

    assert_close_with_grad(
        lambda pp, qq: beta_f.kl_divergence(pp, qq, sum_action_dim = sum_action_dim),
        lambda pp, qq: beta_r.kl_divergence(pp, qq, sum_action_dim = sum_action_dim),
        (p, q),
        atol = 1e-4, rtol = 1e-4
    )

    # non-negative everywhere and exact 0 when p == q
    kl_same = beta_f.kl_divergence(p_base, p_base, sum_action_dim = False)
    assert torch.all(kl_same == 0.)
    kl_all = beta_f.kl_divergence(p, q, sum_action_dim = False)
    assert (kl_all >= 0.).all()

# 6. mean, mode, variance (unimodal, J-shape, U-shape, uniform)

@param('bounds', ((-1., 1.), [(-1., 1.), (0., 1.), (-2., 2.), (-0.5, 1.5)]))
def test_mps_stats_parity(bounds):
    torch.manual_seed(6)
    ab = torch.tensor([
        [[3.0, 5.0], [0.4, 2.5], [2.5, 0.4], [0.4, 0.7]],
        [[0.7, 0.4], [1.0, 1.0], [0.5, 0.5], [50.0, 2.0]],
    ], device = DEV)

    beta_f = Beta(bounds = bounds, unimodal = False, use_fused_kernel = True).to(DEV)
    beta_r = Beta(bounds = bounds, unimodal = False, use_fused_kernel = False).to(DEV)

    # test via raw params
    params = torch.randn(16, 4, 2, device = DEV) * 2.0
    for attr in ('mean', 'mode', 'variance'):
        assert_close_with_grad(
            lambda p, a = attr: getattr(beta_f(p), a),
            lambda p, a = attr: getattr(beta_r(p), a),
            (params,),
            atol = 5e-5, rtol = 5e-5
        )

    # direct stat kernels on J/U/uniform edge cases
    low, scale = beta_f.low, beta_f.scale
    ref_a, ref_b = ab[..., 0], ab[..., 1]
    assert torch.allclose(mps_beta_mean(ab, low = low, scale = scale), low + scale * (ref_a / (ref_a + ref_b)), atol = 1e-5)

    a1, b1 = (ref_a - 1.).clamp(min = 0.), (ref_b - 1.).clamp(min = 0.)
    tot = a1 + b1
    boundary = torch.where(ref_a == ref_b, 0.5, (ref_a > ref_b).float())
    ref_mode = low + scale * torch.where(tot > 0., a1 / tot.masked_fill(tot == 0., 1.), boundary)
    assert torch.allclose(mps_beta_mode(ab, low = low, scale = scale), ref_mode, atol = 1e-5)

    s = ref_a + ref_b
    ref_var = (scale ** 2) * (ref_a * ref_b) / (s * s * (s + 1.))
    assert torch.allclose(mps_beta_variance(ab, low = low, scale = scale), ref_var, atol = 1e-5)

# 7. sample & rsample (statistical accuracy, determinism, bounds, implicit gradient verification)

def test_mps_sample_statistics_and_determinism():
    ab_cases = torch.tensor([
        [0.3, 0.4],
        [0.4, 3.0],
        [1.0, 1.0],
        [2.5, 6.0],
        [50.0, 5.0],
        [500.0, 500.0],
    ], device = DEV)
    low, scale = -2.0, 5.0

    # determinism under manual_seed
    torch.mps.manual_seed(42)
    s1 = mps_beta_sample(ab_cases, (16,), low = low, scale = scale)
    torch.mps.manual_seed(42)
    s2 = mps_beta_sample(ab_cases, (16,), low = low, scale = scale)
    assert torch.equal(s1, s2)
    assert s1.shape == (16, 6)
    assert ((s1 >= low) & (s1 <= low + scale)).all()

    # moments match analytic beta mean and variance across all regimes
    torch.mps.manual_seed(0)
    draws = mps_beta_sample(ab_cases, (200_000,), low = low, scale = scale)
    assert torch.isfinite(draws).all()
    assert ((draws >= low) & (draws <= low + scale)).all()

    emp_mean = draws.mean(dim = 0)
    emp_var = draws.var(dim = 0, unbiased = False)
    true_mean = mps_beta_mean(ab_cases, low = low, scale = scale)
    true_var = mps_beta_variance(ab_cases, low = low, scale = scale)

    se_mean = (true_var / 200_000).sqrt()
    assert ((emp_mean - true_mean).abs() < 5. * se_mean + 2e-3).all(), f'mean mismatch: {emp_mean} vs {true_mean}'
    assert torch.allclose(emp_var, true_var, atol = 5e-3, rtol = 3e-2), f'var mismatch: {emp_var} vs {true_var}'

def test_mps_rsample_gradients_match_analytic_expectations():
    # verify pathwise rsample gradients are unbiased against exact dE[X]/d(a,b) and dE[X^2]/d(a,b)
    torch.mps.manual_seed(7)
    ab_vals = torch.tensor([
        [0.4, 0.8],
        [0.7, 3.5],
        [1.0, 1.0],
        [2.5, 4.0],
        [12.0, 3.0],
        [1500.0, 1500.0],  # triggers O(1) asymptotic gaussian branch
    ], device = DEV)

    n_mc = 100_000
    ab = ab_vals.clone().requires_grad_(True)
    samples = mps_beta_rsample(ab, (n_mc,), low = -1.5, scale = 3.0)
    (samples.mean(dim = 0) + samples.square().mean(dim = 0)).sum().backward()
    mc_grad = ab.grad.detach()

    # exact gradient of E[Y] + E[Y^2] = mu + mu^2 + var
    ab_ref = ab_vals.clone().requires_grad_(True)
    mu = mps_beta_mean(ab_ref, low = -1.5, scale = 3.0)
    var = mps_beta_variance(ab_ref, low = -1.5, scale = 3.0)
    (mu + mu.square() + var).sum().backward()
    exact_grad = ab_ref.grad.detach()

    assert torch.isfinite(mc_grad).all()
    assert torch.allclose(mc_grad, exact_grad, atol = 5e-3, rtol = 3e-2), f'rsample grad mismatch:\n{mc_grad}\nvs\n{exact_grad}'

# 8. out_of_bounds_loss

@param('loss_fn', ('mse', 'huber'))
@param('overshoot', (None, 0.1, 2.5))
@param('bounds', ((-1., 1.), [(-1., 1.), (0., 1.), (-2., 2.), (-0.5, 1.5)]))
@param('override_bounds', (None, (-0.5, 0.5)))
@param('sum_action_dim', (False, True))
def test_mps_out_of_bounds_loss_parity(loss_fn, overshoot, bounds, override_bounds, sum_action_dim):
    torch.manual_seed(8)
    beta_f = Beta(bounds = bounds, overshoot = overshoot, use_fused_kernel = True).to(DEV)
    beta_r = Beta(bounds = bounds, overshoot = overshoot, use_fused_kernel = False).to(DEV)

    params = torch.randn(16, 4, 2, device = DEV) * 3.0
    assert_close_with_grad(
        lambda p: beta_f.out_of_bounds_loss(p, bounds = override_bounds, loss_fn = loss_fn, sum_action_dim = sum_action_dim),
        lambda p: beta_r.out_of_bounds_loss(p, bounds = override_bounds, loss_fn = loss_fn, sum_action_dim = sum_action_dim),
        (params,),
        atol = 1e-4, rtol = 1e-4
    )

# 9. edge cases: perturb_mean, upcast_float32, autocast, inference_mode, retain_graph, create_graph, non-contiguous, cross-device

def test_mps_edge_cases_and_contracts():
    torch.manual_seed(9)
    beta_f = Beta(bounds = (-0.4, 0.4), use_fused_kernel = True).to(DEV)
    beta_r = Beta(bounds = (-0.4, 0.4), use_fused_kernel = False).to(DEV)

    # fp16 / bf16 with upcast_float32=True and False
    for dtype in (torch.float16, torch.bfloat16):
        p = torch.randn(8, 4, 2, device = DEV, dtype = dtype, requires_grad = True)
        dist = beta_f(p)
        a = dist.rsample()
        assert a.dtype == dist.mean.dtype == dist.entropy().dtype == torch.float32
        assert dist.log_prob(a.to(dtype)).dtype == torch.float32
        (a.sum() + dist.entropy().sum() + dist.log_prob(a.detach()).sum()).backward()
        assert p.grad.dtype == dtype and torch.isfinite(p.grad).all()

        raw_beta = Beta(bounds = (-0.4, 0.4), upcast_float32 = False, use_fused_kernel = True).to(DEV)
        p_raw = torch.randn(8, 4, 2, device = DEV, dtype = dtype, requires_grad = True)
        d_raw = raw_beta(p_raw)
        assert d_raw.mean.dtype == d_raw.mode.dtype == d_raw.variance.dtype == dtype
        assert d_raw.sample().dtype == dtype
        assert d_raw.entropy().dtype == dtype
        assert d_raw.log_prob(d_raw.sample()).dtype == dtype

    # extreme saturated inputs with wide bounds and tiny eps
    beta_wide = Beta(bounds = (-512., 512.), init_conc = 2., eps = 1e-12, use_fused_kernel = True).to(DEV)
    p_ext = torch.tensor([[1e4, 0.], [-1e4, 0.], [50., -200.], [-50., -200.]], device = DEV, requires_grad = True)
    d_ext = beta_wide(p_ext)
    a_ext = d_ext.sample()
    assert torch.isfinite(a_ext).all()
    assert torch.isfinite(beta_wide.log_prob(d_ext, a_ext)).all()
    assert torch.isfinite(beta_wide.entropy(d_ext)).all()
    (d_ext.mean.sum() + d_ext.log_prob(a_ext).sum()).backward()
    assert torch.isfinite(p_ext.grad).all()

    # inference_mode + cached dummy_buf must not poison autograd
    dummy_buf.cache_clear()
    p_inf = torch.randn(8, 4, 2, device = DEV)
    with torch.inference_mode():
        d_inf = beta_f(p_inf)
        _ = d_inf.log_prob(d_inf.sample())
        _ = d_inf.entropy()
        _ = beta_f.kl_divergence(p_inf, p_inf)
    p_grad = p_inf.clone().requires_grad_(True)
    d_g = beta_f(p_grad)
    (d_g.log_prob(d_g.sample()).sum() + d_g.entropy().sum()).backward()
    assert p_grad.grad is not None and torch.isfinite(p_grad.grad).all()

    # retain_graph=True double backward + once_differentiable guard on create_graph=True
    p_rg = torch.randn(8, 4, 2, device = DEV, requires_grad = True)
    loss_rg = beta_f.entropy(p_rg).sum() + beta_f.log_prob(p_rg, torch.zeros(8, 4, device = DEV)).sum()
    g1 = torch.autograd.grad(loss_rg, p_rg, retain_graph = True)[0]
    g2 = torch.autograd.grad(loss_rg, p_rg)[0]
    assert torch.equal(g1, g2)

    p_cg = torch.randn(8, 4, 2, device = DEV, requires_grad = True)
    loss_cg = beta_f.entropy(p_cg).sum()
    with pytest.raises(RuntimeError):
        g_cg = torch.autograd.grad(loss_cg, p_cg, create_graph = True)[0]
        g_cg.sum().backward()

    # non-contiguous inputs & non-contiguous grad_out
    p_nc = torch.randn(4, 8, 2, device = DEV).transpose(0, 1)
    assert not p_nc.is_contiguous()
    go_nc = torch.randn(4, 8, device = DEV).T
    assert not go_nc.is_contiguous()
    p_nc_f = p_nc.clone().requires_grad_(True)
    p_nc_r = p_nc.clone().requires_grad_(True)
    beta_f(p_nc_f).entropy().backward(go_nc)
    beta_r(p_nc_r).entropy().backward(go_nc)
    assert torch.allclose(p_nc_f.grad, p_nc_r.grad, atol = 1e-4, rtol = 1e-4)

    # autocast safety
    with torch.autocast(device_type = 'mps', dtype = torch.float16):
        p_ac = torch.randn(8, 4, 2, device = DEV, dtype = torch.float16)
        assert beta_f(p_ac).entropy().dtype == torch.float32

    # custom python callable squash_fn and loss_fn gracefully fall back
    beta_custom = Beta(squash_fn = lambda x: x / (1. + x.abs()), use_fused_kernel = True).to(DEV)
    p_c = torch.randn(4, 3, 2, device = DEV, requires_grad = True)
    beta_custom(p_c).entropy().sum().backward()
    assert torch.isfinite(p_c.grad).all()

    # cpu buffers with mps inputs
    beta_cpu = Beta(bounds = [(-1., 1.), (0., 1.), (-2., 2.)], use_fused_kernel = True)
    p_m = torch.randn(4, 3, 2, device = DEV, requires_grad = True)
    d_m = beta_cpu(p_m)
    assert d_m.mean.device.type == 'mps' and d_m.entropy().device.type == 'mps'
    assert not can_use_mps(torch.randn(4))

def test_mps_auto_detect_default_and_disable_toggle(monkeypatch):
    from mean_conc_beta.kernels import mps as mps_mod

    assert is_fused_kernel_available()

    # default use_fused_kernel=None auto-detects optimal backend (MPS on Apple Silicon)
    beta_auto = Beta().to(DEV)
    beta_off = Beta(use_fused_kernel = False).to(DEV)
    beta_off_custom_lt = Beta(squash_fn = LeakyTanh(0.2), use_fused_kernel = False).to(DEV)

    assert beta_auto.use_fused_kernel is True
    assert beta_off.use_fused_kernel is False
    assert LeakyTanh().use_fused_kernel is True
    assert LeakyTanh(use_fused_kernel = False).use_fused_kernel is False

    calls = 0
    orig_launch = mps_mod.launch_1d

    def spy_launch(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_launch(*args, **kwargs)

    monkeypatch.setattr(mps_mod, 'launch_1d', spy_launch)

    p = torch.randn(8, 3, 2, device = DEV, requires_grad = True)
    dist_auto = beta_auto(p)
    a = dist_auto.sample()
    (dist_auto.log_prob(a).sum() + dist_auto.entropy().sum() + leaky_tanh(p[..., 0]).sum()).backward()
    assert calls > 0, 'default use_fused_kernel=None should dispatch MPS kernels automatically'

    calls = 0
    p2 = p.detach().clone().requires_grad_(True)
    dist_off = beta_off(p2)
    a2 = dist_off.sample()
    (dist_off.log_prob(a2).sum() + dist_off.entropy().sum() + leaky_tanh(p2[..., 0], use_fused_kernel = False).sum()).backward()
    assert calls == 0, 'use_fused_kernel=False must bypass MPS kernels completely'

    calls = 0
    p3 = p.detach().clone().requires_grad_(True)
    beta_off_custom_lt.unit_mean(p3).sum().backward()
    assert calls == 0, 'Beta(use_fused_kernel=False) must bypass MPS even with default LeakyTanh instance'

# 10. central finite-difference gradcheck directly on analytic kernel gradients

def test_mps_finite_difference_gradcheck():
    torch.manual_seed(1234)
    eps_fd = 1e-3

    ab = (torch.rand(3, 4, 2, device = DEV) * 4.0 + 1.5)
    ab_q = (torch.rand(3, 4, 2, device = DEV) * 4.0 + 1.5)
    val = torch.rand(3, 4, device = DEV) * 1.6 - 0.8
    params = torch.randn(3, 4, 2, device = DEV) * 0.8
    act = torch.tensor([[-1.3, 0.2, 1.4, -0.9], [2.2, -2.5, 0.0, 1.1], [0.5, -1.6, 1.8, -0.3]], device = DEV)

    cases = [
        ('leaky_tanh_exact', lambda x: mps_leaky_tanh(x, 0.0).sum(), torch.randn(3, 4, device = DEV) * 1.5),
        ('params_to_ab_unimodal', lambda p: mps_params_to_ab(p, squash_mode = 0, detach_unimodal = False).sum(), params),
        ('params_to_ab_softsign', lambda p: mps_params_to_ab(p, squash_mode = 1, detach_unimodal = False).sum(), params),
        ('params_to_ab_algebraic', lambda p: mps_params_to_ab(p, squash_mode = 2, detach_unimodal = False).sum(), params),
        ('params_to_ab_alpha_beta', lambda p: mps_params_to_ab(p, param_with_alpha_beta = True, unimodal = False).sum(), params),
        ('to_concentrations', lambda u: mps_to_concentrations(u, torch.full_like(u, 6.0), unimodal = True, detach_unimodal = False).sum(), torch.rand(3, 4, device = DEV) * 0.6 + 0.2),
        ('log_prob_ab', lambda x: mps_beta_log_prob(x, val, sum_action_dim = True).sum(), ab),
        ('log_prob_val', lambda x: mps_beta_log_prob(ab, x, sum_action_dim = True).sum(), val),
        ('entropy', lambda x: mps_beta_entropy(x, detach_mean = False, sum_action_dim = True).sum(), ab),
        ('kl_p', lambda x: mps_beta_kl(x, ab_q, sum_action_dim = True).sum(), ab),
        ('kl_q', lambda x: mps_beta_kl(ab, x, sum_action_dim = True).sum(), ab_q),
        ('mean', lambda x: mps_beta_mean(x).sum(), ab),
        ('mode', lambda x: mps_beta_mode(x).sum(), ab),
        ('variance', lambda x: mps_beta_variance(x).sum(), ab),
        ('oob_mse', lambda x: mps_out_of_bounds_loss(x, overshoot = 0.2, loss_mode = 0).sum(), act),
        ('oob_huber', lambda x: mps_out_of_bounds_loss(x, overshoot = 0.2, loss_mode = 1).sum(), act),
    ]

    for name, fn, x0 in cases:
        xg = x0.clone().requires_grad_(True)
        fn(xg).backward()
        analytic = xg.grad.reshape(-1)

        flat = x0.reshape(-1)
        fd = torch.zeros_like(flat)
        for i in range(flat.numel()):
            xp = flat.clone(); xp[i] += eps_fd
            xm = flat.clone(); xm[i] -= eps_fd
            fd[i] = (fn(xp.reshape(x0.shape)).item() - fn(xm.reshape(x0.shape)).item()) / (2. * eps_fd)

        assert torch.allclose(analytic, fd, atol = 3e-3, rtol = 2e-2), (
            f'FD mismatch on {name}: max={(analytic - fd).abs().max().item()}'
        )

# 11. directed clamp boundary parity (escaping vs blocked grads on params and from_transformed)

@param('unimodal', (False, True))
@param('sign', (-1., 1.))
def test_mps_directed_clamp_boundary_parity(unimodal, sign):
    beta_f = Beta(unimodal = unimodal, eps = 1e-3, use_fused_kernel = True).to(DEV)
    beta_r = Beta(unimodal = unimodal, eps = 1e-3, use_fused_kernel = False).to(DEV)

    params = torch.tensor([[[15., 0.], [-15., 0.], [0.3, 0.], [15., 3.]]], device = DEV)
    assert_close_with_grad(
        lambda p: sign * beta_f.mean(p),
        lambda p: sign * beta_r.mean(p),
        (params,),
        atol = 5e-5, rtol = 5e-5
    )
    assert_close_with_grad(
        lambda p: tuple(sign * t for t in (beta_f(p).base_dist.concentration1, beta_f(p).base_dist.concentration0)),
        lambda p: tuple(sign * t for t in (beta_r(p).base_dist.concentration1, beta_r(p).base_dist.concentration0)),
        (params,),
        atol = 5e-5, rtol = 5e-5
    )

    um = torch.tensor([-0.2, 0., 1e-6, 0.5, 1. - 1e-6, 1., 1.2], device = DEV)
    conc = torch.full_like(um, 6.)
    assert_close_with_grad(
        lambda u, c: tuple(sign * t for t in (
            beta_f.from_transformed((u, c), apply_unimodal = unimodal).base_dist.concentration1,
            beta_f.from_transformed((u, c), apply_unimodal = unimodal).base_dist.concentration0,
        )),
        lambda u, c: tuple(sign * t for t in (
            beta_r.from_transformed((u, c), apply_unimodal = unimodal).base_dist.concentration1,
            beta_r.from_transformed((u, c), apply_unimodal = unimodal).base_dist.concentration0,
        )),
        (um, conc),
        atol = 5e-5, rtol = 5e-5
    )
