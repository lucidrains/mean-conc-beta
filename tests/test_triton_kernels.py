from __future__ import annotations

import pytest
import torch

from mean_conc_beta import Beta, LeakyTanh, is_fused_kernel_available, is_triton_kernel_available, leaky_tanh
from mean_conc_beta.kernels import (
    can_use_triton,
    triton_beta_entropy,
    triton_beta_kl,
    triton_beta_log_prob,
    triton_beta_mean,
    triton_beta_mode,
    triton_beta_rsample,
    triton_beta_sample,
    triton_beta_variance,
    triton_leaky_tanh,
    triton_out_of_bounds_loss,
    triton_params_to_ab,
    triton_params_to_mean,
    triton_params_to_transformed,
    triton_to_concentrations,
)
from mean_conc_beta.kernels.common import dummy_buf

param = pytest.mark.parametrize

def test_triton_module_safe_without_cuda():
    x = torch.randn(2, 4)
    assert isinstance(is_triton_kernel_available(), bool)
    assert isinstance(is_fused_kernel_available(), bool)
    assert not can_use_triton(x)

    # all public triton callables are importable even without cuda / triton
    for fn in (
        triton_leaky_tanh,
        triton_params_to_transformed,
        triton_params_to_ab,
        triton_params_to_mean,
        triton_to_concentrations,
        triton_beta_log_prob,
        triton_beta_entropy,
        triton_beta_kl,
        triton_beta_mean,
        triton_beta_mode,
        triton_beta_variance,
        triton_beta_sample,
        triton_beta_rsample,
        triton_out_of_bounds_loss,
    ):
        assert callable(fn)

requires_triton = pytest.mark.skipif(
    not is_triton_kernel_available(),
    reason = 'CUDA + Triton not available'
)

def assert_close_with_grad(fn_fused, fn_ref, inputs, *, atol = 2e-5, rtol = 2e-5):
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
        assert torch.allclose(yf, yr, atol = atol, rtol = rtol)
        grad_outs.append(torch.randn_like(yf))

    torch.autograd.backward(out_f, grad_outs)
    torch.autograd.backward(out_r, grad_outs)

    for xf, xr in zip(in_f, in_r):
        if xr.grad is None:
            assert xf.grad is None or torch.all(xf.grad == 0.)
        else:
            assert xf.grad is not None and torch.isfinite(xf.grad).all()
            assert torch.allclose(xf.grad, xr.grad, atol = atol, rtol = rtol)

@requires_triton
@param('leak', (0.0, 0.01, 0.2, 1.0))
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
def test_triton_leaky_tanh_parity(leak, dtype):
    dev = torch.device('cuda')
    torch.manual_seed(0)
    x = torch.cat([
        torch.randn(128, 8, device = dev),
        torch.tensor([[10., -10., 1e4, -1e4, 0., 1e-6, -1e-6, 2.5]], device = dev)
    ], dim = 0).to(dtype)

    tol = 2e-5 if dtype == torch.float32 else (2e-3 if dtype == torch.float16 else 2e-2)
    assert_close_with_grad(
        lambda t: leaky_tanh(t, leak = leak, use_fused_kernel = True),
        lambda t: leaky_tanh(t, leak = leak, use_fused_kernel = False),
        (x,), atol = tol, rtol = tol
    )

@requires_triton
@param('pos_fn', ('exp', 'softplus', 'elu'))
@param('squash_fn', ('tanh', 'softsign', 'algebraic', 'leaky_tanh', LeakyTanh(0.2)))
@param('param_with_alpha_beta', (False, True))
@param('unimodal', (True, False))
@param('detach_unimodal', (True, False))
@param('bounds', ((-1., 1.), [(-1., 1.), (0., 1.), (-2., 2.), (-0.5, 1.5)]))
def test_triton_params_transform_parity(pos_fn, squash_fn, param_with_alpha_beta, unimodal, detach_unimodal, bounds):
    if param_with_alpha_beta and squash_fn != 'tanh':
        pytest.skip('squash_fn unused in alpha_beta parameterization')
    if not unimodal and not detach_unimodal:
        pytest.skip('detach_unimodal unused when unimodal=False')

    dev = torch.device('cuda')
    torch.manual_seed(1)
    kw = dict(
        bounds = bounds, pos_fn = pos_fn, squash_fn = squash_fn,
        param_with_alpha_beta = param_with_alpha_beta,
        unimodal = unimodal, detach_unimodal = detach_unimodal
    )
    beta_f = Beta(**kw, use_fused_kernel = True).to(dev)
    beta_r = Beta(**kw, use_fused_kernel = False).to(dev)
    params = torch.randn(32, 4, 2, device = dev) * 2.5

    assert_close_with_grad(
        lambda p: tuple(beta_f.to_transformed(p, temperature = 0.7)),
        lambda p: tuple(beta_r.to_transformed(p, temperature = 0.7)),
        (params,), atol = 5e-5, rtol = 5e-5
    )
    assert_close_with_grad(
        lambda p: (beta_f(p).base_dist.concentration1, beta_f(p).base_dist.concentration0),
        lambda p: (beta_r(p).base_dist.concentration1, beta_r(p).base_dist.concentration0),
        (params,), atol = 5e-5, rtol = 5e-5
    )
    assert_close_with_grad(beta_f.mean, beta_r.mean, (params,), atol = 5e-5, rtol = 5e-5)

@requires_triton
@param('bounds', ((-1., 1.), [(-1., 1.), (0., 1.), (-2., 2.), (-0.5, 1.5)]))
@param('sum_action_dim', (False, True))
@param('sample_k', (0, 8, 80))
def test_triton_log_prob_entropy_kl_parity(bounds, sum_action_dim, sample_k):
    dev = torch.device('cuda')
    torch.manual_seed(2)
    beta_f = Beta(bounds = bounds, unimodal = False, use_fused_kernel = True).to(dev)
    beta_r = Beta(bounds = bounds, unimodal = False, use_fused_kernel = False).to(dev)

    p = torch.randn(24, 4, 2, device = dev)
    q = torch.randn(24, 4, 2, device = dev)
    with torch.no_grad():
        acts = beta_r(p).sample((sample_k,) if sample_k > 0 else ())

    assert_close_with_grad(
        lambda pp, a: beta_f.log_prob(pp, a, sum_action_dim = sum_action_dim),
        lambda pp, a: beta_r.log_prob(pp, a, sum_action_dim = sum_action_dim),
        (p, acts), atol = 2e-4, rtol = 2e-4
    )

    if sample_k == 0:
        for detach_mean in (True, False):
            assert_close_with_grad(
                lambda pp, dm = detach_mean: beta_f.entropy(pp, sum_action_dim = sum_action_dim, detach_mean = dm),
                lambda pp, dm = detach_mean: beta_r.entropy(pp, sum_action_dim = sum_action_dim, detach_mean = dm),
                (p,), atol = 1e-4, rtol = 1e-4
            )
            assert_close_with_grad(
                lambda pp, dm = detach_mean: beta_f.kl_uniform(pp, sum_action_dim = sum_action_dim, detach_mean = dm),
                lambda pp, dm = detach_mean: beta_r.kl_uniform(pp, sum_action_dim = sum_action_dim, detach_mean = dm),
                (p,), atol = 1e-4, rtol = 1e-4
            )
        assert_close_with_grad(
            lambda pp, qq: beta_f.kl_divergence(pp, qq, sum_action_dim = sum_action_dim),
            lambda pp, qq: beta_r.kl_divergence(pp, qq, sum_action_dim = sum_action_dim),
            (p, q), atol = 1e-4, rtol = 1e-4
        )

@requires_triton
def test_triton_sample_rsample_stats_oob_and_inference_mode():
    dev = torch.device('cuda')
    dummy_buf.cache_clear()
    torch.cuda.manual_seed(0)

    ab = torch.tensor([[0.4, 0.8], [1.0, 1.0], [2.5, 4.0], [1500.0, 1500.0]], device = dev)
    draws = triton_beta_sample(ab, (100_000,), low = -1.5, scale = 3.0)
    assert ((draws >= -1.5) & (draws <= 1.5)).all()
    assert torch.allclose(draws.mean(dim = 0), triton_beta_mean(ab, low = -1.5, scale = 3.0), atol = 1e-2)
    assert torch.allclose(draws.var(dim = 0, unbiased = False), triton_beta_variance(ab, low = -1.5, scale = 3.0), atol = 1e-2, rtol = 5e-2)

    ab_g = ab.clone().requires_grad_(True)
    s = triton_beta_rsample(ab_g, (50_000,), low = -1.5, scale = 3.0)
    s.mean(dim = 0).sum().backward()
    ab_ref = ab.clone().requires_grad_(True)
    triton_beta_mean(ab_ref, low = -1.5, scale = 3.0).sum().backward()
    assert torch.allclose(ab_g.grad, ab_ref.grad, atol = 5e-3, rtol = 5e-2)

    beta_f = Beta(overshoot = 0.2, use_fused_kernel = True).to(dev)
    beta_r = Beta(overshoot = 0.2, use_fused_kernel = False).to(dev)
    p = torch.randn(16, 4, 2, device = dev) * 3.0
    for loss_fn in ('mse', 'huber'):
        assert_close_with_grad(
            lambda pp, lf = loss_fn: beta_f.out_of_bounds_loss(pp, loss_fn = lf),
            lambda pp, lf = loss_fn: beta_r.out_of_bounds_loss(pp, loss_fn = lf),
            (p,), atol = 1e-4, rtol = 1e-4
        )

    with torch.inference_mode():
        _ = beta_f(p).entropy()
    p_g = p.clone().requires_grad_(True)
    beta_f(p_g).entropy().sum().backward()
    assert torch.isfinite(p_g.grad).all()

@requires_triton
@param('unimodal', (False, True))
@param('sign', (-1., 1.))
def test_triton_directed_clamp_boundary_parity(unimodal, sign):
    dev = torch.device('cuda')
    beta_f = Beta(unimodal = unimodal, eps = 1e-3, use_fused_kernel = True).to(dev)
    beta_r = Beta(unimodal = unimodal, eps = 1e-3, use_fused_kernel = False).to(dev)

    params = torch.tensor([[[15., 0.], [-15., 0.], [0.3, 0.], [15., 3.]]], device = dev)
    assert_close_with_grad(lambda p: sign * beta_f.mean(p), lambda p: sign * beta_r.mean(p), (params,), atol = 5e-5, rtol = 5e-5)
    assert_close_with_grad(
        lambda p: tuple(sign * t for t in (beta_f(p).base_dist.concentration1, beta_f(p).base_dist.concentration0)),
        lambda p: tuple(sign * t for t in (beta_r(p).base_dist.concentration1, beta_r(p).base_dist.concentration0)),
        (params,), atol = 5e-5, rtol = 5e-5
    )

    um = torch.tensor([-0.2, 0., 1e-6, 0.5, 1. - 1e-6, 1., 1.2], device = dev)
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
        (um, conc), atol = 5e-5, rtol = 5e-5
    )
