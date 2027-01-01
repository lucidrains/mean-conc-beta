"""
fused cuda / triton kernels for mean-conc-beta

mirrors the mps / metal kernel suite with pure triton primitives (no libdevice dependency):
leaky_tanh, raw parameter transforms, concentrations, log_prob, non-negative entropy / kl_uniform
/ kl_divergence (yang et al. 2026), mean / mode / variance, philox marsaglia-tsang sampling with
exact dual-number lentz implicit reparameterization gradients, and out_of_bounds_loss
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None

    TRITON_AVAILABLE = False

from mean_conc_beta.kernels.common import (
    BOUNDS_MSE,
    BWD_NEED_0,
    BWD_NEED_1,
    FLAG_ALPHA_BETA,
    FLAG_CLAMP_MEAN,
    FLAG_DETACH_MEAN,
    FLAG_DETACH_UNIMODAL,
    FLAG_HAS_CLAMP_EXP,
    FLAG_HAS_MAX_FLOOR,
    FLAG_HAS_OVERSHOOT,
    FLAG_INCLUDE_LOG_SCALE,
    FLAG_NEGATE,
    FLAG_PER_ACTION_BOUNDS,
    FLAG_SUM_ACTION_DIM,
    FLAG_UNIMODAL,
    OUT_AB,
    OUT_MEAN,
    OUT_TRANSFORMED,
    POS_ELU,
    POS_EXP,
    POS_SOFTPLUS,
    SQUASH_ALGEBRAIC,
    SQUASH_LEAKY_TANH,
    SQUASH_SOFTSIGN,
    SQUASH_TANH,
    STAT_MEAN,
    STAT_MODE,
    ConcSpec,
    EntropySpec,
    KernelBackend,
    KLSpec,
    LogProbSpec,
    OutOfBoundsSpec,
    SampleSpec,
    StatSpec,
    TransformSpec,
    ceil_div,
    dummy_buf,
    make_beta_ops,
    tensors_compatible,
)

# availability & block sizing

def is_triton_kernel_available() -> bool:
    return TRITON_AVAILABLE and torch.cuda.is_available()

def can_use_triton(*tensors: Tensor | None) -> bool:
    return is_triton_kernel_available() and tensors_compatible('cuda', tensors)

def select_block_n(n: int, max_block: int = 1024) -> int:
    if n <= 64:
        return 64
    if n <= 256:
        return 256
    if n <= 512:
        return 512
    return max_block

def launch_1d(kernel, n: int, *args, max_block: int = 1024, **kw):
    block_n = select_block_n(n, max_block = max_block)
    kernel[(ceil_div(n, block_n),)](*args, BLOCK_N = block_n, **kw)

# triton kernels

if TRITON_AVAILABLE:

    _SQUASH_TANH       = tl.constexpr(SQUASH_TANH)
    _SQUASH_SOFTSIGN   = tl.constexpr(SQUASH_SOFTSIGN)
    _SQUASH_ALGEBRAIC  = tl.constexpr(SQUASH_ALGEBRAIC)
    _SQUASH_LEAKY_TANH = tl.constexpr(SQUASH_LEAKY_TANH)

    _POS_EXP      = tl.constexpr(POS_EXP)
    _POS_SOFTPLUS = tl.constexpr(POS_SOFTPLUS)
    _POS_ELU      = tl.constexpr(POS_ELU)

    _OUT_TRANSFORMED = tl.constexpr(OUT_TRANSFORMED)
    _OUT_AB          = tl.constexpr(OUT_AB)
    _OUT_MEAN        = tl.constexpr(OUT_MEAN)

    _STAT_MEAN = tl.constexpr(STAT_MEAN)
    _STAT_MODE = tl.constexpr(STAT_MODE)

    _BOUNDS_MSE = tl.constexpr(BOUNDS_MSE)

    # scalar math helpers (pure triton, zero libdevice dependency)

    @triton.jit
    def _clamp(x, lo, hi):
        return tl.minimum(tl.maximum(x, lo), hi)

    @triton.jit
    def _sigmoid(x):
        pos = x >= 0.0
        z = tl.exp(tl.where(pos, -x, x))
        return tl.where(pos, 1.0 / (1.0 + z), z / (1.0 + z))

    @triton.jit
    def _tanh_safe(x):
        ax = tl.abs(x)
        x2 = x * x
        taylor = x * (1.0 - x2 * (0.3333333333333333 - x2 * (0.13333333333333333 - x2 * 0.05396825396825397)))
        ax_c = tl.minimum(ax, 10.0)
        e = tl.exp(-2.0 * ax_c)
        t = (1.0 - e) / (1.0 + e)
        mid = tl.where(x >= 0.0, t, -t)
        sat = tl.where(x >= 0.0, 1.0, -1.0)
        return tl.where(ax < 0.125, taylor, tl.where(ax >= 10.0, sat, mid))

    @triton.jit
    def _log1p(x):
        ax = tl.abs(x)
        u = 1.0 + x
        safe_u = tl.where((u > 0.0) & (u != 1.0), u, 2.0)
        kahan = tl.log(safe_u) * (x / (safe_u - 1.0))
        taylor = x * (1.0 - x * (0.5 - x * 0.3333333333333333))
        return tl.where(ax < 1e-4, taylor, tl.where(u == 1.0, x, kahan))

    @triton.jit
    def _hypot1(x):
        ax = tl.abs(x)
        small = ax <= 1.0
        safe_ax = tl.where(small, 1.0, ax)
        inv = 1.0 / safe_ax
        return tl.where(small, tl.sqrt(1.0 + ax * ax), ax * tl.sqrt(1.0 + inv * inv))

    @triton.jit
    def _softplus(x):
        pos = x > 0.0
        neg_x = tl.where(pos, -x, x)
        res = tl.where(pos, x, 0.0) + _log1p(tl.exp(tl.maximum(neg_x, -80.0)))
        return tl.where(x > 20.0, x, res)

    @triton.jit
    def _clamp_unit(x, eps, finfo_tiny, max_hi):
        lo = _clamp(eps, finfo_tiny, 0.5)
        hi = tl.minimum(1.0 - lo, max_hi)
        return _clamp(x, lo, hi)

    @triton.jit
    def _directed_clamp_unit_bwd(x, eps, grad, finfo_tiny, max_hi):
        lo = _clamp(eps, finfo_tiny, 0.5)
        hi = tl.minimum(1.0 - lo, max_hi)
        blocked = ((x >= hi) & (grad < 0.0)) | ((x <= lo) & (grad > 0.0))
        return tl.where(blocked, 0.0, grad)

    @triton.jit
    def _load_bound(idx, mask, action_dim, buf_ptr, scalar_val, PER_ACTION: tl.constexpr):
        if PER_ACTION:
            return tl.load(buf_ptr + (idx % action_dim), mask = mask, other = scalar_val).to(tl.float32)
        return tl.full(idx.shape, scalar_val, dtype = tl.float32)

    # special functions: lgamma, digamma, trigamma, omega, phi, non-negative beta kl (yang et al. 2026)

    @triton.jit
    def _lgamma(x):
        is_hi = x >= 8.0
        xh = tl.where(is_hi, x, 8.0)
        inv = 1.0 / xh
        inv2 = inv * inv
        stirling_s = inv * (0.08333333333333333 + inv2 * (
            -0.002777777777777778 + inv2 * (
            0.0007936507936507937 - inv2 * 0.0005952380952380953
        )))
        stirling = (xh - 0.5) * tl.log(xh) - xh + 0.9189385332046727 + stirling_s

        xl = tl.where(is_hi, 1.0, tl.maximum(x, 1.17549435e-38))
        s = (
            1.000000000190015
            + 76.18009172947146     / (xl + 1.0)
            - 86.50532032941677     / (xl + 2.0)
            + 24.01409824083091     / (xl + 3.0)
            - 1.231739572450155     / (xl + 4.0)
            + 0.001208650973866179  / (xl + 5.0)
            - 0.000005395239384953  / (xl + 6.0)
        )
        t = xl + 5.5
        lanczos = (xl + 0.5) * tl.log(t) - t + tl.log(2.5066282746310005 * s) - tl.log(xl)
        return tl.where(is_hi, stirling, lanczos)

    @triton.jit
    def _digamma(x):
        r = tl.zeros(x.shape, dtype = tl.float32)
        xc = tl.maximum(x, 1.17549435e-38)
        for _ in range(8):
            lt = xc < 8.0
            r = tl.where(lt, r - 1.0 / xc, r)
            xc = tl.where(lt, xc + 1.0, xc)
        inv = 1.0 / xc
        inv2 = inv * inv
        r += tl.log(xc) - 0.5 * inv - inv2 * (
            0.08333333333333333 - inv2 * (
            0.008333333333333333 - inv2 * (
            0.003968253968253968 - inv2 * (
            0.004166666666666667 - inv2 * 0.007575757575757576
        ))))
        return r

    @triton.jit
    def _trigamma(x):
        r = tl.zeros(x.shape, dtype = tl.float32)
        xc = tl.maximum(x, 1.17549435e-38)
        for _ in range(8):
            lt = xc < 8.0
            r = tl.where(lt, r + 1.0 / (xc * xc), r)
            xc = tl.where(lt, xc + 1.0, xc)
        inv = 1.0 / xc
        inv2 = inv * inv
        r += inv + 0.5 * inv2 + inv * inv2 * (
            0.16666666666666666 + inv2 * (
            -0.03333333333333333 + inv2 * (
            0.023809523809523808 + inv2 * (
            -0.03333333333333333 + inv2 * 0.07575757575757576
        ))))
        return r

    @triton.jit
    def _digamma_diff(u, v):
        d = u - v
        near = tl.abs(d) <= 1e-3 * tl.minimum(u, v)
        res_near = d * _trigamma(0.5 * (u + v))
        res_far = _digamma(u) - _digamma(v)
        return tl.where(u == v, 0.0, tl.where(near, res_near, res_far))

    @triton.jit
    def _omega(x):
        is_hi = x >= 16.0
        is_tiny = x < 1e-6
        xh = tl.where(is_hi, x, 16.0)
        inv = 1.0 / xh
        inv2 = inv * inv
        h = 1.1666666666666667
        h = h * inv2 - 0.2531135531135531
        h = h * inv2 + 0.07575757575757576
        h = h * inv2 - 0.03333333333333333
        h = h * inv2 + 0.023809523809523808
        h = h * inv2 - 0.03333333333333333
        h = h * inv2 + 0.16666666666666666
        asymp = 0.5 * inv + inv2 * h

        xm = tl.where(is_hi | is_tiny, 1.0, x)
        exact = tl.maximum(xm * _trigamma(xm) - 1.0, 0.0)
        xt = tl.where(is_tiny, tl.maximum(x, 1.17549435e-38), 1.0)
        tiny_v = 1.0 / xt - 1.0 + 1.6449340668482264 * xt
        return tl.where(is_hi, asymp, tl.where(is_tiny, tiny_v, exact))

    @triton.jit
    def _phi(b, a, diff):
        x = diff / a
        is_fin = (x == x) & (tl.abs(x) < 3.4e38)
        in_s = is_fin & (x >= -0.75) & (x <= 3.0)
        safe_x = tl.where(in_s, x, 0.0)
        s = tl.where(in_s, diff / (a + b), 0.0)
        s2 = s * s
        h = tl.zeros(s2.shape, dtype = tl.float32)
        for k in range(17, 0, -1):
            h = h * s2 + 1.0 / (2 * k + 1)
        series = safe_x * s - 2.0 * (s * s2) * h

        use_l1p = is_fin & (x >= -0.75)
        lr = tl.where(use_l1p, _log1p(tl.where(use_l1p, x, 0.0)), tl.log(tl.maximum(b, 1.17549435e-38)) - tl.log(tl.maximum(a, 1.17549435e-38)))
        outer = tl.where(is_fin, x, 0.0) - lr
        return tl.maximum(tl.where(in_s, series, outer), 0.0)

    @triton.jit
    def _gl8_step(kl, ap, bp, da, db, ds, sp, u, w):
        xa = ap + u * da
        xb = bp + u * db
        xs = xa + xb
        oa = _omega(xa)
        ob = _omega(xb)
        os = _omega(xs)
        ra_d = da / xa
        rb_d = db / xb
        diag_t = xa * tl.maximum(oa - os, 0.0) * (ra_d * ra_d) + xb * tl.maximum(ob - os, 0.0) * (rb_d * rb_d)
        ca_r = ra_d * (sp / xs) - (ds / xs) * (ap / xa)
        cb_r = rb_d * (sp / xs) - (ds / xs) * (bp / xb)
        cross_t = os * (xa * ca_r * ca_r + xb * cb_r * cb_r)
        return kl + w * (diag_t + cross_t)

    @triton.jit
    def _beta_kl_vec(ap, bp, aq, bq):
        ra = aq / ap
        rb = bq / bp
        near = (ra >= 0.5) & (ra <= 2.0) & (rb >= 0.5) & (rb <= 2.0)

        # near regime (safe placeholders on far slots)
        nap = tl.where(near, ap, 1.0)
        nbp = tl.where(near, bp, 1.0)
        naq = tl.where(near, aq, 1.0)
        nbq = tl.where(near, bq, 1.0)
        nsp = nap + nbp
        nsq = naq + nbq
        da = naq - nap
        db = nbq - nbp
        ds = da + db
        mp = nap / nsp
        mq = naq / nsq
        np_ = nbp / nsp
        nq_ = nbq / nsq
        diff_m = mp * (db / nsq) - np_ * (da / nsq)

        kl_near = naq * _phi(mp, mq, diff_m) + nbq * _phi(np_, nq_, -diff_m)
        kl_near = _gl8_step(kl_near, nap, nbp, da, db, ds, nsp, 0.019855071751231912, 0.04960931821952938)
        kl_near = _gl8_step(kl_near, nap, nbp, da, db, ds, nsp, 0.10166676129318664,  0.099886137453735535)
        kl_near = _gl8_step(kl_near, nap, nbp, da, db, ds, nsp, 0.2372337950418355,   0.1196424138732155)
        kl_near = _gl8_step(kl_near, nap, nbp, da, db, ds, nsp, 0.40828267875217511,  0.10730313838033538)
        kl_near = _gl8_step(kl_near, nap, nbp, da, db, ds, nsp, 0.59171732124782495,  0.074038753308845615)
        kl_near = _gl8_step(kl_near, nap, nbp, da, db, ds, nsp, 0.7627662049581645,   0.037210909065728208)
        kl_near = _gl8_step(kl_near, nap, nbp, da, db, ds, nsp, 0.89833323870681336,  0.011304379772951553)
        kl_near = _gl8_step(kl_near, nap, nbp, da, db, ds, nsp, 0.98014492824876809,  0.0010049499256588031)

        # far regime
        fap = tl.where(near, 1.0, ap)
        fbp = tl.where(near, 1.0, bp)
        faq = tl.where(near, 1.0, aq)
        fbq = tl.where(near, 1.0, bq)
        fsp = fap + fbp
        fsq = faq + fbq
        psi_sp = _digamma(fsp)
        kl_far = tl.maximum(
            _lgamma(fsp) - _lgamma(fsq)
            + (_lgamma(faq) - _lgamma(fap))
            + (_lgamma(fbq) - _lgamma(fbp))
            + (fap - faq) * (_digamma(fap) - psi_sp)
            + (fbp - fbq) * (_digamma(fbp) - psi_sp),
            0.0
        )
        return tl.where(near, kl_near, kl_far)

    @triton.jit
    def _beta_kl_grad_p(ap, bp, aq, bq):
        sp = ap + bp
        da = ap - aq
        db = bp - bq
        ts = _trigamma(sp)
        ta = tl.where(da == 0.0, 0.0, da * (_trigamma(ap) - ts))
        tb = tl.where(db == 0.0, 0.0, db * (_trigamma(bp) - ts))
        sa = tl.where(db == 0.0, 0.0, db * ts)
        sb = tl.where(da == 0.0, 0.0, da * ts)
        return ta - sa, tb - sb

    @triton.jit
    def _beta_kl_grad_q(ap, bp, aq, bq):
        ds = _digamma_diff(aq + bq, ap + bp)
        return _digamma_diff(aq, ap) - ds, _digamma_diff(bq, bp) - ds

    # squash, pos_fn & unimodal helpers

    @triton.jit
    def _eval_squash_fwd(x, SQUASH_MODE: tl.constexpr):
        if SQUASH_MODE == _SQUASH_TANH or SQUASH_MODE == _SQUASH_LEAKY_TANH:
            return _tanh_safe(x)
        elif SQUASH_MODE == _SQUASH_SOFTSIGN:
            return x / (1.0 + tl.abs(x))
        else:
            return x / _hypot1(x)

    @triton.jit
    def _eval_squash_bwd(x, grad_y, leak, SQUASH_MODE: tl.constexpr):
        if SQUASH_MODE == _SQUASH_TANH:
            y = _tanh_safe(x)
            return grad_y * (1.0 - y * y)
        elif SQUASH_MODE == _SQUASH_LEAKY_TANH:
            y = _tanh_safe(x)
            sech2 = 1.0 - y * y
            g = tl.where((grad_y * y) > 0.0, tl.maximum(sech2, leak), sech2)
            return grad_y * g
        elif SQUASH_MODE == _SQUASH_SOFTSIGN:
            d = 1.0 + tl.abs(x)
            return grad_y / (d * d)
        else:
            h = _hypot1(x)
            return grad_y / (h * h * h)

    @triton.jit
    def _eval_pos_fwd(
        raw, raw_init_conc, min_conc, clamp_lo, clamp_hi, finfo_tiny,
        POS_MODE: tl.constexpr, HAS_CLAMP: tl.constexpr
    ):
        r = _clamp(raw, clamp_lo, clamp_hi) if (POS_MODE == _POS_EXP and HAS_CLAMP) else raw
        z = r + raw_init_conc
        if POS_MODE == _POS_EXP:
            p = tl.exp(z)
        elif POS_MODE == _POS_SOFTPLUS:
            p = _softplus(z)
        else:
            p = tl.where(z >= 0.0, z + 1.0, tl.exp(tl.minimum(z, 0.0)))
        return tl.maximum(p + min_conc, finfo_tiny)

    @triton.jit
    def _eval_pos_bwd(
        raw, grad_c, raw_init_conc, min_conc, clamp_lo, clamp_hi, finfo_tiny,
        POS_MODE: tl.constexpr, HAS_CLAMP: tl.constexpr
    ):
        r = _clamp(raw, clamp_lo, clamp_hi) if (POS_MODE == _POS_EXP and HAS_CLAMP) else raw
        z = r + raw_init_conc
        if POS_MODE == _POS_EXP:
            p = tl.exp(z)
            dp = p
        elif POS_MODE == _POS_SOFTPLUS:
            p = _softplus(z)
            dp = tl.where(z > 20.0, 1.0, _sigmoid(z))
        else:
            is_pos = z >= 0.0
            ez = tl.exp(tl.minimum(z, 0.0))
            p = tl.where(is_pos, z + 1.0, ez)
            dp = tl.where(is_pos, 1.0, ez)
        g = tl.where((p + min_conc) > finfo_tiny, grad_c * dp, 0.0)
        if POS_MODE == _POS_EXP and HAS_CLAMP:
            g = tl.where((raw > clamp_lo) & (raw < clamp_hi), g, 0.0)
        return g

    @triton.jit
    def _unimodal_fwd(u_in, c_in, eps, max_floor, finfo_tiny, max_hi, HAS_MAX_FLOOR: tl.constexpr):
        m = tl.minimum(u_in, 1.0 - u_in)
        fl = 1.0 / m
        if HAS_MAX_FLOOR:
            fl = tl.minimum(fl, max_floor)
        c_out = c_in + fl
        bound = tl.minimum((1.0 + eps) / tl.maximum(c_out, 2.0), 0.5)
        u_out = _clamp_unit(u_in, bound, finfo_tiny, max_hi)
        return u_out, c_out

    @triton.jit
    def _unimodal_bwd(
        u_in, c_in, g_u_out, g_c_out, eps, max_floor, finfo_tiny, max_hi,
        HAS_MAX_FLOOR: tl.constexpr, DETACH_UNIMODAL: tl.constexpr
    ):
        m = tl.minimum(u_in, 1.0 - u_in)
        fl_raw = 1.0 / m
        if HAS_MAX_FLOOR:
            hit_max_fl = fl_raw >= max_floor
            fl = tl.where(hit_max_fl, max_floor, fl_raw)
        else:
            hit_max_fl = tl.zeros(u_in.shape, dtype = tl.int1)
            fl = fl_raw
        c1 = c_in + fl

        c_cl = tl.maximum(c1, 2.0)
        bound_raw = (1.0 + eps) / c_cl
        bound = tl.minimum(bound_raw, 0.5)

        if DETACH_UNIMODAL:
            return _directed_clamp_unit_bwd(u_in, bound, g_u_out, finfo_tiny, max_hi), g_c_out

        lo = _clamp(bound, finfo_tiny, 0.5)
        hi_raw = 1.0 - lo
        hi = tl.minimum(hi_raw, max_hi)

        lt_lo = u_in < lo
        gt_hi = u_in > hi
        eq_lo = u_in == lo
        eq_hi = u_in == hi
        eq_both = eq_lo & eq_hi

        g_u_cl = tl.where(lt_lo | gt_hi, 0.0, tl.where(eq_lo | eq_hi, 0.5 * g_u_out, g_u_out))
        g_lo = tl.where(lt_lo, g_u_out, tl.where(eq_both, 0.25 * g_u_out, tl.where(eq_lo, 0.5 * g_u_out, 0.0)))
        g_hi = tl.where(gt_hi, g_u_out, tl.where(eq_both, 0.25 * g_u_out, tl.where(eq_hi, 0.5 * g_u_out, 0.0)))

        g_lo = tl.where(hi_raw < max_hi, g_lo - g_hi, g_lo)
        g_bound = tl.where((bound > finfo_tiny) & (bound < 0.5), g_lo, 0.0)
        g_c1 = tl.where((bound_raw < 0.5) & (c1 > 2.0), g_c_out + g_bound * (-(1.0 + eps) / (c1 * c1)), g_c_out)

        dm_du = tl.where(u_in < 0.5, 1.0, tl.where(u_in > 0.5, -1.0, 0.0))
        g_u_fl = tl.where(hit_max_fl, 0.0, g_c1 * (-1.0 / (m * m)) * dm_du)
        return g_u_cl + g_u_fl, g_c1

    # 1. leaky_tanh

    @triton.jit
    def _leaky_tanh_fwd_kernel(x_ptr, y_ptr, n, BLOCK_N: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
        tl.store(y_ptr + offs, _tanh_safe(x), mask = mask)

    @triton.jit
    def _leaky_tanh_bwd_kernel(go_ptr, y_ptr, gi_ptr, n, leak, BLOCK_N: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n
        go = tl.load(go_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
        y = tl.load(y_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
        sech2 = 1.0 - y * y
        g = tl.where((go * y) > 0.0, tl.maximum(sech2, leak), sech2)
        tl.store(gi_ptr + offs, go * g, mask = mask)

    # 2. params -> (unit_mean, conc) | ab | mean

    @triton.jit
    def _decode_raw_params(
        r0, r1, ueps,
        raw_init_conc, min_conc, temperature, clamp_lo, clamp_hi, finfo_tiny, max_hi,
        SQUASH_MODE: tl.constexpr, POS_MODE: tl.constexpr,
        ALPHA_BETA: tl.constexpr, HAS_CLAMP: tl.constexpr
    ):
        if ALPHA_BETA:
            a_raw = _eval_pos_fwd(r0, raw_init_conc, min_conc, clamp_lo, clamp_hi, finfo_tiny, POS_MODE, HAS_CLAMP)
            b_raw = _eval_pos_fwd(r1, raw_init_conc, min_conc, clamp_lo, clamp_hi, finfo_tiny, POS_MODE, HAS_CLAMP)
            tot = a_raw + b_raw
            raw_um = a_raw / tot
            um = _clamp_unit(raw_um, ueps, finfo_tiny, max_hi)
            conc = tot / temperature
        else:
            a_raw = tl.zeros(r0.shape, dtype = tl.float32)
            b_raw = tl.zeros(r0.shape, dtype = tl.float32)
            sq = _eval_squash_fwd(r0, SQUASH_MODE)
            raw_um = (sq + 1.0) * 0.5
            um = _clamp_unit(raw_um, ueps, finfo_tiny, max_hi)
            conc = _eval_pos_fwd(r1, raw_init_conc, min_conc, clamp_lo, clamp_hi, finfo_tiny, POS_MODE, HAS_CLAMP) / temperature
        return raw_um, um, conc, a_raw, b_raw

    @triton.jit
    def _params_transform_fwd_kernel(
        params_ptr, low_ptr, scale_ptr, ueps_ptr, out0_ptr, out1_ptr,
        n, action_dim,
        raw_init_conc, min_conc, temperature, clamp_lo, clamp_hi, eps, max_floor,
        finfo_tiny, max_hi, low_s, scale_s, ueps_s,
        OUT_MODE: tl.constexpr,
        SQUASH_MODE: tl.constexpr,
        POS_MODE: tl.constexpr,
        ALPHA_BETA: tl.constexpr,
        HAS_CLAMP: tl.constexpr,
        UNIMODAL: tl.constexpr,
        HAS_MAX_FLOOR: tl.constexpr,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n

        r0 = tl.load(params_ptr + 2 * offs,     mask = mask, other = 0.0).to(tl.float32)
        r1 = tl.load(params_ptr + 2 * offs + 1, mask = mask, other = 0.0).to(tl.float32)
        ueps = _load_bound(offs, mask, action_dim, ueps_ptr, ueps_s, PER_ACTION)

        _, um, conc, _, _ = _decode_raw_params(
            r0, r1, ueps,
            raw_init_conc, min_conc, temperature, clamp_lo, clamp_hi, finfo_tiny, max_hi,
            SQUASH_MODE, POS_MODE, ALPHA_BETA, HAS_CLAMP
        )

        if UNIMODAL:
            um, conc = _unimodal_fwd(um, conc, eps, max_floor, finfo_tiny, max_hi, HAS_MAX_FLOOR)

        if OUT_MODE == _OUT_TRANSFORMED:
            tl.store(out0_ptr + offs, um, mask = mask)
            tl.store(out1_ptr + offs, conc, mask = mask)
        elif OUT_MODE == _OUT_AB:
            tl.store(out0_ptr + 2 * offs,     tl.maximum(um * conc, finfo_tiny), mask = mask)
            tl.store(out0_ptr + 2 * offs + 1, tl.maximum((1.0 - um) * conc, finfo_tiny), mask = mask)
        else:
            low = _load_bound(offs, mask, action_dim, low_ptr, low_s, PER_ACTION)
            scale = _load_bound(offs, mask, action_dim, scale_ptr, scale_s, PER_ACTION)
            tl.store(out0_ptr + offs, low + scale * um, mask = mask)

    @triton.jit
    def _params_transform_bwd_kernel(
        g0_ptr, g1_ptr, params_ptr, scale_ptr, ueps_ptr, gp_ptr,
        n, action_dim,
        leak, raw_init_conc, min_conc, temperature, clamp_lo, clamp_hi, eps, max_floor,
        finfo_tiny, max_hi, scale_s, ueps_s,
        OUT_MODE: tl.constexpr,
        SQUASH_MODE: tl.constexpr,
        POS_MODE: tl.constexpr,
        ALPHA_BETA: tl.constexpr,
        HAS_CLAMP: tl.constexpr,
        UNIMODAL: tl.constexpr,
        HAS_MAX_FLOOR: tl.constexpr,
        DETACH_UNIMODAL: tl.constexpr,
        PER_ACTION: tl.constexpr,
        NEED_0: tl.constexpr,
        NEED_1: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n

        r0 = tl.load(params_ptr + 2 * offs,     mask = mask, other = 0.0).to(tl.float32)
        r1 = tl.load(params_ptr + 2 * offs + 1, mask = mask, other = 0.0).to(tl.float32)
        ueps = _load_bound(offs, mask, action_dim, ueps_ptr, ueps_s, PER_ACTION)

        raw_um, um0, c0, a_raw, b_raw = _decode_raw_params(
            r0, r1, ueps,
            raw_init_conc, min_conc, temperature, clamp_lo, clamp_hi, finfo_tiny, max_hi,
            SQUASH_MODE, POS_MODE, ALPHA_BETA, HAS_CLAMP
        )

        if UNIMODAL:
            um1, c1 = _unimodal_fwd(um0, c0, eps, max_floor, finfo_tiny, max_hi, HAS_MAX_FLOOR)
        else:
            um1, c1 = um0, c0

        if OUT_MODE == _OUT_TRANSFORMED:
            g_um1 = tl.load(g0_ptr + offs, mask = mask, other = 0.0).to(tl.float32) if NEED_0 else tl.zeros([BLOCK_N], dtype = tl.float32)
            g_c1  = tl.load(g1_ptr + offs, mask = mask, other = 0.0).to(tl.float32) if NEED_1 else tl.zeros([BLOCK_N], dtype = tl.float32)
        elif OUT_MODE == _OUT_AB:
            ga = tl.load(g0_ptr + 2 * offs,     mask = mask, other = 0.0).to(tl.float32)
            gb = tl.load(g0_ptr + 2 * offs + 1, mask = mask, other = 0.0).to(tl.float32)
            ga = tl.where(um1 * c1 > finfo_tiny, ga, 0.0)
            gb = tl.where((1.0 - um1) * c1 > finfo_tiny, gb, 0.0)
            g_um1 = (ga - gb) * c1
            g_c1  = ga * um1 + gb * (1.0 - um1)
        else:
            scale = _load_bound(offs, mask, action_dim, scale_ptr, scale_s, PER_ACTION)
            g_um1 = tl.load(g0_ptr + offs, mask = mask, other = 0.0).to(tl.float32) * scale
            g_c1 = tl.zeros([BLOCK_N], dtype = tl.float32)

        if UNIMODAL:
            g_um0, g_c0 = _unimodal_bwd(um0, c0, g_um1, g_c1, eps, max_floor, finfo_tiny, max_hi, HAS_MAX_FLOOR, DETACH_UNIMODAL)
        else:
            g_um0, g_c0 = g_um1, g_c1

        g_um0 = _directed_clamp_unit_bwd(raw_um, ueps, g_um0, finfo_tiny, max_hi)

        if ALPHA_BETA:
            tot = a_raw + b_raw
            inv_tot2 = 1.0 / (tot * tot)
            g_tot = g_c0 / temperature
            g_a = g_tot + g_um0 * (b_raw * inv_tot2)
            g_b = g_tot - g_um0 * (a_raw * inv_tot2)
            gp0 = _eval_pos_bwd(r0, g_a, raw_init_conc, min_conc, clamp_lo, clamp_hi, finfo_tiny, POS_MODE, HAS_CLAMP)
            gp1 = _eval_pos_bwd(r1, g_b, raw_init_conc, min_conc, clamp_lo, clamp_hi, finfo_tiny, POS_MODE, HAS_CLAMP)
        else:
            gp0 = _eval_squash_bwd(r0, g_um0 * 0.5, leak, SQUASH_MODE)
            gp1 = _eval_pos_bwd(r1, g_c0 / temperature, raw_init_conc, min_conc, clamp_lo, clamp_hi, finfo_tiny, POS_MODE, HAS_CLAMP)

        tl.store(gp_ptr + 2 * offs,     gp0, mask = mask)
        tl.store(gp_ptr + 2 * offs + 1, gp1, mask = mask)

    # 3. to_concentrations

    @triton.jit
    def _to_concentrations_fwd_kernel(
        um_ptr, c_ptr, ueps_ptr, ab_ptr,
        n, action_dim, eps, max_floor, finfo_tiny, max_hi, ueps_s,
        UNIMODAL: tl.constexpr,
        HAS_MAX_FLOOR: tl.constexpr,
        CLAMP_MEAN: tl.constexpr,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n
        um = tl.load(um_ptr + offs, mask = mask, other = 0.5).to(tl.float32)
        c  = tl.load(c_ptr + offs,  mask = mask, other = 2.0).to(tl.float32)

        if UNIMODAL:
            um, c = _unimodal_fwd(um, c, eps, max_floor, finfo_tiny, max_hi, HAS_MAX_FLOOR)
        elif CLAMP_MEAN:
            ueps = _load_bound(offs, mask, action_dim, ueps_ptr, ueps_s, PER_ACTION)
            um = _clamp_unit(um, ueps, finfo_tiny, max_hi)

        tl.store(ab_ptr + 2 * offs,     tl.maximum(um * c, finfo_tiny), mask = mask)
        tl.store(ab_ptr + 2 * offs + 1, tl.maximum((1.0 - um) * c, finfo_tiny), mask = mask)

    @triton.jit
    def _to_concentrations_bwd_kernel(
        gab_ptr, um_ptr, c_ptr, ueps_ptr, gum_ptr, gc_ptr,
        n, action_dim, eps, max_floor, finfo_tiny, max_hi, ueps_s,
        UNIMODAL: tl.constexpr,
        HAS_MAX_FLOOR: tl.constexpr,
        DETACH_UNIMODAL: tl.constexpr,
        CLAMP_MEAN: tl.constexpr,
        PER_ACTION: tl.constexpr,
        NEED_UM: tl.constexpr,
        NEED_C: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n
        um0 = tl.load(um_ptr + offs, mask = mask, other = 0.5).to(tl.float32)
        c0  = tl.load(c_ptr + offs,  mask = mask, other = 2.0).to(tl.float32)

        if UNIMODAL:
            um1, c1 = _unimodal_fwd(um0, c0, eps, max_floor, finfo_tiny, max_hi, HAS_MAX_FLOOR)
        elif CLAMP_MEAN:
            ueps = _load_bound(offs, mask, action_dim, ueps_ptr, ueps_s, PER_ACTION)
            um1, c1 = _clamp_unit(um0, ueps, finfo_tiny, max_hi), c0
        else:
            um1, c1 = um0, c0

        ga = tl.load(gab_ptr + 2 * offs,     mask = mask, other = 0.0).to(tl.float32)
        gb = tl.load(gab_ptr + 2 * offs + 1, mask = mask, other = 0.0).to(tl.float32)
        ga = tl.where(um1 * c1 > finfo_tiny, ga, 0.0)
        gb = tl.where((1.0 - um1) * c1 > finfo_tiny, gb, 0.0)

        g_um1 = (ga - gb) * c1
        g_c1  = ga * um1 + gb * (1.0 - um1)

        if UNIMODAL:
            g_um0, g_c0 = _unimodal_bwd(um0, c0, g_um1, g_c1, eps, max_floor, finfo_tiny, max_hi, HAS_MAX_FLOOR, DETACH_UNIMODAL)
        elif CLAMP_MEAN:
            g_um0, g_c0 = _directed_clamp_unit_bwd(um0, ueps, g_um1, finfo_tiny, max_hi), g_c1
        else:
            g_um0, g_c0 = g_um1, g_c1

        if NEED_UM:
            tl.store(gum_ptr + offs, g_um0, mask = mask)
        if NEED_C:
            tl.store(gc_ptr + offs, g_c0, mask = mask)

    # 4. beta_log_prob

    @triton.jit
    def _eval_log_prob(a, b, val, low, scale, ueps, ls, finfo_tiny, max_hi):
        u = _clamp_unit((val - low) / scale, ueps, finfo_tiny, max_hi)
        log_b = _lgamma(a) + _lgamma(b) - _lgamma(a + b)
        return (a - 1.0) * tl.log(u) + (b - 1.0) * _log1p(-u) - log_b - ls

    @triton.jit
    def _beta_log_prob_fwd_kernel(
        ab_ptr, val_ptr, low_ptr, scl_ptr, ueps_ptr, ls_ptr, out_ptr,
        num_rows, n_dist, action_dim,
        low_s, scale_s, ueps_s, ls_s, finfo_tiny, max_hi,
        FUSE_SUM: tl.constexpr,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < num_rows

        if FUSE_SUM:
            acc = tl.zeros([BLOCK_N], dtype = tl.float32)
            for j in range(0, action_dim):
                idx = offs * action_dim + j
                d = idx % n_dist
                a = tl.load(ab_ptr + 2 * d,     mask = mask, other = 1.0).to(tl.float32)
                b = tl.load(ab_ptr + 2 * d + 1, mask = mask, other = 1.0).to(tl.float32)
                val = tl.load(val_ptr + idx, mask = mask, other = 0.0).to(tl.float32)
                low   = tl.load(low_ptr + j).to(tl.float32)  if PER_ACTION else low_s
                scale = tl.load(scl_ptr + j).to(tl.float32)  if PER_ACTION else scale_s
                ueps  = tl.load(ueps_ptr + j).to(tl.float32) if PER_ACTION else ueps_s
                ls    = tl.load(ls_ptr + j).to(tl.float32)   if PER_ACTION else ls_s
                acc += _eval_log_prob(a, b, val, low, scale, ueps, ls, finfo_tiny, max_hi)
            tl.store(out_ptr + offs, acc, mask = mask)
        else:
            d = offs % n_dist
            a = tl.load(ab_ptr + 2 * d,     mask = mask, other = 1.0).to(tl.float32)
            b = tl.load(ab_ptr + 2 * d + 1, mask = mask, other = 1.0).to(tl.float32)
            val = tl.load(val_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
            low   = _load_bound(offs, mask, action_dim, low_ptr,  low_s,   PER_ACTION)
            scale = _load_bound(offs, mask, action_dim, scl_ptr,  scale_s, PER_ACTION)
            ueps  = _load_bound(offs, mask, action_dim, ueps_ptr, ueps_s,  PER_ACTION)
            ls    = _load_bound(offs, mask, action_dim, ls_ptr,   ls_s,    PER_ACTION)
            tl.store(out_ptr + offs, _eval_log_prob(a, b, val, low, scale, ueps, ls, finfo_tiny, max_hi), mask = mask)

    @triton.jit
    def _beta_log_prob_bwd_ab_kernel(
        gout_ptr, ab_ptr, val_ptr, low_ptr, scl_ptr, ueps_ptr, gab_ptr, gval_ptr,
        n_dist, n_k, action_dim,
        low_s, scale_s, ueps_s, finfo_tiny, max_hi,
        FUSE_SUM: tl.constexpr,
        PER_ACTION: tl.constexpr,
        NEED_AB: tl.constexpr,
        NEED_VAL: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        d = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = d < n_dist

        a = tl.load(ab_ptr + 2 * d,     mask = mask, other = 1.0).to(tl.float32)
        b = tl.load(ab_ptr + 2 * d + 1, mask = mask, other = 1.0).to(tl.float32)
        psi_s = _digamma(a + b)
        psi_a = _digamma(a)
        psi_b = _digamma(b)

        acc_a = tl.zeros([BLOCK_N], dtype = tl.float32)
        acc_b = tl.zeros([BLOCK_N], dtype = tl.float32)

        for k in range(0, n_k):
            idx = k * n_dist + d
            go_idx = (idx // action_dim) if FUSE_SUM else idx
            go = tl.load(gout_ptr + go_idx, mask = mask, other = 0.0).to(tl.float32)
            val = tl.load(val_ptr + idx, mask = mask, other = 0.0).to(tl.float32)
            low   = _load_bound(idx, mask, action_dim, low_ptr,  low_s,   PER_ACTION)
            scale = _load_bound(idx, mask, action_dim, scl_ptr,  scale_s, PER_ACTION)
            ueps  = _load_bound(idx, mask, action_dim, ueps_ptr, ueps_s,  PER_ACTION)

            lo = _clamp(ueps, finfo_tiny, 0.5)
            hi = tl.minimum(1.0 - lo, max_hi)
            u_raw = (val - low) / scale
            u = _clamp(u_raw, lo, hi)

            if NEED_AB:
                acc_a += go * (tl.log(u) - psi_a + psi_s)
                acc_b += go * (_log1p(-u) - psi_b + psi_s)
            if NEED_VAL:
                du = tl.where((u_raw > lo) & (u_raw < hi), ((a - 1.0) / u - (b - 1.0) / (1.0 - u)) / scale, 0.0)
                tl.store(gval_ptr + idx, go * du, mask = mask)

        if NEED_AB:
            tl.store(gab_ptr + 2 * d,     acc_a, mask = mask)
            tl.store(gab_ptr + 2 * d + 1, acc_b, mask = mask)

    @triton.jit
    def _beta_log_prob_bwd_flat_kernel(
        gout_ptr, ab_ptr, val_ptr, low_ptr, scl_ptr, ueps_ptr, gab_ptr, gval_ptr,
        n_total, n_dist, action_dim,
        low_s, scale_s, ueps_s, finfo_tiny, max_hi,
        FUSE_SUM: tl.constexpr,
        PER_ACTION: tl.constexpr,
        NEED_AB: tl.constexpr,
        NEED_VAL: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        idx = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = idx < n_total
        d = idx % n_dist
        a = tl.load(ab_ptr + 2 * d,     mask = mask, other = 1.0).to(tl.float32)
        b = tl.load(ab_ptr + 2 * d + 1, mask = mask, other = 1.0).to(tl.float32)
        go_idx = (idx // action_dim) if FUSE_SUM else idx
        go = tl.load(gout_ptr + go_idx, mask = mask, other = 0.0).to(tl.float32)
        val = tl.load(val_ptr + idx, mask = mask, other = 0.0).to(tl.float32)

        low   = _load_bound(idx, mask, action_dim, low_ptr,  low_s,   PER_ACTION)
        scale = _load_bound(idx, mask, action_dim, scl_ptr,  scale_s, PER_ACTION)
        ueps  = _load_bound(idx, mask, action_dim, ueps_ptr, ueps_s,  PER_ACTION)

        lo = _clamp(ueps, finfo_tiny, 0.5)
        hi = tl.minimum(1.0 - lo, max_hi)
        u_raw = (val - low) / scale
        u = _clamp(u_raw, lo, hi)

        if NEED_AB:
            psi_s = _digamma(a + b)
            tl.store(gab_ptr + 2 * idx,     go * (tl.log(u) - _digamma(a) + psi_s), mask = mask)
            tl.store(gab_ptr + 2 * idx + 1, go * (_log1p(-u) - _digamma(b) + psi_s), mask = mask)
        if NEED_VAL:
            du = tl.where((u_raw > lo) & (u_raw < hi), ((a - 1.0) / u - (b - 1.0) / (1.0 - u)) / scale, 0.0)
            tl.store(gval_ptr + idx, go * du, mask = mask)

    # 5. beta_entropy / kl_uniform

    @triton.jit
    def _eval_entropy(
        a, b, ls, ones, finfo_tiny,
        DETACH_MEAN: tl.constexpr, INCLUDE_LS: tl.constexpr, NEGATE: tl.constexpr
    ):
        if DETACH_MEAN:
            c = a + b
            m = a / c
            a = tl.maximum(m * c, finfo_tiny)
            b = tl.maximum((1.0 - m) * c, finfo_tiny)
        h = -_beta_kl_vec(a, b, ones, ones)
        if INCLUDE_LS:
            h = h + ls
        if NEGATE:
            h = -h
        return h

    @triton.jit
    def _beta_entropy_fwd_kernel(
        ab_ptr, ls_ptr, out_ptr,
        num_rows, action_dim, ls_s, finfo_tiny,
        FUSE_SUM: tl.constexpr,
        DETACH_MEAN: tl.constexpr,
        INCLUDE_LS: tl.constexpr,
        NEGATE: tl.constexpr,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < num_rows
        ones = tl.full([BLOCK_N], 1.0, dtype = tl.float32)

        if FUSE_SUM:
            acc = tl.zeros([BLOCK_N], dtype = tl.float32)
            for j in range(0, action_dim):
                idx = offs * action_dim + j
                a = tl.load(ab_ptr + 2 * idx,     mask = mask, other = 1.0).to(tl.float32)
                b = tl.load(ab_ptr + 2 * idx + 1, mask = mask, other = 1.0).to(tl.float32)
                ls = (tl.load(ls_ptr + j).to(tl.float32) if PER_ACTION else ls_s) if INCLUDE_LS else 0.0
                acc += _eval_entropy(a, b, ls, ones, finfo_tiny, DETACH_MEAN, INCLUDE_LS, NEGATE)
            tl.store(out_ptr + offs, acc, mask = mask)
        else:
            a = tl.load(ab_ptr + 2 * offs,     mask = mask, other = 1.0).to(tl.float32)
            b = tl.load(ab_ptr + 2 * offs + 1, mask = mask, other = 1.0).to(tl.float32)
            ls = _load_bound(offs, mask, action_dim, ls_ptr, ls_s, PER_ACTION) if INCLUDE_LS else 0.0
            tl.store(out_ptr + offs, _eval_entropy(a, b, ls, ones, finfo_tiny, DETACH_MEAN, INCLUDE_LS, NEGATE), mask = mask)

    @triton.jit
    def _beta_entropy_bwd_kernel(
        gout_ptr, ab_ptr, gab_ptr,
        n_elems, action_dim, finfo_tiny,
        FUSE_SUM: tl.constexpr,
        DETACH_MEAN: tl.constexpr,
        NEGATE: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elems
        go_idx = (offs // action_dim) if FUSE_SUM else offs
        go = tl.load(gout_ptr + go_idx, mask = mask, other = 0.0).to(tl.float32)
        if NEGATE:
            go = -go

        a = tl.load(ab_ptr + 2 * offs,     mask = mask, other = 1.0).to(tl.float32)
        b = tl.load(ab_ptr + 2 * offs + 1, mask = mask, other = 1.0).to(tl.float32)
        ones = tl.full([BLOCK_N], 1.0, dtype = tl.float32)

        if DETACH_MEAN:
            c = a + b
            m = a / c
            fa = m * c
            fb = (1.0 - m) * c
            ae = tl.maximum(fa, finfo_tiny)
            be = tl.maximum(fb, finfo_tiny)
            dka, dkb = _beta_kl_grad_p(ae, be, ones, ones)
            ga_eff = tl.where(fa > finfo_tiny, -dka * m, 0.0)
            gb_eff = tl.where(fb > finfo_tiny, -dkb * (1.0 - m), 0.0)
            g_c = go * (ga_eff + gb_eff)
            tl.store(gab_ptr + 2 * offs,     g_c, mask = mask)
            tl.store(gab_ptr + 2 * offs + 1, g_c, mask = mask)
        else:
            dka, dkb = _beta_kl_grad_p(a, b, ones, ones)
            tl.store(gab_ptr + 2 * offs,     -go * dka, mask = mask)
            tl.store(gab_ptr + 2 * offs + 1, -go * dkb, mask = mask)

    # 6. beta_kl

    @triton.jit
    def _beta_kl_fwd_kernel(
        p_ptr, q_ptr, out_ptr, num_rows, action_dim,
        FUSE_SUM: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < num_rows

        if FUSE_SUM:
            acc = tl.zeros([BLOCK_N], dtype = tl.float32)
            for j in range(0, action_dim):
                idx = offs * action_dim + j
                ap = tl.load(p_ptr + 2 * idx,     mask = mask, other = 1.0).to(tl.float32)
                bp = tl.load(p_ptr + 2 * idx + 1, mask = mask, other = 1.0).to(tl.float32)
                aq = tl.load(q_ptr + 2 * idx,     mask = mask, other = 1.0).to(tl.float32)
                bq = tl.load(q_ptr + 2 * idx + 1, mask = mask, other = 1.0).to(tl.float32)
                acc += _beta_kl_vec(ap, bp, aq, bq)
            tl.store(out_ptr + offs, acc, mask = mask)
        else:
            ap = tl.load(p_ptr + 2 * offs,     mask = mask, other = 1.0).to(tl.float32)
            bp = tl.load(p_ptr + 2 * offs + 1, mask = mask, other = 1.0).to(tl.float32)
            aq = tl.load(q_ptr + 2 * offs,     mask = mask, other = 1.0).to(tl.float32)
            bq = tl.load(q_ptr + 2 * offs + 1, mask = mask, other = 1.0).to(tl.float32)
            tl.store(out_ptr + offs, _beta_kl_vec(ap, bp, aq, bq), mask = mask)

    @triton.jit
    def _beta_kl_bwd_kernel(
        gout_ptr, p_ptr, q_ptr, gp_ptr, gq_ptr,
        n_elems, action_dim,
        FUSE_SUM: tl.constexpr,
        NEED_P: tl.constexpr,
        NEED_Q: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elems
        go_idx = (offs // action_dim) if FUSE_SUM else offs
        go = tl.load(gout_ptr + go_idx, mask = mask, other = 0.0).to(tl.float32)

        ap = tl.load(p_ptr + 2 * offs,     mask = mask, other = 1.0).to(tl.float32)
        bp = tl.load(p_ptr + 2 * offs + 1, mask = mask, other = 1.0).to(tl.float32)
        aq = tl.load(q_ptr + 2 * offs,     mask = mask, other = 1.0).to(tl.float32)
        bq = tl.load(q_ptr + 2 * offs + 1, mask = mask, other = 1.0).to(tl.float32)

        if NEED_P:
            dap, dbp = _beta_kl_grad_p(ap, bp, aq, bq)
            tl.store(gp_ptr + 2 * offs,     go * dap, mask = mask)
            tl.store(gp_ptr + 2 * offs + 1, go * dbp, mask = mask)
        if NEED_Q:
            daq, dbq = _beta_kl_grad_q(ap, bp, aq, bq)
            tl.store(gq_ptr + 2 * offs,     go * daq, mask = mask)
            tl.store(gq_ptr + 2 * offs + 1, go * dbq, mask = mask)

    # 7. beta_stat: mean / mode / variance

    @triton.jit
    def _beta_stat_fwd_kernel(
        ab_ptr, low_ptr, scl_ptr, out_ptr,
        n_elems, action_dim, low_s, scale_s,
        STAT_MODE: tl.constexpr,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elems
        a = tl.load(ab_ptr + 2 * offs,     mask = mask, other = 1.0).to(tl.float32)
        b = tl.load(ab_ptr + 2 * offs + 1, mask = mask, other = 1.0).to(tl.float32)
        low   = _load_bound(offs, mask, action_dim, low_ptr, low_s,   PER_ACTION)
        scale = _load_bound(offs, mask, action_dim, scl_ptr, scale_s, PER_ACTION)

        if STAT_MODE == _STAT_MEAN:
            res = low + scale * (a / (a + b))
        elif STAT_MODE == _STAT_MODE:
            a1 = tl.maximum(a - 1.0, 0.0)
            b1 = tl.maximum(b - 1.0, 0.0)
            tot = a1 + b1
            safe_tot = tl.where(tot > 0.0, tot, 1.0)
            boundary = tl.where(a == b, 0.5, tl.where(a > b, 1.0, 0.0))
            u = tl.where(tot > 0.0, a1 / safe_tot, boundary)
            res = low + scale * u
        else:
            s = a + b
            res = (scale * scale) * (a * b) / (s * s * (s + 1.0))

        tl.store(out_ptr + offs, res, mask = mask)

    @triton.jit
    def _beta_stat_bwd_kernel(
        gout_ptr, ab_ptr, scl_ptr, gab_ptr,
        n_elems, action_dim, scale_s,
        STAT_MODE: tl.constexpr,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elems
        a = tl.load(ab_ptr + 2 * offs,     mask = mask, other = 1.0).to(tl.float32)
        b = tl.load(ab_ptr + 2 * offs + 1, mask = mask, other = 1.0).to(tl.float32)
        scale = _load_bound(offs, mask, action_dim, scl_ptr, scale_s, PER_ACTION)
        go = tl.load(gout_ptr + offs, mask = mask, other = 0.0).to(tl.float32)

        if STAT_MODE == _STAT_MEAN:
            s = a + b
            g = go * scale / (s * s)
            ga =  g * b
            gb = -g * a
        elif STAT_MODE == _STAT_MODE:
            a1 = tl.maximum(a - 1.0, 0.0)
            b1 = tl.maximum(b - 1.0, 0.0)
            tot = a1 + b1
            pos = tot > 0.0
            safe_tot = tl.where(pos, tot, 1.0)
            g = go * scale / (safe_tot * safe_tot)
            ga = tl.where(pos & (a > 1.0),  g * b1, 0.0)
            gb = tl.where(pos & (b > 1.0), -g * a1, 0.0)
        else:
            s = a + b
            denom = s * s * (s + 1.0)
            d_denom = s * (3.0 * s + 2.0)
            k = go * (scale * scale) / (denom * denom)
            ab = a * b
            ga = k * (b * denom - ab * d_denom)
            gb = k * (a * denom - ab * d_denom)

        tl.store(gab_ptr + 2 * offs,     ga, mask = mask)
        tl.store(gab_ptr + 2 * offs + 1, gb, mask = mask)

    # 8. beta_sample & beta_rsample (philox 4x32-10 + marsaglia-tsang + dual-number lentz)

    @triton.jit
    def _mul_hilo_u32(a, b_u64):
        prod = a.to(tl.uint64) * b_u64
        lo = (prod & 0xFFFFFFFF).to(tl.uint32)
        hi = (prod >> 32).to(tl.uint32)
        return hi, lo

    @triton.jit
    def _philox4x32_10(c0, c1, c2, c3, k0, k1):
        M0 = tl.full((), 0xD2511F53, dtype = tl.uint64)
        M1 = tl.full((), 0xCD9E8D57, dtype = tl.uint64)
        W0 = tl.full((), 0x9E3779B9, dtype = tl.uint64).to(tl.uint32)
        W1 = tl.full((), 0xBB67AE85, dtype = tl.uint64).to(tl.uint32)
        for _ in range(10):
            hi0, lo0 = _mul_hilo_u32(c0, M0)
            hi1, lo1 = _mul_hilo_u32(c2, M1)
            c0 = hi1 ^ c1 ^ k0
            c1 = lo1
            c2 = hi0 ^ c3 ^ k1
            c3 = lo0
            k0 = k0 + W0
            k1 = k1 + W1
        return c0, c1, c2, c3

    @triton.jit
    def _u32_to_open01(u):
        return ((u >> 8).to(tl.float32) + 0.5) * 5.960464477539063e-8

    @triton.jit
    def _sample_gamma_mt(alpha, k0, k1, id_lo, id_hi, stream, active):
        d = alpha - 0.3333333333333333
        c = tl.rsqrt(9.0 * d)
        done = ~active
        out = d
        step = tl.zeros(alpha.shape, dtype = tl.uint32)
        stream_u = tl.full(alpha.shape, stream, dtype = tl.uint32)

        it = tl.full((), 0, dtype = tl.int32)
        keep = tl.sum((~done).to(tl.int32)) > 0
        while keep:
            r0, r1, r2, _ = _philox4x32_10(id_lo, id_hi, stream_u, step, k0, k1)
            step = step + 1
            u1 = _u32_to_open01(r0)
            u2 = _u32_to_open01(r1)
            z = tl.sqrt(-2.0 * tl.log(u1)) * tl.cos(6.283185307179586 * u2)
            w = 1.0 + c * z
            v = w * w * w
            u = _u32_to_open01(r2)
            z2 = z * z
            fast_ok = u < (1.0 - 0.0331 * z2 * z2)
            safe_v = tl.where(w > 0.0, v, 1.0)
            slow_ok = tl.log(u) < (0.5 * z2 + d * (1.0 - safe_v + tl.log(safe_v)))
            accept = (~done) & (w > 0.0) & (fast_ok | slow_ok)
            out = tl.where(accept, d * v, out)
            done = done | accept
            it = it + 1
            keep = (it < 64) & (tl.sum((~done).to(tl.int32)) > 0)

        return out

    @triton.jit
    def _beta_sample_fwd_kernel(
        ab_ptr, key_ptr, low_ptr, scl_ptr, out_ptr, unit_ptr,
        n_total, n_dist, action_dim, low_s, scale_s, finfo_tiny, max_hi,
        WRITE_UNIT: tl.constexpr,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_total
        d = offs % n_dist
        a = tl.load(ab_ptr + 2 * d,     mask = mask, other = 2.0).to(tl.float32)
        b = tl.load(ab_ptr + 2 * d + 1, mask = mask, other = 2.0).to(tl.float32)

        k0 = tl.load(key_ptr + 0).to(tl.uint32)
        k1 = tl.load(key_ptr + 1).to(tl.uint32)
        id_lo = (offs & 0xFFFFFFFF).to(tl.uint32)
        id_hi = (offs >> 32).to(tl.uint32)

        a_lt = a < 1.0
        b_lt = b < 1.0
        a_eff = tl.where(a_lt, a + 1.0, a)
        b_eff = tl.where(b_lt, b + 1.0, b)

        g1 = _sample_gamma_mt(a_eff, k0, k1, id_lo, id_hi, 0, mask)
        g2 = _sample_gamma_mt(b_eff, k0, k1, id_lo, id_hi, 1, mask)

        need_boost = a_lt | b_lt
        u_lin = g1 / (g1 + g2)

        if tl.sum((mask & need_boost).to(tl.int32)) > 0:
            zero_u = tl.zeros([BLOCK_N], dtype = tl.uint32)
            s2 = tl.full([BLOCK_N], 2, dtype = tl.uint32)
            rb0, rb1, _, _ = _philox4x32_10(id_lo, id_hi, s2, zero_u, k0, k1)
            lg1 = tl.log(tl.maximum(g1, 1.17549435e-38)) + tl.where(a_lt, tl.log(_u32_to_open01(rb0)) / a, 0.0)
            lg2 = tl.log(tl.maximum(g2, 1.17549435e-38)) + tl.where(b_lt, tl.log(_u32_to_open01(rb1)) / b, 0.0)
            u = tl.where(need_boost, _sigmoid(lg1 - lg2), u_lin)
        else:
            u = u_lin

        u = _clamp(u, finfo_tiny, max_hi)
        low   = _load_bound(offs, mask, action_dim, low_ptr, low_s,   PER_ACTION)
        scale = _load_bound(offs, mask, action_dim, scl_ptr, scale_s, PER_ACTION)

        tl.store(out_ptr + offs, low + scale * u, mask = mask)
        if WRITE_UNIT:
            tl.store(unit_ptr + offs, u, mask = mask)

    @triton.jit
    def _lentz_dual_step(d, d_a, d_b, f, f_a, f_b, C, C_a, C_b, D, D_a, D_b):
        tiny = 1e-30
        t = 1.0 + d * D
        t_a = d_a * D + d * D_a
        t_b = d_b * D + d * D_b
        t = tl.where(tl.abs(t) < tiny, tiny, t)
        inv_t = 1.0 / t
        D_new = inv_t
        D_a_new = -t_a * inv_t * inv_t
        D_b_new = -t_b * inv_t * inv_t

        Cs = tl.where(tl.abs(C) < tiny, tiny, C)
        inv_C = 1.0 / Cs
        C_new = 1.0 + d * inv_C
        C_a_new = (d_a - d * C_a * inv_C) * inv_C
        C_b_new = (d_b - d * C_b * inv_C) * inv_C

        del_v = C_new * D_new
        del_a = C_a_new * D_new + C_new * D_a_new
        del_b = C_b_new * D_new + C_new * D_b_new
        f_a_new = f_a * del_v + f * del_a
        f_b_new = f_b * del_v + f * del_b
        f_new = f * del_v
        return f_new, f_a_new, f_b_new, C_new, C_a_new, C_b_new, D_new, D_a_new, D_b_new, del_v, del_a, del_b

    @triton.jit
    def _beta_implicit_grad(x_in, a_in, b_in, active):
        valid = active & (x_in > 0.0) & (x_in < 1.0)
        is_asymp = valid & (a_in > 1000.0) & (b_in > 1000.0)
        need_cf = valid & (~is_asymp)

        # o(1) gaussian asymptotic branch for very large concentrations
        sa = a_in + b_in
        inv_s = 1.0 / sa
        mu = a_in * inv_s
        half_dx = 0.5 * (x_in - mu)
        common = 2.0 * inv_s + 1.0 / (sa + 1.0)
        da_asymp = b_in * inv_s * inv_s + half_dx * (1.0 / a_in - common)
        db_asymp = -a_in * inv_s * inv_s + half_dx * (1.0 / b_in - common)

        # dual-number lentz continued fraction branch
        swapped = x_in > (a_in + 1.0) / (a_in + b_in + 2.0)
        x = tl.where(need_cf, tl.where(swapped, 1.0 - x_in, x_in), 0.25)
        a = tl.where(need_cf, tl.where(swapped, b_in, a_in), 2.0)
        b = tl.where(need_cf, tl.where(swapped, a_in, b_in), 2.0)

        tiny = 1e-30
        qab = a + b
        qap = a + 1.0
        d1 = -qab * x / qap
        d1_a = -x * (qap - qab) / (qap * qap)
        d1_b = -x / qap

        t = 1.0 + d1
        t = tl.where(tl.abs(t) < tiny, tiny, t)
        inv_t = 1.0 / t
        D = inv_t
        D_a = -d1_a * inv_t * inv_t
        D_b = -d1_b * inv_t * inv_t
        C = tl.full(x.shape, 1.0, dtype = tl.float32)
        C_a = tl.zeros(x.shape, dtype = tl.float32)
        C_b = tl.zeros(x.shape, dtype = tl.float32)
        f = D
        f_a = D_a
        f_b = D_b

        done = ~need_cf
        m = tl.full((), 1, dtype = tl.int32)
        keep = tl.sum((~done).to(tl.int32)) > 0
        while keep:
            mf = m.to(tl.float32)
            m2 = 2.0 * mf

            q1 = a + m2 - 1.0
            q2 = a + m2
            d_e = mf * (b - mf) * x / (q1 * q2)
            d_ea = -d_e * (1.0 / q1 + 1.0 / q2)
            d_eb = mf * x / (q1 * q2)
            fn, fan, fbn, Cn, Can, Cbn, Dn, Dan, Dbn, dv1, da1, db1 = _lentz_dual_step(
                d_e, d_ea, d_eb, f, f_a, f_b, C, C_a, C_b, D, D_a, D_b
            )
            f = tl.where(done, f, fn); f_a = tl.where(done, f_a, fan); f_b = tl.where(done, f_b, fbn)
            C = tl.where(done, C, Cn); C_a = tl.where(done, C_a, Can); C_b = tl.where(done, C_b, Cbn)
            D = tl.where(done, D, Dn); D_a = tl.where(done, D_a, Dan); D_b = tl.where(done, D_b, Dbn)

            n1 = a + mf
            n2 = a + b + mf
            q1 = a + m2
            q2 = a + m2 + 1.0
            d_o = -(n1 * n2 * x) / (q1 * q2)
            d_oa = d_o * (1.0 / n1 + 1.0 / n2 - 1.0 / q1 - 1.0 / q2)
            d_ob = d_o / n2
            fn, fan, fbn, Cn, Can, Cbn, Dn, Dan, Dbn, dv2, da2, db2 = _lentz_dual_step(
                d_o, d_oa, d_ob, f, f_a, f_b, C, C_a, C_b, D, D_a, D_b
            )
            f = tl.where(done, f, fn); f_a = tl.where(done, f_a, fan); f_b = tl.where(done, f_b, fbn)
            C = tl.where(done, C, Cn); C_a = tl.where(done, C_a, Can); C_b = tl.where(done, C_b, Cbn)
            D = tl.where(done, D, Dn); D_a = tl.where(done, D_a, Dan); D_b = tl.where(done, D_b, Dbn)

            conv = (
                (tl.abs(dv1 - 1.0) < 1e-6)
                & (tl.abs(dv2 - 1.0) < 1e-6)
                & ((tl.abs(da1) + tl.abs(da2)) < 1e-6 * (tl.abs(f_a) + 1e-6))
                & ((tl.abs(db1) + tl.abs(db2)) < 1e-6 * (tl.abs(f_b) + 1e-6))
            )
            done = done | conv
            m = m + 1
            keep = (m <= 128) & (tl.sum((~done).to(tl.int32)) > 0)

        pref = x * (1.0 - x) / a
        psi_s = _digamma(a + b)
        da = -pref * (f * (tl.log(x) - _digamma(a) + psi_s - 1.0 / a) + f_a)
        db = -pref * (f * (_log1p(-x) - _digamma(b) + psi_s) + f_b)

        da_cf = tl.where(swapped, -db, da)
        db_cf = tl.where(swapped, -da, db)

        dx_da = tl.where(valid, tl.where(is_asymp, da_asymp, da_cf), 0.0)
        dx_db = tl.where(valid, tl.where(is_asymp, db_asymp, db_cf), 0.0)
        return dx_da, dx_db

    @triton.jit
    def _beta_rsample_bwd_kernel(
        gout_ptr, ab_ptr, unit_ptr, scl_ptr, gab_ptr,
        n_dist, n_k, action_dim, scale_s,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        d = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = d < n_dist
        a = tl.load(ab_ptr + 2 * d,     mask = mask, other = 2.0).to(tl.float32)
        b = tl.load(ab_ptr + 2 * d + 1, mask = mask, other = 2.0).to(tl.float32)
        scale = _load_bound(d, mask, action_dim, scl_ptr, scale_s, PER_ACTION)

        acc_a = tl.zeros([BLOCK_N], dtype = tl.float32)
        acc_b = tl.zeros([BLOCK_N], dtype = tl.float32)
        for k in range(0, n_k):
            idx = k * n_dist + d
            go = tl.load(gout_ptr + idx, mask = mask, other = 0.0).to(tl.float32) * scale
            u  = tl.load(unit_ptr + idx, mask = mask, other = 0.5).to(tl.float32)
            dx_da, dx_db = _beta_implicit_grad(u, a, b, mask)
            acc_a += go * dx_da
            acc_b += go * dx_db

        tl.store(gab_ptr + 2 * d,     acc_a, mask = mask)
        tl.store(gab_ptr + 2 * d + 1, acc_b, mask = mask)

    @triton.jit
    def _beta_rsample_bwd_flat_kernel(
        gout_ptr, ab_ptr, unit_ptr, scl_ptr, gab_ptr,
        n_total, n_dist, action_dim, scale_s,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        idx = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = idx < n_total
        d = idx % n_dist
        a = tl.load(ab_ptr + 2 * d,     mask = mask, other = 2.0).to(tl.float32)
        b = tl.load(ab_ptr + 2 * d + 1, mask = mask, other = 2.0).to(tl.float32)
        scale = _load_bound(d, mask, action_dim, scl_ptr, scale_s, PER_ACTION)
        go = tl.load(gout_ptr + idx, mask = mask, other = 0.0).to(tl.float32) * scale
        u  = tl.load(unit_ptr + idx, mask = mask, other = 0.5).to(tl.float32)
        dx_da, dx_db = _beta_implicit_grad(u, a, b, mask)
        tl.store(gab_ptr + 2 * idx,     go * dx_da, mask = mask)
        tl.store(gab_ptr + 2 * idx + 1, go * dx_db, mask = mask)

    # 9. out_of_bounds_loss

    @triton.jit
    def _eval_oob(act, tl_v, th_v, sc_v, overshoot, LOSS_MODE: tl.constexpr, HAS_OVERSHOOT: tl.constexpr):
        if HAS_OVERSHOOT:
            act = sc_v + (act - sc_v) * (1.0 + overshoot)
        ex = tl.abs(act - _clamp(act, tl_v, th_v))
        if LOSS_MODE == _BOUNDS_MSE:
            return ex * ex
        return tl.where(ex < 1.0, 0.5 * ex * ex, ex - 0.5)

    @triton.jit
    def _out_of_bounds_fwd_kernel(
        act_ptr, tlow_ptr, tscl_ptr, slow_ptr, sscl_ptr, out_ptr,
        num_rows, action_dim, t_low_s, t_high_s, s_center_s, overshoot,
        LOSS_MODE: tl.constexpr,
        HAS_OVERSHOOT: tl.constexpr,
        FUSE_SUM: tl.constexpr,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < num_rows

        if FUSE_SUM:
            acc = tl.zeros([BLOCK_N], dtype = tl.float32)
            for j in range(0, action_dim):
                act = tl.load(act_ptr + offs * action_dim + j, mask = mask, other = 0.0).to(tl.float32)
                if PER_ACTION:
                    tl_v = tl.load(tlow_ptr + j).to(tl.float32)
                    th_v = tl_v + tl.load(tscl_ptr + j).to(tl.float32)
                    sc_v = tl.load(slow_ptr + j).to(tl.float32) + 0.5 * tl.load(sscl_ptr + j).to(tl.float32)
                else:
                    tl_v, th_v, sc_v = t_low_s, t_high_s, s_center_s
                acc += _eval_oob(act, tl_v, th_v, sc_v, overshoot, LOSS_MODE, HAS_OVERSHOOT)
            tl.store(out_ptr + offs, acc, mask = mask)
        else:
            act = tl.load(act_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
            if PER_ACTION:
                j = offs % action_dim
                tl_v = tl.load(tlow_ptr + j, mask = mask, other = 0.0).to(tl.float32)
                th_v = tl_v + tl.load(tscl_ptr + j, mask = mask, other = 1.0).to(tl.float32)
                sc_v = tl.load(slow_ptr + j, mask = mask, other = 0.0).to(tl.float32) + 0.5 * tl.load(sscl_ptr + j, mask = mask, other = 1.0).to(tl.float32)
            else:
                tl_v, th_v, sc_v = t_low_s, t_high_s, s_center_s
            tl.store(out_ptr + offs, _eval_oob(act, tl_v, th_v, sc_v, overshoot, LOSS_MODE, HAS_OVERSHOOT), mask = mask)

    @triton.jit
    def _out_of_bounds_bwd_kernel(
        gout_ptr, act_ptr, tlow_ptr, tscl_ptr, slow_ptr, sscl_ptr, gact_ptr,
        n_elems, action_dim, t_low_s, t_high_s, s_center_s, overshoot,
        LOSS_MODE: tl.constexpr,
        HAS_OVERSHOOT: tl.constexpr,
        FUSE_SUM: tl.constexpr,
        PER_ACTION: tl.constexpr,
        BLOCK_N: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elems
        go_idx = (offs // action_dim) if FUSE_SUM else offs
        go = tl.load(gout_ptr + go_idx, mask = mask, other = 0.0).to(tl.float32)
        act_raw = tl.load(act_ptr + offs, mask = mask, other = 0.0).to(tl.float32)

        if PER_ACTION:
            j = offs % action_dim
            tl_v = tl.load(tlow_ptr + j, mask = mask, other = 0.0).to(tl.float32)
            th_v = tl_v + tl.load(tscl_ptr + j, mask = mask, other = 1.0).to(tl.float32)
            sc_v = tl.load(slow_ptr + j, mask = mask, other = 0.0).to(tl.float32) + 0.5 * tl.load(sscl_ptr + j, mask = mask, other = 1.0).to(tl.float32)
        else:
            tl_v, th_v, sc_v = t_low_s, t_high_s, s_center_s

        stretch = (1.0 + overshoot) if HAS_OVERSHOOT else 1.0
        act = (sc_v + (act_raw - sc_v) * stretch) if HAS_OVERSHOOT else act_raw

        diff = tl.where(act > th_v, act - th_v, tl.where(act < tl_v, act - tl_v, 0.0))
        ex = tl.abs(diff)
        dloss = (2.0 * ex) if (LOSS_MODE == _BOUNDS_MSE) else tl.where(ex < 1.0, ex, 1.0)
        d_ex = tl.where(ex > 0.0, tl.where(diff > 0.0, dloss, -dloss), 0.0)
        tl.store(gact_ptr + offs, go * d_ex * stretch, mask = mask)

# backend launchers

def _triton_leaky_tanh_fwd(x: Tensor) -> Tensor:
    out = torch.empty_like(x)
    launch_1d(_leaky_tanh_fwd_kernel, x.numel(), x, out, x.numel())
    return out

def _triton_leaky_tanh_bwd(grad_out: Tensor, y: Tensor, leak: float) -> Tensor:
    grad_in = torch.empty_like(y)
    launch_1d(_leaky_tanh_bwd_kernel, y.numel(), grad_out, y, grad_in, y.numel(), float(leak))
    return grad_in

def _triton_params_transform_fwd(params: Tensor, spec: TransformSpec):
    dev = params.device
    batch_shape = params.shape[:-1]
    b = spec.bounds

    out0 = torch.empty_like(params) if spec.out_mode == OUT_AB else torch.empty(batch_shape, device = dev, dtype = torch.float32)
    out1 = torch.empty(batch_shape, device = dev, dtype = torch.float32) if spec.out_mode == OUT_TRANSFORMED else dummy_buf(dev)

    launch_1d(
        _params_transform_fwd_kernel, spec.num_elems,
        params, b.low_buf, b.scale_buf, b.unit_eps_buf, out0, out1,
        spec.num_elems, spec.action_dim,
        spec.raw_init_conc, spec.min_conc, spec.temperature,
        spec.clamp_lo, spec.clamp_hi, spec.eps, spec.max_floor,
        spec.finfo_tiny, spec.max_hi, b.low_s, b.scale_s, b.unit_eps_s,
        OUT_MODE = spec.out_mode, SQUASH_MODE = spec.squash_mode, POS_MODE = spec.pos_mode,
        ALPHA_BETA = bool(spec.flags & FLAG_ALPHA_BETA),
        HAS_CLAMP = bool(spec.flags & FLAG_HAS_CLAMP_EXP),
        UNIMODAL = bool(spec.flags & FLAG_UNIMODAL),
        HAS_MAX_FLOOR = bool(spec.flags & FLAG_HAS_MAX_FLOOR),
        PER_ACTION = b.per_action
    )
    return (out0, out1) if spec.out_mode == OUT_TRANSFORMED else out0

def _triton_params_transform_bwd(g0: Tensor, g1: Tensor, params: Tensor, spec: TransformSpec, need_flags: int) -> Tensor:
    grad_p = torch.empty_like(params)
    b = spec.bounds

    launch_1d(
        _params_transform_bwd_kernel, spec.num_elems,
        g0, g1, params, b.scale_buf, b.unit_eps_buf, grad_p,
        spec.num_elems, spec.action_dim,
        spec.leak, spec.raw_init_conc, spec.min_conc, spec.temperature,
        spec.clamp_lo, spec.clamp_hi, spec.eps, spec.max_floor,
        spec.finfo_tiny, spec.max_hi, b.scale_s, b.unit_eps_s,
        OUT_MODE = spec.out_mode, SQUASH_MODE = spec.squash_mode, POS_MODE = spec.pos_mode,
        ALPHA_BETA = bool(spec.flags & FLAG_ALPHA_BETA),
        HAS_CLAMP = bool(spec.flags & FLAG_HAS_CLAMP_EXP),
        UNIMODAL = bool(spec.flags & FLAG_UNIMODAL),
        HAS_MAX_FLOOR = bool(spec.flags & FLAG_HAS_MAX_FLOOR),
        DETACH_UNIMODAL = bool(spec.flags & FLAG_DETACH_UNIMODAL),
        PER_ACTION = b.per_action,
        NEED_0 = bool(need_flags & BWD_NEED_0),
        NEED_1 = bool(need_flags & BWD_NEED_1)
    )
    return grad_p

def _triton_to_concentrations_fwd(unit_mean: Tensor, conc: Tensor, spec: ConcSpec) -> Tensor:
    ab = torch.empty((*unit_mean.shape, 2), device = unit_mean.device, dtype = torch.float32)
    b = spec.bounds

    launch_1d(
        _to_concentrations_fwd_kernel, spec.num_elems,
        unit_mean, conc, b.unit_eps_buf, ab,
        spec.num_elems, spec.action_dim, spec.eps, spec.max_floor, spec.finfo_tiny, spec.max_hi, b.unit_eps_s,
        UNIMODAL = bool(spec.flags & FLAG_UNIMODAL),
        HAS_MAX_FLOOR = bool(spec.flags & FLAG_HAS_MAX_FLOOR),
        CLAMP_MEAN = bool(spec.flags & FLAG_CLAMP_MEAN),
        PER_ACTION = b.per_action
    )
    return ab

def _triton_to_concentrations_bwd(
    grad_ab: Tensor, unit_mean: Tensor, conc: Tensor, spec: ConcSpec, need_um: bool, need_c: bool
) -> tuple[Tensor | None, Tensor | None]:
    dev = unit_mean.device
    b = spec.bounds
    gum = torch.empty_like(unit_mean) if need_um else dummy_buf(dev)
    gc = torch.empty_like(conc) if need_c else dummy_buf(dev)

    launch_1d(
        _to_concentrations_bwd_kernel, spec.num_elems,
        grad_ab, unit_mean, conc, b.unit_eps_buf, gum, gc,
        spec.num_elems, spec.action_dim, spec.eps, spec.max_floor, spec.finfo_tiny, spec.max_hi, b.unit_eps_s,
        UNIMODAL = bool(spec.flags & FLAG_UNIMODAL),
        HAS_MAX_FLOOR = bool(spec.flags & FLAG_HAS_MAX_FLOOR),
        DETACH_UNIMODAL = bool(spec.flags & FLAG_DETACH_UNIMODAL),
        CLAMP_MEAN = bool(spec.flags & FLAG_CLAMP_MEAN),
        PER_ACTION = b.per_action,
        NEED_UM = need_um, NEED_C = need_c
    )
    return (gum if need_um else None), (gc if need_c else None)

def _triton_beta_log_prob_fwd(ab: Tensor, value: Tensor, spec: LogProbSpec) -> Tensor:
    out = torch.empty(spec.num_rows, device = ab.device, dtype = torch.float32)
    b = spec.bounds

    launch_1d(
        _beta_log_prob_fwd_kernel, spec.num_rows,
        ab, value, b.low_buf, b.scale_buf, b.unit_eps_buf, b.log_scale_buf, out,
        spec.num_rows, spec.n_dist, spec.action_dim,
        b.low_s, b.scale_s, b.unit_eps_s, b.log_scale_s, spec.finfo_tiny, spec.max_hi,
        max_block = 256 if spec.fuse_sum else 1024,
        FUSE_SUM = spec.fuse_sum, PER_ACTION = b.per_action
    )
    return out

def _triton_beta_log_prob_bwd(
    grad_out: Tensor, ab: Tensor, value: Tensor, spec: LogProbSpec, need_ab: bool, need_val: bool
) -> tuple[Tensor | None, Tensor | None]:
    dev = ab.device
    b = spec.bounds
    n_k = spec.n_total // spec.n_dist
    grad_val = torch.empty_like(value) if need_val else dummy_buf(dev)

    if n_k > 64 or not need_ab:
        grad_ab_part = torch.empty((n_k, spec.n_dist, 2), device = dev, dtype = torch.float32) if need_ab else dummy_buf(dev)
        launch_1d(
            _beta_log_prob_bwd_flat_kernel, spec.n_total,
            grad_out, ab, value, b.low_buf, b.scale_buf, b.unit_eps_buf, grad_ab_part, grad_val,
            spec.n_total, spec.n_dist, spec.action_dim,
            b.low_s, b.scale_s, b.unit_eps_s, spec.finfo_tiny, spec.max_hi,
            max_block = 512,
            FUSE_SUM = spec.fuse_sum, PER_ACTION = b.per_action, NEED_AB = need_ab, NEED_VAL = need_val
        )
        return (grad_ab_part.sum(dim = 0) if need_ab else None), (grad_val if need_val else None)

    grad_ab = torch.empty_like(ab)
    launch_1d(
        _beta_log_prob_bwd_ab_kernel, spec.n_dist,
        grad_out, ab, value, b.low_buf, b.scale_buf, b.unit_eps_buf, grad_ab, grad_val,
        spec.n_dist, n_k, spec.action_dim,
        b.low_s, b.scale_s, b.unit_eps_s, spec.finfo_tiny, spec.max_hi,
        max_block = 512,
        FUSE_SUM = spec.fuse_sum, PER_ACTION = b.per_action, NEED_AB = True, NEED_VAL = need_val
    )
    return grad_ab, (grad_val if need_val else None)

def _triton_beta_entropy_fwd(ab: Tensor, spec: EntropySpec) -> Tensor:
    out = torch.empty(spec.num_rows, device = ab.device, dtype = torch.float32)
    b = spec.bounds

    launch_1d(
        _beta_entropy_fwd_kernel, spec.num_rows,
        ab, b.log_scale_buf, out, spec.num_rows, spec.action_dim, b.log_scale_s, spec.finfo_tiny,
        max_block = 256,
        FUSE_SUM = spec.fuse_sum,
        DETACH_MEAN = bool(spec.flags & FLAG_DETACH_MEAN),
        INCLUDE_LS = bool(spec.flags & FLAG_INCLUDE_LOG_SCALE),
        NEGATE = bool(spec.flags & FLAG_NEGATE),
        PER_ACTION = b.per_action
    )
    return out

def _triton_beta_entropy_bwd(grad_out: Tensor, ab: Tensor, spec: EntropySpec) -> Tensor:
    grad_ab = torch.empty_like(ab)
    launch_1d(
        _beta_entropy_bwd_kernel, spec.n_elems,
        grad_out, ab, grad_ab, spec.n_elems, spec.action_dim, spec.finfo_tiny,
        max_block = 512,
        FUSE_SUM = spec.fuse_sum,
        DETACH_MEAN = bool(spec.flags & FLAG_DETACH_MEAN),
        NEGATE = bool(spec.flags & FLAG_NEGATE)
    )
    return grad_ab

def _triton_beta_kl_fwd(ab_p: Tensor, ab_q: Tensor, spec: KLSpec) -> Tensor:
    out = torch.empty(spec.num_rows, device = ab_p.device, dtype = torch.float32)
    launch_1d(
        _beta_kl_fwd_kernel, spec.num_rows,
        ab_p, ab_q, out, spec.num_rows, spec.action_dim,
        max_block = 256, FUSE_SUM = spec.fuse_sum
    )
    return out

def _triton_beta_kl_bwd(
    grad_out: Tensor, ab_p: Tensor, ab_q: Tensor, spec: KLSpec, need_p: bool, need_q: bool
) -> tuple[Tensor | None, Tensor | None]:
    dev = ab_p.device
    gp = torch.empty_like(ab_p) if need_p else dummy_buf(dev)
    gq = torch.empty_like(ab_q) if need_q else dummy_buf(dev)
    launch_1d(
        _beta_kl_bwd_kernel, spec.n_elems,
        grad_out, ab_p, ab_q, gp, gq, spec.n_elems, spec.action_dim,
        max_block = 512, FUSE_SUM = spec.fuse_sum, NEED_P = need_p, NEED_Q = need_q
    )
    return (gp if need_p else None), (gq if need_q else None)

def _triton_beta_stat_fwd(ab: Tensor, spec: StatSpec) -> Tensor:
    out = torch.empty(spec.n_elems, device = ab.device, dtype = torch.float32)
    b = spec.bounds

    launch_1d(
        _beta_stat_fwd_kernel, spec.n_elems,
        ab, b.low_buf, b.scale_buf, out, spec.n_elems, spec.action_dim, b.low_s, b.scale_s,
        STAT_MODE = spec.stat_mode, PER_ACTION = b.per_action
    )
    return out

def _triton_beta_stat_bwd(grad_out: Tensor, ab: Tensor, spec: StatSpec) -> Tensor:
    grad_ab = torch.empty_like(ab)
    b = spec.bounds

    launch_1d(
        _beta_stat_bwd_kernel, spec.n_elems,
        grad_out, ab, b.scale_buf, grad_ab, spec.n_elems, spec.action_dim, b.scale_s,
        STAT_MODE = spec.stat_mode, PER_ACTION = b.per_action
    )
    return grad_ab

def _triton_beta_sample_fwd(ab: Tensor, rng_key: Tensor, spec: SampleSpec, need_unit: bool) -> tuple[Tensor, Tensor]:
    dev = ab.device
    b = spec.bounds
    out = torch.empty(spec.n_total, device = dev, dtype = torch.float32)
    unit = torch.empty(spec.n_total, device = dev, dtype = torch.float32) if need_unit else dummy_buf(dev)

    launch_1d(
        _beta_sample_fwd_kernel, spec.n_total,
        ab, rng_key, b.low_buf, b.scale_buf, out, unit,
        spec.n_total, spec.n_dist, spec.action_dim, b.low_s, b.scale_s, spec.finfo_tiny, spec.max_hi,
        max_block = 256, WRITE_UNIT = need_unit, PER_ACTION = b.per_action
    )
    return out, unit

def _triton_beta_rsample_bwd(grad_out: Tensor, ab: Tensor, unit_samples: Tensor, spec: SampleSpec) -> Tensor:
    n_k = spec.n_total // spec.n_dist
    b = spec.bounds

    if n_k > 32:
        grad_part = torch.empty((n_k, spec.n_dist, 2), device = ab.device, dtype = torch.float32)
        launch_1d(
            _beta_rsample_bwd_flat_kernel, spec.n_total,
            grad_out, ab, unit_samples, b.scale_buf, grad_part,
            spec.n_total, spec.n_dist, spec.action_dim, b.scale_s,
            max_block = 128, PER_ACTION = b.per_action
        )
        return grad_part.sum(dim = 0)

    grad_ab = torch.empty_like(ab)
    launch_1d(
        _beta_rsample_bwd_kernel, spec.n_dist,
        grad_out, ab, unit_samples, b.scale_buf, grad_ab,
        spec.n_dist, n_k, spec.action_dim, b.scale_s,
        max_block = 128, PER_ACTION = b.per_action
    )
    return grad_ab

def _triton_out_of_bounds_fwd(action: Tensor, spec: OutOfBoundsSpec) -> Tensor:
    out = torch.empty(spec.num_rows, device = action.device, dtype = torch.float32)
    tb = spec.target_bounds
    sb = spec.self_bounds

    launch_1d(
        _out_of_bounds_fwd_kernel, spec.num_rows,
        action, tb.low_buf, tb.scale_buf, sb.low_buf, sb.scale_buf, out,
        spec.num_rows, spec.action_dim, *spec.p0,
        max_block = 256 if spec.fuse_sum else 1024,
        LOSS_MODE = spec.loss_mode,
        HAS_OVERSHOOT = bool(spec.flags & FLAG_HAS_OVERSHOOT),
        FUSE_SUM = spec.fuse_sum, PER_ACTION = tb.per_action
    )
    return out

def _triton_out_of_bounds_bwd(grad_out: Tensor, action: Tensor, spec: OutOfBoundsSpec) -> Tensor:
    grad_act = torch.empty_like(action)
    tb = spec.target_bounds
    sb = spec.self_bounds

    launch_1d(
        _out_of_bounds_bwd_kernel, spec.n_elems,
        grad_out, action, tb.low_buf, tb.scale_buf, sb.low_buf, sb.scale_buf, grad_act,
        spec.n_elems, spec.action_dim, *spec.p0,
        LOSS_MODE = spec.loss_mode,
        HAS_OVERSHOOT = bool(spec.flags & FLAG_HAS_OVERSHOOT),
        FUSE_SUM = spec.fuse_sum, PER_ACTION = tb.per_action
    )
    return grad_act

TRITON_BACKEND = KernelBackend(
    leaky_tanh_fwd = _triton_leaky_tanh_fwd,
    leaky_tanh_bwd = _triton_leaky_tanh_bwd,
    params_transform_fwd = _triton_params_transform_fwd,
    params_transform_bwd = _triton_params_transform_bwd,
    to_concentrations_fwd = _triton_to_concentrations_fwd,
    to_concentrations_bwd = _triton_to_concentrations_bwd,
    beta_log_prob_fwd = _triton_beta_log_prob_fwd,
    beta_log_prob_bwd = _triton_beta_log_prob_bwd,
    beta_entropy_fwd = _triton_beta_entropy_fwd,
    beta_entropy_bwd = _triton_beta_entropy_bwd,
    beta_kl_fwd = _triton_beta_kl_fwd,
    beta_kl_bwd = _triton_beta_kl_bwd,
    beta_stat_fwd = _triton_beta_stat_fwd,
    beta_stat_bwd = _triton_beta_stat_bwd,
    beta_sample_fwd = _triton_beta_sample_fwd,
    beta_rsample_bwd = _triton_beta_rsample_bwd,
    out_of_bounds_fwd = _triton_out_of_bounds_fwd,
    out_of_bounds_bwd = _triton_out_of_bounds_bwd
)

# public api & backend dispatch aliases

_ops = make_beta_ops(TRITON_BACKEND, 'triton')

triton_leaky_tanh            = _ops['leaky_tanh']
triton_params_to_transformed = _ops['params_to_transformed']
triton_params_to_ab          = _ops['params_to_ab']
triton_params_to_mean        = _ops['params_to_mean']
triton_to_concentrations     = _ops['to_concentrations']
triton_beta_log_prob         = _ops['beta_log_prob']
triton_beta_entropy          = _ops['beta_entropy']
triton_beta_kl               = _ops['beta_kl']
triton_beta_mean             = _ops['beta_mean']
triton_beta_mode             = _ops['beta_mode']
triton_beta_variance         = _ops['beta_variance']
triton_beta_sample           = _ops['beta_sample']
triton_beta_rsample          = _ops['beta_rsample']
triton_out_of_bounds_loss    = _ops['out_of_bounds_loss']

can_use               = can_use_triton
leaky_tanh            = triton_leaky_tanh
params_to_transformed = triton_params_to_transformed
params_to_ab          = triton_params_to_ab
params_to_mean        = triton_params_to_mean
to_concentrations     = triton_to_concentrations
beta_log_prob         = triton_beta_log_prob
beta_entropy          = triton_beta_entropy
beta_kl               = triton_beta_kl
beta_mean             = triton_beta_mean
beta_mode             = triton_beta_mode
beta_variance         = triton_beta_variance
beta_sample           = triton_beta_sample
beta_rsample          = triton_beta_rsample
out_of_bounds_loss    = triton_out_of_bounds_loss
