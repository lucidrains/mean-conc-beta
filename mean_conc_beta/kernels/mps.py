"""
fused metal / mps kernels for mean-conc-beta

covers leaky_tanh, raw parameter transforms (mean-conc and alpha-beta, all squash / pos_fn /
unimodal modes), concentrations, log_prob, non-negative entropy / kl_uniform / kl_divergence
(yang et al. 2026), mean / mode / variance, philox marsaglia-tsang sampling with exact
dual-number lentz implicit reparameterization gradients, and out_of_bounds_loss
"""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from mean_conc_beta.kernels.common import (
    OUT_AB,
    OUT_MEAN,
    OUT_TRANSFORMED,
    ConcSpec,
    EntropySpec,
    KernelBackend,
    KLSpec,
    LogProbSpec,
    OutOfBoundsSpec,
    SampleSpec,
    StatSpec,
    TransformSpec,
    bwd_need_flags,
    dummy_buf,
    make_beta_ops,
    tensors_compatible,
)

# availability & grid selection

def is_mps_kernel_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def can_use_mps(*tensors: Tensor | None) -> bool:
    return is_mps_kernel_available() and tensors_compatible('mps', tensors)

def launch_1d(fn, n: int, *args):
    fn(*args, threads = (n,), group_size = (min(256, max(1, n)),))

# metal shaders

METAL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

#define SQUASH_TANH       0u
#define SQUASH_SOFTSIGN   1u
#define SQUASH_ALGEBRAIC  2u
#define SQUASH_LEAKY_TANH 3u

#define POS_EXP      0u
#define POS_SOFTPLUS 1u
#define POS_ELU      2u

#define OUT_TRANSFORMED 0u
#define OUT_AB          1u
#define OUT_MEAN        2u

#define STAT_MEAN     0u
#define STAT_MODE     1u
#define STAT_VARIANCE 2u

#define BOUNDS_MSE   0u
#define BOUNDS_HUBER 1u

#define FLAG_ALPHA_BETA        (1u << 0u)
#define FLAG_HAS_CLAMP_EXP     (1u << 1u)
#define FLAG_UNIMODAL          (1u << 2u)
#define FLAG_HAS_MAX_FLOOR     (1u << 3u)
#define FLAG_DETACH_UNIMODAL   (1u << 4u)
#define FLAG_PER_ACTION_BOUNDS (1u << 5u)
#define FLAG_DETACH_MEAN       (1u << 6u)
#define FLAG_INCLUDE_LOG_SCALE (1u << 7u)
#define FLAG_NEGATE            (1u << 8u)
#define FLAG_HAS_OVERSHOOT     (1u << 9u)
#define FLAG_CLAMP_MEAN        (1u << 10u)
#define FLAG_SUM_ACTION_DIM    (1u << 11u)

#define BWD_NEED_0 (1u << 0u)
#define BWD_NEED_1 (1u << 1u)

// scalar math helpers

inline float sigmoid_f(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
    float ex = exp(x);
    return ex / (1.0f + ex);
}

inline float tanh_safe(float x) {
    if (fabs(x) >= 10.0f) return (x > 0.0f) ? 1.0f : -1.0f;
    return tanh(x);
}

inline float log1p_f(float x) {
    if (x <= -1.0f) return (x == -1.0f) ? -INFINITY : NAN;
    float ax = fabs(x);
    if (ax < 1e-4f) return x * (1.0f - x * (0.5f - x * (1.0f / 3.0f)));
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    return log(u) * (x / (u - 1.0f));
}

inline float hypot1_f(float x) {
    float ax = fabs(x);
    if (ax <= 1.0f) return sqrt(1.0f + ax * ax);
    float inv = 1.0f / ax;
    return ax * sqrt(1.0f + inv * inv);
}

inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x > 0.0f) return x + log1p_f(exp(-x));
    return log1p_f(exp(x));
}

inline float clamp_unit_f(float x, float eps, float finfo_tiny, float max_hi) {
    float lo = clamp(eps, finfo_tiny, 0.5f);
    float hi = min(1.0f - lo, max_hi);
    return clamp(x, lo, hi);
}

inline float directed_clamp_unit_bwd(float x, float eps, float grad, float finfo_tiny, float max_hi) {
    float lo = clamp(eps, finfo_tiny, 0.5f);
    float hi = min(1.0f - lo, max_hi);
    bool blocked = (x >= hi && grad < 0.0f) || (x <= lo && grad > 0.0f);
    return blocked ? 0.0f : grad;
}

inline float load_bound(ulong idx, ulong action_dim, uint flags, device const float* buf, float scalar_val) {
    return (flags & FLAG_PER_ACTION_BOUNDS) ? buf[idx % action_dim] : scalar_val;
}

// special functions: lgamma, digamma, trigamma, omega, phi, non-negative beta kl (yang et al. 2026)

inline float lgamma_f(float x) {
    if (x >= 8.0f) {
        float inv = 1.0f / x;
        float inv2 = inv * inv;
        float s = inv * (0.08333333333333333f + inv2 * (
            -0.002777777777777778f + inv2 * (
            0.0007936507936507937f - inv2 * 0.0005952380952380953f
        )));
        return (x - 0.5f) * log(x) - x + 0.9189385332046727f + s;
    }
    float s = 1.000000000190015f
        + 76.18009172947146f     / (x + 1.0f)
        - 86.50532032941677f     / (x + 2.0f)
        + 24.01409824083091f     / (x + 3.0f)
        - 1.231739572450155f     / (x + 4.0f)
        + 0.001208650973866179f  / (x + 5.0f)
        - 0.000005395239384953f  / (x + 6.0f);
    float t = x + 5.5f;
    return (x + 0.5f) * log(t) - t + log(2.5066282746310005f * s) - log(x);
}

inline float digamma_f(float x) {
    float r = 0.0f;
    while (x < 8.0f) {
        r -= 1.0f / x;
        x += 1.0f;
    }
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    r += log(x) - 0.5f * inv - inv2 * (
        0.08333333333333333f - inv2 * (
        0.008333333333333333f - inv2 * (
        0.003968253968253968f - inv2 * (
        0.004166666666666667f - inv2 * 0.007575757575757576f
    ))));
    return r;
}

inline float trigamma_f(float x) {
    float r = 0.0f;
    while (x < 8.0f) {
        r += 1.0f / (x * x);
        x += 1.0f;
    }
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    r += inv + 0.5f * inv2 + inv * inv2 * (
        0.16666666666666666f + inv2 * (
        -0.03333333333333333f + inv2 * (
        0.023809523809523808f + inv2 * (
        -0.03333333333333333f + inv2 * 0.07575757575757576f
    ))));
    return r;
}

inline float digamma_diff_f(float u, float v) {
    if (u == v) return 0.0f;
    float d = u - v;
    if (fabs(d) <= 1e-3f * min(u, v)) return d * trigamma_f(0.5f * (u + v));
    return digamma_f(u) - digamma_f(v);
}

inline float omega_f(float x) {
    if (x >= 16.0f) {
        float inv = 1.0f / x;
        float inv2 = inv * inv;
        float h = 1.1666666666666667f;
        h = fma(h, inv2, -0.2531135531135531f);
        h = fma(h, inv2,  0.07575757575757576f);
        h = fma(h, inv2, -0.03333333333333333f);
        h = fma(h, inv2,  0.023809523809523808f);
        h = fma(h, inv2, -0.03333333333333333f);
        h = fma(h, inv2,  0.16666666666666666f);
        return 0.5f * inv + inv2 * h;
    }
    if (x < 1e-6f) return 1.0f / x - 1.0f + 1.6449340668482264f * x;
    return max(x * trigamma_f(x) - 1.0f, 0.0f);
}

inline float phi_f(float b, float a, float diff) {
    float x = diff / a;
    if (isfinite(x) && x >= -0.75f && x <= 3.0f) {
        float s = diff / (a + b);
        float s2 = s * s;
        float h = 0.0f;
        for (int k = 17; k >= 1; --k) {
            h = fma(h, s2, 1.0f / float(2 * k + 1));
        }
        return max(x * s - 2.0f * (s * s2) * h, 0.0f);
    }
    float lr = (isfinite(x) && x >= -0.75f) ? log1p_f(x) : (log(b) - log(a));
    return max((isfinite(x) ? x : 0.0f) - lr, 0.0f);
}

constant float GL8_U[8] = {
    0.019855071751231912f,
    0.10166676129318664f,
    0.2372337950418355f,
    0.40828267875217511f,
    0.59171732124782495f,
    0.7627662049581645f,
    0.89833323870681336f,
    0.98014492824876809f
};

constant float GL8_W[8] = {
    0.04960931821952938f,
    0.099886137453735535f,
    0.1196424138732155f,
    0.10730313838033538f,
    0.074038753308845615f,
    0.037210909065728208f,
    0.011304379772951553f,
    0.0010049499256588031f
};

inline float beta_kl_scalar(float ap, float bp, float aq, float bq) {
    float ra = aq / ap;
    float rb = bq / bp;
    float sp = ap + bp;
    float sq = aq + bq;

    if (ra >= 0.5f && ra <= 2.0f && rb >= 0.5f && rb <= 2.0f) {
        float da = aq - ap;
        float db = bq - bp;
        float ds = da + db;
        float mp = ap / sp, mq = aq / sq;
        float np = bp / sp, nq = bq / sq;
        float diff_m = mp * (db / sq) - np * (da / sq);

        float kl = aq * phi_f(mp, mq, diff_m) + bq * phi_f(np, nq, -diff_m);

        for (int i = 0; i < 8; ++i) {
            float u = GL8_U[i];
            float w = GL8_W[i];
            float xa = ap + u * da;
            float xb = bp + u * db;
            float xs = xa + xb;
            float oa = omega_f(xa);
            float ob = omega_f(xb);
            float os = omega_f(xs);
            float ra_d = da / xa;
            float rb_d = db / xb;
            float diag_t = xa * max(oa - os, 0.0f) * (ra_d * ra_d)
                         + xb * max(ob - os, 0.0f) * (rb_d * rb_d);
            float ca_r = ra_d * (sp / xs) - (ds / xs) * (ap / xa);
            float cb_r = rb_d * (sp / xs) - (ds / xs) * (bp / xb);
            float cross_t = os * (xa * ca_r * ca_r + xb * cb_r * cb_r);
            kl += w * (diag_t + cross_t);
        }
        return kl;
    }

    float psi_sp = digamma_f(sp);
    float val = lgamma_f(sp) - lgamma_f(sq)
        + (lgamma_f(aq) - lgamma_f(ap))
        + (lgamma_f(bq) - lgamma_f(bp))
        + (ap - aq) * (digamma_f(ap) - psi_sp)
        + (bp - bq) * (digamma_f(bp) - psi_sp);
    return max(val, 0.0f);
}

inline void beta_kl_grad_p(float ap, float bp, float aq, float bq, thread float& d_ap, thread float& d_bp) {
    float sp = ap + bp;
    float da = ap - aq;
    float db = bp - bq;
    float ts = trigamma_f(sp);
    float ta = (da == 0.0f) ? 0.0f : da * (trigamma_f(ap) - ts);
    float tb = (db == 0.0f) ? 0.0f : db * (trigamma_f(bp) - ts);
    float sa = (db == 0.0f) ? 0.0f : db * ts;
    float sb = (da == 0.0f) ? 0.0f : da * ts;
    d_ap = ta - sa;
    d_bp = tb - sb;
}

inline void beta_kl_grad_q(float ap, float bp, float aq, float bq, thread float& d_aq, thread float& d_bq) {
    float sp = ap + bp;
    float sq = aq + bq;
    float ds = digamma_diff_f(sq, sp);
    d_aq = digamma_diff_f(aq, ap) - ds;
    d_bq = digamma_diff_f(bq, bp) - ds;
}

// squash, pos_fn & unimodal helpers

inline float eval_squash_fwd(float x, uint squash_mode) {
    if (squash_mode == SQUASH_TANH || squash_mode == SQUASH_LEAKY_TANH) return tanh_safe(x);
    if (squash_mode == SQUASH_SOFTSIGN) return x / (1.0f + fabs(x));
    return x / hypot1_f(x);
}

inline float eval_squash_bwd(float x, float grad_y, uint squash_mode, float leak) {
    if (squash_mode == SQUASH_TANH) {
        float y = tanh_safe(x);
        return grad_y * (1.0f - y * y);
    }
    if (squash_mode == SQUASH_LEAKY_TANH) {
        float y = tanh_safe(x);
        float sech2 = 1.0f - y * y;
        float g = ((grad_y * y) > 0.0f) ? max(sech2, leak) : sech2;
        return grad_y * g;
    }
    if (squash_mode == SQUASH_SOFTSIGN) {
        float d = 1.0f + fabs(x);
        return grad_y / (d * d);
    }
    float h = hypot1_f(x);
    return grad_y / (h * h * h);
}

inline float eval_pos_fwd(
    float raw, uint pos_mode, uint flags,
    float raw_init_conc, float min_conc, float clamp_lo, float clamp_hi, float finfo_tiny
) {
    float r = (pos_mode == POS_EXP && (flags & FLAG_HAS_CLAMP_EXP)) ? clamp(raw, clamp_lo, clamp_hi) : raw;
    float z = r + raw_init_conc;
    float p;
    if (pos_mode == POS_EXP) {
        p = exp(z);
    } else if (pos_mode == POS_SOFTPLUS) {
        p = softplus_f(z);
    } else {
        p = (z >= 0.0f) ? (z + 1.0f) : exp(min(z, 0.0f));
    }
    return max(p + min_conc, finfo_tiny);
}

inline float eval_pos_bwd(
    float raw, float grad_c, uint pos_mode, uint flags,
    float raw_init_conc, float min_conc, float clamp_lo, float clamp_hi, float finfo_tiny
) {
    bool has_clamp = (pos_mode == POS_EXP) && bool(flags & FLAG_HAS_CLAMP_EXP);
    float r = has_clamp ? clamp(raw, clamp_lo, clamp_hi) : raw;
    float z = r + raw_init_conc;
    float p, dp;
    if (pos_mode == POS_EXP) {
        p = exp(z);
        dp = p;
    } else if (pos_mode == POS_SOFTPLUS) {
        p = softplus_f(z);
        dp = (z > 20.0f) ? 1.0f : sigmoid_f(z);
    } else {
        if (z >= 0.0f) {
            p = z + 1.0f;
            dp = 1.0f;
        } else {
            p = exp(z);
            dp = p;
        }
    }
    float g = ((p + min_conc) > finfo_tiny) ? (grad_c * dp) : 0.0f;
    if (has_clamp && (raw <= clamp_lo || raw >= clamp_hi)) return 0.0f;
    return g;
}

inline void unimodal_fwd(
    float u_in, float c_in, uint flags,
    float eps, float max_floor, float finfo_tiny, float max_hi,
    thread float& u_out, thread float& c_out
) {
    float m = min(u_in, 1.0f - u_in);
    float fl = 1.0f / m;
    if (flags & FLAG_HAS_MAX_FLOOR) fl = min(fl, max_floor);
    c_out = c_in + fl;

    float bound = min((1.0f + eps) / max(c_out, 2.0f), 0.5f);
    u_out = clamp_unit_f(u_in, bound, finfo_tiny, max_hi);
}

inline void unimodal_bwd(
    float u_in, float c_in, float g_u_out, float g_c_out,
    uint flags, float eps, float max_floor, float finfo_tiny, float max_hi,
    thread float& g_u_in, thread float& g_c_in
) {
    float m = min(u_in, 1.0f - u_in);
    float fl_raw = 1.0f / m;
    bool hit_max_fl = bool(flags & FLAG_HAS_MAX_FLOOR) && (fl_raw >= max_floor);
    float fl = hit_max_fl ? max_floor : fl_raw;
    float c1 = c_in + fl;

    float c_cl = max(c1, 2.0f);
    float bound_raw = (1.0f + eps) / c_cl;
    float bound = min(bound_raw, 0.5f);

    if (flags & FLAG_DETACH_UNIMODAL) {
        g_u_in = directed_clamp_unit_bwd(u_in, bound, g_u_out, finfo_tiny, max_hi);
        g_c_in = g_c_out;
        return;
    }

    float lo = clamp(bound, finfo_tiny, 0.5f);
    float hi_raw = 1.0f - lo;
    float hi = min(hi_raw, max_hi);

    // backward through u_out = clamp(u_in, lo, hi) with tensor bounds
    bool at_lo = (u_in == lo);
    bool at_hi = (u_in == hi);
    bool both = at_lo && at_hi;
    float g_u_from_clamp = (u_in < lo || u_in > hi) ? 0.0f : ((at_lo || at_hi) ? 0.5f * g_u_out : g_u_out);
    float g_lo = (u_in < lo) ? g_u_out : (both ? 0.25f * g_u_out : (at_lo ? 0.5f * g_u_out : 0.0f));
    float g_hi = (u_in > hi) ? g_u_out : (both ? 0.25f * g_u_out : (at_hi ? 0.5f * g_u_out : 0.0f));

    if (hi_raw < max_hi) g_lo -= g_hi;
    float g_bound = (bound > finfo_tiny && bound < 0.5f) ? g_lo : 0.0f;
    float g_c1 = g_c_out;
    if (bound_raw < 0.5f && c1 > 2.0f) {
        g_c1 += g_bound * (-(1.0f + eps) / (c1 * c1));
    }

    g_c_in = g_c1;
    float g_u_from_fl = 0.0f;
    if (!hit_max_fl) {
        float dm_du = (u_in < 0.5f) ? 1.0f : ((u_in > 0.5f) ? -1.0f : 0.0f);
        g_u_from_fl = g_c1 * (-1.0f / (m * m)) * dm_du;
    }
    g_u_in = g_u_from_clamp + g_u_from_fl;
}

// 1. leaky_tanh

kernel void leaky_tanh_fwd(
    device const float* x_buf [[buffer(0)]],
    device float*       y_buf [[buffer(1)]],
    constant ulong&     n     [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= n) return;
    y_buf[i] = tanh_safe(x_buf[i]);
}

kernel void leaky_tanh_bwd(
    device const float* g_out_buf [[buffer(0)]],
    device const float* y_buf     [[buffer(1)]],
    device float*       g_in_buf  [[buffer(2)]],
    constant ulong&     n         [[buffer(3)]],
    constant float&     leak      [[buffer(4)]],
    uint gid                      [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= n) return;
    float go = g_out_buf[i];
    float y = y_buf[i];
    float sech2 = 1.0f - y * y;
    float g = ((go * y) > 0.0f) ? max(sech2, leak) : sech2;
    g_in_buf[i] = go * g;
}

// 2. params -> (unit_mean, conc) | ab | mean

inline void decode_raw_params(
    float r0, float r1, float ueps, uint squash_mode, uint pos_mode, uint flags,
    float4 p0, float4 p1, float4 p2,
    thread float& raw_um, thread float& um, thread float& conc, thread float& a_raw, thread float& b_raw
) {
    if (flags & FLAG_ALPHA_BETA) {
        a_raw = eval_pos_fwd(r0, pos_mode, flags, p0.y, p0.z, p1.x, p1.y, p2.x);
        b_raw = eval_pos_fwd(r1, pos_mode, flags, p0.y, p0.z, p1.x, p1.y, p2.x);
        float tot = a_raw + b_raw;
        raw_um = a_raw / tot;
        um = clamp_unit_f(raw_um, ueps, p2.x, p2.y);
        conc = tot / p0.w;
    } else {
        a_raw = 0.0f;
        b_raw = 0.0f;
        float sq = eval_squash_fwd(r0, squash_mode);
        raw_um = (sq + 1.0f) * 0.5f;
        um = clamp_unit_f(raw_um, ueps, p2.x, p2.y);
        conc = eval_pos_fwd(r1, pos_mode, flags, p0.y, p0.z, p1.x, p1.y, p2.x) / p0.w;
    }
}

kernel void params_transform_fwd(
    device const float* params_buf [[buffer(0)]],
    device const float* low_buf    [[buffer(1)]],
    device const float* scale_buf  [[buffer(2)]],
    device const float* ueps_buf   [[buffer(3)]],
    device float*       out0_buf   [[buffer(4)]],
    device float*       out1_buf   [[buffer(5)]],
    constant ulong4&    dims       [[buffer(6)]],  // (n, action_dim, out_mode, flags)
    constant ulong4&    modes      [[buffer(7)]],  // (squash_mode, pos_mode, 0, 0)
    constant float4&    p0         [[buffer(8)]],  // (leak, raw_init_conc, min_conc, temperature)
    constant float4&    p1         [[buffer(9)]],  // (clamp_lo, clamp_hi, eps, max_floor)
    constant float4&    p2         [[buffer(10)]], // (finfo_tiny, max_hi, low_s, scale_s)
    constant float4&    p3         [[buffer(11)]], // (unit_eps_s, 0, 0, 0)
    uint gid                       [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong action_dim = dims.y;
    uint out_mode    = (uint)dims.z;
    uint flags       = (uint)dims.w;
    uint squash_mode = (uint)modes.x;
    uint pos_mode    = (uint)modes.y;

    float r0 = params_buf[2u * i];
    float r1 = params_buf[2u * i + 1u];
    float ueps = load_bound(i, action_dim, flags, ueps_buf, p3.x);

    float raw_um, um, conc, a_raw, b_raw;
    decode_raw_params(r0, r1, ueps, squash_mode, pos_mode, flags, p0, p1, p2, raw_um, um, conc, a_raw, b_raw);

    if (flags & FLAG_UNIMODAL) {
        float u1, c1;
        unimodal_fwd(um, conc, flags, p1.z, p1.w, p2.x, p2.y, u1, c1);
        um = u1;
        conc = c1;
    }

    if (out_mode == OUT_TRANSFORMED) {
        out0_buf[i] = um;
        out1_buf[i] = conc;
    } else if (out_mode == OUT_AB) {
        out0_buf[2u * i]      = max(um * conc, p2.x);
        out0_buf[2u * i + 1u] = max((1.0f - um) * conc, p2.x);
    } else {
        float low = load_bound(i, action_dim, flags, low_buf, p2.z);
        float scale = load_bound(i, action_dim, flags, scale_buf, p2.w);
        out0_buf[i] = low + scale * um;
    }
}

kernel void params_transform_bwd(
    device const float* g0_buf     [[buffer(0)]],
    device const float* g1_buf     [[buffer(1)]],
    device const float* params_buf [[buffer(2)]],
    device const float* scale_buf  [[buffer(3)]],
    device const float* ueps_buf   [[buffer(4)]],
    device float*       gp_buf     [[buffer(5)]],
    constant ulong4&    dims       [[buffer(6)]],  // (n, action_dim, out_mode, flags)
    constant ulong4&    modes      [[buffer(7)]],  // (squash_mode, pos_mode, need_flags, 0)
    constant float4&    p0         [[buffer(8)]],
    constant float4&    p1         [[buffer(9)]],
    constant float4&    p2         [[buffer(10)]],
    constant float4&    p3         [[buffer(11)]],
    uint gid                       [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong action_dim = dims.y;
    uint out_mode    = (uint)dims.z;
    uint flags       = (uint)dims.w;
    uint squash_mode = (uint)modes.x;
    uint pos_mode    = (uint)modes.y;
    uint need_flags  = (uint)modes.z;

    float r0 = params_buf[2u * i];
    float r1 = params_buf[2u * i + 1u];
    float ueps = load_bound(i, action_dim, flags, ueps_buf, p3.x);

    float raw_um, um0, c0, a_raw, b_raw;
    decode_raw_params(r0, r1, ueps, squash_mode, pos_mode, flags, p0, p1, p2, raw_um, um0, c0, a_raw, b_raw);

    float um1 = um0, c1 = c0;
    if (flags & FLAG_UNIMODAL) {
        unimodal_fwd(um0, c0, flags, p1.z, p1.w, p2.x, p2.y, um1, c1);
    }

    float g_um1 = 0.0f, g_c1 = 0.0f;
    if (out_mode == OUT_TRANSFORMED) {
        if (need_flags & BWD_NEED_0) g_um1 = g0_buf[i];
        if (need_flags & BWD_NEED_1) g_c1  = g1_buf[i];
    } else if (out_mode == OUT_AB) {
        float ga = g0_buf[2u * i];
        float gb = g0_buf[2u * i + 1u];
        float fa = um1 * c1;
        float fb = (1.0f - um1) * c1;
        if (fa <= p2.x) ga = 0.0f;
        if (fb <= p2.x) gb = 0.0f;
        g_um1 = (ga - gb) * c1;
        g_c1  = ga * um1 + gb * (1.0f - um1);
    } else {
        float scale = load_bound(i, action_dim, flags, scale_buf, p2.w);
        g_um1 = g0_buf[i] * scale;
    }

    float g_um0 = g_um1, g_c0 = g_c1;
    if (flags & FLAG_UNIMODAL) {
        unimodal_bwd(um0, c0, g_um1, g_c1, flags, p1.z, p1.w, p2.x, p2.y, g_um0, g_c0);
    }

    // directed clamp through unit_eps clamp
    g_um0 = directed_clamp_unit_bwd(raw_um, ueps, g_um0, p2.x, p2.y);
    if (flags & FLAG_ALPHA_BETA) {
        float tot = a_raw + b_raw;
        float inv_tot2 = 1.0f / (tot * tot);
        float g_tot = g_c0 / p0.w;
        float g_a = g_tot + g_um0 * (b_raw * inv_tot2);
        float g_b = g_tot - g_um0 * (a_raw * inv_tot2);
        gp_buf[2u * i]      = eval_pos_bwd(r0, g_a, pos_mode, flags, p0.y, p0.z, p1.x, p1.y, p2.x);
        gp_buf[2u * i + 1u] = eval_pos_bwd(r1, g_b, pos_mode, flags, p0.y, p0.z, p1.x, p1.y, p2.x);
    } else {
        float g_sq = g_um0 * 0.5f;
        gp_buf[2u * i]      = eval_squash_bwd(r0, g_sq, squash_mode, p0.x);
        gp_buf[2u * i + 1u] = eval_pos_bwd(r1, g_c0 / p0.w, pos_mode, flags, p0.y, p0.z, p1.x, p1.y, p2.x);
    }
}

// 3. to_concentrations: (unit_mean, conc) -> ab

kernel void to_concentrations_fwd(
    device const float* um_buf   [[buffer(0)]],
    device const float* c_buf    [[buffer(1)]],
    device const float* ueps_buf [[buffer(2)]],
    device float*       ab_buf   [[buffer(3)]],
    constant ulong4&    dims     [[buffer(4)]], // (n, action_dim, flags, 0)
    constant float4&    p0       [[buffer(5)]], // (eps, max_floor, finfo_tiny, max_hi)
    constant float4&    p1       [[buffer(6)]], // (unit_eps_s, 0, 0, 0)
    uint gid                     [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong action_dim = dims.y;
    uint flags = (uint)dims.z;
    float um = um_buf[i];
    float c  = c_buf[i];

    if (flags & FLAG_UNIMODAL) {
        float u1, c1;
        unimodal_fwd(um, c, flags, p0.x, p0.y, p0.z, p0.w, u1, c1);
        um = u1;
        c = c1;
    } else if (flags & FLAG_CLAMP_MEAN) {
        float ueps = load_bound(i, action_dim, flags, ueps_buf, p1.x);
        um = clamp_unit_f(um, ueps, p0.z, p0.w);
    }

    ab_buf[2u * i]      = max(um * c, p0.z);
    ab_buf[2u * i + 1u] = max((1.0f - um) * c, p0.z);
}

kernel void to_concentrations_bwd(
    device const float* gab_buf  [[buffer(0)]],
    device const float* um_buf   [[buffer(1)]],
    device const float* c_buf    [[buffer(2)]],
    device const float* ueps_buf [[buffer(3)]],
    device float*       gum_buf  [[buffer(4)]],
    device float*       gc_buf   [[buffer(5)]],
    constant ulong4&    dims     [[buffer(6)]], // (n, action_dim, flags, need_flags)
    constant float4&    p0       [[buffer(7)]],
    constant float4&    p1       [[buffer(8)]],
    uint gid                     [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong action_dim = dims.y;
    uint flags      = (uint)dims.z;
    uint need_flags = (uint)dims.w;

    float um0 = um_buf[i];
    float c0  = c_buf[i];
    float um1 = um0, c1 = c0;
    float ueps = 0.0f;

    if (flags & FLAG_UNIMODAL) {
        unimodal_fwd(um0, c0, flags, p0.x, p0.y, p0.z, p0.w, um1, c1);
    } else if (flags & FLAG_CLAMP_MEAN) {
        ueps = load_bound(i, action_dim, flags, ueps_buf, p1.x);
        um1 = clamp_unit_f(um0, ueps, p0.z, p0.w);
    }

    float ga = gab_buf[2u * i];
    float gb = gab_buf[2u * i + 1u];
    if (um1 * c1 <= p0.z) ga = 0.0f;
    if ((1.0f - um1) * c1 <= p0.z) gb = 0.0f;

    float g_um1 = (ga - gb) * c1;
    float g_c1  = ga * um1 + gb * (1.0f - um1);

    float g_um0 = g_um1, g_c0 = g_c1;
    if (flags & FLAG_UNIMODAL) {
        unimodal_bwd(um0, c0, g_um1, g_c1, flags, p0.x, p0.y, p0.z, p0.w, g_um0, g_c0);
    } else if (flags & FLAG_CLAMP_MEAN) {
        g_um0 = directed_clamp_unit_bwd(um0, ueps, g_um1, p0.z, p0.w);
    }

    if (need_flags & BWD_NEED_0) gum_buf[i] = g_um0;
    if (need_flags & BWD_NEED_1) gc_buf[i]  = g_c0;
}

// 4. beta_log_prob (with affine transform, unit clamp, optional sum_action_dim, sample broadcast)

inline float eval_log_prob_one(
    float a, float b, float val,
    float low, float scale, float ueps, float log_scale,
    float finfo_tiny, float max_hi
) {
    float u = clamp_unit_f((val - low) / scale, ueps, finfo_tiny, max_hi);
    float log_b = lgamma_f(a) + lgamma_f(b) - lgamma_f(a + b);
    return (a - 1.0f) * log(u) + (b - 1.0f) * log1p_f(-u) - log_b - log_scale;
}

kernel void beta_log_prob_fwd(
    device const float* ab_buf   [[buffer(0)]],
    device const float* val_buf  [[buffer(1)]],
    device const float* low_buf  [[buffer(2)]],
    device const float* scl_buf  [[buffer(3)]],
    device const float* ueps_buf [[buffer(4)]],
    device const float* ls_buf   [[buffer(5)]],
    device float*       out_buf  [[buffer(6)]],
    constant ulong4&    dims     [[buffer(7)]], // (num_rows, n_dist, action_dim, flags)
    constant float4&    p0       [[buffer(8)]], // (low_s, scale_s, unit_eps_s, log_scale_s)
    constant float4&    p1       [[buffer(9)]], // (finfo_tiny, max_hi, 0, 0)
    uint gid                     [[thread_position_in_grid]]
) {
    ulong r = (ulong)gid;
    if (r >= dims.x) return;

    ulong n_dist = dims.y;
    ulong a_dim  = dims.z;
    uint flags   = (uint)dims.w;
    bool fuse    = bool(flags & FLAG_SUM_ACTION_DIM);
    bool per_act = bool(flags & FLAG_PER_ACTION_BOUNDS);
    ulong count  = fuse ? a_dim : 1u;
    ulong base   = fuse ? (r * a_dim) : r;

    float acc = 0.0f;
    for (ulong j = 0u; j < count; ++j) {
        ulong idx = base + j;
        ulong d = idx % n_dist;
        ulong bj = fuse ? j : (r % a_dim);
        float low   = per_act ? low_buf[bj]  : p0.x;
        float scale = per_act ? scl_buf[bj]  : p0.y;
        float ueps  = per_act ? ueps_buf[bj] : p0.z;
        float ls    = per_act ? ls_buf[bj]   : p0.w;
        acc += eval_log_prob_one(ab_buf[2u * d], ab_buf[2u * d + 1u], val_buf[idx], low, scale, ueps, ls, p1.x, p1.y);
    }
    out_buf[r] = acc;
}

inline void log_prob_bwd_step(
    float val, float a, float b, float go, float psi_a, float psi_b, float psi_s,
    float low, float scale, float ueps, float finfo_tiny, float max_hi, uint need,
    thread float& acc_a, thread float& acc_b, thread float& g_val
) {
    float lo = clamp(ueps, finfo_tiny, 0.5f);
    float hi = min(1.0f - lo, max_hi);
    float u_raw = (val - low) / scale;
    float u = clamp(u_raw, lo, hi);

    if (need & BWD_NEED_0) {
        acc_a += go * (log(u) - psi_a + psi_s);
        acc_b += go * (log1p_f(-u) - psi_b + psi_s);
    }
    if (need & BWD_NEED_1) {
        float du = (u_raw > lo && u_raw < hi) ? (((a - 1.0f) / u - (b - 1.0f) / (1.0f - u)) / scale) : 0.0f;
        g_val = go * du;
    }
}

kernel void beta_log_prob_bwd_ab(
    device const float* gout_buf [[buffer(0)]],
    device const float* ab_buf   [[buffer(1)]],
    device const float* val_buf  [[buffer(2)]],
    device const float* low_buf  [[buffer(3)]],
    device const float* scl_buf  [[buffer(4)]],
    device const float* ueps_buf [[buffer(5)]],
    device float*       gab_buf  [[buffer(6)]],
    device float*       gval_buf [[buffer(7)]],
    constant ulong4&    dims     [[buffer(8)]], // (n_dist, n_k, action_dim, flags)
    constant ulong4&    extra    [[buffer(9)]], // (need_flags, 0, 0, 0)
    constant float4&    p0       [[buffer(10)]],
    constant float4&    p1       [[buffer(11)]],
    uint gid                     [[thread_position_in_grid]]
) {
    ulong d = (ulong)gid;
    if (d >= dims.x) return;

    ulong n_dist = dims.x, n_k = dims.y, a_dim = dims.z;
    uint flags = (uint)dims.w, need = (uint)extra.x;
    bool fuse_s = bool(flags & FLAG_SUM_ACTION_DIM);

    float a = ab_buf[2u * d], b = ab_buf[2u * d + 1u];
    float psi_s = digamma_f(a + b), psi_a = digamma_f(a), psi_b = digamma_f(b);
    float acc_a = 0.0f, acc_b = 0.0f;

    for (ulong k = 0u; k < n_k; ++k) {
        ulong idx = k * n_dist + d;
        float go    = fuse_s ? gout_buf[idx / a_dim] : gout_buf[idx];
        float low   = load_bound(idx, a_dim, flags, low_buf,  p0.x);
        float scale = load_bound(idx, a_dim, flags, scl_buf,  p0.y);
        float ueps  = load_bound(idx, a_dim, flags, ueps_buf, p0.z);
        float gv = 0.0f;
        log_prob_bwd_step(val_buf[idx], a, b, go, psi_a, psi_b, psi_s, low, scale, ueps, p1.x, p1.y, need, acc_a, acc_b, gv);
        if (need & BWD_NEED_1) gval_buf[idx] = gv;
    }

    if (need & BWD_NEED_0) {
        gab_buf[2u * d]      = acc_a;
        gab_buf[2u * d + 1u] = acc_b;
    }
}

kernel void beta_log_prob_bwd_flat(
    device const float* gout_buf [[buffer(0)]],
    device const float* ab_buf   [[buffer(1)]],
    device const float* val_buf  [[buffer(2)]],
    device const float* low_buf  [[buffer(3)]],
    device const float* scl_buf  [[buffer(4)]],
    device const float* ueps_buf [[buffer(5)]],
    device float*       gab_buf  [[buffer(6)]],
    device float*       gval_buf [[buffer(7)]],
    constant ulong4&    dims     [[buffer(8)]], // (n_total, n_dist, action_dim, flags)
    constant ulong4&    extra    [[buffer(9)]], // (need_flags, 0, 0, 0)
    constant float4&    p0       [[buffer(10)]],
    constant float4&    p1       [[buffer(11)]],
    uint gid                     [[thread_position_in_grid]]
) {
    ulong idx = (ulong)gid;
    if (idx >= dims.x) return;

    ulong n_dist = dims.y, a_dim = dims.z;
    uint flags = (uint)dims.w, need = (uint)extra.x;
    ulong d = idx % n_dist;

    float a = ab_buf[2u * d], b = ab_buf[2u * d + 1u];
    float go    = (flags & FLAG_SUM_ACTION_DIM) ? gout_buf[idx / a_dim] : gout_buf[idx];
    float low   = load_bound(idx, a_dim, flags, low_buf,  p0.x);
    float scale = load_bound(idx, a_dim, flags, scl_buf,  p0.y);
    float ueps  = load_bound(idx, a_dim, flags, ueps_buf, p0.z);

    float psi_s = (need & BWD_NEED_0) ? digamma_f(a + b) : 0.0f;
    float psi_a = (need & BWD_NEED_0) ? digamma_f(a) : 0.0f;
    float psi_b = (need & BWD_NEED_0) ? digamma_f(b) : 0.0f;
    float ga = 0.0f, gb = 0.0f, gv = 0.0f;
    log_prob_bwd_step(val_buf[idx], a, b, go, psi_a, psi_b, psi_s, low, scale, ueps, p1.x, p1.y, need, ga, gb, gv);

    if (need & BWD_NEED_0) {
        gab_buf[2u * idx]      = ga;
        gab_buf[2u * idx + 1u] = gb;
    }
    if (need & BWD_NEED_1) gval_buf[idx] = gv;
}

// 5. beta_entropy / kl_uniform

inline float eval_entropy_one(float a, float b, float ls, uint flags, float finfo_tiny) {
    if (flags & FLAG_DETACH_MEAN) {
        float c = a + b;
        float m = a / c;
        a = max(m * c, finfo_tiny);
        b = max((1.0f - m) * c, finfo_tiny);
    }
    float h = -beta_kl_scalar(a, b, 1.0f, 1.0f);
    if (flags & FLAG_INCLUDE_LOG_SCALE) h += ls;
    if (flags & FLAG_NEGATE) h = -h;
    return h;
}

kernel void beta_entropy_fwd(
    device const float* ab_buf  [[buffer(0)]],
    device const float* ls_buf  [[buffer(1)]],
    device float*       out_buf [[buffer(2)]],
    constant ulong4&    dims    [[buffer(3)]], // (num_rows, action_dim, flags, 0)
    constant float4&    p0      [[buffer(4)]], // (log_scale_s, finfo_tiny, 0, 0)
    uint gid                    [[thread_position_in_grid]]
) {
    ulong r = (ulong)gid;
    if (r >= dims.x) return;

    ulong a_dim  = dims.y;
    uint flags   = (uint)dims.z;
    bool fuse    = bool(flags & FLAG_SUM_ACTION_DIM);
    bool per_act = bool(flags & FLAG_PER_ACTION_BOUNDS);
    ulong count  = fuse ? a_dim : 1u;
    ulong base   = fuse ? (r * a_dim) : r;

    float acc = 0.0f;
    for (ulong j = 0u; j < count; ++j) {
        ulong idx = base + j;
        float ls = per_act ? ls_buf[fuse ? j : (r % a_dim)] : p0.x;
        acc += eval_entropy_one(ab_buf[2u * idx], ab_buf[2u * idx + 1u], ls, flags, p0.y);
    }
    out_buf[r] = acc;
}

kernel void beta_entropy_bwd(
    device const float* gout_buf [[buffer(0)]],
    device const float* ab_buf   [[buffer(1)]],
    device float*       gab_buf  [[buffer(2)]],
    constant ulong4&    dims     [[buffer(3)]], // (n_elems, action_dim, flags, 0)
    constant float4&    p0       [[buffer(4)]], // (log_scale_s, finfo_tiny, 0, 0)
    uint gid                     [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong a_dim = dims.y;
    uint flags  = (uint)dims.z;
    float go = (flags & FLAG_SUM_ACTION_DIM) ? gout_buf[i / a_dim] : gout_buf[i];
    if (flags & FLAG_NEGATE) go = -go;

    float a = ab_buf[2u * i];
    float b = ab_buf[2u * i + 1u];

    if (flags & FLAG_DETACH_MEAN) {
        float c = a + b;
        float m = a / c;
        float fa = m * c;
        float fb = (1.0f - m) * c;
        float ae = max(fa, p0.y);
        float be = max(fb, p0.y);
        float dka, dkb;
        beta_kl_grad_p(ae, be, 1.0f, 1.0f, dka, dkb);
        float g_a_eff = (fa > p0.y) ? (-dka * m) : 0.0f;
        float g_b_eff = (fb > p0.y) ? (-dkb * (1.0f - m)) : 0.0f;
        float g_c = go * (g_a_eff + g_b_eff);
        gab_buf[2u * i]      = g_c;
        gab_buf[2u * i + 1u] = g_c;
    } else {
        float dka, dkb;
        beta_kl_grad_p(a, b, 1.0f, 1.0f, dka, dkb);
        gab_buf[2u * i]      = -go * dka;
        gab_buf[2u * i + 1u] = -go * dkb;
    }
}

// 6. beta_kl

kernel void beta_kl_fwd(
    device const float* p_buf   [[buffer(0)]],
    device const float* q_buf   [[buffer(1)]],
    device float*       out_buf [[buffer(2)]],
    constant ulong4&    dims    [[buffer(3)]], // (num_rows, action_dim, flags, 0)
    uint gid                    [[thread_position_in_grid]]
) {
    ulong r = (ulong)gid;
    if (r >= dims.x) return;

    ulong a_dim = dims.y;
    bool fuse   = bool((uint)dims.z & FLAG_SUM_ACTION_DIM);
    ulong count = fuse ? a_dim : 1u;
    ulong base  = fuse ? (r * a_dim) : r;

    float acc = 0.0f;
    for (ulong j = 0u; j < count; ++j) {
        ulong idx = base + j;
        acc += beta_kl_scalar(
            p_buf[2u * idx], p_buf[2u * idx + 1u],
            q_buf[2u * idx], q_buf[2u * idx + 1u]
        );
    }
    out_buf[r] = acc;
}

kernel void beta_kl_bwd(
    device const float* gout_buf [[buffer(0)]],
    device const float* p_buf    [[buffer(1)]],
    device const float* q_buf    [[buffer(2)]],
    device float*       gp_buf   [[buffer(3)]],
    device float*       gq_buf   [[buffer(4)]],
    constant ulong4&    dims     [[buffer(5)]], // (n_elems, action_dim, flags, need_flags)
    uint gid                     [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong a_dim = dims.y;
    uint flags  = (uint)dims.z;
    uint need   = (uint)dims.w;
    float go = (flags & FLAG_SUM_ACTION_DIM) ? gout_buf[i / a_dim] : gout_buf[i];

    float ap = p_buf[2u * i], bp = p_buf[2u * i + 1u];
    float aq = q_buf[2u * i], bq = q_buf[2u * i + 1u];

    if (need & BWD_NEED_0) {
        float dap, dbp;
        beta_kl_grad_p(ap, bp, aq, bq, dap, dbp);
        gp_buf[2u * i]      = go * dap;
        gp_buf[2u * i + 1u] = go * dbp;
    }
    if (need & BWD_NEED_1) {
        float daq, dbq;
        beta_kl_grad_q(ap, bp, aq, bq, daq, dbq);
        gq_buf[2u * i]      = go * daq;
        gq_buf[2u * i + 1u] = go * dbq;
    }
}

// 7. beta_stat: mean / mode / variance

kernel void beta_stat_fwd(
    device const float* ab_buf  [[buffer(0)]],
    device const float* low_buf [[buffer(1)]],
    device const float* scl_buf [[buffer(2)]],
    device float*       out_buf [[buffer(3)]],
    constant ulong4&    dims    [[buffer(4)]], // (n_elems, action_dim, stat_mode, flags)
    constant float4&    p0      [[buffer(5)]], // (low_s, scale_s, 0, 0)
    uint gid                    [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong a_dim = dims.y;
    uint mode   = (uint)dims.z;
    uint flags  = (uint)dims.w;

    float a = ab_buf[2u * i];
    float b = ab_buf[2u * i + 1u];
    float low   = load_bound(i, a_dim, flags, low_buf, p0.x);
    float scale = load_bound(i, a_dim, flags, scl_buf, p0.y);

    if (mode == STAT_MEAN) {
        out_buf[i] = low + scale * (a / (a + b));
    } else if (mode == STAT_MODE) {
        float a1 = max(a - 1.0f, 0.0f);
        float b1 = max(b - 1.0f, 0.0f);
        float tot = a1 + b1;
        float u = (tot > 0.0f) ? (a1 / tot) : ((a == b) ? 0.5f : ((a > b) ? 1.0f : 0.0f));
        out_buf[i] = low + scale * u;
    } else {
        float s = a + b;
        out_buf[i] = (scale * scale) * (a * b) / (s * s * (s + 1.0f));
    }
}

kernel void beta_stat_bwd(
    device const float* gout_buf [[buffer(0)]],
    device const float* ab_buf   [[buffer(1)]],
    device const float* scl_buf  [[buffer(2)]],
    device float*       gab_buf  [[buffer(3)]],
    constant ulong4&    dims     [[buffer(4)]], // (n_elems, action_dim, stat_mode, flags)
    constant float4&    p0       [[buffer(5)]], // (low_s, scale_s, 0, 0)
    uint gid                     [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong a_dim = dims.y;
    uint mode   = (uint)dims.z;
    uint flags  = (uint)dims.w;

    float a = ab_buf[2u * i];
    float b = ab_buf[2u * i + 1u];
    float scale = load_bound(i, a_dim, flags, scl_buf, p0.y);
    float go = gout_buf[i];

    float ga = 0.0f, gb = 0.0f;
    if (mode == STAT_MEAN) {
        float s = a + b;
        float g = go * scale / (s * s);
        ga =  g * b;
        gb = -g * a;
    } else if (mode == STAT_MODE) {
        float a1 = max(a - 1.0f, 0.0f);
        float b1 = max(b - 1.0f, 0.0f);
        float tot = a1 + b1;
        if (tot > 0.0f) {
            float g = go * scale / (tot * tot);
            ga = (a > 1.0f) ? ( g * b1) : 0.0f;
            gb = (b > 1.0f) ? (-g * a1) : 0.0f;
        }
    } else {
        float s = a + b;
        float denom = s * s * (s + 1.0f);
        float d_denom = s * (3.0f * s + 2.0f);
        float k = go * (scale * scale) / (denom * denom);
        float ab = a * b;
        ga = k * (b * denom - ab * d_denom);
        gb = k * (a * denom - ab * d_denom);
    }

    gab_buf[2u * i]      = ga;
    gab_buf[2u * i + 1u] = gb;
}

// 8. beta_sample & beta_rsample (philox 4x32-10 + marsaglia-tsang + dual-number lentz implicit grad)

inline uint4 philox4x32_10(uint4 ctr, uint2 key) {
    const uint M0 = 0xD2511F53u;
    const uint M1 = 0xCD9E8D57u;
    const uint W0 = 0x9E3779B9u;
    const uint W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint hi0 = mulhi(M0, ctr.x);
        uint lo0 = M0 * ctr.x;
        uint hi1 = mulhi(M1, ctr.z);
        uint lo1 = M1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

inline float u32_to_open01(uint u) {
    return (float(u >> 8u) + 0.5f) * 5.960464477539063e-8f;
}

inline float sample_gamma_mt(float alpha, uint2 key, ulong thread_id, uint stream, thread uint& step) {
    float d = alpha - (1.0f / 3.0f);
    float c = rsqrt(9.0f * d);
    uint id_lo = (uint)(thread_id & 0xFFFFFFFFul);
    uint id_hi = (uint)(thread_id >> 32u);

    for (uint iter = 0u; iter < 64u; ++iter) {
        uint4 rnd = philox4x32_10(uint4(id_lo, id_hi, stream, step++), key);
        float u1 = u32_to_open01(rnd.x);
        float u2 = u32_to_open01(rnd.y);
        float z = sqrt(-2.0f * log(u1)) * cos(6.283185307179586f * u2);
        float w = 1.0f + c * z;
        if (w <= 0.0f) continue;

        float v = w * w * w;
        float u = u32_to_open01(rnd.z);
        float z2 = z * z;
        if (u < 1.0f - 0.0331f * z2 * z2 || log(u) < 0.5f * z2 + d * (1.0f - v + log(v))) {
            return d * v;
        }
    }
    return d;
}

kernel void beta_sample_fwd(
    device const float* ab_buf   [[buffer(0)]],
    device const int*   key_buf  [[buffer(1)]],
    device const float* low_buf  [[buffer(2)]],
    device const float* scl_buf  [[buffer(3)]],
    device float*       out_buf  [[buffer(4)]],
    device float*       unit_buf [[buffer(5)]],
    constant ulong4&    dims     [[buffer(6)]], // (n_total, n_dist, action_dim, flags)
    constant ulong4&    extra    [[buffer(7)]], // (write_unit, 0, 0, 0)
    constant float4&    p0       [[buffer(8)]], // (low_s, scale_s, finfo_tiny, max_hi)
    uint gid                     [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong n_dist = dims.y;
    ulong a_dim  = dims.z;
    uint flags   = (uint)dims.w;
    bool write_u = (extra.x != 0u);

    ulong d = i % n_dist;
    float a = ab_buf[2u * d];
    float b = ab_buf[2u * d + 1u];

    uint2 key = uint2((uint)key_buf[0], (uint)key_buf[1]);
    uint step = 0u;
    float u;

    if (a >= 1.0f && b >= 1.0f) {
        float g1 = sample_gamma_mt(a, key, i, 0u, step);
        float g2 = sample_gamma_mt(b, key, i, 1u, step);
        u = g1 / (g1 + g2);
    } else {
        float g1 = sample_gamma_mt((a < 1.0f) ? (a + 1.0f) : a, key, i, 0u, step);
        float g2 = sample_gamma_mt((b < 1.0f) ? (b + 1.0f) : b, key, i, 1u, step);
        uint4 rb = philox4x32_10(uint4((uint)(i & 0xFFFFFFFFul), (uint)(i >> 32u), 2u, 0u), key);
        float lg1 = log(g1) + ((a < 1.0f) ? (log(u32_to_open01(rb.x)) / a) : 0.0f);
        float lg2 = log(g2) + ((b < 1.0f) ? (log(u32_to_open01(rb.y)) / b) : 0.0f);
        u = sigmoid_f(lg1 - lg2);
    }

    u = clamp(u, p0.z, p0.w);
    float low   = load_bound(i, a_dim, flags, low_buf, p0.x);
    float scale = load_bound(i, a_dim, flags, scl_buf, p0.y);

    out_buf[i] = low + scale * u;
    if (write_u) unit_buf[i] = u;
}

inline void lentz_dual_step(
    float d, float d_a, float d_b,
    thread float& f, thread float& f_a, thread float& f_b,
    thread float& C, thread float& C_a, thread float& C_b,
    thread float& D, thread float& D_a, thread float& D_b,
    thread float& del_v, thread float& del_a, thread float& del_b
) {
    const float tiny = 1e-30f;
    float t = 1.0f + d * D;
    float t_a = d_a * D + d * D_a;
    float t_b = d_b * D + d * D_b;
    if (fabs(t) < tiny) t = tiny;
    float inv_t = 1.0f / t;
    D = inv_t;
    D_a = -t_a * inv_t * inv_t;
    D_b = -t_b * inv_t * inv_t;

    if (fabs(C) < tiny) C = tiny;
    float inv_C = 1.0f / C;
    float C_new = 1.0f + d * inv_C;
    C_a = (d_a - d * C_a * inv_C) * inv_C;
    C_b = (d_b - d * C_b * inv_C) * inv_C;
    C = C_new;

    del_v = C * D;
    del_a = C_a * D + C * D_a;
    del_b = C_b * D + C * D_b;
    f_a = f_a * del_v + f * del_a;
    f_b = f_b * del_v + f * del_b;
    f = f * del_v;
}

inline void beta_implicit_grad(float x, float a, float b, thread float& dx_da, thread float& dx_db) {
    if (x <= 0.0f || x >= 1.0f) {
        dx_da = 0.0f;
        dx_db = 0.0f;
        return;
    }

    // o(1) asymptotic gaussian approximation when both concentrations are very large
    if (a > 1000.0f && b > 1000.0f) {
        float s = a + b;
        float inv_s = 1.0f / s;
        float mu = a * inv_s;
        float half_dx = 0.5f * (x - mu);
        float common = 2.0f * inv_s + 1.0f / (s + 1.0f);
        dx_da = b * inv_s * inv_s + half_dx * (1.0f / a - common);
        dx_db = -a * inv_s * inv_s + half_dx * (1.0f / b - common);
        return;
    }

    bool swapped = x > (a + 1.0f) / (a + b + 2.0f);
    if (swapped) {
        x = 1.0f - x;
        float tmp = a; a = b; b = tmp;
    }

    const float tiny = 1e-30f;
    float qab = a + b;
    float qap = a + 1.0f;
    float d1 = -qab * x / qap;
    float d1_a = -x * (qap - qab) / (qap * qap);
    float d1_b = -x / qap;

    float t = 1.0f + d1;
    if (fabs(t) < tiny) t = tiny;
    float inv_t = 1.0f / t;
    float D = inv_t, D_a = -d1_a * inv_t * inv_t, D_b = -d1_b * inv_t * inv_t;
    float C = 1.0f, C_a = 0.0f, C_b = 0.0f;
    float f = D, f_a = D_a, f_b = D_b;

    for (int m = 1; m <= 128; ++m) {
        float mf = (float)m;
        float m2 = 2.0f * mf;

        float q1 = a + m2 - 1.0f;
        float q2 = a + m2;
        float d_e = mf * (b - mf) * x / (q1 * q2);
        float d_ea = -d_e * (1.0f / q1 + 1.0f / q2);
        float d_eb = mf * x / (q1 * q2);
        float dv1, da1, db1;
        lentz_dual_step(d_e, d_ea, d_eb, f, f_a, f_b, C, C_a, C_b, D, D_a, D_b, dv1, da1, db1);

        float n1 = a + mf;
        float n2 = a + b + mf;
        q1 = a + m2;
        q2 = a + m2 + 1.0f;
        float d_o = -(n1 * n2 * x) / (q1 * q2);
        float d_oa = d_o * (1.0f / n1 + 1.0f / n2 - 1.0f / q1 - 1.0f / q2);
        float d_ob = d_o / n2;
        float dv2, da2, db2;
        lentz_dual_step(d_o, d_oa, d_ob, f, f_a, f_b, C, C_a, C_b, D, D_a, D_b, dv2, da2, db2);

        if (fabs(dv1 - 1.0f) < 1e-6f && fabs(dv2 - 1.0f) < 1e-6f
            && (fabs(da1) + fabs(da2)) < 1e-6f * (fabs(f_a) + 1e-6f)
            && (fabs(db1) + fabs(db2)) < 1e-6f * (fabs(f_b) + 1e-6f)) {
            break;
        }
    }

    float pref = x * (1.0f - x) / a;
    float psi_s = digamma_f(a + b);
    float da = -pref * (f * (log(x) - digamma_f(a) + psi_s - 1.0f / a) + f_a);
    float db = -pref * (f * (log1p_f(-x) - digamma_f(b) + psi_s) + f_b);

    if (swapped) {
        dx_da = -db;
        dx_db = -da;
    } else {
        dx_da = da;
        dx_db = db;
    }
}

kernel void beta_rsample_bwd(
    device const float* gout_buf [[buffer(0)]],
    device const float* ab_buf   [[buffer(1)]],
    device const float* unit_buf [[buffer(2)]],
    device const float* scl_buf  [[buffer(3)]],
    device float*       gab_buf  [[buffer(4)]],
    constant ulong4&    dims     [[buffer(5)]], // (n_dist, n_k, action_dim, flags)
    constant float4&    p0       [[buffer(6)]], // (low_s, scale_s, finfo_tiny, max_hi)
    uint gid                     [[thread_position_in_grid]]
) {
    ulong d = (ulong)gid;
    if (d >= dims.x) return;

    ulong n_dist = dims.x;
    ulong n_k    = dims.y;
    ulong a_dim  = dims.z;
    uint flags   = (uint)dims.w;

    float a = ab_buf[2u * d];
    float b = ab_buf[2u * d + 1u];
    float scale = load_bound(d, a_dim, flags, scl_buf, p0.y);

    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (ulong k = 0u; k < n_k; ++k) {
        ulong idx = k * n_dist + d;
        float go = gout_buf[idx] * scale;
        float dx_da, dx_db;
        beta_implicit_grad(unit_buf[idx], a, b, dx_da, dx_db);
        acc_a += go * dx_da;
        acc_b += go * dx_db;
    }
    gab_buf[2u * d]      = acc_a;
    gab_buf[2u * d + 1u] = acc_b;
}

kernel void beta_rsample_bwd_flat(
    device const float* gout_buf [[buffer(0)]],
    device const float* ab_buf   [[buffer(1)]],
    device const float* unit_buf [[buffer(2)]],
    device const float* scl_buf  [[buffer(3)]],
    device float*       gab_buf  [[buffer(4)]],
    constant ulong4&    dims     [[buffer(5)]], // (n_total, n_dist, action_dim, flags)
    constant float4&    p0       [[buffer(6)]], // (low_s, scale_s, finfo_tiny, max_hi)
    uint gid                     [[thread_position_in_grid]]
) {
    ulong idx = (ulong)gid;
    if (idx >= dims.x) return;

    ulong n_dist = dims.y;
    ulong a_dim  = dims.z;
    uint flags   = (uint)dims.w;

    ulong d = idx % n_dist;
    float a = ab_buf[2u * d];
    float b = ab_buf[2u * d + 1u];
    float scale = load_bound(d, a_dim, flags, scl_buf, p0.y);
    float go = gout_buf[idx] * scale;

    float dx_da, dx_db;
    beta_implicit_grad(unit_buf[idx], a, b, dx_da, dx_db);
    gab_buf[2u * idx]      = go * dx_da;
    gab_buf[2u * idx + 1u] = go * dx_db;
}

// 9. out_of_bounds_loss

inline float eval_oob_one(
    float act, float t_low, float t_high, float s_center,
    float overshoot, uint loss_mode, uint flags
) {
    if (flags & FLAG_HAS_OVERSHOOT) {
        act = s_center + (act - s_center) * (1.0f + overshoot);
    }
    float cl = clamp(act, t_low, t_high);
    float ex = fabs(act - cl);
    if (loss_mode == BOUNDS_MSE) return ex * ex;
    return (ex < 1.0f) ? (0.5f * ex * ex) : (ex - 0.5f);
}

inline void load_oob_bounds(
    ulong j, bool per_act, float4 p0,
    device const float* tlow_buf, device const float* tscl_buf,
    device const float* slow_buf, device const float* sscl_buf,
    thread float& tl, thread float& th, thread float& sc
) {
    tl = per_act ? tlow_buf[j] : p0.x;
    th = per_act ? (tl + tscl_buf[j]) : p0.y;
    sc = per_act ? (slow_buf[j] + 0.5f * sscl_buf[j]) : p0.z;
}

kernel void out_of_bounds_fwd(
    device const float* act_buf   [[buffer(0)]],
    device const float* tlow_buf  [[buffer(1)]],
    device const float* tscl_buf  [[buffer(2)]],
    device const float* slow_buf  [[buffer(3)]],
    device const float* sscl_buf  [[buffer(4)]],
    device float*       out_buf   [[buffer(5)]],
    constant ulong4&    dims      [[buffer(6)]], // (num_rows, action_dim, loss_mode, flags)
    constant float4&    p0        [[buffer(7)]], // (t_low_s, t_high_s, s_center_s, overshoot)
    uint gid                      [[thread_position_in_grid]]
) {
    ulong r = (ulong)gid;
    if (r >= dims.x) return;

    ulong a_dim = dims.y;
    uint loss_mode = (uint)dims.z, flags = (uint)dims.w;
    bool fuse    = bool(flags & FLAG_SUM_ACTION_DIM);
    bool per_act = bool(flags & FLAG_PER_ACTION_BOUNDS);
    ulong count  = fuse ? a_dim : 1u;
    ulong base   = fuse ? (r * a_dim) : r;

    float acc = 0.0f, tl, th, sc;
    for (ulong j = 0u; j < count; ++j) {
        load_oob_bounds(fuse ? j : (r % a_dim), per_act, p0, tlow_buf, tscl_buf, slow_buf, sscl_buf, tl, th, sc);
        acc += eval_oob_one(act_buf[base + j], tl, th, sc, p0.w, loss_mode, flags);
    }
    out_buf[r] = acc;
}

kernel void out_of_bounds_bwd(
    device const float* gout_buf  [[buffer(0)]],
    device const float* act_buf   [[buffer(1)]],
    device const float* tlow_buf  [[buffer(2)]],
    device const float* tscl_buf  [[buffer(3)]],
    device const float* slow_buf  [[buffer(4)]],
    device const float* sscl_buf  [[buffer(5)]],
    device float*       gact_buf  [[buffer(6)]],
    constant ulong4&    dims      [[buffer(7)]], // (n_elems, action_dim, loss_mode, flags)
    constant float4&    p0        [[buffer(8)]], // (t_low_s, t_high_s, s_center_s, overshoot)
    uint gid                      [[thread_position_in_grid]]
) {
    ulong i = (ulong)gid;
    if (i >= dims.x) return;

    ulong a_dim = dims.y;
    uint loss_mode = (uint)dims.z, flags = (uint)dims.w;
    bool per_act = bool(flags & FLAG_PER_ACTION_BOUNDS);
    float go = (flags & FLAG_SUM_ACTION_DIM) ? gout_buf[i / a_dim] : gout_buf[i];

    float tl, th, sc;
    load_oob_bounds(i % a_dim, per_act, p0, tlow_buf, tscl_buf, slow_buf, sscl_buf, tl, th, sc);

    float stretch = (flags & FLAG_HAS_OVERSHOOT) ? (1.0f + p0.w) : 1.0f;
    float act = (flags & FLAG_HAS_OVERSHOOT) ? (sc + (act_buf[i] - sc) * stretch) : act_buf[i];
    float diff = (act > th) ? (act - th) : ((act < tl) ? (act - tl) : 0.0f);
    float ex = fabs(diff);
    float dloss = (loss_mode == BOUNDS_MSE) ? (2.0f * ex) : ((ex < 1.0f) ? ex : 1.0f);
    float d_ex = (ex > 0.0f) ? ((diff > 0.0f) ? dloss : -dloss) : 0.0f;

    gact_buf[i] = go * d_ex * stretch;
}
"""

@lru_cache(maxsize = 1)
def compile_beta_lib():
    return torch.mps.compile_shader(METAL_SOURCE)

# backend launchers

def _mps_leaky_tanh_fwd(x: Tensor) -> Tensor:
    out = torch.empty_like(x)
    launch_1d(compile_beta_lib().leaky_tanh_fwd, x.numel(), x, out, x.numel())
    return out

def _mps_leaky_tanh_bwd(grad_out: Tensor, y: Tensor, leak: float) -> Tensor:
    grad_in = torch.empty_like(y)
    launch_1d(compile_beta_lib().leaky_tanh_bwd, y.numel(), grad_out, y, grad_in, y.numel(), float(leak))
    return grad_in

def _mps_params_transform_fwd(params: Tensor, spec: TransformSpec):
    dev = params.device
    batch_shape = params.shape[:-1]
    b = spec.bounds

    out0 = torch.empty_like(params) if spec.out_mode == OUT_AB else torch.empty(batch_shape, device = dev, dtype = torch.float32)
    out1 = torch.empty(batch_shape, device = dev, dtype = torch.float32) if spec.out_mode == OUT_TRANSFORMED else dummy_buf(dev)

    launch_1d(
        compile_beta_lib().params_transform_fwd, spec.num_elems,
        params, b.low_buf, b.scale_buf, b.unit_eps_buf, out0, out1,
        (spec.num_elems, spec.action_dim, spec.out_mode, spec.flags),
        (spec.squash_mode, spec.pos_mode, 0, 0),
        spec.p0, spec.p1, spec.p2, spec.p3
    )
    return (out0, out1) if spec.out_mode == OUT_TRANSFORMED else out0

def _mps_params_transform_bwd(g0: Tensor, g1: Tensor, params: Tensor, spec: TransformSpec, need_flags: int) -> Tensor:
    grad_p = torch.empty_like(params)
    b = spec.bounds

    launch_1d(
        compile_beta_lib().params_transform_bwd, spec.num_elems,
        g0, g1, params, b.scale_buf, b.unit_eps_buf, grad_p,
        (spec.num_elems, spec.action_dim, spec.out_mode, spec.flags),
        (spec.squash_mode, spec.pos_mode, need_flags, 0),
        spec.p0, spec.p1, spec.p2, spec.p3
    )
    return grad_p

def _mps_to_concentrations_fwd(unit_mean: Tensor, conc: Tensor, spec: ConcSpec) -> Tensor:
    ab = torch.empty((*unit_mean.shape, 2), device = unit_mean.device, dtype = torch.float32)
    launch_1d(
        compile_beta_lib().to_concentrations_fwd, spec.num_elems,
        unit_mean, conc, spec.bounds.unit_eps_buf, ab,
        (spec.num_elems, spec.action_dim, spec.flags, 0), spec.p0, spec.p1
    )
    return ab

def _mps_to_concentrations_bwd(
    grad_ab: Tensor, unit_mean: Tensor, conc: Tensor, spec: ConcSpec, need_um: bool, need_c: bool
) -> tuple[Tensor | None, Tensor | None]:
    dev = unit_mean.device
    need = bwd_need_flags(need_um, need_c)
    gum = torch.empty_like(unit_mean) if need_um else dummy_buf(dev)
    gc = torch.empty_like(conc) if need_c else dummy_buf(dev)

    launch_1d(
        compile_beta_lib().to_concentrations_bwd, spec.num_elems,
        grad_ab, unit_mean, conc, spec.bounds.unit_eps_buf, gum, gc,
        (spec.num_elems, spec.action_dim, spec.flags, need), spec.p0, spec.p1
    )
    return (gum if need_um else None), (gc if need_c else None)

def _mps_beta_log_prob_fwd(ab: Tensor, value: Tensor, spec: LogProbSpec) -> Tensor:
    out = torch.empty(spec.num_rows, device = ab.device, dtype = torch.float32)
    b = spec.bounds

    launch_1d(
        compile_beta_lib().beta_log_prob_fwd, spec.num_rows,
        ab, value, b.low_buf, b.scale_buf, b.unit_eps_buf, b.log_scale_buf, out,
        (spec.num_rows, spec.n_dist, spec.action_dim, spec.flags), spec.p0, spec.p1
    )
    return out

def _mps_beta_log_prob_bwd(
    grad_out: Tensor, ab: Tensor, value: Tensor, spec: LogProbSpec, need_ab: bool, need_val: bool
) -> tuple[Tensor | None, Tensor | None]:
    lib = compile_beta_lib()
    dev = ab.device
    b = spec.bounds
    n_k = spec.n_total // spec.n_dist
    need = bwd_need_flags(need_ab, need_val)
    grad_val = torch.empty_like(value) if need_val else dummy_buf(dev)

    if n_k > 64 or not need_ab:
        grad_ab_part = torch.empty((n_k, spec.n_dist, 2), device = dev, dtype = torch.float32) if need_ab else dummy_buf(dev)
        launch_1d(
            lib.beta_log_prob_bwd_flat, spec.n_total,
            grad_out, ab, value, b.low_buf, b.scale_buf, b.unit_eps_buf, grad_ab_part, grad_val,
            (spec.n_total, spec.n_dist, spec.action_dim, spec.flags), (need, 0, 0, 0), spec.p0, spec.p1
        )
        return (grad_ab_part.sum(dim = 0) if need_ab else None), (grad_val if need_val else None)

    grad_ab = torch.empty_like(ab)
    launch_1d(
        lib.beta_log_prob_bwd_ab, spec.n_dist,
        grad_out, ab, value, b.low_buf, b.scale_buf, b.unit_eps_buf, grad_ab, grad_val,
        (spec.n_dist, n_k, spec.action_dim, spec.flags), (need, 0, 0, 0), spec.p0, spec.p1
    )
    return grad_ab, (grad_val if need_val else None)

def _mps_beta_entropy_fwd(ab: Tensor, spec: EntropySpec) -> Tensor:
    out = torch.empty(spec.num_rows, device = ab.device, dtype = torch.float32)
    launch_1d(
        compile_beta_lib().beta_entropy_fwd, spec.num_rows,
        ab, spec.bounds.log_scale_buf, out,
        (spec.num_rows, spec.action_dim, spec.flags, 0), spec.p0
    )
    return out

def _mps_beta_entropy_bwd(grad_out: Tensor, ab: Tensor, spec: EntropySpec) -> Tensor:
    grad_ab = torch.empty_like(ab)
    launch_1d(
        compile_beta_lib().beta_entropy_bwd, spec.n_elems,
        grad_out, ab, grad_ab, (spec.n_elems, spec.action_dim, spec.flags, 0), spec.p0
    )
    return grad_ab

def _mps_beta_kl_fwd(ab_p: Tensor, ab_q: Tensor, spec: KLSpec) -> Tensor:
    out = torch.empty(spec.num_rows, device = ab_p.device, dtype = torch.float32)
    launch_1d(
        compile_beta_lib().beta_kl_fwd, spec.num_rows,
        ab_p, ab_q, out, (spec.num_rows, spec.action_dim, spec.flags, 0)
    )
    return out

def _mps_beta_kl_bwd(
    grad_out: Tensor, ab_p: Tensor, ab_q: Tensor, spec: KLSpec, need_p: bool, need_q: bool
) -> tuple[Tensor | None, Tensor | None]:
    dev = ab_p.device
    need = bwd_need_flags(need_p, need_q)
    gp = torch.empty_like(ab_p) if need_p else dummy_buf(dev)
    gq = torch.empty_like(ab_q) if need_q else dummy_buf(dev)
    launch_1d(
        compile_beta_lib().beta_kl_bwd, spec.n_elems,
        grad_out, ab_p, ab_q, gp, gq, (spec.n_elems, spec.action_dim, spec.flags, need)
    )
    return (gp if need_p else None), (gq if need_q else None)

def _mps_beta_stat_fwd(ab: Tensor, spec: StatSpec) -> Tensor:
    out = torch.empty(spec.n_elems, device = ab.device, dtype = torch.float32)
    b = spec.bounds

    launch_1d(
        compile_beta_lib().beta_stat_fwd, spec.n_elems,
        ab, b.low_buf, b.scale_buf, out,
        (spec.n_elems, spec.action_dim, spec.stat_mode, spec.flags), spec.p0
    )
    return out

def _mps_beta_stat_bwd(grad_out: Tensor, ab: Tensor, spec: StatSpec) -> Tensor:
    grad_ab = torch.empty_like(ab)
    launch_1d(
        compile_beta_lib().beta_stat_bwd, spec.n_elems,
        grad_out, ab, spec.bounds.scale_buf, grad_ab,
        (spec.n_elems, spec.action_dim, spec.stat_mode, spec.flags), spec.p0
    )
    return grad_ab

def _mps_beta_sample_fwd(ab: Tensor, rng_key: Tensor, spec: SampleSpec, need_unit: bool) -> tuple[Tensor, Tensor]:
    dev = ab.device
    b = spec.bounds
    out = torch.empty(spec.n_total, device = dev, dtype = torch.float32)
    unit = torch.empty(spec.n_total, device = dev, dtype = torch.float32) if need_unit else dummy_buf(dev)

    launch_1d(
        compile_beta_lib().beta_sample_fwd, spec.n_total,
        ab, rng_key, b.low_buf, b.scale_buf, out, unit,
        (spec.n_total, spec.n_dist, spec.action_dim, spec.flags), (int(need_unit), 0, 0, 0), spec.p0
    )
    return out, unit

def _mps_beta_rsample_bwd(grad_out: Tensor, ab: Tensor, unit_samples: Tensor, spec: SampleSpec) -> Tensor:
    lib = compile_beta_lib()
    n_k = spec.n_total // spec.n_dist

    if n_k > 32:
        grad_part = torch.empty((n_k, spec.n_dist, 2), device = ab.device, dtype = torch.float32)
        launch_1d(
            lib.beta_rsample_bwd_flat, spec.n_total,
            grad_out, ab, unit_samples, spec.bounds.scale_buf, grad_part,
            (spec.n_total, spec.n_dist, spec.action_dim, spec.flags), spec.p0
        )
        return grad_part.sum(dim = 0)

    grad_ab = torch.empty_like(ab)
    launch_1d(
        lib.beta_rsample_bwd, spec.n_dist,
        grad_out, ab, unit_samples, spec.bounds.scale_buf, grad_ab,
        (spec.n_dist, n_k, spec.action_dim, spec.flags), spec.p0
    )
    return grad_ab

def _mps_out_of_bounds_fwd(action: Tensor, spec: OutOfBoundsSpec) -> Tensor:
    out = torch.empty(spec.num_rows, device = action.device, dtype = torch.float32)
    tb = spec.target_bounds
    sb = spec.self_bounds

    launch_1d(
        compile_beta_lib().out_of_bounds_fwd, spec.num_rows,
        action, tb.low_buf, tb.scale_buf, sb.low_buf, sb.scale_buf, out,
        (spec.num_rows, spec.action_dim, spec.loss_mode, spec.flags), spec.p0
    )
    return out

def _mps_out_of_bounds_bwd(grad_out: Tensor, action: Tensor, spec: OutOfBoundsSpec) -> Tensor:
    grad_act = torch.empty_like(action)
    tb = spec.target_bounds
    sb = spec.self_bounds

    launch_1d(
        compile_beta_lib().out_of_bounds_bwd, spec.n_elems,
        grad_out, action, tb.low_buf, tb.scale_buf, sb.low_buf, sb.scale_buf, grad_act,
        (spec.n_elems, spec.action_dim, spec.loss_mode, spec.flags), spec.p0
    )
    return grad_act

MPS_BACKEND = KernelBackend(
    leaky_tanh_fwd = _mps_leaky_tanh_fwd,
    leaky_tanh_bwd = _mps_leaky_tanh_bwd,
    params_transform_fwd = _mps_params_transform_fwd,
    params_transform_bwd = _mps_params_transform_bwd,
    to_concentrations_fwd = _mps_to_concentrations_fwd,
    to_concentrations_bwd = _mps_to_concentrations_bwd,
    beta_log_prob_fwd = _mps_beta_log_prob_fwd,
    beta_log_prob_bwd = _mps_beta_log_prob_bwd,
    beta_entropy_fwd = _mps_beta_entropy_fwd,
    beta_entropy_bwd = _mps_beta_entropy_bwd,
    beta_kl_fwd = _mps_beta_kl_fwd,
    beta_kl_bwd = _mps_beta_kl_bwd,
    beta_stat_fwd = _mps_beta_stat_fwd,
    beta_stat_bwd = _mps_beta_stat_bwd,
    beta_sample_fwd = _mps_beta_sample_fwd,
    beta_rsample_bwd = _mps_beta_rsample_bwd,
    out_of_bounds_fwd = _mps_out_of_bounds_fwd,
    out_of_bounds_bwd = _mps_out_of_bounds_bwd
)

# public api & backend dispatch aliases

_ops = make_beta_ops(MPS_BACKEND, 'mps')

mps_leaky_tanh            = _ops['leaky_tanh']
mps_params_to_transformed = _ops['params_to_transformed']
mps_params_to_ab          = _ops['params_to_ab']
mps_params_to_mean        = _ops['params_to_mean']
mps_to_concentrations     = _ops['to_concentrations']
mps_beta_log_prob         = _ops['beta_log_prob']
mps_beta_entropy          = _ops['beta_entropy']
mps_beta_kl               = _ops['beta_kl']
mps_beta_mean             = _ops['beta_mean']
mps_beta_mode             = _ops['beta_mode']
mps_beta_variance         = _ops['beta_variance']
mps_beta_sample           = _ops['beta_sample']
mps_beta_rsample          = _ops['beta_rsample']
mps_out_of_bounds_loss    = _ops['out_of_bounds_loss']

can_use               = can_use_mps
leaky_tanh            = mps_leaky_tanh
params_to_transformed = mps_params_to_transformed
params_to_ab          = mps_params_to_ab
params_to_mean        = mps_params_to_mean
to_concentrations     = mps_to_concentrations
beta_log_prob         = mps_beta_log_prob
beta_entropy          = mps_beta_entropy
beta_kl               = mps_beta_kl
beta_mean             = mps_beta_mean
beta_mode             = mps_beta_mode
beta_variance         = mps_beta_variance
beta_sample           = mps_beta_sample
beta_rsample          = mps_beta_rsample
out_of_bounds_loss    = mps_out_of_bounds_loss
