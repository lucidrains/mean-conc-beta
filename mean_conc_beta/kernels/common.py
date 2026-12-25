"""
shared dispatch, input preparation, and autograd glue for fused mps / triton beta kernels
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import torch
from torch import Size, Tensor
from torch.autograd.function import once_differentiable

# constants

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

SQUASH_TANH       = 0
SQUASH_SOFTSIGN   = 1
SQUASH_ALGEBRAIC  = 2
SQUASH_LEAKY_TANH = 3

POS_EXP      = 0
POS_SOFTPLUS = 1
POS_ELU      = 2

OUT_TRANSFORMED = 0
OUT_AB          = 1
OUT_MEAN        = 2

STAT_MEAN     = 0
STAT_MODE     = 1
STAT_VARIANCE = 2

BOUNDS_MSE   = 0
BOUNDS_HUBER = 1

# bitmask flags shared between metal and triton kernels

FLAG_ALPHA_BETA        = 1 << 0
FLAG_HAS_CLAMP_EXP     = 1 << 1
FLAG_UNIMODAL          = 1 << 2
FLAG_HAS_MAX_FLOOR     = 1 << 3
FLAG_DETACH_UNIMODAL   = 1 << 4
FLAG_PER_ACTION_BOUNDS = 1 << 5
FLAG_DETACH_MEAN       = 1 << 6
FLAG_INCLUDE_LOG_SCALE = 1 << 7
FLAG_NEGATE            = 1 << 8
FLAG_HAS_OVERSHOOT     = 1 << 9
FLAG_CLAMP_MEAN        = 1 << 10
FLAG_SUM_ACTION_DIM    = 1 << 11

BWD_NEED_0 = 1 << 0
BWD_NEED_1 = 1 << 1

# helpers

def exists(val) -> bool:
    return val is not None

def default(val, d):
    return val if exists(val) else d

def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den

def maybe_sum_action_dim(t: Tensor, sum_action_dim: bool, fuse_sum: bool) -> Tensor:
    return t.sum(dim = -1) if (sum_action_dim and not fuse_sum) else t

def pack_flags(*pairs: tuple[int, bool]) -> int:
    return sum(bit for bit, cond in pairs if cond)

def bwd_need_flags(need_0: bool, need_1: bool) -> int:
    return pack_flags((BWD_NEED_0, need_0), (BWD_NEED_1, need_1))

def dtype_limits(dtype: torch.dtype) -> tuple[float, float]:
    finfo = torch.finfo(dtype)
    return float(finfo.tiny), float(1. - finfo.eps / 2.)

def tensors_compatible(device_type: str, tensors: tuple[Tensor | None, ...]) -> bool:
    ref_device = None

    for t in tensors:
        if not torch.is_tensor(t):
            continue
        if t.device.type != device_type or t.numel() == 0:
            return False
        if ref_device is None:
            ref_device = t.device
        elif t.device != ref_device:
            return False
        if t.is_complex() or (t.is_floating_point() and t.dtype not in SUPPORTED_DTYPES):
            return False

    return exists(ref_device)

@lru_cache(maxsize = 8)
def dummy_buf(device: torch.device, dtype: torch.dtype = torch.float32) -> Tensor:
    # allocate outside inference_mode so cached placeholders can never poison autograd ctx

    with torch.inference_mode(False), torch.no_grad():
        return torch.empty(1, device = device, dtype = dtype)

def to_fp32_contig(t: Tensor) -> Tensor:
    if t.dtype != torch.float32:
        t = t.float()
    return t if t.is_contiguous() else t.contiguous()

def cast_back(t: Tensor | None, dtype: torch.dtype) -> Tensor | None:
    if not exists(t) or t.dtype == dtype:
        return t
    return t.to(dtype)

def check_pair_tensor(t: Tensor) -> tuple[tuple[int, ...], int] | None:
    if t.ndim < 1 or t.shape[-1] != 2:
        return None
    batch_shape = tuple(t.shape[:-1])
    num_elems = math.prod(batch_shape) if batch_shape else 1
    return (batch_shape, num_elems) if num_elems > 0 else None

def resolve_sum_reduction(
    sum_action_dim: bool,
    batch_shape: tuple[int, ...],
    bounds: BoundsBufs | None = None,
    dist_batch: tuple[int, ...] | None = None
) -> tuple[bool, int, int, tuple[int, ...]]:
    n_elems = math.prod(batch_shape) if batch_shape else 1
    if not sum_action_dim or len(batch_shape) == 0:
        return False, n_elems, 1, batch_shape

    action_dim = batch_shape[-1]
    out_shape = batch_shape[:-1]
    num_rows = math.prod(out_shape) if out_shape else 1

    # fuse small inner action reductions in registers; leave wide / tiny-batch reductions parallel

    fuse = (action_dim <= 64) and (num_rows >= 32 or action_dim <= 8)
    if fuse and exists(bounds) and bounds.per_action and bounds.action_dim != action_dim:
        fuse = False
    if fuse and exists(dist_batch) and len(dist_batch) > 0 and dist_batch[-1] != action_dim:
        fuse = False

    return fuse, (num_rows if fuse else n_elems), action_dim, (out_shape if fuse else batch_shape)

def make_rng_key(device: torch.device) -> Tensor:
    # 2 x non-negative int32 on device: zero cpu sync, respects manual_seed

    with torch.no_grad():
        return torch.randint(0, (1 << 31) - 1, (2,), device = device, dtype = torch.int32)

# bounds & specs

class BoundsBufs(NamedTuple):
    low_buf: Tensor
    scale_buf: Tensor
    unit_eps_buf: Tensor
    log_scale_buf: Tensor
    low_s: float
    scale_s: float
    unit_eps_s: float
    log_scale_s: float
    per_action: bool
    action_dim: int

    @property
    def scalars(self) -> tuple[float, float, float, float]:
        return (self.low_s, self.scale_s, self.unit_eps_s, self.log_scale_s)

def _bound_scalar(val: Tensor | float | None, default_val: float = 0.) -> float:
    if not exists(val):
        return default_val
    return float(val.item()) if torch.is_tensor(val) else float(val)

def prepare_bounds(
    low: Tensor | float | None,
    scale: Tensor | float | None,
    unit_eps: Tensor | float | None,
    log_scale: Tensor | float | None,
    device: torch.device,
    batch_shape: tuple[int, ...]
) -> BoundsBufs | None:
    vals = (low, scale, unit_eps, log_scale)
    is_per_action = any(torch.is_tensor(v) and v.ndim > 0 for v in vals)
    has_gpu_scalar = (not is_per_action) and any(
        torch.is_tensor(v) and v.ndim == 0 and v.device.type != 'cpu' for v in vals
    )

    if not is_per_action and not has_gpu_scalar:
        low_s = _bound_scalar(low, -1.)
        scale_s = _bound_scalar(scale, 2.)
        ue_s = _bound_scalar(unit_eps, 0.)
        ls_s = _bound_scalar(log_scale, math.log(scale_s) if scale_s > 0. else 0.)
        d = dummy_buf(device)
        return BoundsBufs(d, d, d, d, low_s, scale_s, ue_s, ls_s, False, 1)

    if is_per_action:
        ref_t = next(t for t in vals if torch.is_tensor(t) and t.ndim > 0)
        if ref_t.ndim != 1 or len(batch_shape) == 0 or batch_shape[-1] != ref_t.shape[0]:
            return None
        action_dim = ref_t.shape[0]
    else:
        # keep 0-d gpu bounds on device as 1-element buffers so we never trigger .item() host sync
        action_dim = 1

    def to_1d(v, fallback: float = 0.) -> Tensor:
        if not exists(v):
            return torch.full((action_dim,), fallback, device = device, dtype = torch.float32)
        if not torch.is_tensor(v):
            return torch.full((action_dim,), float(v), device = device, dtype = torch.float32)
        t = v if (v.device == device and v.dtype == torch.float32) else v.to(device = device, dtype = torch.float32)
        if t.ndim == 0:
            t = t.reshape(1) if action_dim == 1 else t.expand(action_dim)
        return t if t.is_contiguous() else t.contiguous()

    low_b = to_1d(low, -1.)
    scale_b = to_1d(scale, 2.)
    ue_b = to_1d(unit_eps, 0.)
    ls_b = to_1d(log_scale) if exists(log_scale) else scale_b.log()

    return BoundsBufs(low_b, scale_b, ue_b, ls_b, 0., 1., 0., 0., True, action_dim)

def promote_bounds_per_action(b: BoundsBufs, action_dim: int, device: torch.device, batch_shape: tuple[int, ...]) -> BoundsBufs:
    if b.per_action:
        return b
    return prepare_bounds(
        torch.full((action_dim,), b.low_s, device = device),
        torch.full((action_dim,), b.scale_s, device = device),
        None, None, device, batch_shape
    )

class TransformSpec(NamedTuple):
    num_elems: int
    action_dim: int
    out_mode: int
    squash_mode: int
    pos_mode: int
    flags: int
    leak: float
    raw_init_conc: float
    min_conc: float
    temperature: float
    clamp_lo: float
    clamp_hi: float
    eps: float
    max_floor: float
    finfo_tiny: float
    max_hi: float
    bounds: BoundsBufs

    @property
    def p0(self):
        return (self.leak, self.raw_init_conc, self.min_conc, self.temperature)

    @property
    def p1(self):
        return (self.clamp_lo, self.clamp_hi, self.eps, self.max_floor)

    @property
    def p2(self):
        return (self.finfo_tiny, self.max_hi, self.bounds.low_s, self.bounds.scale_s)

    @property
    def p3(self):
        return (self.bounds.unit_eps_s, self.bounds.log_scale_s, 0., 0.)

class ConcSpec(NamedTuple):
    num_elems: int
    action_dim: int
    flags: int
    eps: float
    max_floor: float
    finfo_tiny: float
    max_hi: float
    bounds: BoundsBufs

    @property
    def p0(self):
        return (self.eps, self.max_floor, self.finfo_tiny, self.max_hi)

    @property
    def p1(self):
        return (self.bounds.unit_eps_s, 0., 0., 0.)

class LogProbSpec(NamedTuple):
    n_total: int
    n_dist: int
    num_rows: int
    action_dim: int
    fuse_sum: bool
    flags: int
    finfo_tiny: float
    max_hi: float
    bounds: BoundsBufs

    @property
    def p0(self):
        return self.bounds.scalars

    @property
    def p1(self):
        return (self.finfo_tiny, self.max_hi, 0., 0.)

class EntropySpec(NamedTuple):
    n_elems: int
    num_rows: int
    action_dim: int
    fuse_sum: bool
    flags: int
    finfo_tiny: float
    bounds: BoundsBufs

    @property
    def p0(self):
        return (self.bounds.log_scale_s, self.finfo_tiny, 0., 0.)

class KLSpec(NamedTuple):
    n_elems: int
    num_rows: int
    action_dim: int
    fuse_sum: bool
    flags: int

class StatSpec(NamedTuple):
    n_elems: int
    action_dim: int
    stat_mode: int
    flags: int
    bounds: BoundsBufs

    @property
    def p0(self):
        return (self.bounds.low_s, self.bounds.scale_s, 0., 0.)

class SampleSpec(NamedTuple):
    n_total: int
    n_dist: int
    action_dim: int
    flags: int
    finfo_tiny: float
    max_hi: float
    bounds: BoundsBufs

    @property
    def p0(self):
        return (self.bounds.low_s, self.bounds.scale_s, self.finfo_tiny, self.max_hi)

class OutOfBoundsSpec(NamedTuple):
    n_elems: int
    num_rows: int
    action_dim: int
    loss_mode: int
    fuse_sum: bool
    flags: int
    overshoot: float
    target_bounds: BoundsBufs
    self_bounds: BoundsBufs

    @property
    def p0(self):
        return (
            self.target_bounds.low_s,
            self.target_bounds.low_s + self.target_bounds.scale_s,
            self.self_bounds.low_s + 0.5 * self.self_bounds.scale_s,
            self.overshoot
        )

class KernelBackend(NamedTuple):
    leaky_tanh_fwd: Callable
    leaky_tanh_bwd: Callable
    params_transform_fwd: Callable
    params_transform_bwd: Callable
    to_concentrations_fwd: Callable
    to_concentrations_bwd: Callable
    beta_log_prob_fwd: Callable
    beta_log_prob_bwd: Callable
    beta_entropy_fwd: Callable
    beta_entropy_bwd: Callable
    beta_kl_fwd: Callable
    beta_kl_bwd: Callable
    beta_stat_fwd: Callable
    beta_stat_bwd: Callable
    beta_sample_fwd: Callable
    beta_rsample_bwd: Callable
    out_of_bounds_fwd: Callable
    out_of_bounds_bwd: Callable

# autograd functions

class FusedUnary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, spec, out_shape: tuple[int, ...], fwd_fn: Callable, bwd_fn: Callable) -> Tensor:
        orig_dtype = x.dtype
        x_f32 = to_fp32_contig(x)
        out = fwd_fn(x_f32, spec)

        ctx.save_for_backward(x_f32)
        ctx.spec = spec
        ctx.bwd_fn = bwd_fn
        ctx.orig_dtype = orig_dtype

        return cast_back(out.reshape(out_shape), orig_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        x_f32, = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None

        grad_x = ctx.bwd_fn(to_fp32_contig(grad_out).reshape(-1), x_f32, ctx.spec)
        return cast_back(grad_x.reshape(x_f32.shape), ctx.orig_dtype), None, None, None, None

class FusedBinary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor, spec, out_shape: tuple[int, ...], fwd_fn: Callable, bwd_fn: Callable) -> Tensor:
        out_dtype = torch.promote_types(a.dtype, b.dtype)
        a_f32 = to_fp32_contig(a)
        b_f32 = to_fp32_contig(b)
        out = fwd_fn(a_f32, b_f32, spec)

        ctx.save_for_backward(a_f32, b_f32)
        ctx.spec = spec
        ctx.bwd_fn = bwd_fn
        ctx.dtypes = (a.dtype, b.dtype)

        return cast_back(out.reshape(out_shape), out_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        a_f32, b_f32 = ctx.saved_tensors
        need_a, need_b = ctx.needs_input_grad[:2]
        if not (need_a or need_b):
            return None, None, None, None, None, None

        ga, gb = ctx.bwd_fn(to_fp32_contig(grad_out).reshape(-1), a_f32, b_f32, ctx.spec, need_a, need_b)
        da, db = ctx.dtypes
        return (
            cast_back(ga.reshape(a_f32.shape), da) if exists(ga) else None,
            cast_back(gb.reshape(b_f32.shape), db) if exists(gb) else None,
            None, None, None, None
        )

class FusedLeakyTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, leak: float, backend: KernelBackend) -> Tensor:
        orig_dtype = x.dtype
        out = backend.leaky_tanh_fwd(to_fp32_contig(x))

        ctx.save_for_backward(out)
        ctx.leak = leak
        ctx.orig_dtype = orig_dtype
        ctx.backend = backend

        return cast_back(out, orig_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        out, = ctx.saved_tensors
        grad_in = ctx.backend.leaky_tanh_bwd(to_fp32_contig(grad_out), out, ctx.leak)
        return cast_back(grad_in, ctx.orig_dtype), None, None

class FusedParamsToTransformed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, params: Tensor, spec: TransformSpec, backend: KernelBackend):
        orig_dtype = params.dtype
        params_f32 = to_fp32_contig(params)
        unit_mean, conc = backend.params_transform_fwd(params_f32, spec)

        ctx.save_for_backward(params_f32)
        ctx.spec = spec
        ctx.orig_dtype = orig_dtype
        ctx.backend = backend

        return cast_back(unit_mean, orig_dtype), cast_back(conc, orig_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_um: Tensor | None, grad_conc: Tensor | None):
        params_f32, = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None

        g0 = to_fp32_contig(grad_um) if exists(grad_um) else None
        g1 = to_fp32_contig(grad_conc) if exists(grad_conc) else None
        if not exists(g0) and not exists(g1):
            return torch.zeros_like(params_f32, dtype = ctx.orig_dtype), None, None

        dev = params_f32.device
        need = bwd_need_flags(exists(g0), exists(g1))
        grad_p = ctx.backend.params_transform_bwd(
            g0 if exists(g0) else dummy_buf(dev),
            g1 if exists(g1) else dummy_buf(dev),
            params_f32, ctx.spec, need
        )
        return cast_back(grad_p, ctx.orig_dtype), None, None

class FusedBetaRSample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ab: Tensor, spec: SampleSpec, out_shape: tuple[int, ...], backend: KernelBackend) -> Tensor:
        orig_dtype = ab.dtype
        ab_f32 = to_fp32_contig(ab)
        samples, unit_samples = backend.beta_sample_fwd(ab_f32, make_rng_key(ab_f32.device), spec, need_unit = True)

        ctx.save_for_backward(ab_f32, unit_samples)
        ctx.spec = spec
        ctx.orig_dtype = orig_dtype
        ctx.backend = backend

        return cast_back(samples.reshape(out_shape), orig_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        ab_f32, unit_samples = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None

        grad_ab = ctx.backend.beta_rsample_bwd(to_fp32_contig(grad_out).reshape(-1), ab_f32, unit_samples, ctx.spec)
        return cast_back(grad_ab.reshape(ab_f32.shape), ctx.orig_dtype), None, None, None

# unified entry points & public api factory

def _run_params_transform(
    backend: KernelBackend,
    params: Tensor,
    out_mode: int,
    *,
    squash_mode: int = SQUASH_LEAKY_TANH,
    leak: float = 0.01,
    pos_mode: int = POS_SOFTPLUS,
    raw_init_conc: float = 0.,
    min_conc: float = 0.,
    clamp_exp: tuple[float, float] | None = None,
    temperature: float = 1.,
    param_with_alpha_beta: bool = False,
    unimodal: bool = True,
    max_unimodal_floor: float | None = 50.,
    detach_unimodal: bool = True,
    eps: float = 1e-5,
    low: Tensor | float = -1.,
    scale: Tensor | float = 2.,
    unit_eps: Tensor | float = 5e-6
):
    checked = check_pair_tensor(params)
    if not exists(checked):
        return None
    batch_shape, num_elems = checked

    bounds = prepare_bounds(low, scale, unit_eps, None, params.device, batch_shape)
    if not exists(bounds):
        return None

    has_clamp = exists(clamp_exp) and (pos_mode == POS_EXP)
    clamp_lo, clamp_hi = (float(clamp_exp[0]), float(clamp_exp[1])) if has_clamp else (0., 0.)
    has_max_floor = unimodal and exists(max_unimodal_floor)
    finfo_tiny, max_hi = dtype_limits(params.dtype)

    flags = pack_flags(
        (FLAG_ALPHA_BETA, param_with_alpha_beta),
        (FLAG_HAS_CLAMP_EXP, has_clamp),
        (FLAG_UNIMODAL, unimodal),
        (FLAG_HAS_MAX_FLOOR, has_max_floor),
        (FLAG_DETACH_UNIMODAL, detach_unimodal),
        (FLAG_PER_ACTION_BOUNDS, bounds.per_action)
    )

    spec = TransformSpec(
        num_elems = num_elems,
        action_dim = bounds.action_dim,
        out_mode = out_mode,
        squash_mode = squash_mode,
        pos_mode = pos_mode,
        flags = flags,
        leak = float(leak),
        raw_init_conc = float(raw_init_conc),
        min_conc = float(min_conc),
        temperature = float(temperature),
        clamp_lo = clamp_lo,
        clamp_hi = clamp_hi,
        eps = float(eps),
        max_floor = float(max_unimodal_floor) if has_max_floor else 0.,
        finfo_tiny = finfo_tiny,
        max_hi = max_hi,
        bounds = bounds
    )

    with torch.autocast(device_type = params.device.type, enabled = False):
        if out_mode == OUT_TRANSFORMED:
            return FusedParamsToTransformed.apply(params, spec, backend)
        out_shape = tuple(params.shape) if out_mode == OUT_AB else batch_shape
        bwd_single = lambda go, p, s: backend.params_transform_bwd(go, dummy_buf(p.device), p, s, BWD_NEED_0)
        return FusedUnary.apply(params, spec, out_shape, backend.params_transform_fwd, bwd_single)

def make_beta_ops(backend: KernelBackend, prefix: str):
    def leaky_tanh_op(x: Tensor, leak: float = 0.01) -> Tensor:
        with torch.autocast(device_type = x.device.type, enabled = False):
            return FusedLeakyTanh.apply(x, float(leak), backend)

    def params_to_transformed_op(params: Tensor, **kwargs):
        return _run_params_transform(backend, params, OUT_TRANSFORMED, **kwargs)

    def params_to_ab_op(params: Tensor, **kwargs):
        return _run_params_transform(backend, params, OUT_AB, **kwargs)

    def params_to_mean_op(params: Tensor, **kwargs):
        return _run_params_transform(backend, params, OUT_MEAN, **kwargs)

    def to_concentrations_op(
        unit_mean: Tensor,
        conc: Tensor,
        *,
        clamp_mean: bool = False,
        unimodal: bool = False,
        max_unimodal_floor: float | None = 50.,
        detach_unimodal: bool = True,
        eps: float = 1e-5,
        unit_eps: Tensor | float = 0.
    ) -> Tensor | None:
        unit_mean, conc = torch.broadcast_tensors(unit_mean, conc)
        batch_shape = tuple(unit_mean.shape)
        num_elems = unit_mean.numel()
        if num_elems == 0:
            return None

        bounds = prepare_bounds(None, None, unit_eps, None, unit_mean.device, batch_shape)
        if not exists(bounds):
            return None

        finfo_tiny, max_hi = dtype_limits(torch.promote_types(unit_mean.dtype, conc.dtype))
        has_max_floor = unimodal and exists(max_unimodal_floor)
        flags = pack_flags(
            (FLAG_CLAMP_MEAN, clamp_mean),
            (FLAG_UNIMODAL, unimodal),
            (FLAG_HAS_MAX_FLOOR, has_max_floor),
            (FLAG_DETACH_UNIMODAL, detach_unimodal),
            (FLAG_PER_ACTION_BOUNDS, bounds.per_action)
        )

        spec = ConcSpec(
            num_elems = num_elems,
            action_dim = bounds.action_dim,
            flags = flags,
            eps = float(eps),
            max_floor = float(max_unimodal_floor) if has_max_floor else 0.,
            finfo_tiny = finfo_tiny,
            max_hi = max_hi,
            bounds = bounds
        )

        with torch.autocast(device_type = unit_mean.device.type, enabled = False):
            return FusedBinary.apply(
                unit_mean, conc, spec, (*batch_shape, 2),
                backend.to_concentrations_fwd, backend.to_concentrations_bwd
            )

    def beta_log_prob_op(
        ab: Tensor,
        value: Tensor,
        *,
        low: Tensor | float = -1.,
        scale: Tensor | float = 2.,
        unit_eps: Tensor | float = 5e-6,
        log_scale: Tensor | float | None = None,
        sum_action_dim: bool = False
    ) -> Tensor | None:
        checked = check_pair_tensor(ab)
        if not exists(checked):
            return None
        ab_batch, _ = checked
        val_shape = tuple(value.shape)

        # fast path: exact shape match or leading sample_shape broadcast over ab_batch

        if len(val_shape) >= len(ab_batch) and (len(ab_batch) == 0 or val_shape[-len(ab_batch):] == ab_batch):
            full_shape = val_shape
            ab_eff = ab
            val_eff = value
        else:
            full_shape = tuple(torch.broadcast_shapes(ab_batch, val_shape))
            ab_eff = ab.expand(*full_shape, 2)
            val_eff = value.expand(full_shape)
            ab_batch = full_shape

        n_total = math.prod(full_shape) if full_shape else 1
        n_dist = math.prod(ab_batch) if ab_batch else 1
        if n_total == 0 or n_dist == 0:
            return None

        bounds = prepare_bounds(low, scale, unit_eps, log_scale, ab.device, full_shape)
        if not exists(bounds):
            return None

        fuse_sum, num_rows, red_dim, out_shape = resolve_sum_reduction(sum_action_dim, full_shape, bounds, ab_batch)
        finfo_tiny, max_hi = dtype_limits(torch.promote_types(ab.dtype, value.dtype))

        spec = LogProbSpec(
            n_total = n_total,
            n_dist = n_dist,
            num_rows = num_rows,
            action_dim = red_dim if fuse_sum else bounds.action_dim,
            fuse_sum = fuse_sum,
            flags = pack_flags((FLAG_PER_ACTION_BOUNDS, bounds.per_action), (FLAG_SUM_ACTION_DIM, fuse_sum)),
            finfo_tiny = finfo_tiny,
            max_hi = max_hi,
            bounds = bounds
        )

        with torch.autocast(device_type = ab.device.type, enabled = False):
            res = FusedBinary.apply(ab_eff, val_eff, spec, out_shape, backend.beta_log_prob_fwd, backend.beta_log_prob_bwd)
            return maybe_sum_action_dim(res, sum_action_dim, fuse_sum)

    def beta_entropy_op(
        ab: Tensor,
        *,
        log_scale: Tensor | float | None = None,
        detach_mean: bool = False,
        include_log_scale: bool = True,
        negate: bool = False,
        sum_action_dim: bool = False
    ) -> Tensor | None:
        checked = check_pair_tensor(ab)
        if not exists(checked):
            return None
        batch_shape, n_elems = checked

        bounds = prepare_bounds(None, None, None, log_scale if include_log_scale else 0., ab.device, batch_shape)
        if not exists(bounds):
            return None

        fuse_sum, num_rows, red_dim, out_shape = resolve_sum_reduction(sum_action_dim, batch_shape, bounds)
        finfo_tiny, _ = dtype_limits(ab.dtype)

        flags = pack_flags(
            (FLAG_DETACH_MEAN, detach_mean),
            (FLAG_INCLUDE_LOG_SCALE, include_log_scale),
            (FLAG_NEGATE, negate),
            (FLAG_PER_ACTION_BOUNDS, bounds.per_action),
            (FLAG_SUM_ACTION_DIM, fuse_sum)
        )

        spec = EntropySpec(
            n_elems = n_elems,
            num_rows = num_rows,
            action_dim = red_dim if fuse_sum else bounds.action_dim,
            fuse_sum = fuse_sum,
            flags = flags,
            finfo_tiny = finfo_tiny,
            bounds = bounds
        )

        with torch.autocast(device_type = ab.device.type, enabled = False):
            res = FusedUnary.apply(ab, spec, out_shape, backend.beta_entropy_fwd, backend.beta_entropy_bwd)
            return maybe_sum_action_dim(res, sum_action_dim, fuse_sum)

    def beta_kl_op(
        ab_p: Tensor,
        ab_q: Tensor,
        *,
        sum_action_dim: bool = False
    ) -> Tensor | None:
        checked_p = check_pair_tensor(ab_p)
        checked_q = check_pair_tensor(ab_q)
        if not exists(checked_p) or not exists(checked_q):
            return None

        batch_shape = tuple(torch.broadcast_shapes(checked_p[0], checked_q[0]))
        n_elems = math.prod(batch_shape) if batch_shape else 1

        fuse_sum, num_rows, red_dim, out_shape = resolve_sum_reduction(sum_action_dim, batch_shape)
        spec = KLSpec(
            n_elems = n_elems,
            num_rows = num_rows,
            action_dim = red_dim if fuse_sum else 1,
            fuse_sum = fuse_sum,
            flags = FLAG_SUM_ACTION_DIM if fuse_sum else 0
        )

        with torch.autocast(device_type = ab_p.device.type, enabled = False):
            res = FusedBinary.apply(
                ab_p.expand(*batch_shape, 2), ab_q.expand(*batch_shape, 2),
                spec, out_shape, backend.beta_kl_fwd, backend.beta_kl_bwd
            )
            return maybe_sum_action_dim(res, sum_action_dim, fuse_sum)

    def _beta_stat_op(
        ab: Tensor,
        stat_mode: int,
        *,
        low: Tensor | float = -1.,
        scale: Tensor | float = 2.
    ) -> Tensor | None:
        checked = check_pair_tensor(ab)
        if not exists(checked):
            return None
        batch_shape, n_elems = checked

        bounds = prepare_bounds(low, scale, None, None, ab.device, batch_shape)
        if not exists(bounds):
            return None

        spec = StatSpec(
            n_elems = n_elems,
            action_dim = bounds.action_dim,
            stat_mode = stat_mode,
            flags = FLAG_PER_ACTION_BOUNDS if bounds.per_action else 0,
            bounds = bounds
        )

        with torch.autocast(device_type = ab.device.type, enabled = False):
            return FusedUnary.apply(ab, spec, batch_shape, backend.beta_stat_fwd, backend.beta_stat_bwd)

    def beta_mean_op(ab: Tensor, *, low: Tensor | float = -1., scale: Tensor | float = 2.) -> Tensor | None:
        return _beta_stat_op(ab, STAT_MEAN, low = low, scale = scale)

    def beta_mode_op(ab: Tensor, *, low: Tensor | float = -1., scale: Tensor | float = 2.) -> Tensor | None:
        return _beta_stat_op(ab, STAT_MODE, low = low, scale = scale)

    def beta_variance_op(ab: Tensor, *, low: Tensor | float = -1., scale: Tensor | float = 2.) -> Tensor | None:
        return _beta_stat_op(ab, STAT_VARIANCE, low = low, scale = scale)

    def _prep_sample(ab: Tensor, sample_shape: Size | tuple[int, ...], low: Tensor | float, scale: Tensor | float):
        checked = check_pair_tensor(ab)
        if not exists(checked):
            return None
        ab_batch, n_dist = checked
        out_shape = (*sample_shape, *ab_batch)
        n_total = math.prod(out_shape) if out_shape else 1
        if n_total == 0:
            return None

        bounds = prepare_bounds(low, scale, None, None, ab.device, out_shape)
        if not exists(bounds):
            return None

        finfo_tiny, max_hi = dtype_limits(ab.dtype)
        spec = SampleSpec(
            n_total = n_total,
            n_dist = n_dist,
            action_dim = bounds.action_dim,
            flags = FLAG_PER_ACTION_BOUNDS if bounds.per_action else 0,
            finfo_tiny = finfo_tiny,
            max_hi = max_hi,
            bounds = bounds
        )
        return spec, out_shape

    def beta_sample_op(
        ab: Tensor,
        sample_shape: Size | tuple[int, ...] = (),
        *,
        low: Tensor | float = -1.,
        scale: Tensor | float = 2.
    ) -> Tensor | None:
        prepped = _prep_sample(ab, sample_shape, low, scale)
        if not exists(prepped):
            return None
        spec, out_shape = prepped
        with torch.no_grad(), torch.autocast(device_type = ab.device.type, enabled = False):
            ab_f32 = to_fp32_contig(ab)
            samples, _ = backend.beta_sample_fwd(ab_f32, make_rng_key(ab_f32.device), spec, need_unit = False)
            return cast_back(samples.reshape(out_shape), ab.dtype)

    def beta_rsample_op(
        ab: Tensor,
        sample_shape: Size | tuple[int, ...] = (),
        *,
        low: Tensor | float = -1.,
        scale: Tensor | float = 2.
    ) -> Tensor | None:
        prepped = _prep_sample(ab, sample_shape, low, scale)
        if not exists(prepped):
            return None
        spec, out_shape = prepped
        with torch.autocast(device_type = ab.device.type, enabled = False):
            return FusedBetaRSample.apply(ab, spec, out_shape, backend)

    def out_of_bounds_loss_op(
        action: Tensor,
        *,
        low: Tensor | float = -1.,
        high: Tensor | float = 1.,
        self_low: Tensor | float | None = None,
        self_high: Tensor | float | None = None,
        overshoot: float | None = None,
        loss_mode: int = BOUNDS_MSE,
        sum_action_dim: bool = True
    ) -> Tensor | None:
        batch_shape = tuple(action.shape)
        n_elems = action.numel()
        if n_elems == 0:
            return None

        target_bounds = prepare_bounds(low, high - low, None, None, action.device, batch_shape)
        if not exists(target_bounds):
            return None

        has_overshoot = exists(overshoot)
        if has_overshoot and exists(self_low) and exists(self_high):
            self_bounds = prepare_bounds(self_low, self_high - self_low, None, None, action.device, batch_shape)
            if not exists(self_bounds):
                return None
        else:
            self_bounds = target_bounds

        if target_bounds.per_action != self_bounds.per_action:
            a_dim = max(target_bounds.action_dim, self_bounds.action_dim)
            target_bounds = promote_bounds_per_action(target_bounds, a_dim, action.device, batch_shape)
            self_bounds = promote_bounds_per_action(self_bounds, a_dim, action.device, batch_shape)

        fuse_sum, num_rows, red_dim, out_shape = resolve_sum_reduction(sum_action_dim, batch_shape, target_bounds)
        flags = pack_flags(
            (FLAG_HAS_OVERSHOOT, has_overshoot),
            (FLAG_PER_ACTION_BOUNDS, target_bounds.per_action),
            (FLAG_SUM_ACTION_DIM, fuse_sum)
        )

        spec = OutOfBoundsSpec(
            n_elems = n_elems,
            num_rows = num_rows,
            action_dim = red_dim if fuse_sum else target_bounds.action_dim,
            loss_mode = loss_mode,
            fuse_sum = fuse_sum,
            flags = flags,
            overshoot = float(overshoot) if has_overshoot else 0.,
            target_bounds = target_bounds,
            self_bounds = self_bounds
        )

        with torch.autocast(device_type = action.device.type, enabled = False):
            res = FusedUnary.apply(action, spec, out_shape, backend.out_of_bounds_fwd, backend.out_of_bounds_bwd)
            return maybe_sum_action_dim(res, sum_action_dim, fuse_sum)

    ops = dict(
        leaky_tanh = leaky_tanh_op,
        params_to_transformed = params_to_transformed_op,
        params_to_ab = params_to_ab_op,
        params_to_mean = params_to_mean_op,
        to_concentrations = to_concentrations_op,
        beta_log_prob = beta_log_prob_op,
        beta_entropy = beta_entropy_op,
        beta_kl = beta_kl_op,
        beta_mean = beta_mean_op,
        beta_mode = beta_mode_op,
        beta_variance = beta_variance_op,
        beta_sample = beta_sample_op,
        beta_rsample = beta_rsample_op,
        out_of_bounds_loss = out_of_bounds_loss_op
    )

    for name, fn in ops.items():
        fn.__name__ = f'{prefix}_{name}'

    return ops
