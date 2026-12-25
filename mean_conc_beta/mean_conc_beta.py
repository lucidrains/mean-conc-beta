from __future__ import annotations

import math
from collections import namedtuple
from functools import wraps

import torch
import torch.nn.functional as F
from numpy import ndarray
from torch import Size, Tensor, as_tensor, is_tensor
from torch.autograd import Function
from torch.distributions import (
    AffineTransform,
    Beta as _Beta,
    Dirichlet,
    Distribution,
    TransformedDistribution
)
from torch.distributions.kl import register_kl
from torch.nn import Module

from torch_einops_utils import kl_divergence

from mean_conc_beta.kernels import (
    BOUNDS_HUBER,
    BOUNDS_MSE,
    POS_ELU,
    POS_EXP,
    POS_SOFTPLUS,
    SQUASH_ALGEBRAIC,
    SQUASH_LEAKY_TANH,
    SQUASH_SOFTSIGN,
    SQUASH_TANH,
    is_fused_kernel_available,
    resolve_kernels,
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def identity(t, *args, **kwargs):
    return t

def straight_through(x: Tensor, y: Tensor) -> Tensor:
    return x + (y - x).detach()

def parse_sample_shape(sample_shape) -> Size:
    return Size((sample_shape,) if isinstance(sample_shape, int) else sample_shape)

def to_like(x, ref: Tensor) -> Tensor:
    if is_tensor(x) and x.device == ref.device and x.dtype == ref.dtype:
        return x
    return as_tensor(x, device = ref.device, dtype = ref.dtype)

def _beta_ab(dist: _Beta) -> Tensor | None:
    dirichlet = getattr(dist, '_dirichlet', None)
    ab = getattr(dirichlet, 'concentration', None)
    if is_tensor(ab) and ab.ndim >= 1 and ab.shape[-1] == 2:
        return ab
    return None

def beta_from_ab(ab: Tensor) -> _Beta:
    dist = object.__new__(_Beta)
    dist._dirichlet = Dirichlet(ab, validate_args = False)
    Distribution.__init__(dist, dist._dirichlet._batch_shape, validate_args = False)
    return dist

def beta_entropy(dist: Distribution, detach_mean: bool = False, use_fused_kernel: bool | None = None) -> Tensor:
    # H(beta) = -kl(beta || uniform)
    if not isinstance(dist, _Beta):
        return dist.entropy()

    if exists(ab := _beta_ab(dist)) and exists(kernels := resolve_kernels(use_fused_kernel, ab)):
        if exists(fused := kernels.beta_entropy(ab, detach_mean = detach_mean, include_log_scale = False)):
            return fused

    if detach_mean:
        conc = dist.concentration1 + dist.concentration0
        dist = to_beta(dist.mean.detach(), conc)

    ones = torch.ones_like(dist.concentration1)
    return -kl_divergence(dist, _Beta(ones, ones, validate_args = False))

def clamp_unit_interval(x: Tensor, eps: float | Tensor) -> Tensor:
    # clamp into (0, 1) at representable bounds - 1. - eps rounds back onto 1. in float32 for small eps,
    # leaving a zero beta concentration
    finfo = torch.finfo(x.dtype)
    max_hi = 1. - finfo.eps / 2

    if not is_tensor(eps):
        lo = min(max(float(eps), finfo.tiny), 0.5)
        hi = min(1. - lo, max_hi)
        return x.clamp(min = lo, max = hi)

    lo = to_like(eps, x).clamp(min = finfo.tiny, max = 0.5)
    hi = (1. - lo).clamp(max = max_hi)
    return x.clamp(min = lo, max = hi)

def clamp(x, low, high):
    if isinstance(x, ndarray):
        return clamp(as_tensor(x), low, high).numpy()

    if not any(map(is_tensor, (x, low, high))):
        return min(max(x, low), high)

    ref = next(t for t in (x, low, high) if is_tensor(t))
    x, low, high = (to_like(v, ref) for v in (x, low, high))

    return x.clamp(min = low, max = high)

# bounds

Bounds = namedtuple('Bounds', ['low', 'high'])

def parse_bounds(bounds) -> Bounds:
    # parses a (low, high) pair or a stack of per-action pairs into a (low, high) tuple

    if isinstance(bounds, Bounds):
        return bounds

    if isinstance(bounds, (tuple, list)) and len(bounds) > 0 and all(map(is_tensor, bounds)):
        bounds = torch.stack(bounds, dim = 0)
    else:
        bounds = as_tensor(bounds)

    assert bounds.ndim in (1, 2) and bounds.shape[-1] == 2, f'bounds must have shape (2,) or (num_actions, 2), got {tuple(bounds.shape)}'

    if not bounds.is_floating_point():
        bounds = bounds.float()

    assert torch.isfinite(bounds).all(), 'bounds must be finite'

    low, high = bounds.unbind(dim = -1)
    assert (low < high).all(), 'lower bounds must be less than upper bounds'
    return Bounds(low, high)

# linear rescale

def rescale_from_to(
    x,
    from_range = (-1., 1.),
    to_range = (-1., 1.)
):
    if isinstance(x, ndarray):
        return rescale_from_to(as_tensor(x), from_range, to_range).numpy()

    from_low, from_high = parse_bounds(from_range)
    to_low, to_high = parse_bounds(to_range)

    ref = x if is_tensor(x) else from_low
    from_low, from_high, to_low, to_high = (to_like(t, ref) for t in (from_low, from_high, to_low, to_high))

    norm = (x - from_low) / (from_high - from_low)
    return to_low + norm * (to_high - to_low)

# deterministic distribution for temperature = 0 (greedy action)

class Deterministic(Distribution):
    has_rsample = True
    arg_constraints = {}

    def __init__(self, value: Tensor):
        self.value = value
        super().__init__(batch_shape = value.shape, validate_args = False)

    def rsample(self, sample_shape = ()):
        return self.value.expand(*parse_sample_shape(sample_shape), *self.batch_shape)

    def sample(self, sample_shape = ()):
        return self.rsample(sample_shape).detach()

    def log_prob(self, value: Tensor) -> Tensor:
        raise NotImplementedError('cannot evaluate log_prob for deterministic distribution (temperature = 0)')

    @property
    def mean(self):
        return self.value

    @property
    def mode(self):
        return self.value

    @property
    def variance(self):
        return torch.zeros_like(self.value)

    def entropy(self):
        return torch.zeros_like(self.value)

@register_kl(Deterministic, Deterministic)
def _kl_deterministic_deterministic(p, q):
    return torch.where(p.value == q.value, torch.zeros_like(p.value), torch.full_like(p.value, float('inf')))

# transformed beta distribution

class TransformedBeta(TransformedDistribution):
    def __init__(
        self,
        base_dist: Distribution,
        transform: AffineTransform,
        entropy_base_dist: Distribution | None = None,
        eps: float = 1e-5,
        detach_entropy_mean: bool = False,
        log_scale: Tensor | None = None,
        unit_eps: float | Tensor | None = None,
        use_fused_kernel: bool | None = None,
        kernel_bounds: tuple[float | Tensor, float | Tensor, float | Tensor] | None = None
    ):
        assert isinstance(transform, AffineTransform), 'TransformedBeta only supports affine transforms'
        assert transform.event_dim == 0, 'TransformedBeta only supports non-event affine transforms'

        self.eps = eps
        self.entropy_base_dist = entropy_base_dist
        self.detach_entropy_mean = detach_entropy_mean
        self.use_fused_kernel = default(use_fused_kernel, is_fused_kernel_available())

        scale = transform.scale
        self.log_scale = log_scale if exists(log_scale) else (scale.log() if is_tensor(scale) else math.log(scale))
        self.unit_eps = unit_eps if exists(unit_eps) else eps / scale
        self._k_low, self._k_scale, self._k_log_scale = default(kernel_bounds, (transform.loc, scale, self.log_scale))
        super().__init__(base_dist, transform, validate_args = False)

    def _try_fused(self, op: str, *args, enabled: bool = True, **kwargs):
        if not (enabled and self.use_fused_kernel and isinstance(self.base_dist, _Beta)):
            return None

        ab = _beta_ab(self.base_dist)
        extra = (a for a in args if is_tensor(a))
        kernels = resolve_kernels(True, ab, *extra) if exists(ab) else None
        return getattr(kernels, op)(ab, *args, **kwargs) if exists(kernels) else None

    def sample(self, sample_shape = ()):
        shape = parse_sample_shape(sample_shape)
        if exists(out := self._try_fused('beta_sample', shape, low = self._k_low, scale = self._k_scale)):
            return out
        return super().sample(shape)

    def rsample(self, sample_shape = ()):
        shape = parse_sample_shape(sample_shape)
        if exists(out := self._try_fused('beta_rsample', shape, low = self._k_low, scale = self._k_scale)):
            return out
        return super().rsample(shape)

    @property
    def transform(self) -> AffineTransform:
        return self.transforms[0]

    @property
    def low(self) -> Tensor:
        return self.transform.loc

    @property
    def high(self) -> Tensor:
        return self.transform.loc + self.transform.scale

    @property
    def bounds(self) -> Bounds:
        return Bounds(self.low, self.high)

    @property
    def scale(self) -> Tensor:
        return self.transform.scale

    def log_prob(
        self,
        value: Tensor,
        eps: float | None = None
    ) -> Tensor:
        # clamp past the affine inverse, as an action space clamp can be rounded back onto the bound at float32

        unit_eps = self.unit_eps if not exists(eps) else eps / self._k_scale
        if exists(out := self._try_fused(
            'beta_log_prob', value,
            low = self._k_low, scale = self._k_scale, unit_eps = unit_eps, log_scale = self._k_log_scale
        )):
            return out

        unit_value = clamp_unit_interval(self.transform.inv(value), unit_eps)
        return self.base_dist.log_prob(unit_value) - self.log_scale

    @property
    def mean(self) -> Tensor:
        if exists(out := self._try_fused('beta_mean', low = self._k_low, scale = self._k_scale)):
            return out
        return self.transform(self.base_dist.mean)

    @property
    def mode(self) -> Tensor:
        if not isinstance(self.base_dist, _Beta):
            return self.transform(self.base_dist.mode)

        if exists(out := self._try_fused('beta_mode', low = self._k_low, scale = self._k_scale)):
            return out

        alpha, beta = self.base_dist.concentration1, self.base_dist.concentration0

        # beta mode (alpha - 1) / (alpha + beta - 2), snapping to the nearest bound for J / U shapes

        a, b = (alpha - 1.).clamp(min = 0.), (beta - 1.).clamp(min = 0.)
        total = a + b

        boundary = torch.where(alpha == beta, 0.5, (alpha > beta).type_as(alpha))
        mode = torch.where(total > 0., a / total.masked_fill(total == 0., 1.), boundary)

        return self.transform(mode)

    @property
    def variance(self) -> Tensor:
        if exists(out := self._try_fused('beta_variance', low = self._k_low, scale = self._k_scale)):
            return out
        return self.base_dist.variance * self.transform.scale ** 2

    def base_entropy(self, detach_mean: bool | None = None) -> Tensor:
        if exists(self.entropy_base_dist):
            return beta_entropy(self.entropy_base_dist, use_fused_kernel = self.use_fused_kernel)

        # detach the mean lazily, so only the concentration is regularized

        detach_mean = default(detach_mean, self.detach_entropy_mean)
        return beta_entropy(self.base_dist, detach_mean = detach_mean, use_fused_kernel = self.use_fused_kernel)

    def entropy(self, detach_mean: bool | None = None) -> Tensor:
        if isinstance(self.base_dist, Deterministic):
            return self.base_dist.value.new_zeros(self.batch_shape)

        if exists(out := self._try_fused(
            'beta_entropy',
            enabled = not exists(self.entropy_base_dist),
            log_scale = self._k_log_scale,
            detach_mean = default(detach_mean, self.detach_entropy_mean),
            include_log_scale = True
        )):
            return out

        return self.base_entropy(detach_mean = detach_mean) + self.log_scale

# within one module both dists share the affine bounds, so the jacobian cancels

def same_affine_param(a, b) -> bool:
    if a is b:
        return True

    a, b = as_tensor(a), as_tensor(b)
    if a.shape != b.shape or a.device != b.device:
        return False

    if a.dtype != b.dtype:
        if a.is_floating_point() and b.is_floating_point():
            dtype = a.dtype if torch.finfo(a.dtype).eps >= torch.finfo(b.dtype).eps else b.dtype
        else:
            dtype = torch.promote_types(a.dtype, b.dtype)

        a, b = a.to(dtype), b.to(dtype)

    return torch.equal(a, b)

def _assert_same_bounds(p: TransformedBeta, q: TransformedBeta):
    same_loc = same_affine_param(p.transform.loc, q.transform.loc)
    same_scale = same_affine_param(p.transform.scale, q.transform.scale)
    assert same_loc and same_scale, 'kl between transformed betas requires matching affine bounds'

def _fused_transformed_kl(
    p: TransformedBeta,
    q: TransformedBeta,
    *,
    enabled: bool = True,
    sum_action_dim: bool = False
) -> Tensor | None:
    if not (isinstance(q.base_dist, _Beta) and exists(ab_q := _beta_ab(q.base_dist))):
        return None

    _assert_same_bounds(p, q)
    return p._try_fused('beta_kl', ab_q, enabled = enabled and q.use_fused_kernel, sum_action_dim = sum_action_dim)

@register_kl(TransformedBeta, TransformedBeta)
def _kl_transformed_beta(p: TransformedBeta, q: TransformedBeta) -> Tensor:
    _assert_same_bounds(p, q)

    if exists(fused := _fused_transformed_kl(p, q)):
        return fused

    return kl_divergence(p.base_dist, q.base_dist)

# directed leaky tanh - exact tanh forward, backward floored at leak only when escaping
# saturation (moving inward towards 0), keeping the vanishing gradient when pushing further in

class DirectedLeakyTanh(Function):
    @staticmethod
    def forward(ctx, x: Tensor, leak: float = 0.01) -> Tensor:
        ctx.leak = leak
        out = x.tanh()
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        out, = ctx.saved_tensors
        sech2 = 1. - out.pow(2)

        # leak is only applied when the gradient step pulls x back towards 0 (escaping saturation)
        escaping = (grad_output * out) > 0.
        leak_grad = sech2.clamp(min = ctx.leak)
        grad = torch.where(escaping, leak_grad, sech2)

        return grad_output * grad, None

def leaky_tanh(x: Tensor, leak: float = 0.01, use_fused_kernel: bool | None = None) -> Tensor:
    assert 0. <= leak <= 1., f'leak factor must be between 0 and 1, got {leak}'

    if exists(kernels := resolve_kernels(use_fused_kernel, x)):
        return kernels.leaky_tanh(x, leak)

    return DirectedLeakyTanh.apply(x, leak)

class LeakyTanh(Module):
    def __init__(self, leak = 0.01, use_fused_kernel: bool | None = None):
        super().__init__()
        assert 0. <= leak <= 1., f'leak factor must be between 0 and 1, got {leak}'
        self.leak = leak
        self.use_fused_kernel = default(use_fused_kernel, is_fused_kernel_available())

    def extra_repr(self) -> str:
        return f'leak={self.leak}'

    def forward(self, x: Tensor) -> Tensor:
        return leaky_tanh(x, self.leak, use_fused_kernel = self.use_fused_kernel)

# mean squashing functions - map the raw mean from the real line onto (-1, 1)

def algebraic_squash(x: Tensor) -> Tensor:
    return x / torch.hypot(x, x.new_ones(()))

SQUASH_FNS = dict(
    tanh = torch.tanh,
    softsign = F.softsign,
    algebraic = algebraic_squash,
    leaky_tanh = LeakyTanh
)

def _resolve_squash_spec(squash_fn) -> tuple[int, float] | None:
    if squash_fn is torch.tanh:
        return SQUASH_TANH, 0.
    if squash_fn is F.softsign:
        return SQUASH_SOFTSIGN, 0.
    if squash_fn is algebraic_squash:
        return SQUASH_ALGEBRAIC, 0.
    if squash_fn is leaky_tanh:
        return SQUASH_LEAKY_TANH, 0.01
    if isinstance(squash_fn, LeakyTanh) and squash_fn.use_fused_kernel:
        return SQUASH_LEAKY_TANH, squash_fn.leak
    return None

# positive functions for the concentration, each with its inverse for the raw offset
# that lands zero on init_conc, and a preclamp on the raw value (identity for softplus and elu)

PosFn = namedtuple('PosFn', ['fn', 'inv', 'preclamp'])

def inv_softplus(y: float) -> float:
    # exact inverse of softplus, switching to the asymptotic form for large y where expm1 overflows

    return math.log(math.expm1(y)) if y < 20. else y + math.log(-math.expm1(-y))

def elu_plus_one(x: Tensor) -> Tensor:
    # exact elu(x) + 1 without catastrophic cancellation in exp(x) - 1 + 1 for negative x
    return torch.where(x >= 0., x + 1., x.clamp(max = 0.).exp())

def inv_elu_plus_one(y: float) -> float:
    # exact inverse of elu(x) + 1

    return y - 1. if y >= 1. else math.log(y)

def preclamp_exp(x: Tensor, clamp_exp = None) -> Tensor:
    return x.clamp(*clamp_exp) if exists(clamp_exp) else x

POS_FNS = dict(
    exp = PosFn(torch.exp, math.log, preclamp_exp),
    softplus = PosFn(F.softplus, inv_softplus, identity),
    elu = PosFn(elu_plus_one, inv_elu_plus_one, identity)
)

POS_MODES = dict(
    exp = POS_EXP,
    softplus = POS_SOFTPLUS,
    elu = POS_ELU
)

# penalty on the amount an action lands past the bounds - mse, or huber to cap
# the gradient when a mean has drifted far out

BOUNDS_LOSS_FNS = dict(
    mse = torch.square,
    huber = lambda x: torch.where(x < 1., 0.5 * x.square(), x - 0.5)
)

BOUNDS_LOSS_MODES = dict(
    mse = BOUNDS_MSE,
    huber = BOUNDS_HUBER
)

# unit mean and concentration to the two beta concentrations

def to_concentrations(unit_mean: Tensor, conc: Tensor | float) -> tuple[Tensor, Tensor]:
    alpha = unit_mean * conc
    beta = (1. - unit_mean) * conc
    tiny = torch.finfo(alpha.dtype).tiny
    return alpha.clamp(min = tiny), beta.clamp(min = tiny)

def to_beta(unit_mean: Tensor, conc: Tensor) -> _Beta:
    return _Beta(*to_concentrations(unit_mean, conc), validate_args = False)

# transformed parameters, the unit mean and total concentration, which can be passed onwards
# to sampling, entropy, log prob, or as inputs to a critic

TransformedParams = namedtuple('TransformedParams', ['unit_mean', 'concentration'])

# beta distribution policy on (-1, 1) or (0, 1), an affine shift of a unit-interval beta,
# parameterized by a mean and concentration, or the two concentrations directly

class Beta(Module):
    def __init__(
        self,
        bounds = None,
        pos_fn = 'softplus',
        init_conc = 5.,
        min_conc = 0.,
        eps = 1e-5,
        unimodal: bool | float = True,
        max_unimodal_floor: float | None = 50.,
        detach_unimodal = True,
        detach_entropy_mean = True,
        clamp_exp = (-4., 4.),
        val_range = (-1., 1.),
        range = None,
        target_range = None,
        clamp_log_conc = None,
        squash_fn = 'leaky_tanh',
        param_with_alpha_beta = False,
        overshoot: float | None = None,
        upcast_float32: bool = True,
        use_fused_kernel: bool | None = None
    ):
        super().__init__()

        use_fused_kernel = default(use_fused_kernel, is_fused_kernel_available())

        # bounds and pos_fn can be passed in either order

        if isinstance(bounds, str):
            if isinstance(pos_fn, str):
                pos_fn, bounds = bounds, None
            else:
                pos_fn, bounds = bounds, pos_fn

        assert pos_fn in POS_FNS, f'pos_fn must be one of {tuple(POS_FNS.keys())}, got {pos_fn}'
        assert min_conc >= 0., f'min_conc must be non-negative, got {min_conc}'
        assert init_conc > min_conc, f'init_conc ({init_conc}) must be greater than min_conc ({min_conc})'
        assert eps >= 0., f'eps must be non-negative, got {eps}'
        assert not exists(overshoot) or overshoot >= 0., f'overshoot must be non-negative, got {overshoot}'

        if isinstance(squash_fn, str):
            assert squash_fn in SQUASH_FNS, f'squash_fn must be one of {tuple(SQUASH_FNS.keys())}'
            squash_fn = SQUASH_FNS[squash_fn]

        if squash_fn is LeakyTanh:
            squash_fn = LeakyTanh(use_fused_kernel = use_fused_kernel)
        elif isinstance(squash_fn, type) and issubclass(squash_fn, Module):
            squash_fn = squash_fn()

        assert callable(squash_fn), 'squash_fn must be callable'

        self.pos_fn = pos_fn
        self.squash_fn = squash_fn
        self.init_conc = init_conc
        self.min_conc = min_conc
        self.eps = eps
        self.param_with_alpha_beta = param_with_alpha_beta
        self.upcast_float32 = upcast_float32
        self.use_fused_kernel = use_fused_kernel

        # a float shorthand for unimodal sets the damping floor

        if not isinstance(unimodal, bool) and isinstance(unimodal, (int, float)):
            unimodal, max_unimodal_floor = (True, float(unimodal)) if unimodal > 0 else (False, None)

        self.unimodal = unimodal
        self.max_unimodal_floor = max_unimodal_floor if unimodal else None
        assert not exists(self.max_unimodal_floor) or self.max_unimodal_floor >= 2., f'max_unimodal_floor must be at least 2, got {self.max_unimodal_floor}'

        self.detach_unimodal = detach_unimodal
        self.detach_entropy_mean = detach_entropy_mean

        clamp_exp = default(clamp_log_conc, clamp_exp)

        if isinstance(clamp_exp, (int, float)):
            clamp_exp = (-float(clamp_exp), float(clamp_exp))

        self.clamp_exp = clamp_exp

        # bounds / range

        val_range = default(bounds, default(range, val_range))
        low, high = parse_bounds(val_range)
        scale = high - low

        # buffers move with the module, avoiding a host-to-device copy every forward

        self.register_buffer('low', low, persistent = False)
        self.register_buffer('high', high, persistent = False)
        self.register_buffer('scale', scale, persistent = False)

        # scalar bounds use a python float for the fast clamp path, per-action bounds stay a buffer

        unit_eps = eps / scale

        if unit_eps.ndim == 0:
            self.unit_eps = unit_eps.item()
        else:
            self.register_buffer('unit_eps', unit_eps, persistent = False)

        self.register_buffer('log_scale', scale.log(), persistent = False)

        # cache scalar bounds as python floats so gpu kernel dispatch never triggers .item() host sync

        self._scalar_bounds = low.ndim == 0
        if self._scalar_bounds:
            self._low_val = float(low.item())
            self._high_val = float(high.item())
            self._scale_val = float(scale.item())
            self._log_scale_val = float(self.log_scale.item())

        self.target_range = target_range
        self.overshoot = overshoot

        # raw offset so concentration at raw_conc = 0 is exactly init_conc

        delta_conc = init_conc - min_conc
        self.raw_init_conc = POS_FNS[pos_fn].inv(delta_conc)

    @property
    def loc(self) -> Tensor:
        return self.low

    @property
    def range(self) -> Bounds:
        return self.bounds

    @property
    def bounds(self) -> Bounds:
        return Bounds(self.low, self.high)

    def affine(self, ref: Tensor) -> AffineTransform:
        # loc and scale cast to the reference tensor's device and dtype
        return AffineTransform(loc = to_like(self.low, ref), scale = to_like(self.scale, ref))

    @property
    def clamp_log_conc(self) -> float | None:
        return self.clamp_exp[1] if exists(self.clamp_exp) else None

    def maybe_upcast(self, t: Tensor) -> Tensor:
        return t.float() if self.upcast_float32 and t.dtype in (torch.float16, torch.bfloat16) else t

    @property
    def target_entropy(self) -> Tensor:
        conc = max(self.init_conc + default(self.max_unimodal_floor, 0.), 2. + self.eps)
        log_scale = self.maybe_upcast(self.log_scale)
        unit_mean = to_like((0.5, 1. / conc), log_scale)
        return beta_entropy(to_beta(unit_mean, conc)).mean() + log_scale

    # decorate env.step to auto-rescale and clip actions

    def rescale_env_step(
        self,
        step_fn,
        target_range = None,
        clip = None
    ):
        target_range = default(target_range, self.target_range)

        if exists(target_range):
            target_range = parse_bounds(target_range)

        if clip is True:
            clip = default(target_range, self.bounds)
        elif exists(clip) and clip is not False:
            clip = parse_bounds(clip)
        else:
            clip = None

        if not exists(target_range) and not exists(clip):
            return step_fn

        @wraps(step_fn)
        def rescaled_step(action, *args, **kwargs):
            if exists(target_range):
                action = rescale_from_to(action, self.bounds, target_range)

            if exists(clip):
                action = clamp(action, *clip)

            return step_fn(action, *args, **kwargs)

        return rescaled_step

    rescale_step = rescale_env_step

    # kwargs for env_ssl_wrapper's ActionTransformWrapper - the overshoot maps a little past
    # the bounds before the clip, so the unimodal mean clamp cannot hold the action short of one

    def action_transform_kwargs(self):
        from_range = tuple(b.item() if b.ndim == 0 else tuple(b.tolist()) for b in self.bounds)

        return dict(
            auto = True,
            from_range = from_range,
            overshoot = self.overshoot
        )

    def to_dist(
        self,
        params_or_dist: Tensor | Distribution,
        temperature: float = 1.,
        detach_entropy_mean: bool | None = None
    ) -> Distribution:
        if isinstance(params_or_dist, Distribution):
            return params_or_dist

        return self(params_or_dist, temperature = temperature, detach_entropy_mean = detach_entropy_mean)

    def concentration(
        self,
        params: Tensor,
        indexed = False
    ) -> Tensor:
        params = self.maybe_upcast(params)

        if self.param_with_alpha_beta and not indexed:
            return self.concentration(params, indexed = True).sum(dim = -1)

        raw_conc = params if indexed else params[..., 1]

        pos_fn = POS_FNS[self.pos_fn]
        raw_conc = pos_fn.preclamp(raw_conc, self.clamp_exp)

        conc = pos_fn.fn(raw_conc + self.raw_init_conc) + self.min_conc
        return conc.clamp(min = torch.finfo(conc.dtype).tiny)

    # straight through the unimodal correction, detached by default so gradients still flow back to the raw params

    def maybe_straight_through(self, x: Tensor, y: Tensor) -> Tensor:
        return straight_through(x, y) if self.detach_unimodal else y

    def unimodal_concentrations(self, unit_mean: Tensor, conc: Tensor) -> tuple[Tensor, Tensor]:
        # raise the total concentration to preserve the mean, up to the damping floor

        floor = 1. / torch.minimum(unit_mean, 1. - unit_mean)

        if exists(self.max_unimodal_floor):
            floor = floor.clamp(max = self.max_unimodal_floor)

        conc = self.maybe_straight_through(conc, conc + floor)

        # nudge the mean just enough to keep both concentrations above one while preserving the total

        bound = ((1. + self.eps) / conc.clamp(min = 2.)).clamp(max = 0.5)
        clamped = clamp_unit_interval(unit_mean, bound)
        unit_mean = self.maybe_straight_through(unit_mean, clamped)

        return unit_mean, conc

    # straight through the eps clamp, so a saturated mean keeps its gradient

    def clamp_unit_mean(self, unit_mean: Tensor) -> Tensor:
        return straight_through(unit_mean, clamp_unit_interval(unit_mean, self.unit_eps))

    def unit_mean(
        self,
        params: Tensor,
        indexed = False
    ) -> Tensor:
        assert not self.param_with_alpha_beta, 'unit_mean is only defined for the mean_conc parameterization'

        params = self.maybe_upcast(params)
        raw_mean = params if indexed else params[..., 0]

        if isinstance(self.squash_fn, LeakyTanh) and not self.use_fused_kernel:
            squashed = leaky_tanh(raw_mean, self.squash_fn.leak, use_fused_kernel = False)
        else:
            squashed = self.squash_fn(raw_mean)

        return self.clamp_unit_mean((squashed + 1.) / 2.)

    def unit_mean_from_params(self, params: Tensor) -> Tensor:
        params_u = self.maybe_upcast(params)

        if exists(fused := self._fused_params('params_to_mean', params_u, apply_unimodal = False, low = 0., scale = 1.)):
            return fused

        if not self.param_with_alpha_beta:
            return self.unit_mean(params_u)

        alpha, beta = self.concentration(params_u, indexed = True).unbind(dim = -1)
        return self.clamp_unit_mean(alpha / (alpha + beta))

    @property
    def _k_bounds(self):
        return (self._low_val, self._high_val) if self._scalar_bounds else (self.low, self.high)

    def _kernel_bounds_tuple(self):
        if self._scalar_bounds:
            return (self._low_val, self._scale_val, self._log_scale_val)
        return (self.low, self.scale, self.log_scale)

    def _fused_params(
        self,
        op: str,
        params: Tensor,
        *,
        temperature: float = 1.,
        apply_unimodal: bool | None = None,
        **overrides
    ):
        kernels = resolve_kernels(self.use_fused_kernel, params)
        if not exists(kernels):
            return None

        kw = self._transform_kwargs(temperature = temperature, apply_unimodal = apply_unimodal)
        if not exists(kw):
            return None

        if overrides:
            kw.update(overrides)

        return getattr(kernels, op)(params, **kw)

    def _transform_kwargs(
        self,
        temperature: float = 1.,
        apply_unimodal: bool | None = None
    ) -> dict | None:
        if self.param_with_alpha_beta:
            squash_mode, leak = SQUASH_TANH, 0.
        else:
            spec = _resolve_squash_spec(self.squash_fn)
            if not exists(spec):
                return None
            squash_mode, leak = spec

        return dict(
            squash_mode = squash_mode,
            leak = leak,
            pos_mode = POS_MODES[self.pos_fn],
            raw_init_conc = self.raw_init_conc,
            min_conc = self.min_conc,
            clamp_exp = self.clamp_exp,
            temperature = temperature,
            param_with_alpha_beta = self.param_with_alpha_beta,
            unimodal = default(apply_unimodal, self.unimodal),
            max_unimodal_floor = self.max_unimodal_floor,
            detach_unimodal = self.detach_unimodal,
            eps = self.eps,
            low = self._low_val if self._scalar_bounds else self.low,
            scale = self._scale_val if self._scalar_bounds else self.scale,
            unit_eps = self.unit_eps
        )

    # raw params to the unit mean and total concentration, one pathway per parameterization,
    # with the unimodal adjustment applied

    def to_transformed(
        self,
        params: Tensor,
        temperature: float = 1.,
        apply_unimodal: bool | None = None
    ) -> TransformedParams:
        assert temperature > 0., f'temperature must be positive, got {temperature}'

        params_u = self.maybe_upcast(params)

        if exists(fused := self._fused_params('params_to_transformed', params_u, temperature = temperature, apply_unimodal = apply_unimodal)):
            return TransformedParams(*fused)

        if self.param_with_alpha_beta:
            alpha, beta = self.concentration(params_u, indexed = True).unbind(dim = -1)
            total = alpha + beta

            unit_mean = self.clamp_unit_mean(alpha / total)
            conc = total / temperature
        else:
            raw_mean, raw_conc = params_u.unbind(dim = -1)
            unit_mean = self.unit_mean(raw_mean, indexed = True)
            conc = self.concentration(raw_conc, indexed = True) / temperature

        if default(apply_unimodal, self.unimodal):
            unit_mean, conc = self.unimodal_concentrations(unit_mean, conc)

        return TransformedParams(unit_mean, conc)

    def concentrations(
        self,
        params: Tensor,
        temperature: float = 1.
    ) -> tuple[Tensor, Tensor]:
        transformed = self.to_transformed(params, temperature)
        return transformed.unit_mean, transformed.concentration

    def _wrap_dist(self, base_dist: Distribution, ref: Tensor, detach_entropy_mean: bool | None = None) -> TransformedBeta:
        return TransformedBeta(
            base_dist,
            self.affine(ref),
            detach_entropy_mean = default(detach_entropy_mean, self.detach_entropy_mean),
            eps = self.eps,
            log_scale = to_like(self.log_scale, ref),
            unit_eps = self.unit_eps,
            use_fused_kernel = self.use_fused_kernel,
            kernel_bounds = self._kernel_bounds_tuple()
        )

    def from_transformed(
        self,
        transformed: TransformedParams | tuple[Tensor, Tensor],
        apply_unimodal = False,
        detach_entropy_mean: bool | None = None
    ) -> Distribution:
        unit_mean, conc = transformed

        if not is_tensor(unit_mean):
            unit_mean = to_like(unit_mean, conc) if is_tensor(conc) else as_tensor(unit_mean)

        if not is_tensor(conc):
            conc = to_like(conc, unit_mean)

        unit_mean, conc = map(self.maybe_upcast, (unit_mean, conc))

        if exists(kernels := resolve_kernels(self.use_fused_kernel, unit_mean, conc)):
            use_uni = bool(apply_unimodal and self.unimodal)
            ab = kernels.to_concentrations(
                unit_mean, conc,
                clamp_mean = not use_uni,
                unimodal = use_uni,
                max_unimodal_floor = self.max_unimodal_floor,
                detach_unimodal = self.detach_unimodal,
                eps = self.eps,
                unit_eps = self.unit_eps
            )
            if exists(ab):
                return self._wrap_dist(beta_from_ab(ab), unit_mean, detach_entropy_mean = detach_entropy_mean)

        if apply_unimodal and self.unimodal:
            unit_mean, conc = self.unimodal_concentrations(unit_mean, conc)
        else:
            unit_mean = self.clamp_unit_mean(unit_mean)

        return self._wrap_dist(to_beta(unit_mean, conc), unit_mean, detach_entropy_mean = detach_entropy_mean)

    def deterministic_transformed(
        self,
        action: Tensor,
        concentration: float = 1e3
    ) -> TransformedParams:
        action = self.maybe_upcast(action)
        unit_mean = clamp_unit_interval(self.affine(action).inv(action), self.unit_eps)
        conc = torch.full_like(unit_mean, concentration)

        return TransformedParams(unit_mean, conc)

    def mean(
        self,
        params_or_dist: Tensor | Distribution,
        indexed = False
    ) -> Tensor:
        if isinstance(params_or_dist, Distribution):
            return params_or_dist.mean

        params_or_dist = self.maybe_upcast(params_or_dist)

        if not indexed and exists(fused := self._fused_params('params_to_mean', params_or_dist, apply_unimodal = self.unimodal)):
            return fused

        if indexed:
            unit_mean = self.unit_mean(params_or_dist, indexed = True)
        elif self.unimodal:
            unit_mean, _ = self.concentrations(params_or_dist)
        else:
            unit_mean = self.unit_mean_from_params(params_or_dist)

        return self.affine(params_or_dist)(unit_mean)

    def mode(
        self,
        params_or_dist: Tensor | Distribution,
        temperature: float = 1.
    ) -> Tensor:
        dist = self.to_dist(params_or_dist, temperature)
        return dist.mode

    def entropy(
        self,
        params_or_dist: Tensor | Distribution,
        sum_action_dim = True,
        temperature: float = 1.,
        detach_mean: bool | None = None
    ) -> Tensor:
        dist = self.to_dist(params_or_dist, temperature = temperature)

        if isinstance(dist, TransformedBeta):
            if exists(out := dist._try_fused(
                'beta_entropy',
                enabled = self.use_fused_kernel and not exists(dist.entropy_base_dist),
                log_scale = dist._k_log_scale,
                detach_mean = default(detach_mean, dist.detach_entropy_mean),
                include_log_scale = True,
                sum_action_dim = sum_action_dim
            )):
                return out

            entropy = dist.entropy(detach_mean = detach_mean)
        else:
            entropy = beta_entropy(
                dist,
                detach_mean = default(detach_mean, self.detach_entropy_mean),
                use_fused_kernel = self.use_fused_kernel
            )

        return entropy.sum(dim = -1) if sum_action_dim else entropy

    def kl_divergence(
        self,
        params_or_dist_p: Tensor | Distribution,
        params_or_dist_q: Tensor | Distribution,
        sum_action_dim = True,
        temperature: float = 1.
    ) -> Tensor:
        dist_p = self.to_dist(params_or_dist_p, temperature = temperature)
        dist_q = self.to_dist(params_or_dist_q, temperature = temperature)

        if isinstance(dist_p, TransformedBeta) and isinstance(dist_q, TransformedBeta):
            if exists(fused := _fused_transformed_kl(dist_p, dist_q, enabled = self.use_fused_kernel, sum_action_dim = sum_action_dim)):
                return fused

        kl = kl_divergence(dist_p, dist_q)
        return kl.sum(dim = -1) if sum_action_dim else kl

    kl = kl_divergence

    # the uniform prior loss - kl(p || uniform on the bounds) collapses to the negative base beta entropy,
    # as the affine rescale contributes log(scale) to both the entropy and the uniform log density, which cancels exactly

    def kl_uniform(
        self,
        params_or_dist: Tensor | Distribution,
        sum_action_dim = True,
        temperature: float = 1.,
        detach_mean: bool | None = None
    ) -> Tensor:
        dist = self.to_dist(params_or_dist, temperature = temperature)
        base_dist = dist.base_dist if isinstance(dist, TransformedBeta) else dist

        assert not isinstance(base_dist, Deterministic), 'kl_uniform is not defined for a deterministic distribution (temperature = 0)'

        if isinstance(dist, TransformedBeta):
            if exists(out := dist._try_fused(
                'beta_entropy',
                enabled = self.use_fused_kernel and not exists(dist.entropy_base_dist),
                detach_mean = default(detach_mean, dist.detach_entropy_mean),
                include_log_scale = False,
                negate = True,
                sum_action_dim = sum_action_dim
            )):
                return out

            kl = -dist.base_entropy(detach_mean = detach_mean)
        else:
            kl = -beta_entropy(
                base_dist,
                detach_mean = default(detach_mean, self.detach_entropy_mean),
                use_fused_kernel = self.use_fused_kernel
            )

        return kl.sum(dim = -1) if sum_action_dim else kl

    prior_loss = kl_uniform

    # the out of bounds loss - the penalty on the mean action landing past the bounds, i.e. on
    # what the action transform clips away. zero inside, mse / huber / any callable outside

    def out_of_bounds_loss(
        self,
        params_or_dist: Tensor | Distribution,
        bounds = None,
        loss_fn = 'mse',
        sum_action_dim = True
    ) -> Tensor:
        loss_mode = None
        if isinstance(loss_fn, str):
            assert loss_fn in BOUNDS_LOSS_FNS, f'loss_fn must be one of {tuple(BOUNDS_LOSS_FNS.keys())} or a callable'
            loss_mode = BOUNDS_LOSS_MODES[loss_fn]
            loss_fn = BOUNDS_LOSS_FNS[loss_fn]

        assert callable(loss_fn), 'loss_fn must be callable'

        action = self.maybe_upcast(self.mean(params_or_dist))
        target_bounds = parse_bounds(bounds) if exists(bounds) else self.bounds

        if exists(loss_mode) and exists(kernels := resolve_kernels(self.use_fused_kernel, action)):
            s_low, s_high = self._k_bounds
            t_low, t_high = (target_bounds.low, target_bounds.high) if exists(bounds) else (s_low, s_high)

            fused = kernels.out_of_bounds_loss(
                action,
                low = t_low,
                high = t_high,
                self_low = s_low if exists(bounds) else None,
                self_high = s_high if exists(bounds) else None,
                overshoot = self.overshoot,
                loss_mode = loss_mode,
                sum_action_dim = sum_action_dim
            )
            if exists(fused):
                return fused

        low, high = (to_like(t, action) for t in target_bounds)

        # the action transform stretches around the policy bounds by 1 + overshoot before it clips

        if exists(self.overshoot):
            self_low, self_high = (to_like(t, action) for t in self.bounds) if exists(bounds) else (low, high)
            center = (self_low + self_high) / 2.
            action = center + (action - center) * (1. + self.overshoot)

        excess = (action - action.clamp(min = low, max = high)).abs()
        loss = loss_fn(excess)

        return loss.sum(dim = -1) if sum_action_dim else loss

    def log_prob(
        self,
        params_or_dist: Tensor | Distribution,
        action: Tensor,
        sum_action_dim = True,
        eps = None,
        temperature: float = 1.
    ) -> Tensor:
        dist = self.to_dist(params_or_dist, temperature)
        action = self.maybe_upcast(action)

        if isinstance(dist, TransformedBeta):
            unit_eps = dist.unit_eps if not exists(eps) else eps / dist._k_scale
            if exists(out := dist._try_fused(
                'beta_log_prob', action,
                enabled = self.use_fused_kernel,
                low = dist._k_low, scale = dist._k_scale, unit_eps = unit_eps,
                log_scale = dist._k_log_scale, sum_action_dim = sum_action_dim
            )):
                return out

            log_prob = dist.log_prob(action, eps = eps)
        else:
            eps = default(eps, self.eps)
            low, high = (to_like(b, action) for b in self.bounds)
            action = action.clamp(min = low + eps, max = high - eps)
            log_prob = dist.log_prob(action)

        return log_prob.sum(dim = -1) if sum_action_dim else log_prob

    def sample(
        self,
        params: Tensor | Distribution,
        sample_shape = (),
        temperature: float = 1.
    ) -> Tensor:
        return self.to_dist(params, temperature = temperature).sample(parse_sample_shape(sample_shape))

    def rsample(
        self,
        params: Tensor | Distribution,
        sample_shape = (),
        temperature: float = 1.
    ) -> Tensor:
        return self.to_dist(params, temperature = temperature).rsample(parse_sample_shape(sample_shape))

    def perturb_mean(
        self,
        params: Tensor,
        scale: float = 0.5,
        temperature: float = 1.,
        apply_unimodal: bool = False,
        generator: torch.Generator | None = None,
        detach_entropy_mean: bool | None = None
    ) -> Distribution:
        # rpo - perturb the mean with uniform noise, keeping the concentration fixed

        assert temperature > 0., 'cannot perturb a deterministic policy'
        assert scale >= 0., f'scale must be non-negative, got {scale}'

        # if re-applying unimodal after perturbing, defer it so the floor is not added twice

        unit_mean, conc = self.to_transformed(
            params,
            temperature = temperature,
            apply_unimodal = self.unimodal and not apply_unimodal
        )

        if scale > 0.:
            noise = torch.empty_like(unit_mean).uniform_(-1., 1., generator = generator)
            unit_mean = self.clamp_unit_mean(unit_mean + noise * scale / to_like(self.scale, unit_mean))

        return self.from_transformed(
            (unit_mean, conc),
            apply_unimodal = apply_unimodal,
            detach_entropy_mean = detach_entropy_mean
        )

    def forward(
        self,
        params: Tensor,
        temperature: float = 1.,
        detach_entropy_mean: bool | None = None,
        perturb_mean_scale: float = 0.
    ) -> Distribution:
        assert temperature >= 0., f'temperature must be non-negative, got {temperature}'
        assert perturb_mean_scale >= 0., f'perturb_mean_scale must be non-negative, got {perturb_mean_scale}'

        params = self.maybe_upcast(params)

        if perturb_mean_scale > 0.:
            return self.perturb_mean(
                params,
                scale = perturb_mean_scale,
                temperature = temperature,
                detach_entropy_mean = detach_entropy_mean
            )

        # deterministic greedy action when temperature is 0, where the concentration limit is infinite
        # and the unimodal correction vanishes

        if temperature == 0.:
            return self._wrap_dist(Deterministic(self.unit_mean_from_params(params)), params)

        if exists(ab := self._fused_params('params_to_ab', params, temperature = temperature)):
            return self._wrap_dist(beta_from_ab(ab), params, detach_entropy_mean = detach_entropy_mean)

        transformed = self.to_transformed(params, temperature = temperature)
        return self.from_transformed(transformed, detach_entropy_mean = detach_entropy_mean)
