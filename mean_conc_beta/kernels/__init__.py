from __future__ import annotations

import torch
from torch import Tensor

from mean_conc_beta.kernels import mps as mps_kernels
from mean_conc_beta.kernels import triton as triton_kernels
from mean_conc_beta.kernels.common import (
    BOUNDS_HUBER,
    BOUNDS_MSE,
    POS_ELU,
    POS_EXP,
    POS_SOFTPLUS,
    SQUASH_ALGEBRAIC,
    SQUASH_LEAKY_TANH,
    SQUASH_SOFTSIGN,
    SQUASH_TANH,
    default,
    exists,
)
from mean_conc_beta.kernels.mps import (
    can_use_mps,
    is_mps_kernel_available,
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
from mean_conc_beta.kernels.triton import (
    can_use_triton,
    is_triton_kernel_available,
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

def is_fused_kernel_available() -> bool:
    return is_triton_kernel_available() or is_mps_kernel_available()

def resolve_kernels(use_fused_kernel: bool | None, *tensors: Tensor | None):
    if not default(use_fused_kernel, is_fused_kernel_available()):
        return None

    ref = next((t for t in tensors if torch.is_tensor(t)), None)
    if not exists(ref):
        return None

    if ref.is_cuda and triton_kernels.can_use(*tensors):
        return triton_kernels

    if ref.device.type == 'mps' and mps_kernels.can_use(*tensors):
        return mps_kernels

    return None

__all__ = [
    'BOUNDS_HUBER',
    'BOUNDS_MSE',
    'POS_ELU',
    'POS_EXP',
    'POS_SOFTPLUS',
    'SQUASH_ALGEBRAIC',
    'SQUASH_LEAKY_TANH',
    'SQUASH_SOFTSIGN',
    'SQUASH_TANH',
    'can_use_mps',
    'can_use_triton',
    'is_fused_kernel_available',
    'is_mps_kernel_available',
    'is_triton_kernel_available',
    'mps_beta_entropy',
    'mps_beta_kl',
    'mps_beta_log_prob',
    'mps_beta_mean',
    'mps_beta_mode',
    'mps_beta_rsample',
    'mps_beta_sample',
    'mps_beta_variance',
    'mps_leaky_tanh',
    'mps_out_of_bounds_loss',
    'mps_params_to_ab',
    'mps_params_to_mean',
    'mps_params_to_transformed',
    'mps_to_concentrations',
    'resolve_kernels',
    'triton_beta_entropy',
    'triton_beta_kl',
    'triton_beta_log_prob',
    'triton_beta_mean',
    'triton_beta_mode',
    'triton_beta_rsample',
    'triton_beta_sample',
    'triton_beta_variance',
    'triton_leaky_tanh',
    'triton_out_of_bounds_loss',
    'triton_params_to_ab',
    'triton_params_to_mean',
    'triton_params_to_transformed',
    'triton_to_concentrations',
]
