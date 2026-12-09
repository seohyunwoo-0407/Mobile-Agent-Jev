# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Custom 16-bit scale-factor formats for per_group asymmetric fake-quant."""

from __future__ import annotations

import math

import torch

VALID_SCALE_FORMATS = ('fp32', 'fp16', 'e11m4', 'e8m7')

_SCALE_FORMAT_ALIASES = {
    'range-heavy': 'e11m4',
    'balanced': 'e8m7',
    'resolution-heavy': 'fp16',
}


def normalize_scale_format(scale_format: str) -> str:
    """Normalize scale format name (supports aliases and case)."""
    fmt = scale_format.lower()
    fmt = _SCALE_FORMAT_ALIASES.get(fmt, fmt)
    if fmt not in VALID_SCALE_FORMATS:
        raise ValueError(
            f"scale_format must be one of {VALID_SCALE_FORMATS}, got {scale_format}"
        )
    return fmt


def _quantize_positive_em(
    scale: torch.Tensor,
    exp_bits: int,
    mant_bits: int,
) -> torch.Tensor:
    """Quantize positive scale values to custom E(exp_bits)M(mant_bits) and back."""
    scale = scale.to(torch.float64)
    bias = (1 << (exp_bits - 1)) - 1
    mant_levels = 1 << mant_bits
    mant_max = mant_levels - 1
    exp_field_max = (1 << exp_bits) - 2
    exp_max_ub = exp_field_max - bias

    safe = scale.clamp(min=1e-30)
    mantissa, exponent = torch.frexp(safe)
    significand = mantissa * 2.0
    exp_unbiased = exponent.to(torch.float64) - 1.0

    exp_field = torch.floor(exp_unbiased + bias).to(torch.int64)
    normal_mask = exp_field >= 1

    exp_field_normal = torch.clamp(exp_field, 1, exp_field_max)
    exp_normal = exp_field_normal.to(torch.float64) - float(bias)
    mant_frac = significand - 1.0
    mant_int_normal = torch.round(mant_frac * mant_levels).clamp(0, mant_max)
    recon_normal = (
        (1.0 + mant_int_normal.to(torch.float64) / mant_levels)
        * torch.pow(2.0, exp_normal)
    )

    min_normal = torch.tensor(math.pow(2.0, 1.0 - float(bias)), dtype=torch.float64, device=scale.device)
    mant_int_sub = torch.round(safe / min_normal * mant_levels).clamp(0, mant_max)
    recon_sub = (mant_int_sub.to(torch.float64) / mant_levels) * min_normal

    recon = torch.where(normal_mask, recon_normal, recon_sub)

    max_val = (1.0 + mant_max / mant_levels) * math.pow(2.0, float(exp_max_ub))
    return torch.clamp(recon, max=max_val)


def quantize_scale_format(scale: torch.Tensor, scale_format: str = 'fp32') -> torch.Tensor:
    """Fake-quantize scale tensor to the requested storage format."""
    fmt = normalize_scale_format(scale_format)
    if fmt == 'fp32':
        return scale.to(torch.float64)
    if fmt == 'fp16':
        return scale.to(torch.float16).to(torch.float64)
    if fmt == 'e8m7':
        return scale.to(torch.bfloat16).to(torch.float64)
    if fmt == 'e11m4':
        return _quantize_positive_em(scale, exp_bits=11, mant_bits=4)
    raise ValueError(f"Unsupported scale_format: {scale_format}")
