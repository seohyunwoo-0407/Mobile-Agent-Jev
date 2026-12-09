# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import math
import os
import pdb
import torch
import torch.nn.functional as F

from .custom_scale_format import VALID_SCALE_FORMATS, quantize_scale_format

# -------------------------------------------------------------------
# Valid options
# -------------------------------------------------------------------
_VALID_BITS        = (8, 16)
_VALID_GRANULARITY = ('per_tensor', 'per_channel', 'per_group',
                      'mx_int8', 'mx_int6', 'mx_int4',
                      'mx_int_mixed',
                      'mx_fp8_e4m3', 'mx_fp8_e5m2',
                      'shared_exp')
_VALID_GROUP_SIZE  = (8, 16, 32, 64)
_VALID_MX_BLOCK    = (16, 32, 64)

# Unsigned asymmetric quantization range: [0, maxq]
_QMAX = {8: 255.0, 16: 65535.0}

# MX INT symmetric signed range (OCP MX spec)
# INT8: s1.i7 -> max = 2^7 - 1 = 127
# INT6: s1.i5 -> max = 2^5 - 1 = 31
# INT4: s1.i3 -> max = 2^3 - 1 = 7
_MX_INT8_MAXVAL = 127.0
_MX_INT6_MAXVAL =  31.0
_MX_INT4_MAXVAL =   7.0

# MX FP8 E4M3FN (OCP MX spec): sign=1, exp=4 (bias=7), mantissa=3
#   max normal = 1.111 × 2^7 = 240.0
#   subnormal step = 2^(-6-3) = 2^(-9)
_FP8_E4M3_MAXVAL     = 240.0
_FP8_E4M3_MAX_EXP_UB =   7    # unbiased max exp for normal (biased=14, 15 reserved NaN)
_FP8_E4M3_MIN_EXP_UB =  -6    # unbiased min exp for normal (biased=1)
_FP8_E4M3_MANTISSA   =   3

# MX FP8 E5M2 (OCP MX spec): sign=1, exp=5 (bias=15), mantissa=2
#   max normal = 1.11 × 2^15 = 57344.0
#   subnormal step = 2^(-14-2) = 2^(-16)
_FP8_E5M2_MAXVAL     = 57344.0
_FP8_E5M2_MAX_EXP_UB =  15    # unbiased max exp for normal (biased=30, 31 reserved Inf/NaN)
_FP8_E5M2_MIN_EXP_UB = -14    # unbiased min exp for normal (biased=1)
_FP8_E5M2_MANTISSA   =   2

# Shared-exponent FP16 scale constants
_FP16_BIAS       = 15     # FP16 exponent bias
_FP16_SIG_BITS   = 10     # FP16 significand (mantissa) bits
_FP16_EXP_BITS   =  5     # FP16 exponent field bits
_SHARED_EXP_MAXVAL = 127.0  # symmetric INT8 range [-127, 127]

# -------------------------------------------------------------------
# Debug / performance controls
# -------------------------------------------------------------------
# NaN checks below call `torch.isnan(x).any()` inside an `if`, which forces
# a GPU->CPU sync (implicit .item()) on every single fake-quant call. In
# per_group / mx / shared_exp granularities this fires per layer *and* per
# group/block, which serializes the GPU pipeline and is a major source of
# slowdown during simulation. Gate these checks behind an env var so they
# stay available for debugging but are skipped (zero sync cost) by default.
_DEBUG_NAN_CHECK = os.environ.get('QUANT_DEBUG_NAN', 'false').strip().lower() == 'true'

# mx_int_mixed bit-allocation logging. When enabled, each mixed-precision block
# call accumulates per-bit-width block counts as small GPU tensors (no CPU sync)
# so get_mx_bit_alloc() can report the average bit-width with a single sync at
# the end of a run. Off by default -> zero overhead in normal simulation.
_LOG_MX_BITS = os.environ.get('QUANT_LOG_MX_BITS', 'false').strip().lower() == 'true'


def _nan_debug_check(x_q, msg_lines_fn):
    """Optionally check for NaNs and drop into pdb. No-op (no sync) unless
    QUANT_DEBUG_NAN=true is set in the environment.

    Args:
        x_q          : tensor to check
        msg_lines_fn : zero-arg callable returning a list of strings to print
                       (kept lazy so we don't even build the diagnostic
                       strings/tensor ops unless a NaN check is requested)
    """
    if not _DEBUG_NAN_CHECK:
        return
    if torch.isnan(x_q).any():
        nan_count = torch.isnan(x_q).sum().item()
        print(f"[WARN] NaN detected! count={nan_count}")
        for line in msg_lines_fn():
            print(line)
        pdb.set_trace()


# -------------------------------------------------------------------
# Global quantization configuration
# -------------------------------------------------------------------
_quant_cfg = {
    'ia_q':             False,         # activation quantization on/off
    'w_q':              False,         # weight quantization on/off
    'ia_bits':          8,             # 8=INT8, 16=INT16
    'w_bits':           8,             # 8=INT8, 16=INT16
    'ia_granularity':   'per_tensor',  # 'per_tensor' | 'per_channel' | 'per_group' | 'mx_int8' | 'shared_exp'
    'w_granularity':    'per_channel', # 'per_tensor' | 'per_channel' | 'per_group' | 'mx_int8' | 'shared_exp'
    'ia_group_size':    64,            # used when ia_granularity == 'per_group' or 'shared_exp'
    'w_group_size':     64,            # used when w_granularity  == 'per_group' or 'shared_exp'
    'ia_shared_exp_num_groups': 0,     # used when ia_granularity == 'shared_exp'; 0 = all groups
    'w_shared_exp_num_groups':  0,     # used when w_granularity  == 'shared_exp'; 0 = all groups
    'ia_mx_block_size': 32,            # used when ia_granularity == 'mx_int8'
    'w_mx_block_size':  32,            # used when w_granularity  == 'mx_int8'
    'ia_mx_mixed_th_hi': 0.25,         # mx_int_mixed: r >= th_hi -> INT8   (ratio = block_max/row_max)
    'ia_mx_mixed_th_lo': 0.0625,       # mx_int_mixed: th_lo <= r < th_hi -> INT6, r < th_lo -> INT4
    'w_mx_mixed_th_hi':  0.25,         # mx_int_mixed weight INT8 boundary ratio
    'w_mx_mixed_th_lo':  0.0625,       # mx_int_mixed weight INT6/INT4 boundary ratio
    'ia_scale_format':  'fp32',        # per_group scale format: fp32/fp16/e11m4/e8m7
    'w_scale_format':   'fp32',        # per_group scale format for weights
}


def set_quant_config(
    ia_q=False,
    w_q=False,
    ia_bits=8,
    w_bits=8,
    ia_granularity='per_tensor',
    w_granularity='per_channel',
    ia_group_size=64,
    w_group_size=64,
    ia_shared_exp_num_groups=0,
    w_shared_exp_num_groups=0,
    ia_mx_block_size=32,
    w_mx_block_size=32,
    ia_mx_mixed_th_hi=0.25,
    ia_mx_mixed_th_lo=0.0625,
    w_mx_mixed_th_hi=0.25,
    w_mx_mixed_th_lo=0.0625,
    ia_scale_format='fp32',
    w_scale_format='fp32',
):
    """Configure global fake-quantization settings.

    Args:
        ia_q             : enable activation quantization
        w_q              : enable weight quantization
        ia_bits          : activation bit-width  (8=INT8, 16=INT16)
        w_bits           : weight bit-width      (8=INT8, 16=INT16)
        ia_granularity   : activation granularity
                           'per_tensor'    - single scale for whole tensor
                           'per_channel'   - one scale per channel (dim-1)
                           'per_group'     - one scale per channel group
                           'mx_int8'       - MX INT8 (OCP): E8M0 shared scale per block,
                                             symmetric INT8 [-127, 127]
                           'mx_int6'       - MX INT6 (OCP): E8M0 shared scale per block,
                                             symmetric INT6 [-31, 31]
                           'mx_int4'       - MX INT4 (OCP): E8M0 shared scale per block,
                                             symmetric INT4 [-7, 7]
                           'mx_int_mixed'  - MX INT mixed precision: per-block E8M0 shared
                                             scale, but each block is assigned INT8 / INT6 /
                                             INT4 based on its max-abs relative to the row
                                             reference max (see *_mx_mixed_th_hi/th_lo).
                           'mx_fp8_e4m3'   - MX FP8 E4M3FN (OCP): E8M0 shared scale per
                                             block, FP8 E4M3 element (max=240)
                           'mx_fp8_e5m2'   - MX FP8 E5M2 (OCP): E8M0 shared scale per
                                             block, FP8 E5M2 element (max=57344)
                           'shared_exp'    - Shared-exponent group quantization:
                                             global FP16 exponent shared across all groups,
                                             per-group FP16 mantissa scale (10-bit),
                                             symmetric INT8 [-127, 127] elements
        w_granularity    : weight granularity (same choices as ia_granularity)
        ia_group_size    : group size for activation per-group / shared_exp (8/16/32/64)
        w_group_size     : group size for weight per-group / shared_exp     (8/16/32/64)
        ia_shared_exp_num_groups : number of consecutive groups sharing one FP16
                                     exponent for activation shared_exp.
                                     0 (default) = all groups share one exponent.
                                     If num_groups is not divisible, the last bucket
                                     uses the remaining groups only.
        w_shared_exp_num_groups  : same as ia_shared_exp_num_groups for weights
        ia_mx_block_size : block size for activation mx_int8   (16/32/64)
        w_mx_block_size  : block size for weight mx_int8       (16/32/64)
        ia_mx_mixed_th_hi: mx_int_mixed activation INT8 boundary ratio.
                           A block with r = block_max/row_max >= th_hi uses INT8.
                           Recommended 0.25 (~31/127): keeps a demoted block's
                           absolute error <= the INT8 error of the row's peak block.
        ia_mx_mixed_th_lo: mx_int_mixed activation INT6/INT4 boundary ratio.
                           th_lo <= r < th_hi -> INT6; r < th_lo -> INT4.
                           Recommended 0.0625 (~7/127).
        w_mx_mixed_th_hi : mx_int_mixed weight INT8 boundary ratio  (same meaning)
        w_mx_mixed_th_lo : mx_int_mixed weight INT6/INT4 boundary ratio
        ia_scale_format  : per_group scale-factor format
                           'fp32'  - full FP32 scale (default)
                           'fp16'  - IEEE FP16 scale (E5M10, Resolution-heavy)
                           'e11m4' - Range-heavy custom 16-bit scale (E11M4)
                           'e8m7'  - Balanced custom 16-bit scale (E8M7, BF16 layout)
        w_scale_format   : same choices for weight per_group scale
    """
    assert ia_bits in _VALID_BITS, \
        f"ia_bits must be one of {_VALID_BITS}, got {ia_bits}"
    assert w_bits in _VALID_BITS, \
        f"w_bits must be one of {_VALID_BITS}, got {w_bits}"
    assert ia_granularity in _VALID_GRANULARITY, \
        f"ia_granularity must be one of {_VALID_GRANULARITY}, got {ia_granularity}"
    assert w_granularity in _VALID_GRANULARITY, \
        f"w_granularity must be one of {_VALID_GRANULARITY}, got {w_granularity}"
    assert ia_group_size in _VALID_GROUP_SIZE, \
        f"ia_group_size must be one of {_VALID_GROUP_SIZE}, got {ia_group_size}"
    assert w_group_size in _VALID_GROUP_SIZE, \
        f"w_group_size must be one of {_VALID_GROUP_SIZE}, got {w_group_size}"
    assert ia_mx_block_size in _VALID_MX_BLOCK, \
        f"ia_mx_block_size must be one of {_VALID_MX_BLOCK}, got {ia_mx_block_size}"
    assert w_mx_block_size in _VALID_MX_BLOCK, \
        f"w_mx_block_size must be one of {_VALID_MX_BLOCK}, got {w_mx_block_size}"
    assert 0.0 < ia_mx_mixed_th_lo <= ia_mx_mixed_th_hi <= 1.0, \
        f"require 0 < ia_mx_mixed_th_lo <= ia_mx_mixed_th_hi <= 1, got " \
        f"th_lo={ia_mx_mixed_th_lo}, th_hi={ia_mx_mixed_th_hi}"
    assert 0.0 < w_mx_mixed_th_lo <= w_mx_mixed_th_hi <= 1.0, \
        f"require 0 < w_mx_mixed_th_lo <= w_mx_mixed_th_hi <= 1, got " \
        f"th_lo={w_mx_mixed_th_lo}, th_hi={w_mx_mixed_th_hi}"
    assert ia_shared_exp_num_groups >= 0, \
        f"ia_shared_exp_num_groups must be >= 0, got {ia_shared_exp_num_groups}"
    assert w_shared_exp_num_groups >= 0, \
        f"w_shared_exp_num_groups must be >= 0, got {w_shared_exp_num_groups}"
    ia_scale_format = ia_scale_format.lower()
    w_scale_format = w_scale_format.lower()
    assert ia_scale_format in VALID_SCALE_FORMATS, \
        f"ia_scale_format must be one of {VALID_SCALE_FORMATS}, got {ia_scale_format}"
    assert w_scale_format in VALID_SCALE_FORMATS, \
        f"w_scale_format must be one of {VALID_SCALE_FORMATS}, got {w_scale_format}"

    _quant_cfg['ia_q']             = bool(ia_q)
    _quant_cfg['w_q']              = bool(w_q)
    _quant_cfg['ia_bits']          = int(ia_bits)
    _quant_cfg['w_bits']           = int(w_bits)
    _quant_cfg['ia_granularity']   = ia_granularity
    _quant_cfg['w_granularity']    = w_granularity
    _quant_cfg['ia_group_size']    = int(ia_group_size)
    _quant_cfg['w_group_size']     = int(w_group_size)
    _quant_cfg['ia_shared_exp_num_groups'] = int(ia_shared_exp_num_groups)
    _quant_cfg['w_shared_exp_num_groups']  = int(w_shared_exp_num_groups)
    _quant_cfg['ia_mx_block_size'] = int(ia_mx_block_size)
    _quant_cfg['w_mx_block_size']  = int(w_mx_block_size)
    _quant_cfg['ia_mx_mixed_th_hi'] = float(ia_mx_mixed_th_hi)
    _quant_cfg['ia_mx_mixed_th_lo'] = float(ia_mx_mixed_th_lo)
    _quant_cfg['w_mx_mixed_th_hi']  = float(w_mx_mixed_th_hi)
    _quant_cfg['w_mx_mixed_th_lo']  = float(w_mx_mixed_th_lo)
    _quant_cfg['ia_scale_format']  = ia_scale_format
    _quant_cfg['w_scale_format']   = w_scale_format
    # invalidate weight cache when config changes
    if '_wt_cache' in globals():
        _wt_cache.clear()


def get_quant_config():
    """Return a copy of the current quantization configuration."""
    return dict(_quant_cfg)


def load_quant_config_from_env():
    """Read QUANT_* environment variables (exported by shell script) and apply them.

    Environment variables (all optional, defaults match _quant_cfg):
        QUANT_IA_Q                   : 'true' / 'false'
        QUANT_W_Q                    : 'true' / 'false'
        QUANT_IA_BITS                : 8 / 16
        QUANT_W_BITS                 : 8 / 16
        QUANT_IA_GRANULARITY         : per_tensor / per_channel / per_group /
                                       mx_int8 / mx_int6 / mx_int4 /
                                       mx_fp8_e4m3 / mx_fp8_e5m2 / shared_exp
        QUANT_W_GRANULARITY          : same choices
        QUANT_IA_GROUP_SIZE          : 8 / 16 / 32 / 64
        QUANT_W_GROUP_SIZE           : 8 / 16 / 32 / 64
        QUANT_IA_SHARED_EXP_NUM_GROUPS : int >= 0
        QUANT_W_SHARED_EXP_NUM_GROUPS  : int >= 0
        QUANT_IA_MX_BLOCK_SIZE       : 16 / 32 / 64
        QUANT_W_MX_BLOCK_SIZE        : 16 / 32 / 64
        QUANT_IA_MX_MIXED_TH_HI      : float in (0, 1]  (mx_int_mixed INT8 boundary)
        QUANT_IA_MX_MIXED_TH_LO      : float in (0, 1]  (mx_int_mixed INT6/INT4 boundary)
        QUANT_W_MX_MIXED_TH_HI       : float in (0, 1]
        QUANT_W_MX_MIXED_TH_LO       : float in (0, 1]
        QUANT_IA_SCALE_FORMAT        : fp32 / fp16 / e11m4 / e8m7
        QUANT_W_SCALE_FORMAT         : fp32 / fp16 / e11m4 / e8m7
        QUANT_DEBUG_NAN               : 'true' / 'false' - enable NaN checks
                                        (each check forces a GPU sync; leave
                                        off for normal simulation speed)
        QUANT_LOG_MX_BITS             : 'true' / 'false' - log mx_int_mixed
                                        per-block bit allocation. Accumulates
                                        GPU-side counts with no per-call sync;
                                        read via get_mx_bit_alloc(). Off by
                                        default -> zero overhead.
    """
    def _bool(val):
        return val.strip().lower() == 'true'

    global _DEBUG_NAN_CHECK, _LOG_MX_BITS
    _DEBUG_NAN_CHECK = _bool(os.environ.get('QUANT_DEBUG_NAN', 'false'))
    _LOG_MX_BITS = _bool(os.environ.get('QUANT_LOG_MX_BITS', 'false'))

    set_quant_config(
        ia_q=_bool(os.environ.get('QUANT_IA_Q', 'false')),
        w_q=_bool(os.environ.get('QUANT_W_Q', 'false')),
        ia_bits=int(os.environ.get('QUANT_IA_BITS', 8)),
        w_bits=int(os.environ.get('QUANT_W_BITS', 8)),
        ia_granularity=os.environ.get('QUANT_IA_GRANULARITY', 'per_tensor'),
        w_granularity=os.environ.get('QUANT_W_GRANULARITY', 'per_channel'),
        ia_group_size=int(os.environ.get('QUANT_IA_GROUP_SIZE', 64)),
        w_group_size=int(os.environ.get('QUANT_W_GROUP_SIZE', 64)),
        ia_shared_exp_num_groups=int(os.environ.get('QUANT_IA_SHARED_EXP_NUM_GROUPS', 0)),
        w_shared_exp_num_groups=int(os.environ.get('QUANT_W_SHARED_EXP_NUM_GROUPS', 0)),
        ia_mx_block_size=int(os.environ.get('QUANT_IA_MX_BLOCK_SIZE', 32)),
        w_mx_block_size=int(os.environ.get('QUANT_W_MX_BLOCK_SIZE', 32)),
        ia_mx_mixed_th_hi=float(os.environ.get('QUANT_IA_MX_MIXED_TH_HI', 0.25)),
        ia_mx_mixed_th_lo=float(os.environ.get('QUANT_IA_MX_MIXED_TH_LO', 0.0625)),
        w_mx_mixed_th_hi=float(os.environ.get('QUANT_W_MX_MIXED_TH_HI', 0.25)),
        w_mx_mixed_th_lo=float(os.environ.get('QUANT_W_MX_MIXED_TH_LO', 0.0625)),
        ia_scale_format=os.environ.get('QUANT_IA_SCALE_FORMAT', 'fp32'),
        w_scale_format=os.environ.get('QUANT_W_SCALE_FORMAT', 'fp32'),
    )
    cfg = get_quant_config()
    print(f"[INFO] Quant config loaded from env: ia_q={cfg['ia_q']}  w_q={cfg['w_q']}  "
          f"ia_granularity={cfg['ia_granularity']}  w_granularity={cfg['w_granularity']}  "
          f"debug_nan_check={_DEBUG_NAN_CHECK}")


# Apply quant config from environment variables at module load time
load_quant_config_from_env()


# -------------------------------------------------------------------
# Per-frame activation quantization error tracker
# -------------------------------------------------------------------
# Each entry: per-tensor MAE tensor (GPU, not yet synced) of
# (fp_activation - quant_activation) for one layer call. We defer the
# GPU->CPU sync (.item()) until get_quant_error() is called at the end of a
# frame instead of doing it on every _fake_quantize_act call, which used to
# force a full pipeline stall per layer.
_quant_error_buf: list = []


def reset_quant_error():
    """Clear the activation error buffer. Call once before each frame."""
    _quant_error_buf.clear()


def get_quant_error():
    """Return mean-of-layer-MAEs accumulated since last reset.

    Steps:
      1. Each _fake_quantize_act call appends |fp - quant|.mean() (as a GPU
         scalar tensor, no sync) for that layer.
      2. This function stacks and averages all those per-layer values on
         GPU, then syncs to CPU exactly once.

    Returns:
        float: averaged MAE across all layers, or None if buffer is empty.
    """
    if not _quant_error_buf:
        return None
    return torch.stack(_quant_error_buf).mean().item()


# -------------------------------------------------------------------
# mx_int_mixed bit-allocation tracker
# -------------------------------------------------------------------
# Running per-tag accumulator: an int64 GPU tensor [n_int4, n_int6, n_int8] of
# cumulative per-block bit-width counts. Counts are summed IN PLACE on the GPU
# (no per-call sync, O(1) memory regardless of how many calls happen), and
# get_mx_bit_alloc() syncs to CPU exactly once. Enabled only when
# QUANT_LOG_MX_BITS=true. Activation and weight allocations tracked separately.
_mx_bit_alloc_acc: dict = {'act': None, 'wt': None}


def reset_mx_bit_alloc(tags=('act', 'wt')):
    """Reset mx_int_mixed bit-allocation accumulators.

    Args:
        tags: which accumulators to clear. Defaults to both ('act', 'wt').
              Pass ('act',) to reset only the activation accumulator per sample
              while keeping the (static, cache-computed) weight accumulator.
    """
    for t in tags:
        _mx_bit_alloc_acc[t] = None


def _accumulate_mx_bit_alloc(tag, counts):
    """Add a per-call [n_int4, n_int6, n_int8] count tensor into the running
    accumulator for `tag`, in place on the GPU (no sync)."""
    acc = _mx_bit_alloc_acc[tag]
    if acc is None:
        _mx_bit_alloc_acc[tag] = counts.clone()
    else:
        acc.add_(counts)


def _summarize_mx_bit_alloc(acc):
    """Sync one accumulator tensor to CPU (single sync) and return a stats dict.

    Returns None if the accumulator is empty or holds no blocks.
    """
    if acc is None:
        return None
    n4, n6, n8 = acc.tolist()  # single sync
    total = n4 + n6 + n8
    if total == 0:
        return None
    return {
        'avg_bits':  (n4 * 4 + n6 * 6 + n8 * 8) / total,
        'n_int4':    n4,
        'n_int6':    n6,
        'n_int8':    n8,
        'n_blocks':  total,
        'frac_int4': n4 / total,
        'frac_int6': n6 / total,
        'frac_int8': n8 / total,
    }


def get_mx_bit_alloc():
    """Return mx_int_mixed bit-allocation stats accumulated since last reset.

    Returns None if logging is disabled or no mixed-precision block ran.
    Otherwise returns a dict with separate 'act' / 'wt' entries (each value is a
    per-category stats dict or None):
        {
            'act': {...} or None,   # activation blocks
            'wt':  {...} or None,   # weight blocks
        }
    Each per-category stats dict has the fields:
        avg_bits  : block-count-weighted average bit-width
        n_int4/n_int6/n_int8 : per-bit-width block counts
        n_blocks  : total blocks
        frac_int4/frac_int6/frac_int8 : per-bit-width block fractions
    """
    act = _summarize_mx_bit_alloc(_mx_bit_alloc_acc['act'])
    wt  = _summarize_mx_bit_alloc(_mx_bit_alloc_acc['wt'])
    if act is None and wt is None:
        return None
    return {'act': act, 'wt': wt}


# -------------------------------------------------------------------
# Asymmetric fake-quantization core
# -------------------------------------------------------------------

def _asym_fake_quant(x, x_min, x_max, maxq, scale_format='fp32'):
    """Core asymmetric fake-quantization (unsigned, zero-point based).

    Quantization formula:
        scale    = clamp((x_max - x_min) / maxq, min=1e-4)
        scale    = quantize_scale_format(scale, scale_format)
        zero     = round(-x_min / scale)
        q        = clamp(round(x / scale) + zero, 0, maxq)
        x_quant  = scale * (q - zero)

    Special cases:
        - near-zero range (< 1e-6): output x_min as constant (no information)
        - NaN/Inf in quantized tensor: replaced via nan_to_num; optional pdb
          breakpoint if QUANT_DEBUG_NAN=true (see _nan_debug_check)

    Args:
        x     : input tensor (any shape)
        x_min : minimum values, broadcastable to x.shape
        x_max : maximum values, broadcastable to x.shape
        maxq  : unsigned quantization upper bound (e.g. 255 for INT8)
        scale_format : scale-factor storage format for per_group paths

    Returns:
        Asymmetrically fake-quantized tensor in original dtype.
    """
    orig_dtype = x.dtype
    if x.dtype != torch.float32:
        x = x.to(torch.float32)
    if x_min.dtype != torch.float32:
        x_min = x_min.to(torch.float32)
    if x_max.dtype != torch.float32:
        x_max = x_max.to(torch.float32)

    range_val = x_max - x_min
    near_zero = range_val.abs() < 1e-6

    # avoid division by zero: replace zero range with 1.0 before computing scale
    safe_range = torch.where(near_zero, torch.ones_like(range_val), range_val)
    scale = torch.clamp(safe_range / maxq, min=1e-4)
    scale = quantize_scale_format(scale, scale_format)
    zero  = torch.round(-x_min / scale)

    q = torch.round(x / scale) + zero
    q = torch.nan_to_num(q, nan=0.0, posinf=float(maxq), neginf=0.0)
    q = torch.clamp(q, 0, maxq)
    x_quant = scale * (q - zero)

    # constant output for near-zero range regions
    x_quant = torch.where(near_zero, x_min.expand_as(x_quant), x_quant)

    _nan_debug_check(x_quant, lambda: [
        f"[WARN] x_min range: [{x_min.min().item():.6f}, {x_min.max().item():.6f}]",
        f"[WARN] x_max range: [{x_max.min().item():.6f}, {x_max.max().item():.6f}]",
        f"[WARN] scale range: [{scale.min().item():.6e}, {scale.max().item():.6e}]",
    ])

    return x_quant.to(orig_dtype)


# -------------------------------------------------------------------
# MX INT fake-quantization core  (OCP Microscaling, symmetric)
# -------------------------------------------------------------------
# MX INT format (INT8 / INT6 / INT4):
#   - Tensor split into blocks along the Cin axis (same direction as per_group)
#   - Each block shares one E8M0 scale = 2^(floor(log2(max_abs)) - floor(log2(maxval)))
#   - Elements quantized symmetrically: q = clamp(round(x / scale), -maxval, maxval)
#   - Near-zero blocks (max_abs < 1e-6) are output as zero

def _mx_int_fake_quant_block(x_g, x_abs_max, maxval):
    """MX INT fake-quant for an already-grouped tensor (INT8 / INT6 / INT4).

    Args:
        x_g      : grouped tensor  [..., block_size, ...]
        x_abs_max: per-block max-abs, broadcastable to x_g.shape
        maxval   : symmetric clamp bound (127 / 31 / 7 for INT8 / INT6 / INT4)

    Returns:
        Fake-quantized tensor in original dtype (symmetric, power-of-2 scale).
    """
    orig_dtype = x_g.dtype
    if x_g.dtype != torch.float32:
        x_g = x_g.to(torch.float32)
    if x_abs_max.dtype != torch.float32:
        x_abs_max = x_abs_max.to(torch.float32)

    near_zero = x_abs_max < 1e-6
    safe_max  = torch.where(near_zero, torch.ones_like(x_abs_max), x_abs_max)

    # E8M0 shared exponent: floor(log2(max_abs)) - floor(log2(maxval))
    # Separating the two floors avoids underestimating the exponent when
    # log2(max_abs/maxval) falls just below an integer (saturation clipping).
    log2_maxval = float(math.floor(math.log2(maxval)))
    exp   = torch.floor(torch.log2(safe_max)) - log2_maxval
    exp   = torch.clamp(exp, -127.0, 127.0)
    scale = torch.pow(2.0, exp)

    q   = torch.round(x_g / scale)
    q   = torch.clamp(q, -maxval, maxval)
    x_q = scale * q

    # near-zero blocks produce exactly zero
    x_q = torch.where(near_zero.expand_as(x_q), torch.zeros_like(x_q), x_q)

    _nan_debug_check(x_q, lambda: [
        f"[WARN] maxval={maxval}",
        f"[WARN] x_abs_max range: [{x_abs_max.min().item():.6e}, {x_abs_max.max().item():.6e}]",
        f"[WARN] exp   range: [{exp.min().item():.4f}, {exp.max().item():.4f}]",
        f"[WARN] scale range: [{scale.min().item():.6e}, {scale.max().item():.6e}]",
        f"[WARN] q     range: [{q.min().item():.4f}, {q.max().item():.4f}]",
    ])

    return x_q.to(orig_dtype)


def _mx_int8_fake_quant_block(x_g, x_abs_max):
    """MX INT8 fake-quant wrapper (calls _mx_int_fake_quant_block with maxval=127)."""
    return _mx_int_fake_quant_block(x_g, x_abs_max, _MX_INT8_MAXVAL)


# -------------------------------------------------------------------
# MX INT mixed-precision fake-quant  (per-block INT8 / INT6 / INT4)
# -------------------------------------------------------------------
# Same block structure and E8M0 power-of-2 shared scale as plain MX INT, but
# each block picks its own bit-width from the ratio of its max-abs to the row
# reference max:
#     r = block_abs_max / ref_max
#     r >= th_hi          -> INT8 (maxval 127)
#     th_lo <= r < th_hi  -> INT6 (maxval  31)
#     r <  th_lo          -> INT4 (maxval   7)
# Rationale: a block's absolute quant step is ~ block_abs_max / maxval, so a
# block whose max is far below the row peak can use fewer levels while keeping
# its absolute error comparable to the INT8 error of the dominant block.
# The uniform-error boundaries are 31/127 (~0.244) and 7/127 (~0.055), which
# the defaults round to the clean power-of-two values 1/4 and 1/16.

def _mx_int_mixed_fake_quant_block(x_g, x_abs_max, ref_max, th_hi, th_lo, tag=None):
    """MX INT mixed-precision fake-quant for an already-grouped tensor.

    Args:
        x_g      : grouped tensor  [..., num_blocks, block_size]
        x_abs_max: per-block max-abs [..., num_blocks, 1]
        ref_max  : per-row reference max-abs, broadcastable to x_abs_max
                   (e.g. [..., 1, 1]); used to compute the relative ratio
        th_hi    : INT8/INT6 boundary ratio (0 < th_lo <= th_hi <= 1)
        th_lo    : INT6/INT4 boundary ratio
        tag      : optional bit-allocation bucket ('act' | 'wt'). When set and
                   QUANT_LOG_MX_BITS=true, per-block bit-width counts are
                   accumulated into that bucket (no CPU sync).

    Returns:
        Fake-quantized tensor in original dtype (symmetric, power-of-2 scale,
        per-block bit-width).
    """
    orig_dtype = x_g.dtype
    if x_g.dtype != torch.float32:
        x_g = x_g.to(torch.float32)
    if x_abs_max.dtype != torch.float32:
        x_abs_max = x_abs_max.to(torch.float32)
    if ref_max.dtype != torch.float32:
        ref_max = ref_max.to(torch.float32)

    near_zero = x_abs_max < 1e-6
    safe_max  = torch.where(near_zero, torch.ones_like(x_abs_max), x_abs_max)

    # per-block ratio vs the row reference; guard against zero reference row
    safe_ref = torch.where(ref_max < 1e-6, torch.ones_like(ref_max), ref_max)
    ratio    = x_abs_max / safe_ref

    # per-block symmetric clamp bound: start at INT4, promote by threshold
    maxval = torch.full_like(x_abs_max, _MX_INT4_MAXVAL)
    maxval = torch.where(ratio >= th_lo, torch.full_like(maxval, _MX_INT6_MAXVAL), maxval)
    maxval = torch.where(ratio >= th_hi, torch.full_like(maxval, _MX_INT8_MAXVAL), maxval)

    # Low-cost bit-allocation logging: accumulate per-bit-width block counts as
    # a small GPU tensor (no CPU sync here). near-zero blocks still hold a
    # maxval bucket but produce zero output; counting them by ratio bucket keeps
    # the stat aligned with the assigned bit-width. Guarded by env flag.
    if _LOG_MX_BITS and tag is not None:
        _accumulate_mx_bit_alloc(tag, torch.stack([
            (maxval == _MX_INT4_MAXVAL).sum(),
            (maxval == _MX_INT6_MAXVAL).sum(),
            (maxval == _MX_INT8_MAXVAL).sum(),
        ]))

    # E8M0 shared exponent per block: floor(log2(max_abs)) - floor(log2(maxval)).
    # floor(log2(maxval)) matches _mx_int_fake_quant_block: {7,31,127} -> {2,4,6}.
    log2_maxval = torch.floor(torch.log2(maxval))
    exp   = torch.floor(torch.log2(safe_max)) - log2_maxval
    exp   = torch.clamp(exp, -127.0, 127.0)
    scale = torch.pow(2.0, exp)

    q   = torch.round(x_g / scale)
    # tensor-valued clamp bounds (per-block maxval): use minimum/maximum
    q   = torch.minimum(torch.maximum(q, -maxval), maxval)
    x_q = scale * q

    # near-zero blocks produce exactly zero
    x_q = torch.where(near_zero.expand_as(x_q), torch.zeros_like(x_q), x_q)

    _nan_debug_check(x_q, lambda: [
        f"[WARN] th_hi={th_hi}  th_lo={th_lo}",
        f"[WARN] x_abs_max range: [{x_abs_max.min().item():.6e}, {x_abs_max.max().item():.6e}]",
        f"[WARN] ratio  range: [{ratio.min().item():.4f}, {ratio.max().item():.4f}]",
        f"[WARN] maxval unique: {torch.unique(maxval).tolist()}",
        f"[WARN] exp    range: [{exp.min().item():.4f}, {exp.max().item():.4f}]",
        f"[WARN] scale  range: [{scale.min().item():.6e}, {scale.max().item():.6e}]",
    ])

    return x_q.to(orig_dtype)


# -------------------------------------------------------------------
# MX FP8 fake-quantization core  (OCP Microscaling, E4M3FN / E5M2)
# -------------------------------------------------------------------
# MX FP8 format (shared across E4M3 and E5M2):
#   1. E8M0 shared scale per block  = 2^(floor(log2(max_abs)) - floor(log2(fp8_maxval)))
#   2. Normalize each element by shared scale
#   3. Fake-quantize normalized value to FP8 (normal + subnormal)
#   4. Dequantize: multiply back by shared scale

def _fp8_fake_quant_values(x_abs, max_exp_ub, min_exp_ub, mantissa_bits, maxval):
    """Round non-negative values to the nearest FP8 representable number.

    Supports both normal and subnormal FP8 numbers.

    Normal range   (|x| >= 2^min_exp_ub):
        step = 2^(floor(log2(x)) - mantissa_bits)
        q    = round(x / step) * step,  clamped to maxval

    Subnormal range (0 < |x| < 2^min_exp_ub):
        step = 2^(min_exp_ub - mantissa_bits)   (fixed)
        q    = round(x / step) * step

    Args:
        x_abs        : non-negative tensor (already clamped to maxval)
        max_exp_ub   : max unbiased exponent for normal numbers
        min_exp_ub   : min unbiased exponent for normal numbers
        mantissa_bits: number of mantissa bits
        maxval       : max representable FP8 value

    Returns:
        Fake-quantized non-negative tensor.
    """
    is_zero = (x_abs == 0.0)
    safe_x  = torch.clamp(x_abs, min=1e-38)

    exp_ub    = torch.floor(torch.log2(safe_x))
    is_normal = (exp_ub >= min_exp_ub)

    # normal: per-element step size
    normal_step = torch.pow(2.0, exp_ub - mantissa_bits)
    normal_q    = torch.round(x_abs / normal_step) * normal_step
    normal_q    = torch.clamp(normal_q, max=maxval)

    # subnormal: fixed step size  2^(min_exp_ub - mantissa_bits)
    sub_step = 2.0 ** (min_exp_ub - mantissa_bits)
    sub_q    = torch.round(x_abs / sub_step) * sub_step

    x_q = torch.where(is_normal, normal_q, sub_q)
    x_q = torch.where(is_zero, torch.zeros_like(x_q), x_q)

    _nan_debug_check(x_q, lambda: [
        f"[WARN] x_abs    range: [{x_abs.min().item():.6e}, {x_abs.max().item():.6e}]",
        f"[WARN] exp_ub   range: [{exp_ub.min().item():.4f}, {exp_ub.max().item():.4f}]",
        f"[WARN] normal_step range: [{normal_step.min().item():.6e}, {normal_step.max().item():.6e}]",
        f"[WARN] sub_step : {sub_step:.6e}",
    ])

    return x_q


def _mx_fp8_fake_quant_block(x_g, x_abs_max,
                              fp8_maxval, max_exp_ub, min_exp_ub, mantissa_bits):
    """MX FP8 fake-quant for an already-grouped tensor.

    Steps:
        1. Compute E8M0 shared scale from max_abs of each block.
        2. Normalize x_g by shared scale and clamp to fp8_maxval.
        3. Fake-quantize to FP8 (sign-magnitude: quantize |x|, restore sign).
        4. Dequantize by shared scale.
        5. Force near-zero blocks to zero.

    Args:
        x_g          : grouped tensor [..., block_size, ...]
        x_abs_max    : per-block max-abs, broadcastable to x_g.shape
        fp8_maxval   : max representable FP8 value  (e.g. 240 for E4M3)
        max_exp_ub   : max unbiased exponent for normal FP8 numbers
        min_exp_ub   : min unbiased exponent for normal FP8 numbers
        mantissa_bits: number of mantissa bits

    Returns:
        Fake-quantized tensor in original dtype.
    """
    orig_dtype = x_g.dtype
    if x_g.dtype != torch.float32:
        x_g = x_g.to(torch.float32)
    if x_abs_max.dtype != torch.float32:
        x_abs_max = x_abs_max.to(torch.float32)

    near_zero = x_abs_max < 1e-6
    safe_max  = torch.where(near_zero, torch.ones_like(x_abs_max), x_abs_max)

    # E8M0 shared exponent: floor(log2(max_abs)) - floor(log2(fp8_maxval))
    # Separating the two floors (same rationale as MX INT8) prevents saturation
    # clipping when log2(max_abs/fp8_maxval) falls just below an integer.
    _log2_fp8_maxval = float(math.floor(math.log2(fp8_maxval)))
    exp   = torch.floor(torch.log2(safe_max)) - _log2_fp8_maxval
    exp   = torch.clamp(exp, -127.0, 127.0)
    scale = torch.pow(2.0, exp)

    # normalize and clamp to FP8 representable range
    x_norm = torch.clamp(x_g / scale, -fp8_maxval, fp8_maxval)

    # FP8 fake-quant in sign-magnitude form
    sign    = torch.sign(x_norm)
    x_abs_q = _fp8_fake_quant_values(x_norm.abs(), max_exp_ub, min_exp_ub,
                                      mantissa_bits, fp8_maxval)
    x_q = sign * x_abs_q * scale

    # near-zero blocks produce exactly zero
    x_q = torch.where(near_zero.expand_as(x_q), torch.zeros_like(x_q), x_q)

    _nan_debug_check(x_q, lambda: [
        f"[WARN] fp8_maxval={fp8_maxval}  max_exp_ub={max_exp_ub}  min_exp_ub={min_exp_ub}  mantissa_bits={mantissa_bits}",
        f"[WARN] x_abs_max range: [{x_abs_max.min().item():.6e}, {x_abs_max.max().item():.6e}]",
        f"[WARN] exp    range: [{exp.min().item():.4f}, {exp.max().item():.4f}]",
        f"[WARN] scale  range: [{scale.min().item():.6e}, {scale.max().item():.6e}]",
        f"[WARN] x_norm range: [{x_norm.min().item():.6f}, {x_norm.max().item():.6f}]",
        f"[WARN] x_abs_q range: [{x_abs_q.min().item():.6e}, {x_abs_q.max().item():.6e}]",
    ])

    return x_q.to(orig_dtype)


# -------------------------------------------------------------------
# Shared-exponent group fake-quantization core
# -------------------------------------------------------------------
# Shared-exponent format (MX-style with per-group FP16 scale):
#   1. Compute bucket max_abs over consecutive groups (shared_exp_num_groups).
#      shared_exp_num_groups=0 means one bucket over all groups.
#   2. Derive FP16 biased exponent from FP16(bucket_max / 127):
#        exp_shared = FP16 exponent field of bucket_scale
#        pow2_shared = 2^(exp_shared - 15)
#   3. Per-group scale with shared exp_shared, per-group 10-bit mantissa:
#        ratio = group_max / (127 * pow2_shared)
#        ratio >= 1.0 (normalized 1.M):
#          M_int = round((ratio - 1.0) * 1024), clamped to [0, 1023]
#          scale_g = (1 + M_int/1024) * pow2_shared
#        ratio <  1.0 (denormal 0.M):
#          M_int = round(ratio * 1024), clamped to [1, 1023]
#          scale_g = (M_int/1024) * pow2_shared
#   4. Symmetric INT8: q = round(x / scale_g), clamp to [-127, 127]
#   5. Dequantize: x_q = scale_g * q

def _broadcast_shared_exp_max(x_abs_max_group, group_dim, shared_exp_num_groups):
    """Broadcast per-bucket max-abs to each group for shared-exponent lookup.

    Args:
        x_abs_max_group      : per-group max-abs, broadcastable to x_g
        group_dim            : dimension index of num_groups
        shared_exp_num_groups: consecutive groups sharing one exponent.
                               0 means all groups share a single exponent.

    Returns:
        Tensor with the same shape as x_abs_max_group. Each group entry holds
        the max-abs of its exponent-sharing bucket.
    """
    num_groups = x_abs_max_group.shape[group_dim]

    if shared_exp_num_groups <= 0 or shared_exp_num_groups >= num_groups:
        return x_abs_max_group.amax(dim=group_dim, keepdim=True).expand_as(x_abs_max_group)

    bucket_size = int(shared_exp_num_groups)
    x = x_abs_max_group.movedim(group_dim, -1)
    pad = (bucket_size - x.shape[-1] % bucket_size) % bucket_size
    if pad > 0:
        x = F.pad(x, (0, pad))

    n_padded = x.shape[-1]
    num_buckets = n_padded // bucket_size
    x_buckets = x.reshape(*x.shape[:-1], num_buckets, bucket_size)
    bucket_max = x_buckets.amax(dim=-1, keepdim=True)
    bucket_max = bucket_max.expand(*bucket_max.shape[:-2], num_buckets, bucket_size)
    bucket_max = bucket_max.reshape(*bucket_max.shape[:-2], n_padded)[..., :num_groups]
    return bucket_max.movedim(-1, group_dim)


def _shared_exp_fake_quant_grouped(x_g, x_abs_max_group, shared_exp_num_groups=0, group_dim=1):
    """Shared-exponent group fake-quant for an already-grouped tensor.

    Groups share an FP16 exponent in consecutive buckets of
    `shared_exp_num_groups`, while each group has its own 10-bit FP16 mantissa
    in its scale factor (normalized 1.M or denormal 0.M).
    Elements are quantized symmetrically to INT8 [-127, 127].

    Args:
        x_g                  : grouped tensor  [..., group_size, ...]
        x_abs_max_group      : per-group max-abs, broadcastable to x_g.shape
        shared_exp_num_groups: consecutive groups sharing one FP16 exponent.
                               0 (default) = all groups share one exponent.
                               If num_groups is not divisible, the last bucket
                               uses only the remaining groups.
        group_dim            : dimension index of num_groups in x_g / x_abs_max_group

    Returns:
        Fake-quantized tensor in original dtype.
    """
    orig_dtype = x_g.dtype
    if x_g.dtype != torch.float32:
        x_g = x_g.to(torch.float32)
    if x_abs_max_group.dtype != torch.float32:
        x_abs_max_group = x_abs_max_group.to(torch.float32)

    x_abs_max_shared = _broadcast_shared_exp_max(
        x_abs_max_group, group_dim, shared_exp_num_groups)

    near_zero_global = x_abs_max_shared < 1e-6
    safe_global_max  = torch.where(near_zero_global,
                                   torch.ones_like(x_abs_max_shared),
                                   x_abs_max_shared)

    # ------------------------------------------------------------------
    # Step 1: Shared exponent from FP16(global_max / 127)
    # Match gen_golden_vec_mxint8_model: exp field of fp16(ich_max / 127).
    # ------------------------------------------------------------------
    global_scale_val  = safe_global_max / _SHARED_EXP_MAXVAL
    global_scale_fp16 = global_scale_val.to(torch.float16)
    global_scale_fp32 = global_scale_fp16.to(torch.float32)
    global_scale_fp16 = torch.where(
        global_scale_fp32 < 1e-6,
        torch.ones_like(global_scale_fp16),
        global_scale_fp16,
    )
    scale_bits = global_scale_fp16.view(torch.int16).to(torch.int64) & 0xFFFF
    exp_shared_biased = ((scale_bits >> 10) & 0x1F).to(torch.float32)
    pow2_shared       = torch.pow(2.0, exp_shared_biased - _FP16_BIAS)

    # ------------------------------------------------------------------
    # Step 2: Per-group scale (shared exponent, per-group mantissa)
    # ratio = group_max / (127 * pow2_shared)
    #   ratio >= 1.0 -> normalized 1.M
    #   ratio <  1.0 -> denormal  0.M  (M_int clamped to [1, 1023])
    # ------------------------------------------------------------------
    near_zero_group = x_abs_max_group < 1e-6
    safe_group_max  = torch.where(near_zero_group,
                                  torch.zeros_like(x_abs_max_group),
                                  x_abs_max_group)

    ratio = safe_group_max / (_SHARED_EXP_MAXVAL * pow2_shared)

    ratio_norm = torch.clamp(ratio, 1.0, 2.0 - 1.0 / 1024.0)
    M_int_norm = torch.round((ratio_norm - 1.0) * 1024.0)
    M_int_norm = torch.clamp(M_int_norm, 0.0, 1023.0)
    scale_norm = (1.0 + M_int_norm / 1024.0) * pow2_shared

    M_int_denorm = torch.round(ratio * 1024.0)
    M_int_denorm = torch.clamp(M_int_denorm, 1.0, 1023.0)
    scale_denorm = (M_int_denorm / 1024.0) * pow2_shared

    is_norm = ratio >= 1.0
    scale   = torch.where(is_norm, scale_norm, scale_denorm)

    # For near-zero groups: minimum scale with shared exponent (1.0 * pow2_shared).
    scale = torch.where(near_zero_group,
                        (1.0 * pow2_shared).expand_as(scale),
                        scale)

    # ------------------------------------------------------------------
    # Step 3: Symmetric quantization  q in [-127, 127]
    # ------------------------------------------------------------------
    q   = torch.round(x_g / scale)
    q   = torch.clamp(q, -_SHARED_EXP_MAXVAL, _SHARED_EXP_MAXVAL)
    x_q = scale * q

    # Group near-zero -> output exactly zero
    x_q = torch.where(near_zero_group.expand_as(x_q),
                      torch.zeros_like(x_q), x_q)

    # Global near-zero -> output exactly zero
    x_q = torch.where(near_zero_global.expand_as(x_q),
                      torch.zeros_like(x_q), x_q)

    _nan_debug_check(x_q, lambda: [
        f"[WARN] x_abs_max_shared range: [{x_abs_max_shared.min().item():.6e}, {x_abs_max_shared.max().item():.6e}]",
        f"[WARN] x_abs_max_group  range: [{x_abs_max_group.min().item():.6e}, {x_abs_max_group.max().item():.6e}]",
        f"[WARN] exp_shared_biased range: [{exp_shared_biased.min().item():.1f}, {exp_shared_biased.max().item():.1f}]",
        f"[WARN] pow2_shared range: [{pow2_shared.min().item():.6e}, {pow2_shared.max().item():.6e}]",
        f"[WARN] scale range: [{scale.min().item():.6e}, {scale.max().item():.6e}]",
        f"[WARN] q     range: [{q.min().item():.4f}, {q.max().item():.4f}]",
    ])

    return x_q.to(orig_dtype)


# -------------------------------------------------------------------
# Activation fake-quantization
# -------------------------------------------------------------------
# Transformer activation shape: [*, C] where C is the last (feature) dimension.
# All activation functions flatten leading dims to N=[B*T or B*T*...] for
# processing, then reshape back to the original shape.

def _fq_act_per_tensor(x, qmax):
    """Per-tensor asymmetric: single scale/zero over entire activation tensor."""
    x_min = x.min()
    x_max = x.max()
    return _asym_fake_quant(x, x_min, x_max, qmax)


def _fq_act_per_channel(x, qmax):
    """Per-token asymmetric: one scale per token position, reduce over C (last dim).

    x shape: [*, C]  (C is the hidden/feature dimension)
    scale / zero shape: [*, 1]
    """
    x_min = x.amin(dim=-1, keepdim=True)
    x_max = x.amax(dim=-1, keepdim=True)
    return _asym_fake_quant(x, x_min, x_max, qmax)


def _fq_act_per_group(x, qmax, group_size, scale_format='fp32'):
    """Per-token with groups along C (asymmetric).

    x shape: [*, C]  →  flatten to [N, C]  →  group C into [N, num_groups, group_size]
    min/max taken over group_size per (N, num_groups).
    scale / zero shape: [N, num_groups, 1]
    """
    orig_shape = x.shape
    C = orig_shape[-1]
    N = x.numel() // C
    x_2d = x.reshape(N, C)

    if C % group_size != 0:
        pad   = group_size - (C % group_size)
        x_pad = F.pad(x_2d, (0, pad))
        C_pad = C + pad
    else:
        x_pad = x_2d
        C_pad = C

    num_groups = C_pad // group_size
    # [N, num_groups, group_size]
    x_g   = x_pad.reshape(N, num_groups, group_size)
    x_min = x_g.amin(dim=2, keepdim=True)  # [N, num_groups, 1]
    x_max = x_g.amax(dim=2, keepdim=True)
    x_q   = _asym_fake_quant(x_g, x_min, x_max, qmax, scale_format=scale_format)
    return x_q.reshape(N, C_pad)[:, :C].reshape(orig_shape)


def _fq_act_mx_int(x, block_size, maxval):
    """MX INT activation fake-quant: blocks along C, symmetric power-of-2 scale.

    Supports INT8 / INT6 / INT4 via the `maxval` argument.

    x shape: [*, C]  →  flatten to [N, C]
    C is split into blocks of `block_size`.
    max_abs taken over block_size per (N, num_blocks).
    scale shape: [N, num_blocks, 1]
    """
    orig_shape = x.shape
    C = orig_shape[-1]
    N = x.numel() // C
    x_2d = x.reshape(N, C)

    if C % block_size != 0:
        pad   = block_size - (C % block_size)
        x_pad = F.pad(x_2d, (0, pad))
        C_pad = C + pad
    else:
        x_pad = x_2d
        C_pad = C

    num_blocks = C_pad // block_size
    # [N, num_blocks, block_size]
    x_g       = x_pad.reshape(N, num_blocks, block_size)
    x_abs_max = x_g.abs().amax(dim=2, keepdim=True)  # [N, num_blocks, 1]
    x_q       = _mx_int_fake_quant_block(x_g, x_abs_max, maxval)
    return x_q.reshape(N, C_pad)[:, :C].reshape(orig_shape)


def _fq_act_mx_int8(x, block_size):
    """MX INT8 activation fake-quant wrapper (calls _fq_act_mx_int with maxval=127)."""
    return _fq_act_mx_int(x, block_size, _MX_INT8_MAXVAL)


def _fq_act_mx_int_mixed(x, block_size, th_hi, th_lo):
    """MX INT mixed-precision activation fake-quant: blocks along C.

    Each block is assigned INT8 / INT6 / INT4 from its max-abs relative to the
    per-token (per-row) reference max.

    x shape: [*, C]  ->  flatten to [N, C]
    ref_max is the row max over all blocks -> shape [N, 1, 1].
    """
    orig_shape = x.shape
    C = orig_shape[-1]
    N = x.numel() // C
    x_2d = x.reshape(N, C)

    if C % block_size != 0:
        pad   = block_size - (C % block_size)
        x_pad = F.pad(x_2d, (0, pad))
        C_pad = C + pad
    else:
        x_pad = x_2d
        C_pad = C

    num_blocks = C_pad // block_size
    # [N, num_blocks, block_size]
    x_g       = x_pad.reshape(N, num_blocks, block_size)
    x_abs_max = x_g.abs().amax(dim=2, keepdim=True)      # [N, num_blocks, 1]
    ref_max   = x_abs_max.amax(dim=1, keepdim=True)       # [N, 1, 1] per-row reference
    x_q       = _mx_int_mixed_fake_quant_block(x_g, x_abs_max, ref_max, th_hi, th_lo, tag='act')
    return x_q.reshape(N, C_pad)[:, :C].reshape(orig_shape)


def _fq_act_mx_fp8(x, block_size, fp8_maxval, max_exp_ub, min_exp_ub, mantissa_bits):
    """MX FP8 activation fake-quant: blocks along C, E8M0 shared scale.

    Identical grouping strategy to _fq_act_mx_int8; only the element
    quantizer differs (FP8 instead of INT8).

    x shape: [*, C]  →  flatten to [N, C]
    scale shape: [N, num_blocks, 1]
    """
    orig_shape = x.shape
    C = orig_shape[-1]
    N = x.numel() // C
    x_2d = x.reshape(N, C)

    if C % block_size != 0:
        pad   = block_size - (C % block_size)
        x_pad = F.pad(x_2d, (0, pad))
        C_pad = C + pad
    else:
        x_pad = x_2d
        C_pad = C

    num_blocks = C_pad // block_size
    x_g       = x_pad.reshape(N, num_blocks, block_size)
    x_abs_max = x_g.abs().amax(dim=2, keepdim=True)
    x_q       = _mx_fp8_fake_quant_block(x_g, x_abs_max,
                                          fp8_maxval, max_exp_ub, min_exp_ub, mantissa_bits)
    return x_q.reshape(N, C_pad)[:, :C].reshape(orig_shape)


def _fq_act_shared_exp(x, group_size, shared_exp_num_groups=0):
    """Shared-exponent activation fake-quant: groups along C.

    x shape: [*, C]  →  flatten to [N, C]
    C is split into groups of `group_size`.
    Exponent is shared across consecutive buckets of `shared_exp_num_groups`
    groups (0 = all groups). Per-group max_abs taken over group_size
    per (N, num_groups) -> per-group FP16 mantissa scale.
    Elements quantized symmetrically to INT8 [-127, 127].

    scale shape: [N, num_groups, 1]
    """
    orig_shape = x.shape
    C = orig_shape[-1]
    N = x.numel() // C
    x_2d = x.reshape(N, C)

    if C % group_size != 0:
        pad   = group_size - (C % group_size)
        x_pad = F.pad(x_2d, (0, pad))
        C_pad = C + pad
    else:
        x_pad = x_2d
        C_pad = C

    num_groups = C_pad // group_size
    # [N, num_groups, group_size]
    x_g             = x_pad.reshape(N, num_groups, group_size)
    x_abs_max_group = x_g.abs().amax(dim=2, keepdim=True)  # [N, num_groups, 1]

    x_q = _shared_exp_fake_quant_grouped(
        x_g, x_abs_max_group, shared_exp_num_groups=shared_exp_num_groups, group_dim=1)
    return x_q.reshape(N, C_pad)[:, :C].reshape(orig_shape)


def _fake_quantize_act(x):
    """Fake-quantize activation tensor according to current config (asymmetric).

    Also records per-tensor MAE = |x - x_q|.mean() into _quant_error_buf
    (kept as a GPU tensor, not synced here) so that get_quant_error() can
    compute the frame-level average with a single sync at the end.
    """
    if not _quant_cfg['ia_q']:
        return x
    qmax        = _QMAX[_quant_cfg['ia_bits']]
    granularity = _quant_cfg['ia_granularity']

    if granularity == 'per_tensor':
        x_q = _fq_act_per_tensor(x, qmax)
    elif granularity == 'per_channel':
        x_q = _fq_act_per_channel(x, qmax)
    elif granularity == 'per_group':
        x_q = _fq_act_per_group(
            x,
            qmax,
            _quant_cfg['ia_group_size'],
            scale_format=_quant_cfg['ia_scale_format'],
        )
    elif granularity == 'mx_int8':
        x_q = _fq_act_mx_int(x, _quant_cfg['ia_mx_block_size'], _MX_INT8_MAXVAL)
    elif granularity == 'mx_int6':
        x_q = _fq_act_mx_int(x, _quant_cfg['ia_mx_block_size'], _MX_INT6_MAXVAL)
    elif granularity == 'mx_int4':
        x_q = _fq_act_mx_int(x, _quant_cfg['ia_mx_block_size'], _MX_INT4_MAXVAL)
    elif granularity == 'mx_int_mixed':
        x_q = _fq_act_mx_int_mixed(
            x,
            _quant_cfg['ia_mx_block_size'],
            _quant_cfg['ia_mx_mixed_th_hi'],
            _quant_cfg['ia_mx_mixed_th_lo'],
        )
    elif granularity == 'mx_fp8_e4m3':
        x_q = _fq_act_mx_fp8(x, _quant_cfg['ia_mx_block_size'],
                              _FP8_E4M3_MAXVAL, _FP8_E4M3_MAX_EXP_UB,
                              _FP8_E4M3_MIN_EXP_UB, _FP8_E4M3_MANTISSA)
    elif granularity == 'mx_fp8_e5m2':
        x_q = _fq_act_mx_fp8(x, _quant_cfg['ia_mx_block_size'],
                              _FP8_E5M2_MAXVAL, _FP8_E5M2_MAX_EXP_UB,
                              _FP8_E5M2_MIN_EXP_UB, _FP8_E5M2_MANTISSA)
    elif granularity == 'shared_exp':
        x_q = _fq_act_shared_exp(
            x,
            _quant_cfg['ia_group_size'],
            _quant_cfg['ia_shared_exp_num_groups'],
        )
    else:
        raise ValueError(f"Unknown ia_granularity: {granularity}")

    # MAE tracking disabled: (x - x_q).abs().mean() was appending every
    # Linear call and accumulating unused GPU scalars in long agent runs.
    return x_q


# -------------------------------------------------------------------
# Weight fake-quantization
# -------------------------------------------------------------------
# Transformer Linear weight shape: [Cout, Cin]  (2D, no spatial dims).
# Groups and blocks are applied along Cin (dim=1).

def _fq_wt_per_tensor(w, qmax):
    """Per-tensor asymmetric: single scale/zero over entire weight tensor."""
    w_min = w.min()
    w_max = w.max()
    return _asym_fake_quant(w, w_min, w_max, qmax)


def _fq_wt_per_channel(w, qmax):
    """Per-output-row asymmetric: one scale per Cout row, reduce over Cin.

    w shape: [Cout, Cin]
    scale / zero shape: [Cout, 1]
    """
    w_min = w.amin(dim=1, keepdim=True)
    w_max = w.amax(dim=1, keepdim=True)
    return _asym_fake_quant(w, w_min, w_max, qmax)


def _fq_wt_per_group(w, qmax, group_size, scale_format='fp32'):
    """Per-output-row with groups along Cin (asymmetric).

    w shape: [Cout, Cin]
    Cin is split into groups of `group_size`.
    min/max taken over group_size per (Cout, num_groups).
    scale / zero shape: [Cout, num_groups, 1]
    """
    Cout, Cin = w.shape
    if Cin % group_size != 0:
        pad     = group_size - (Cin % group_size)
        w_pad   = F.pad(w, (0, pad))
        Cin_pad = Cin + pad
    else:
        w_pad   = w
        Cin_pad = Cin

    num_groups = Cin_pad // group_size
    # [Cout, num_groups, group_size]
    w_g   = w_pad.reshape(Cout, num_groups, group_size)
    w_min = w_g.amin(dim=2, keepdim=True)  # [Cout, num_groups, 1]
    w_max = w_g.amax(dim=2, keepdim=True)
    w_q   = _asym_fake_quant(w_g, w_min, w_max, qmax, scale_format=scale_format)
    return w_q.reshape(Cout, Cin_pad)[:, :Cin]


def _fq_wt_mx_int(w, block_size, maxval):
    """MX INT weight fake-quant: blocks along Cin, symmetric power-of-2 scale.

    Supports INT8 / INT6 / INT4 via the `maxval` argument.

    w shape: [Cout, Cin]
    Cin is split into blocks of `block_size`.
    max_abs taken over block_size per (Cout, num_blocks).
    scale shape: [Cout, num_blocks, 1]
    """
    Cout, Cin = w.shape
    if Cin % block_size != 0:
        pad     = block_size - (Cin % block_size)
        w_pad   = F.pad(w, (0, pad))
        Cin_pad = Cin + pad
    else:
        w_pad   = w
        Cin_pad = Cin

    num_blocks = Cin_pad // block_size
    # [Cout, num_blocks, block_size]
    w_g       = w_pad.reshape(Cout, num_blocks, block_size)
    w_abs_max = w_g.abs().amax(dim=2, keepdim=True)  # [Cout, num_blocks, 1]
    w_q       = _mx_int_fake_quant_block(w_g, w_abs_max, maxval)
    return w_q.reshape(Cout, Cin_pad)[:, :Cin]


def _fq_wt_mx_int8(w, block_size):
    """MX INT8 weight fake-quant wrapper (calls _fq_wt_mx_int with maxval=127)."""
    return _fq_wt_mx_int(w, block_size, _MX_INT8_MAXVAL)


def _fq_wt_mx_int_mixed(w, block_size, th_hi, th_lo):
    """MX INT mixed-precision weight fake-quant: blocks along Cin.

    Each block is assigned INT8 / INT6 / INT4 from its max-abs relative to the
    per-output-row (per-Cout) reference max.

    w shape: [Cout, Cin]
    ref_max is the row max over all blocks -> shape [Cout, 1, 1].
    """
    Cout, Cin = w.shape
    if Cin % block_size != 0:
        pad     = block_size - (Cin % block_size)
        w_pad   = F.pad(w, (0, pad))
        Cin_pad = Cin + pad
    else:
        w_pad   = w
        Cin_pad = Cin

    num_blocks = Cin_pad // block_size
    # [Cout, num_blocks, block_size]
    w_g       = w_pad.reshape(Cout, num_blocks, block_size)
    w_abs_max = w_g.abs().amax(dim=2, keepdim=True)      # [Cout, num_blocks, 1]
    ref_max   = w_abs_max.amax(dim=1, keepdim=True)       # [Cout, 1, 1] per-row reference
    w_q       = _mx_int_mixed_fake_quant_block(w_g, w_abs_max, ref_max, th_hi, th_lo, tag='wt')
    return w_q.reshape(Cout, Cin_pad)[:, :Cin]


def _fq_wt_mx_fp8(w, block_size, fp8_maxval, max_exp_ub, min_exp_ub, mantissa_bits):
    """MX FP8 weight fake-quant: blocks along Cin, E8M0 shared scale.

    Identical grouping strategy to _fq_wt_mx_int8; only the element
    quantizer differs (FP8 instead of INT8).

    w shape: [Cout, Cin]
    scale shape: [Cout, num_blocks, 1]
    """
    Cout, Cin = w.shape
    if Cin % block_size != 0:
        pad     = block_size - (Cin % block_size)
        w_pad   = F.pad(w, (0, pad))
        Cin_pad = Cin + pad
    else:
        w_pad   = w
        Cin_pad = Cin

    num_blocks = Cin_pad // block_size
    w_g       = w_pad.reshape(Cout, num_blocks, block_size)
    w_abs_max = w_g.abs().amax(dim=2, keepdim=True)
    w_q       = _mx_fp8_fake_quant_block(w_g, w_abs_max,
                                          fp8_maxval, max_exp_ub, min_exp_ub, mantissa_bits)
    return w_q.reshape(Cout, Cin_pad)[:, :Cin]


def _fq_wt_shared_exp(w, group_size, shared_exp_num_groups=0):
    """Shared-exponent weight fake-quant: groups along Cin.

    w shape: [Cout, Cin]
    Cin is split into groups of `group_size`.
    Exponent is shared across consecutive buckets of `shared_exp_num_groups`
    groups (0 = all groups). Per-group max_abs taken over group_size
    per (Cout, num_groups) -> per-group FP16 mantissa scale.
    Elements quantized symmetrically to INT8 [-127, 127].

    scale shape: [Cout, num_groups, 1]
    """
    Cout, Cin = w.shape
    if Cin % group_size != 0:
        pad     = group_size - (Cin % group_size)
        w_pad   = F.pad(w, (0, pad))
        Cin_pad = Cin + pad
    else:
        w_pad   = w
        Cin_pad = Cin

    num_groups = Cin_pad // group_size
    # [Cout, num_groups, group_size]
    w_g             = w_pad.reshape(Cout, num_groups, group_size)
    w_abs_max_group = w_g.abs().amax(dim=2, keepdim=True)  # [Cout, num_groups, 1]

    w_q = _shared_exp_fake_quant_grouped(
        w_g, w_abs_max_group, shared_exp_num_groups=shared_exp_num_groups, group_dim=1)
    return w_q.reshape(Cout, Cin_pad)[:, :Cin]


def _fake_quantize_wt(w):
    """Fake-quantize weight tensor according to current config (asymmetric)."""
    if not _quant_cfg['w_q']:
        return w
    qmax        = _QMAX[_quant_cfg['w_bits']]
    granularity = _quant_cfg['w_granularity']

    if granularity == 'per_tensor':
        return _fq_wt_per_tensor(w, qmax)
    if granularity == 'per_channel':
        return _fq_wt_per_channel(w, qmax)
    if granularity == 'per_group':
        return _fq_wt_per_group(
            w,
            qmax,
            _quant_cfg['w_group_size'],
            scale_format=_quant_cfg['w_scale_format'],
        )
    if granularity == 'mx_int8':
        #print("####################### MX INT8 quantization is applied! #######################")
        return _fq_wt_mx_int(w, _quant_cfg['w_mx_block_size'], _MX_INT8_MAXVAL)
    if granularity == 'mx_int6':
        #print("####################### MX INT6 quantization is applied! #######################")
        return _fq_wt_mx_int(w, _quant_cfg['w_mx_block_size'], _MX_INT6_MAXVAL)
    if granularity == 'mx_int4':
        return _fq_wt_mx_int(w, _quant_cfg['w_mx_block_size'], _MX_INT4_MAXVAL)
    if granularity == 'mx_int_mixed':
        #print("####################### MX INT MIXED quantization is applied! #######################")
        return _fq_wt_mx_int_mixed(
            w,
            _quant_cfg['w_mx_block_size'],
            _quant_cfg['w_mx_mixed_th_hi'],
            _quant_cfg['w_mx_mixed_th_lo'],
        )
    if granularity == 'mx_fp8_e4m3':
        return _fq_wt_mx_fp8(w, _quant_cfg['w_mx_block_size'],
                              _FP8_E4M3_MAXVAL, _FP8_E4M3_MAX_EXP_UB,
                              _FP8_E4M3_MIN_EXP_UB, _FP8_E4M3_MANTISSA)
    if granularity == 'mx_fp8_e5m2':
        return _fq_wt_mx_fp8(w, _quant_cfg['w_mx_block_size'],
                              _FP8_E5M2_MAXVAL, _FP8_E5M2_MAX_EXP_UB,
                              _FP8_E5M2_MIN_EXP_UB, _FP8_E5M2_MANTISSA)
    if granularity == 'shared_exp':
        return _fq_wt_shared_exp(
            w,
            _quant_cfg['w_group_size'],
            _quant_cfg['w_shared_exp_num_groups'],
        )
    raise ValueError(f"Unknown w_granularity: {granularity}")


# -------------------------------------------------------------------
# Quantized Linear helper
# -------------------------------------------------------------------

# Weight quantization cache: maps linear module id -> (weight data_ptr, quantized weight)
_wt_cache: dict = {}


def clear_wt_cache():
    """Clear the weight quantization cache. Call when quant config changes."""
    _wt_cache.clear()


def _get_cached_wt(linear):
    """Return fake-quantized weight, using cache to avoid redundant computation.

    Cache key is (module id, weight data_ptr) so the cache is automatically
    invalidated if the weight tensor is replaced or the module is re-used with
    a different weight.
    """
    key = (id(linear), linear.weight.data_ptr())
    if key not in _wt_cache:
        _wt_cache[key] = _fake_quantize_wt(linear.weight)
    return _wt_cache[key]


def prewarm_wt_cache(model):
    """Precompute fake-quantized weights before serving the first request.

    All Linear modules in Qwen3-VL use `_qlinear` except `lm_head`, so the
    output head is skipped to avoid caching a weight that bypasses this helper.
    Returns the number of newly cached Linear modules. This is a no-op when
    weight quantization is disabled.
    """
    if not _quant_cfg['w_q']:
        return 0

    cached = 0
    with torch.inference_mode():
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear) or name.endswith('lm_head'):
                continue
            key = (id(module), module.weight.data_ptr())
            if key not in _wt_cache:
                _get_cached_wt(module)
                cached += 1
    return cached


def _prepare_qlinear_input(x):
    """Fake-quantize an activation once for shared Linear inputs.

    Use when several Linears consume the same activation (q/k/v or gate/up)
    so `_fake_quantize_act` is not repeated for identical tensors.
    Returns `x` unchanged when activation quantization is disabled.
    """
    if _quant_cfg['ia_q']:
        return _fake_quantize_act(x)
    return x


def _qlinear(linear, x, *, input_quantized=False):
    """nn.Linear with optional fake activation (ia_q) and weight (w_q) quantization.

    x shape  : [*, Cin]   (any number of leading dims; Cin = linear.in_features)
    w shape  : [Cout, Cin]

    Args:
        input_quantized: if True, `x` was already prepared by
            `_prepare_qlinear_input` (or ia_q is off). Skips activation
            fake-quant so shared inputs are quantized only once.
    """
    ia_q = _quant_cfg['ia_q']
    w_q  = _quant_cfg['w_q']

    if not ia_q and not w_q:
        return linear(x)

    x_in = x if (input_quantized or not ia_q) else _fake_quantize_act(x)

    if not w_q:
        return linear(x_in)

    w = _get_cached_wt(linear)
    return F.linear(x_in, w, linear.bias)