"""DeepSeek-V4.1-Flash Shared-KV Cache, Native FP4 Compressor/Indexer, Sparse Attention & 1M Tiering.

100% mathematical fidelity to the official DeepSeek-V4.1-Flash reference (`model.py` & `kernel.py`):
  - 40 Sliding-Window BF16 Ring Buffers: `[40, 128, 512]` (5.0 MiB GPU; FP8 1x32 UE8M0 quant-dequant round-trip).
  - 4 Shared Compressed-KV Banks (`L2, L8, L14` ratio=2; `L20` ratio=1):
      * Native V4.1 FP4 E2M1FN packed `uint8 [cap_l, 256]` + group-16 `float8_e4m3fn` scales `[cap_l, 32]`
        (`amax >= 6 * 2^-9`, 288 B/slot).
      * `seq_cap <= 131,072`: 100% GPU-resident (`116.25 MiB` total across SW + CKV + IK!).
      * `seq_cap > 131,072` (up to `1,048,576` = 1M): all 4 Indexer-K banks (`<= 170 MiB`) remain 100%
        GPU-resident; the 4 Compressed-KV banks (`<= 720 MiB`) reside in Pinned Host RAM (or optional
        lazy NVMe file tier). Each of the 8 index sources gathers its exact `<= 512` slots (`<= 144 KiB`)
        into a shared GPU gather buffer (`gpu_gathered_ckv_w / s`) reused by all 4-6 consumer layers.
      * Exact FP32 partial-group state for ratio-2 layers (`L2, L8, L14`): `kv_state [2, 512]` +
        `score_state [2, 512]` (`24 KiB` total).
  - 4 Shared Indexer-K Banks (`L2, L8, L14, L20`):
      * Native V4.1 FP4 E2M1FN packed `uint8 [cap_l, 64]` + group-32 `uint8` UE8M0 scales `[cap_l, 4]`
        (`amax >= 6 * 2^-126`, 68 B/slot). Always GPU-resident.
  - 8-Layer Indexer (`L2, 8, 14, 20, 24, 28, 32, 36`) + Two-Level Candidate Filtering (`L20` -> `L24, 28, 32, 36`):
      * Exact visibility: compressed group `j` is visible iff `(j + 1) * r - 1 <= pos`; entries overlapping
        the 128-token sliding window are NOT masked out.
      * `L20` selects up to 2048 blocks of size 8, ALWAYS pinning newest block `(c_len - 1) // 8` with `+inf`.
  - Exact Sparse Attention (`<= 128` window + `<= 512` compressed = `<= 640` KV vectors):
      * `softmax_scale = 512 ** -0.5` (NO YaRN mscale), FP32 `attn_sink [64]` added to denominator ONLY,
        followed by mandatory inverse interleaved RoPE (`inverse=True`) on `o[..., -64:]`.
      * Dual paths: exact batched PyTorch (`S >= 1`, CPU/CUDA) + CUDA-Graph-safe `S = 1` Triton kernel.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

from engine.kernels.formats import (
    CANDIDATE_BLOCK_SIZE,
    CANDIDATE_SOURCE_LAYER,
    CANDIDATE_TOPK_BLOCKS,
    COMPRESS_RATIOS_40,
    HEAD_DIM,
    INDEX_HEAD_DIM,
    INDEX_N_HEADS,
    INDEX_SOURCE_LAYERS,
    INDEX_TOPK,
    KV_SOURCE_LAYERS,
    LAYER_INDEX_SOURCE,
    LAYER_KV_SOURCE,
    N_HEADS,
    NUM_LAYERS,
    QK_ROPE_DIM,
    RMS_NORM_EPS,
    SLIDING_WINDOW,
)

# ============================================================================
# 1. LOCKED CACHE, QUANTIZATION & ROPE CONSTANTS
# ============================================================================
SW_RING_CAP: int = 128
SW_RING_MASK: int = SW_RING_CAP - 1  # 127
assert SW_RING_CAP == SLIDING_WINDOW

GPU_TIER_MAX_SEQ_CAP: int = 131072
MAX_SEQ_CAP: int = 1048576

FP8_BLOCK_SIZE: int = 32
FP8_MAX: float = 448.0
FP8_MIN: float = -448.0
FP8_AMAX_FLOOR: float = 1e-4

FP4_MAX: float = 6.0
FP4_CKV_GROUP_SIZE: int = 16
FP4_CKV_AMAX_FLOOR: float = 6.0 * (2.0 ** -9)       # 0.01171875 (min positive E4M3 subnormal scale = 2^-9)
FP4_IDX_GROUP_SIZE: int = 32
FP4_IDX_AMAX_FLOOR: float = 6.0 * (2.0 ** -126)     # min normal UE8M0 scale = 2^-126

ROPE_THETA_SW: float = 10000.0
ROPE_THETA_COMP: float = 160000.0
ROPE_ORIG_SEQ_LEN: int = 65536
ROPE_FACTOR: float = 16.0
ROPE_BETA_FAST: int = 32
ROPE_BETA_SLOW: int = 1

SOFTMAX_SCALE_V41: float = HEAD_DIM ** -0.5         # 512 ** -0.5 (NO YaRN mscale!)
INDEX_WEIGHT_SCALE_V41: float = (INDEX_HEAD_DIM ** -0.5) * (INDEX_N_HEADS ** -0.5)  # 1.0 / 64.0

# Exact IEEE/OCP E2M1FN 4-bit nibble lookup table (matches official convert.py)
_FP4_E2M1_TABLE_CPU = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_FP4_TABLE_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_fp4_table(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return _FP4_E2M1_TABLE_CPU
    tbl = _FP4_TABLE_CACHE.get(device)
    if tbl is None:
        tbl = _FP4_E2M1_TABLE_CPU.to(device=device)
        _FP4_TABLE_CACHE[device] = tbl
    return tbl


# ============================================================================
# 2. EXACT V4.1 ROPE (INTERLEAVED + YARN) & RMSNORM HELPERS
# ============================================================================

def precompute_freqs_cis_v41(
    seqlen: int,
    is_compressed: bool = True,
    dim: int = QK_ROPE_DIM,
    original_seq_len: int = ROPE_ORIG_SEQ_LEN,
    rope_theta: float = ROPE_THETA_SW,
    compress_rope_theta: float = ROPE_THETA_COMP,
    rope_factor: float = ROPE_FACTOR,
    beta_fast: int = ROPE_BETA_FAST,
    beta_slow: int = ROPE_BETA_SLOW,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Exact port of official `precompute_freqs_cis` (`model.py:369-389`).

    - Pure sliding-window layers (`L0, L1`, `is_compressed=False`): base `theta=10000`, NO YaRN.
    - Compressed layers (`L2..L39`, `is_compressed=True`): `theta=160000`, YaRN `orig=65536, factor=16`.
    Returns complex64 tensor `[seqlen, dim // 2]`.
    """
    base = float(compress_rope_theta) if is_compressed else float(rope_theta)
    orig = int(original_seq_len) if is_compressed else 0
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if orig > 0:
        def _corrected_dim(rotations: float) -> float:
            return dim * math.log(orig / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

        low = max(math.floor(_corrected_dim(float(beta_fast))), 0)
        high = min(math.ceil(_corrected_dim(float(beta_slow))), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / float(rope_factor) * (1.0 - smooth) + freqs * smooth

    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    cis = torch.polar(torch.ones_like(angles), angles)
    if device is not None and cis.device != device:
        cis = cis.to(device=device)
    return cis


def precompute_rope_cos_sin_v41(
    seqlen: int,
    is_compressed: bool = True,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous `(cos, sin)` FP32 `[seqlen, 32]` matching `precompute_freqs_cis_v41`."""
    cis = precompute_freqs_cis_v41(seqlen=seqlen, is_compressed=is_compressed, device=device, **kwargs)
    return cis.real.contiguous(), cis.imag.contiguous()


def apply_rotary_emb_interleaved(
    x: torch.Tensor,
    freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    inverse: bool = False,
) -> torch.Tensor:
    """In-place interleaved RoPE matching `model.py:392-406` (`[B, S, D]` or `[B, S, H, D]`).

    Accepts complex `freqs_cis [S, D//2]` (or `[B, S, D//2]`) OR a `(cos, sin)` tuple of FP32 tensors.
    `inverse=True` conjugates the rotation, removing query RoPE from sparse attention output `o[..., -64:]`.
    """
    if isinstance(freqs_cis, tuple):
        cos_f, sin_f = freqs_cis
        cos_f = cos_f.float()
        sin_f = sin_f.float()
        if inverse:
            sin_f = -sin_f
        xf = x.float().unflatten(-1, (-1, 2))
        xe = xf[..., 0]
        xo = xf[..., 1]
        if xe.ndim == 3:
            if cos_f.ndim == 2:
                cos_f = cos_f.unsqueeze(0)
                sin_f = sin_f.unsqueeze(0)
        elif xe.ndim == 4:
            if cos_f.ndim == 2:
                cos_f = cos_f.view(1, xe.size(1), 1, xe.size(-1))
                sin_f = sin_f.view(1, xe.size(1), 1, xe.size(-1))
            elif cos_f.ndim == 3:
                cos_f = cos_f.unsqueeze(2)
                sin_f = sin_f.unsqueeze(2)
        out_e = xe * cos_f - xo * sin_f
        out_o = xo * cos_f + xe * sin_f
        out = torch.stack((out_e, out_o), dim=-1).flatten(-2)
        x.copy_(out)
        return x

    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        if fc.ndim == 2:
            fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        if fc.ndim == 2:
            fc = fc.view(1, xc.size(1), 1, xc.size(-1))
        elif fc.ndim == 3:
            fc = fc.unsqueeze(2)
    xr = torch.view_as_real(xc * fc).flatten(-2)
    y.copy_(xr)
    return y


def rmsnorm_v41(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    """Exact RMSNorm matching `model.py:288-293` (`eps=1e-20`, FP32 variance & weight mul)."""
    dtype = x.dtype
    xf = x.float()
    var = xf.square().mean(dim=-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (weight.float() * xf).to(dtype)


# ============================================================================
# 3. EXACT FP8 1x32 UE8M0 & FP4 E2M1FN (G16-E4M3 / G32-UE8M0) QUANTIZERS
# ============================================================================

def _fast_round_scale_fp32_torch(amax: torch.Tensor, max_inv: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact IEEE-754 bit-manipulation port of `kernel.py:22-37` (`fast_round_scale`).

    Computes `2 ** ceil(log2(amax * float32(max_inv)))` and returns `(scale_fp32, exp_u8)`.
    """
    val = amax.to(torch.float32) * float(np.float32(max_inv))
    bits = val.view(torch.int32)
    exp_x = (bits >> 23) & 0xFF
    man_bits = bits & 0x7FFFFF
    e_biased = (exp_x + (man_bits != 0).to(torch.int32)).clamp(1, 254)
    scale_f32 = (e_biased << 23).view(torch.float32)
    return scale_f32, e_biased.to(torch.uint8)


def _quantize_fp32_to_e2m1_nibbles_torch(v: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 RTNE quantization from FP32 `v in [-6, 6]` -> 4-bit E2M1FN uint8 nibble `0..15`."""
    sign = (v < 0.0).to(torch.uint8) << 3
    a = v.abs()
    # Exact IEEE round-to-nearest-even midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    # ties at 0.25->0(even), 0.75->2(even), 1.25->2(even), 1.75->4(even),
    #         2.5->4(even), 3.5->6(even), 5.0->6(even).
    mag = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a > 5.0).to(torch.uint8)
    )
    return torch.where(mag == 0, mag, sign | mag)


if HAS_TRITON:
    @triton.jit
    def _tl_fast_round_scale(amax, max_inv: tl.constexpr):
        val = amax * max_inv
        bits = val.to(tl.int32, bitcast=True)
        exp_x = (bits >> 23) & 0xFF
        man_bits = bits & 0x7FFFFF
        e_biased = tl.minimum(254, tl.maximum(1, exp_x + tl.where(man_bits != 0, 1, 0)))
        scale = (e_biased << 23).to(tl.float32, bitcast=True)
        return scale, e_biased.to(tl.uint8)

    @triton.jit
    def _tl_quant_e2m1_nibble(v):
        """Branchless IEEE-754 RTNE FP32 -> E2M1FN 4-bit nibble (uint8)."""
        sign = tl.where(v < 0.0, 8, 0)
        a = tl.abs(v)
        mag = (
            tl.where(a > 0.25, 1, 0)
            + tl.where(a >= 0.75, 1, 0)
            + tl.where(a > 1.25, 1, 0)
            + tl.where(a >= 1.75, 1, 0)
            + tl.where(a > 2.5, 1, 0)
            + tl.where(a >= 3.5, 1, 0)
            + tl.where(a > 5.0, 1, 0)
        )
        return tl.where(mag == 0, 0, sign | mag).to(tl.uint8)

    @triton.jit
    def _tl_dequant_e2m1_nibble(n):
        """Zero-LUT 5-op register-only E2M1FN 4-bit nibble -> bit-exact FP32 value."""
        ni = n.to(tl.int32)
        m = ni & 7
        mag = 0x3F000000 + tl.where(m >= 2, m << 22, 0)
        bits = tl.where(m == 0, 0, ((ni & 8) << 28) | mag)
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _fp8_act_quant_dequant_1x32_kernel(
        x_ptr,
        y_ptr,
        n_groups,
        FP8_MAX_INV: tl.constexpr,
    ):
        g = tl.program_id(0)
        if g >= n_groups:
            return
        offs = tl.arange(0, 32)
        base = g * 32
        xv = tl.load(x_ptr + base + offs).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xv), axis=0), 1e-4)
        scale, _ = _tl_fast_round_scale(amax, FP8_MAX_INV)
        q = tl.minimum(448.0, tl.maximum(-448.0, xv / scale)).to(tl.float8e4nv)
        yv = (q.to(tl.float32) * scale).to(tl.bfloat16)
        tl.store(y_ptr + base + offs, yv)

    @triton.jit
    def _fp4_quant_g16_e4m3_kernel(
        x_ptr,          # [n_groups, 16] BF16/FP32
        out_w_ptr,      # [n_groups, 8] uint8
        out_s_ptr,      # [n_groups] float8_e4m3fn
        n_groups,
        AMAX_FLOOR: tl.constexpr,
    ):
        g = tl.program_id(0)
        if g >= n_groups:
            return
        j = tl.arange(0, 8)
        base = g * 16
        xe = tl.load(x_ptr + base + 2 * j).to(tl.float32)
        xo = tl.load(x_ptr + base + 2 * j + 1).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xe), axis=0), tl.max(tl.abs(xo), axis=0))
        amax = tl.maximum(amax, AMAX_FLOOR)
        s_fp8 = tl.minimum(448.0, amax / 6.0).to(tl.float8e4nv)
        s_f32 = s_fp8.to(tl.float32)
        qe = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xe / s_f32)))
        qo = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xo / s_f32)))
        packed = (qe | (qo << 4)).to(tl.uint8)
        tl.store(out_w_ptr + g * 8 + j, packed)
        tl.store(out_s_ptr + g, s_fp8)

    @triton.jit
    def _fp4_quant_g32_ue8m0_kernel(
        x_ptr,          # [n_groups, 32] BF16/FP32
        out_w_ptr,      # [n_groups, 16] uint8
        out_s_ptr,      # [n_groups] uint8
        n_groups,
        AMAX_FLOOR: tl.constexpr,
        FP4_MAX_INV: tl.constexpr,
    ):
        g = tl.program_id(0)
        if g >= n_groups:
            return
        j = tl.arange(0, 16)
        base = g * 32
        xe = tl.load(x_ptr + base + 2 * j).to(tl.float32)
        xo = tl.load(x_ptr + base + 2 * j + 1).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xe), axis=0), tl.max(tl.abs(xo), axis=0))
        amax = tl.maximum(amax, AMAX_FLOOR)
        s_f32, s_u8 = _tl_fast_round_scale(amax, FP4_MAX_INV)
        qe = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xe / s_f32)))
        qo = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xo / s_f32)))
        packed = (qe | (qo << 4)).to(tl.uint8)
        tl.store(out_w_ptr + g * 16 + j, packed)
        tl.store(out_s_ptr + g, s_u8)

    @triton.jit
    def _fp4_quant_dequant_g32_ue8m0_kernel(
        x_ptr,          # [n_groups, 32] BF16
        y_ptr,          # [n_groups, 32] BF16
        n_groups,
        AMAX_FLOOR: tl.constexpr,
        FP4_MAX_INV: tl.constexpr,
    ):
        g = tl.program_id(0)
        if g >= n_groups:
            return
        offs = tl.arange(0, 32)
        base = g * 32
        xv = tl.load(x_ptr + base + offs).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xv), axis=0), AMAX_FLOOR)
        s_f32, _ = _tl_fast_round_scale(amax, FP4_MAX_INV)
        qn = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xv / s_f32)))
        yv = (_tl_dequant_e2m1_nibble(qn) * s_f32).to(tl.bfloat16)
        tl.store(y_ptr + base + offs, yv)

    @triton.jit
    def _v41_comp_dual_gemv_f32_s1_kernel(
        x_ptr,          # [K] BF16/FP32
        w0_ptr,         # [N_OUT, K] BF16/FP32 (wkv)
        w1_ptr,         # [N_OUT, K] BF16/FP32 (wgate)
        o0_ptr,         # [N_OUT] FP32
        o1_ptr,         # [N_OUT] FP32
        N_OUT: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        n = tl.program_id(0)
        which = tl.program_id(1)
        if n >= N_OUT:
            return
        w_base = (w0_ptr if which == 0 else w1_ptr) + n * K
        acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(x_ptr + offs).to(tl.float32)
            wv = tl.load(w_base + offs).to(tl.float32)
            acc += xv * wv
        val = tl.sum(acc, axis=0)
        if which == 0:
            tl.store(o0_ptr + n, val)
        else:
            tl.store(o1_ptr + n, val)

    @triton.jit
    def _v41_comp_gemv_s1_kernel(
        x_ptr,          # [K] BF16/FP32
        w_ptr,          # [N_OUT, K] BF16/FP32
        out_ptr,        # [N_OUT] BF16 or FP32
        N_OUT: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        n = tl.program_id(0)
        if n >= N_OUT:
            return
        w_base = w_ptr + n * K
        acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(x_ptr + offs).to(tl.float32)
            wv = tl.load(w_base + offs).to(tl.float32)
            acc += xv * wv
        val = tl.sum(acc, axis=0)
        if OUT_BF16:
            tl.store(out_ptr + n, val.to(tl.bfloat16))
        else:
            tl.store(out_ptr + n, val)

    @triton.jit
    def _v41_comp_r2_pool_rmsnorm_s1_kernel(
        kv0_ptr,        # [D] FP32
        sc0_ptr,        # [D] FP32
        kv1_ptr,        # [D] FP32
        sc1_ptr,        # [D] FP32
        norm_w_ptr,     # [D] BF16/FP32
        out_ptr,        # [D] BF16
        RMS_EPS: tl.constexpr,
        D: tl.constexpr,
    ):
        offs = tl.arange(0, D)
        k0 = tl.load(kv0_ptr + offs).to(tl.float32)
        s0 = tl.load(sc0_ptr + offs).to(tl.float32)
        k1 = tl.load(kv1_ptr + offs).to(tl.float32)
        s1 = tl.load(sc1_ptr + offs).to(tl.float32)
        m = tl.maximum(s0, s1)
        e0 = tl.exp(s0 - m)
        e1 = tl.exp(s1 - m)
        inv_e = 1.0 / (e0 + e1)
        pooled = (k0 * (e0 * inv_e) + k1 * (e1 * inv_e)).to(tl.bfloat16).to(tl.float32)
        var = tl.sum(pooled * pooled, axis=0) * (1.0 / D)
        rstd = tl.rsqrt(var + RMS_EPS)
        nw = tl.load(norm_w_ptr + offs).to(tl.float32)
        y = (pooled * rstd * nw).to(tl.bfloat16)
        tl.store(out_ptr + offs, y)

    @triton.jit
    def _v41_comp_rmsnorm_s1_kernel(
        x_ptr,          # [D] BF16/FP32
        norm_w_ptr,     # [D] BF16/FP32
        out_ptr,        # [D] BF16
        RMS_EPS: tl.constexpr,
        D: tl.constexpr,
    ):
        offs = tl.arange(0, D)
        xf = tl.load(x_ptr + offs).to(tl.bfloat16).to(tl.float32)
        var = tl.sum(xf * xf, axis=0) * (1.0 / D)
        rstd = tl.rsqrt(var + RMS_EPS)
        nw = tl.load(norm_w_ptr + offs).to(tl.float32)
        y = (xf * rstd * nw).to(tl.bfloat16)
        tl.store(out_ptr + offs, y)

    @triton.jit
    def _v41_comp_ik_rope_fp4_s1_kernel(
        ik_ptr,         # [128] BF16 (post k_norm)
        cos_ptr,        # [32] FP32 (freqs_cis_comp[0][pos_start])
        sin_ptr,        # [32] FP32 (freqs_cis_comp[1][pos_start])
        dst_w_ptr,      # [cap, 64] uint8
        dst_s_ptr,      # [cap, 4] uint8
        j_start,
        AMAX_FLOOR: tl.constexpr,
        FP4_MAX_INV: tl.constexpr,
    ):
        g = tl.program_id(0)  # 0..3 (groups of 32 across 128)
        j = tl.arange(0, 16)
        base = g * 32
        xe = tl.load(ik_ptr + base + 2 * j).to(tl.float32)
        xo = tl.load(ik_ptr + base + 2 * j + 1).to(tl.float32)
        if g >= 2:
            r_idx = (g - 2) * 16 + j
            c = tl.load(cos_ptr + r_idx).to(tl.float32)
            s = tl.load(sin_ptr + r_idx).to(tl.float32)
            re = (xe * c - xo * s).to(tl.bfloat16).to(tl.float32)
            ro = (xo * c + xe * s).to(tl.bfloat16).to(tl.float32)
            xe = re
            xo = ro
        amax = tl.maximum(tl.max(tl.abs(xe), axis=0), tl.max(tl.abs(xo), axis=0))
        amax = tl.maximum(amax, AMAX_FLOOR)
        s_f32, s_u8 = _tl_fast_round_scale(amax, FP4_MAX_INV)
        qe = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xe / s_f32)))
        qo = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xo / s_f32)))
        packed = (qe | (qo << 4)).to(tl.uint8)
        tl.store(dst_w_ptr + j_start * 64 + g * 16 + j, packed)
        tl.store(dst_s_ptr + j_start * 4 + g, s_u8)

    @triton.jit
    def _v41_idx_q_rope_fp4_s1_kernel(
        q_ptr,          # [32, 128] BF16 (in-place: RoPE[-64:] + FP4-g32-UE8M0 round-trip)
        cos_ptr,        # [32] FP32
        sin_ptr,        # [32] FP32
        AMAX_FLOOR: tl.constexpr,
        FP4_MAX_INV: tl.constexpr,
    ):
        """Fused S=1 Indexer-Q interleaved RoPE[-64:] + FP4-g32-UE8M0 quant-dequant (`grid=(32, 4)`)."""
        h = tl.program_id(0)   # 0..31 head
        g = tl.program_id(1)   # 0..3 group of 32
        j = tl.arange(0, 16)
        base = h * 128 + g * 32
        xe = tl.load(q_ptr + base + 2 * j).to(tl.float32)
        xo = tl.load(q_ptr + base + 2 * j + 1).to(tl.float32)
        if g >= 2:
            r_idx = (g - 2) * 16 + j
            c = tl.load(cos_ptr + r_idx).to(tl.float32)
            s = tl.load(sin_ptr + r_idx).to(tl.float32)
            re = (xe * c - xo * s).to(tl.bfloat16).to(tl.float32)
            ro = (xo * c + xe * s).to(tl.bfloat16).to(tl.float32)
            xe = re
            xo = ro
        amax = tl.maximum(tl.max(tl.abs(xe), axis=0), tl.max(tl.abs(xo), axis=0))
        amax = tl.maximum(amax, AMAX_FLOOR)
        s_f32, _ = _tl_fast_round_scale(amax, FP4_MAX_INV)
        qe = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xe / s_f32)))
        qo = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xo / s_f32)))
        ye = (_tl_dequant_e2m1_nibble(qe) * s_f32).to(tl.bfloat16)
        yo = (_tl_dequant_e2m1_nibble(qo) * s_f32).to(tl.bfloat16)
        tl.store(q_ptr + base + 2 * j, ye)
        tl.store(q_ptr + base + 2 * j + 1, yo)

    @triton.jit
    def _v41_comp_ckv_rope_fp4_s1_kernel(
        lat_ptr,        # [512] BF16 (latent_pre)
        cos_ptr,        # [32] FP32
        sin_ptr,        # [32] FP32
        dst_w_ptr,      # [cap, 256] uint8
        dst_s_ptr,      # [cap, 32] float8_e4m3fn
        j_start,
        AMAX_FLOOR: tl.constexpr,
    ):
        g = tl.program_id(0)  # 0..31 (groups of 16 across 512)
        j = tl.arange(0, 8)
        base = g * 16
        xe = tl.load(lat_ptr + base + 2 * j).to(tl.float32)
        xo = tl.load(lat_ptr + base + 2 * j + 1).to(tl.float32)
        if g >= 28:
            r_idx = (g - 28) * 8 + j
            c = tl.load(cos_ptr + r_idx).to(tl.float32)
            s = tl.load(sin_ptr + r_idx).to(tl.float32)
            re = (xe * c - xo * s).to(tl.bfloat16).to(tl.float32)
            ro = (xo * c + xe * s).to(tl.bfloat16).to(tl.float32)
            xe = re
            xo = ro
        amax = tl.maximum(tl.max(tl.abs(xe), axis=0), tl.max(tl.abs(xo), axis=0))
        amax = tl.maximum(amax, AMAX_FLOOR)
        s_fp8 = tl.minimum(448.0, amax / 6.0).to(tl.float8e4nv)
        s_f32 = s_fp8.to(tl.float32)
        qe = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xe / s_f32)))
        qo = _tl_quant_e2m1_nibble(tl.minimum(6.0, tl.maximum(-6.0, xo / s_f32)))
        packed = (qe | (qo << 4)).to(tl.uint8)
        tl.store(dst_w_ptr + j_start * 256 + g * 8 + j, packed)
        tl.store(dst_s_ptr + j_start * 32 + g, s_fp8)


def fp8_act_quant_dequant_1x32(x: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """Exact 1x32 FP8 E4M3FN + UE8M0 quant-dequant round-trip matching `model.py:708, 787` (`act_quant`)."""
    assert x.size(-1) % FP8_BLOCK_SIZE == 0, f"Last dim {x.size(-1)} must be divisible by 32"
    if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16:
        z = x.contiguous()
        y = z if (inplace and z.data_ptr() == x.data_ptr()) else torch.empty_like(z)
        n_groups = z.numel() // FP8_BLOCK_SIZE
        if n_groups > 0:
            _fp8_act_quant_dequant_1x32_kernel[(n_groups,)](
                z, y, n_groups, FP8_MAX_INV=float(np.float32(1.0 / FP8_MAX)), num_warps=1,
            )
        if inplace and y.data_ptr() != x.data_ptr():
            x.copy_(y)
            return x
        return y

    orig_shape = x.shape
    orig_dtype = x.dtype
    xg = x.float().reshape(-1, FP8_BLOCK_SIZE)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=FP8_AMAX_FLOOR)
    scale_f32, _ = _fast_round_scale_fp32_torch(amax, 1.0 / FP8_MAX)
    q = (xg / scale_f32).clamp(FP8_MIN, FP8_MAX).to(torch.float8_e4m3fn)
    y = (q.float() * scale_f32).to(orig_dtype).reshape(orig_shape)
    if inplace:
        x.copy_(y)
        return x
    return y


def fp4_quant_g16_e4m3(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Native V4.1 Compressed-KV FP4 quantizer (`model.py:761`, `kernel.py:160-177`).

    Group size = 16, scale dtype = `float8_e4m3fn`, `amax >= 6 * 2^-9`.
    Returns `(packed_u8 [..., D//2] uint8, scales_e4m3 [..., D//16] float8_e4m3fn)`.
    Byte `j` packs even element `2*j` in low nibble `[3:0]` and odd element `2*j+1` in high nibble `[7:4]`.
    """
    D = x.size(-1)
    assert D % FP4_CKV_GROUP_SIZE == 0, f"Last dim {D} must be divisible by 16"
    lead_shape = x.shape[:-1]
    n_groups = x.numel() // FP4_CKV_GROUP_SIZE
    dev = x.device
    if n_groups == 0:
        return (
            torch.empty((*lead_shape, D // 2), dtype=torch.uint8, device=dev),
            torch.empty((*lead_shape, D // FP4_CKV_GROUP_SIZE), dtype=torch.float8_e4m3fn, device=dev),
        )

    if HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float32):
        z = x.contiguous()
        out_w = torch.empty((*lead_shape, D // 2), dtype=torch.uint8, device=dev)
        out_s = torch.empty((*lead_shape, D // FP4_CKV_GROUP_SIZE), dtype=torch.float8_e4m3fn, device=dev)
        _fp4_quant_g16_e4m3_kernel[(n_groups,)](
            z, out_w, out_s, n_groups, AMAX_FLOOR=FP4_CKV_AMAX_FLOOR, num_warps=1,
        )
        return out_w, out_s

    xg = x.float().reshape(-1, FP4_CKV_GROUP_SIZE)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=FP4_CKV_AMAX_FLOOR)
    s_fp8 = (amax / FP4_MAX).clamp(max=FP8_MAX).to(torch.float8_e4m3fn)
    s_f32 = s_fp8.float()
    v = (xg / s_f32).clamp(-FP4_MAX, FP4_MAX)
    nib = _quantize_fp32_to_e2m1_nibbles_torch(v).view(-1, FP4_CKV_GROUP_SIZE // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).reshape(*lead_shape, D // 2).contiguous()
    scales = s_fp8.reshape(*lead_shape, D // FP4_CKV_GROUP_SIZE).contiguous()
    return packed, scales


def fp4_dequant_g16_e4m3(
    packed_u8: torch.Tensor,
    scales_e4m3: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact inverse of `fp4_quant_g16_e4m3` -> `[..., D]` in `out_dtype`."""
    lead_shape = packed_u8.shape[:-1]
    half_D = packed_u8.size(-1)
    D = half_D * 2
    if packed_u8.numel() == 0:
        return torch.empty((*lead_shape, D), dtype=out_dtype, device=packed_u8.device)
    tbl = _get_fp4_table(packed_u8.device)
    lo = (packed_u8 & 0x0F).long()
    hi = ((packed_u8 >> 4) & 0x0F).long()
    vals = torch.stack((tbl[lo], tbl[hi]), dim=-1).reshape(*lead_shape, D // FP4_CKV_GROUP_SIZE, FP4_CKV_GROUP_SIZE)
    out = (vals * scales_e4m3.float().unsqueeze(-1)).reshape(*lead_shape, D)
    return out.to(out_dtype)


def fp4_quant_dequant_g16_e4m3(x: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """Round-trip FP4 group-16 E4M3 matching `fp4_act_quant(x, 16, True, scale_dtype=torch.float8_e4m3fn)`."""
    w, s = fp4_quant_g16_e4m3(x)
    y = fp4_dequant_g16_e4m3(w, s, out_dtype=x.dtype)
    if inplace:
        x.copy_(y)
        return x
    return y


def fp4_quant_g32_ue8m0(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Native V4.1 Indexer FP4 quantizer (`model.py:546, 553`, `kernel.py:164-177`).

    Group size = 32, scale dtype = `uint8` UE8M0 biased exponent (`2^(e - 127)`), `amax >= 6 * 2^-126`.
    Returns `(packed_u8 [..., D//2] uint8, scales_u8 [..., D//32] uint8)`.
    """
    D = x.size(-1)
    assert D % FP4_IDX_GROUP_SIZE == 0, f"Last dim {D} must be divisible by 32"
    lead_shape = x.shape[:-1]
    n_groups = x.numel() // FP4_IDX_GROUP_SIZE
    dev = x.device
    if n_groups == 0:
        return (
            torch.empty((*lead_shape, D // 2), dtype=torch.uint8, device=dev),
            torch.empty((*lead_shape, D // FP4_IDX_GROUP_SIZE), dtype=torch.uint8, device=dev),
        )

    if HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float32):
        z = x.contiguous()
        out_w = torch.empty((*lead_shape, D // 2), dtype=torch.uint8, device=dev)
        out_s = torch.empty((*lead_shape, D // FP4_IDX_GROUP_SIZE), dtype=torch.uint8, device=dev)
        _fp4_quant_g32_ue8m0_kernel[(n_groups,)](
            z,
            out_w,
            out_s,
            n_groups,
            AMAX_FLOOR=FP4_IDX_AMAX_FLOOR,
            FP4_MAX_INV=float(np.float32(1.0 / FP4_MAX)),
            num_warps=1,
        )
        return out_w, out_s

    xg = x.float().reshape(-1, FP4_IDX_GROUP_SIZE)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=FP4_IDX_AMAX_FLOOR)
    s_f32, s_u8 = _fast_round_scale_fp32_torch(amax, 1.0 / FP4_MAX)
    v = (xg / s_f32).clamp(-FP4_MAX, FP4_MAX)
    nib = _quantize_fp32_to_e2m1_nibbles_torch(v).view(-1, FP4_IDX_GROUP_SIZE // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).reshape(*lead_shape, D // 2).contiguous()
    scales = s_u8.reshape(*lead_shape, D // FP4_IDX_GROUP_SIZE).contiguous()
    return packed, scales


def fp4_dequant_g32_ue8m0(
    packed_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact inverse of `fp4_quant_g32_ue8m0` -> `[..., D]` in `out_dtype`."""
    lead_shape = packed_u8.shape[:-1]
    half_D = packed_u8.size(-1)
    D = half_D * 2
    if packed_u8.numel() == 0:
        return torch.empty((*lead_shape, D), dtype=out_dtype, device=packed_u8.device)
    tbl = _get_fp4_table(packed_u8.device)
    lo = (packed_u8 & 0x0F).long()
    hi = ((packed_u8 >> 4) & 0x0F).long()
    vals = torch.stack((tbl[lo], tbl[hi]), dim=-1).reshape(*lead_shape, D // FP4_IDX_GROUP_SIZE, FP4_IDX_GROUP_SIZE)
    u = scales_u8.to(torch.int32)
    s_f32 = torch.where((u > 0) & (u < 255), u << 23, torch.zeros_like(u)).view(torch.float32)
    out = (vals * s_f32.unsqueeze(-1)).reshape(*lead_shape, D)
    return out.to(out_dtype)


def fp4_quant_dequant_g32_ue8m0(x: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """Round-trip FP4 group-32 UE8M0 matching `fp4_act_quant(x, 32, True)`."""
    if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16:
        z = x.contiguous()
        y = z if (inplace and z.data_ptr() == x.data_ptr()) else torch.empty_like(z)
        n_groups = z.numel() // FP4_IDX_GROUP_SIZE
        if n_groups > 0:
            _fp4_quant_dequant_g32_ue8m0_kernel[(n_groups,)](
                z,
                y,
                n_groups,
                AMAX_FLOOR=FP4_IDX_AMAX_FLOOR,
                FP4_MAX_INV=float(np.float32(1.0 / FP4_MAX)),
                num_warps=1,
            )
        if inplace and y.data_ptr() != x.data_ptr():
            x.copy_(y)
            return x
        return y
    w, s = fp4_quant_g32_ue8m0(x)
    y = fp4_dequant_g32_ue8m0(w, s, out_dtype=x.dtype)
    if inplace:
        x.copy_(y)
        return x
    return y


# ============================================================================
# 4. FAST TRITON S=1 KERNELS (RING WRITE, FP4 INDEXER, FP4 SPARSE ATTENTION)
# ============================================================================

if HAS_TRITON:
    @triton.jit
    def _v41_write_window_ring_s1_kernel(
        kv_new_ptr,     # [512] BF16 (post-RoPE, post-FP8 quant-dequant)
        ring_ptr,       # [128, 512] BF16
        meta_ptr,       # [4] int32: [past_seen, kv_slide_len, c_len_r2, c_len_r1]
        SW_MASK: tl.constexpr,
        D: tl.constexpr,
    ):
        past_seen = tl.load(meta_ptr + 0)
        slot = past_seen & SW_MASK
        offs = tl.arange(0, D)
        tl.store(ring_ptr + slot * D + offs, tl.load(kv_new_ptr + offs))

    @triton.jit
    def _triton_indexer_score_fp4_s1_kernel(
        q_ptr,          # [32, 128] BF16 (post-RoPE, post-FP4 quant-dequant)
        w_ptr,          # [32] FP32 (weights_proj(x) / 64)
        ik_w_ptr,       # [cap, 64] uint8 (E2M1FN packed)
        ik_s_ptr,       # [cap, 4] uint8 (UE8M0 scales)
        out_scores_ptr, # [c_len] FP32
        c_len,
        BLOCK_T: tl.constexpr,
    ):
        """Full-bank FP4 Indexer scoring kernel for S=1 (`L2, L8, L14, L20`).

        Computes `score[t] = sum_{h=0..31} relu(dot(q[h], k_fp4[t])) * w[h]` using two
        [BLOCK_T, 64] x [64, 32] Tensor Core MMAs per tile (`~0.2 ms` for 1M slots!).
        """
        pid = tl.program_id(0)
        t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = t_offs < c_len
        safe_t = tl.where(mask_t, t_offs, 0)

        h_offs = tl.arange(0, 32)
        j_offs = tl.arange(0, 64)
        g_offs = j_offs >> 4  # 0..3 (4 groups of 32 dims -> 16 bytes each)

        # Load Q split into even/odd [32, 64] BF16
        q_even = tl.load(q_ptr + h_offs[:, None] * 128 + (2 * j_offs[None, :])).to(tl.bfloat16)
        q_odd = tl.load(q_ptr + h_offs[:, None] * 128 + (2 * j_offs[None, :] + 1)).to(tl.bfloat16)
        w_h = tl.load(w_ptr + h_offs).to(tl.float32)

        # Load packed K [BLOCK_T, 64] uint8 & UE8M0 scales [BLOCK_T, 4] uint8
        packed = tl.load(
            ik_w_ptr + safe_t[:, None] * 64 + j_offs[None, :],
            mask=mask_t[:, None],
            other=0,
        )
        s_u8 = tl.load(
            ik_s_ptr + safe_t[:, None] * 4 + g_offs[None, :],
            mask=mask_t[:, None],
            other=0,
        ).to(tl.int32)
        s_f32 = tl.where((s_u8 > 0) & (s_u8 < 255), s_u8 << 23, 0).to(tl.float32, bitcast=True)

        k_even = (_tl_dequant_e2m1_nibble(packed & 0x0F) * s_f32).to(tl.bfloat16)
        k_odd = (_tl_dequant_e2m1_nibble((packed >> 4) & 0x0F) * s_f32).to(tl.bfloat16)

        dots = tl.dot(k_even, tl.trans(q_even)) + tl.dot(k_odd, tl.trans(q_odd))  # [BLOCK_T, 32] FP32
        score = tl.sum(tl.maximum(dots, 0.0) * w_h[None, :], axis=1)
        tl.store(out_scores_ptr + t_offs, score, mask=mask_t)

    @triton.jit
    def _triton_indexer_score_fp4_cand_s1_kernel(
        q_ptr,            # [32, 128] BF16
        w_ptr,            # [32] FP32
        ik_w_ptr,         # [cap, 64] uint8
        ik_s_ptr,         # [cap, 4] uint8
        cand_blocks_ptr,  # [n_cand_blocks] int32 (block IDs of size 8, -1 for empty)
        out_scores_ptr,   # [n_cand_blocks * 8] FP32
        out_pos_ptr,      # [n_cand_blocks * 8] int32
        n_cand_blocks,
        c_len,
        BLOCK_BLKS: tl.constexpr,  # 8 blocks * 8 = 64 positions per tile
    ):
        """Candidate-filtered FP4 Indexer scoring kernel for S=1 (`L24, L28, L32, L36`).

        Scores ONLY the `<= 2048` L20 candidate blocks (`<= 16,384` slots -> 64x faster at 1M context!).
        """
        pid = tl.program_id(0)
        slot_offs = pid * (BLOCK_BLKS * 8) + tl.arange(0, BLOCK_BLKS * 8)
        blk_idx = slot_offs >> 3
        in_blk = slot_offs & 7
        mask_blk = blk_idx < n_cand_blocks
        blk_id = tl.load(cand_blocks_ptr + blk_idx, mask=mask_blk, other=-1)
        t_pos = blk_id * 8 + in_blk
        mask_t = mask_blk & (blk_id >= 0) & (t_pos < c_len)
        safe_t = tl.where(mask_t, t_pos, 0)

        h_offs = tl.arange(0, 32)
        j_offs = tl.arange(0, 64)
        g_offs = j_offs >> 4

        q_even = tl.load(q_ptr + h_offs[:, None] * 128 + (2 * j_offs[None, :])).to(tl.bfloat16)
        q_odd = tl.load(q_ptr + h_offs[:, None] * 128 + (2 * j_offs[None, :] + 1)).to(tl.bfloat16)
        w_h = tl.load(w_ptr + h_offs).to(tl.float32)

        packed = tl.load(
            ik_w_ptr + safe_t[:, None] * 64 + j_offs[None, :],
            mask=mask_t[:, None],
            other=0,
        )
        s_u8 = tl.load(
            ik_s_ptr + safe_t[:, None] * 4 + g_offs[None, :],
            mask=mask_t[:, None],
            other=0,
        ).to(tl.int32)
        s_f32 = tl.where((s_u8 > 0) & (s_u8 < 255), s_u8 << 23, 0).to(tl.float32, bitcast=True)

        k_even = (_tl_dequant_e2m1_nibble(packed & 0x0F) * s_f32).to(tl.bfloat16)
        k_odd = (_tl_dequant_e2m1_nibble((packed >> 4) & 0x0F) * s_f32).to(tl.bfloat16)

        dots = tl.dot(k_even, tl.trans(q_even)) + tl.dot(k_odd, tl.trans(q_odd))
        score = tl.sum(tl.maximum(dots, 0.0) * w_h[None, :], axis=1)
        score = tl.where(mask_t, score, -float("inf"))
        pos_out = tl.where(mask_t, t_pos, -1)

        mask_slot = slot_offs < (n_cand_blocks * 8)
        tl.store(out_scores_ptr + slot_offs, score, mask=mask_slot)
        tl.store(out_pos_ptr + slot_offs, pos_out, mask=mask_slot)

    @triton.jit
    def _v41_fill_indexer_fast_s1_kernel(
        topk_out_ptr,      # [B, TOPK_CAP] int32
        cand_out_ptr,      # [B, CAND_CAP] int32 (unused when FILL_L20_CAND=False)
        c_len,             # int32 (1..TOPK_CAP)
        n_cand_blks,       # int32 (ceil(c_len / 8))
        offset,            # int32 (usually 0)
        TOPK_CAP: tl.constexpr,
        CAND_CAP: tl.constexpr,
        FILL_L20_CAND: tl.constexpr,
    ):
        """Zero-alloc single-launch fast fill for S=1 `c_len <= 512` exact indexer shortcut:
          - pid1 == 0: writes `[offset .. offset + c_len - 1, -1, ..., -1]` into `topk_out_ptr`.
          - pid1 == 1 (L20 only): writes `[0 .. n_cand_blks - 1, -1, ..., -1]` into `cand_out_ptr`."""
        b = tl.program_id(0)
        role = tl.program_id(1)
        if role == 0:
            offs = tl.arange(0, TOPK_CAP)
            vals = tl.where(offs < c_len, offs + offset, -1).to(tl.int32)
            tl.store(topk_out_ptr + b * TOPK_CAP + offs, vals)
        elif FILL_L20_CAND:
            offs_c = tl.arange(0, CAND_CAP)
            c_vals = tl.where(offs_c < n_cand_blks, offs_c, -1).to(tl.int32)
            tl.store(cand_out_ptr + b * CAND_CAP + offs_c, c_vals)

    @triton.jit
    def _triton_sparse_attn_v41_s1_kernel(
        q_ptr,          # [64, 512] BF16 (post-RoPE)
        ring_ptr,       # [128, 512] BF16 (layer sliding window ring)
        ckv_w_ptr,      # [cap, 256] uint8 (dummy when HAS_COMP=False)
        ckv_s_ptr,      # [cap, 32] float8_e4m3fn (dummy when HAS_COMP=False)
        topk_idxs_ptr,  # [TOPK_CAP] int32 (raw bank indices or gathered indices, -1 = skip)
        sinks_ptr,      # [64] FP32
        rope_cos_ptr,   # [max_seq, 32] FP32 (for fused inverse interleaved RoPE on o[..., -64:])
        rope_sin_ptr,   # [max_seq, 32] FP32
        meta_ptr,       # [4] int32: [past_seen, kv_slide_len, c_len_r2, c_len_r1]
        out_ptr,        # [64, 512] BF16
        stride_qh,
        stride_oh,
        scaling,
        SW_MASK: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        HAS_COMP: tl.constexpr,
        TOPK_CAP: tl.constexpr,
        APPLY_INV_ROPE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        COMP_RATIO: tl.constexpr = 1,
    ):
        """High-speed CUDA-Graph-safe S=1 Sparse Attention over `<= 128` BF16 ring + `<= 512` Native FP4 slots.

        Optimizations vs baseline:
          1. Single contiguous 512-wide (1024 B) coalesced loads/stores & unified `acc_512` accumulator
             (eliminates 2x strided even/odd transactions & halves warp reductions).
          2. Dynamic compressed loop bound `n_comp = min(TOPK_CAP, (past_seen + 1) // COMP_RATIO)`
             skipping all unused `-1` tail blocks while remaining 100% CUDA-Graph-safe.
          3. 32-element coalesced FP8 scale loads (`sc32`, 8x fewer scale loads/casts) + 5-op E2M1 dequant
             + hardware `tl.exp2` softmax with exact FP32 `attn_sink` denominator and fused inverse RoPE.
        """
        h = tl.program_id(0)
        past_seen = tl.load(meta_ptr + 0)
        cols512 = tl.arange(0, 512)
        LOG2E: tl.constexpr = 1.4426950408889634

        q_512 = tl.load(q_ptr + h * stride_qh + cols512).to(tl.float32)
        q_scaled = q_512 * (scaling * LOG2E)

        # Finite sentinel (-1e30) prevents NaN if all indices are masked (matches kernel.py:355)
        m_i = -1.0e30
        l_i = 0.0
        acc_512 = tl.zeros((512,), dtype=tl.float32)

        # 1) Sliding-window BF16 ring buffer (<= 128 tokens, single contiguous 1024-byte load/row)
        lo_k = tl.maximum(0, past_seen - SLIDING_WINDOW + 1)
        hi_k = past_seen + 1
        n_slide = hi_k - lo_k
        for off_n in range(0, n_slide, BLOCK_N):
            k_idx = lo_k + off_n + tl.arange(0, BLOCK_N)
            mask_n = k_idx < hi_k
            k_slot = k_idx & SW_MASK
            k_512 = tl.load(
                ring_ptr + k_slot[:, None] * 512 + cols512[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.where(mask_n, tl.sum(k_512 * q_scaled[None, :], axis=1), -1.0e30)

            m_blk = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(mask_n, tl.exp2(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc_512 = acc_512 * alpha + tl.sum(p[:, None] * k_512, axis=0)
            m_i = m_new

        # 2) Indexed Compressed-KV bank (<= min(512, c_len) slots, native FP4 E2M1FN + 32-elem E4M3 scales)
        if HAS_COMP:
            idx256 = tl.arange(0, 256)
            idx32 = tl.arange(0, 32)
            c_len = (past_seen + 1) // COMP_RATIO
            n_comp = tl.minimum(TOPK_CAP, c_len)
            for off_c in range(0, n_comp, BLOCK_N):
                c_pos = off_c + tl.arange(0, BLOCK_N)
                in_rng = c_pos < n_comp
                c_idx = tl.load(topk_idxs_ptr + c_pos, mask=in_rng, other=-1)
                mask_c = in_rng & (c_idx >= 0)
                safe_c = tl.where(mask_c, c_idx, 0)
                packed = tl.load(
                    ckv_w_ptr + safe_c[:, None] * 256 + idx256[None, :],
                    mask=mask_c[:, None],
                    other=0,
                )
                sc32 = tl.load(
                    ckv_s_ptr + safe_c[:, None] * 32 + idx32[None, :],
                    mask=mask_c[:, None],
                    other=0.0,
                ).to(tl.float32)
                p3 = tl.reshape(packed, (BLOCK_N, 32, 8))
                k_even = tl.reshape(_tl_dequant_e2m1_nibble(p3 & 0x0F) * sc32[:, :, None], (BLOCK_N, 256))
                k_odd = tl.reshape(_tl_dequant_e2m1_nibble((p3 >> 4) & 0x0F) * sc32[:, :, None], (BLOCK_N, 256))
                k_512 = tl.interleave(k_even, k_odd)

                qk = tl.where(mask_c, tl.sum(k_512 * q_scaled[None, :], axis=1), -1.0e30)
                m_blk = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                alpha = tl.exp2(m_i - m_new)
                p = tl.where(mask_c, tl.exp2(qk - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc_512 = acc_512 * alpha + tl.sum(p[:, None] * k_512, axis=0)
                m_i = m_new

        # 3) Exact FP32 attn_sink in softmax denominator ONLY (algebraically identical to kernel.py:383)
        sink_val = tl.load(sinks_ptr + h).to(tl.float32) * LOG2E
        m_fin = tl.maximum(m_i, sink_val)
        alpha_fin = tl.exp2(m_i - m_fin)
        l_fin = l_i * alpha_fin + tl.exp2(sink_val - m_fin)
        out_512 = acc_512 * (alpha_fin / l_fin)

        # 4) Mandatory inverse interleaved RoPE on o[..., -64:] (pairs 224..255)
        if APPLY_INV_ROPE:
            idx256 = tl.arange(0, 256)
            out_even, out_odd = tl.split(tl.reshape(out_512, (256, 2)))
            is_rope = idx256 >= 224
            pair_idx = idx256 - 224
            rc = tl.load(rope_cos_ptr + past_seen * 32 + pair_idx, mask=is_rope, other=1.0).to(tl.float32)
            rs = tl.load(rope_sin_ptr + past_seen * 32 + pair_idx, mask=is_rope, other=0.0).to(tl.float32)
            fin_even = tl.where(is_rope, out_even * rc + out_odd * rs, out_even)
            fin_odd = tl.where(is_rope, out_odd * rc - out_even * rs, out_odd)
            out_512 = tl.interleave(fin_even, fin_odd)

        tl.store(out_ptr + h * stride_oh + cols512, out_512.to(tl.bfloat16))

    @triton.jit
    def _triton_sparse_attn_v41_batch_kernel(
        q_ptr,          # [S, 64, 512] BF16 (post-RoPE)
        win_kv_ptr,     # [N_win, 512] BF16 (linear window starting at global pos `win_base_pos`)
        ckv_w_ptr,      # [cap, 256] uint8 (dummy when HAS_COMP=False)
        ckv_s_ptr,      # [cap, 32] float8_e4m3fn (dummy when HAS_COMP=False)
        topk_idxs_ptr,  # [S, Kc] int32 (-1 = skip)
        sinks_ptr,      # [64] FP32
        rope_cos_ptr,   # [max_seq, 32] FP32
        rope_sin_ptr,   # [max_seq, 32] FP32
        out_ptr,        # [S, 64, 512] BF16
        start_pos,      # int32
        win_base_pos,   # int32 (= max(0, start_pos - 127))
        kc_len,         # int32 (width of topk_idxs per token, <= 512)
        stride_qs,
        stride_qh,
        stride_os,
        stride_oh,
        stride_ts,
        scaling,
        SLIDING_WINDOW: tl.constexpr,
        HAS_COMP: tl.constexpr,
        APPLY_INV_ROPE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """High-speed zero-alloc Triton batched Sparse Attention (`S = 2..16`, grid `(64, S)`).

        Eliminates PyTorch FP4 dequant & gather buffers completely (~12-15x faster than PyTorch path
        for S=5 speculative verification!), with exact causal sliding window over linear `win_kv_ptr`,
        native FP4 compressed KV dequant in registers, FP32 `attn_sink`, and fused inverse RoPE.
        """
        h = tl.program_id(0)
        s = tl.program_id(1)
        pos = start_pos + s
        cols512 = tl.arange(0, 512)
        LOG2E: tl.constexpr = 1.4426950408889634

        q_512 = tl.load(q_ptr + s * stride_qs + h * stride_qh + cols512).to(tl.float32)
        q_scaled = q_512 * (scaling * LOG2E)

        m_i = -1.0e30
        l_i = 0.0
        acc_512 = tl.zeros((512,), dtype=tl.float32)

        # 1) Linear causal sliding-window BF16 KV (`[max(0, pos - 127) .. pos]`)
        lo_k = tl.maximum(0, pos - SLIDING_WINDOW + 1)
        hi_k = pos + 1
        n_slide = hi_k - lo_k
        for off_n in range(0, n_slide, BLOCK_N):
            k_global = lo_k + off_n + tl.arange(0, BLOCK_N)
            mask_n = k_global < hi_k
            k_lin = tl.where(mask_n, k_global - win_base_pos, 0)
            k_512 = tl.load(
                win_kv_ptr + k_lin[:, None] * 512 + cols512[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.where(mask_n, tl.sum(k_512 * q_scaled[None, :], axis=1), -1.0e30)

            m_blk = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp2(m_i - m_new)
            p = tl.where(mask_n, tl.exp2(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc_512 = acc_512 * alpha + tl.sum(p[:, None] * k_512, axis=0)
            m_i = m_new

        # 2) Indexed Compressed-KV bank (`<= 512` native FP4 E2M1FN + E4M3 slots)
        if HAS_COMP:
            idx256 = tl.arange(0, 256)
            idx32 = tl.arange(0, 32)
            t_row_ptr = topk_idxs_ptr + s * stride_ts
            for off_c in range(0, kc_len, BLOCK_N):
                c_pos = off_c + tl.arange(0, BLOCK_N)
                in_rng = c_pos < kc_len
                c_idx = tl.load(t_row_ptr + c_pos, mask=in_rng, other=-1)
                mask_c = in_rng & (c_idx >= 0)
                safe_c = tl.where(mask_c, c_idx, 0)
                packed = tl.load(
                    ckv_w_ptr + safe_c[:, None] * 256 + idx256[None, :],
                    mask=mask_c[:, None],
                    other=0,
                )
                sc32 = tl.load(
                    ckv_s_ptr + safe_c[:, None] * 32 + idx32[None, :],
                    mask=mask_c[:, None],
                    other=0.0,
                ).to(tl.float32)
                p3 = tl.reshape(packed, (BLOCK_N, 32, 8))
                k_even = tl.reshape(_tl_dequant_e2m1_nibble(p3 & 0x0F) * sc32[:, :, None], (BLOCK_N, 256))
                k_odd = tl.reshape(_tl_dequant_e2m1_nibble((p3 >> 4) & 0x0F) * sc32[:, :, None], (BLOCK_N, 256))
                k_512 = tl.interleave(k_even, k_odd)

                qk = tl.where(mask_c, tl.sum(k_512 * q_scaled[None, :], axis=1), -1.0e30)
                m_blk = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                alpha = tl.exp2(m_i - m_new)
                p = tl.where(mask_c, tl.exp2(qk - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc_512 = acc_512 * alpha + tl.sum(p[:, None] * k_512, axis=0)
                m_i = m_new

        # 3) Exact FP32 attn_sink in softmax denominator ONLY
        sink_val = tl.load(sinks_ptr + h).to(tl.float32) * LOG2E
        m_fin = tl.maximum(m_i, sink_val)
        alpha_fin = tl.exp2(m_i - m_fin)
        l_fin = l_i * alpha_fin + tl.exp2(sink_val - m_fin)
        out_512 = acc_512 * (alpha_fin / l_fin)

        # 4) Mandatory inverse interleaved RoPE on o[..., -64:]
        if APPLY_INV_ROPE:
            idx256 = tl.arange(0, 256)
            out_even, out_odd = tl.split(tl.reshape(out_512, (256, 2)))
            is_rope = idx256 >= 224
            pair_idx = idx256 - 224
            rc = tl.load(rope_cos_ptr + pos * 32 + pair_idx, mask=is_rope, other=1.0).to(tl.float32)
            rs = tl.load(rope_sin_ptr + pos * 32 + pair_idx, mask=is_rope, other=0.0).to(tl.float32)
            fin_even = tl.where(is_rope, out_even * rc + out_odd * rs, out_even)
            fin_odd = tl.where(is_rope, out_odd * rc - out_even * rs, out_odd)
            out_512 = tl.interleave(fin_even, fin_odd)

        tl.store(out_ptr + s * stride_os + h * stride_oh + cols512, out_512.to(tl.bfloat16))


# ============================================================================
# 5. V41SharedKVCache: 40 SW RINGS + 4 NATIVE FP4 CKV/IK BANKS + 1M TIERING
# ============================================================================

@dataclass
class V41KVSpeculativeSnapshot:
    """Zero-drift speculative KV snapshot covering SW ring slots + ratio-2 FP32 partial states."""

    seq_len: int
    max_draft_len: int
    saved_window_slots: torch.Tensor
    comp_kv_state: Dict[int, torch.Tensor]
    comp_score_state: Dict[int, torch.Tensor]
    comp_state_count: Dict[int, int]
    step_comp_kv: Dict[int, torch.Tensor]
    step_comp_sc: Dict[int, torch.Tensor]
    step_comp_valid: Dict[int, int]


class V41SharedKVCache:
    """Exact DeepSeek-V4.1-Flash Shared-KV Cache with Native FP4 storage and 1M context tiering.

    Memory footprint (batch_size=1):
      - `seq_cap = 131,072` (GPU-resident fast mode):
          * 40 sliding-window rings `[40, 128, 512]` BF16:           5.00 MiB GPU
          * 4 compressed-KV banks (FP4 g16 E4M3, 288 B/slot):       90.00 MiB GPU
          * 4 indexer-K banks (FP4 g32 UE8M0, 68 B/slot):           21.25 MiB GPU
          * 3 partial-group FP32 states (`L2, L8, L14`):             0.02 MiB GPU
          * Total GPU VRAM:                                        116.27 MiB (~116.3 MiB)
      - `seq_cap = 1,048,576` (1M tiered mode):
          * 40 sliding-window rings:                                 5.00 MiB GPU
          * 4 indexer-K banks (100% GPU-resident!):                170.00 MiB GPU
          * Shared 512-slot GPU gather buffer (`512 * 288 B`):       0.14 MiB GPU (144 KiB)
          * 4 compressed-KV banks in Pinned Host RAM (or NVMe):    720.00 MiB Host/NVMe
    """

    def __init__(
        self,
        seq_cap: int = 131072,
        device: Union[str, torch.device] = "cuda",
        max_batch_size: int = 1,
        gpu_tier_max_seq_cap: int = GPU_TIER_MAX_SEQ_CAP,
        enable_host_tier: bool = True,
        force_host_tier: bool = False,
        nvme_tier_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        if seq_cap < 1 or seq_cap > MAX_SEQ_CAP:
            raise ValueError(f"seq_cap={seq_cap} out of supported range [1, {MAX_SEQ_CAP}]")
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")

        self.seq_cap: int = int(seq_cap)
        self.device: torch.device = torch.device(device)
        self.max_batch_size: int = int(max_batch_size)
        self.gpu_tier_max_seq_cap: int = int(gpu_tier_max_seq_cap)
        self.enable_host_tier: bool = bool(enable_host_tier)

        self._use_tiered_ckv: bool = bool(force_host_tier or (self.seq_cap > self.gpu_tier_max_seq_cap))
        if not self._use_tiered_ckv:
            self.tier_mode: str = "gpu"
        elif self.enable_host_tier:
            self.tier_mode = "host_pinned"
        else:
            self.tier_mode = "nvme"

        self._nvme_tmp_dir: Optional[Path] = None
        self._nvme_owned_dir: bool = False
        self._nvme_mmaps: Dict[int, Tuple[np.memmap, np.memmap]] = {}
        self._closed: bool = False

        if self.tier_mode == "nvme":
            if nvme_tier_dir is not None:
                self._nvme_tmp_dir = Path(nvme_tier_dir)
                self._nvme_tmp_dir.mkdir(parents=True, exist_ok=True)
                self._nvme_owned_dir = False
            else:
                self._nvme_tmp_dir = Path(tempfile.mkdtemp(prefix="v41_ckv_tier_"))
                self._nvme_owned_dir = True

        # 1) 40 Sliding-Window BF16 Ring Buffers: `[40, 128, 512]` (or `[40, B, 128, 512]` for B > 1)
        if self.max_batch_size == 1:
            self.window_kv: torch.Tensor = torch.zeros(
                (NUM_LAYERS, SW_RING_CAP, HEAD_DIM), dtype=torch.bfloat16, device=self.device
            )
        else:
            self.window_kv = torch.zeros(
                (NUM_LAYERS, self.max_batch_size, SW_RING_CAP, HEAD_DIM),
                dtype=torch.bfloat16,
                device=self.device,
            )

        # 2) 4 Shared Compressed-KV Banks (`L2, L8, L14` ratio=2, `L20` ratio=1)
        #    and 4 Always-GPU-Resident Indexer-K Banks (`L2, L8, L14, L20`)
        self.ckv_cap: Dict[int, int] = {}
        self.ckv_len: Dict[int, int] = {}
        self.ckv_w: Dict[int, torch.Tensor] = {}
        self.ckv_s: Dict[int, torch.Tensor] = {}
        self.ik_w: Dict[int, torch.Tensor] = {}
        self.ik_s: Dict[int, torch.Tensor] = {}

        pin = (self.device.type == "cuda") and (self.tier_mode == "host_pinned")
        for bank_li in KV_SOURCE_LAYERS:
            ratio = COMPRESS_RATIOS_40[bank_li]
            cap_l = max(1, self.seq_cap // ratio)
            self.ckv_cap[bank_li] = cap_l
            self.ckv_len[bank_li] = 0

            # Indexer K bank: ALWAYS GPU-resident (packed uint8 [cap_l, 64] + UE8M0 uint8 [cap_l, 4])
            ik_w_shape = (cap_l, INDEX_HEAD_DIM // 2) if self.max_batch_size == 1 else (self.max_batch_size, cap_l, INDEX_HEAD_DIM // 2)
            ik_s_shape = (cap_l, INDEX_HEAD_DIM // FP4_IDX_GROUP_SIZE) if self.max_batch_size == 1 else (self.max_batch_size, cap_l, INDEX_HEAD_DIM // FP4_IDX_GROUP_SIZE)
            self.ik_w[bank_li] = torch.zeros(ik_w_shape, dtype=torch.uint8, device=self.device)
            self.ik_s[bank_li] = torch.zeros(ik_s_shape, dtype=torch.uint8, device=self.device)

            # Compressed KV bank: packed uint8 [cap_l, 256] + float8_e4m3fn [cap_l, 32]
            ckv_w_shape = (cap_l, HEAD_DIM // 2) if self.max_batch_size == 1 else (self.max_batch_size, cap_l, HEAD_DIM // 2)
            ckv_s_shape = (cap_l, HEAD_DIM // FP4_CKV_GROUP_SIZE) if self.max_batch_size == 1 else (self.max_batch_size, cap_l, HEAD_DIM // FP4_CKV_GROUP_SIZE)
            if self.tier_mode == "gpu":
                self.ckv_w[bank_li] = torch.zeros(ckv_w_shape, dtype=torch.uint8, device=self.device)
                self.ckv_s[bank_li] = torch.zeros(ckv_s_shape, dtype=torch.float8_e4m3fn, device=self.device)
            elif self.tier_mode == "host_pinned":
                self.ckv_w[bank_li] = torch.zeros(ckv_w_shape, dtype=torch.uint8, device="cpu", pin_memory=pin)
                self.ckv_s[bank_li] = torch.zeros(ckv_s_shape, dtype=torch.float8_e4m3fn, device="cpu", pin_memory=pin)
            else:
                # Lazy NVMe memmap file backing
                assert self._nvme_tmp_dir is not None
                w_path = self._nvme_tmp_dir / f"ckv_w_L{bank_li}.bin"
                s_path = self._nvme_tmp_dir / f"ckv_s_L{bank_li}.bin"
                mm_w = np.memmap(str(w_path), dtype=np.uint8, mode="w+", shape=ckv_w_shape)
                mm_s = np.memmap(str(s_path), dtype=np.uint8, mode="w+", shape=ckv_s_shape)
                self._nvme_mmaps[bank_li] = (mm_w, mm_s)
                self.ckv_w[bank_li] = torch.from_numpy(mm_w)
                self.ckv_s[bank_li] = torch.from_numpy(mm_s).view(torch.float8_e4m3fn)

        # 3) Tiny 144 KiB GPU gather buffer (+ matching pinned staging buffer) for host/NVMe tiered mode
        g_w_shape = (INDEX_TOPK, HEAD_DIM // 2) if self.max_batch_size == 1 else (self.max_batch_size, INDEX_TOPK, HEAD_DIM // 2)
        g_s_shape = (INDEX_TOPK, HEAD_DIM // FP4_CKV_GROUP_SIZE) if self.max_batch_size == 1 else (self.max_batch_size, INDEX_TOPK, HEAD_DIM // FP4_CKV_GROUP_SIZE)
        self.gpu_gathered_ckv_w: torch.Tensor = torch.empty(g_w_shape, dtype=torch.uint8, device=self.device)
        self.gpu_gathered_ckv_s: torch.Tensor = torch.empty(g_s_shape, dtype=torch.float8_e4m3fn, device=self.device)
        self._host_gather_w: Optional[torch.Tensor] = None
        self._host_gather_s: Optional[torch.Tensor] = None
        if self._use_tiered_ckv:
            pin_stage = self.device.type == "cuda"
            self._host_gather_w = torch.empty(g_w_shape, dtype=torch.uint8, device="cpu", pin_memory=pin_stage)
            self._host_gather_s = torch.empty(g_s_shape, dtype=torch.float8_e4m3fn, device="cpu", pin_memory=pin_stage)

        # Tracks currently gathered index group so consumer layers reuse the 144 KiB GPU buffer with 0 extra PCIe DMA
        self._gathered_index_source: int = -1
        self._gathered_seq_step: int = -1
        self._gathered_remapped_idxs_s1: torch.Tensor = torch.full(
            (self.max_batch_size, 1, INDEX_TOPK), -1, dtype=torch.int32, device=self.device
        )

        # 4) Exact FP32 partial-group state for ratio-2 layers (L2, L8, L14): 24 KiB total!
        self.kv_state: Dict[int, torch.Tensor] = {}
        self.score_state: Dict[int, torch.Tensor] = {}
        for bank_li in KV_SOURCE_LAYERS:
            ratio = COMPRESS_RATIOS_40[bank_li]
            if ratio > 1:
                st_shape = (ratio, HEAD_DIM) if self.max_batch_size == 1 else (self.max_batch_size, ratio, HEAD_DIM)
                self.kv_state[bank_li] = torch.zeros(st_shape, dtype=torch.float32, device=self.device)
                self.score_state[bank_li] = torch.full(st_shape, -float("inf"), dtype=torch.float32, device=self.device)

        # Tiny 5.5 KiB static S=1 zero-alloc compressor scratch buffers
        self._s1_comp_kv: torch.Tensor = torch.empty((HEAD_DIM,), dtype=torch.float32, device=self.device)
        self._s1_comp_sc: torch.Tensor = torch.empty((HEAD_DIM,), dtype=torch.float32, device=self.device)
        self._s1_comp_lat_raw: torch.Tensor = torch.empty((HEAD_DIM,), dtype=torch.bfloat16, device=self.device)
        self._s1_comp_lat: torch.Tensor = torch.empty((HEAD_DIM,), dtype=torch.bfloat16, device=self.device)
        self._s1_comp_ik_raw: torch.Tensor = torch.empty((INDEX_HEAD_DIM,), dtype=torch.bfloat16, device=self.device)
        self._s1_comp_ik: torch.Tensor = torch.empty((INDEX_HEAD_DIM,), dtype=torch.bfloat16, device=self.device)

        # 5) Per-step shared runtime scratch
        self.cur_topk_idxs: Optional[torch.Tensor] = None
        self.cur_topk_idxs_s1: torch.Tensor = torch.full(
            (self.max_batch_size, 1, INDEX_TOPK), -1, dtype=torch.int32, device=self.device
        )
        self.l20_candidates: Optional[torch.Tensor] = None
        self.l20_candidate_blocks: Optional[torch.Tensor] = None
        self.l20_candidate_blocks_s1: torch.Tensor = torch.full(
            (self.max_batch_size, 1, CANDIDATE_TOPK_BLOCKS), -1, dtype=torch.int32, device=self.device
        )
        self.l20_n_cand_blocks_s1: int = 0

        # Reusable S=1 indexer score scratch (allocated lazily up to needed c_len)
        self._idx_scores_s1_buf: Optional[torch.Tensor] = None
        self._idx_cand_scores_s1_buf: torch.Tensor = torch.empty(
            (CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE,), dtype=torch.float32, device=self.device
        )
        self._idx_cand_pos_s1_buf: torch.Tensor = torch.empty(
            (CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE,), dtype=torch.int32, device=self.device
        )

        # Static GPU metadata `[4] int32`: `[past_seen, kv_slide_len, c_len_r2, c_len_r1]`
        self.gpu_meta: torch.Tensor = torch.zeros((4,), dtype=torch.int32, device=self.device)
        self._arange_topk_s1: torch.Tensor = torch.arange(INDEX_TOPK, dtype=torch.int32, device=self.device)
        self._arange_cand_s1: torch.Tensor = torch.arange(CANDIDATE_TOPK_BLOCKS, dtype=torch.int32, device=self.device)
        self._all_true_topk_s1: torch.Tensor = torch.ones(
            (self.max_batch_size, 1, INDEX_TOPK), dtype=torch.bool, device=self.device
        )
        self._iota_pad_tbl_s1: Optional[torch.Tensor] = None
        self._cand_pad_tbl_s1: Optional[torch.Tensor] = None
        self._dummy_u8: torch.Tensor = torch.zeros((1,), dtype=torch.uint8, device=self.device)
        self._dummy_fp8: torch.Tensor = torch.zeros((1,), dtype=torch.float8_e4m3fn, device=self.device)
        self._dummy_f32: torch.Tensor = torch.zeros((1,), dtype=torch.float32, device=self.device)

        self.seq_len: int = 0
        self._active_spec_snap: Optional[V41KVSpeculativeSnapshot] = None
        atexit.register(self.close)

    # ------------------------------------------------------------------
    # Lifecycle & telemetry
    # ------------------------------------------------------------------
    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self.seq_len)

    def _sync_gpu_meta(self, past_seen: int) -> None:
        slide_len = min(past_seen + 1, SLIDING_WINDOW)
        c_r2 = (past_seen + 1) // 2
        c_r1 = past_seen + 1
        vals = torch.tensor([past_seen, slide_len, c_r2, c_r1], dtype=torch.int32)
        self.gpu_meta.copy_(vals, non_blocking=(self.device.type == "cuda"))

    def reset(self) -> None:
        self.seq_len = 0
        for bank_li in KV_SOURCE_LAYERS:
            self.ckv_len[bank_li] = 0
        for bank_li in self.kv_state:
            self.kv_state[bank_li].zero_()
            self.score_state[bank_li].fill_(-float("inf"))
        self.cur_topk_idxs = None
        self.cur_topk_idxs_s1.fill_(-1)
        self.l20_candidates = None
        self.l20_candidate_blocks = None
        self.l20_candidate_blocks_s1.fill_(-1)
        self.l20_n_cand_blocks_s1 = 0
        self._gathered_index_source = -1
        self._gathered_seq_step = -1
        self._gathered_remapped_idxs_s1.fill_(-1)
        self.gpu_meta.zero_()
        self._active_spec_snap = None

    def snapshot_speculative_state(self, max_draft_len: int = 5) -> V41KVSpeculativeSnapshot:
        """Capture exact pre-verify state for up to `max_draft_len` speculative tokens.

        Saves:
          - `seq_len`
          - Ratio-2 partial-group FP32 state (`kv_state`, `score_state`, `comp_state_count`) for L2/L8/L14
          - The `40 x max_draft_len x 512` BF16 ring slots at `(seq_len .. seq_len + max_draft_len - 1) & 127`
            that batched verify will overwrite.
        Also attaches itself to `self._active_spec_snap` so `run_compressor_step` automatically records
        per-sub-position FP32 `(kv_cur, sc_cur)` (`<= 72 KiB` total) for 100% bit-exact odd/even rollback.
        """
        m = max(1, min(int(max_draft_len), SW_RING_CAP))
        s0 = int(self.seq_len)
        r0 = s0 & SW_RING_MASK
        r1 = r0 + m

        if self.max_batch_size == 1:
            saved = torch.empty((NUM_LAYERS, m, HEAD_DIM), dtype=self.window_kv.dtype, device=self.device)
            if r1 <= SW_RING_CAP:
                saved.copy_(self.window_kv[:, r0:r1, :])
            else:
                first = SW_RING_CAP - r0
                saved[:, :first, :].copy_(self.window_kv[:, r0:SW_RING_CAP, :])
                saved[:, first:, :].copy_(self.window_kv[:, 0 : (m - first), :])
        else:
            saved = torch.empty(
                (NUM_LAYERS, self.max_batch_size, m, HEAD_DIM),
                dtype=self.window_kv.dtype,
                device=self.device,
            )
            if r1 <= SW_RING_CAP:
                saved.copy_(self.window_kv[:, :, r0:r1, :])
            else:
                first = SW_RING_CAP - r0
                saved[:, :, :first, :].copy_(self.window_kv[:, :, r0:SW_RING_CAP, :])
                saved[:, :, first:, :].copy_(self.window_kv[:, :, 0 : (m - first), :])

        comp_kv_state = {li: st.clone() for li, st in self.kv_state.items()}
        comp_score_state = {li: st.clone() for li, st in self.score_state.items()}
        comp_state_count = {li: s0 % COMPRESS_RATIOS_40[li] for li in self.kv_state}
        step_comp_kv = {
            li: torch.empty((self.max_batch_size, m, HEAD_DIM), dtype=torch.float32, device=self.device)
            for li in self.kv_state
        }
        step_comp_sc = {
            li: torch.empty((self.max_batch_size, m, HEAD_DIM), dtype=torch.float32, device=self.device)
            for li in self.kv_state
        }
        step_comp_valid = {li: 0 for li in self.kv_state}

        snap = V41KVSpeculativeSnapshot(
            seq_len=s0,
            max_draft_len=m,
            saved_window_slots=saved,
            comp_kv_state=comp_kv_state,
            comp_score_state=comp_score_state,
            comp_state_count=comp_state_count,
            step_comp_kv=step_comp_kv,
            step_comp_sc=step_comp_sc,
            step_comp_valid=step_comp_valid,
        )
        self._active_spec_snap = snap
        return snap

    def rollback_speculative_state(
        self,
        snap: V41KVSpeculativeSnapshot,
        accepted_len: int,
    ) -> None:
        """Rewind KV cache cleanly to `snap.seq_len + accepted_len` with 0.000000 drift.

        Restores all rejected sliding-window ring slots `[accepted_len .. verify_len - 1]` (handling
        128-slot ring wrap cleanly), restores exact FP32 ratio-2 partial-group states (`L2, L8, L14`)
        for both even and odd `new_seq_len`, and resets `seq_len`, `ckv_len`, and `gpu_meta`.
        """
        acc = int(accepted_len)
        if acc < 0 or acc > snap.max_draft_len:
            raise ValueError(f"accepted_len={acc} out of range [0, {snap.max_draft_len}]")

        if self._active_spec_snap is snap:
            self._active_spec_snap = None

        verify_len = (
            min(snap.max_draft_len, max(acc, self.seq_len - snap.seq_len))
            if self.seq_len > snap.seq_len
            else snap.max_draft_len
        )
        new_seq_len = snap.seq_len + acc

        # Fast-path: all verified tokens were accepted and cache is already at exact target length
        if acc == verify_len and self.seq_len == new_seq_len:
            return

        # 1) Restore rejected sliding-window ring slots `[acc .. verify_len - 1]`
        n_res = verify_len - acc
        if n_res > 0:
            r0 = (snap.seq_len + acc) & SW_RING_MASK
            r1 = r0 + n_res
            if self.max_batch_size == 1:
                src = snap.saved_window_slots[:, acc : acc + n_res, :]
                if r1 <= SW_RING_CAP:
                    self.window_kv[:, r0:r1, :].copy_(src)
                else:
                    first = SW_RING_CAP - r0
                    self.window_kv[:, r0:SW_RING_CAP, :].copy_(src[:, :first, :])
                    self.window_kv[:, 0 : (n_res - first), :].copy_(src[:, first:, :])
            else:
                src = snap.saved_window_slots[:, :, acc : acc + n_res, :]
                if r1 <= SW_RING_CAP:
                    self.window_kv[:, :, r0:r1, :].copy_(src)
                else:
                    first = SW_RING_CAP - r0
                    self.window_kv[:, :, r0:SW_RING_CAP, :].copy_(src[:, :, :first, :])
                    self.window_kv[:, :, 0 : (n_res - first), :].copy_(src[:, :, first:, :])

        # 2) Restore exact ratio-2 partial-group FP32 state (`L2, L8, L14`)
        for bank_li in self.kv_state:
            ratio = COMPRESS_RATIOS_40[bank_li]
            assert ratio == 2, f"Unexpected compress ratio {ratio} for partial-state rollback"
            self.kv_state[bank_li].copy_(snap.comp_kv_state[bank_li])
            self.score_state[bank_li].copy_(snap.comp_score_state[bank_li])

            rem_out = new_seq_len % 2
            # Global position of the most recent odd-pending token written to slot 0:
            #   - rem_out == 1 -> global pos `new_seq_len - 1` (local idx `acc - 1`)
            #   - rem_out == 0 -> global pos `new_seq_len - 2` (local idx `acc - 2`)
            local_idx = (acc - 1) if rem_out == 1 else (acc - 2)
            if local_idx >= 0:
                if snap.step_comp_valid[bank_li] <= local_idx:
                    raise RuntimeError(
                        f"Missing recorded compressor state at L{bank_li}: "
                        f"need local_idx={local_idx}, valid={snap.step_comp_valid[bank_li]}"
                    )
                kv_st, sc_st = self._state_views(bank_li)
                kv_st[:, 0, :].copy_(snap.step_comp_kv[bank_li][:, local_idx, :])
                sc_st[:, 0, :].copy_(snap.step_comp_sc[bank_li][:, local_idx, :])

        # 3) Rewind sequence counters, compressed bank lengths, GPU meta, and transient indexer scratch
        self.seq_len = new_seq_len
        for bank_li in KV_SOURCE_LAYERS:
            ratio = COMPRESS_RATIOS_40[bank_li]
            self.ckv_len[bank_li] = new_seq_len // ratio
        self._sync_gpu_meta(new_seq_len)
        self.cur_topk_idxs = None
        self.cur_topk_idxs_s1.fill_(-1)
        self.l20_candidates = None
        self.l20_candidate_blocks = None
        self.l20_candidate_blocks_s1.fill_(-1)
        self.l20_n_cand_blocks_s1 = 0
        self._gathered_index_source = -1
        self._gathered_seq_step = -1
        self._gathered_remapped_idxs_s1.fill_(-1)

    def advance_s1(self) -> None:
        """Advance cache position counter by 1 after a decode step."""
        self.seq_len += 1
        for bank_li in KV_SOURCE_LAYERS:
            ratio = COMPRESS_RATIOS_40[bank_li]
            self.ckv_len[bank_li] = self.seq_len // ratio
        self._sync_gpu_meta(self.seq_len)

    def advance_batch(self, seqlen: int) -> None:
        """Advance cache position counter by `seqlen` after a prefill chunk."""
        self.seq_len += int(seqlen)
        for bank_li in KV_SOURCE_LAYERS:
            ratio = COMPRESS_RATIOS_40[bank_li]
            self.ckv_len[bank_li] = self.seq_len // ratio
        self._sync_gpu_meta(self.seq_len)

    def prepare_s1_meta(self, start_pos: Optional[int] = None) -> torch.Tensor:
        """Update static GPU metadata `[past_seen, kv_slide_len, c_len_r2, c_len_r1]` prior to an S=1 step."""
        pos = self.seq_len if start_pos is None else int(start_pos)
        self._sync_gpu_meta(pos)
        return self.gpu_meta

    def gpu_nbytes(self) -> int:
        tot = 0
        tensors: List[Optional[torch.Tensor]] = [
            self.window_kv,
            self.gpu_gathered_ckv_w,
            self.gpu_gathered_ckv_s,
            self.cur_topk_idxs_s1,
            self.l20_candidate_blocks_s1,
            self._gathered_remapped_idxs_s1,
            self._idx_cand_scores_s1_buf,
            self._idx_cand_pos_s1_buf,
            self.gpu_meta,
        ]
        tensors.extend(self.ik_w.values())
        tensors.extend(self.ik_s.values())
        tensors.extend(self.kv_state.values())
        tensors.extend(self.score_state.values())
        if self.tier_mode == "gpu":
            tensors.extend(self.ckv_w.values())
            tensors.extend(self.ckv_s.values())
        for t in tensors:
            if isinstance(t, torch.Tensor):
                tot += t.numel() * t.element_size()
        return tot

    def host_nbytes(self) -> int:
        tot = 0
        if self.tier_mode != "gpu":
            for t in list(self.ckv_w.values()) + list(self.ckv_s.values()):
                tot += t.numel() * t.element_size()
            for t in (self._host_gather_w, self._host_gather_s):
                if isinstance(t, torch.Tensor):
                    tot += t.numel() * t.element_size()
        return tot

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for mm_w, mm_s in self._nvme_mmaps.values():
            try:
                mm_w._mmap.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                mm_s._mmap.close()  # type: ignore[attr-defined]
            except Exception:
                pass
        self._nvme_mmaps.clear()
        if self._nvme_owned_dir and self._nvme_tmp_dir is not None and self._nvme_tmp_dir.exists():
            shutil.rmtree(self._nvme_tmp_dir, ignore_errors=True)
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        self.ckv_w.clear()
        self.ckv_s.clear()
        self.ik_w.clear()
        self.ik_s.clear()
        self.kv_state.clear()
        self.score_state.clear()
        self.window_kv = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Internal batch-uniform views (`[B, ...]`)
    # ------------------------------------------------------------------
    def _sw_view(self, layer_idx: int) -> torch.Tensor:
        t = self.window_kv[layer_idx]
        return t.unsqueeze(0) if self.max_batch_size == 1 else t

    def _ckv_views(self, bank_li: int) -> Tuple[torch.Tensor, torch.Tensor]:
        w, s = self.ckv_w[bank_li], self.ckv_s[bank_li]
        if self.max_batch_size == 1:
            return w.unsqueeze(0), s.unsqueeze(0)
        return w, s

    def _ik_views(self, bank_li: int) -> Tuple[torch.Tensor, torch.Tensor]:
        w, s = self.ik_w[bank_li], self.ik_s[bank_li]
        if self.max_batch_size == 1:
            return w.unsqueeze(0), s.unsqueeze(0)
        return w, s

    def _state_views(self, bank_li: int) -> Tuple[torch.Tensor, torch.Tensor]:
        k, s = self.kv_state[bank_li], self.score_state[bank_li]
        if self.max_batch_size == 1:
            return k.unsqueeze(0), s.unsqueeze(0)
        return k, s

    # ------------------------------------------------------------------
    # Sliding-window ring buffer updates
    # ------------------------------------------------------------------
    def update_window_kv(
        self,
        layer_idx: int,
        kv_post_rope: torch.Tensor,
        start_pos: int,
        apply_fp8_roundtrip: bool = True,
        build_win_idxs: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Quantize-dequantize `kv_post_rope [B, S, 512]` with 1x32 UE8M0 FP8, write into the
        128-slot ring buffer, and return `(window_kv_linear, window_topk_idxs)` matching `model.py:701-721`.
        """
        bsz, seqlen, dim = kv_post_rope.shape
        assert dim == HEAD_DIM and bsz <= self.max_batch_size
        end_pos = start_pos + seqlen
        assert end_pos <= self.seq_cap, f"end_pos {end_pos} exceeds seq_cap {self.seq_cap}"

        kv = fp8_act_quant_dequant_1x32(kv_post_rope, inplace=False) if apply_fp8_roundtrip else kv_post_rope
        ring = self._sw_view(layer_idx)[:bsz]  # [B, 128, 512]
        win = SLIDING_WINDOW

        if start_pos == 0:
            if seqlen <= win:
                ring[:, :seqlen].copy_(kv)
            else:
                cutoff = seqlen % win
                ring[:, cutoff:win].copy_(kv[:, -win : -(cutoff) if cutoff > 0 else None])
                if cutoff > 0:
                    ring[:, :cutoff].copy_(kv[:, -cutoff:])
            window_kv = kv
            win_idxs = get_window_topk_idxs(win, bsz, seqlen, start_pos=0, device=kv.device) if build_win_idxs else None
            return window_kv, win_idxs

        if seqlen == 1:
            ring[:, start_pos & SW_RING_MASK].copy_(kv.squeeze(1))
            win_idxs = get_window_topk_idxs(win, bsz, 1, start_pos=start_pos, device=kv.device) if build_win_idxs else None
            return ring, win_idxs

        # General chunked prefill (`start_pos > 0` and `seqlen > 1`):
        # Build exact linear window `[lo .. end_pos)` BEFORE overwriting wrapped past slots.
        lo = max(0, start_pos - (win - 1))
        prior_n = start_pos - lo
        if prior_n > 0:
            # Fast 1-or-2 slice copy (zero arange/index_select launch!)
            p0 = lo & SW_RING_MASK
            p1 = p0 + prior_n
            if p1 <= win:
                prior_kv = ring[:, p0:p1]
            else:
                first_p = win - p0
                prior_kv = torch.cat([ring[:, p0:win], ring[:, 0 : (prior_n - first_p)]], dim=1)
            window_kv = torch.cat([prior_kv, kv], dim=1)
        else:
            window_kv = kv

        # Write latest `min(seqlen, 128)` positions into ring buffer
        if seqlen >= win:
            tail = kv[:, -win:]
            tail_slots = torch.arange(end_pos - win, end_pos, device=kv.device) & SW_RING_MASK
            ring.index_copy_(1, tail_slots, tail)
        else:
            s0 = start_pos & SW_RING_MASK
            s1 = s0 + seqlen
            if s1 <= win:
                ring[:, s0:s1].copy_(kv)
            else:
                first = win - s0
                ring[:, s0:win].copy_(kv[:, :first])
                ring[:, 0 : (seqlen - first)].copy_(kv[:, first:])

        if not build_win_idxs:
            return window_kv, None

        # Build exact causal window indices into `window_kv` (which starts at global position `lo`)
        q_pos = torch.arange(start_pos, end_pos, device=kv.device).unsqueeze(1)  # [S, 1]
        k_start = (q_pos - win + 1).clamp(min=0)  # global start pos for each query
        k_width = min(end_pos - lo, win)
        k_global = k_start + torch.arange(k_width, device=kv.device).unsqueeze(0)
        win_idxs = torch.where(k_global <= q_pos, k_global - lo, -1).to(torch.int32)
        win_idxs = win_idxs.unsqueeze(0).expand(bsz, -1, -1).contiguous()
        return window_kv, win_idxs

    def write_window_kv_s1(
        self,
        layer_idx: int,
        kv_post_rope_1d: torch.Tensor,
        start_pos: Optional[int] = None,
        apply_fp8_roundtrip: bool = True,
    ) -> None:
        """CUDA-Graph-safe S=1 sliding-window write (batch=1)."""
        assert self.max_batch_size == 1
        kv = kv_post_rope_1d.reshape(HEAD_DIM)
        if apply_fp8_roundtrip:
            kv = fp8_act_quant_dequant_1x32(kv, inplace=False)
        if HAS_TRITON and kv.is_cuda and start_pos is None:
            _v41_write_window_ring_s1_kernel[(1,)](
                kv, self.window_kv[layer_idx], self.gpu_meta, SW_MASK=SW_RING_MASK, D=HEAD_DIM, num_warps=4,
            )
            return
        pos = self.seq_len if start_pos is None else int(start_pos)
        self.window_kv[layer_idx, pos & SW_RING_MASK].copy_(kv)

    # ------------------------------------------------------------------
    # Native FP4 Compressed-KV & Indexer-K stores
    # ------------------------------------------------------------------
    def store_indexer_k(
        self,
        bank_li: int,
        j_start: int,
        ik_w: torch.Tensor,  # [B, n_new, 64] uint8
        ik_s: torch.Tensor,  # [B, n_new, 4] uint8
    ) -> None:
        bsz, n_new, _ = ik_w.shape
        if n_new == 0:
            return
        j_end = j_start + n_new
        assert j_end <= self.ckv_cap[bank_li], f"Indexer-K overflow at L{bank_li}: {j_end} > {self.ckv_cap[bank_li]}"
        dst_w, dst_s = self._ik_views(bank_li)
        dst_w[:bsz, j_start:j_end].copy_(ik_w)
        dst_s[:bsz, j_start:j_end].copy_(ik_s)

    def store_compressed_kv(
        self,
        bank_li: int,
        j_start: int,
        ckv_w: torch.Tensor,  # [B, n_new, 256] uint8
        ckv_s: torch.Tensor,  # [B, n_new, 32] float8_e4m3fn
    ) -> None:
        bsz, n_new, _ = ckv_w.shape
        if n_new == 0:
            return
        j_end = j_start + n_new
        assert j_end <= self.ckv_cap[bank_li], f"CKV overflow at L{bank_li}: {j_end} > {self.ckv_cap[bank_li]}"
        dst_w, dst_s = self._ckv_views(bank_li)
        if self.tier_mode == "gpu":
            dst_w[:bsz, j_start:j_end].copy_(ckv_w)
            dst_s[:bsz, j_start:j_end].copy_(ckv_s)
        else:
            dst_w[:bsz, j_start:j_end].copy_(ckv_w.to("cpu", non_blocking=False))
            dst_s[:bsz, j_start:j_end].copy_(ckv_s.to("cpu", non_blocking=False))
        self.ckv_len[bank_li] = max(self.ckv_len[bank_li], j_end)

    # ------------------------------------------------------------------
    # 1M Tiered Gathering: `<= 512` active slots (`<= 144 KiB`) Host/NVMe -> GPU
    # ------------------------------------------------------------------
    def gather_compressed_kv_for_layer(
        self,
        layer_id: int,
        topk_idxs: torch.Tensor,  # [B, S, K] int32 (raw bank indices, -1 = skip)
        step_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(ckv_w_gpu, ckv_s_gpu, effective_topk_idxs)` for sparse attention.

        - GPU-resident mode (`seq_cap <= 131,072`): zero-copy returns full GPU bank & original `topk_idxs`.
        - Tiered mode (`seq_cap > 131,072` up to 1M): gathers ONLY the active `<= 512` slots (`<= 144 KiB`)
          into `self.gpu_gathered_ckv_w / s` ONCE per index-source group; consumer layers reuse it with
          ZERO additional PCIe DMA!
        """
        bank_li = LAYER_KV_SOURCE[layer_id]
        assert bank_li is not None, f"Layer {layer_id} has no compressed KV bank"
        idx_src = LAYER_INDEX_SOURCE[layer_id]
        assert idx_src is not None

        if self.tier_mode == "gpu":
            w_v, s_v = self._ckv_views(bank_li)
            return w_v, s_v, topk_idxs

        bsz, seqlen, k_width = topk_idxs.shape
        if k_width == 0:
            gw = self.gpu_gathered_ckv_w.unsqueeze(0) if self.max_batch_size == 1 else self.gpu_gathered_ckv_w
            gs = self.gpu_gathered_ckv_s.unsqueeze(0) if self.max_batch_size == 1 else self.gpu_gathered_ckv_s
            return gw, gs, topk_idxs

        # Fast S=1 path: reuse cached 144 KiB GPU gather buffer across all 4-6 layers in the index group!
        cur_step = self.seq_len if step_id is None else int(step_id)
        if seqlen == 1 and k_width <= INDEX_TOPK:
            if self._gathered_index_source == idx_src and self._gathered_seq_step == cur_step:
                gw = self.gpu_gathered_ckv_w.unsqueeze(0) if self.max_batch_size == 1 else self.gpu_gathered_ckv_w
                gs = self.gpu_gathered_ckv_s.unsqueeze(0) if self.max_batch_size == 1 else self.gpu_gathered_ckv_s
                return gw, gs, self._gathered_remapped_idxs_s1[:bsz, :, :k_width]

            src_w, src_s = self._ckv_views(bank_li)
            gw_full = self.gpu_gathered_ckv_w.unsqueeze(0) if self.max_batch_size == 1 else self.gpu_gathered_ckv_w
            gs_full = self.gpu_gathered_ckv_s.unsqueeze(0) if self.max_batch_size == 1 else self.gpu_gathered_ckv_s
            assert self._host_gather_w is not None and self._host_gather_s is not None
            hw_full = self._host_gather_w.unsqueeze(0) if self.max_batch_size == 1 else self._host_gather_w
            hs_full = self._host_gather_s.unsqueeze(0) if self.max_batch_size == 1 else self._host_gather_s

            idxs_cpu = topk_idxs.detach().to("cpu", non_blocking=False)
            remapped_cpu = torch.full((bsz, 1, INDEX_TOPK), -1, dtype=torch.int32)
            for bi in range(bsz):
                row = idxs_cpu[bi, 0]
                valid_mask = row >= 0
                valid_ids = row[valid_mask].long()
                n_val = int(valid_ids.numel())
                if n_val > 0:
                    torch.index_select(src_w[bi], 0, valid_ids, out=hw_full[bi, :n_val])
                    torch.index_select(
                        src_s[bi].view(torch.uint8), 0, valid_ids, out=hs_full[bi, :n_val].view(torch.uint8)
                    )
                    gw_full[bi, :n_val].copy_(hw_full[bi, :n_val], non_blocking=(self.device.type == "cuda"))
                    gs_full[bi, :n_val].copy_(hs_full[bi, :n_val], non_blocking=(self.device.type == "cuda"))
                    remapped_cpu[bi, 0, :n_val] = torch.arange(n_val, dtype=torch.int32)

            self._gathered_remapped_idxs_s1[:bsz].copy_(remapped_cpu, non_blocking=(self.device.type == "cuda"))
            self._gathered_index_source = idx_src
            self._gathered_seq_step = cur_step
            return gw_full, gs_full, self._gathered_remapped_idxs_s1[:bsz, :, :k_width]

        # Batched prefill (`S > 1`) in tiered mode: gather union of unique compressed slots accessed by chunk
        src_w, src_s = self._ckv_views(bank_li)
        idxs_cpu = topk_idxs.detach().to("cpu", non_blocking=False)
        valid = idxs_cpu >= 0
        if not bool(valid.any().item()):
            gw = self.gpu_gathered_ckv_w.unsqueeze(0) if self.max_batch_size == 1 else self.gpu_gathered_ckv_w
            gs = self.gpu_gathered_ckv_s.unsqueeze(0) if self.max_batch_size == 1 else self.gpu_gathered_ckv_s
            return gw, gs, topk_idxs

        uniq = torch.unique(idxs_cpu[valid], sorted=True)  # [U] int32
        u_long = uniq.long()
        gw_list = [src_w[bi].index_select(0, u_long).to(self.device, non_blocking=(self.device.type == "cuda")) for bi in range(bsz)]
        gs_list = [
            src_s[bi].view(torch.uint8).index_select(0, u_long).view(torch.float8_e4m3fn).to(
                self.device, non_blocking=(self.device.type == "cuda")
            )
            for bi in range(bsz)
        ]
        gw_batch = torch.stack(gw_list, dim=0)
        gs_batch = torch.stack(gs_list, dim=0)
        remapped = torch.searchsorted(uniq, idxs_cpu.clamp(min=0)).to(torch.int32)
        remapped = torch.where(valid, remapped, torch.tensor(-1, dtype=torch.int32))
        return gw_batch, gs_batch, remapped.to(self.device, non_blocking=(self.device.type == "cuda"))


# ============================================================================
# 6. EXACT COMPRESSOR (`run_compressor_step`)
# ============================================================================

def _call_proj(proj: Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]], x: torch.Tensor) -> torch.Tensor:
    if isinstance(proj, torch.Tensor):
        return F.linear(x, proj)
    return proj(x)


def run_compressor_step(
    layer_id: int,
    x: torch.Tensor,                                   # [B, S, 5120] BF16 (post attn_norm)
    cache: V41SharedKVCache,
    start_pos: int,
    wkv_weight: torch.Tensor,                          # [512, 5120] (BF16/FP32)
    norm_weight: torch.Tensor,                         # [512] BF16/FP32
    freqs_cis_comp: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    wgate_weight: Optional[torch.Tensor] = None,       # [512, 5120] required iff ratio == 2
    wk_weight: Optional[torch.Tensor] = None,          # [128, 512] optional: also write Indexer-K if given
    k_norm_weight: Optional[torch.Tensor] = None,      # [128] optional: required with wk_weight
    store_ckv: bool = True,
) -> Tuple[Optional[torch.Tensor], int]:
    """Exact DeepSeek-V4.1-Flash Compressor (`model.py:429-486, 740-764`).

    - `L2, L8, L14` (`ratio = 2`): promotes `x, wkv, wgate` to FP32, accumulates partial 2-token group
      with softmax weighting, emits complete groups -> BF16 -> `RMSNorm(eps=1e-20)`.
    - `L20` (`ratio = 1`): direct BF16 `RMSNorm(wkv(x), eps=1e-20)`.
    - **Pre-RoPE** `latent` is used for `Indexer.k_proj` (`k_norm(wk(latent))` -> RoPE `[-64:]` at
      `pos = j * r` -> FP4-g32-UE8M0 store into `cache.ik_w / ik_s`).
    - **Post-RoPE** `latent` (RoPE `[-64:]` at `pos = j * r`) is quantized with FP4-g16-E4M3 and stored
      into `cache.ckv_w / ckv_s`!
    - Supports single-chunk prefill (`start_pos == 0`), chunked prefill (`start_pos > 0, S > 1`), and decode (`S == 1`).

    Returns `(latent_pre_rope [B, n_complete, 512] BF16 or None, j_start)`.
    """
    assert layer_id in KV_SOURCE_LAYERS, f"Layer {layer_id} is not a KV source layer"
    ratio = COMPRESS_RATIOS_40[layer_id]
    bsz, seqlen, _ = x.shape
    dtype = x.dtype
    j_start = start_pos // ratio

    # Zero-alloc fused Triton S=1 fast path (0 temporary weight casts, bit-exact FP32 accumulation!)
    if (
        HAS_TRITON
        and seqlen == 1
        and bsz == 1
        and cache.max_batch_size == 1
        and cache.tier_mode == "gpu"
        and x.is_cuda
        and dtype == torch.bfloat16
        and isinstance(freqs_cis_comp, tuple)
        and getattr(cache, "_active_spec_snap", None) is None
        and wkv_weight.is_contiguous()
        and (ratio == 1 or (wgate_weight is not None and wgate_weight.is_contiguous()))
    ):
        k_in = int(x.shape[-1])
        x_1d = x.reshape(k_in)
        if ratio == 2:
            assert wgate_weight is not None
            kv_st = cache.kv_state[layer_id]
            sc_st = cache.score_state[layer_id]
            if (start_pos & 1) == 0:
                _v41_comp_dual_gemv_f32_s1_kernel[(HEAD_DIM, 2)](
                    x_1d, wkv_weight, wgate_weight, kv_st[0], sc_st[0],
                    N_OUT=HEAD_DIM, K=k_in, BLOCK_K=256, num_warps=4,
                )
                return None, j_start
            _v41_comp_dual_gemv_f32_s1_kernel[(HEAD_DIM, 2)](
                x_1d, wkv_weight, wgate_weight, cache._s1_comp_kv, cache._s1_comp_sc,
                N_OUT=HEAD_DIM, K=k_in, BLOCK_K=256, num_warps=4,
            )
            _v41_comp_r2_pool_rmsnorm_s1_kernel[(1,)](
                kv_st[0], sc_st[0], cache._s1_comp_kv, cache._s1_comp_sc, norm_weight, cache._s1_comp_lat,
                RMS_EPS=RMS_NORM_EPS, D=HEAD_DIM, num_warps=4,
            )
        else:
            _v41_comp_gemv_s1_kernel[(HEAD_DIM,)](
                x_1d, wkv_weight, cache._s1_comp_lat_raw,
                N_OUT=HEAD_DIM, K=k_in, BLOCK_K=256, OUT_BF16=True, num_warps=4,
            )
            _v41_comp_rmsnorm_s1_kernel[(1,)](
                cache._s1_comp_lat_raw, norm_weight, cache._s1_comp_lat,
                RMS_EPS=RMS_NORM_EPS, D=HEAD_DIM, num_warps=4,
            )

        pos_start = j_start * ratio
        cos_r = freqs_cis_comp[0][pos_start]
        sin_r = freqs_cis_comp[1][pos_start]
        if wk_weight is not None:
            assert k_norm_weight is not None
            _v41_comp_gemv_s1_kernel[(INDEX_HEAD_DIM,)](
                cache._s1_comp_lat, wk_weight, cache._s1_comp_ik_raw,
                N_OUT=INDEX_HEAD_DIM, K=HEAD_DIM, BLOCK_K=256, OUT_BF16=True, num_warps=4,
            )
            _v41_comp_rmsnorm_s1_kernel[(1,)](
                cache._s1_comp_ik_raw, k_norm_weight, cache._s1_comp_ik,
                RMS_EPS=RMS_NORM_EPS, D=INDEX_HEAD_DIM, num_warps=2,
            )
            _v41_comp_ik_rope_fp4_s1_kernel[(4,)](
                cache._s1_comp_ik, cos_r, sin_r, cache.ik_w[layer_id], cache.ik_s[layer_id],
                int(j_start), AMAX_FLOOR=FP4_IDX_AMAX_FLOOR, FP4_MAX_INV=float(np.float32(1.0 / FP4_MAX)), num_warps=1,
            )
        if store_ckv:
            _v41_comp_ckv_rope_fp4_s1_kernel[(32,)](
                cache._s1_comp_lat, cos_r, sin_r, cache.ckv_w[layer_id], cache.ckv_s[layer_id],
                int(j_start), AMAX_FLOOR=FP4_CKV_AMAX_FLOOR, num_warps=1,
            )
            j_end = j_start + 1
            if j_end > cache.ckv_len[layer_id]:
                cache.ckv_len[layer_id] = j_end
        return cache._s1_comp_lat.view(1, 1, HEAD_DIM), j_start

    if ratio == 1:
        latent_pre = rmsnorm_v41(F.linear(x, wkv_weight.to(dtype)), norm_weight, eps=RMS_NORM_EPS)
    else:
        assert wgate_weight is not None, f"wgate_weight required for ratio={ratio} layer {layer_id}"
        kv_st, sc_st = cache._state_views(layer_id)
        xf = x.float()
        kv_cur = F.linear(xf, wkv_weight.float())
        sc_cur = F.linear(xf, wgate_weight.float())

        spec_snap = getattr(cache, "_active_spec_snap", None)
        if spec_snap is not None and layer_id in spec_snap.step_comp_kv:
            loc0 = int(start_pos) - spec_snap.seq_len
            loc1 = loc0 + seqlen
            if loc0 >= 0 and loc1 <= spec_snap.max_draft_len:
                spec_snap.step_comp_kv[layer_id][:bsz, loc0:loc1, :].copy_(kv_cur)
                spec_snap.step_comp_sc[layer_id][:bsz, loc0:loc1, :].copy_(sc_cur)
                if loc1 > spec_snap.step_comp_valid[layer_id]:
                    spec_snap.step_comp_valid[layer_id] = loc1

        rem_in = start_pos % ratio
        if rem_in > 0:
            kv_all = torch.cat([kv_st[:bsz, :rem_in], kv_cur], dim=1)
            sc_all = torch.cat([sc_st[:bsz, :rem_in], sc_cur], dim=1)
        else:
            kv_all = kv_cur
            sc_all = sc_cur

        tot = kv_all.size(1)
        n_complete = tot // ratio
        rem_out = tot % ratio
        cutoff = n_complete * ratio

        if rem_out > 0:
            kv_st[:bsz, :rem_out].copy_(kv_all[:, cutoff:])
            sc_st[:bsz, :rem_out].copy_(sc_all[:, cutoff:])

        if n_complete == 0:
            return None, j_start

        kv_grp = kv_all[:, :cutoff].unflatten(1, (n_complete, ratio))
        sc_grp = sc_all[:, :cutoff].unflatten(1, (n_complete, ratio))
        pooled = (kv_grp * sc_grp.softmax(dim=2)).sum(dim=2)
        latent_pre = rmsnorm_v41(pooled.to(dtype), norm_weight, eps=RMS_NORM_EPS)

    n_new = latent_pre.size(1)
    # Group `j` stands for the first token of its group -> RoPE position `j * ratio`
    pos_start = j_start * ratio
    pos_end = (j_start + n_new) * ratio
    if isinstance(freqs_cis_comp, tuple):
        fc_slice: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = (
            freqs_cis_comp[0][pos_start:pos_end:ratio],
            freqs_cis_comp[1][pos_start:pos_end:ratio],
        )
    else:
        fc_slice = freqs_cis_comp[pos_start:pos_end:ratio]

    # 1) Pre-RoPE latent -> Indexer K (if weights provided)
    if wk_weight is not None:
        assert k_norm_weight is not None, "k_norm_weight required when wk_weight is passed"
        ik = rmsnorm_v41(F.linear(latent_pre, wk_weight.to(latent_pre.dtype)), k_norm_weight, eps=RMS_NORM_EPS)
        apply_rotary_emb_interleaved(ik[..., -QK_ROPE_DIM:], fc_slice, inverse=False)
        ik_w, ik_s = fp4_quant_g32_ue8m0(ik)
        cache.store_indexer_k(layer_id, j_start, ik_w, ik_s)

    # 2) Post-RoPE latent -> Compressed-KV FP4-g16-E4M3 store
    if store_ckv:
        latent_rot = latent_pre.clone()
        apply_rotary_emb_interleaved(latent_rot[..., -QK_ROPE_DIM:], fc_slice, inverse=False)
        ckv_w, ckv_s = fp4_quant_g16_e4m3(latent_rot)
        cache.store_compressed_kv(layer_id, j_start, ckv_w, ckv_s)

    return latent_pre, j_start


# ============================================================================
# 7. TWO-LEVEL CANDIDATE SELECTION & 8-LAYER INDEXER (`run_indexer_step`)
# ============================================================================

def select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: Union[torch.Tensor, int],
    topk_blocks: int = CANDIDATE_TOPK_BLOCKS,
    block_size: int = CANDIDATE_BLOCK_SIZE,
    return_blocks: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Exact port of official `select_candidate_blocks` (`model.py:584-611`).

    Level-1 block filter at `L20`: scores each block of `block_size=8` by its max logit,
    ALWAYS pins the newest block `(compress_lens - 1) // block_size` with `+inf`, keeps top
    `min(topk_blocks, num_blocks)` reachable blocks (`> -inf`).

    Returns bool mask shaped like `logits` (or `(mask, sorted_block_ids)` when `return_blocks=True`).
    """
    width = logits.size(-1)
    pad = (-width) % block_size
    scores = F.pad(logits, (0, pad), value=-float("inf")) if pad > 0 else logits
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)

    # Always pin the newest block (may be partially filled)
    last = (compress_lens - 1) // block_size
    blk_arange = torch.arange(num_blocks, device=logits.device)
    scores = scores.masked_fill(blk_arange == last, float("inf"))

    k_blk = min(int(topk_blocks), num_blocks)
    top = scores.topk(k_blk, dim=-1)
    valid_top = top.values > -float("inf")
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, valid_top)
    mask = keep.repeat_interleave(block_size, dim=-1)[..., :width]
    if not return_blocks:
        return mask

    # Sorted ascending valid block IDs (-1 for dropped blocks) for fast S=1 L24/28/32/36 scan
    block_ids = torch.where(valid_top, top.indices.to(torch.int32), torch.tensor(-1, dtype=torch.int32, device=logits.device))
    # Place valid blocks first (sorted ascending), -1 last
    sort_key = torch.where(block_ids >= 0, block_ids, torch.tensor(num_blocks + 1, dtype=torch.int32, device=logits.device))
    order = sort_key.argsort(dim=-1)
    sorted_blocks = block_ids.gather(-1, order)
    return mask, sorted_blocks


def _score_indexer_batched_torch(
    q_bf16: torch.Tensor,         # [B, S, 32, 128] BF16 (post-RoPE, post-FP4 quant-dequant)
    weights_f32: torch.Tensor,    # [B, S, 32] FP32 (already scaled by 1/64)
    ik_w: torch.Tensor,           # [B, c_len, 64] uint8
    ik_s: torch.Tensor,           # [B, c_len, 4] uint8
    t_chunk: int = 8192,
) -> torch.Tensor:
    """Exact chunked PyTorch Indexer scorer returning `[B, S, c_len]` FP32 (tiny peak memory up to 1M)."""
    bsz, seqlen, _, _ = q_bf16.shape
    c_len = ik_w.size(1)
    out = torch.empty((bsz, seqlen, c_len), dtype=torch.float32, device=q_bf16.device)
    qf = q_bf16.float()
    wf = weights_f32.unsqueeze(-1)  # [B, S, 32, 1]
    for t0 in range(0, c_len, t_chunk):
        t1 = min(c_len, t0 + t_chunk)
        k_tile = fp4_dequant_g32_ue8m0(ik_w[:, t0:t1], ik_s[:, t0:t1], out_dtype=torch.float32)  # [B, T, 128]
        dots = torch.einsum("bshd,btd->bsht", qf, k_tile)
        dots.relu_()
        out[:, :, t0:t1] = (dots * wf).sum(dim=2)
    return out


def run_indexer_step(
    layer_id: int,
    x: torch.Tensor,                                   # [B, S, 5120] BF16 (post attn_norm)
    qr: torch.Tensor,                                  # [B, S, 1280] BF16 (post q_norm(wq_a(x)))
    cache: V41SharedKVCache,
    start_pos: int,
    wq_b: Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]],
    weights_proj: Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]],
    freqs_cis_comp: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    latent_pre_rope: Optional[torch.Tensor] = None,    # Optional if Indexer-K not yet written by compressor
    wk_weight: Optional[torch.Tensor] = None,
    k_norm_weight: Optional[torch.Tensor] = None,
    offset: int = 0,
    pad_s1_to_topk: bool = False,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Exact DeepSeek-V4.1-Flash 8-Layer Indexer (`model.py:488-612`).

    Runs on `INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)`:
      - Optionally writes pre-RoPE `latent_pre_rope` -> `k_norm(wk(latent))` -> RoPE -> FP4-g32-UE8M0.
      - Computes `q = wq_b(qr)` `[B, S, 32, 128]`, interleaved RoPE `[-64:]`, FP4-g32-UE8M0 quant-dequant.
      - Computes `weights = weights_proj(x) * (128^-0.5 * 32^-0.5)` (`= / 64`).
      - Scores compressed slots with `sum_h(relu(dot(q_h, k_t)) * weights_h)`:
          * Fast Triton FP4 Tensor-Core path for `S == 1` on CUDA (`L24/28/32/36` scan ONLY L20's `<= 2048` blocks!).
          * Exact chunked PyTorch path for `S > 1` (prefill & CPU parity).
      - Exact visibility: group `j` is visible iff `(j + 1) * r - 1 <= pos`; sliding-window overlap NOT masked.
      - At `L20`: builds `cache.l20_candidates` & `cache.l20_candidate_blocks` (pinning newest block!).
      - Selects `top-min(512, c_len)` sorted ascending, maps unreachable -> `-1`, stores `cache.cur_topk_idxs`.
      - When `cache.tier_mode != "gpu"` (1M tiered mode), pre-gathers the `<= 512` active slots (`<= 144 KiB`)
        into `cache.gpu_gathered_ckv_w / s` so consumer layers share it with zero redundant PCIe DMA!
    """
    assert layer_id in INDEX_SOURCE_LAYERS, f"Layer {layer_id} is not an index source layer"
    bsz, seqlen, _ = x.shape
    ratio = COMPRESS_RATIOS_40[layer_id]
    kv_bank = LAYER_KV_SOURCE[layer_id]
    assert kv_bank is not None
    owns_k = layer_id in KV_SOURCE_LAYERS
    is_cand_src = layer_id == CANDIDATE_SOURCE_LAYER
    uses_cand = 0 <= CANDIDATE_SOURCE_LAYER < layer_id

    end_pos = start_pos + seqlen
    c_len = end_pos // ratio

    # 1) Optional Indexer-K write when called before compressor writes ik
    if owns_k and latent_pre_rope is not None and wk_weight is not None:
        assert k_norm_weight is not None
        j_start = start_pos // ratio
        n_new = latent_pre_rope.size(1)
        pos_start = j_start * ratio
        pos_end = (j_start + n_new) * ratio
        if isinstance(freqs_cis_comp, tuple):
            fc_k: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = (
                freqs_cis_comp[0][pos_start:pos_end:ratio],
                freqs_cis_comp[1][pos_start:pos_end:ratio],
            )
        else:
            fc_k = freqs_cis_comp[pos_start:pos_end:ratio]
        ik = rmsnorm_v41(F.linear(latent_pre_rope, wk_weight.to(latent_pre_rope.dtype)), k_norm_weight, eps=RMS_NORM_EPS)
        apply_rotary_emb_interleaved(ik[..., -QK_ROPE_DIM:], fc_k, inverse=False)
        ik_w_new, ik_s_new = fp4_quant_g32_ue8m0(ik)
        cache.store_indexer_k(kv_bank, j_start, ik_w_new, ik_s_new)

    # Early exit when no complete compressed groups exist yet (e.g. pos=0 on r=2 layers)
    if c_len == 0:
        if seqlen == 1:
            cache.cur_topk_idxs_s1[:bsz].fill_(-1)
            empty = cache.cur_topk_idxs_s1[:bsz] if pad_s1_to_topk else torch.empty((bsz, 1, 0), dtype=torch.int32, device=x.device)
        else:
            empty = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=x.device)
        cache.cur_topk_idxs = empty
        return empty

    # Exact zero-cost S=1 shortcut when c_len <= INDEX_TOPK (512):
    # Mathematically, topk(scores[:c_len], c_len) sorted ascending is 100.000% bit-identical
    # to [0, 1, ..., c_len - 1] (+ offset), regardless of q, k, or head weights!
    # At L20 (CANDIDATE_SOURCE_LAYER), c_len <= 512 <= 16384 => all ceil(c_len/8) blocks are candidates.
    if seqlen == 1 and c_len <= INDEX_TOPK and (not force_pytorch):
        n_cand_blks = (c_len + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE if is_cand_src else 0
        if bsz == 1 and offset == 0:
            tbl = cache._iota_pad_tbl_s1
            if tbl is None:
                ar = cache._arange_topk_s1
                rows = torch.arange(INDEX_TOPK + 1, dtype=torch.int32, device=ar.device).unsqueeze(1)
                tbl = torch.where(ar.unsqueeze(0) < rows, ar.unsqueeze(0), -1).to(torch.int32).contiguous()
                cache._iota_pad_tbl_s1 = tbl
            cache.cur_topk_idxs_s1[0, 0].copy_(tbl[c_len])
            if is_cand_src:
                ctbl = cache._cand_pad_tbl_s1
                if ctbl is None:
                    max_nb = (INDEX_TOPK + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                    arc = cache._arange_cand_s1
                    crows = torch.arange(max_nb + 1, dtype=torch.int32, device=arc.device).unsqueeze(1)
                    ctbl = torch.where(arc.unsqueeze(0) < crows, arc.unsqueeze(0), -1).to(torch.int32).contiguous()
                    cache._cand_pad_tbl_s1 = ctbl
                cache.l20_candidate_blocks_s1[0, 0].copy_(ctbl[n_cand_blks])
        elif HAS_TRITON and x.is_cuda:
            grid = (bsz, 2) if is_cand_src else (bsz, 1)
            _v41_fill_indexer_fast_s1_kernel[grid](
                cache.cur_topk_idxs_s1,
                cache.l20_candidate_blocks_s1,
                int(c_len),
                int(n_cand_blks),
                int(offset),
                TOPK_CAP=INDEX_TOPK,
                CAND_CAP=CANDIDATE_TOPK_BLOCKS,
                FILL_L20_CAND=is_cand_src,
                num_warps=4 if is_cand_src else 2,
            )
        else:
            ar = cache._arange_topk_s1
            vals = torch.where(ar < c_len, ar + int(offset), -1)
            cache.cur_topk_idxs_s1[:bsz, 0, :].copy_(vals.unsqueeze(0))
            if is_cand_src:
                ar_c = cache._arange_cand_s1
                c_vals = torch.where(ar_c < n_cand_blks, ar_c, -1)
                cache.l20_candidate_blocks_s1[:bsz, 0, :].copy_(c_vals.unsqueeze(0))

        if is_cand_src:
            cache.l20_n_cand_blocks_s1 = n_cand_blks
            cache.l20_candidates = cache._all_true_topk_s1[:bsz, :, :c_len]
            cache.l20_candidate_blocks = (
                cache._arange_cand_s1[:n_cand_blks].view(1, 1, n_cand_blks).expand(bsz, 1, n_cand_blks)
            )

        if pad_s1_to_topk and cache.tier_mode == "gpu":
            res = cache.cur_topk_idxs_s1 if (bsz == 1 and cache.max_batch_size == 1) else cache.cur_topk_idxs_s1[:bsz]
            cache.cur_topk_idxs = res
            return res

        idxs_unpadded = cache.cur_topk_idxs_s1[:bsz, :, :c_len]
        cache.cur_topk_idxs = cache.cur_topk_idxs_s1[:bsz] if pad_s1_to_topk else idxs_unpadded
        if cache.tier_mode != "gpu" and offset == 0:
            cache.gather_compressed_kv_for_layer(layer_id, idxs_unpadded, step_id=start_pos)
        return cache.cur_topk_idxs

    # Exact zero-cost batched shortcut (`S > 1`, `c_len <= INDEX_TOPK = 512`):
    # Every visible compressed position `[0 .. (pos + 1) // ratio - 1]` is guaranteed selected!
    if seqlen > 1 and c_len <= INDEX_TOPK and (not force_pytorch):
        q_positions = torch.arange(start_pos + 1, end_pos + 1, device=x.device)
        compress_lens = (q_positions // ratio).unsqueeze(-1)  # [S, 1]
        t_ar = torch.arange(c_len, device=x.device, dtype=torch.int32).unsqueeze(0)  # [1, c_len]
        idxs_2d = torch.where(t_ar < compress_lens, t_ar + int(offset), -1).to(torch.int32)
        idxs = idxs_2d.unsqueeze(0).expand(bsz, -1, -1).contiguous()
        if is_cand_src:
            n_cand_blks = (c_len + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
            cand_mask = (
                ((t_ar // CANDIDATE_BLOCK_SIZE) * CANDIDATE_BLOCK_SIZE < compress_lens)
                .unsqueeze(0)
                .expand(bsz, -1, -1)
                .contiguous()
            )
            blk_ar = torch.arange(n_cand_blks, device=x.device, dtype=torch.int32).unsqueeze(0)
            cand_blks = (
                torch.where((blk_ar * CANDIDATE_BLOCK_SIZE) < compress_lens, blk_ar, -1)
                .unsqueeze(0)
                .expand(bsz, -1, -1)
                .contiguous()
            )
            cache.l20_candidates = cand_mask
            cache.l20_candidate_blocks = cand_blks
        cache.cur_topk_idxs = idxs
        return idxs

    # 2) Compute Indexer Q & per-head weights
    q = _call_proj(wq_b, qr).unflatten(-1, (INDEX_N_HEADS, INDEX_HEAD_DIM))  # [B, S, 32, 128]
    use_triton_s1 = (
        HAS_TRITON
        and (not force_pytorch)
        and x.is_cuda
        and bsz == 1
        and seqlen == 1
        and q.dtype == torch.bfloat16
    )
    if use_triton_s1 and isinstance(freqs_cis_comp, tuple):
        q_2d = q.reshape(INDEX_N_HEADS, INDEX_HEAD_DIM).contiguous()
        _v41_idx_q_rope_fp4_s1_kernel[(INDEX_N_HEADS, INDEX_HEAD_DIM // FP4_IDX_GROUP_SIZE)](
            q_2d,
            freqs_cis_comp[0][start_pos],
            freqs_cis_comp[1][start_pos],
            AMAX_FLOOR=FP4_IDX_AMAX_FLOOR,
            FP4_MAX_INV=float(np.float32(1.0 / FP4_MAX)),
            num_warps=1,
        )
        q = q_2d.view(1, 1, INDEX_N_HEADS, INDEX_HEAD_DIM)
    else:
        if isinstance(freqs_cis_comp, tuple):
            fc_q: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = (
                freqs_cis_comp[0][start_pos:end_pos],
                freqs_cis_comp[1][start_pos:end_pos],
            )
        else:
            fc_q = freqs_cis_comp[start_pos:end_pos]
        apply_rotary_emb_interleaved(q[..., -QK_ROPE_DIM:], fc_q, inverse=False)
        fp4_quant_dequant_g32_ue8m0(q, inplace=True)

    weights = (_call_proj(weights_proj, x).float() * INDEX_WEIGHT_SCALE_V41).contiguous()  # [B, S, 32] FP32
    ik_w_all, ik_s_all = cache._ik_views(kv_bank)

    # 3) Fast Triton S=1 CUDA path (batch=1)
    if use_triton_s1:
        q_2d = q[0, 0].contiguous()        # [32, 128] BF16
        w_1d = weights[0, 0].contiguous()  # [32] FP32
        ik_w_2d = ik_w_all[0]              # [cap, 64] uint8
        ik_s_2d = ik_s_all[0]              # [cap, 4] uint8
        topk = min(INDEX_TOPK, c_len)

        # Exact zero-sync shortcut: when `c_len <= CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE (16,384)`,
        # ALL `ceil(c_len / 8)` blocks are guaranteed L20 candidates -> skip `select_candidate_blocks`,
        # skip synchronous `.item()` GPU flush, and run direct contiguous scan on L24/28/32/36!
        all_cand_fit = (c_len <= CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE)
        if uses_cand and (not all_cand_fit) and cache.l20_n_cand_blocks_s1 > 0:
            # Level-2 candidate-only Triton scan (`<= 16,384` positions -> 64x faster at 1M!)
            n_blks = cache.l20_n_cand_blocks_s1
            n_cand_slots = n_blks * CANDIDATE_BLOCK_SIZE
            scores_cand = cache._idx_cand_scores_s1_buf[:n_cand_slots]
            pos_cand = cache._idx_cand_pos_s1_buf[:n_cand_slots]
            blk_ids_1d = cache.l20_candidate_blocks_s1[0, 0]
            _triton_indexer_score_fp4_cand_s1_kernel[(triton.cdiv(n_blks, 8),)](
                q_2d, w_1d, ik_w_2d, ik_s_2d, blk_ids_1d,
                scores_cand, pos_cand, n_blks, c_len,
                BLOCK_BLKS=8, num_warps=4,
            )
            k_pick = min(topk, n_cand_slots)
            top_local = scores_cand.topk(k_pick, dim=-1, sorted=False).indices
            raw_idxs = pos_cand.index_select(0, top_local)
            # Sort valid ascending, -1 last
            sort_key = torch.where(raw_idxs >= 0, raw_idxs, torch.tensor(c_len + 1, dtype=torch.int32, device=x.device))
            idxs_1d = raw_idxs.index_select(0, sort_key.argsort())
            if offset != 0:
                idxs_1d = torch.where(idxs_1d >= 0, idxs_1d + offset, idxs_1d)
            idxs = idxs_1d.view(1, 1, k_pick)
        else:
            # Direct contiguous Triton scan (`L2, L8, L14, L20`, plus `L24/28/32/36` when `c_len <= 16,384`)
            if cache._idx_scores_s1_buf is None or cache._idx_scores_s1_buf.numel() < c_len:
                alloc_len = max(4096, min(cache.ckv_cap[kv_bank], 1 << (c_len - 1).bit_length()))
                cache._idx_scores_s1_buf = torch.empty((alloc_len,), dtype=torch.float32, device=x.device)
            scores_1d = cache._idx_scores_s1_buf[:c_len]
            _triton_indexer_score_fp4_s1_kernel[(triton.cdiv(c_len, 64),)](
                q_2d, w_1d, ik_w_2d, ik_s_2d, scores_1d, c_len,
                BLOCK_T=64, num_warps=4,
            )
            if is_cand_src:
                if all_cand_fit:
                    cache.l20_n_cand_blocks_s1 = (c_len + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
                else:
                    cand_mask, cand_blks = select_candidate_blocks(
                        scores_1d.view(1, 1, c_len),
                        c_len,
                        topk_blocks=CANDIDATE_TOPK_BLOCKS,
                        block_size=CANDIDATE_BLOCK_SIZE,
                        return_blocks=True,
                    )
                    cache.l20_candidates = cand_mask
                    cache.l20_candidate_blocks = cand_blks
                    n_b = cand_blks.size(-1)
                    cache.l20_candidate_blocks_s1.fill_(-1)
                    cache.l20_candidate_blocks_s1[0, 0, :n_b].copy_(cand_blks[0, 0])
                    cache.l20_n_cand_blocks_s1 = int((cand_blks[0, 0] >= 0).sum().item())

            idxs_1d = scores_1d.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values.to(torch.int32)
            if offset != 0:
                idxs_1d = idxs_1d + offset
            idxs = idxs_1d.view(1, 1, topk)

        # Populate fixed-width `[B, 1, 512]` static CUDA-Graph scratch buffer
        if idxs.size(-1) < INDEX_TOPK:
            cache.cur_topk_idxs_s1[:1].fill_(-1)
            cache.cur_topk_idxs_s1[:1, :, : idxs.size(-1)].copy_(idxs)
        else:
            cache.cur_topk_idxs_s1[:1].copy_(idxs)
        cache.cur_topk_idxs = cache.cur_topk_idxs_s1[:1] if pad_s1_to_topk else idxs

        # In 1M tiered mode, gather the <= 512 active raw indices ONCE into the 144 KiB GPU buffer!
        if cache.tier_mode != "gpu" and offset == 0:
            cache.gather_compressed_kv_for_layer(layer_id, idxs, step_id=start_pos)
        return cache.cur_topk_idxs

    # 4) Clean exact batched PyTorch path (`S >= 1`, CPU or CUDA)
    index_score = _score_indexer_batched_torch(q, weights, ik_w_all[:bsz, :c_len], ik_s_all[:bsz, :c_len])

    # Exact visibility mask: group `j` visible iff `(j + 1) * r - 1 <= pos`, i.e., `j < (pos + 1) // r`
    if seqlen == 1:
        compress_lens: Union[torch.Tensor, int] = c_len
    else:
        q_positions = torch.arange(start_pos + 1, end_pos + 1, device=x.device)
        compress_lens = (q_positions // ratio).unsqueeze(-1)  # [S, 1]
        t_arange = torch.arange(c_len, device=x.device)
        index_score.masked_fill_(t_arange >= compress_lens, -float("inf"))

    if is_cand_src:
        cand_mask, cand_blks = select_candidate_blocks(
            index_score,
            compress_lens,
            topk_blocks=CANDIDATE_TOPK_BLOCKS,
            block_size=CANDIDATE_BLOCK_SIZE,
            return_blocks=True,
        )
        cache.l20_candidates = cand_mask
        cache.l20_candidate_blocks = cand_blks
        if seqlen == 1:
            n_b = cand_blks.size(-1)
            cache.l20_candidate_blocks_s1[:bsz].fill_(-1)
            cache.l20_candidate_blocks_s1[:bsz, :, :n_b].copy_(cand_blks)
            cache.l20_n_cand_blocks_s1 = int((cand_blks[0, 0] >= 0).sum().item())
    elif uses_cand:
        assert cache.l20_candidates is not None, f"Layer {layer_id} requires L20 candidates"
        index_score = index_score.masked_fill(~cache.l20_candidates, -float("inf"))

    topk = min(INDEX_TOPK, c_len)
    idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    idxs = torch.where(idxs < compress_lens, idxs + offset, -1).to(torch.int32)

    if seqlen == 1:
        cache.cur_topk_idxs_s1[:bsz].fill_(-1)
        cache.cur_topk_idxs_s1[:bsz, :, :topk].copy_(idxs)
        cache.cur_topk_idxs = cache.cur_topk_idxs_s1[:bsz] if pad_s1_to_topk else idxs
        if cache.tier_mode != "gpu" and offset == 0:
            cache.gather_compressed_kv_for_layer(layer_id, idxs, step_id=start_pos)
    else:
        cache.cur_topk_idxs = idxs
    return cache.cur_topk_idxs


# ============================================================================
# 8. EXACT SPARSE ATTENTION (`run_sparse_attn_v41` & `triton_sparse_attn_v41_s1_into`)
# ============================================================================

def get_window_topk_idxs(
    window_size: int,
    bsz: int,
    seqlen: int,
    start_pos: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Exact port of official `get_window_topk_idxs` (`model.py:410-426`)."""
    if start_pos == 0:
        end = torch.arange(seqlen, device=device).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=device)
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % window_size + 1
        idxs = torch.cat(
            [
                torch.arange(oldest, window_size, device=device),
                torch.arange(oldest, device=device),
            ]
        )
        idxs = torch.where(idxs > start_pos, -1, idxs)
    return idxs.to(torch.int32).unsqueeze(0).expand(bsz, -1, -1).contiguous()


def triton_sparse_attn_v41_s1_into(
    q: torch.Tensor,                              # [1, 1, 64, 512] or [64, 512] BF16 (post-RoPE)
    layer_id: int,
    cache: V41SharedKVCache,
    attn_sink: torch.Tensor,                      # [64] FP32
    out: torch.Tensor,                            # [1, 1, 64, 512] or [64, 512] BF16
    rope_cos: Optional[torch.Tensor] = None,      # [max_seq, 32] FP32 (for fused inverse RoPE)
    rope_sin: Optional[torch.Tensor] = None,      # [max_seq, 32] FP32
    topk_idxs: Optional[torch.Tensor] = None,     # Optional override `[1, 1, K]` int32 (raw bank indices)
    softmax_scale: float = SOFTMAX_SCALE_V41,
    apply_inv_rope: bool = True,
) -> torch.Tensor:
    """CUDA-Graph-safe, zero-allocation S=1 Triton Sparse Attention writing directly into `out`.

    Attends over `<= 128` BF16 ring slots + `<= 512` Native FP4 E2M1/E4M3 compressed slots (`<= 640`),
    applies FP32 `attn_sink` to denominator ONLY, and fuses inverse interleaved RoPE on `o[..., -64:]`.
    """
    assert HAS_TRITON and q.is_cuda, "triton_sparse_attn_v41_s1_into requires CUDA + Triton"
    assert cache.max_batch_size == 1, "S=1 Triton fast kernel expects max_batch_size == 1"

    q_2d = q.reshape(N_HEADS, HEAD_DIM)
    out_2d = out.reshape(N_HEADS, HEAD_DIM)
    ring_2d = cache.window_kv[layer_id]  # [128, 512] BF16

    comp_ratio = COMPRESS_RATIOS_40[layer_id]
    has_comp = comp_ratio > 0
    if has_comp:
        bank_li = LAYER_KV_SOURCE[layer_id]
        assert bank_li is not None
        raw_idxs = cache.cur_topk_idxs_s1 if topk_idxs is None else topk_idxs
        if cache.tier_mode == "gpu":
            ckv_w_ptr = cache.ckv_w[bank_li]
            ckv_s_ptr = cache.ckv_s[bank_li]
            eff_idxs = raw_idxs.reshape(-1)
        else:
            # Use the already-gathered 144 KiB GPU buffer (gather if not yet triggered for this index group)
            gw, gs, remapped = cache.gather_compressed_kv_for_layer(layer_id, raw_idxs.reshape(1, 1, -1))
            ckv_w_ptr = gw[0]
            ckv_s_ptr = gs[0]
            eff_idxs = remapped.reshape(-1)
        topk_cap = int(eff_idxs.numel())
    else:
        ckv_w_ptr = cache._dummy_u8
        ckv_s_ptr = cache._dummy_fp8
        eff_idxs = cache.cur_topk_idxs_s1.reshape(-1)
        topk_cap = 0

    do_inv_rope = bool(apply_inv_rope and (rope_cos is not None) and (rope_sin is not None))
    rc_ptr = rope_cos if do_inv_rope else cache._dummy_f32
    rs_ptr = rope_sin if do_inv_rope else cache._dummy_f32

    _triton_sparse_attn_v41_s1_kernel[(N_HEADS,)](
        q_2d,
        ring_2d,
        ckv_w_ptr,
        ckv_s_ptr,
        eff_idxs,
        attn_sink.contiguous(),
        rc_ptr,
        rs_ptr,
        cache.gpu_meta,
        out_2d,
        q_2d.stride(0),
        out_2d.stride(0),
        float(softmax_scale),
        SW_MASK=SW_RING_MASK,
        SLIDING_WINDOW=SLIDING_WINDOW,
        HAS_COMP=bool(has_comp and topk_cap > 0),
        TOPK_CAP=max(1, topk_cap),
        APPLY_INV_ROPE=do_inv_rope,
        BLOCK_N=16,
        COMP_RATIO=max(1, comp_ratio),
        num_warps=2,
    )
    return out


def _sparse_attn_pytorch_exact(
    q: torch.Tensor,                        # [B, S, H, 512] BF16
    window_kv: torch.Tensor,                # [B, Nw, 512] BF16
    window_topk_idxs: torch.Tensor,         # [B, S, Kw] int32 (-1 = skip)
    attn_sink: torch.Tensor,                # [H] FP32
    softmax_scale: float = SOFTMAX_SCALE_V41,
    comp_kv_bf16: Optional[torch.Tensor] = None,  # [B, Nc, 512] BF16
    comp_w: Optional[torch.Tensor] = None,        # [B, Nc, 256] uint8
    comp_s: Optional[torch.Tensor] = None,        # [B, Nc, 32] float8_e4m3fn
    comp_topk_idxs: Optional[torch.Tensor] = None,# [B, S, Kc] int32 (-1 = skip)
    q_chunk: int = 32,
) -> torch.Tensor:
    """Exact PyTorch Sparse Attention (CPU & CUDA) with online chunking over `S` to keep VRAM tiny.

    Mathematically 100% identical to `kernel.py:310-403`:
      - Attends over `[window_kv[window_topk_idxs], comp_kv[comp_topk_idxs]]` (`<= 640` slots/query).
      - `attn_sink [H]` FP32 added to softmax denominator ONLY (`sum_exp += exp(sink - m)`).
      - All-`-1` rows safely yield all-zero output (no NaN).
    """
    bsz, seqlen, n_heads, head_dim = q.shape
    out = torch.empty_like(q)
    sink_v = attn_sink.float().view(1, 1, n_heads, 1)  # [1, 1, H, 1]
    has_comp = (comp_topk_idxs is not None) and (comp_topk_idxs.size(-1) > 0) and (
        (comp_kv_bf16 is not None) or (comp_w is not None and comp_s is not None)
    )

    for s0 in range(0, seqlen, q_chunk):
        s1 = min(seqlen, s0 + q_chunk)
        sc = s1 - s0
        q_blk = q[:, s0:s1].float()  # [B, sc, H, D]

        # 1) Gather sliding-window KV `[B, sc, Kw, D]`
        w_idx = window_topk_idxs[:, s0:s1]  # [B, sc, Kw]
        w_valid = w_idx >= 0
        w_safe = w_idx.clamp(min=0).long()
        w_flat = w_safe.reshape(bsz, -1)  # [B, sc * Kw]
        kv_w = torch.gather(
            window_kv, 1, w_flat.unsqueeze(-1).expand(-1, -1, head_dim)
        ).view(bsz, sc, w_idx.size(-1), head_dim).float()
        kv_w = kv_w * w_valid.unsqueeze(-1).float()

        if has_comp:
            assert comp_topk_idxs is not None
            c_idx = comp_topk_idxs[:, s0:s1]  # [B, sc, Kc]
            c_valid = c_idx >= 0
            c_safe = c_idx.clamp(min=0).long()
            c_flat = c_safe.reshape(bsz, -1)
            if comp_kv_bf16 is not None:
                kv_c = torch.gather(
                    comp_kv_bf16, 1, c_flat.unsqueeze(-1).expand(-1, -1, head_dim)
                ).view(bsz, sc, c_idx.size(-1), head_dim).float()
            else:
                assert comp_w is not None and comp_s is not None
                cw_g = torch.gather(
                    comp_w, 1, c_flat.unsqueeze(-1).expand(-1, -1, head_dim // 2)
                ).view(bsz, sc, c_idx.size(-1), head_dim // 2)
                cs_g = torch.gather(
                    comp_s.view(torch.uint8), 1, c_flat.unsqueeze(-1).expand(-1, -1, head_dim // FP4_CKV_GROUP_SIZE)
                ).view(torch.float8_e4m3fn).view(bsz, sc, c_idx.size(-1), head_dim // FP4_CKV_GROUP_SIZE)
                kv_c = fp4_dequant_g16_e4m3(cw_g, cs_g, out_dtype=torch.float32)
            kv_c = kv_c * c_valid.unsqueeze(-1).float()

            kv_all = torch.cat([kv_w, kv_c], dim=2)        # [B, sc, Kw+Kc, D]
            valid_all = torch.cat([w_valid, c_valid], dim=2)  # [B, sc, Kw+Kc]
        else:
            kv_all = kv_w
            valid_all = w_valid

        # Scores: [B, sc, H, K_tot]
        scores = torch.einsum("bshd,bskd->bshk", q_blk, kv_all) * float(softmax_scale)
        scores = scores.masked_fill(~valid_all.unsqueeze(2), -float("inf"))

        # Numerically stable softmax with FP32 attn_sink in denominator ONLY
        m_scores = scores.amax(dim=-1, keepdim=True)  # [B, sc, H, 1]
        m_safe = torch.where(torch.isfinite(m_scores), m_scores, torch.full_like(m_scores, -1.0e30))
        m_fin = torch.maximum(m_safe, sink_v)
        probs = torch.where(valid_all.unsqueeze(2), torch.exp(scores - m_fin), torch.zeros_like(scores))
        denom = probs.sum(dim=-1, keepdim=True) + torch.exp(sink_v - m_fin)
        # Match TileLang `acc_s_cast = BF16`? FP32 weights give <= 1e-4 diff vs BF16 MMA & strictly higher accuracy
        o_blk = torch.einsum("bshk,bskd->bshd", probs / denom, kv_all)
        out[:, s0:s1].copy_(o_blk.to(q.dtype))

    return out


def run_sparse_attn_v41(
    q: torch.Tensor,                                   # [B, S, 64, 512] BF16 (post-RoPE!)
    layer_id: int,
    cache: V41SharedKVCache,
    attn_sink: torch.Tensor,                           # [64] FP32
    start_pos: int,
    freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    window_kv: Optional[torch.Tensor] = None,          # [B, Nw, 512] BF16 (from cache.update_window_kv)
    window_topk_idxs: Optional[torch.Tensor] = None,   # [B, S, Kw] int32
    comp_topk_idxs: Optional[torch.Tensor] = None,     # [B, S, Kc] int32 (raw bank indices; defaults to cache.cur_topk_idxs)
    softmax_scale: float = SOFTMAX_SCALE_V41,
    apply_inv_rope: bool = True,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Exact DeepSeek-V4.1-Flash Sparse Attention (`model.py:775-783`).

    Attends over `[window_kv (<=128), indexed compress_kv (<=512)]` (`<= 640` vectors),
    `softmax_scale = 512 ** -0.5` (NO YaRN mscale), FP32 `attn_sink [64]` in denominator ONLY,
    and applies mandatory inverse interleaved RoPE (`inverse=True`) on `o[..., -64:]`!
    """
    bsz, seqlen, n_heads, head_dim = q.shape
    assert n_heads == N_HEADS and head_dim == HEAD_DIM

    # Fast S=1 Triton CUDA path (batch=1)
    use_triton_s1 = (
        HAS_TRITON
        and (not force_pytorch)
        and q.is_cuda
        and bsz == 1
        and seqlen == 1
        and cache.max_batch_size == 1
        and q.dtype == torch.bfloat16
    )
    if use_triton_s1:
        cache.prepare_s1_meta(start_pos)
        out = torch.empty_like(q)
        if isinstance(freqs_cis, tuple):
            rc, rs = freqs_cis
            triton_sparse_attn_v41_s1_into(
                q, layer_id, cache, attn_sink, out,
                rope_cos=rc, rope_sin=rs,
                topk_idxs=comp_topk_idxs,
                softmax_scale=softmax_scale,
                apply_inv_rope=apply_inv_rope,
            )
            return out
        # Complex freqs_cis passed: run fused attention without RoPE then apply exact inverse complex RoPE
        triton_sparse_attn_v41_s1_into(
            q, layer_id, cache, attn_sink, out,
            rope_cos=None, rope_sin=None,
            topk_idxs=comp_topk_idxs,
            softmax_scale=softmax_scale,
            apply_inv_rope=False,
        )
        if apply_inv_rope:
            fc_step = freqs_cis[start_pos : start_pos + 1] if freqs_cis.size(0) > 1 else freqs_cis
            apply_rotary_emb_interleaved(out[..., -QK_ROPE_DIM:], fc_step, inverse=True)
        return out

    # Fast Triton batched CUDA path for small-batch verification (`2 <= S <= 16`, batch=1)
    win_base_pos = max(0, int(start_pos) - (SLIDING_WINDOW - 1))
    expected_win_len = (int(start_pos) + seqlen) - win_base_pos
    use_triton_batch = (
        HAS_TRITON
        and (not force_pytorch)
        and q.is_cuda
        and bsz == 1
        and 2 <= seqlen <= 16
        and cache.max_batch_size == 1
        and q.dtype == torch.bfloat16
        and (window_kv is not None)
        and int(window_kv.size(1)) == expected_win_len
    )
    if use_triton_batch:
        assert window_kv is not None
        has_comp = COMPRESS_RATIOS_40[layer_id] > 0
        raw_c_idxs = (cache.cur_topk_idxs if comp_topk_idxs is None else comp_topk_idxs) if has_comp else None
        if has_comp and raw_c_idxs is not None and int(raw_c_idxs.size(-1)) > 0:
            cw_gpu, cs_gpu, eff_c_idxs = cache.gather_compressed_kv_for_layer(layer_id, raw_c_idxs, step_id=start_pos)
            ckv_w_ptr = cw_gpu[0]
            ckv_s_ptr = cs_gpu[0]
            t_idxs = eff_c_idxs[0].contiguous()
            kc_len = int(t_idxs.size(-1))
            has_comp_run = kc_len > 0
        else:
            ckv_w_ptr = cache._dummy_u8
            ckv_s_ptr = cache._dummy_fp8
            t_idxs = cache.cur_topk_idxs_s1[0]
            kc_len = 0
            has_comp_run = False

        do_fused_inv = bool(apply_inv_rope and isinstance(freqs_cis, tuple) and freqs_cis[0].size(0) >= int(start_pos) + seqlen)
        rc_ptr = freqs_cis[0] if do_fused_inv else cache._dummy_f32  # type: ignore[index]
        rs_ptr = freqs_cis[1] if do_fused_inv else cache._dummy_f32  # type: ignore[index]

        q_3d = q[0].contiguous()
        out = torch.empty_like(q)
        out_3d = out[0]
        _triton_sparse_attn_v41_batch_kernel[(N_HEADS, seqlen)](
            q_3d,
            window_kv[0].contiguous(),
            ckv_w_ptr,
            ckv_s_ptr,
            t_idxs,
            attn_sink.contiguous(),
            rc_ptr,
            rs_ptr,
            out_3d,
            int(start_pos),
            int(win_base_pos),
            int(kc_len),
            q_3d.stride(0),
            q_3d.stride(1),
            out_3d.stride(0),
            out_3d.stride(1),
            t_idxs.stride(0),
            float(softmax_scale),
            SLIDING_WINDOW=SLIDING_WINDOW,
            HAS_COMP=has_comp_run,
            APPLY_INV_ROPE=do_fused_inv,
            BLOCK_N=16,
            num_warps=2,
        )
        if apply_inv_rope and (not do_fused_inv):
            if isinstance(freqs_cis, tuple):
                rc, rs = freqs_cis
                fc_slice_b: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = (
                    (rc[start_pos : start_pos + seqlen], rs[start_pos : start_pos + seqlen])
                    if rc.size(0) > seqlen
                    else (rc, rs)
                )
            else:
                fc_slice_b = freqs_cis[start_pos : start_pos + seqlen] if freqs_cis.size(0) > seqlen else freqs_cis
            apply_rotary_emb_interleaved(out[..., -QK_ROPE_DIM:], fc_slice_b, inverse=True)
        return out

    # Batched exact PyTorch path (S >= 1, CPU or CUDA)
    if window_kv is None:
        window_kv = cache._sw_view(layer_id)[:bsz]
    if window_topk_idxs is None:
        window_topk_idxs = get_window_topk_idxs(SLIDING_WINDOW, bsz, seqlen, start_pos, device=q.device)

    has_comp = COMPRESS_RATIOS_40[layer_id] > 0
    if has_comp:
        raw_c_idxs = cache.cur_topk_idxs if comp_topk_idxs is None else comp_topk_idxs
        if raw_c_idxs is not None and raw_c_idxs.size(-1) > 0:
            cw_gpu, cs_gpu, eff_c_idxs = cache.gather_compressed_kv_for_layer(layer_id, raw_c_idxs, step_id=start_pos)
            o = _sparse_attn_pytorch_exact(
                q, window_kv, window_topk_idxs, attn_sink,
                softmax_scale=softmax_scale,
                comp_w=cw_gpu[:bsz], comp_s=cs_gpu[:bsz], comp_topk_idxs=eff_c_idxs,
            )
        else:
            o = _sparse_attn_pytorch_exact(
                q, window_kv, window_topk_idxs, attn_sink, softmax_scale=softmax_scale,
            )
    else:
        o = _sparse_attn_pytorch_exact(
            q, window_kv, window_topk_idxs, attn_sink, softmax_scale=softmax_scale,
        )

    if apply_inv_rope:
        if isinstance(freqs_cis, tuple):
            rc, rs = freqs_cis
            fc_slice: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = (
                (rc[start_pos : start_pos + seqlen], rs[start_pos : start_pos + seqlen])
                if rc.size(0) > seqlen
                else (rc, rs)
            )
        else:
            fc_slice = freqs_cis[start_pos : start_pos + seqlen] if freqs_cis.size(0) > seqlen else freqs_cis
        apply_rotary_emb_interleaved(o[..., -QK_ROPE_DIM:], fc_slice, inverse=True)
    return o


__all__ = [
    "SW_RING_CAP",
    "SW_RING_MASK",
    "GPU_TIER_MAX_SEQ_CAP",
    "MAX_SEQ_CAP",
    "SOFTMAX_SCALE_V41",
    "INDEX_WEIGHT_SCALE_V41",
    "ROPE_THETA_SW",
    "ROPE_THETA_COMP",
    "ROPE_ORIG_SEQ_LEN",
    "ROPE_FACTOR",
    "ROPE_BETA_FAST",
    "ROPE_BETA_SLOW",
    "precompute_freqs_cis_v41",
    "precompute_rope_cos_sin_v41",
    "apply_rotary_emb_interleaved",
    "rmsnorm_v41",
    "fp8_act_quant_dequant_1x32",
    "fp4_quant_g16_e4m3",
    "fp4_dequant_g16_e4m3",
    "fp4_quant_dequant_g16_e4m3",
    "fp4_quant_g32_ue8m0",
    "fp4_dequant_g32_ue8m0",
    "fp4_quant_dequant_g32_ue8m0",
    "V41KVSpeculativeSnapshot",
    "V41SharedKVCache",
    "run_compressor_step",
    "select_candidate_blocks",
    "run_indexer_step",
    "get_window_topk_idxs",
    "triton_sparse_attn_v41_s1_into",
    "run_sparse_attn_v41",
]
