"""V4.1 High-Bandwidth Triton Kernels for Native FP8 ([32, 32] & [128, 128] UE8M0),
Half-Split Packed INT4 Group-128, Group-128 INT8, Fused GPU Shared Experts, and
HyperConnection Writeback.

Key V4.1 upgrades:
  1. Native `[32, 32]` block-scaled `float8_e4m3fn` with `uint8` `F8_E8M0` scales (`sc_u8`),
     inline `_ue8m0_u8_to_f32` bitcast handling `0` and `255` cleanly, and automatic block-size
     detection `(bn, bk) = (N // sn, K // sk)` so both `[32, 32]` and `[128, 128]` work seamlessly.
  2. Coalesced `BLOCK_K = 128` pre-scaled-X Triton S=1 GEMV kernels for `[32, 32]` UE8M0
     (`_fp8_b32_gemv_s1_kernel`, `_fp8_b32_gemv_s1_f32in_kernel`,
     `_fp8_b32_shared_gate_up_swiglu_s1_kernel`) plus fast zero-FP32-alloc tiled dequant `S > 1`
     batch GEMM (`forward_batch`).
  3. `FastFP8LinearV8` and `FastINT4G128LinearV8` supporting `n_groups=1` AND `n_groups=8`
     (`wo_a [8192, 4096]` = 8 block-diagonal `[1024, 4096]` matrices, `einsum("bsgd,grd->bsgr")`
     flattened to `[..., 8192]`), with zero-alloc `forward_s1_into` and batched `forward_batch`.
  4. `GpuSharedExpertV8` (`H=5120, I=2304`, `mode="fp8"` or `"int4"`) with exact V4.1 asymmetric
     `swiglu_limit=10.0`: `gate = clamp(w1(x), max=10.0)`, `up = clamp(w3(x), -10.0, 10.0)`.
  5. `triton_hc_writeback_sum2` and `triton_hc_writeback` with exact V4.1 `hc_post` transpose
     (`y[j, d] = post[j] * sub[d] + sum_i comb[i, j] * h[i, d]`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from engine.kernels.formats import SWIGLU_LIMIT

_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)


# ============================================================================
# 0. HELPERS: EXACT UE8M0 -> FP32, AUTO-BLOCK DEQUANT, INT4/INT8 QUANTIZERS
# ============================================================================

def _is_u8_scale_dtype(dtype: torch.dtype) -> bool:
    return dtype == torch.uint8 or (_E8M0_DTYPE is not None and dtype == _E8M0_DTYPE)


@triton.jit
def _ue8m0_u8_to_f32(u8):
    """Inline UE8M0 (`uint8` / `float8_e8m0fnu`) -> FP32 `2^(e - 127)` via `(u32 << 23)` bitcast.
    Maps `0` and `255` (NaN/sentinel) cleanly to `0.0` with no signed overflow or NaN/Inf."""
    u32 = u8.to(tl.int32)
    valid = (u32 > 0) & (u32 < 255)
    bits = tl.where(valid, u32, 0).to(tl.int32) << 23
    return bits.to(tl.float32, bitcast=True)


def ue8m0_to_fp32(scale_e8m0: torch.Tensor) -> torch.Tensor:
    """Convert `float8_e8m0fnu` (or raw `uint8`) exponent scales to exact FP32 `2^(e - 127)`.
    Values `0` and `255` map cleanly to `0.0`."""
    if scale_e8m0.dtype == torch.float32:
        return scale_e8m0.contiguous()
    u8 = scale_e8m0.view(torch.uint8).to(torch.int32)
    valid = (u8 > 0) & (u8 < 255)
    bits = torch.where(valid, u8, torch.zeros_like(u8)) << 23
    return bits.view(torch.float32).contiguous()


def infer_fp8_block_size(w_fp8: torch.Tensor, scale: torch.Tensor) -> Tuple[int, int]:
    """Auto-detect FP8 weight scale block size `(bn, bk) = (N // sn, K // sk)`."""
    if w_fp8.ndim != 2 or scale.ndim != 2:
        raise ValueError(f"Expected 2D weight & scale, got {tuple(w_fp8.shape)} and {tuple(scale.shape)}")
    N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    sn, sk = int(scale.shape[0]), int(scale.shape[1])
    if sn <= 0 or sk <= 0 or (N % sn) != 0 or (K % sk) != 0:
        raise ValueError(f"Incompatible FP8 shape {(N, K)} and scale shape {(sn, sk)}")
    return N // sn, K // sk


def dequant_fp8_block_to_fp32(w_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Exact dequantization of `[N, K]` `float8_e4m3fn` with `[N//bn, K//bk]` UE8M0 or FP32 scales.
    Auto-detects `(bn, bk)` so both `[32, 32]` and `[128, 128]` work seamlessly."""
    N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    bn, bk = infer_fp8_block_size(w_fp8, scale)
    sc_f32 = scale if scale.dtype == torch.float32 else ue8m0_to_fp32(scale)
    wf = w_fp8.view(torch.float8_e4m3fn).to(torch.float32).view(N // bn, bn, K // bk, bk)
    wf = wf * sc_f32[:, None, :, None]
    return wf.reshape(N, K)


def dequant_fp8_b128_to_fp32(w_fp8: torch.Tensor, scale_f32: torch.Tensor) -> torch.Tensor:
    """Backwards-compatible alias delegating to auto-block `dequant_fp8_block_to_fp32`."""
    return dequant_fp8_block_to_fp32(w_fp8, scale_f32)


@triton.jit
def _fp8_block_dequant_kernel(
    w_ptr,          # [N, K] float8_e4m3fn
    sc_ptr,         # [N // BN_SCALE, K // BK_SCALE] uint8 or float32
    out_ptr,        # [N, K] bf16 / fp16 / fp32
    N,
    K: tl.constexpr,
    N_BLK_K: tl.constexpr,
    BN_SCALE: tl.constexpr,
    BK_SCALE: tl.constexpr,
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fast coalesced tiled FP8 block dequantization directly into output dtype (zero FP32 matrix alloc)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_n = offs_n < N
    mask_k = offs_k < K
    mask = mask_n[:, None] & mask_k[None, :]

    w_tile = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)

    sb_row = (pid_n * BLOCK_N) // BN_SCALE
    sb_col = offs_k // BK_SCALE
    sc_raw = tl.load(sc_ptr + sb_row * N_BLK_K + sb_col, mask=mask_k, other=0)
    if IS_U8_SCALE:
        sc_f32 = _ue8m0_u8_to_f32(sc_raw)
    else:
        sc_f32 = sc_raw.to(tl.float32)

    out_tile = w_tile * sc_f32[None, :]
    tl.store(out_ptr + offs_n[:, None] * K + offs_k[None, :], out_tile.to(out_ptr.dtype.element_ty), mask=mask)


def dequant_fp8_block_to_dtype(
    w_fp8: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast GPU tiled dequantization of `[N, K]` FP8 (`[32, 32]` or `[128, 128]`) directly to `dtype`."""
    N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    bn, bk = infer_fp8_block_size(w_fp8, scale)
    if not w_fp8.is_cuda or bn not in (32, 128) or bk not in (32, 128):
        res = dequant_fp8_block_to_fp32(w_fp8, scale).to(dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res
    is_u8 = _is_u8_scale_dtype(scale.dtype)
    sc_buf = scale.view(torch.uint8).contiguous() if is_u8 else scale.to(torch.float32).contiguous()
    if out is None:
        out = torch.empty((N, K), dtype=dtype, device=w_fp8.device)
    block_n = 32  # divides both 32 and 128
    block_k = 128
    grid = (triton.cdiv(N, block_n), triton.cdiv(K, block_k))
    _fp8_block_dequant_kernel[grid](
        w_fp8.view(torch.float8_e4m3fn),
        sc_buf,
        out,
        N,
        K=K,
        N_BLK_K=K // bk,
        BN_SCALE=bn,
        BK_SCALE=bk,
        IS_U8_SCALE=is_u8,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out


def quantize_weight_int4_g128(
    w_fp32_or_fp8: torch.Tensor,
    scale_f32: Optional[torch.Tensor] = None,
    symmetric: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` weight (BF16/FP32 or FP8 + `[32, 32]`/`[128, 128]` UE8M0/FP32 scale)
    into half-split packed `uint8 [N, K//2]` plus `[N, K//128]` FP16 `sc` and `zp` such that
    `w ~= q * sc + zp` (`q in 0..15`).
    Half-split packing per 128-elem group (64 bytes):
      byte[j] low nibble  = elem[j]      (j in 0..63)
      byte[j] high nibble = elem[j + 64] (j in 0..63)
    """
    dev = device or w_fp32_or_fp8.device
    N, K = int(w_fp32_or_fp8.shape[0]), int(w_fp32_or_fp8.shape[1])
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    n_grp = K // 128

    w_q = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
    sc_out = torch.empty((N, n_grp), dtype=torch.float16, device=dev)
    zp_out = torch.empty((N, n_grp), dtype=torch.float16, device=dev)

    bn = 128
    if scale_f32 is not None:
        bn, _ = infer_fp8_block_size(w_fp32_or_fp8, scale_f32)

    # Row chunk aligned to both 128 and bn to keep peak temp VRAM < 48 MB
    chunk = 2048
    if chunk % bn != 0:
        chunk = ((chunk + bn - 1) // bn) * bn

    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        if scale_f32 is not None:
            assert (r0 % bn == 0) and ((r1 - r0) % bn == 0), (
                f"Chunk [{r0}:{r1}] must align to FP8 scale block bn={bn}"
            )
            s_blk = scale_f32[r0 // bn : r1 // bn].to(dev)
            wf = dequant_fp8_block_to_fp32(w_fp32_or_fp8[r0:r1].to(dev), s_blk)
        else:
            wf = w_fp32_or_fp8[r0:r1].to(device=dev, dtype=torch.float32)

        wg = wf.view(r1 - r0, n_grp, 128)
        if symmetric:
            amax = wg.abs().amax(dim=-1).clamp(min=1e-12)
            s = (amax / 7.0).to(torch.float16)
            sf = s.float().clamp(min=1e-12)
            q_s = torch.clamp(torch.round(wg / sf.unsqueeze(-1)), -7, 7)
            q = (q_s + 8.0).to(torch.uint8)
            z = (-8.0 * sf).to(torch.float16)
        else:
            wmin = wg.amin(dim=-1)
            wmax = wg.amax(dim=-1)
            rng = (wmax - wmin).clamp(min=1e-12)
            s = (rng / 15.0).to(torch.float16)
            sf = s.float().clamp(min=1e-12)
            z = wmin.to(torch.float16)
            zf = z.float()
            q = torch.clamp(torch.round((wg - zf.unsqueeze(-1)) / sf.unsqueeze(-1)), 0, 15).to(torch.uint8)

        packed = (q[:, :, :64] & 0x0F) | ((q[:, :, 64:] & 0x0F) << 4)
        w_q[r0:r1] = packed.reshape(r1 - r0, K // 2)
        sc_out[r0:r1] = s
        zp_out[r0:r1] = z

    return w_q.contiguous(), sc_out.contiguous(), zp_out.contiguous()


def quantize_weight_int8_g128(
    w_bf16: torch.Tensor,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16/FP32 weight -> group-128 `int8 [N, K]` + FP16 `[N, K//128]` scales."""
    dev = device or w_bf16.device
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    assert K % 128 == 0
    n_grp = K // 128
    w_q = torch.empty((N, K), dtype=torch.int8, device=dev)
    sc_out = torch.empty((N, n_grp), dtype=torch.float16, device=dev)
    chunk = 4096
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        wf = w_bf16[r0:r1].to(device=dev, dtype=torch.float32).view(r1 - r0, n_grp, 128)
        amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
        sc = (amax / 127.0).to(torch.float16)
        sf = sc.float().clamp(min=1e-12)
        q = torch.clamp(torch.round(wf / sf.unsqueeze(-1)), -127, 127).to(torch.int8)
        w_q[r0:r1] = q.reshape(r1 - r0, K)
        sc_out[r0:r1] = sc
    return w_q.contiguous(), sc_out.contiguous()


def dequant_int4_g128_to_bf16(
    w_q: torch.Tensor, sc: torch.Tensor, zp: torch.Tensor
) -> torch.Tensor:
    """Fast GPU dequantization of half-split packed INT4 g128 -> BF16 `[N, K]` (for `S > 1`)."""
    N, half_K = int(w_q.shape[0]), int(w_q.shape[1])
    n_grp = int(sc.shape[1])
    p = w_q.view(N, n_grp, 64)
    lo = (p & 0x0F).to(torch.float16)
    hi = ((p >> 4) & 0x0F).to(torch.float16)
    q = torch.cat([lo, hi], dim=-1)
    w = q * sc.unsqueeze(-1) + zp.unsqueeze(-1)
    return w.reshape(N, half_K * 2).to(torch.bfloat16)


def dequant_int8_g128_to_bf16(w_q: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    N, K = int(w_q.shape[0]), int(w_q.shape[1])
    n_grp = int(sc.shape[1])
    w = w_q.view(N, n_grp, 128).to(torch.float16) * sc.unsqueeze(-1)
    return w.reshape(N, K).to(torch.bfloat16)


def dequant_int8_g128_to_fp32(w_q: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    N, K = int(w_q.shape[0]), int(w_q.shape[1])
    n_grp = int(sc.shape[1])
    w = w_q.view(N, n_grp, 128).to(torch.float32) * sc.to(torch.float32).unsqueeze(-1)
    return w.reshape(N, K)


# ============================================================================
# 1. NATIVE FP8 [32, 32] UE8M0 COALESCED BLOCK_K=128 PRE-SCALED-X S=1 KERNELS
# ============================================================================

@triton.jit
def _fp8_b32_gemv_s1_kernel(
    x_ptr,          # [G, K] or [K] BF16/FP32
    w_ptr,          # [N, K] float8_e4m3fn
    sc_ptr,         # [N // 32, K // 32] uint8 (UE8M0) or float32
    out_ptr,        # [N] BF16 (or out dtype)
    N,
    K: tl.constexpr,
    N_BLK_K: tl.constexpr,         # K // 32
    N_K128: tl.constexpr,          # cdiv(K, 128)
    EXACT_K128: tl.constexpr,      # (K % 128) == 0
    ROWS_PER_GROUP: tl.constexpr,  # == N for standard linear; == 1024 for wo_a (8 groups)
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,         # divides 32 (4, 8, 16, or 32)
):
    """Coalesced `BLOCK_K = 128` pre-scaled-X S=1 GEMV for native `[32, 32]` FP8 UE8M0 weights!
    All `BLOCK_N` rows share one 32-row scale block `sb_row` and one group `g_id`, so each 128-col
    chunk pre-scales `x` by its 4 block-32 scales in registers and executes a single 128-byte
    coalesced FP8 tile load + reduction per row."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    g_id = (pid_n * BLOCK_N) // ROWS_PER_GROUP
    x_base = x_ptr + g_id * K

    sb_row = (pid_n * BLOCK_N) // 32
    sc_row_ptr = sc_ptr + sb_row * N_BLK_K

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)
    sub_blk = offs_k128 >> 5  # offs_k128 // 32 in {0, 1, 2, 3}

    for gk128 in range(0, N_K128):
        k0 = gk128 * 128
        sb_col = gk128 * 4 + sub_blk
        if EXACT_K128:
            x_v = tl.load(x_base + k0 + offs_k128).to(tl.float32)
            s_raw = tl.load(sc_row_ptr + sb_col)
            if IS_U8_SCALE:
                s_f32 = _ue8m0_u8_to_f32(s_raw)
            else:
                s_f32 = s_raw.to(tl.float32)
            x_scaled = x_v * s_f32
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            k_cols = k0 + offs_k128
            mask_k = k_cols < K
            x_v = tl.load(x_base + k_cols, mask=mask_k, other=0.0).to(tl.float32)
            s_raw = tl.load(sc_row_ptr + sb_col, mask=sb_col < N_BLK_K, other=0)
            if IS_U8_SCALE:
                s_f32 = _ue8m0_u8_to_f32(s_raw)
            else:
                s_f32 = s_raw.to(tl.float32)
            x_scaled = x_v * s_f32
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * K + k_cols[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
        acc += tl.sum(w_tile * x_scaled[None, :], axis=1)

    tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _fp8_b32_gemv_s1_f32in_kernel(
    x_ptr,          # [K] FP32 (direct output of fused SwiGLU -> zero BF16 rounding error)
    w_ptr,          # [N, K] float8_e4m3fn
    sc_ptr,         # [N // 32, K // 32] uint8 (UE8M0) or float32
    out_ptr,        # [N] BF16
    N,
    K: tl.constexpr,
    N_BLK_K: tl.constexpr,
    N_K128: tl.constexpr,
    EXACT_K128: tl.constexpr,
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Coalesced `BLOCK_K = 128` pre-scaled-X FP32-input S=1 GEMV for `[32, 32]` FP8 `shared.w2`."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    sb_row = (pid_n * BLOCK_N) // 32
    sc_row_ptr = sc_ptr + sb_row * N_BLK_K

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)
    sub_blk = offs_k128 >> 5

    for gk128 in range(0, N_K128):
        k0 = gk128 * 128
        sb_col = gk128 * 4 + sub_blk
        if EXACT_K128:
            x_v = tl.load(x_ptr + k0 + offs_k128)
            s_raw = tl.load(sc_row_ptr + sb_col)
            if IS_U8_SCALE:
                s_f32 = _ue8m0_u8_to_f32(s_raw)
            else:
                s_f32 = s_raw.to(tl.float32)
            x_scaled = x_v * s_f32
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            k_cols = k0 + offs_k128
            mask_k = k_cols < K
            x_v = tl.load(x_ptr + k_cols, mask=mask_k, other=0.0)
            s_raw = tl.load(sc_row_ptr + sb_col, mask=sb_col < N_BLK_K, other=0)
            if IS_U8_SCALE:
                s_f32 = _ue8m0_u8_to_f32(s_raw)
            else:
                s_f32 = s_raw.to(tl.float32)
            x_scaled = x_v * s_f32
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * K + k_cols[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
        acc += tl.sum(w_tile * x_scaled[None, :], axis=1)

    tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _fp8_b32_shared_gate_up_swiglu_s1_kernel(
    x_ptr,          # [5120] BF16
    w1_ptr,         # [2304, 5120] float8_e4m3fn
    s1_ptr,         # [72, 160] uint8 (UE8M0) or float32
    w3_ptr,         # [2304, 5120] float8_e4m3fn
    s3_ptr,         # [72, 160] uint8 (UE8M0) or float32
    act_ptr,        # [2304] FP32
    limit,          # float32 (10.0)
    N: tl.constexpr,
    K: tl.constexpr,
    N_BLK_K: tl.constexpr,
    N_K128: tl.constexpr,
    EXACT_K128: tl.constexpr,
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused `[32, 32]` FP8 `SiLU(clamp(w1@x, max=limit)) * clamp(w3@x, -limit, limit)` reading `x` ONCE!
    Exact V4.1 asymmetric SwiGLU clamp: gate upper-only (`max=limit`), up both sides (`[-limit, limit]`)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    sb_row = (pid_n * BLOCK_N) // 32
    s1_row = s1_ptr + sb_row * N_BLK_K
    s3_row = s3_ptr + sb_row * N_BLK_K

    acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)
    sub_blk = offs_k128 >> 5

    for gk128 in range(0, N_K128):
        k0 = gk128 * 128
        sb_col = gk128 * 4 + sub_blk
        if EXACT_K128:
            x_v = tl.load(x_ptr + k0 + offs_k128).to(tl.float32)
            s1_raw = tl.load(s1_row + sb_col)
            s3_raw = tl.load(s3_row + sb_col)
            if IS_U8_SCALE:
                s1_f = _ue8m0_u8_to_f32(s1_raw)
                s3_f = _ue8m0_u8_to_f32(s3_raw)
            else:
                s1_f = s1_raw.to(tl.float32)
                s3_f = s3_raw.to(tl.float32)
            x_s1 = x_v * s1_f
            x_s3 = x_v * s3_f
            w1_t = tl.load(
                w1_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            w3_t = tl.load(
                w3_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            k_cols = k0 + offs_k128
            mask_k = k_cols < K
            x_v = tl.load(x_ptr + k_cols, mask=mask_k, other=0.0).to(tl.float32)
            s1_raw = tl.load(s1_row + sb_col, mask=sb_col < N_BLK_K, other=0)
            s3_raw = tl.load(s3_row + sb_col, mask=sb_col < N_BLK_K, other=0)
            if IS_U8_SCALE:
                s1_f = _ue8m0_u8_to_f32(s1_raw)
                s3_f = _ue8m0_u8_to_f32(s3_raw)
            else:
                s1_f = s1_raw.to(tl.float32)
                s3_f = s3_raw.to(tl.float32)
            x_s1 = x_v * s1_f
            x_s3 = x_v * s3_f
            w1_t = tl.load(
                w1_ptr + offs_n[:, None] * K + k_cols[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w3_t = tl.load(
                w3_ptr + offs_n[:, None] * K + k_cols[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
        acc1 += tl.sum(w1_t * x_s1[None, :], axis=1)
        acc3 += tl.sum(w3_t * x_s3[None, :], axis=1)

    g = tl.where(limit > 0.0, tl.minimum(acc1, limit), acc1)
    g = g * tl.sigmoid(g)
    u = tl.where(limit > 0.0, tl.maximum(tl.minimum(acc3, limit), -limit), acc3)
    act = g * u
    tl.store(act_ptr + offs_n, act, mask=mask_n)


# ============================================================================
# 2. NATIVE FP8 [128, 128] S=1 TRITON GEMV & SHARED KERNELS (SEAMLESS SUPPORT)
# ============================================================================

@triton.jit
def _fp8_b128_gemv_s1_kernel(
    x_ptr,          # [G, K] or [1, K] BF16
    w_ptr,          # [N, K] float8_e4m3fn
    sc_ptr,         # [N // 128, K // 128] uint8 (UE8M0) or FP32
    out_ptr,        # [N] BF16
    N,
    K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    ROWS_PER_GROUP: tl.constexpr,
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """High-bandwidth S=1 native `[128, 128]` FP8 GEMV & grouped GEMV (`w8a32`)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    g_id = (pid_n * BLOCK_N) // ROWS_PER_GROUP
    x_base = x_ptr + g_id * K

    sb_row = (pid_n * BLOCK_N) // 128
    sc_row_ptr = sc_ptr + sb_row * N_GRP_K

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_v = tl.load(x_base + k0 + offs_k128).to(tl.float32)
        s_raw = tl.load(sc_row_ptr + gk)
        if IS_U8_SCALE:
            sc = _ue8m0_u8_to_f32(s_raw)
        else:
            sc = s_raw.to(tl.float32)
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w_tile * x_v[None, :], axis=1) * sc

    tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _fp8_b128_shared_gate_up_swiglu_s1_kernel(
    x_ptr,          # [K] BF16
    w1_ptr, s1_ptr,
    w3_ptr, s3_ptr,
    act_ptr,        # [N] FP32
    limit,
    N: tl.constexpr,
    K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    sb_row = (pid_n * BLOCK_N) // 128
    s1_row = s1_ptr + sb_row * N_GRP_K
    s3_row = s3_ptr + sb_row * N_GRP_K

    acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_v = tl.load(x_ptr + k0 + offs_k128).to(tl.float32)
        s1_raw = tl.load(s1_row + gk)
        s3_raw = tl.load(s3_row + gk)
        if IS_U8_SCALE:
            sc1 = _ue8m0_u8_to_f32(s1_raw)
            sc3 = _ue8m0_u8_to_f32(s3_raw)
        else:
            sc1 = s1_raw.to(tl.float32)
            sc3 = s3_raw.to(tl.float32)
        w1_t = tl.load(
            w1_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        w3_t = tl.load(
            w3_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc1 += tl.sum(w1_t * x_v[None, :], axis=1) * sc1
        acc3 += tl.sum(w3_t * x_v[None, :], axis=1) * sc3

    g = tl.where(limit > 0.0, tl.minimum(acc1, limit), acc1)
    g = g * tl.sigmoid(g)
    u = tl.where(limit > 0.0, tl.maximum(tl.minimum(acc3, limit), -limit), acc3)
    tl.store(act_ptr + offs_n, g * u, mask=mask_n)


@triton.jit
def _fp8_b128_gemv_s1_f32in_kernel(
    x_ptr,          # [K] FP32
    w_ptr,          # [N, K] float8_e4m3fn
    sc_ptr,         # [N // 128, K // 128] uint8 or FP32
    out_ptr,        # [N] BF16
    N,
    K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    sb_row = (pid_n * BLOCK_N) // 128
    sc_row_ptr = sc_ptr + sb_row * N_GRP_K

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)
    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_v = tl.load(x_ptr + k0 + offs_k128)
        s_raw = tl.load(sc_row_ptr + gk)
        if IS_U8_SCALE:
            sc = _ue8m0_u8_to_f32(s_raw)
        else:
            sc = s_raw.to(tl.float32)
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w_tile * x_v[None, :], axis=1) * sc

    tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


# ============================================================================
# 3. PACKED HALF-SPLIT INT4 GROUP-128 & INT8 GROUP-128 S=1 TRITON KERNELS
# ============================================================================

@triton.jit
def _int4_g128_gemv_s1_kernel(
    x_ptr,          # [G, K] BF16/FP32
    wq_ptr,         # [N, K // 2] uint8 (half-split per 128-group)
    sc_ptr,         # [N, K // 128] FP16
    zp_ptr,         # [N, K // 128] FP16
    out_ptr,        # [N] BF16
    N,
    K: tl.constexpr,
    HALF_K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    ROWS_PER_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """High-bandwidth S=1 half-split packed INT4 g128 GEMV & Grouped GEMV (`wo_a`):
      dot(q*s + z, x) = sum_j [ (q_lo[j]*x_lo[j] + q_hi[j]*x_hi[j])*s + z*(x_lo[j] + x_hi[j]) ].
    Zero in-loop reductions (single `tl.sum` after the K loop) + streaming cache eviction hints."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    g_id = (pid_n * BLOCK_N) // ROWS_PER_GROUP
    x_base = x_ptr + g_id * K

    offs_64 = tl.arange(0, 64)
    acc = tl.zeros((BLOCK_N, 64), dtype=tl.float32)

    wq_row_base = wq_ptr + offs_n[:, None] * HALF_K + offs_64[None, :]
    sc_row_base = sc_ptr + offs_n * N_GRP_K
    zp_row_base = zp_ptr + offs_n * N_GRP_K

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_lo = tl.load(x_base + k0 + offs_64, eviction_policy="evict_last").to(tl.float32)
        x_hi = tl.load(x_base + k0 + 64 + offs_64, eviction_policy="evict_last").to(tl.float32)
        x_sum = x_lo + x_hi

        sc = tl.load(sc_row_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp = tl.load(zp_row_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)

        packed = tl.load(
            wq_row_base + gk * 64,
            mask=mask_n[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        w_lo = (packed & 0x0F).to(tl.float32)
        w_hi = (packed >> 4).to(tl.float32)
        acc += (w_lo * x_lo[None, :] + w_hi * x_hi[None, :]) * sc[:, None] + zp[:, None] * x_sum[None, :]

    out_v = tl.sum(acc, axis=1)
    tl.store(out_ptr + offs_n, out_v.to(out_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _int4_g128_gemv_s1_g2_kernel(
    x_ptr,          # [G, K] BF16 or FP32
    wq_ptr,         # [N, K // 2] uint8 (half-split per 128-group; N_GRP_K must be even)
    sc_ptr,         # [N, K // 128] FP16
    zp_ptr,         # [N, K // 128] FP16
    out_ptr,        # [N] BF16
    N,
    K: tl.constexpr,
    HALF_K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    ROWS_PER_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Peak-bandwidth (~95% GDDR6) S=1 half-split packed INT4 g128 GEMV & Grouped GEMV.
    Reads 2 groups = 128 contiguous bytes (256 INT4 weights = 1 full cache line) per row per
    iteration, coalesces `[BLOCK_N, 2]` FP16 scale/zp loads, eliminates all in-loop reductions,
    and executes a single `tl.sum` after the K loop."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    g_id = (pid_n * BLOCK_N) // ROWS_PER_GROUP
    x_base = x_ptr + g_id * K

    offs_g = tl.arange(0, 2)
    offs_64 = tl.arange(0, 64)
    offs_128 = tl.arange(0, 128)
    acc = tl.zeros((BLOCK_N, 2, 64), dtype=tl.float32)

    wq_row_base = wq_ptr + offs_n[:, None] * HALF_K + offs_128[None, :]
    sc_row_base = sc_ptr + offs_n[:, None] * N_GRP_K + offs_g[None, :]
    zp_row_base = zp_ptr + offs_n[:, None] * N_GRP_K + offs_g[None, :]

    for g0 in range(0, N_GRP_K, 2):
        k0 = g0 * 128
        x_lo = tl.load(
            x_base + k0 + offs_g[:, None] * 128 + offs_64[None, :],
            eviction_policy="evict_last",
        ).to(tl.float32)
        x_hi = tl.load(
            x_base + k0 + offs_g[:, None] * 128 + 64 + offs_64[None, :],
            eviction_policy="evict_last",
        ).to(tl.float32)
        x_sum = x_lo + x_hi

        sc = tl.load(sc_row_base + g0, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp = tl.load(zp_row_base + g0, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)

        packed = tl.load(
            wq_row_base + g0 * 64,
            mask=mask_n[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        p3 = tl.reshape(packed, (BLOCK_N, 2, 64))
        w_lo = (p3 & 0x0F).to(tl.float32)
        w_hi = (p3 >> 4).to(tl.float32)
        acc += (
            (w_lo * x_lo[None, :, :] + w_hi * x_hi[None, :, :]) * sc[:, :, None]
            + zp[:, :, None] * x_sum[None, :, :]
        )

    out_v = tl.sum(tl.reshape(acc, (BLOCK_N, 128)), axis=1)
    tl.store(out_ptr + offs_n, out_v.to(out_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _int8_g128_gemv_s1_kernel(
    x_ptr,          # [K] BF16
    wq_ptr,         # [N, K] int8
    sc_ptr,         # [N, K // 128] FP16
    out_ptr,        # [N] BF16
    N,
    K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_v = tl.load(x_ptr + k0 + offs_k128).to(tl.float32)
        sc = tl.load(sc_ptr + offs_n * N_GRP_K + gk, mask=mask_n, other=0.0).to(tl.float32)
        w_tile = tl.load(
            wq_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
            mask=mask_n[:, None],
            other=0,
        ).to(tl.float32)
        acc += tl.sum(w_tile * x_v[None, :], axis=1) * sc

    tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _int4_g128_shared_gate_up_swiglu_s1_kernel(
    x_ptr,          # [5120] BF16
    w1q_ptr, s1_ptr, z1_ptr,
    w3q_ptr, s3_ptr, z3_ptr,
    act_ptr,        # [2304] FP32
    limit,
    N: tl.constexpr,
    K: tl.constexpr,
    HALF_K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_64 = tl.arange(0, 64)
    acc1 = tl.zeros((BLOCK_N, 64), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_N, 64), dtype=tl.float32)

    w1_base = w1q_ptr + offs_n[:, None] * HALF_K + offs_64[None, :]
    w3_base = w3q_ptr + offs_n[:, None] * HALF_K + offs_64[None, :]
    s1_base = s1_ptr + offs_n * N_GRP_K
    z1_base = z1_ptr + offs_n * N_GRP_K
    s3_base = s3_ptr + offs_n * N_GRP_K
    z3_base = z3_ptr + offs_n * N_GRP_K

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_lo = tl.load(x_ptr + k0 + offs_64, eviction_policy="evict_last").to(tl.float32)
        x_hi = tl.load(x_ptr + k0 + 64 + offs_64, eviction_policy="evict_last").to(tl.float32)
        x_sum = x_lo + x_hi

        sc1 = tl.load(s1_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp1 = tl.load(z1_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        p1 = tl.load(w1_base + gk * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        acc1 += (
            ((p1 & 0x0F).to(tl.float32) * x_lo[None, :] + (p1 >> 4).to(tl.float32) * x_hi[None, :]) * sc1[:, None]
            + zp1[:, None] * x_sum[None, :]
        )

        sc3 = tl.load(s3_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp3 = tl.load(z3_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        p3 = tl.load(w3_base + gk * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        acc3 += (
            ((p3 & 0x0F).to(tl.float32) * x_lo[None, :] + (p3 >> 4).to(tl.float32) * x_hi[None, :]) * sc3[:, None]
            + zp3[:, None] * x_sum[None, :]
        )

    v1 = tl.sum(acc1, axis=1)
    v3 = tl.sum(acc3, axis=1)
    g = tl.where(limit > 0.0, tl.minimum(v1, limit), v1)
    g = g * tl.sigmoid(g)
    u = tl.where(limit > 0.0, tl.maximum(tl.minimum(v3, limit), -limit), v3)
    tl.store(act_ptr + offs_n, g * u, mask=mask_n)


@triton.jit
def _int4_g128_shared_gate_up_swiglu_s1_g2_kernel(
    x_ptr,          # [5120] BF16
    w1q_ptr, s1_ptr, z1_ptr,
    w3q_ptr, s3_ptr, z3_ptr,
    act_ptr,        # [2304] FP32
    limit,
    N: tl.constexpr,
    K: tl.constexpr,
    HALF_K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Peak-bandwidth 2-group-per-iter fused INT4 g128 `w1 + w3 + asymmetric SwiGLU(limit)` kernel."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_g = tl.arange(0, 2)
    offs_64 = tl.arange(0, 64)
    offs_128 = tl.arange(0, 128)
    acc1 = tl.zeros((BLOCK_N, 2, 64), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_N, 2, 64), dtype=tl.float32)

    w1_base = w1q_ptr + offs_n[:, None] * HALF_K + offs_128[None, :]
    w3_base = w3q_ptr + offs_n[:, None] * HALF_K + offs_128[None, :]
    s1_base = s1_ptr + offs_n[:, None] * N_GRP_K + offs_g[None, :]
    z1_base = z1_ptr + offs_n[:, None] * N_GRP_K + offs_g[None, :]
    s3_base = s3_ptr + offs_n[:, None] * N_GRP_K + offs_g[None, :]
    z3_base = z3_ptr + offs_n[:, None] * N_GRP_K + offs_g[None, :]

    for g0 in range(0, N_GRP_K, 2):
        k0 = g0 * 128
        x_lo = tl.load(
            x_ptr + k0 + offs_g[:, None] * 128 + offs_64[None, :],
            eviction_policy="evict_last",
        ).to(tl.float32)
        x_hi = tl.load(
            x_ptr + k0 + offs_g[:, None] * 128 + 64 + offs_64[None, :],
            eviction_policy="evict_last",
        ).to(tl.float32)
        x_sum = x_lo + x_hi

        sc1 = tl.load(s1_base + g0, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp1 = tl.load(z1_base + g0, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        p1 = tl.reshape(
            tl.load(w1_base + g0 * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
            (BLOCK_N, 2, 64),
        )
        acc1 += (
            ((p1 & 0x0F).to(tl.float32) * x_lo[None, :, :] + (p1 >> 4).to(tl.float32) * x_hi[None, :, :]) * sc1[:, :, None]
            + zp1[:, :, None] * x_sum[None, :, :]
        )

        sc3 = tl.load(s3_base + g0, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp3 = tl.load(z3_base + g0, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        p3 = tl.reshape(
            tl.load(w3_base + g0 * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
            (BLOCK_N, 2, 64),
        )
        acc3 += (
            ((p3 & 0x0F).to(tl.float32) * x_lo[None, :, :] + (p3 >> 4).to(tl.float32) * x_hi[None, :, :]) * sc3[:, :, None]
            + zp3[:, :, None] * x_sum[None, :, :]
        )

    v1 = tl.sum(tl.reshape(acc1, (BLOCK_N, 128)), axis=1)
    v3 = tl.sum(tl.reshape(acc3, (BLOCK_N, 128)), axis=1)
    g = tl.where(limit > 0.0, tl.minimum(v1, limit), v1)
    g = g * tl.sigmoid(g)
    u = tl.where(limit > 0.0, tl.maximum(tl.minimum(v3, limit), -limit), v3)
    tl.store(act_ptr + offs_n, g * u, mask=mask_n)


@triton.jit
def _int4_g128_gemv_s1_f32in_kernel(
    x_ptr,          # [K] FP32
    wq_ptr, sc_ptr, zp_ptr,
    out_ptr,        # [N] BF16
    N,
    K: tl.constexpr,
    HALF_K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_64 = tl.arange(0, 64)
    acc = tl.zeros((BLOCK_N, 64), dtype=tl.float32)

    wq_row_base = wq_ptr + offs_n[:, None] * HALF_K + offs_64[None, :]
    sc_row_base = sc_ptr + offs_n * N_GRP_K
    zp_row_base = zp_ptr + offs_n * N_GRP_K

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_lo = tl.load(x_ptr + k0 + offs_64, eviction_policy="evict_last")
        x_hi = tl.load(x_ptr + k0 + 64 + offs_64, eviction_policy="evict_last")
        x_sum = x_lo + x_hi
        sc = tl.load(sc_row_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp = tl.load(zp_row_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        p = tl.load(wq_row_base + gk * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        acc += (
            ((p & 0x0F).to(tl.float32) * x_lo[None, :] + (p >> 4).to(tl.float32) * x_hi[None, :]) * sc[:, None]
            + zp[:, None] * x_sum[None, :]
        )

    out_v = tl.sum(acc, axis=1)
    tl.store(out_ptr + offs_n, out_v.to(out_ptr.dtype.element_ty), mask=mask_n)


# ============================================================================
# 3B. ZERO-ALLOC SMALL-BATCH (2 <= M <= 16) TENSOR-CORE TRITON GEMM KERNELS
#     Reads each compressed weight byte ONCE across all M tokens (for S=2..5
#     speculative verification & DSpark drafting -> ~5-15x less GDDR6 traffic!).
# ============================================================================

@triton.jit
def _fp8_b32_gemm_small_m_kernel(
    x_ptr,          # [M, G, K] or [M, K] BF16
    w_ptr,          # [N, K] float8_e4m3fn
    sc_ptr,         # [N // 32, K // 32] uint8 (UE8M0) or float32
    out_ptr,        # [M, N] BF16 / FP32
    M,
    N,
    stride_xm,
    stride_xg,
    K: tl.constexpr,
    N_BLK_K: tl.constexpr,
    N_K128: tl.constexpr,
    EXACT_K128: tl.constexpr,
    ROWS_PER_GROUP: tl.constexpr,
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,  # 16 or 32 (divides 32 and ROWS_PER_GROUP)
):
    """Zero-alloc small-batch (`1 <= M <= 16`) FP8 `[32, 32]` Tensor-Core GEMM & Grouped GEMM."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    g_id = (pid_n * BLOCK_N) // ROWS_PER_GROUP
    sb_row = (pid_n * BLOCK_N) // 32
    sc_row_ptr = sc_ptr + sb_row * N_BLK_K
    x_g_ptr = x_ptr + g_id * stride_xg

    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)
    sub_blk = offs_k128 >> 5

    for gk128 in range(0, N_K128):
        k0 = gk128 * 128
        sb_col = gk128 * 4 + sub_blk
        if EXACT_K128:
            x_tile = tl.load(
                x_g_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k128[None, :]),
                mask=mask_m[:, None],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            s_raw = tl.load(sc_row_ptr + sb_col)
            if IS_U8_SCALE:
                s_f32 = _ue8m0_u8_to_f32(s_raw)
            else:
                s_f32 = s_raw.to(tl.float32)
            x_scaled = (x_tile * s_f32[None, :]).to(tl.bfloat16)
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
                mask=mask_n[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)
        else:
            k_cols = k0 + offs_k128
            mask_k = k_cols < K
            x_tile = tl.load(
                x_g_ptr + offs_m[:, None] * stride_xm + k_cols[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            s_raw = tl.load(sc_row_ptr + sb_col, mask=sb_col < N_BLK_K, other=0)
            if IS_U8_SCALE:
                s_f32 = _ue8m0_u8_to_f32(s_raw)
            else:
                s_f32 = s_raw.to(tl.float32)
            x_scaled = (x_tile * s_f32[None, :]).to(tl.bfloat16)
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * K + k_cols[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)
        acc = tl.dot(x_scaled, tl.trans(w_tile), acc)

    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _fp8_b128_gemm_small_m_kernel(
    x_ptr,          # [M, G, K] or [M, K] BF16
    w_ptr,          # [N, K] float8_e4m3fn
    sc_ptr,         # [N // 128, K // 128] uint8 or float32
    out_ptr,        # [M, N] BF16 / FP32
    M,
    N,
    stride_xm,
    stride_xg,
    K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    ROWS_PER_GROUP: tl.constexpr,
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Zero-alloc small-batch (`1 <= M <= 16`) FP8 `[128, 128]` Tensor-Core GEMM & Grouped GEMM."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    g_id = (pid_n * BLOCK_N) // ROWS_PER_GROUP
    sb_row = (pid_n * BLOCK_N) // 128
    sc_row_ptr = sc_ptr + sb_row * N_GRP_K
    x_g_ptr = x_ptr + g_id * stride_xg

    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_tile = tl.load(
            x_g_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k128[None, :]),
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        s_raw = tl.load(sc_row_ptr + gk)
        if IS_U8_SCALE:
            sc = _ue8m0_u8_to_f32(s_raw)
        else:
            sc = s_raw.to(tl.float32)
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
            mask=mask_n[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        acc += tl.dot(x_tile, tl.trans(w_tile)) * sc

    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _int4_g128_gemm_small_m_kernel(
    x_ptr,          # [M, G, K] or [M, K] BF16
    wq_ptr,         # [N, K // 2] uint8 (half-split per 128-group)
    sc_ptr,         # [N, K // 128] FP16
    zp_ptr,         # [N, K // 128] FP16
    out_ptr,        # [M, N] BF16 or FP32
    M,
    N,
    stride_xm,
    stride_xg,
    K: tl.constexpr,
    HALF_K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    ROWS_PER_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,  # 16 or 32
):
    """Zero-alloc small-batch (`1 <= M <= 16`) half-split INT4 g128 Tensor-Core GEMM & Grouped GEMM.

    Uses exact BF16-representable 4-bit nibbles (0..15) in Tensor-Core `tl.dot` with FP32 scale & zp:
      `acc += (dot(x_lo, q_lo^T) + dot(x_hi, q_hi^T)) * sc + sum(x) * zp`.
    Supports both BF16 linear layers and exact FP32 LM-head output!
    """
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    g_id = (pid_n * BLOCK_N) // ROWS_PER_GROUP
    x_g_ptr = x_ptr + g_id * stride_xg
    offs_64 = tl.arange(0, 64)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

    wq_base = wq_ptr + offs_n[:, None] * HALF_K + offs_64[None, :]
    sc_base = sc_ptr + offs_n * N_GRP_K
    zp_base = zp_ptr + offs_n * N_GRP_K

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_lo = tl.load(
            x_g_ptr + offs_m[:, None] * stride_xm + (k0 + offs_64[None, :]),
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        x_hi = tl.load(
            x_g_ptr + offs_m[:, None] * stride_xm + (k0 + 64 + offs_64[None, :]),
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        sum_x = tl.sum(x_lo.to(tl.float32) + x_hi.to(tl.float32), axis=1)

        sc = tl.load(sc_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp = tl.load(zp_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        packed = tl.load(
            wq_base + gk * 64,
            mask=mask_n[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        q_lo = (packed & 0x0F).to(tl.bfloat16)
        q_hi = (packed >> 4).to(tl.bfloat16)
        dot_q = tl.dot(x_lo, tl.trans(q_lo)) + tl.dot(x_hi, tl.trans(q_hi))
        acc += dot_q * sc[None, :] + sum_x[:, None] * zp[None, :]

    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _fp8_b32_shared_gate_up_swiglu_small_m_kernel(
    x_ptr,          # [M, K] BF16
    w1_ptr, s1_ptr,
    w3_ptr, s3_ptr,
    act_ptr,        # [M, N] BF16
    limit,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    N_BLK_K: tl.constexpr,
    N_K128: tl.constexpr,
    EXACT_K128: tl.constexpr,
    IS_U8_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused small-M (`1 <= M <= 16`) FP8 `[32, 32]` `w1 + w3 + asymmetric SwiGLU(limit)` reading `x` ONCE."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    sb_row = (pid_n * BLOCK_N) // 32
    s1_row = s1_ptr + sb_row * N_BLK_K
    s3_row = s3_ptr + sb_row * N_BLK_K

    acc1 = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    acc3 = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128)
    sub_blk = offs_k128 >> 5

    for gk128 in range(0, N_K128):
        k0 = gk128 * 128
        sb_col = gk128 * 4 + sub_blk
        if EXACT_K128:
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * K + (k0 + offs_k128[None, :]),
                mask=mask_m[:, None],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            s1_raw = tl.load(s1_row + sb_col)
            s3_raw = tl.load(s3_row + sb_col)
            if IS_U8_SCALE:
                s1_f = _ue8m0_u8_to_f32(s1_raw)
                s3_f = _ue8m0_u8_to_f32(s3_raw)
            else:
                s1_f = s1_raw.to(tl.float32)
                s3_f = s3_raw.to(tl.float32)
            x_s1 = (x_tile * s1_f[None, :]).to(tl.bfloat16)
            x_s3 = (x_tile * s3_f[None, :]).to(tl.bfloat16)
            w1_t = tl.load(
                w1_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
                mask=mask_n[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)
            w3_t = tl.load(
                w3_ptr + offs_n[:, None] * K + (k0 + offs_k128[None, :]),
                mask=mask_n[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)
        else:
            k_cols = k0 + offs_k128
            mask_k = k_cols < K
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * K + k_cols[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            s1_raw = tl.load(s1_row + sb_col, mask=sb_col < N_BLK_K, other=0)
            s3_raw = tl.load(s3_row + sb_col, mask=sb_col < N_BLK_K, other=0)
            if IS_U8_SCALE:
                s1_f = _ue8m0_u8_to_f32(s1_raw)
                s3_f = _ue8m0_u8_to_f32(s3_raw)
            else:
                s1_f = s1_raw.to(tl.float32)
                s3_f = s3_raw.to(tl.float32)
            x_s1 = (x_tile * s1_f[None, :]).to(tl.bfloat16)
            x_s3 = (x_tile * s3_f[None, :]).to(tl.bfloat16)
            w1_t = tl.load(
                w1_ptr + offs_n[:, None] * K + k_cols[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)
            w3_t = tl.load(
                w3_ptr + offs_n[:, None] * K + k_cols[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)
        acc1 = tl.dot(x_s1, tl.trans(w1_t), acc1)
        acc3 = tl.dot(x_s3, tl.trans(w3_t), acc3)

    g = tl.where(limit > 0.0, tl.minimum(acc1, limit), acc1)
    g = g * tl.sigmoid(g)
    u = tl.where(limit > 0.0, tl.maximum(tl.minimum(acc3, limit), -limit), acc3)
    tl.store(
        act_ptr + offs_m[:, None] * N + offs_n[None, :],
        (g * u).to(act_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _int4_g128_shared_gate_up_swiglu_small_m_kernel(
    x_ptr,          # [M, K] BF16
    w1q_ptr, s1_ptr, z1_ptr,
    w3q_ptr, s3_ptr, z3_ptr,
    act_ptr,        # [M, N] BF16
    limit,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    HALF_K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused small-M (`1 <= M <= 16`) INT4 g128 `w1 + w3 + asymmetric SwiGLU(limit)` reading `x` ONCE."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    offs_64 = tl.arange(0, 64)
    acc1 = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    acc3 = tl.zeros((16, BLOCK_N), dtype=tl.float32)

    w1_base = w1q_ptr + offs_n[:, None] * HALF_K + offs_64[None, :]
    w3_base = w3q_ptr + offs_n[:, None] * HALF_K + offs_64[None, :]
    s1_base = s1_ptr + offs_n * N_GRP_K
    z1_base = z1_ptr + offs_n * N_GRP_K
    s3_base = s3_ptr + offs_n * N_GRP_K
    z3_base = z3_ptr + offs_n * N_GRP_K

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        x_lo = tl.load(
            x_ptr + offs_m[:, None] * K + (k0 + offs_64[None, :]),
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        x_hi = tl.load(
            x_ptr + offs_m[:, None] * K + (k0 + 64 + offs_64[None, :]),
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        sum_x = tl.sum(x_lo.to(tl.float32) + x_hi.to(tl.float32), axis=1)

        sc1 = tl.load(s1_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp1 = tl.load(z1_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        p1 = tl.load(w1_base + gk * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        dot1 = tl.dot(x_lo, tl.trans((p1 & 0x0F).to(tl.bfloat16))) + tl.dot(x_hi, tl.trans((p1 >> 4).to(tl.bfloat16)))
        acc1 += dot1 * sc1[None, :] + sum_x[:, None] * zp1[None, :]

        sc3 = tl.load(s3_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        zp3 = tl.load(z3_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
        p3 = tl.load(w3_base + gk * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        dot3 = tl.dot(x_lo, tl.trans((p3 & 0x0F).to(tl.bfloat16))) + tl.dot(x_hi, tl.trans((p3 >> 4).to(tl.bfloat16)))
        acc3 += dot3 * sc3[None, :] + sum_x[:, None] * zp3[None, :]

    g = tl.where(limit > 0.0, tl.minimum(acc1, limit), acc1)
    g = g * tl.sigmoid(g)
    u = tl.where(limit > 0.0, tl.maximum(tl.minimum(acc3, limit), -limit), acc3)
    tl.store(
        act_ptr + offs_m[:, None] * N + offs_n[None, :],
        (g * u).to(act_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


# ============================================================================
# 4. V4.1 HYPERCONNECTION WRITEBACK (`comb^T @ residual`, EXACT FP32 ACCUM!)
# ============================================================================

@triton.jit
def _hc_writeback_v41_kernel(
    h_ptr,          # [M, 4, D] BF16
    sub_ptr,        # [M, D] BF16
    post_ptr,       # [M, 4] FP32 or BF16
    comb_ptr,       # [M, 16] FP32 or BF16 (row-major [i, j]: comb^T @ h => sum_i comb[i, j] * h[i])
    out_ptr,        # [M, 4, D] BF16
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact V4.1 `hc_post`: `y[j, d] = post[j] * sub[d] + sum_i comb[i, j] * h[i, d]`."""
    m = tl.program_id(0)
    db = tl.program_id(1)
    offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    hb = h_ptr + m * 4 * D
    h0 = tl.load(hb + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h1 = tl.load(hb + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h2 = tl.load(hb + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h3 = tl.load(hb + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    sub = tl.load(sub_ptr + m * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    pb = post_ptr + m * 4
    p0 = tl.load(pb + 0).to(tl.float32)
    p1 = tl.load(pb + 1).to(tl.float32)
    p2 = tl.load(pb + 2).to(tl.float32)
    p3 = tl.load(pb + 3).to(tl.float32)

    cb = comb_ptr + m * 16
    o0 = (
        p0 * sub
        + tl.load(cb + 0).to(tl.float32) * h0
        + tl.load(cb + 4).to(tl.float32) * h1
        + tl.load(cb + 8).to(tl.float32) * h2
        + tl.load(cb + 12).to(tl.float32) * h3
    )
    o1 = (
        p1 * sub
        + tl.load(cb + 1).to(tl.float32) * h0
        + tl.load(cb + 5).to(tl.float32) * h1
        + tl.load(cb + 9).to(tl.float32) * h2
        + tl.load(cb + 13).to(tl.float32) * h3
    )
    o2 = (
        p2 * sub
        + tl.load(cb + 2).to(tl.float32) * h0
        + tl.load(cb + 6).to(tl.float32) * h1
        + tl.load(cb + 10).to(tl.float32) * h2
        + tl.load(cb + 14).to(tl.float32) * h3
    )
    o3 = (
        p3 * sub
        + tl.load(cb + 3).to(tl.float32) * h0
        + tl.load(cb + 7).to(tl.float32) * h1
        + tl.load(cb + 11).to(tl.float32) * h2
        + tl.load(cb + 15).to(tl.float32) * h3
    )

    ob = out_ptr + m * 4 * D
    tl.store(ob + 0 * D + offs_d, o0.to(out_ptr.dtype.element_ty), mask=mask_d)
    tl.store(ob + 1 * D + offs_d, o1.to(out_ptr.dtype.element_ty), mask=mask_d)
    tl.store(ob + 2 * D + offs_d, o2.to(out_ptr.dtype.element_ty), mask=mask_d)
    tl.store(ob + 3 * D + offs_d, o3.to(out_ptr.dtype.element_ty), mask=mask_d)


@triton.jit
def _hc_writeback_sum2_kernel(
    h_ptr,          # [M, 4, D] BF16
    s1_ptr,         # [M, D] BF16 (routed_out)
    s2_ptr,         # [M, D] BF16 (shared_out)
    post_ptr,       # [M, 4] FP32 or BF16
    comb_ptr,       # [M, 16] FP32 or BF16 (comb^T @ h: out[j] = post[j]*(s1+s2) + sum_i comb[i, j]*h[i])
    out_ptr,        # [M, 4, D] BF16
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0)
    db = tl.program_id(1)
    offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    hb = h_ptr + m * 4 * D
    h0 = tl.load(hb + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h1 = tl.load(hb + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h2 = tl.load(hb + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h3 = tl.load(hb + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    sub = (
        tl.load(s1_ptr + m * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        + tl.load(s2_ptr + m * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    )

    pb = post_ptr + m * 4
    p0 = tl.load(pb + 0).to(tl.float32)
    p1 = tl.load(pb + 1).to(tl.float32)
    p2 = tl.load(pb + 2).to(tl.float32)
    p3 = tl.load(pb + 3).to(tl.float32)

    cb = comb_ptr + m * 16
    o0 = (
        p0 * sub
        + tl.load(cb + 0).to(tl.float32) * h0
        + tl.load(cb + 4).to(tl.float32) * h1
        + tl.load(cb + 8).to(tl.float32) * h2
        + tl.load(cb + 12).to(tl.float32) * h3
    )
    o1 = (
        p1 * sub
        + tl.load(cb + 1).to(tl.float32) * h0
        + tl.load(cb + 5).to(tl.float32) * h1
        + tl.load(cb + 9).to(tl.float32) * h2
        + tl.load(cb + 13).to(tl.float32) * h3
    )
    o2 = (
        p2 * sub
        + tl.load(cb + 2).to(tl.float32) * h0
        + tl.load(cb + 6).to(tl.float32) * h1
        + tl.load(cb + 10).to(tl.float32) * h2
        + tl.load(cb + 14).to(tl.float32) * h3
    )
    o3 = (
        p3 * sub
        + tl.load(cb + 3).to(tl.float32) * h0
        + tl.load(cb + 7).to(tl.float32) * h1
        + tl.load(cb + 11).to(tl.float32) * h2
        + tl.load(cb + 15).to(tl.float32) * h3
    )

    ob = out_ptr + m * 4 * D
    tl.store(ob + 0 * D + offs_d, o0.to(out_ptr.dtype.element_ty), mask=mask_d)
    tl.store(ob + 1 * D + offs_d, o1.to(out_ptr.dtype.element_ty), mask=mask_d)
    tl.store(ob + 2 * D + offs_d, o2.to(out_ptr.dtype.element_ty), mask=mask_d)
    tl.store(ob + 3 * D + offs_d, o3.to(out_ptr.dtype.element_ty), mask=mask_d)


def triton_hc_writeback(
    h_in: torch.Tensor,
    sub: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact V4.1 HyperConnection writeback: `y[j, d] = post[j] * sub[d] + sum_i comb[i, j] * h_in[i, d]`."""
    # Support both (h_in [B,S,4,D], sub [B,S,D]) and model.py order (sub, residual) safely
    if h_in.ndim < sub.ndim:
        h_in, sub = sub, h_in
    D = int(h_in.shape[-1])
    M = int(h_in.numel() // (4 * D))
    if out is None:
        out = torch.empty_like(h_in)
    BLOCK_D = 256
    _hc_writeback_v41_kernel[(M, triton.cdiv(D, BLOCK_D))](
        h_in.contiguous(),
        sub.contiguous(),
        post.contiguous(),
        comb.contiguous(),
        out,
        D=D,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return out


def triton_hc_writeback_sum2(
    h_in: torch.Tensor,
    sub1: torch.Tensor,
    sub2: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused V4.1 HC writeback summing routed + shared outputs (`comb^T @ h_in`)."""
    D = int(h_in.shape[-1])
    M = int(h_in.numel() // (4 * D))
    if out is None:
        out = torch.empty_like(h_in)
    BLOCK_D = 256
    _hc_writeback_sum2_kernel[(M, triton.cdiv(D, BLOCK_D))](
        h_in.contiguous(),
        sub1.contiguous(),
        sub2.contiguous(),
        post.contiguous(),
        comb.contiguous(),
        out,
        D=D,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return out


# ============================================================================
# 5. DROP-IN PYTHON LAUNCHERS & MODULE WRAPPERS (S=1 TRITON + S>1 PREFILL!)
# ============================================================================

def _pick_block_n(N: int, is_int4: bool = False, max_block_n: int = 32) -> Tuple[int, int]:
    """Choose `(BLOCK_N, num_warps)` tuned for consumer GPU occupancy & scale-block alignment."""
    if N <= 512:
        bn = 8 if max_block_n >= 8 else max_block_n
    elif N <= 2048:
        bn = 8
    elif N <= 8192:
        bn = 16
    else:
        bn = 32 if (max_block_n >= 32 and not is_int4) else 16
    bn = min(bn, max_block_n)
    return bn, 4


def _clamp_block_n_for_scale(bn: int, blk_n_scale: int, rows_per_group: int) -> int:
    limit = min(blk_n_scale, rows_per_group)
    bn = min(int(bn), limit)
    # Ensure bn is a power of 2 dividing blk_n_scale and rows_per_group
    p = 1
    while (p * 2) <= bn and (blk_n_scale % (p * 2) == 0) and (rows_per_group % (p * 2) == 0):
        p *= 2
    return p


def run_fp8_b32_gemv_s1(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    sc: torch.Tensor,
    n_groups: int = 1,
    block_n: Optional[int] = None,
    num_warps: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch coalesced `BLOCK_K=128` pre-scaled-X S=1 GEMV for native `[32, 32]` FP8 weights."""
    N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    rows_per_group = N // int(n_groups)
    bn, nw = _pick_block_n(N, is_int4=False, max_block_n=32)
    if block_n is not None:
        bn = int(block_n)
    if num_warps is not None:
        nw = int(num_warps)
    bn = _clamp_block_n_for_scale(bn, 32, rows_per_group)
    is_u8 = _is_u8_scale_dtype(sc.dtype)
    sc_buf = sc.view(torch.uint8) if is_u8 else sc
    if out is None:
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(N, bn),)
    _fp8_b32_gemv_s1_kernel[grid](
        x,
        w_fp8.view(torch.float8_e4m3fn),
        sc_buf,
        out,
        N,
        K=K,
        N_BLK_K=K // 32,
        N_K128=triton.cdiv(K, 128),
        EXACT_K128=(K % 128 == 0),
        ROWS_PER_GROUP=rows_per_group,
        IS_U8_SCALE=is_u8,
        BLOCK_N=bn,
        num_warps=nw,
    )
    return out


def run_fp8_b128_gemv_s1(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    sc: torch.Tensor,
    n_groups: int = 1,
    block_n: Optional[int] = None,
    num_warps: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch S=1 GEMV for `[128, 128]` FP8 weights (supports both UE8M0 `uint8` and FP32 scales)."""
    N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    rows_per_group = N // int(n_groups)
    bn, nw = _pick_block_n(N, is_int4=False, max_block_n=32)
    if block_n is not None:
        bn = int(block_n)
    if num_warps is not None:
        nw = int(num_warps)
    bn = _clamp_block_n_for_scale(bn, 128, rows_per_group)
    is_u8 = _is_u8_scale_dtype(sc.dtype)
    sc_buf = sc.view(torch.uint8) if is_u8 else sc
    if out is None:
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(N, bn),)
    _fp8_b128_gemv_s1_kernel[grid](
        x,
        w_fp8.view(torch.float8_e4m3fn),
        sc_buf,
        out,
        N,
        K=K,
        N_GRP_K=K // 128,
        ROWS_PER_GROUP=rows_per_group,
        IS_U8_SCALE=is_u8,
        BLOCK_N=bn,
        num_warps=nw,
    )
    return out


def run_fp8_gemv_s1(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    sc: torch.Tensor,
    n_groups: int = 1,
    block_n: Optional[int] = None,
    num_warps: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Auto-dispatching S=1 FP8 GEMV supporting both `[32, 32]` and `[128, 128]` block scales."""
    bn_sc, bk_sc = infer_fp8_block_size(w_fp8, sc)
    if bn_sc == 32 and bk_sc == 32:
        return run_fp8_b32_gemv_s1(x, w_fp8, sc, n_groups=n_groups, block_n=block_n, num_warps=num_warps, out=out)
    if bn_sc == 128 and bk_sc == 128:
        return run_fp8_b128_gemv_s1(x, w_fp8, sc, n_groups=n_groups, block_n=block_n, num_warps=num_warps, out=out)
    raise ValueError(f"Unsupported FP8 scale block size {(bn_sc, bk_sc)}; expected (32, 32) or (128, 128)")


def run_int4_g128_gemv_s1(
    x: torch.Tensor,
    w_q: torch.Tensor,
    sc: torch.Tensor,
    zp: torch.Tensor,
    n_groups: int = 1,
    block_n: Optional[int] = None,
    num_warps: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    N, half_K = int(w_q.shape[0]), int(w_q.shape[1])
    K = half_K * 2
    n_grp_k = K // 128
    rows_per_group = N // int(n_groups)
    if out is None:
        out = torch.empty((N,), dtype=x.dtype, device=x.device)

    if (n_grp_k % 2 == 0) and (rows_per_group >= 4):
        # Tuned G=2 vectorized 128-byte coalesced kernel (~240 GB/s = 94-95% GDDR6 peak).
        # Always use optimal G=2 tile (BLOCK_N=4, num_warps=1 for large N>=16384 else 2)
        # even when callers forward legacy G=1 DEFAULT_INT4_CFGS=(16,4)/(32,4).
        bn_g2 = 4 if (block_n is None or int(block_n) >= 4) else int(block_n)
        bn_g2 = _clamp_block_n_for_scale(bn_g2, rows_per_group, rows_per_group)
        nw_g2 = 1 if N >= 16384 else 2
        grid = (triton.cdiv(N, bn_g2),)
        _int4_g128_gemv_s1_g2_kernel[grid](
            x,
            w_q,
            sc,
            zp,
            out,
            N,
            K=K,
            HALF_K=half_K,
            N_GRP_K=n_grp_k,
            ROWS_PER_GROUP=rows_per_group,
            BLOCK_N=bn_g2,
            num_warps=nw_g2,
        )
        return out

    bn, nw = _pick_block_n(N, is_int4=True, max_block_n=32)
    if block_n is not None:
        bn = int(block_n)
    if num_warps is not None:
        nw = int(num_warps)
    bn = _clamp_block_n_for_scale(bn, rows_per_group, rows_per_group)
    grid = (triton.cdiv(N, bn),)
    _int4_g128_gemv_s1_kernel[grid](
        x,
        w_q,
        sc,
        zp,
        out,
        N,
        K=K,
        HALF_K=half_K,
        N_GRP_K=n_grp_k,
        ROWS_PER_GROUP=rows_per_group,
        BLOCK_N=bn,
        num_warps=nw,
    )
    return out


def run_int8_g128_gemv_s1(
    x: torch.Tensor,
    w_q: torch.Tensor,
    sc: torch.Tensor,
    block_n: Optional[int] = None,
    num_warps: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    N, K = int(w_q.shape[0]), int(w_q.shape[1])
    bn, nw = _pick_block_n(N, is_int4=False, max_block_n=32)
    if block_n is not None:
        bn = int(block_n)
    if num_warps is not None:
        nw = int(num_warps)
    if out is None:
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(N, bn),)
    _int8_g128_gemv_s1_kernel[grid](
        x,
        w_q,
        sc,
        out,
        N,
        K=K,
        N_GRP_K=K // 128,
        BLOCK_N=bn,
        num_warps=nw,
    )
    return out


def run_fp8_gemm_small_m(
    x_flat: torch.Tensor,
    w_fp8: torch.Tensor,
    sc: torch.Tensor,
    total_tokens: int,
    n_groups: int = 1,
    block_n_scale: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-alloc Tensor-Core small-batch (`1 <= M <= 16`) FP8 GEMM & Grouped GEMM (`[32,32]` & `[128,128]`)."""
    M = int(total_tokens)
    N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    G = int(n_groups)
    rows_per_group = N // G
    if block_n_scale is None:
        bn_sc, _ = infer_fp8_block_size(w_fp8, sc)
    else:
        bn_sc = int(block_n_scale)
    is_u8 = _is_u8_scale_dtype(sc.dtype)
    sc_buf = sc.view(torch.uint8) if is_u8 else sc
    if out is None:
        out = torch.empty((M, N), dtype=x_flat.dtype, device=x_flat.device)
    out2d = out.view(M, N)
    xc = x_flat.contiguous()
    stride_xm = G * K
    stride_xg = K if G > 1 else 0
    if bn_sc == 32:
        bn = 32 if (rows_per_group >= 32 and rows_per_group % 32 == 0) else 16
    elif rows_per_group >= 64 and rows_per_group % 64 == 0:
        bn = 64
    elif rows_per_group >= 32 and rows_per_group % 32 == 0:
        bn = 32
    else:
        bn = 16
    nw = 4
    grid = (triton.cdiv(N, bn),)
    if bn_sc == 32:
        _fp8_b32_gemm_small_m_kernel[grid](
            xc,
            w_fp8.view(torch.float8_e4m3fn),
            sc_buf,
            out2d,
            M,
            N,
            stride_xm,
            stride_xg,
            K=K,
            N_BLK_K=K // 32,
            N_K128=triton.cdiv(K, 128),
            EXACT_K128=(K % 128 == 0),
            ROWS_PER_GROUP=rows_per_group,
            IS_U8_SCALE=is_u8,
            BLOCK_N=bn,
            num_warps=nw,
        )
    else:
        _fp8_b128_gemm_small_m_kernel[grid](
            xc,
            w_fp8.view(torch.float8_e4m3fn),
            sc_buf,
            out2d,
            M,
            N,
            stride_xm,
            stride_xg,
            K=K,
            N_GRP_K=K // 128,
            ROWS_PER_GROUP=rows_per_group,
            IS_U8_SCALE=is_u8,
            BLOCK_N=bn,
            num_warps=nw,
        )
    return out


def run_int4_g128_gemm_small_m(
    x_flat: torch.Tensor,
    w_q: torch.Tensor,
    sc: torch.Tensor,
    zp: torch.Tensor,
    total_tokens: int,
    n_groups: int = 1,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Zero-alloc Tensor-Core small-batch (`1 <= M <= 16`) half-split INT4 g128 GEMM & Grouped GEMM."""
    M = int(total_tokens)
    N, half_K = int(w_q.shape[0]), int(w_q.shape[1])
    K = half_K * 2
    G = int(n_groups)
    rows_per_group = N // G
    if out is None:
        dt = x_flat.dtype if out_dtype is None else out_dtype
        out = torch.empty((M, N), dtype=dt, device=x_flat.device)
    out2d = out.view(M, N)
    xc = x_flat.contiguous()
    stride_xm = G * K
    stride_xg = K if G > 1 else 0
    if rows_per_group >= 128 and rows_per_group % 128 == 0 and N <= 65536:
        bn = 128
    elif rows_per_group >= 64 and rows_per_group % 64 == 0:
        bn = 64
    elif rows_per_group >= 32 and rows_per_group % 32 == 0:
        bn = 32
    else:
        bn = 16
    nw = 4
    grid = (triton.cdiv(N, bn),)
    _int4_g128_gemm_small_m_kernel[grid](
        xc,
        w_q,
        sc,
        zp,
        out2d,
        M,
        N,
        stride_xm,
        stride_xg,
        K=K,
        HALF_K=half_K,
        N_GRP_K=K // 128,
        ROWS_PER_GROUP=rows_per_group,
        BLOCK_N=bn,
        num_warps=nw,
    )
    return out


def _parse_leading_shape(
    x: torch.Tensor, n_groups: int, in_features: int
) -> Tuple[Tuple[int, ...], int]:
    """Extract leading batch/seq dims and total token count for both standard and grouped inputs."""
    if n_groups == 1:
        assert int(x.shape[-1]) == in_features, (
            f"Expected last dim {in_features}, got shape {tuple(x.shape)}"
        )
        leading = tuple(int(d) for d in x.shape[:-1])
        total_tokens = int(x.numel() // in_features)
        return leading, total_tokens

    total_in = n_groups * in_features
    if x.ndim >= 2 and int(x.shape[-2]) == n_groups and int(x.shape[-1]) == in_features:
        leading = tuple(int(d) for d in x.shape[:-2])
    elif int(x.shape[-1]) == total_in:
        leading = tuple(int(d) for d in x.shape[:-1])
    elif x.ndim >= 2 and int(x.shape[-2]) * int(x.shape[-1]) == total_in:
        # e.g. [B, S, 64, 512] passed directly to wo_a (n_groups=8, in_features=4096)
        leading = tuple(int(d) for d in x.shape[:-2])
    else:
        raise ValueError(
            f"Grouped linear (n_groups={n_groups}, in_features={in_features}) "
            f"incompatible with input shape {tuple(x.shape)}"
        )
    total_tokens = int(x.numel() // total_in)
    return leading, total_tokens


class FastFP8LinearV8(nn.Module):
    """V4.1 drop-in native FP8 linear (`[32, 32]` UE8M0 & `[128, 128]` auto-detected):
      - Supports `n_groups=1` AND `n_groups=8` (`wo_a [8192, 4096]` -> `einsum("bsgd,grd->bsgr")`
        flattened to `[..., 8192]`).
      - `S == 1`: zero-alloc coalesced `BLOCK_K=128` pre-scaled-X Triton GEMV (`forward_s1_into`).
      - `S > 1` : chunked tiled dequant + cuBLAS `F.linear` / `torch.bmm` (`forward_batch`, < 64 MB temp VRAM).
    """

    def __init__(
        self,
        w_fp8: torch.Tensor,
        scale_e8m0_or_f32: torch.Tensor,
        n_groups: int = 1,
        block_n: Optional[int] = None,
        num_warps: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.n_groups = int(n_groups)
        self.out_features, self.in_features = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        self.block_n = block_n
        self.num_warps = num_warps
        bn, bk = infer_fp8_block_size(w_fp8, scale_e8m0_or_f32)
        if (bn, bk) not in ((32, 32), (128, 128)):
            raise ValueError(f"FastFP8LinearV8 supports (32, 32) or (128, 128) blocks, got {(bn, bk)}")
        self.block_n_scale = bn
        self.block_k_scale = bk
        self.is_u8_scale = _is_u8_scale_dtype(scale_e8m0_or_f32.dtype)

        self.register_buffer("w_fp8", w_fp8.view(torch.float8_e4m3fn).contiguous(), persistent=False)
        if self.is_u8_scale:
            self.register_buffer("sc_u8", scale_e8m0_or_f32.view(torch.uint8).contiguous(), persistent=False)
            self.sc_f32: Optional[torch.Tensor] = None
        else:
            self.sc_u8: Optional[torch.Tensor] = None
            self.register_buffer("sc_f32", scale_e8m0_or_f32.to(torch.float32).contiguous(), persistent=False)

    @property
    def sc(self) -> torch.Tensor:
        return self.sc_u8 if self.is_u8_scale else self.sc_f32  # type: ignore[return-value]

    @property
    def nbytes(self) -> int:
        s_t = self.sc
        return self.w_fp8.numel() * self.w_fp8.element_size() + s_t.numel() * s_t.element_size()

    def forward_s1_into(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Zero-allocation S=1 forward writing directly into `out` (CUDA-Graph-safe)."""
        xc = x.contiguous()
        out_1d = out.view(self.out_features)
        if self.block_n_scale == 32:
            run_fp8_b32_gemv_s1(
                xc,
                self.w_fp8,
                self.sc,
                n_groups=self.n_groups,
                block_n=self.block_n,
                num_warps=self.num_warps,
                out=out_1d,
            )
        else:
            run_fp8_b128_gemv_s1(
                xc,
                self.w_fp8,
                self.sc,
                n_groups=self.n_groups,
                block_n=self.block_n,
                num_warps=self.num_warps,
                out=out_1d,
            )
        return out

    def forward_batch(self, x: torch.Tensor) -> torch.Tensor:
        """Fast & exact batched forward (`S >= 1`):
          - `1 <= S <= 16` on CUDA (BF16): zero-alloc single-pass Tensor-Core Triton GEMM (reads weights ONCE!).
          - `S > 16`: chunked tiled dequant + cuBLAS `F.linear` / `torch.bmm` (< 64 MB temp VRAM)."""
        leading, total_tokens = _parse_leading_shape(x, self.n_groups, self.in_features)
        dtype = x.dtype
        if (
            1 <= total_tokens <= 16
            and x.is_cuda
            and dtype == torch.bfloat16
            and (self.out_features // self.n_groups) >= 16
            and (self.out_features // self.n_groups) % 16 == 0
        ):
            if total_tokens == 1:
                out = torch.empty((*leading, self.out_features), dtype=dtype, device=x.device)
                return self.forward_s1_into(x, out)
            y2d = run_fp8_gemm_small_m(
                x,
                self.w_fp8,
                self.sc,
                total_tokens=total_tokens,
                n_groups=self.n_groups,
                block_n_scale=self.block_n_scale,
            )
            return y2d.view(*leading, self.out_features)
        if self.n_groups == 1:
            x2d = x.reshape(total_tokens, self.in_features).contiguous()
            # Chunk large weights (e.g. wq_b [32768, 1280], engram.wkv [25600, 6144])
            max_elems = 33_554_432
            if self.out_features * self.in_features <= max_elems:
                w_d = dequant_fp8_block_to_dtype(self.w_fp8, self.sc, dtype=dtype)
                y2d = F.linear(x2d, w_d)
            else:
                bn = self.block_n_scale
                chunk = max(bn, ((max_elems // self.in_features) // bn) * bn)
                y2d = torch.empty((total_tokens, self.out_features), dtype=dtype, device=x.device)
                sc_t = self.sc
                for r0 in range(0, self.out_features, chunk):
                    r1 = min(self.out_features, r0 + chunk)
                    w_d = dequant_fp8_block_to_dtype(
                        self.w_fp8[r0:r1], sc_t[r0 // bn : r1 // bn], dtype=dtype
                    )
                    y2d[:, r0:r1] = F.linear(x2d, w_d)
            return y2d.view(*leading, self.out_features)
        else:
            # Grouped block-diagonal linear (wo_a): einsum("bsgd,grd->bsgr") -> flattened [..., 8192]
            G = self.n_groups
            R = self.out_features // G
            D = self.in_features
            w_d = dequant_fp8_block_to_dtype(self.w_fp8, self.sc, dtype=dtype)
            w_g = w_d.view(G, R, D).transpose(1, 2)  # [G, D, R]
            x_g = x.reshape(total_tokens, G, D).transpose(0, 1).contiguous()  # [G, M, D]
            y_g = torch.bmm(x_g, w_g).transpose(0, 1).contiguous()  # [M, G, R]
            return y_g.view(*leading, self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        leading, total_tokens = _parse_leading_shape(x, self.n_groups, self.in_features)
        if total_tokens == 1 and x.is_cuda:
            out = torch.empty((*leading, self.out_features), dtype=x.dtype, device=x.device)
            return self.forward_s1_into(x, out)
        return self.forward_batch(x)


class FastINT4G128LinearV8(nn.Module):
    """Drop-in INT4 g128 replacement for `wq_b`, `wo_a` (`n_groups=8`), `wo_b`, `engram.wkv`."""

    def __init__(
        self,
        w_q: torch.Tensor,
        sc: torch.Tensor,
        zp: torch.Tensor,
        n_groups: int = 1,
        block_n: Optional[int] = None,
        num_warps: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.n_groups = int(n_groups)
        self.out_features = int(w_q.shape[0])
        self.in_features = int(w_q.shape[1]) * 2
        self.block_n = block_n
        self.num_warps = num_warps
        self.register_buffer("w_q", w_q.contiguous(), persistent=False)
        self.register_buffer("sc", sc.contiguous(), persistent=False)
        self.register_buffer("zp", zp.contiguous(), persistent=False)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.w_q, self.sc, self.zp))

    @classmethod
    def from_fp8(
        cls,
        w_fp8: torch.Tensor,
        scale_e8m0_or_f32: torch.Tensor,
        n_groups: int = 1,
        symmetric: bool = False,
        device: Optional[torch.device] = None,
        block_n: Optional[int] = None,
        num_warps: Optional[int] = None,
    ) -> "FastINT4G128LinearV8":
        """Quantize `[32, 32]` UE8M0 or `[128, 128]` FP8 weights directly into INT4 g128."""
        w_q, sc, zp = quantize_weight_int4_g128(
            w_fp8, scale_e8m0_or_f32, symmetric=symmetric, device=device
        )
        return cls(w_q, sc, zp, n_groups=n_groups, block_n=block_n, num_warps=num_warps)

    def forward_s1_into(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        out_1d = out.view(self.out_features)
        run_int4_g128_gemv_s1(
            x.contiguous(),
            self.w_q,
            self.sc,
            self.zp,
            n_groups=self.n_groups,
            block_n=self.block_n,
            num_warps=self.num_warps,
            out=out_1d,
        )
        return out

    def forward_batch(self, x: torch.Tensor) -> torch.Tensor:
        leading, total_tokens = _parse_leading_shape(x, self.n_groups, self.in_features)
        dtype = x.dtype
        if (
            1 <= total_tokens <= 16
            and x.is_cuda
            and dtype == torch.bfloat16
            and (self.out_features // self.n_groups) >= 16
            and (self.out_features // self.n_groups) % 16 == 0
        ):
            if total_tokens == 1:
                out = torch.empty((*leading, self.out_features), dtype=dtype, device=x.device)
                return self.forward_s1_into(x, out)
            y2d = run_int4_g128_gemm_small_m(
                x,
                self.w_q,
                self.sc,
                self.zp,
                total_tokens=total_tokens,
                n_groups=self.n_groups,
            )
            return y2d.view(*leading, self.out_features)
        if self.n_groups == 1:
            x2d = x.reshape(total_tokens, self.in_features).contiguous()
            max_elems = 33_554_432
            if self.out_features * self.in_features <= max_elems:
                w_bf16 = dequant_int4_g128_to_bf16(self.w_q, self.sc, self.zp).to(dtype)
                y2d = F.linear(x2d, w_bf16)
            else:
                chunk = max(128, ((max_elems // self.in_features) // 128) * 128)
                y2d = torch.empty((total_tokens, self.out_features), dtype=dtype, device=x.device)
                for r0 in range(0, self.out_features, chunk):
                    r1 = min(self.out_features, r0 + chunk)
                    w_bf16 = dequant_int4_g128_to_bf16(
                        self.w_q[r0:r1], self.sc[r0:r1], self.zp[r0:r1]
                    ).to(dtype)
                    y2d[:, r0:r1] = F.linear(x2d, w_bf16)
            return y2d.view(*leading, self.out_features)
        else:
            G = self.n_groups
            R = self.out_features // G
            D = self.in_features
            w_bf16 = dequant_int4_g128_to_bf16(self.w_q, self.sc, self.zp).to(dtype)
            w_g = w_bf16.view(G, R, D).transpose(1, 2)
            x_g = x.reshape(total_tokens, G, D).transpose(0, 1).contiguous()
            y_g = torch.bmm(x_g, w_g).transpose(0, 1).contiguous()
            return y_g.view(*leading, self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        leading, total_tokens = _parse_leading_shape(x, self.n_groups, self.in_features)
        if total_tokens == 1 and x.is_cuda:
            out = torch.empty((*leading, self.out_features), dtype=x.dtype, device=x.device)
            return self.forward_s1_into(x, out)
        return self.forward_batch(x)


class FastINT8G128FusedPairV8(nn.Module):
    """Fused `[w_kv; w_gate]` Group-128 INT8 module for compressor projections."""

    def __init__(self, w_kv_bf16: torch.Tensor, w_gate_bf16: torch.Tensor, device: torch.device) -> None:
        super().__init__()
        self.d_each = int(w_kv_bf16.shape[0])
        self.in_features = int(w_kv_bf16.shape[1])
        w_cat = torch.cat([w_kv_bf16, w_gate_bf16], dim=0)
        w_q, sc = quantize_weight_int8_g128(w_cat, device=device)
        self.register_buffer("w_q", w_q, persistent=False)
        self.register_buffer("sc", sc, persistent=False)

    def forward_pair(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.numel() == self.in_features and x.is_cuda:
            out_1d = run_int8_g128_gemv_s1(x.contiguous(), self.w_q, self.sc)
            out = out_1d.view(*x.shape[:-1], 2 * self.d_each)
        else:
            w_bf16 = dequant_int8_g128_to_bf16(self.w_q, self.sc).to(x.dtype)
            out = F.linear(x, w_bf16)
        return out[..., : self.d_each], out[..., self.d_each :]


class GpuSharedExpertV8(nn.Module):
    """GPU-resident V4.1 `shared_experts` (`H=5120, I=2304`, `mode='fp8'` `[32, 32]` UE8M0 or `'int4'`):
      - Exact V4.1 asymmetric SwiGLU clamp (`swiglu_limit=10.0`):
          `gate = clamp(w1(x), max=10.0)`, `up = clamp(w3(x), min=-10.0, max=10.0)`, `act = silu(gate) * up`.
      - `S == 1`: 2-kernel Triton fused `w1+w3+SwiGLU` -> `w2` (`forward_s1_into`, CUDA-Graph safe).
      - `S > 1` : exact tiled dequant + cuBLAS `F.linear` (`forward_batch`).
    """

    def __init__(
        self,
        w1_w: torch.Tensor,
        w1_s: torch.Tensor,
        w3_w: torch.Tensor,
        w3_s: torch.Tensor,
        w2_w: torch.Tensor,
        w2_s: torch.Tensor,
        device: torch.device,
        mode: str = "fp8",
        swiglu_limit: float = SWIGLU_LIMIT,
        symmetric_int4: bool = False,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.limit = float(swiglu_limit)
        self.d_inter = int(w1_w.shape[0])   # 2304
        self.d_hidden = int(w1_w.shape[1])  # 5120

        w1_fp8 = w1_w.view(torch.float8_e4m3fn)
        w3_fp8 = w3_w.view(torch.float8_e4m3fn)
        w2_fp8 = w2_w.view(torch.float8_e4m3fn)

        bn, bk = infer_fp8_block_size(w1_fp8, w1_s)
        if (bn, bk) not in ((32, 32), (128, 128)):
            raise ValueError(f"Unsupported GpuSharedExpertV8 FP8 block size {(bn, bk)}")
        self.fp8_block_n = bn
        self.fp8_block_k = bk
        self.is_u8_scale = _is_u8_scale_dtype(w1_s.dtype)

        if mode == "fp8":
            self.register_buffer("w1_w", w1_fp8.to(device).contiguous(), persistent=False)
            self.register_buffer("w3_w", w3_fp8.to(device).contiguous(), persistent=False)
            self.register_buffer("w2_w", w2_fp8.to(device).contiguous(), persistent=False)
            if self.is_u8_scale:
                self.register_buffer("w1_s", w1_s.view(torch.uint8).to(device).contiguous(), persistent=False)
                self.register_buffer("w3_s", w3_s.view(torch.uint8).to(device).contiguous(), persistent=False)
                self.register_buffer("w2_s", w2_s.view(torch.uint8).to(device).contiguous(), persistent=False)
            else:
                self.register_buffer("w1_s", w1_s.to(device=device, dtype=torch.float32).contiguous(), persistent=False)
                self.register_buffer("w3_s", w3_s.to(device=device, dtype=torch.float32).contiguous(), persistent=False)
                self.register_buffer("w2_s", w2_s.to(device=device, dtype=torch.float32).contiguous(), persistent=False)
        elif mode == "int4":
            w1q, sc1, zp1 = quantize_weight_int4_g128(w1_fp8, w1_s, symmetric=symmetric_int4, device=device)
            w3q, sc3, zp3 = quantize_weight_int4_g128(w3_fp8, w3_s, symmetric=symmetric_int4, device=device)
            w2q, sc2, zp2 = quantize_weight_int4_g128(w2_fp8, w2_s, symmetric=symmetric_int4, device=device)
            self.register_buffer("w1_q", w1q, persistent=False)
            self.register_buffer("w1_sc", sc1, persistent=False)
            self.register_buffer("w1_zp", zp1, persistent=False)
            self.register_buffer("w3_q", w3q, persistent=False)
            self.register_buffer("w3_sc", sc3, persistent=False)
            self.register_buffer("w3_zp", zp3, persistent=False)
            self.register_buffer("w2_q", w2q, persistent=False)
            self.register_buffer("w2_sc", sc2, persistent=False)
            self.register_buffer("w2_zp", zp2, persistent=False)
        else:
            raise ValueError(f"Unsupported GpuSharedExpertV8 mode: {mode}")

    @property
    def nbytes(self) -> int:
        if self.mode == "fp8":
            tensors = (self.w1_w, self.w1_s, self.w3_w, self.w3_s, self.w2_w, self.w2_s)
        else:
            tensors = (
                self.w1_q, self.w1_sc, self.w1_zp,
                self.w3_q, self.w3_sc, self.w3_zp,
                self.w2_q, self.w2_sc, self.w2_zp,
            )
        return sum(t.numel() * t.element_size() for t in tensors)

    def forward_s1_into(
        self,
        x_bf16: torch.Tensor,
        act_f32_scratch: torch.Tensor,
        out_bf16: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-allocation S=1 forward writing directly into `out_bf16 [5120]` (CUDA-Graph-safe)."""
        xc = x_bf16.contiguous()
        act_1d = act_f32_scratch.view(self.d_inter)
        out_1d = out_bf16.view(self.d_hidden)

        if self.mode == "fp8":
            if self.fp8_block_n == 32:
                bn1 = _clamp_block_n_for_scale(16, 32, self.d_inter)
                _fp8_b32_shared_gate_up_swiglu_s1_kernel[(triton.cdiv(self.d_inter, bn1),)](
                    xc,
                    self.w1_w, self.w1_s,
                    self.w3_w, self.w3_s,
                    act_1d,
                    self.limit,
                    N=self.d_inter,
                    K=self.d_hidden,
                    N_BLK_K=self.d_hidden // 32,
                    N_K128=triton.cdiv(self.d_hidden, 128),
                    EXACT_K128=(self.d_hidden % 128 == 0),
                    IS_U8_SCALE=self.is_u8_scale,
                    BLOCK_N=bn1,
                    num_warps=4,
                )
                bn2 = _clamp_block_n_for_scale(16, 32, self.d_hidden)
                _fp8_b32_gemv_s1_f32in_kernel[(triton.cdiv(self.d_hidden, bn2),)](
                    act_1d,
                    self.w2_w, self.w2_s,
                    out_1d,
                    self.d_hidden,
                    K=self.d_inter,
                    N_BLK_K=self.d_inter // 32,
                    N_K128=triton.cdiv(self.d_inter, 128),
                    EXACT_K128=(self.d_inter % 128 == 0),
                    IS_U8_SCALE=self.is_u8_scale,
                    BLOCK_N=bn2,
                    num_warps=4,
                )
            else:
                bn1 = 8
                _fp8_b128_shared_gate_up_swiglu_s1_kernel[(triton.cdiv(self.d_inter, bn1),)](
                    xc,
                    self.w1_w, self.w1_s,
                    self.w3_w, self.w3_s,
                    act_1d,
                    self.limit,
                    N=self.d_inter,
                    K=self.d_hidden,
                    N_GRP_K=self.d_hidden // 128,
                    IS_U8_SCALE=self.is_u8_scale,
                    BLOCK_N=bn1,
                    num_warps=4,
                )
                bn2 = 8
                _fp8_b128_gemv_s1_f32in_kernel[(triton.cdiv(self.d_hidden, bn2),)](
                    act_1d,
                    self.w2_w, self.w2_s,
                    out_1d,
                    self.d_hidden,
                    K=self.d_inter,
                    N_GRP_K=self.d_inter // 128,
                    IS_U8_SCALE=self.is_u8_scale,
                    BLOCK_N=bn2,
                    num_warps=4,
                )
        else:
            n_grp_h = self.d_hidden // 128
            n_grp_i = self.d_inter // 128
            if n_grp_h % 2 == 0:
                bn1 = 4
                _int4_g128_shared_gate_up_swiglu_s1_g2_kernel[(triton.cdiv(self.d_inter, bn1),)](
                    xc,
                    self.w1_q, self.w1_sc, self.w1_zp,
                    self.w3_q, self.w3_sc, self.w3_zp,
                    act_1d,
                    self.limit,
                    N=self.d_inter,
                    K=self.d_hidden,
                    HALF_K=self.d_hidden // 2,
                    N_GRP_K=n_grp_h,
                    BLOCK_N=bn1,
                    num_warps=2,
                )
            else:
                bn1 = 16
                _int4_g128_shared_gate_up_swiglu_s1_kernel[(triton.cdiv(self.d_inter, bn1),)](
                    xc,
                    self.w1_q, self.w1_sc, self.w1_zp,
                    self.w3_q, self.w3_sc, self.w3_zp,
                    act_1d,
                    self.limit,
                    N=self.d_inter,
                    K=self.d_hidden,
                    HALF_K=self.d_hidden // 2,
                    N_GRP_K=n_grp_h,
                    BLOCK_N=bn1,
                    num_warps=2,
                )
            if n_grp_i % 2 == 0:
                bn2 = 4
                _int4_g128_gemv_s1_g2_kernel[(triton.cdiv(self.d_hidden, bn2),)](
                    act_1d,
                    self.w2_q, self.w2_sc, self.w2_zp,
                    out_1d,
                    self.d_hidden,
                    K=self.d_inter,
                    HALF_K=self.d_inter // 2,
                    N_GRP_K=n_grp_i,
                    ROWS_PER_GROUP=self.d_hidden,
                    BLOCK_N=bn2,
                    num_warps=2,
                )
            else:
                bn2 = 8
                _int4_g128_gemv_s1_f32in_kernel[(triton.cdiv(self.d_hidden, bn2),)](
                    act_1d,
                    self.w2_q, self.w2_sc, self.w2_zp,
                    out_1d,
                    self.d_hidden,
                    K=self.d_inter,
                    HALF_K=self.d_inter // 2,
                    N_GRP_K=n_grp_i,
                    BLOCK_N=bn2,
                    num_warps=1,
                )
        return out_bf16

    def forward_batch(self, x_bf16: torch.Tensor) -> torch.Tensor:
        """Exact batched forward for Prefill & Speculative Verify `S >= 1` (`[B, S, 5120]`)."""
        orig = x_bf16.shape
        x2d = x_bf16.reshape(-1, self.d_hidden).contiguous()
        M = int(x2d.shape[0])
        if 1 <= M <= 16 and x2d.is_cuda and x2d.dtype == torch.bfloat16:
            if M == 1:
                act_buf = torch.empty((self.d_inter,), dtype=torch.float32, device=x2d.device)
                out_buf = torch.empty_like(x_bf16)
                return self.forward_s1_into(x2d, act_buf, out_buf)
            if self.mode == "fp8" and self.fp8_block_n == 32:
                act = torch.empty((M, self.d_inter), dtype=torch.bfloat16, device=x2d.device)
                bn1 = 32 if (self.d_inter % 32 == 0) else 16
                _fp8_b32_shared_gate_up_swiglu_small_m_kernel[(triton.cdiv(self.d_inter, bn1),)](
                    x2d,
                    self.w1_w, self.w1_s,
                    self.w3_w, self.w3_s,
                    act,
                    self.limit,
                    M,
                    N=self.d_inter,
                    K=self.d_hidden,
                    N_BLK_K=self.d_hidden // 32,
                    N_K128=triton.cdiv(self.d_hidden, 128),
                    EXACT_K128=(self.d_hidden % 128 == 0),
                    IS_U8_SCALE=self.is_u8_scale,
                    BLOCK_N=bn1,
                    num_warps=4,
                )
                y = run_fp8_gemm_small_m(
                    act, self.w2_w, self.w2_s, total_tokens=M, n_groups=1, block_n_scale=32
                )
                return y.view(*orig)
            elif self.mode == "int4":
                act = torch.empty((M, self.d_inter), dtype=torch.bfloat16, device=x2d.device)
                bn1 = 32 if (self.d_inter % 32 == 0) else 16
                _int4_g128_shared_gate_up_swiglu_small_m_kernel[(triton.cdiv(self.d_inter, bn1),)](
                    x2d,
                    self.w1_q, self.w1_sc, self.w1_zp,
                    self.w3_q, self.w3_sc, self.w3_zp,
                    act,
                    self.limit,
                    M,
                    N=self.d_inter,
                    K=self.d_hidden,
                    HALF_K=self.d_hidden // 2,
                    N_GRP_K=self.d_hidden // 128,
                    BLOCK_N=bn1,
                    num_warps=4,
                )
                y = run_int4_g128_gemm_small_m(
                    act, self.w2_q, self.w2_sc, self.w2_zp, total_tokens=M, n_groups=1
                )
                return y.view(*orig)
        if self.mode == "fp8":
            w1 = dequant_fp8_block_to_dtype(self.w1_w, self.w1_s, dtype=x2d.dtype)
            w3 = dequant_fp8_block_to_dtype(self.w3_w, self.w3_s, dtype=x2d.dtype)
            w2 = dequant_fp8_block_to_dtype(self.w2_w, self.w2_s, dtype=x2d.dtype)
        else:
            w1 = dequant_int4_g128_to_bf16(self.w1_q, self.w1_sc, self.w1_zp).to(x2d.dtype)
            w3 = dequant_int4_g128_to_bf16(self.w3_q, self.w3_sc, self.w3_zp).to(x2d.dtype)
            w2 = dequant_int4_g128_to_bf16(self.w2_q, self.w2_sc, self.w2_zp).to(x2d.dtype)
        g = F.linear(x2d, w1).float()
        u = F.linear(x2d, w3).float()
        if self.limit > 0.0:
            g = torch.clamp(g, max=self.limit)
            u = torch.clamp(u, min=-self.limit, max=self.limit)
        act = (F.silu(g) * u).to(x2d.dtype)
        y = F.linear(act, w2)
        return y.view(*orig)

    def forward(self, x_bf16: torch.Tensor) -> torch.Tensor:
        if x_bf16.numel() == self.d_hidden and x_bf16.is_cuda:
            act_buf = torch.empty((self.d_inter,), dtype=torch.float32, device=x_bf16.device)
            out_buf = torch.empty_like(x_bf16)
            return self.forward_s1_into(x_bf16, act_buf, out_buf)
        return self.forward_batch(x_bf16)


__all__ = [
    "_ue8m0_u8_to_f32",
    "ue8m0_to_fp32",
    "infer_fp8_block_size",
    "dequant_fp8_block_to_fp32",
    "dequant_fp8_b128_to_fp32",
    "dequant_fp8_block_to_dtype",
    "quantize_weight_int4_g128",
    "quantize_weight_int8_g128",
    "dequant_int4_g128_to_bf16",
    "dequant_int8_g128_to_bf16",
    "dequant_int8_g128_to_fp32",
    "_fp8_b32_gemv_s1_kernel",
    "_fp8_b32_gemv_s1_f32in_kernel",
    "_fp8_b32_shared_gate_up_swiglu_s1_kernel",
    "_fp8_b128_gemv_s1_kernel",
    "_fp8_b128_gemv_s1_f32in_kernel",
    "_fp8_b128_shared_gate_up_swiglu_s1_kernel",
    "_int4_g128_gemv_s1_kernel",
    "_int4_g128_gemv_s1_g2_kernel",
    "_int8_g128_gemv_s1_kernel",
    "_int4_g128_shared_gate_up_swiglu_s1_kernel",
    "_int4_g128_shared_gate_up_swiglu_s1_g2_kernel",
    "_int4_g128_gemv_s1_f32in_kernel",
    "_hc_writeback_v41_kernel",
    "_hc_writeback_sum2_kernel",
    "triton_hc_writeback",
    "triton_hc_writeback_sum2",
    "run_fp8_b32_gemv_s1",
    "run_fp8_b128_gemv_s1",
    "run_fp8_gemv_s1",
    "run_int4_g128_gemv_s1",
    "run_int8_g128_gemv_s1",
    "run_fp8_gemm_small_m",
    "run_int4_g128_gemm_small_m",
    "FastFP8LinearV8",
    "FastINT4G128LinearV8",
    "FastINT8G128FusedPairV8",
    "GpuSharedExpertV8",
]
