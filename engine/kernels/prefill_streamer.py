"""Double-Buffered Async PCIe GPU Tensor-Core Prefill Streamer for DeepSeek-V4.1-Flash.

Eliminates the CPU prefill MoE bottleneck (`H=5120, I=2304, 40L x 384E`) on consumer GPUs by
streaming active experts over PCIe into a tiny lazily-allocated double-buffered GPU staging
pool (`~58.4 MiB` total VRAM when active, `0 B` after `release()`), dequantizing on-the-fly
via Triton into a single shared BF16 scratch matrix (`22.5 MiB`), and executing SwiGLU via
BF16 Tensor Core `torch.mm` with FP32 accumulation.

Supported CPU expert buffer layouts:
  - `FMT_MXFP4_RAW` (`18,800,640 B`, primary lossless mode): 100% bit-exact untouched official
    checkpoint layout (`w1 [2304,2560]`, `w3 [2304,2560]`, `s1 [2304,160]`, `s3 [2304,160]`,
    non-transposed `w2 [5120,1152]`, `s2 [5120,72]`; interleaved even/odd FP4 E2M1 + UE8M0).
  - `FMT_MXFP4` (`18,800,640 B`): repacked transposed `w2_T [2304,2560]` (half-split 32-elem
    blocks) + untouched `w1`/`w3`.
  - `FMT_Q2_G64` (`11,059,200 B`): 3 matrices `[2304, 80, 20]` (`w1`, `w3`, transposed `w2_T`).
  - `FMT_Q3_G64` (`15,482,880 B`): 3 matrices `[2304, 80, 28]` (`w1`, `w3`, transposed `w2_T`).
Any unsupported or missing expert is returned cleanly in `fallback_eids`.
"""

from __future__ import annotations

import ctypes
from typing import Dict, List, Optional, Set, Tuple, Union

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
    D_HIDDEN,
    D_INTER,
    FMT_BYTES,
    FMT_MXFP4,
    FMT_MXFP4_EXACT_T,
    FMT_MXFP4_RAW,
    FMT_Q2_G64,
    FMT_Q3_G64,
    NUM_EXPERTS,
    ROUTED_SCALING_FACTOR,
    SWIGLU_LIMIT,
)
from engine.kernels.shard_io import (
    EXPERT_TOTAL_BYTES,
    EXPERT_W1_S_BYTES,
    EXPERT_W1_W_BYTES,
    EXPERT_W2_S_BYTES,
    EXPERT_W2_W_BYTES,
    EXPERT_W3_S_BYTES,
    EXPERT_W3_W_BYTES,
)

# ============================================================================
# 1. LOCKED V4.1 BYTE OFFSETS & GEOMETRY CONSTANTS
# ============================================================================

HALF_HIDDEN: int = D_HIDDEN // 2       # 2560
HALF_INTER: int = D_INTER // 2         # 1152
N_BLK32_HIDDEN: int = D_HIDDEN // 32   # 160
N_BLK32_INTER: int = D_INTER // 32     # 72
N_GRP64_HIDDEN: int = D_HIDDEN // 64   # 80

# Exact V4.1 MXFP4 byte offsets (matches shard_io.py & elastic_moe_v41.cpp)
OFF_W1_W: int = 0                                #          0
OFF_W3_W: int = OFF_W1_W + EXPERT_W1_W_BYTES     #  5,898,240
OFF_W1_S: int = OFF_W3_W + EXPERT_W3_W_BYTES     # 11,796,480
OFF_W3_S: int = OFF_W1_S + EXPERT_W1_S_BYTES     # 12,165,120
OFF_W2_W: int = OFF_W3_S + EXPERT_W3_S_BYTES     # 12,533,760
OFF_W2_S: int = OFF_W2_W + EXPERT_W2_W_BYTES     # 18,432,000
OFF_END: int = OFF_W2_S + EXPERT_W2_S_BYTES      # 18,800,640
assert OFF_END == EXPERT_TOTAL_BYTES == FMT_BYTES[FMT_MXFP4_RAW] == FMT_BYTES[FMT_MXFP4]

# Exact V4.1 Q2_G64 / Q3_G64 matrix & expert byte sizes
Q2_GRP_BYTES: int = 20
Q2_MAT_BYTES: int = D_INTER * N_GRP64_HIDDEN * Q2_GRP_BYTES  # 3,686,400 B
Q2_EXP_BYTES: int = 3 * Q2_MAT_BYTES                         # 11,059,200 B
assert Q2_EXP_BYTES == FMT_BYTES[FMT_Q2_G64]

Q3_GRP_BYTES: int = 28
Q3_MAT_BYTES: int = D_INTER * N_GRP64_HIDDEN * Q3_GRP_BYTES  # 5,160,960 B
Q3_EXP_BYTES: int = 3 * Q3_MAT_BYTES                         # 15,482,880 B
assert Q3_EXP_BYTES == FMT_BYTES[FMT_Q3_G64]

STAGE_SLOT_BYTES: int = EXPERT_TOTAL_BYTES                   # 18,800,640 B (max across supported formats)
W_SCRATCH_ELEMS: int = D_INTER * D_HIDDEN                    # 11,796,480 BF16 elems = 23,592,960 B (22.5 MiB)

_SUPPORTED_FMTS = frozenset((FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T, FMT_MXFP4, FMT_Q2_G64, FMT_Q3_G64))
_HAS_MM_OUT_DTYPE: Optional[bool] = None


def _mm_bf16_to_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """BF16 Tensor-Core GEMM with exact FP32 accumulation & direct FP32 output (zero BF16 epilogue loss)."""
    global _HAS_MM_OUT_DTYPE
    if _HAS_MM_OUT_DTYPE is None:
        try:
            _ = torch.mm(a[:1], b[:, :1], out_dtype=torch.float32)
            _HAS_MM_OUT_DTYPE = True
        except TypeError:
            _HAS_MM_OUT_DTYPE = False
    if _HAS_MM_OUT_DTYPE:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a, b).float()

_FP4_E2M1_VALS: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP4_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}
_UE8M0_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_fp4_lut(device: torch.device) -> torch.Tensor:
    t = _FP4_LUT_CACHE.get(device)
    if t is None:
        t = torch.tensor(_FP4_E2M1_VALS, dtype=torch.float32, device=device)
        _FP4_LUT_CACHE[device] = t
    return t


def _get_ue8m0_lut(device: torch.device) -> torch.Tensor:
    t = _UE8M0_LUT_CACHE.get(device)
    if t is None:
        bits = torch.arange(256, dtype=torch.int32) << 23
        bits[0] = 0x00400000
        bits[255] = 0
        t = bits.view(torch.float32).to(device=device)
        _UE8M0_LUT_CACHE[device] = t
    return t


# ============================================================================
# 2. TRITON DEQUANT KERNELS: OCP MXFP4 (RAW & HALF-SPLIT) + Q2_G64 + Q3_G64
# ============================================================================

if HAS_TRITON:
    @triton.jit
    def _decode_fp4_e2m1(nib_u8):
        """Bit-exact OCP MX FP4 E2M1FN nibble (`0..15`) -> FP32 in pure register ALU."""
        sign = (nib_u8 >> 3) & 1
        mag = nib_u8 & 7
        exp2 = mag >> 1
        man1 = (mag & 1).to(tl.float32)
        pow2 = ((exp2.to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
        val = tl.where(exp2 == 0, man1 * 0.5, (1.0 + 0.5 * man1) * pow2)
        return tl.where(sign != 0, -val, val)

    @triton.jit
    def _decode_ue8m0_mx(u8):
        """Bit-exact OCP MX UE8M0 (`0 -> 2^-127`, `1..254 -> 2^(s-127)`, `255 -> 0.0`)."""
        u32 = u8.to(tl.int32)
        bits = tl.where(u32 == 0, 0x00400000, tl.where(u32 < 255, u32 << 23, 0))
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _dequant_mxfp4_mat_kernel(
        w_ptr,                      # [N, K // 2] uint8 contiguous (lo=even col, hi=odd col)
        s_ptr,                      # [N, K // 32] uint8 contiguous (OCP UE8M0)
        dst_ptr,                    # [N, K] bfloat16 contiguous
        N,
        K: tl.constexpr,
        HALF_K: tl.constexpr,
        N_BLK32: tl.constexpr,
        BLK_PER_CTA: tl.constexpr,  # 8 blocks = 256 weights = 128 packed bytes = 512 B BF16
        EVEN_K: tl.constexpr,
    ):
        """Lossless OCP MXFP4 (interleaved even/odd nibbles + group-32 UE8M0) -> BF16."""
        row = tl.program_id(0)
        pid_b = tl.program_id(1)
        if row >= N:
            return
        row64 = row.to(tl.int64)

        BLK_BYTES: tl.constexpr = BLK_PER_CTA * 16
        BLK_ELEMS: tl.constexpr = BLK_PER_CTA * 32

        offs_s = tl.arange(0, BLK_PER_CTA)
        s_col = pid_b * BLK_PER_CTA + offs_s
        if EVEN_K:
            s_u8 = tl.load(s_ptr + row64 * N_BLK32 + s_col)
        else:
            s_u8 = tl.load(s_ptr + row64 * N_BLK32 + s_col, mask=s_col < N_BLK32, other=255)
        sc = _decode_ue8m0_mx(s_u8)  # [BLK_PER_CTA] fp32

        offs_w = tl.arange(0, BLK_BYTES)
        w_col = pid_b * BLK_BYTES + offs_w
        if EVEN_K:
            b = tl.load(w_ptr + row64 * HALF_K + w_col)
        else:
            b = tl.load(w_ptr + row64 * HALF_K + w_col, mask=w_col < HALF_K, other=0)

        sc_exp = tl.reshape(tl.broadcast_to(sc[:, None], (BLK_PER_CTA, 16)), (BLK_BYTES,))
        lo = (_decode_fp4_e2m1(b & 0x0F) * sc_exp).to(tl.bfloat16)
        hi = (_decode_fp4_e2m1((b >> 4) & 0x0F) * sc_exp).to(tl.bfloat16)
        out = tl.interleave(lo, hi)  # [BLK_ELEMS] bfloat16 (col 2q = lo[q], col 2q+1 = hi[q])

        offs_o = tl.arange(0, BLK_ELEMS)
        o_col = pid_b * BLK_ELEMS + offs_o
        if EVEN_K:
            tl.store(dst_ptr + row64 * K + o_col, out)
        else:
            tl.store(dst_ptr + row64 * K + o_col, out, mask=o_col < K)

    @triton.jit
    def _dequant_mxfp4_halfsplit_mat_kernel(
        w_ptr,                      # [N, K // 2] uint8 contiguous (lo=0..15, hi=16..31 per 32-blk)
        s_ptr,                      # [N, K // 32] uint8 contiguous (OCP UE8M0)
        dst_ptr,                    # [N, K] bfloat16 contiguous
        N,
        K: tl.constexpr,
        HALF_K: tl.constexpr,
        N_BLK32: tl.constexpr,
        BLK_PER_CTA: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        """Dequantize repacked `FMT_MXFP4` `w2_T` (half-split 32-element blocks) -> BF16."""
        row = tl.program_id(0)
        pid_b = tl.program_id(1)
        if row >= N:
            return
        row64 = row.to(tl.int64)

        BLK_BYTES: tl.constexpr = BLK_PER_CTA * 16
        offs_s = tl.arange(0, BLK_PER_CTA)
        s_col = pid_b * BLK_PER_CTA + offs_s
        if EVEN_K:
            s_u8 = tl.load(s_ptr + row64 * N_BLK32 + s_col)
        else:
            s_u8 = tl.load(s_ptr + row64 * N_BLK32 + s_col, mask=s_col < N_BLK32, other=255)
        sc = _decode_ue8m0_mx(s_u8)  # [BLK_PER_CTA]

        offs_w = tl.arange(0, BLK_BYTES)
        w_col = pid_b * BLK_BYTES + offs_w
        if EVEN_K:
            b = tl.load(w_ptr + row64 * HALF_K + w_col)
        else:
            b = tl.load(w_ptr + row64 * HALF_K + w_col, mask=w_col < HALF_K, other=0)

        b_2d = tl.reshape(b, (BLK_PER_CTA, 16))
        lo = (_decode_fp4_e2m1(b_2d & 0x0F) * sc[:, None]).to(tl.bfloat16)
        hi = (_decode_fp4_e2m1((b_2d >> 4) & 0x0F) * sc[:, None]).to(tl.bfloat16)

        offs_16 = tl.arange(0, 16)
        col_lo = s_col[:, None] * 32 + offs_16[None, :]
        col_hi = col_lo + 16
        dst_row = dst_ptr + row64 * K
        if EVEN_K:
            tl.store(dst_row + col_lo, lo)
            tl.store(dst_row + col_hi, hi)
        else:
            tl.store(dst_row + col_lo, lo, mask=col_lo < K)
            tl.store(dst_row + col_hi, hi, mask=col_hi < K)

    @triton.jit
    def _dequant_mxfp4_exact_t_mat_kernel(
        w_ptr,   # [2304, 2560] uint8 (half-split 32-output blocks)
        s_ptr,   # [72, 5120]   uint8 (jb-factored exact UE8M0 scales)
        dst_ptr, # [2304, 5120] bfloat16
        N,
        K: tl.constexpr,
        HALF_K: tl.constexpr,
        BLK_PER_CTA: tl.constexpr,
    ):
        """100% bit-exact GPU dequant of `FMT_MXFP4_EXACT_T` `w2_T [2304, 2560]` + `s2_T [72, 5120]` -> BF16."""
        row = tl.program_id(0)
        pid_b = tl.program_id(1)
        if row >= N:
            return
        row64 = row.to(tl.int64)
        jb64 = (row >> 5).to(tl.int64)

        BLK_BYTES: tl.constexpr = BLK_PER_CTA * 16
        offs_b = tl.arange(0, BLK_PER_CTA)
        blk_id = pid_b * BLK_PER_CTA + offs_b
        offs_w = tl.arange(0, BLK_BYTES)
        w_col = pid_b * BLK_BYTES + offs_w
        b = tl.load(w_ptr + row64 * HALF_K + w_col)
        b_2d = tl.reshape(b, (BLK_PER_CTA, 16))

        offs_16 = tl.arange(0, 16)
        col_lo = blk_id[:, None] * 32 + offs_16[None, :]
        col_hi = col_lo + 16
        s_row = s_ptr + jb64 * K
        sc_lo = _decode_ue8m0_mx(tl.load(s_row + col_lo))
        sc_hi = _decode_ue8m0_mx(tl.load(s_row + col_hi))

        lo = (_decode_fp4_e2m1(b_2d & 0x0F) * sc_lo).to(tl.bfloat16)
        hi = (_decode_fp4_e2m1((b_2d >> 4) & 0x0F) * sc_hi).to(tl.bfloat16)

        dst_row = dst_ptr + row64 * K
        tl.store(dst_row + col_lo, lo)
        tl.store(dst_row + col_hi, hi)

    @triton.jit
    def _dequant_q2_g64_mat_v41_kernel(
        src_u8_ptr,   # [2304 * 80 * 20] uint8 (4-byte aligned)
        dst_bf16_ptr, # [2304, 5120] bfloat16 contiguous
    ):
        """Dequantize one V4.1 `[2304, 5120]` `Q2_G64` matrix (`20 B / 64w`) -> BF16."""
        row = tl.program_id(0).to(tl.int64)
        g_blk = tl.program_id(1)  # 0..19, each handles 4 groups (256 weights)
        offs16 = tl.arange(0, 16)
        src_f16_ptr = src_u8_ptr.to(tl.pointer_type(tl.float16))

        for dg in tl.static_range(4):
            g = g_blk * 4 + dg
            grp_byte = (row * 80 + g) * 20
            hdr_idx = grp_byte >> 1
            sc = tl.load(src_f16_ptr + hdr_idx).to(tl.float32)
            mn = tl.load(src_f16_ptr + hdr_idx + 1).to(tl.float32)

            b = tl.load(src_u8_ptr + grp_byte + 4 + offs16).to(tl.int32)
            w0 = ((b & 3).to(tl.float32) * sc + mn).to(tl.bfloat16)
            w1 = (((b >> 2) & 3).to(tl.float32) * sc + mn).to(tl.bfloat16)
            w2 = (((b >> 4) & 3).to(tl.float32) * sc + mn).to(tl.bfloat16)
            w3 = (((b >> 6) & 3).to(tl.float32) * sc + mn).to(tl.bfloat16)

            dst_base = row * 5120 + g * 64 + offs16
            tl.store(dst_bf16_ptr + dst_base, w0)
            tl.store(dst_bf16_ptr + dst_base + 16, w1)
            tl.store(dst_bf16_ptr + dst_base + 32, w2)
            tl.store(dst_bf16_ptr + dst_base + 48, w3)

    @triton.jit
    def _dequant_q3_g64_mat_v41_kernel(
        src_u8_ptr,   # [2304 * 80 * 28] uint8 (4-byte aligned)
        dst_bf16_ptr, # [2304, 5120] bfloat16 contiguous
    ):
        """Dequantize one V4.1 `[2304, 5120]` `Q3_G64` matrix (`28 B / 64w`) -> BF16."""
        row = tl.program_id(0).to(tl.int64)
        g_blk = tl.program_id(1)  # 0..19, each handles 4 groups (256 weights)
        offs16 = tl.arange(0, 16)
        bit16 = 1 << offs16
        src_f16_ptr = src_u8_ptr.to(tl.pointer_type(tl.float16))
        src_u16_ptr = src_u8_ptr.to(tl.pointer_type(tl.uint16))

        for dg in tl.static_range(4):
            g = g_blk * 4 + dg
            grp_byte = (row * 80 + g) * 28
            hdr_idx = grp_byte >> 1
            sc = tl.load(src_f16_ptr + hdr_idx).to(tl.float32)
            mn = tl.load(src_f16_ptr + hdr_idx + 1).to(tl.float32)

            b = tl.load(src_u8_ptr + grp_byte + 4 + offs16).to(tl.int32)
            qh_base = (grp_byte + 20) >> 1
            qh0 = tl.load(src_u16_ptr + qh_base).to(tl.int32)
            qh1 = tl.load(src_u16_ptr + qh_base + 1).to(tl.int32)
            qh2 = tl.load(src_u16_ptr + qh_base + 2).to(tl.int32)
            qh3 = tl.load(src_u16_ptr + qh_base + 3).to(tl.int32)

            q0 = (b & 3) + tl.where((qh0 & bit16) != 0, 4, 0)
            q1 = ((b >> 2) & 3) + tl.where((qh1 & bit16) != 0, 4, 0)
            q2 = ((b >> 4) & 3) + tl.where((qh2 & bit16) != 0, 4, 0)
            q3 = ((b >> 6) & 3) + tl.where((qh3 & bit16) != 0, 4, 0)

            dst_base = row * 5120 + g * 64 + offs16
            tl.store(dst_bf16_ptr + dst_base, (q0.to(tl.float32) * sc + mn).to(tl.bfloat16))
            tl.store(dst_bf16_ptr + dst_base + 16, (q1.to(tl.float32) * sc + mn).to(tl.bfloat16))
            tl.store(dst_bf16_ptr + dst_base + 32, (q2.to(tl.float32) * sc + mn).to(tl.bfloat16))
            tl.store(dst_bf16_ptr + dst_base + 48, (q3.to(tl.float32) * sc + mn).to(tl.bfloat16))


# ============================================================================
# 3. PUBLIC MATRIX DEQUANT HELPERS
# ============================================================================

@torch.no_grad()
def dequant_mxfp4_mat_gpu(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    dst_bf16: torch.Tensor,
) -> torch.Tensor:
    """Lossless GPU dequant of an official OCP MXFP4 matrix (`w_u8 [N, K//2]`, `s_u8 [N, K//32]`)
    into pre-allocated contiguous BF16 `dst_bf16 [N, K]`.

    Nibble order: low nibble = even column (`2*q`), high nibble = odd column (`2*q + 1`).
    Scale decode: OCP UE8M0 (`0 -> 2^-127`, `1..254 -> 2^(s-127)`, `255 -> 0.0`).
    """
    if w_u8.ndim != 2 or s_u8.ndim != 2 or dst_bf16.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors, got w={tuple(w_u8.shape)}, s={tuple(s_u8.shape)}, dst={tuple(dst_bf16.shape)}"
        )
    N, half_K = int(w_u8.shape[0]), int(w_u8.shape[1])
    K = half_K * 2
    if (K % 32) != 0:
        raise ValueError(f"K={K} must be divisible by 32 for MXFP4 group-32 scales")
    n_blk32 = K // 32
    if tuple(s_u8.shape) != (N, n_blk32):
        raise ValueError(f"Expected s_u8 shape {(N, n_blk32)}, got {tuple(s_u8.shape)}")
    if tuple(dst_bf16.shape) != (N, K):
        raise ValueError(f"Expected dst_bf16 shape {(N, K)}, got {tuple(dst_bf16.shape)}")
    if dst_bf16.dtype != torch.bfloat16 or not dst_bf16.is_contiguous():
        raise ValueError("dst_bf16 must be a contiguous bfloat16 tensor")

    w_c = w_u8.contiguous().view(torch.uint8)
    s_c = s_u8.contiguous().view(torch.uint8)

    if HAS_TRITON and dst_bf16.is_cuda:
        blk_per_cta = 8
        grid_b = triton.cdiv(n_blk32, blk_per_cta)
        _dequant_mxfp4_mat_kernel[(N, grid_b)](
            w_c,
            s_c,
            dst_bf16,
            N,
            K=K,
            HALF_K=half_K,
            N_BLK32=n_blk32,
            BLK_PER_CTA=blk_per_cta,
            EVEN_K=(n_blk32 % blk_per_cta == 0),
            num_warps=2,
        )
        return dst_bf16

    dev = dst_bf16.device
    fp4_lut = _get_fp4_lut(dev)
    ue8_lut = _get_ue8m0_lut(dev)
    wb = w_c.to(dev).view(N, n_blk32, 16)
    lo = fp4_lut[(wb & 0x0F).to(torch.int64)]
    hi = fp4_lut[((wb >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(N, n_blk32, 32)
    sc = ue8_lut[s_c.to(dev).to(torch.int64)].unsqueeze(-1)
    dst_bf16.copy_((vals * sc).reshape(N, K).to(torch.bfloat16))
    return dst_bf16


@torch.no_grad()
def dequant_mxfp4_exact_t_mat_gpu(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    dst_bf16: torch.Tensor,
) -> torch.Tensor:
    """100% bit-exact GPU dequant of `FMT_MXFP4_EXACT_T` `w2_T [2304, 2560]` + `s2_T [72, 5120]` -> BF16."""
    N, half_K = int(w_u8.shape[0]), int(w_u8.shape[1])
    K = half_K * 2
    n_blk32 = K // 32
    w_c = w_u8.contiguous().view(torch.uint8)
    s_c = s_u8.contiguous().view(torch.uint8)

    if HAS_TRITON and dst_bf16.is_cuda and (n_blk32 % 8 == 0):
        blk_per_cta = 8
        grid_b = n_blk32 // blk_per_cta
        _dequant_mxfp4_exact_t_mat_kernel[(N, grid_b)](
            w_c,
            s_c,
            dst_bf16,
            N,
            K=K,
            HALF_K=half_K,
            BLK_PER_CTA=blk_per_cta,
            num_warps=2,
        )
        return dst_bf16

    dev = dst_bf16.device
    fp4_lut = _get_fp4_lut(dev)
    ue8_lut = _get_ue8m0_lut(dev)
    wb = w_c.to(dev).view(N, n_blk32, 16)
    lo = fp4_lut[(wb & 0x0F).to(torch.int64)]
    hi = fp4_lut[((wb >> 4) & 0x0F).to(torch.int64)]
    vals = torch.cat((lo, hi), dim=-1).reshape(N, K)
    sc = ue8_lut[s_c.to(dev).to(torch.int64)].repeat_interleave(32, dim=0)
    dst_bf16.copy_((vals * sc).to(torch.bfloat16))
    return dst_bf16


@torch.no_grad()
def dequant_mxfp4_halfsplit_mat_gpu(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    dst_bf16: torch.Tensor,
) -> torch.Tensor:
    """GPU dequant of repacked `FMT_MXFP4` `w2_T` (half-split 32-elem blocks) into `dst_bf16 [N, K]`."""
    N, half_K = int(w_u8.shape[0]), int(w_u8.shape[1])
    K = half_K * 2
    n_blk32 = K // 32
    w_c = w_u8.contiguous().view(torch.uint8)
    s_c = s_u8.contiguous().view(torch.uint8)

    if HAS_TRITON and dst_bf16.is_cuda:
        blk_per_cta = 8
        grid_b = triton.cdiv(n_blk32, blk_per_cta)
        _dequant_mxfp4_halfsplit_mat_kernel[(N, grid_b)](
            w_c,
            s_c,
            dst_bf16,
            N,
            K=K,
            HALF_K=half_K,
            N_BLK32=n_blk32,
            BLK_PER_CTA=blk_per_cta,
            EVEN_K=(n_blk32 % blk_per_cta == 0),
            num_warps=2,
        )
        return dst_bf16

    dev = dst_bf16.device
    fp4_lut = _get_fp4_lut(dev)
    ue8_lut = _get_ue8m0_lut(dev)
    wb = w_c.to(dev).view(N, n_blk32, 16)
    lo = fp4_lut[(wb & 0x0F).to(torch.int64)]
    hi = fp4_lut[((wb >> 4) & 0x0F).to(torch.int64)]
    vals = torch.cat((lo, hi), dim=-1)
    sc = ue8_lut[s_c.to(dev).to(torch.int64)].unsqueeze(-1)
    dst_bf16.copy_((vals * sc).reshape(N, K).to(torch.bfloat16))
    return dst_bf16


@torch.no_grad()
def dequant_mxfp4_exact_t_mat_gpu(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    dst_bf16: torch.Tensor,
) -> torch.Tensor:
    """100% bit-exact GPU dequant of `FMT_MXFP4_EXACT_T` `w2_T [2304, 2560]` + `s2_T [72, 5120]` -> BF16."""
    N, half_K = int(w_u8.shape[0]), int(w_u8.shape[1])
    K = half_K * 2
    n_blk32 = K // 32
    w_c = w_u8.contiguous().view(torch.uint8)
    s_c = s_u8.contiguous().view(torch.uint8)

    if HAS_TRITON and dst_bf16.is_cuda and (n_blk32 % 8 == 0):
        blk_per_cta = 8
        grid_b = n_blk32 // blk_per_cta
        _dequant_mxfp4_exact_t_mat_kernel[(N, grid_b)](
            w_c,
            s_c,
            dst_bf16,
            N,
            K=K,
            HALF_K=half_K,
            BLK_PER_CTA=blk_per_cta,
            num_warps=2,
        )
        return dst_bf16

    dev = dst_bf16.device
    fp4_lut = _get_fp4_lut(dev)
    ue8_lut = _get_ue8m0_lut(dev)
    wb = w_c.to(dev).view(N, n_blk32, 16)
    lo = fp4_lut[(wb & 0x0F).to(torch.int64)]
    hi = fp4_lut[((wb >> 4) & 0x0F).to(torch.int64)]
    vals = torch.cat((lo, hi), dim=-1).reshape(N, K)
    sc = ue8_lut[s_c.to(dev).to(torch.int64)].repeat_interleave(32, dim=0)
    dst_bf16.copy_((vals * sc).to(torch.bfloat16))
    return dst_bf16


@torch.no_grad()
def dequant_q2_g64_mat_gpu(src_u8_mat: torch.Tensor, dst_bf16: torch.Tensor) -> torch.Tensor:
    """GPU dequant of one V4.1 `Q2_G64` matrix (`3,686,400 B`) into `dst_bf16 [2304, 5120]`."""
    src_c = src_u8_mat.contiguous().view(torch.uint8)
    if HAS_TRITON and dst_bf16.is_cuda:
        _dequant_q2_g64_mat_v41_kernel[(D_INTER, N_GRP64_HIDDEN // 4)](
            src_c, dst_bf16, num_warps=4
        )
        return dst_bf16
    g = src_c.view(D_INTER, N_GRP64_HIDDEN, Q2_GRP_BYTES)
    hdr = g[:, :, :4].contiguous().view(torch.float16).to(torch.float32)
    sc, mn = hdr[:, :, 0:1], hdr[:, :, 1:2]
    pq2 = g[:, :, 4:20]
    q64 = torch.cat(
        (
            (pq2 & 0x03).to(torch.float32),
            ((pq2 >> 2) & 0x03).to(torch.float32),
            ((pq2 >> 4) & 0x03).to(torch.float32),
            ((pq2 >> 6) & 0x03).to(torch.float32),
        ),
        dim=-1,
    )
    dst_bf16.copy_((q64 * sc + mn).reshape(D_INTER, D_HIDDEN).to(torch.bfloat16))
    return dst_bf16


@torch.no_grad()
def dequant_q3_g64_mat_gpu(src_u8_mat: torch.Tensor, dst_bf16: torch.Tensor) -> torch.Tensor:
    """GPU dequant of one V4.1 `Q3_G64` matrix (`5,160,960 B`) into `dst_bf16 [2304, 5120]`."""
    src_c = src_u8_mat.contiguous().view(torch.uint8)
    if HAS_TRITON and dst_bf16.is_cuda:
        _dequant_q3_g64_mat_v41_kernel[(D_INTER, N_GRP64_HIDDEN // 4)](
            src_c, dst_bf16, num_warps=4
        )
        return dst_bf16
    g = src_c.view(D_INTER, N_GRP64_HIDDEN, Q3_GRP_BYTES)
    hdr = g[:, :, :4].contiguous().view(torch.float16).to(torch.float32)
    sc, mn = hdr[:, :, 0:1], hdr[:, :, 1:2]
    pq2 = g[:, :, 4:20]
    qh_u16 = g[:, :, 20:28].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    bits = torch.arange(16, dtype=torch.int32, device=src_c.device)
    hi = ((qh_u16.unsqueeze(-1) >> bits) & 1) << 2
    q64 = torch.cat(
        (
            (pq2 & 0x03).to(torch.int32) | hi[:, :, 0, :],
            ((pq2 >> 2) & 0x03).to(torch.int32) | hi[:, :, 1, :],
            ((pq2 >> 4) & 0x03).to(torch.int32) | hi[:, :, 2, :],
            ((pq2 >> 6) & 0x03).to(torch.int32) | hi[:, :, 3, :],
        ),
        dim=-1,
    ).to(torch.float32)
    dst_bf16.copy_((q64 * sc + mn).reshape(D_INTER, D_HIDDEN).to(torch.bfloat16))
    return dst_bf16


# ============================================================================
# 4. DOUBLE-BUFFERED ASYNC PCIe STREAMING + TENSOR-CORE PREFILL EXECUTOR
# ============================================================================

class GpuPrefillMoeStreamerV41:
    """Lazily-allocated double-buffered GPU MoE prefill streamer for DeepSeek-V4.1-Flash.

    Memory footprint when allocated:
      - `w_bf16_flat`:  `2304 * 5120 * 2 B` = `22.500 MiB` VRAM (shared scratch for w1, w3, w2)
      - `stage_gpu[2]`: `2 * 18,800,640 B`  = `35.859 MiB` VRAM (ping-pong H2D targets)
      - Total VRAM:     **`58.359 MiB`** (`0 B` before `ensure_allocated()` or after `release()`)
      - `stage_pin[2]`: `2 * 18,800,640 B`  = `35.859 MiB` pinned host RAM

    Overlaps CPU->pinned staging and PCIe H2D of expert `i + 1` on a dedicated `h2d_stream`
    against Triton dequant + BF16 Tensor Core `torch.mm` of expert `i` on the active compute
    stream, preserving 100% bit-exact weight precision for `FMT_MXFP4_RAW` and exact V4.1
    router weight normalization before applying `ablation_set` or `gpu_skip_set`.
    """

    def __init__(self, device: Union[torch.device, str, int]) -> None:
        self.device: torch.device = torch.device(f"cuda:{device}") if isinstance(device, int) else torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"GpuPrefillMoeStreamerV41 requires a CUDA device, got {self.device}")
        self._allocated: bool = False
        self.w_bf16_flat: Optional[torch.Tensor] = None
        self.stage_gpu: List[torch.Tensor] = []
        self.stage_pin: List[torch.Tensor] = []
        self.h2d_stream: Optional[torch.cuda.Stream] = None
        self.h2d_done: List[torch.cuda.Event] = []
        self.cmp_done: List[torch.cuda.Event] = []
        self._slot_busy: List[bool] = [False, False]

    @property
    def is_allocated(self) -> bool:
        return self._allocated

    @property
    def allocated_vram_bytes(self) -> int:
        if not self._allocated:
            return 0
        n = int(self.w_bf16_flat.numel() * self.w_bf16_flat.element_size()) if self.w_bf16_flat is not None else 0
        for t in self.stage_gpu:
            n += int(t.numel() * t.element_size())
        return n

    def ensure_allocated(self) -> None:
        """Lazily allocate `~58.36 MiB` GPU staging + BF16 scratch and `~35.86 MiB` pinned RAM."""
        if self._allocated:
            return
        self.w_bf16_flat = torch.empty((W_SCRATCH_ELEMS,), dtype=torch.bfloat16, device=self.device)
        self.stage_gpu = [
            torch.empty((STAGE_SLOT_BYTES,), dtype=torch.uint8, device=self.device),
            torch.empty((STAGE_SLOT_BYTES,), dtype=torch.uint8, device=self.device),
        ]
        self.stage_pin = [
            torch.empty((STAGE_SLOT_BYTES,), dtype=torch.uint8, pin_memory=True),
            torch.empty((STAGE_SLOT_BYTES,), dtype=torch.uint8, pin_memory=True),
        ]
        self.h2d_stream = torch.cuda.Stream(device=self.device)
        self.h2d_done = [torch.cuda.Event() for _ in range(2)]
        self.cmp_done = [torch.cuda.Event() for _ in range(2)]
        self._slot_busy = [False, False]
        self._allocated = True

    def release(self, empty_cache: bool = False) -> None:
        """Synchronize pending staging work and free all GPU & pinned staging buffers back to 0 B."""
        if not self._allocated:
            return
        try:
            if self.h2d_stream is not None:
                self.h2d_stream.synchronize()
            torch.cuda.current_stream(self.device).synchronize()
        except Exception:
            pass
        self.w_bf16_flat = None
        self.stage_gpu = []
        self.stage_pin = []
        self.h2d_stream = None
        self.h2d_done = []
        self.cmp_done = []
        self._slot_busy = [False, False]
        self._allocated = False
        if empty_cache:
            torch.cuda.empty_cache()

    @staticmethod
    def _group_routes_gpu(
        r_indices: torch.Tensor,
        r_scores: torch.Tensor,
        r_scale: float,
        num_exp: int = NUM_EXPERTS,
    ) -> Tuple[List[int], List[torch.Tensor], List[torch.Tensor]]:
        """Normalize routing weights across all `k_raw` selected experts (`* r_scale / (sum + 1e-20)`)
        and group `(tok_idx, weight)` pairs by ascending unique `eid` on GPU."""
        S, k_raw = int(r_indices.shape[0]), int(r_indices.shape[1])
        idx_i64 = r_indices.to(dtype=torch.int64)
        sc_f32 = r_scores.to(dtype=torch.float32)

        # Official V4.1 normalization across ALL k_raw experts BEFORE any ablation / GPU-hub skip
        denom = sc_f32.sum(dim=-1, keepdim=True) + 1e-20
        wts_f32 = sc_f32 * (float(r_scale) / denom)

        flat_e = idx_i64.reshape(-1)
        flat_w = wts_f32.reshape(-1)
        flat_t = (
            torch.arange(S, device=idx_i64.device, dtype=torch.int64)
            .unsqueeze(1)
            .expand(S, k_raw)
            .reshape(-1)
        )

        valid = (flat_e >= 0) & (flat_e < int(num_exp))
        flat_e = flat_e[valid]
        flat_w = flat_w[valid]
        flat_t = flat_t[valid]
        if flat_e.numel() == 0:
            return [], [], []

        order = torch.argsort(flat_e, stable=True)
        se = flat_e[order]
        st = flat_t[order]
        sw = flat_w[order]

        uniq_e, counts = torch.unique_consecutive(se, return_counts=True)
        eids = uniq_e.cpu().tolist()
        cnts = counts.cpu().tolist()
        t_groups: List[torch.Tensor] = []
        w_groups: List[torch.Tensor] = []
        off = 0
        for c in cnts:
            t_groups.append(st[off : off + c])
            w_groups.append(sw[off : off + c])
            off += c
        return eids, t_groups, w_groups

    @torch.no_grad()
    def run_streamed_cpu_experts_batch(
        self,
        x_2d_bf16: torch.Tensor,
        r_indices: torch.Tensor,
        r_scores: torch.Tensor,
        bundles_by_eid: Dict[int, Tuple[torch.Tensor, int]],
        r_scale: float = ROUTED_SCALING_FACTOR,
        swiglu_limit: float = SWIGLU_LIMIT,
        ablation_set: Optional[Set[int]] = None,
        gpu_skip_set: Optional[Set[int]] = None,
    ) -> Tuple[torch.Tensor, List[int]]:
        """Stream active CPU experts over PCIe into the double buffer and compute SwiGLU on GPU.

        Args:
            x_2d_bf16: `[S, 5120]` BF16 hidden states on GPU.
            r_indices: `[S, k_raw]` int32/int64 top-k expert IDs on GPU.
            r_scores: `[S, k_raw]` fp32/bf16 unbiased top-k router scores on GPU.
            bundles_by_eid: Mapping `eid -> (cpu_u8_buf, fmt)`.
            r_scale: Router scaling factor (V4.1 default `1.5`).
            swiglu_limit: SwiGLU clamp limit (V4.1 default `10.0`).
            ablation_set: Optional set of ablated `eid`s (zeroed without distorting surviving weights).
            gpu_skip_set: Optional set of `eid`s computed separately on GPU (e.g. resident hot hubs).

        Returns:
            `(out_bf16 [S, 5120], fallback_eids)` where `fallback_eids` lists any active non-skipped
            experts that are missing from `bundles_by_eid` or stored in an unsupported format.
        """
        if x_2d_bf16.ndim != 2 or int(x_2d_bf16.shape[1]) != D_HIDDEN:
            raise ValueError(f"Expected x_2d_bf16 shape [S, {D_HIDDEN}], got {tuple(x_2d_bf16.shape)}")
        S = int(x_2d_bf16.shape[0])
        if S == 0:
            return torch.empty((0, D_HIDDEN), dtype=torch.bfloat16, device=self.device), []

        x_gpu = x_2d_bf16
        if x_gpu.device != self.device or x_gpu.dtype != torch.bfloat16 or not x_gpu.is_contiguous():
            x_gpu = x_gpu.to(device=self.device, dtype=torch.bfloat16).contiguous()

        idx_gpu = r_indices if r_indices.device == self.device else r_indices.to(self.device)
        sc_gpu = r_scores if r_scores.device == self.device else r_scores.to(self.device)

        out_f32 = torch.zeros((S, D_HIDDEN), dtype=torch.float32, device=self.device)
        eids, t_groups, w_groups = self._group_routes_gpu(idx_gpu, sc_gpu, r_scale=r_scale, num_exp=NUM_EXPERTS)
        if not eids:
            return out_f32.to(torch.bfloat16), []

        gpu_jobs: List[Tuple[torch.Tensor, int, int, torch.Tensor, torch.Tensor]] = []
        fallback_eids: List[int] = []

        for e, t_idx, w_e in zip(eids, t_groups, w_groups):
            if ablation_set is not None and e in ablation_set:
                continue
            if gpu_skip_set is not None and e in gpu_skip_set:
                continue
            entry = bundles_by_eid.get(e)
            if entry is None:
                fallback_eids.append(e)
                continue
            buf, fmt_i = entry[0], int(entry[1])
            if fmt_i not in _SUPPORTED_FMTS:
                fallback_eids.append(e)
                continue
            nbytes = int(FMT_BYTES[fmt_i])
            buf_u8 = buf.contiguous().view(torch.uint8).reshape(-1)
            if int(buf_u8.numel()) < nbytes:
                raise ValueError(
                    f"Expert {e} buffer too small for fmt={fmt_i}: {int(buf_u8.numel())} < {nbytes}"
                )
            gpu_jobs.append((buf_u8, fmt_i, nbytes, t_idx, w_e))

        n_jobs = len(gpu_jobs)
        if n_jobs == 0:
            return out_f32.to(torch.bfloat16), fallback_eids

        self.ensure_allocated()
        assert self.w_bf16_flat is not None and self.h2d_stream is not None

        def_stream = torch.cuda.current_stream(self.device)
        h2d_stream = self.h2d_stream
        w_ixh = self.w_bf16_flat.view(D_INTER, D_HIDDEN)   # [2304, 5120]
        w_hxi = self.w_bf16_flat.view(D_HIDDEN, D_INTER)   # [5120, 2304]
        lim = float(swiglu_limit)
        direct_pinned_slots: List[int] = []

        def _kick_h2d(job_i: int, slot: int) -> None:
            buf_src, _, nbytes, _, _ = gpu_jobs[job_i]
            slot_busy = self._slot_busy[slot]
            if buf_src.is_cuda:
                with torch.cuda.stream(h2d_stream):
                    if slot_busy:
                        h2d_stream.wait_event(self.cmp_done[slot])
                    self.stage_gpu[slot][:nbytes].copy_(buf_src[:nbytes], non_blocking=True)
                    self.h2d_done[slot].record(h2d_stream)
                self.h2d_done[slot].query()
                return

            if buf_src.is_pinned():
                with torch.cuda.stream(h2d_stream):
                    if slot_busy:
                        h2d_stream.wait_event(self.cmp_done[slot])
                    self.stage_gpu[slot][:nbytes].copy_(buf_src[:nbytes], non_blocking=True)
                    self.h2d_done[slot].record(h2d_stream)
                self.h2d_done[slot].query()
                direct_pinned_slots.append(slot)
                return

            if slot_busy:
                # Wait until previous DMA finished reading stage_pin[slot] before overwriting it on CPU
                self.h2d_done[slot].synchronize()
            # Direct SIMD memmove avoids PyTorch CPU OpenMP wakeup overhead (~29 GB/s single-thread DDR5)
            ctypes.memmove(int(self.stage_pin[slot].data_ptr()), int(buf_src.data_ptr()), nbytes)
            with torch.cuda.stream(h2d_stream):
                if slot_busy:
                    h2d_stream.wait_event(self.cmp_done[slot])
                self.stage_gpu[slot][:nbytes].copy_(self.stage_pin[slot][:nbytes], non_blocking=True)
                self.h2d_done[slot].record(h2d_stream)
            # Non-blocking event query flushes WDDM command queue immediately so PCIe DMA overlaps cleanly
            self.h2d_done[slot].query()

        # Prime slot 0
        _kick_h2d(0, 0)

        for i in range(n_jobs):
            cur_slot = i & 1
            nxt_slot = 1 - cur_slot

            # Overlap: kick H2D of job `i + 1` into `nxt_slot` while GPU executes job `i` on `cur_slot`
            if i + 1 < n_jobs:
                _kick_h2d(i + 1, nxt_slot)

            _, fmt_i, _, t_idx, w_e = gpu_jobs[i]
            def_stream.wait_event(self.h2d_done[cur_slot])
            sg = self.stage_gpu[cur_slot]
            x_e = x_gpu.index_select(0, t_idx)  # [m, 5120] bf16

            if fmt_i == FMT_MXFP4_RAW:
                dequant_mxfp4_mat_gpu(
                    sg[OFF_W1_W:OFF_W3_W].view(D_INTER, HALF_HIDDEN),
                    sg[OFF_W1_S:OFF_W3_S].view(D_INTER, N_BLK32_HIDDEN),
                    w_ixh,
                )
                g = F.silu(_mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(max=lim))

                dequant_mxfp4_mat_gpu(
                    sg[OFF_W3_W:OFF_W1_S].view(D_INTER, HALF_HIDDEN),
                    sg[OFF_W3_S:OFF_W2_W].view(D_INTER, N_BLK32_HIDDEN),
                    w_ixh,
                )
                u = _mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(-lim, lim)
                act = (g * u).to(torch.bfloat16)

                # Non-transposed w2 [5120, 2304] -> y = act @ w2.T
                dequant_mxfp4_mat_gpu(
                    sg[OFF_W2_W:OFF_W2_S].view(D_HIDDEN, HALF_INTER),
                    sg[OFF_W2_S:OFF_END].view(D_HIDDEN, N_BLK32_INTER),
                    w_hxi,
                )
                y = _mm_bf16_to_f32(act, w_hxi.t())

            elif fmt_i == FMT_MXFP4_EXACT_T:
                dequant_mxfp4_mat_gpu(
                    sg[OFF_W1_W:OFF_W3_W].view(D_INTER, HALF_HIDDEN),
                    sg[OFF_W1_S:OFF_W3_S].view(D_INTER, N_BLK32_HIDDEN),
                    w_ixh,
                )
                g = F.silu(_mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(max=lim))

                dequant_mxfp4_mat_gpu(
                    sg[OFF_W3_W:OFF_W1_S].view(D_INTER, HALF_HIDDEN),
                    sg[OFF_W3_S:OFF_W2_W].view(D_INTER, N_BLK32_HIDDEN),
                    w_ixh,
                )
                u = _mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(-lim, lim)
                act = (g * u).to(torch.bfloat16)

                dequant_mxfp4_exact_t_mat_gpu(
                    sg[OFF_W2_W:OFF_W2_S].view(D_INTER, HALF_HIDDEN),
                    sg[OFF_W2_S:OFF_END].view(N_BLK32_INTER, D_HIDDEN),
                    w_ixh,
                )
                y = _mm_bf16_to_f32(act, w_ixh)

            elif fmt_i == FMT_MXFP4:
                dequant_mxfp4_mat_gpu(
                    sg[OFF_W1_W:OFF_W3_W].view(D_INTER, HALF_HIDDEN),
                    sg[OFF_W1_S:OFF_W3_S].view(D_INTER, N_BLK32_HIDDEN),
                    w_ixh,
                )
                g = F.silu(_mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(max=lim))

                dequant_mxfp4_mat_gpu(
                    sg[OFF_W3_W:OFF_W1_S].view(D_INTER, HALF_HIDDEN),
                    sg[OFF_W3_S:OFF_W2_W].view(D_INTER, N_BLK32_HIDDEN),
                    w_ixh,
                )
                u = _mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(-lim, lim)
                act = (g * u).to(torch.bfloat16)

                # Transposed repacked w2_T [2304, 5120] -> y = act @ w2_T
                dequant_mxfp4_halfsplit_mat_gpu(
                    sg[OFF_W2_W:OFF_W2_S].view(D_INTER, HALF_HIDDEN),
                    sg[OFF_W2_S:OFF_END].view(D_INTER, N_BLK32_HIDDEN),
                    w_ixh,
                )
                y = _mm_bf16_to_f32(act, w_ixh)

            elif fmt_i == FMT_Q2_G64:
                dequant_q2_g64_mat_gpu(sg[0:Q2_MAT_BYTES], w_ixh)
                g = F.silu(_mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(max=lim))

                dequant_q2_g64_mat_gpu(sg[Q2_MAT_BYTES : 2 * Q2_MAT_BYTES], w_ixh)
                u = _mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(-lim, lim)
                act = (g * u).to(torch.bfloat16)

                dequant_q2_g64_mat_gpu(sg[2 * Q2_MAT_BYTES : Q2_EXP_BYTES], w_ixh)
                y = _mm_bf16_to_f32(act, w_ixh)

            else:  # FMT_Q3_G64
                dequant_q3_g64_mat_gpu(sg[0:Q3_MAT_BYTES], w_ixh)
                g = F.silu(_mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(max=lim))

                dequant_q3_g64_mat_gpu(sg[Q3_MAT_BYTES : 2 * Q3_MAT_BYTES], w_ixh)
                u = _mm_bf16_to_f32(x_e, w_ixh.t()).clamp_(-lim, lim)
                act = (g * u).to(torch.bfloat16)

                dequant_q3_g64_mat_gpu(sg[2 * Q3_MAT_BYTES : Q3_EXP_BYTES], w_ixh)
                y = _mm_bf16_to_f32(act, w_ixh)

            out_f32.index_add_(0, t_idx, y * w_e.unsqueeze(1))
            self.cmp_done[cur_slot].record(def_stream)
            self.cmp_done[cur_slot].query()
            self._slot_busy[cur_slot] = True

        # If any caller-owned pinned host buffers were DMA'd directly without staging, wait on
        # their DMA completion so the caller may safely mutate/free those buffers upon return.
        if direct_pinned_slots:
            for s_id in set(direct_pinned_slots):
                self.h2d_done[s_id].synchronize()

        return out_f32.to(torch.bfloat16), fallback_eids


__all__ = [
    "GpuPrefillMoeStreamerV41",
    "OFF_END",
    "OFF_W1_S",
    "OFF_W1_W",
    "OFF_W2_S",
    "OFF_W2_W",
    "OFF_W3_S",
    "OFF_W3_W",
    "Q2_EXP_BYTES",
    "Q2_MAT_BYTES",
    "Q3_EXP_BYTES",
    "Q3_MAT_BYTES",
    "STAGE_SLOT_BYTES",
    "W_SCRATCH_ELEMS",
    "dequant_mxfp4_halfsplit_mat_gpu",
    "dequant_mxfp4_mat_gpu",
    "dequant_q2_g64_mat_gpu",
    "dequant_q3_g64_mat_gpu",
]
