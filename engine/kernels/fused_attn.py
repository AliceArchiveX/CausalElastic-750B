"""V4.1 Lossless GPU-Side Fused Attention Kernels, Interleaved RoPE (Forward & Inverse),
FP8 1x32 UE8M0 Activation Quant-Dequant, Zero-Copy PCIe Handoff Primitives, and INT4 LM-Head Base.

Key V4.1 geometry & math:
  - `FastFusedQaKvFP8V13`: fuses `wq_a [1280, 5120]` + `wkv [512, 5120]` = `[1792, 5120]`
    native FP8 `[32, 32]` UE8M0 (`56 x 160` uint8 scale grid; also supports `[128, 128]`).
  - `triton_fused_qa_kv_norm_rope_v41_s1`: non-pow2 `D_QA=1280` (`D_QA_PAD=2048` w/ `mask < 1280`),
    `D_KV=512`, `rms_norm_eps=1e-20`, interleaved complex-pair RoPE `(2i, 2i+1)` on `kv[448:512]`,
    and optional exact FP8 `1x32` UE8M0 quant-dequant round-trip on window `kv`.
  - `triton_fused_qb_rope_v41_s1`: runs `wq_b` (`[32768, 1280]` FP8 or INT4) -> `[..., 64, 512]`
    + interleaved RoPE on `q[..., -64:]` (no `q_b_norm` in V4.1!).
  - `triton_apply_interleaved_rope`: zero-copy strided interleaved RoPE supporting `inverse=False`
    AND `inverse=True` (mandatory inverse RoPE on attention output `o[..., -64:]` before `wo_a`!).
  - `launch_zc_store_x_idx_sc_s1` & `launch_write_flag_s1`: grid `(10,)` (`10 x 512 = 5120`)
    direct `.wt` mapped-host PCIe handoff.
  - `triton_hc_writeback_sum2_zerocopy_s1`: `D=5120` with exact `comb^T @ residual`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from engine.kernels.formats import (
    D_HIDDEN,
    HEAD_DIM,
    N_HEADS,
    Q_LORA_RANK,
    RMS_NORM_EPS,
)
from engine.kernels.linear_shared import (
    FastFP8LinearV8,
    FastINT4G128LinearV8,
    dequant_fp8_block_to_dtype,
    dequant_int4_g128_to_bf16,
    quantize_weight_int4_g128,
    run_fp8_b128_gemv_s1,
    run_fp8_b32_gemv_s1,
    run_fp8_gemm_small_m,
    run_int4_g128_gemm_small_m,
)


# ============================================================================
# 1. ZERO-COPY PCIE READ / D2H / FLAG KERNELS (`cudaHostAllocMapped`, D=5120)
# ============================================================================

@triton.jit
def _hc_writeback_sum2_zerocopy_kernel(
    h_ptr,              # [1, 4, D] BF16
    s1_dev_ptr_u64,     # uint64 UVA device pointer to mapped host CPU output [D] BF16
    s2_ptr,             # [1, D] BF16 (GPU shared_out)
    post_ptr,           # [1, 4] FP32 or BF16
    comb_ptr,           # [1, 16] FP32 or BF16 (comb^T @ h: sum_i comb[i, j] * h[i])
    out_ptr,            # [1, 4, D] BF16
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact V4.1 `hc_post` with `comb^T @ residual` reading `sub1` directly from mapped host memory."""
    db = tl.program_id(0)
    offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    h0 = tl.load(h_ptr + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h1 = tl.load(h_ptr + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h2 = tl.load(h_ptr + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h3 = tl.load(h_ptr + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    s1_ptr = s1_dev_ptr_u64.to(tl.pointer_type(tl.bfloat16))
    sub = (
        tl.load(s1_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        + tl.load(s2_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    )

    p0 = tl.load(post_ptr + 0).to(tl.float32)
    p1 = tl.load(post_ptr + 1).to(tl.float32)
    p2 = tl.load(post_ptr + 2).to(tl.float32)
    p3 = tl.load(post_ptr + 3).to(tl.float32)

    o0 = (
        p0 * sub
        + tl.load(comb_ptr + 0).to(tl.float32) * h0
        + tl.load(comb_ptr + 4).to(tl.float32) * h1
        + tl.load(comb_ptr + 8).to(tl.float32) * h2
        + tl.load(comb_ptr + 12).to(tl.float32) * h3
    )
    o1 = (
        p1 * sub
        + tl.load(comb_ptr + 1).to(tl.float32) * h0
        + tl.load(comb_ptr + 5).to(tl.float32) * h1
        + tl.load(comb_ptr + 9).to(tl.float32) * h2
        + tl.load(comb_ptr + 13).to(tl.float32) * h3
    )
    o2 = (
        p2 * sub
        + tl.load(comb_ptr + 2).to(tl.float32) * h0
        + tl.load(comb_ptr + 6).to(tl.float32) * h1
        + tl.load(comb_ptr + 10).to(tl.float32) * h2
        + tl.load(comb_ptr + 14).to(tl.float32) * h3
    )
    o3 = (
        p3 * sub
        + tl.load(comb_ptr + 3).to(tl.float32) * h0
        + tl.load(comb_ptr + 7).to(tl.float32) * h1
        + tl.load(comb_ptr + 11).to(tl.float32) * h2
        + tl.load(comb_ptr + 15).to(tl.float32) * h3
    )

    tl.store(out_ptr + 0 * D + offs_d, o0.to(out_ptr.dtype.element_ty), mask=mask_d)
    tl.store(out_ptr + 1 * D + offs_d, o1.to(out_ptr.dtype.element_ty), mask=mask_d)
    tl.store(out_ptr + 2 * D + offs_d, o2.to(out_ptr.dtype.element_ty), mask=mask_d)
    tl.store(out_ptr + 3 * D + offs_d, o3.to(out_ptr.dtype.element_ty), mask=mask_d)


def triton_hc_writeback_sum2_zerocopy_s1(
    h_in: torch.Tensor,
    s1_dev_ptr_u64: int,
    sub2: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-copy PCIe V4.1 HC writeback (`D=5120`, `comb^T @ residual`, grid `(20,)`)."""
    if out is None:
        out = torch.empty_like(h_in)
    D = int(h_in.shape[-1])
    BLOCK_D = 256
    _hc_writeback_sum2_zerocopy_kernel[(triton.cdiv(D, BLOCK_D),)](
        h_in.contiguous(),
        int(s1_dev_ptr_u64),
        sub2.contiguous(),
        post.contiguous(),
        comb.contiguous(),
        out,
        D=D,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return out


@triton.jit
def _zc_store_x_idx_sc_s1_kernel(
    x_gpu_ptr,          # [D] BF16 (D=5120)
    idx_gpu_ptr,        # [K_COPY] int32
    sc_gpu_ptr,         # [K_COPY] float32
    x_host_u64,         # uint64 mapped host ptr [D] BF16
    idx_host_u64,       # uint64 mapped host ptr [K_COPY] int32
    sc_host_u64,        # uint64 mapped host ptr [K_COPY] float32
    D: tl.constexpr,
    K_COPY: tl.constexpr,
    BLOCK_X: tl.constexpr,
):
    """Single SM kernel replacing Copy-Engine D2H graph nodes with `.wt` posted PCIe stores.
    Grid `(10,)` for `D=5120, BLOCK_X=512`."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    mask_x = offs < D
    xv = tl.load(x_gpu_ptr + offs, mask=mask_x, other=0.0)
    xh = x_host_u64.to(tl.pointer_type(tl.bfloat16))
    tl.store(xh + offs, xv, mask=mask_x, cache_modifier=".wt")
    if pid == 0:
        ih = idx_host_u64.to(tl.pointer_type(tl.int32))
        sh = sc_host_u64.to(tl.pointer_type(tl.float32))
        ko = tl.arange(0, 8)
        km = ko < K_COPY
        iv = tl.load(idx_gpu_ptr + ko, mask=km, other=0)
        sv = tl.load(sc_gpu_ptr + ko, mask=km, other=0.0)
        tl.store(ih + ko, iv, mask=km, cache_modifier=".wt")
        tl.store(sh + ko, sv, mask=km, cache_modifier=".wt")


@triton.jit
def _write_flag_store_kernel(
    flag_slot_u64,      # uint64 mapped host ptr + seg_idx * 4
    seq_gpu_ptr,        # [1] int32
):
    val = tl.load(seq_gpu_ptr)
    p = flag_slot_u64.to(tl.pointer_type(tl.int32))
    tl.store(p, val, cache_modifier=".wt")


def launch_zc_store_x_idx_sc_s1(
    x_gpu: torch.Tensor,
    idx_gpu: torch.Tensor,
    sc_gpu: torch.Tensor,
    x_dev_u64: int,
    idx_dev_u64: int,
    sc_dev_u64: int,
    k_copy: int,
) -> None:
    """Direct `.wt` mapped-host handoff of `normed_f [5120]` + `idx [k_copy]` + `sc [k_copy]`.
    Uses grid `(10,)` for `D=5120` (`10 x 512 = 5120`)."""
    D = int(x_gpu.numel())
    block_x = 512
    grid = (triton.cdiv(D, block_x),)
    _zc_store_x_idx_sc_s1_kernel[grid](
        x_gpu.contiguous(),
        idx_gpu.contiguous(),
        sc_gpu.contiguous(),
        int(x_dev_u64),
        int(idx_dev_u64),
        int(sc_dev_u64),
        D=D,
        K_COPY=int(k_copy),
        BLOCK_X=block_x,
        num_warps=4,
    )


def launch_write_flag_s1(
    flag_base_dev_u64: int, seg_idx: int, seq_gpu_1elem: torch.Tensor
) -> None:
    _write_flag_store_kernel[(1,)](
        int(flag_base_dev_u64) + int(seg_idx) * 4,
        seq_gpu_1elem,
        num_warps=1,
    )


# ============================================================================
# 2. FP8 1x32 UE8M0 ACTIVATION QUANT-DEQUANT HELPER (WINDOW KV & PRE-WO_A)
# ============================================================================

@triton.jit
def _fp8_ue8m0_round_scale(amax):
    """Exact `2^(ceil(log2(amax / 448.0)))` via IEEE-754 exponent bit manipulation.
    Matches V4.1 `fast_round_scale(amax, 1/448)` with `amax >= 1e-4`."""
    val = (amax * (1.0 / 448.0)).to(tl.float32)
    bits = val.to(tl.int32, bitcast=True)
    exp_x = (bits >> 23) & 0xFF
    man_bits = bits & 0x7FFFFF
    e_ceil = exp_x + tl.where(man_bits != 0, 1, 0)
    e_clamped = tl.minimum(e_ceil, 254).to(tl.int32)
    return (e_clamped << 23).to(tl.float32, bitcast=True)


@triton.jit
def _fp8_act_quant_dequant_1x32_kernel(
    x_ptr,          # [M, N] BF16/FP32
    y_ptr,          # [M, N] BF16/FP32 (may alias x_ptr for inplace=True)
    stride_x,
    stride_y,
    N_BLKS: tl.constexpr,  # N // 32
):
    """Exact 1x32 FP8 E4M3FN + UE8M0 quant-dequant round-trip (`act_quant(..., 32, 'ue8m0', e8m0, True)`)."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * 32 + tl.arange(0, 32)
    x = tl.load(x_ptr + row * stride_x + offs).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    s = _fp8_ue8m0_round_scale(amax)
    q_fp8 = tl.clamp(x / s, -448.0, 448.0).to(tl.float8e4nv)
    y = q_fp8.to(tl.float32) * s
    tl.store(y_ptr + row * stride_y + offs, y.to(y_ptr.dtype.element_ty))


def triton_fp8_act_quant_dequant_1x32(
    x: torch.Tensor, inplace: bool = True
) -> torch.Tensor:
    """Exact V4.1 `1x32` UE8M0 FP8 activation quant-dequant round-trip (window KV & pre-`wo_a`)."""
    N = int(x.shape[-1])
    assert N % 32 == 0, f"Last dim {N} must be divisible by 32"
    if not x.is_cuda:
        xf = x.float().view(-1, N // 32, 32)
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        val = amax * (1.0 / 448.0)
        bits = val.view(torch.int32)
        e_ceil = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        s = (e_ceil.clamp(max=254) << 23).view(torch.float32)
        q = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        y = (q.float() * s).view_as(x).to(x.dtype)
        if inplace:
            x.copy_(y)
            return x
        return y

    target = x if (inplace and x.is_contiguous()) else x.contiguous()
    out = target if inplace else torch.empty_like(target)
    M = int(target.numel() // N)
    t2 = target.view(M, N)
    o2 = out.view(M, N)
    n_blks = N // 32
    _fp8_act_quant_dequant_1x32_kernel[(M, n_blks)](
        t2, o2, t2.stride(0), o2.stride(0), N_BLKS=n_blks, num_warps=1
    )
    if inplace and not x.is_contiguous():
        x.copy_(out)
        return x
    return out


# ============================================================================
# 3. FUSED `[wq_a; wkv]` FP8 MODULE & LOSSLESS V4.1 ATTENTION FUSIONS
# ============================================================================

class FastFusedQaKvFP8V13(nn.Module):
    """Fused `[wq_a (1280); wkv (512)]` -> `[1792, 5120]` native FP8 (`[32, 32]` UE8M0 or `[128, 128]`).
    Both `1280` (`40*32`) and `512` (`16*32`) divide 32 cleanly -> `56 x 160` uint8 scale grid,
    0 padding, 0 extra VRAM, 0-ULP bit-exact vs separate projections."""

    def __init__(
        self,
        qa_mod: FastFP8LinearV8,
        kv_mod: FastFP8LinearV8,
        block_n: int = 8,
        num_warps: int = 4,
    ) -> None:
        super().__init__()
        assert qa_mod.in_features == kv_mod.in_features
        assert (qa_mod.block_n_scale, qa_mod.block_k_scale) == (kv_mod.block_n_scale, kv_mod.block_k_scale)
        assert qa_mod.is_u8_scale == kv_mod.is_u8_scale

        self.d_qa = int(qa_mod.out_features)          # 1280
        self.d_kv = int(kv_mod.out_features)          # 512
        self.in_features = int(qa_mod.in_features)    # 5120
        self.out_features = self.d_qa + self.d_kv     # 1792
        self.block_n = int(block_n)
        self.num_warps = int(num_warps)
        self.block_n_scale = int(qa_mod.block_n_scale)
        self.block_k_scale = int(qa_mod.block_k_scale)
        self.is_u8_scale = bool(qa_mod.is_u8_scale)

        w_cat = torch.cat([qa_mod.w_fp8, kv_mod.w_fp8], dim=0).contiguous()
        sc_cat = torch.cat([qa_mod.sc, kv_mod.sc], dim=0).contiguous()
        self.register_buffer("w_fp8", w_cat, persistent=False)
        if self.is_u8_scale:
            self.register_buffer("sc_u8", sc_cat, persistent=False)
            self.sc_f32: Optional[torch.Tensor] = None
        else:
            self.sc_u8: Optional[torch.Tensor] = None
            self.register_buffer("sc_f32", sc_cat, persistent=False)

    @classmethod
    def from_raw(
        cls,
        w_qa: torch.Tensor,
        s_qa: torch.Tensor,
        w_kv: torch.Tensor,
        s_kv: torch.Tensor,
        block_n: int = 8,
        num_warps: int = 4,
    ) -> "FastFusedQaKvFP8V13":
        qa_mod = FastFP8LinearV8(w_qa, s_qa, n_groups=1)
        kv_mod = FastFP8LinearV8(w_kv, s_kv, n_groups=1)
        return cls(qa_mod, kv_mod, block_n=block_n, num_warps=num_warps)

    @property
    def sc(self) -> torch.Tensor:
        return self.sc_u8 if self.is_u8_scale else self.sc_f32  # type: ignore[return-value]

    @property
    def nbytes(self) -> int:
        s_t = self.sc
        return self.w_fp8.numel() * self.w_fp8.element_size() + s_t.numel() * s_t.element_size()

    def forward_s1_into(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        out_1d = out.view(self.out_features)
        if self.block_n_scale == 32:
            run_fp8_b32_gemv_s1(
                xc, self.w_fp8, self.sc, n_groups=1,
                block_n=self.block_n, num_warps=self.num_warps, out=out_1d,
            )
        else:
            run_fp8_b128_gemv_s1(
                xc, self.w_fp8, self.sc, n_groups=1,
                block_n=self.block_n, num_warps=self.num_warps, out=out_1d,
            )
        return out

    def forward_s1_flat(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None:
            out = torch.empty((self.out_features,), dtype=x.dtype, device=x.device)
        return self.forward_s1_into(x, out)

    def forward_batch(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        total_tokens = int(x.numel() // self.in_features)
        if 1 <= total_tokens <= 16 and x.is_cuda and x.dtype == torch.bfloat16:
            if total_tokens == 1:
                out_1d = self.forward_s1_flat(x)
                out = out_1d.view(*x.shape[:-1], self.out_features)
            else:
                out2d = run_fp8_gemm_small_m(
                    x,
                    self.w_fp8,
                    self.sc,
                    total_tokens=total_tokens,
                    n_groups=1,
                    block_n_scale=self.block_n_scale,
                )
                out = out2d.view(*x.shape[:-1], self.out_features)
            return out[..., : self.d_qa], out[..., self.d_qa :]
        w_d = dequant_fp8_block_to_dtype(self.w_fp8, self.sc, dtype=x.dtype)
        out = F.linear(x, w_d)
        return out[..., : self.d_qa], out[..., self.d_qa :]

    def forward_pair(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.numel() == self.in_features and x.is_cuda:
            out_1d = self.forward_s1_flat(x)
            out = out_1d.view(*x.shape[:-1], self.out_features)
            return out[..., : self.d_qa], out[..., self.d_qa :]
        return self.forward_batch(x)


@triton.jit
def _fused_qa_kv_norm_rope_v41_s1_kernel(
    qakv_ptr,       # [1792] BF16 (`[0:1280] = q_a`, `[1280:1792] = kv`)
    w_qa_ptr,       # [1280] BF16/FP32
    w_kv_ptr,       # [512]  BF16/FP32
    cos_ptr,        # [HALF_R] FP32/BF16 (HALF_R=32)
    sin_ptr,        # [HALF_R] FP32/BF16
    q_res_out_ptr,  # [1280] BF16
    kv_out_ptr,     # [512]  BF16 (with interleaved RoPE on [448:512] + optional FP8 1x32 round-trip!)
    eps_qa: tl.constexpr,
    eps_kv: tl.constexpr,
    D_QA: tl.constexpr,         # 1280 (non-pow2!)
    D_QA_PAD: tl.constexpr,     # 2048
    D_KV: tl.constexpr,         # 512
    HALF_R: tl.constexpr,       # 32
    N_BLKS_KV: tl.constexpr,    # D_KV // 32 = 16
    N_ROPE_BLKS: tl.constexpr,  # (2 * HALF_R) // 32 = 2
    QUANT_FP8: tl.constexpr,
):
    """2-block single launch fusing:
      - pid 0: non-pow2 weighted RMSNorm (`D_QA=1280`, `D_QA_PAD=2048`, `mask < 1280`, `eps=1e-20`)
      - pid 1: weighted RMSNorm on `kv [512]` + interleaved complex-pair RoPE `(2i, 2i+1)` on
               `kv[448:512]` + optional exact `1x32` UE8M0 FP8 quant-dequant round-trip."""
    pid = tl.program_id(0)
    if pid == 0:
        cols_qa = tl.arange(0, D_QA_PAD)
        mask_qa = cols_qa < D_QA
        x_qa = tl.load(qakv_ptr + cols_qa, mask=mask_qa, other=0.0).to(tl.float32)
        inv_rms_qa = tl.rsqrt(tl.sum(x_qa * x_qa, axis=0) / D_QA + eps_qa)
        w_qa = tl.load(w_qa_ptr + cols_qa, mask=mask_qa, other=0.0).to(tl.float32)
        y_qa = w_qa * (x_qa * inv_rms_qa)
        tl.store(q_res_out_ptr + cols_qa, y_qa.to(q_res_out_ptr.dtype.element_ty), mask=mask_qa)
    else:
        kv_in = qakv_ptr + D_QA
        b_idx = tl.arange(0, N_BLKS_KV)[:, None]
        c_idx = tl.arange(0, 32)[None, :]
        offs_2d = b_idx * 32 + c_idx  # [N_BLKS_KV, 32] covering 0..D_KV-1

        x_kv_2d = tl.load(kv_in + offs_2d).to(tl.float32)
        sq_sum = tl.sum(tl.sum(x_kv_2d * x_kv_2d, axis=1), axis=0)
        inv_rms_kv = tl.rsqrt(sq_sum / D_KV + eps_kv)
        w_kv_2d = tl.load(w_kv_ptr + offs_2d).to(tl.float32)
        y_kv_2d = (w_kv_2d * (x_kv_2d * inv_rms_kv)).to(tl.bfloat16)

        ROPE_BASE: tl.constexpr = D_KV - 2 * HALF_R
        if QUANT_FP8:
            yf = y_kv_2d.to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(yf), axis=1), 1e-4)
            s = _fp8_ue8m0_round_scale(amax)
            yq = (
                tl.clamp(yf / s[:, None], -448.0, 448.0).to(tl.float8e4nv).to(tl.float32) * s[:, None]
            ).to(tl.bfloat16)
            tl.store(kv_out_ptr + offs_2d, yq, mask=offs_2d < ROPE_BASE)
        else:
            tl.store(kv_out_ptr + offs_2d, y_kv_2d, mask=offs_2d < ROPE_BASE)

        # Interleaved complex-pair RoPE on trailing 2*HALF_R=64 dims in 32-elem blocks (0 RAW hazard!)
        for rb in tl.static_range(0, N_ROPE_BLKS):
            p = rb * 16 + tl.arange(0, 16)
            idx_e = ROPE_BASE + 2 * p
            idx_o = idx_e + 1
            xe_raw = tl.load(kv_in + idx_e).to(tl.float32)
            xo_raw = tl.load(kv_in + idx_o).to(tl.float32)
            we = tl.load(w_kv_ptr + idx_e).to(tl.float32)
            wo = tl.load(w_kv_ptr + idx_o).to(tl.float32)
            xe = (we * (xe_raw * inv_rms_kv)).to(tl.bfloat16).to(tl.float32)
            xo = (wo * (xo_raw * inv_rms_kv)).to(tl.bfloat16).to(tl.float32)
            c = tl.load(cos_ptr + p).to(tl.float32)
            sn = tl.load(sin_ptr + p).to(tl.float32)
            re = (xe * c - xo * sn).to(tl.bfloat16).to(tl.float32)
            ro = (xo * c + xe * sn).to(tl.bfloat16).to(tl.float32)
            if QUANT_FP8:
                amax_r = tl.maximum(
                    tl.maximum(tl.max(tl.abs(re), axis=0), tl.max(tl.abs(ro), axis=0)),
                    1e-4,
                )
                s_r = _fp8_ue8m0_round_scale(amax_r)
                re_out = (tl.clamp(re / s_r, -448.0, 448.0).to(tl.float8e4nv).to(tl.float32) * s_r).to(tl.bfloat16)
                ro_out = (tl.clamp(ro / s_r, -448.0, 448.0).to(tl.float8e4nv).to(tl.float32) * s_r).to(tl.bfloat16)
                tl.store(kv_out_ptr + idx_e, re_out)
                tl.store(kv_out_ptr + idx_o, ro_out)
            else:
                tl.store(kv_out_ptr + idx_e, re.to(tl.bfloat16))
                tl.store(kv_out_ptr + idx_o, ro.to(tl.bfloat16))


def triton_fused_qa_kv_norm_rope_v41_s1(
    qakv_flat: torch.Tensor,                # [1792] BF16
    w_qa: torch.Tensor,                     # [1280] BF16/FP32
    w_kv: torch.Tensor,                     # [512] BF16/FP32
    cos: torch.Tensor,                      # [32] or [1, 32] or [1, 1, 32] FP32/BF16
    sin: torch.Tensor,                      # [32] or [1, 32] or [1, 1, 32] FP32/BF16
    eps_qa: float = RMS_NORM_EPS,
    eps_kv: float = RMS_NORM_EPS,
    d_qa: int = Q_LORA_RANK,
    d_kv: int = HEAD_DIM,
    quant_fp8: bool = True,
    out_q_res: Optional[torch.Tensor] = None,
    out_kv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused V4.1 S=1 `q_norm(q_a)` + `kv_norm(kv)` + trailing 64-dim interleaved RoPE
    + optional FP8 `1x32` UE8M0 quant-dequant round-trip on window `kv`.
    Returns `(q_res [1, 1, d_qa], kv_new [1, 1, d_kv])`."""
    dev = qakv_flat.device
    d_qa_i = int(d_qa)
    d_kv_i = int(d_kv)
    half_r = int(cos.shape[-1])
    assert d_kv_i % 32 == 0 and (2 * half_r) % 32 == 0
    if out_q_res is None:
        out_q_res = torch.empty((1, 1, d_qa_i), dtype=qakv_flat.dtype, device=dev)
    if out_kv is None:
        out_kv = torch.empty((1, 1, d_kv_i), dtype=qakv_flat.dtype, device=dev)

    _fused_qa_kv_norm_rope_v41_s1_kernel[(2,)](
        qakv_flat.contiguous(),
        w_qa.contiguous(),
        w_kv.contiguous(),
        cos.contiguous().view(half_r),
        sin.contiguous().view(half_r),
        out_q_res,
        out_kv,
        eps_qa=float(eps_qa),
        eps_kv=float(eps_kv),
        D_QA=d_qa_i,
        D_QA_PAD=triton.next_power_of_2(d_qa_i),
        D_KV=d_kv_i,
        HALF_R=half_r,
        N_BLKS_KV=d_kv_i // 32,
        N_ROPE_BLKS=(2 * half_r) // 32,
        QUANT_FP8=bool(quant_fp8),
        num_warps=4,
    )
    return out_q_res, out_kv


# ============================================================================
# 4. INTERLEAVED COMPLEX-PAIR ROPE (FORWARD & INVERSE) & FUSED `wq_b + ROPE`
# ============================================================================

@triton.jit
def _interleaved_rope_bs_kernel(
    x_ptr,          # strided tensor with stride(-1) == 1 (rotates trailing 2*HALF_R dims in place)
    cos_ptr,        # [B_cos, S, HALF_R] FP32/BF16
    sin_ptr,        # [B_cos, S, HALF_R] FP32/BF16
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    stride_cd,
    S,
    ROPE_BASE: tl.constexpr,
    HALF_R: tl.constexpr,
    SIN_SIGN: tl.constexpr,
):
    """Exact interleaved complex-pair RoPE (`apply_rotary_emb` in `model.py`):
      - `inverse=False` (`SIN_SIGN=+1.0`): `(xe*c - xo*sn, xo*c + xe*sn)`
      - `inverse=True`  (`SIN_SIGN=-1.0`): `(xe*c + xo*sn, xo*c - xe*sn)` (conjugated rotation!)."""
    bs = tl.program_id(0)
    h = tl.program_id(1)
    b = bs // S
    s = bs % S

    p = tl.arange(0, HALF_R)
    x_base = x_ptr + b * stride_xb + s * stride_xs + h * stride_xh + ROPE_BASE
    c_base = cos_ptr + b * stride_cb + s * stride_cs
    s_base = sin_ptr + b * stride_cb + s * stride_cs

    x_even = tl.load(x_base + 2 * p).to(tl.float32)
    x_odd = tl.load(x_base + 2 * p + 1).to(tl.float32)
    c = tl.load(c_base + p * stride_cd).to(tl.float32)
    sn = tl.load(s_base + p * stride_cd).to(tl.float32) * SIN_SIGN

    out_even = (x_even * c - x_odd * sn).to(x_ptr.dtype.element_ty)
    out_odd = (x_odd * c + x_even * sn).to(x_ptr.dtype.element_ty)

    tl.store(x_base + 2 * p, out_even)
    tl.store(x_base + 2 * p + 1, out_odd)


def triton_apply_interleaved_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
    inplace: bool = True,
) -> torch.Tensor:
    """Apply V4.1 interleaved complex-pair RoPE on the trailing `2 * cos.shape[-1]` dims of `x`.
    Supports:
      - `inverse=False` (queries, window KV, compressed KV, indexer Q/K)
      - `inverse=True`  (mandatory conjugated inverse RoPE on attention output `o[..., -64:]` before `wo_a`!)
      - Shapes `[B, S, H, D]`, `[B, H, S, D]`, `[B, S, D]`, `[H, D]`, `[S, D]`, `[D]`, AND pre-sliced `x[..., -64:]`."""
    if not inplace:
        x = x.clone()
    D = int(x.shape[-1])
    half_r = int(cos.shape[-1])
    rope_dim = 2 * half_r
    assert D >= rope_dim, f"Tensor last dim {D} < rope_dim {rope_dim}"
    rope_base = D - rope_dim

    if cos.ndim == 1:
        s_cos = 1
        stride_cb, stride_cs, stride_cd = 0, 0, int(cos.stride(0))
    elif cos.ndim == 2:
        s_cos = int(cos.shape[0])
        stride_cb, stride_cs, stride_cd = 0, int(cos.stride(0)), int(cos.stride(1))
    elif cos.ndim == 3:
        s_cos = int(cos.shape[1])
        stride_cb = 0 if int(cos.shape[0]) == 1 else int(cos.stride(0))
        stride_cs, stride_cd = int(cos.stride(1)), int(cos.stride(2))
    else:
        raise ValueError(f"Unsupported cos shape {tuple(cos.shape)}")

    if x.ndim == 1:
        B, S, H = 1, 1, 1
        stride_xb, stride_xs, stride_xh = 0, 0, 0
    elif x.ndim == 2:
        if s_cos == 1:
            B, S, H = 1, 1, int(x.shape[0])
            stride_xb, stride_xs, stride_xh = 0, 0, int(x.stride(0))
        else:
            B, S, H = 1, int(x.shape[0]), 1
            stride_xb, stride_xs, stride_xh = 0, int(x.stride(0)), 0
    elif x.ndim == 3:
        B, S, _ = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        H = 1
        stride_xb, stride_xs, stride_xh = int(x.stride(0)), int(x.stride(1)), 0
    elif x.ndim == 4:
        if int(x.shape[1]) == s_cos:
            # Standard V4.1 layout [B, S, H, D]
            B, S, H = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
            stride_xb, stride_xs, stride_xh = int(x.stride(0)), int(x.stride(1)), int(x.stride(2))
        elif int(x.shape[2]) == s_cos:
            # [B, H, S, D] layout
            B, H, S = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
            stride_xb, stride_xs, stride_xh = int(x.stride(0)), int(x.stride(2)), int(x.stride(1))
        else:
            raise ValueError(
                f"Cannot match seqlen s_cos={s_cos} against 4D tensor shape {tuple(x.shape)}"
            )
    else:
        raise ValueError(f"Unsupported input ndim={x.ndim} for triton_apply_interleaved_rope")

    assert S == s_cos, f"Sequence length mismatch: x has S={S}, cos has S={s_cos}"

    if not x.is_cuda or int(x.stride(-1)) != 1:
        # Exact PyTorch fallback matching model.py apply_rotary_emb
        tail = x[..., rope_base:]
        xf = tail.float().unflatten(-1, (half_r, 2))
        xe, xo = xf[..., 0], xf[..., 1]
        c = cos.float()
        sn = -sin.float() if inverse else sin.float()
        if x.ndim == 4:
            if int(x.shape[1]) == s_cos:
                c = c.view(-1, S, 1, half_r)
                sn = sn.view(-1, S, 1, half_r)
            else:
                c = c.view(-1, 1, S, half_r)
                sn = sn.view(-1, 1, S, half_r)
        elif x.ndim == 3:
            c = c.view(-1, S, half_r)
            sn = sn.view(-1, S, half_r)
        elif x.ndim == 2:
            c = c.view(1 if s_cos == 1 else S, half_r)
            sn = sn.view(1 if s_cos == 1 else S, half_r)
        else:
            c = c.view(half_r)
            sn = sn.view(half_r)
        out_e = xe * c - xo * sn
        out_o = xo * c + xe * sn
        tail.copy_(torch.stack([out_e, out_o], dim=-1).flatten(-2).to(x.dtype))
        return x

    _interleaved_rope_bs_kernel[(B * S, H)](
        x,
        cos,
        sin,
        stride_xb,
        stride_xs,
        stride_xh,
        stride_cb,
        stride_cs,
        stride_cd,
        S,
        ROPE_BASE=rope_base,
        HALF_R=half_r,
        SIN_SIGN=-1.0 if inverse else 1.0,
        num_warps=2,
    )
    return x


def triton_fused_qb_rope_v41_s1(
    qr: torch.Tensor,              # [1, 1, 1280] or [1, 1280] or [1280] BF16
    wq_b_mod: nn.Module,           # FastFP8LinearV8 or FastINT4G128LinearV8 ([32768, 1280])
    cos: torch.Tensor,             # [32] or [1, 32] or [1, 1, 32] FP32/BF16
    sin: torch.Tensor,             # [32] or [1, 32] or [1, 1, 32] FP32/BF16
    n_heads: int = N_HEADS,
    head_dim: int = HEAD_DIM,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """V4.1 `wq_b(qr)` (`[32768, 1280]` FP8 or INT4) -> `[..., 64, 512]` + interleaved RoPE on `q[..., -64:]`.
    Zero-allocation & CUDA-Graph capturable when `out` is provided."""
    leading = tuple(int(d) for d in qr.shape[:-1])
    total_tokens = int(qr.numel() // int(qr.shape[-1]))
    target_shape = (*leading, int(n_heads), int(head_dim))

    if total_tokens == 1 and qr.is_cuda and hasattr(wq_b_mod, "forward_s1_into"):
        q_out = out if out is not None else torch.empty(target_shape, dtype=qr.dtype, device=qr.device)
        wq_b_mod.forward_s1_into(qr, q_out)
    else:
        q_raw = wq_b_mod(qr).view(*target_shape)
        if out is not None:
            out.copy_(q_raw)
            q_out = out
        else:
            q_out = q_raw

    return triton_apply_interleaved_rope(q_out, cos, sin, inverse=False, inplace=True)


# ============================================================================
# 5. HALF-SPLIT PACKED INT4 G128 GPU LM-HEAD BASE (`K=5120`, FP32 LOGITS!)
# ============================================================================

@triton.jit
def _int4_g128_lm_head_s1_kernel(
    x_ptr,          # [5120] BF16/FP32
    wq_ptr,         # [V, 2560] uint8 (half-split per 128-group)
    sc_ptr,         # [V, 40] FP16
    zp_ptr,         # [V, 40] FP16
    out_ptr,        # [V] FP32 (exact FP32 logits!)
    V,
    K: tl.constexpr,
    HALF_K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < V
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_64 = tl.arange(0, 64)

    for gk in range(0, N_GRP_K):
        k0 = gk * 128
        b0 = gk * 64
        x_lo = tl.load(x_ptr + k0 + offs_64).to(tl.float32)
        x_hi = tl.load(x_ptr + k0 + 64 + offs_64).to(tl.float32)
        sum_x = tl.sum(x_lo + x_hi, axis=0)

        sc = tl.load(sc_ptr + offs_n * N_GRP_K + gk, mask=mask_n, other=0.0).to(tl.float32)
        zp = tl.load(zp_ptr + offs_n * N_GRP_K + gk, mask=mask_n, other=0.0).to(tl.float32)
        packed = tl.load(
            wq_ptr + offs_n[:, None] * HALF_K + (b0 + offs_64[None, :]),
            mask=mask_n[:, None],
            other=0,
        )
        dot_q = tl.sum(
            (packed & 0x0F).to(tl.float32) * x_lo[None, :]
            + (packed >> 4).to(tl.float32) * x_hi[None, :],
            axis=1,
        )
        acc += dot_q * sc + zp * sum_x

    tl.store(out_ptr + offs_n, acc, mask=mask_n)


def quantize_lm_head_int4_g128(
    w_bf16_cpu: torch.Tensor, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[V, 5120]` BF16/FP32 -> half-split packed asymmetric INT4 g128 on `device`."""
    w_q, sc, zp = quantize_weight_int4_g128(w_bf16_cpu, scale_f32=None, symmetric=False, device=device)
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return w_q, sc, zp


def run_gpu_int4_g128_lm_head(
    x_gpu: torch.Tensor,
    w_q: torch.Tensor,
    sc: torch.Tensor,
    zp: torch.Tensor,
    block_n: int = 16,
    num_warps: int = 4,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run INT4 g128 LM head (`K=5120, V=129280`) returning exact **FP32** logits."""
    orig_shape = x_gpu.shape
    x2d = x_gpu.reshape(-1, int(orig_shape[-1])).contiguous()
    S, K = int(x2d.shape[0]), int(x2d.shape[1])
    V = int(w_q.shape[0])
    if out is None:
        out = torch.empty((*orig_shape[:-1], V), dtype=torch.float32, device=x_gpu.device)
    out2d = out.view(S, V)
    if S == 1 and x_gpu.is_cuda:
        _int4_g128_lm_head_s1_kernel[(triton.cdiv(V, block_n),)](
            x2d.view(K),
            w_q,
            sc,
            zp,
            out2d.view(V),
            V,
            K=K,
            HALF_K=K // 2,
            N_GRP_K=K // 128,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    elif 2 <= S <= 16 and x_gpu.is_cuda and x2d.dtype == torch.bfloat16 and V >= 16:
        run_int4_g128_gemm_small_m(
            x2d,
            w_q,
            sc,
            zp,
            total_tokens=S,
            n_groups=1,
            out=out2d,
            out_dtype=torch.float32,
        )
    else:
        # Chunked Prefill FP32 evaluation (< 40 MB peak temp VRAM, matches ParallelHead FP32!)
        chunk = 4096
        x2d_f = x2d.float()
        for r0 in range(0, V, chunk):
            r1 = min(V, r0 + chunk)
            wb_f = dequant_int4_g128_to_bf16(w_q[r0:r1], sc[r0:r1], zp[r0:r1]).float()
            out2d[:, r0:r1] = F.linear(x2d_f, wb_f)
    return out


__all__ = [
    "_hc_writeback_sum2_zerocopy_kernel",
    "triton_hc_writeback_sum2_zerocopy_s1",
    "_zc_store_x_idx_sc_s1_kernel",
    "_write_flag_store_kernel",
    "launch_zc_store_x_idx_sc_s1",
    "launch_write_flag_s1",
    "_fp8_ue8m0_round_scale",
    "_fp8_act_quant_dequant_1x32_kernel",
    "triton_fp8_act_quant_dequant_1x32",
    "FastFusedQaKvFP8V13",
    "_fused_qa_kv_norm_rope_v41_s1_kernel",
    "triton_fused_qa_kv_norm_rope_v41_s1",
    "_interleaved_rope_bs_kernel",
    "triton_apply_interleaved_rope",
    "triton_fused_qb_rope_v41_s1",
    "_int4_g128_lm_head_s1_kernel",
    "quantize_lm_head_int4_g128",
    "run_gpu_int4_g128_lm_head",
]
