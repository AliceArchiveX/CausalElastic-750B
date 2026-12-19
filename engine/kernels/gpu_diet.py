"""V4.1 GPU 4-Bit Diet, FP32-Logit Outlier-Row Mixed LM-Head, FP8-[32,32]->INT4 Converters,
and Zero-Loss Pipelined HyperConnection Micro-Fusion Kernels (`D=5120, D_FLAT=20480, eps=1e-20`).

Key V4.1 components:
  1. `OutlierRowMixedLmHeadV15`: `K=5120` (`N_GRP_K=40`), `V=129280`, base INT4 g128 +
     exact INT8 g128 outlier patch outputting **FP32 logits** (no premature BF16 truncation!)
     to match `ParallelHead` FP32 precision.
  2. `convert_fp8_linear_to_int4` & `convert_gpu_shared_fp8_to_int4`: zero-disk-read in-VRAM
     converters fully compatible with native `[32, 32]` UE8M0 and `[128, 128]` FP8 weights.
  3. `triton_hc_writeback_v41`, `triton_hc_pre_and_norm_v41`, and fused
     `triton_fused_wb_and_hc_pre_norm_v41_s1` parameterized for `D=5120, D_FLAT=20480,
     rms_norm_eps=1e-20` with V4.1 pipelined `pre_mix` (incoming `prev_pre` collapses `x`;
     `hc_mixes` produces `(next_pre, post, comb)` via 20-iter Sinkhorn; `hc_post` uses `comb^T @ residual`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from engine.kernels.attn_ops import (
    _hc_sinkhorn_collapse_rmsnorm_v41_s1_kernel,
    make_identity_pre_mix,
    triton_hc_collapse_v41,
    triton_hc_post_v41,
    triton_hc_pre_and_norm_v41,
    triton_hc_pre_and_norm_v41_s1,
)
from engine.kernels.formats import (
    CORE_FP8_LAYERS,
    D_FLAT_HC,
    D_HIDDEN,
    HC_EPS,
    HC_SINKHORN_ITERS,
    RMS_NORM_EPS,
    VOCAB_SIZE,
)
from engine.kernels.fused_attn import (
    quantize_lm_head_int4_g128,
    run_gpu_int4_g128_lm_head,
)
from engine.kernels.linear_shared import (
    FastFP8LinearV8,
    FastINT4G128LinearV8,
    GpuSharedExpertV8,
    dequant_int4_g128_to_bf16,
    dequant_int8_g128_to_fp32,
    quantize_weight_int4_g128,
    quantize_weight_int8_g128,
    run_int4_g128_gemv_s1,
)


# ============================================================================
# 1. OUTLIER-ROW MIXED INT8/INT4 G128 LM-HEAD (`K=5120`, `V=129280`, FP32 LOGITS!)
# ============================================================================

@triton.jit
def _lm_head_int8_outlier_patch_s1_kernel(
    x_ptr,          # [5120] BF16/FP32
    w_q8_ptr,       # [K_OUT, 5120] int8
    sc8_ptr,        # [K_OUT, 40] fp16
    out_idx_ptr,    # [K_OUT] int32 (target vocab row indices)
    logits_ptr,     # [V] FP32 (in-place overwrite of outlier rows in exact FP32!)
    K_OUT,
    K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Overwrite high-sensitivity vocab rows with exact INT8 g128 **FP32** logits (zero BF16 truncation!)."""
    pid = tl.program_id(0)
    offs_r = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_r = offs_r < K_OUT
    offs_k = tl.arange(0, 128)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for g in range(0, N_GRP_K):
        k0 = g * 128
        xv = tl.load(x_ptr + k0 + offs_k).to(tl.float32)
        sc = tl.load(sc8_ptr + offs_r * N_GRP_K + g, mask=mask_r, other=0.0).to(tl.float32)
        wq = tl.load(
            w_q8_ptr + offs_r[:, None] * K + (k0 + offs_k[None, :]),
            mask=mask_r[:, None],
            other=0,
        ).to(tl.float32)
        acc += tl.sum(wq * xv[None, :], axis=1) * sc

    v_idx = tl.load(out_idx_ptr + offs_r, mask=mask_r, other=0)
    tl.store(logits_ptr + v_idx, acc, mask=mask_r)


@triton.jit
def _lm_head_int8_outlier_patch_small_m_kernel(
    x_ptr,          # [M, 5120] BF16
    w_q8_ptr,       # [K_OUT, 5120] int8
    sc8_ptr,        # [K_OUT, 40] fp16
    out_idx_ptr,    # [K_OUT] int32 (target vocab row indices)
    logits_ptr,     # [M, V] FP32
    M,
    K_OUT,
    V,
    K: tl.constexpr,
    N_GRP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,  # 16 or 32
):
    """Zero-alloc small-batch (`2 <= M <= 16`) INT8 g128 FP32 outlier row patch using Tensor Cores."""
    pid = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M
    offs_r = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_r = offs_r < K_OUT
    offs_k = tl.arange(0, 128)

    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for g in range(0, N_GRP_K):
        k0 = g * 128
        xv = tl.load(
            x_ptr + offs_m[:, None] * K + (k0 + offs_k[None, :]),
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        sc = tl.load(sc8_ptr + offs_r * N_GRP_K + g, mask=mask_r, other=0.0, eviction_policy="evict_first").to(tl.float32)
        wq = tl.load(
            w_q8_ptr + offs_r[:, None] * K + (k0 + offs_k[None, :]),
            mask=mask_r[:, None],
            other=0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        acc += tl.dot(xv, tl.trans(wq)) * sc[None, :]

    v_idx = tl.load(out_idx_ptr + offs_r, mask=mask_r, other=0)
    tl.store(
        logits_ptr + offs_m[:, None] * V + v_idx[None, :],
        acc,
        mask=mask_m[:, None] & mask_r[None, :],
    )


class OutlierRowMixedLmHeadV15(nn.Module):
    """Mixed-precision GPU `lm_head` (`K=5120, N_GRP_K=40, V=129280`):
      - Base: half-split packed INT4 g128 returning FP32 logits.
      - Outlier Patch: high-sensitivity vocab rows computed in INT8 g128 -> **FP32** logits
        (matching `ParallelHead` FP32 precision with zero premature BF16 truncation!)."""

    def __init__(
        self,
        w_q4: torch.Tensor,
        sc4: torch.Tensor,
        zp4: torch.Tensor,
        out_idx: torch.Tensor,
        w_q8_out: torch.Tensor,
        sc8_out: torch.Tensor,
        outlier_frac: float,
    ) -> None:
        super().__init__()
        self.vocab_size = int(w_q4.shape[0])
        self.hidden_dim = int(w_q4.shape[1]) * 2
        self.k_out = int(out_idx.shape[0])
        self.outlier_frac = float(outlier_frac)
        self.register_buffer("w_q4", w_q4.contiguous(), persistent=False)
        self.register_buffer("sc4", sc4.contiguous(), persistent=False)
        self.register_buffer("zp4", zp4.contiguous(), persistent=False)
        self.register_buffer("out_idx", out_idx.contiguous(), persistent=False)
        self.register_buffer("w_q8_out", w_q8_out.contiguous(), persistent=False)
        self.register_buffer("sc8_out", sc8_out.contiguous(), persistent=False)

    @property
    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.w_q4, self.sc4, self.zp4, self.out_idx, self.w_q8_out, self.sc8_out)
        )

    @classmethod
    def from_bf16_cpu(
        cls,
        lm_head_w_cpu: torch.Tensor,
        device: torch.device,
        bpe_head_rows: int = 8192,
        outlier_tail_rows: int = 2048,
    ) -> "OutlierRowMixedLmHeadV15":
        """Hybrid high-precision row selector (`K=5120`, `V=129280`):
          1) First `bpe_head_rows` (`0..8191`): BPE frequency-ordered core tokens + EOS.
          2) Top `outlier_tail_rows` (`2048`) from `8192..V-1` ranked by group-128 squared span."""
        V, K = int(lm_head_w_cpu.shape[0]), int(lm_head_w_cpu.shape[1])
        assert K % 128 == 0, f"hidden_dim K={K} must be divisible by 128"
        if V >= 64:
            n_head = min(V, max(0, (int(bpe_head_rows) // 64) * 64))
            n_tail = min(V - n_head, max(0, (int(outlier_tail_rows) // 64) * 64))
        else:
            n_head = min(V, max(0, int(bpe_head_rows)))
            n_tail = min(V - n_head, max(0, int(outlier_tail_rows)))

        if n_tail > 0:
            scores = torch.empty((V - n_head,), dtype=torch.float32)
            chunk = 8192
            for r0 in range(n_head, V, chunk):
                r1 = min(V, r0 + chunk)
                wf = lm_head_w_cpu[r0:r1].float()
                wg = wf.view(r1 - r0, K // 128, 128)
                rng = wg.amax(dim=-1) - wg.amin(dim=-1)
                scores[r0 - n_head : r1 - n_head] = (rng * rng).sum(dim=-1)
                del wf, wg, rng
            tail_idx = (torch.topk(scores, n_tail, sorted=False).indices + n_head).to(torch.int32)
            del scores
            head_idx = torch.arange(0, n_head, dtype=torch.int32)
            top_idx_cpu = torch.cat([head_idx, tail_idx], dim=0).sort().values
        else:
            top_idx_cpu = torch.arange(0, n_head, dtype=torch.int32)

        w_q4, sc4, zp4 = quantize_lm_head_int4_g128(lm_head_w_cpu, device)
        if top_idx_cpu.numel() > 0:
            w_sub_cpu = lm_head_w_cpu.index_select(0, top_idx_cpu.long()).contiguous()
            w_q8_out, sc8_out = quantize_weight_int8_g128(w_sub_cpu, device=device)
            del w_sub_cpu
        else:
            w_q8_out = torch.empty((0, K), dtype=torch.int8, device=device)
            sc8_out = torch.empty((0, K // 128), dtype=torch.float16, device=device)
        out_idx_gpu = top_idx_cpu.to(device=device)
        del top_idx_cpu

        return cls(
            w_q4, sc4, zp4, out_idx_gpu, w_q8_out, sc8_out,
            outlier_frac=float(n_head + n_tail) / float(max(1, V)),
        )

    def forward(
        self,
        h_normed_gpu: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute **FP32** logits (`[..., V]`) from `h_normed_gpu [..., 5120]`."""
        logits = run_gpu_int4_g128_lm_head(
            h_normed_gpu, self.w_q4, self.sc4, self.zp4, out=out
        )
        if self.k_out == 0:
            return logits

        V = self.vocab_size
        K = self.hidden_dim
        total_tokens = int(h_normed_gpu.numel() // K)
        if total_tokens == 1 and h_normed_gpu.is_cuda:
            bn = 8
            _lm_head_int8_outlier_patch_s1_kernel[(triton.cdiv(self.k_out, bn),)](
                h_normed_gpu.contiguous().view(K),
                self.w_q8_out,
                self.sc8_out,
                self.out_idx,
                logits.view(V),
                self.k_out,
                K=K,
                N_GRP_K=K // 128,
                BLOCK_N=bn,
                num_warps=4,
            )
            return logits

        if 2 <= total_tokens <= 16 and h_normed_gpu.is_cuda and h_normed_gpu.dtype == torch.bfloat16:
            bn = 32
            _lm_head_int8_outlier_patch_small_m_kernel[(triton.cdiv(self.k_out, bn),)](
                h_normed_gpu.contiguous().view(total_tokens, K),
                self.w_q8_out,
                self.sc8_out,
                self.out_idx,
                logits.view(total_tokens, V),
                total_tokens,
                self.k_out,
                V,
                K=K,
                N_GRP_K=K // 128,
                BLOCK_N=bn,
                num_warps=4,
            )
            return logits

        # Prefill / batch S > 16: exact FP32 chunked dequant overwrite for outlier rows
        x2d_f = h_normed_gpu.reshape(total_tokens, K).float()
        logits2d = logits.view(total_tokens, V)
        chunk = 2048
        for r0 in range(0, self.k_out, chunk):
            r1 = min(self.k_out, r0 + chunk)
            w_out_f32 = dequant_int8_g128_to_fp32(self.w_q8_out[r0:r1], self.sc8_out[r0:r1])
            patch_f32 = F.linear(x2d_f, w_out_f32)
            logits2d.index_copy_(1, self.out_idx[r0:r1].long(), patch_f32)
        return logits


# ============================================================================
# 2. ZERO-DISK-READ IN-VRAM FP8 ([32, 32] UE8M0 & [128, 128]) -> INT4 CONVERTERS
# ============================================================================

def convert_gpu_shared_fp8_to_int4(
    sh_fp8: GpuSharedExpertV8,
    device: torch.device,
    symmetric: bool = False,
) -> GpuSharedExpertV8:
    """Convert an existing GPU FP8 `GpuSharedExpertV8` (`[32, 32]` UE8M0 or `[128, 128]`)
    -> `INT4 g128` directly in VRAM (0 disk read!)."""
    assert sh_fp8.mode == "fp8"
    w1q, sc1, zp1 = quantize_weight_int4_g128(sh_fp8.w1_w, sh_fp8.w1_s, symmetric=symmetric, device=device)
    w3q, sc3, zp3 = quantize_weight_int4_g128(sh_fp8.w3_w, sh_fp8.w3_s, symmetric=symmetric, device=device)
    w2q, sc2, zp2 = quantize_weight_int4_g128(sh_fp8.w2_w, sh_fp8.w2_s, symmetric=symmetric, device=device)
    mod = nn.Module.__new__(GpuSharedExpertV8)
    nn.Module.__init__(mod)
    mod.mode = "int4"
    mod.limit = sh_fp8.limit
    mod.d_inter = sh_fp8.d_inter
    mod.d_hidden = sh_fp8.d_hidden
    mod.fp8_block_n = sh_fp8.fp8_block_n
    mod.fp8_block_k = sh_fp8.fp8_block_k
    mod.is_u8_scale = False
    mod.register_buffer("w1_q", w1q, persistent=False)
    mod.register_buffer("w1_sc", sc1, persistent=False)
    mod.register_buffer("w1_zp", zp1, persistent=False)
    mod.register_buffer("w3_q", w3q, persistent=False)
    mod.register_buffer("w3_sc", sc3, persistent=False)
    mod.register_buffer("w3_zp", zp3, persistent=False)
    mod.register_buffer("w2_q", w2q, persistent=False)
    mod.register_buffer("w2_sc", sc2, persistent=False)
    mod.register_buffer("w2_zp", zp2, persistent=False)
    return mod


def convert_fp8_linear_to_int4(
    lin_fp8: FastFP8LinearV8,
    device: torch.device,
    block_n: Optional[int] = None,
    num_warps: Optional[int] = None,
    symmetric: bool = False,
) -> FastINT4G128LinearV8:
    """Convert an existing GPU `FastFP8LinearV8` (`[32, 32]` UE8M0 or `[128, 128]`)
    -> `FastINT4G128LinearV8` directly in VRAM (0 disk read!)."""
    return FastINT4G128LinearV8.from_fp8(
        lin_fp8.w_fp8,
        lin_fp8.sc,
        n_groups=lin_fp8.n_groups,
        symmetric=symmetric,
        device=device,
        block_n=block_n,
        num_warps=num_warps,
    )


class FastINT4G128FusedPairV15(nn.Module):
    """Fused `[w_kv; w_gate]` Group-128 INT4 module for compressor projections."""

    def __init__(self, w_kv_bf16: torch.Tensor, w_gate_bf16: torch.Tensor, device: torch.device) -> None:
        super().__init__()
        self.d_each = int(w_kv_bf16.shape[0])
        self.in_features = int(w_kv_bf16.shape[1])
        w_cat = torch.cat([w_kv_bf16, w_gate_bf16], dim=0)
        w_q, sc, zp = quantize_weight_int4_g128(w_cat, scale_f32=None, symmetric=False, device=device)
        self.register_buffer("w_q", w_q, persistent=False)
        self.register_buffer("sc", sc, persistent=False)
        self.register_buffer("zp", zp, persistent=False)

    def forward_pair(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.numel() == self.in_features and x.is_cuda:
            out_1d = run_int4_g128_gemv_s1(x.contiguous(), self.w_q, self.sc, self.zp, n_groups=1)
            out = out_1d.view(*x.shape[:-1], 2 * self.d_each)
        else:
            w_bf16 = dequant_int4_g128_to_bf16(self.w_q, self.sc, self.zp).to(x.dtype)
            out = F.linear(x, w_bf16)
        return out[..., : self.d_each], out[..., self.d_each :]


# ============================================================================
# 3. V4.1 PIPELINED HC WRITEBACK & ZERO-LOSS MICRO-FUSION (`D=5120, eps=1e-20`)
# ============================================================================

def triton_hc_writeback_v41(
    h_in: torch.Tensor,
    sub_out: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact V4.1 `hc_post` (`D=5120`, `comb^T @ residual`):
    `y[b, s, j, d] = post[b, s, j] * sub_out[b, s, d] + sum_i comb[b, s, i, j] * h_in[b, s, i, d]`."""
    return triton_hc_post_v41(h_in, sub_out, post, comb, out=out)


@triton.jit
def _fused_wb_and_hcdot_v41_s1_kernel(
    h_in_ptr,       # [4, D] BF16 (D=5120)
    sub_ptr,        # [D] BF16 (attn_out)
    post_ptr,       # [4] FP32 or BF16 (prev sublayer post)
    comb_ptr,       # [16] FP32 or BF16 (prev sublayer comb; comb^T @ h_in)
    fn_ptr,         # [24, 4*D] FP32 or BF16 (next sublayer HC fn)
    h_out_ptr,      # [4, D] BF16 (written once by pid 0!)
    tmp_out_ptr,    # [25] FP32 (dots[0..23], inv_rms[24])
    rms_eps: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """24-block zero-loss V4.1 fusion of:
      1) `hc_post` (`y[j, d] = post[j]*sub[d] + sum_i comb[i, j]*h_in[i, d]`) -> `h_out [4, D]`
      2) `_hc_rms_fn_dot_s1_kernel(h_out, next_fn, tmp_out)` (`D_FLAT = 4*D = 20480`, `rms_eps=1e-20`)."""
    row = tl.program_id(0)
    fn_row = fn_ptr + row * (4 * D)

    p0 = tl.load(post_ptr + 0).to(tl.float32)
    p1 = tl.load(post_ptr + 1).to(tl.float32)
    p2 = tl.load(post_ptr + 2).to(tl.float32)
    p3 = tl.load(post_ptr + 3).to(tl.float32)

    c00 = tl.load(comb_ptr + 0).to(tl.float32);  c10 = tl.load(comb_ptr + 4).to(tl.float32)
    c20 = tl.load(comb_ptr + 8).to(tl.float32);  c30 = tl.load(comb_ptr + 12).to(tl.float32)
    c01 = tl.load(comb_ptr + 1).to(tl.float32);  c11 = tl.load(comb_ptr + 5).to(tl.float32)
    c21 = tl.load(comb_ptr + 9).to(tl.float32);  c31 = tl.load(comb_ptr + 13).to(tl.float32)
    c02 = tl.load(comb_ptr + 2).to(tl.float32);  c12 = tl.load(comb_ptr + 6).to(tl.float32)
    c22 = tl.load(comb_ptr + 10).to(tl.float32); c32 = tl.load(comb_ptr + 14).to(tl.float32)
    c03 = tl.load(comb_ptr + 3).to(tl.float32);  c13 = tl.load(comb_ptr + 7).to(tl.float32)
    c23 = tl.load(comb_ptr + 11).to(tl.float32); c33 = tl.load(comb_ptr + 15).to(tl.float32)

    dot_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    sq_acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        h0 = tl.load(h_in_ptr + 0 * D + cols, mask=mask, other=0.0).to(tl.float32)
        h1 = tl.load(h_in_ptr + 1 * D + cols, mask=mask, other=0.0).to(tl.float32)
        h2 = tl.load(h_in_ptr + 2 * D + cols, mask=mask, other=0.0).to(tl.float32)
        h3 = tl.load(h_in_ptr + 3 * D + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(sub_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        o0 = (p0 * s + c00 * h0 + c10 * h1 + c20 * h2 + c30 * h3).to(h_out_ptr.dtype.element_ty)
        o1 = (p1 * s + c01 * h0 + c11 * h1 + c21 * h2 + c31 * h3).to(h_out_ptr.dtype.element_ty)
        o2 = (p2 * s + c02 * h0 + c12 * h1 + c22 * h2 + c32 * h3).to(h_out_ptr.dtype.element_ty)
        o3 = (p3 * s + c03 * h0 + c13 * h1 + c23 * h2 + c33 * h3).to(h_out_ptr.dtype.element_ty)

        if row == 0:
            tl.store(h_out_ptr + 0 * D + cols, o0, mask=mask)
            tl.store(h_out_ptr + 1 * D + cols, o1, mask=mask)
            tl.store(h_out_ptr + 2 * D + cols, o2, mask=mask)
            tl.store(h_out_ptr + 3 * D + cols, o3, mask=mask)

        f0 = tl.where(mask, o0.to(tl.float32), 0.0)
        f1 = tl.where(mask, o1.to(tl.float32), 0.0)
        f2 = tl.where(mask, o2.to(tl.float32), 0.0)
        f3 = tl.where(mask, o3.to(tl.float32), 0.0)
        dot_acc += (
            f0 * tl.load(fn_row + 0 * D + cols, mask=mask, other=0.0).to(tl.float32)
            + f1 * tl.load(fn_row + 1 * D + cols, mask=mask, other=0.0).to(tl.float32)
            + f2 * tl.load(fn_row + 2 * D + cols, mask=mask, other=0.0).to(tl.float32)
            + f3 * tl.load(fn_row + 3 * D + cols, mask=mask, other=0.0).to(tl.float32)
        )
        if row == 0:
            sq_acc += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3

    tl.store(tmp_out_ptr + row, tl.sum(dot_acc, axis=0))
    if row == 0:
        inv_rms = tl.rsqrt(tl.sum(sq_acc, axis=0) / (4 * D) + rms_eps)
        tl.store(tmp_out_ptr + 24, inv_rms)


def triton_fused_wb_and_hc_pre_norm_v41_s1(
    h_in: torch.Tensor,          # [1, 1, 4, D] BF16 (D=5120)
    sub: torch.Tensor,           # [1, 1, D] BF16 (attn_out)
    post_prev: torch.Tensor,     # [1, 1, 4] FP32/BF16 (prev sublayer post)
    comb_prev: torch.Tensor,     # [1, 1, 4, 4] FP32/BF16 (prev sublayer comb)
    incoming_pre: torch.Tensor,  # [1, 1, 4] FP32 (pipelined pre_mix produced by prev sublayer!)
    next_fn: torch.Tensor,       # [24, 4*D] FP32/BF16
    next_base: torch.Tensor,     # [24] FP32
    next_scale: torch.Tensor,    # [3] FP32
    next_ln_weight: torch.Tensor,# [D] BF16/FP32
    tmp_buf: Optional[torch.Tensor] = None,
    hc_eps: float = HC_EPS,
    rms_eps: float = RMS_NORM_EPS,
    hc_sinkhorn_iters: int = HC_SINKHORN_ITERS,
    out_h_mid: Optional[torch.Tensor] = None,
    out_next_pre: Optional[torch.Tensor] = None,
    out_post: Optional[torch.Tensor] = None,
    out_comb: Optional[torch.Tensor] = None,
    out_normed: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-kernel S=1 zero-loss fusion replacing `triton_hc_writeback_v41` + `triton_hc_pre_and_norm_v41_s1`:
      - Writes `h_mid` via `comb_prev^T @ h_in + post_prev * sub`.
      - Computes `(next_pre, post, comb)` from `h_mid` using `next_fn/next_base/next_scale` (`rms_eps=1e-20`).
      - Collapses `h_mid` with `incoming_pre` (pipelined `pre_mix`!) -> `RMSNorm(eps=1e-20)` -> `normed`.
    Returns `(h_mid, next_pre, post, comb, normed)`."""
    dev = h_in.device
    D = int(h_in.shape[-1])
    if tmp_buf is None:
        tmp_buf = torch.empty((25,), dtype=torch.float32, device=dev)
    if out_h_mid is None:
        out_h_mid = torch.empty_like(h_in)
    if out_next_pre is None:
        out_next_pre = torch.empty((1, 1, 4), dtype=torch.float32, device=dev)
    if out_post is None:
        out_post = torch.empty((1, 1, 4), dtype=torch.float32, device=dev)
    if out_comb is None:
        out_comb = torch.empty((1, 1, 4, 4), dtype=torch.float32, device=dev)
    if out_normed is None:
        out_normed = torch.empty((1, 1, D), dtype=h_in.dtype, device=dev)

    block_d = 1024 if D >= 1024 else triton.next_power_of_2(D)
    _fused_wb_and_hcdot_v41_s1_kernel[(24,)](
        h_in.contiguous(),
        sub.contiguous(),
        post_prev.contiguous(),
        comb_prev.contiguous(),
        next_fn.contiguous(),
        out_h_mid,
        tmp_buf,
        rms_eps=float(rms_eps),
        D=D,
        BLOCK=block_d,
        num_warps=4,
    )
    _hc_sinkhorn_collapse_rmsnorm_v41_s1_kernel[(1,)](
        out_h_mid,
        incoming_pre.contiguous(),
        tmp_buf,
        next_base.contiguous(),
        next_scale.contiguous(),
        next_ln_weight.contiguous(),
        out_next_pre,
        out_post,
        out_comb,
        out_normed,
        hc_eps=float(hc_eps),
        rms_eps=float(rms_eps),
        N_ITERS=int(hc_sinkhorn_iters),
        D=D,
        BLOCK=block_d,
        num_warps=4,
    )
    return out_h_mid, out_next_pre, out_post, out_comb, out_normed


__all__ = [
    "CORE_FP8_LAYERS",
    "_lm_head_int8_outlier_patch_s1_kernel",
    "OutlierRowMixedLmHeadV15",
    "convert_gpu_shared_fp8_to_int4",
    "convert_fp8_linear_to_int4",
    "FastINT4G128FusedPairV15",
    "make_identity_pre_mix",
    "triton_hc_collapse_v41",
    "triton_hc_writeback_v41",
    "triton_hc_pre_and_norm_v41",
    "triton_hc_pre_and_norm_v41_s1",
    "_fused_wb_and_hcdot_v41_s1_kernel",
    "triton_fused_wb_and_hc_pre_norm_v41_s1",
]
