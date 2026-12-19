"""V4.1 Core Triton Kernels: RMSNorm (eps=1e-20, non-pow2 safe), Pipelined HyperConnections
(hc_mixes + 20-iter Sinkhorn + hc_pre + RMSNorm + hc_post with comb^T @ residual),
V4.1 sqrt(softplus) Masked Top-6 MoE Router (E=384, E_PAD=512), and Local + YaRN Interleaved RoPE Tables.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from engine.kernels.formats import (
    D_FLAT_HC,
    D_HIDDEN,
    HC_EPS,
    HC_MULT,
    HC_SINKHORN_ITERS,
    NUM_EXPERTS,
    QK_ROPE_DIM,
    RMS_NORM_EPS,
    ROUTED_SCALING_FACTOR,
    TOP_K_OFFICIAL,
)


# ============================================================================
# 1. RMSNORM (NON-POW2 SAFE FOR D=5120, 1280, 512, 128; DEFAULT eps=1e-20)
# ============================================================================

@triton.jit
def _rmsnorm_weighted_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x,
    stride_o,
    eps: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Exact V4.1 `RMSNorm`: `(weight * (x.float() * rsqrt(mean(x^2) + eps))).to(out_dtype)`.
    Non-power-of-2 safe (`D=5120` -> `BLOCK_SIZE=8192`, `D=1280` -> `BLOCK_SIZE=2048`)."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < D
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    inv_rms = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = w * (x * inv_rms)
    tl.store(out_ptr + row * stride_o + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_unweighted_kernel(
    x_ptr,
    out_ptr,
    stride_x,
    stride_o,
    eps: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < D
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    inv_rms = tl.rsqrt(var + eps)
    out = x * inv_rms
    tl.store(out_ptr + row * stride_o + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def triton_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = RMS_NORM_EPS,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """V4.1 weighted RMSNorm (`eps=1e-20` default), non-pow2 safe (`D=5120, 1280, 512, 128`)."""
    D = int(x.shape[-1])
    if not x.is_cuda or D > 8192:
        xf = x.float()
        y = (weight.float() * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps))).to(x.dtype)
        if out is not None:
            out.copy_(y)
            return out
        return y

    xc = x.contiguous()
    wc = weight.contiguous()
    M = int(xc.numel() // D)
    if out is None:
        out = torch.empty_like(xc)
    out_2d = out.view(M, D)
    x_2d = xc.view(M, D)
    block_size = triton.next_power_of_2(D)
    num_warps = 8 if block_size >= 4096 else 4
    _rmsnorm_weighted_kernel[(M,)](
        x_2d,
        wc,
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        eps=float(eps),
        D=D,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return out


def triton_unweighted_rmsnorm(
    x: torch.Tensor,
    eps: float = RMS_NORM_EPS,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """V4.1 unweighted RMSNorm (`eps=1e-20` default), non-pow2 safe."""
    D = int(x.shape[-1])
    if not x.is_cuda or D > 8192:
        xf = x.float()
        y = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)
        if out is not None:
            out.copy_(y)
            return out
        return y

    xc = x.contiguous()
    M = int(xc.numel() // D)
    if out is None:
        out = torch.empty_like(xc)
    out_2d = out.view(M, D)
    x_2d = xc.view(M, D)
    block_size = triton.next_power_of_2(D)
    num_warps = 8 if block_size >= 4096 else 4
    _rmsnorm_unweighted_kernel[(M,)](
        x_2d,
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        eps=float(eps),
        D=D,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return out


# ============================================================================
# 2. V4.1 PIPELINED HYPER-CONNECTIONS (SINKHORN + COLLAPSE + RMSNORM + POST)
# ============================================================================

def make_identity_pre_mix(x: torch.Tensor, hc_mult: int = HC_MULT) -> torch.Tensor:
    """Initial one-hot `pre_mix` (`[1, 0, 0, 0]` in FP32) fed into Layer 0 Attention."""
    pre_mix = x.new_zeros(x.size(0), x.size(1), int(hc_mult), dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0
    return pre_mix


@triton.jit
def _hc_sinkhorn20_f32_iters_kernel(
    comb_in_ptr,    # [M, 16] FP32 (exact `softmax(comb_logits, -1) + hc_eps`)
    comb_out_ptr,   # [M, 16] FP32 (doubly-stochastic 4x4 matrix)
    hc_eps: tl.constexpr,
    N_ITERS: tl.constexpr,
):
    """ALL 20 Sinkhorn-Knopp iterations in 16 scalar FP32 registers using IEEE-754 `tl.div_rn`:
    1 initial col norm + `N_ITERS - 1` (= 19) alternating (row norm, col norm) iterations."""
    m = tl.program_id(0)
    b = comb_in_ptr + m * 16
    c00 = tl.load(b + 0);  c01 = tl.load(b + 1);  c02 = tl.load(b + 2);  c03 = tl.load(b + 3)
    c10 = tl.load(b + 4);  c11 = tl.load(b + 5);  c12 = tl.load(b + 6);  c13 = tl.load(b + 7)
    c20 = tl.load(b + 8);  c21 = tl.load(b + 9);  c22 = tl.load(b + 10); c23 = tl.load(b + 11)
    c30 = tl.load(b + 12); c31 = tl.load(b + 13); c32 = tl.load(b + 14); c33 = tl.load(b + 15)

    # Initial col norm
    s0 = (((c00 + c10) + c20) + c30) + hc_eps
    s1 = (((c01 + c11) + c21) + c31) + hc_eps
    s2 = (((c02 + c12) + c22) + c32) + hc_eps
    s3 = (((c03 + c13) + c23) + c33) + hc_eps
    c00 = tl.div_rn(c00, s0); c10 = tl.div_rn(c10, s0); c20 = tl.div_rn(c20, s0); c30 = tl.div_rn(c30, s0)
    c01 = tl.div_rn(c01, s1); c11 = tl.div_rn(c11, s1); c21 = tl.div_rn(c21, s1); c31 = tl.div_rn(c31, s1)
    c02 = tl.div_rn(c02, s2); c12 = tl.div_rn(c12, s2); c22 = tl.div_rn(c22, s2); c32 = tl.div_rn(c32, s2)
    c03 = tl.div_rn(c03, s3); c13 = tl.div_rn(c13, s3); c23 = tl.div_rn(c23, s3); c33 = tl.div_rn(c33, s3)

    # N_ITERS - 1 = 19 alternating (row norm, col norm) iterations
    for _ in tl.static_range(0, N_ITERS - 1):
        r0 = ((c00 + c01) + (c02 + c03)) + hc_eps
        r1 = ((c10 + c11) + (c12 + c13)) + hc_eps
        r2 = ((c20 + c21) + (c22 + c23)) + hc_eps
        r3 = ((c30 + c31) + (c32 + c33)) + hc_eps
        c00 = tl.div_rn(c00, r0); c01 = tl.div_rn(c01, r0); c02 = tl.div_rn(c02, r0); c03 = tl.div_rn(c03, r0)
        c10 = tl.div_rn(c10, r1); c11 = tl.div_rn(c11, r1); c12 = tl.div_rn(c12, r1); c13 = tl.div_rn(c13, r1)
        c20 = tl.div_rn(c20, r2); c21 = tl.div_rn(c21, r2); c22 = tl.div_rn(c22, r2); c23 = tl.div_rn(c23, r2)
        c30 = tl.div_rn(c30, r3); c31 = tl.div_rn(c31, r3); c32 = tl.div_rn(c32, r3); c33 = tl.div_rn(c33, r3)

        s0 = (((c00 + c10) + c20) + c30) + hc_eps
        s1 = (((c01 + c11) + c21) + c31) + hc_eps
        s2 = (((c02 + c12) + c22) + c32) + hc_eps
        s3 = (((c03 + c13) + c23) + c33) + hc_eps
        c00 = tl.div_rn(c00, s0); c10 = tl.div_rn(c10, s0); c20 = tl.div_rn(c20, s0); c30 = tl.div_rn(c30, s0)
        c01 = tl.div_rn(c01, s1); c11 = tl.div_rn(c11, s1); c21 = tl.div_rn(c21, s1); c31 = tl.div_rn(c31, s1)
        c02 = tl.div_rn(c02, s2); c12 = tl.div_rn(c12, s2); c22 = tl.div_rn(c22, s2); c32 = tl.div_rn(c32, s2)
        c03 = tl.div_rn(c03, s3); c13 = tl.div_rn(c13, s3); c23 = tl.div_rn(c23, s3); c33 = tl.div_rn(c33, s3)

    ob = comb_out_ptr + m * 16
    tl.store(ob + 0,  c00); tl.store(ob + 1,  c01); tl.store(ob + 2,  c02); tl.store(ob + 3,  c03)
    tl.store(ob + 4,  c10); tl.store(ob + 5,  c11); tl.store(ob + 6,  c12); tl.store(ob + 7,  c13)
    tl.store(ob + 8,  c20); tl.store(ob + 9,  c21); tl.store(ob + 10, c22); tl.store(ob + 11, c23)
    tl.store(ob + 12, c30); tl.store(ob + 13, c31); tl.store(ob + 14, c32); tl.store(ob + 15, c33)


@triton.jit
def _hc_rms_fn_dot_s1_kernel(
    h_ptr,          # [20480] BF16 (4 x 5120 flattened hidden streams)
    fn_ptr,         # [24, 20480] FP32 or BF16
    out_tmp_ptr,    # [25] FP32: out[0..23] = dot(h, fn[row]), out[24] = inv_rms(h)
    rms_eps: tl.constexpr,
    D_FLAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Grid=(24,) streams L2-resident `h[20480]` against `fn[row, 20480]` in FP32;
    block 0 simultaneously computes `inv_rms(h)` (`rms_eps=1e-20`) in one pass."""
    row = tl.program_id(0)
    fn_row = fn_ptr + row * D_FLAT
    dot_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    sq_acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for off in range(0, D_FLAT, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D_FLAT
        x = tl.load(h_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(fn_row + cols, mask=mask, other=0.0).to(tl.float32)
        dot_acc += x * w
        if row == 0:
            sq_acc += x * x

    tl.store(out_tmp_ptr + row, tl.sum(dot_acc, axis=0))
    if row == 0:
        inv_rms = tl.rsqrt(tl.sum(sq_acc, axis=0) / D_FLAT + rms_eps)
        tl.store(out_tmp_ptr + 24, inv_rms)


@triton.jit
def _hc_rms_fn_dot_small_m_kernel(
    h_ptr,          # [M, 20480] BF16 (M <= 16)
    fn_ptr,         # [24, 20480] FP32 or BF16
    out_tmp_ptr,    # [M, 25] FP32
    rms_eps: tl.constexpr,
    D_FLAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Grid=(24, M): exact small-batch FP32 `dot(h[m], fn[row])` + `inv_rms(h[m])` with L2-hot `fn`."""
    row = tl.program_id(0)
    m = tl.program_id(1)
    h_row = h_ptr + m * D_FLAT
    fn_row = fn_ptr + row * D_FLAT
    dot_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    sq_acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for off in range(0, D_FLAT, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D_FLAT
        x = tl.load(h_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(fn_row + cols, mask=mask, other=0.0).to(tl.float32)
        dot_acc += x * w
        if row == 0:
            sq_acc += x * x

    out_row = out_tmp_ptr + m * 25
    tl.store(out_row + row, tl.sum(dot_acc, axis=0))
    if row == 0:
        inv_rms = tl.rsqrt(tl.sum(sq_acc, axis=0) / D_FLAT + rms_eps)
        tl.store(out_row + 24, inv_rms)


@triton.jit
def _hc_sinkhorn_collapse_rmsnorm_v41_small_m_kernel(
    h_ptr,             # [M, 4, D] BF16
    prev_pre_ptr,      # [M, 4] FP32
    tmp_ptr,           # [M, 25] FP32
    base_ptr,          # [24] FP32
    scale_ptr,         # [3] FP32
    ln_w_ptr,          # [D] BF16/FP32
    next_pre_out_ptr,  # [M, 4] FP32
    post_out_ptr,      # [M, 4] FP32
    comb_out_ptr,      # [M, 16] FP32
    normed_out_ptr,    # [M, D] BF16
    hc_eps: tl.constexpr,
    rms_eps: tl.constexpr,
    N_ITERS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Grid=(M,): fused V4.1 pipelined HC Sinkhorn-20 + stream collapse + RMSNorm for small batches (`M <= 16`)."""
    m = tl.program_id(0)
    tp = tmp_ptr + m * 25
    inv_rms = tl.load(tp + 24)
    s0 = tl.load(scale_ptr + 0).to(tl.float32)
    s1 = tl.load(scale_ptr + 1).to(tl.float32)
    s2 = tl.load(scale_ptr + 2).to(tl.float32)

    np_out = next_pre_out_ptr + m * 4
    tl.store(np_out + 0, tl.sigmoid((tl.load(tp + 0) * inv_rms) * s0 + tl.load(base_ptr + 0).to(tl.float32)) + hc_eps)
    tl.store(np_out + 1, tl.sigmoid((tl.load(tp + 1) * inv_rms) * s0 + tl.load(base_ptr + 1).to(tl.float32)) + hc_eps)
    tl.store(np_out + 2, tl.sigmoid((tl.load(tp + 2) * inv_rms) * s0 + tl.load(base_ptr + 2).to(tl.float32)) + hc_eps)
    tl.store(np_out + 3, tl.sigmoid((tl.load(tp + 3) * inv_rms) * s0 + tl.load(base_ptr + 3).to(tl.float32)) + hc_eps)

    po_out = post_out_ptr + m * 4
    tl.store(po_out + 0, 2.0 * tl.sigmoid((tl.load(tp + 4) * inv_rms) * s1 + tl.load(base_ptr + 4).to(tl.float32)))
    tl.store(po_out + 1, 2.0 * tl.sigmoid((tl.load(tp + 5) * inv_rms) * s1 + tl.load(base_ptr + 5).to(tl.float32)))
    tl.store(po_out + 2, 2.0 * tl.sigmoid((tl.load(tp + 6) * inv_rms) * s1 + tl.load(base_ptr + 6).to(tl.float32)))
    tl.store(po_out + 3, 2.0 * tl.sigmoid((tl.load(tp + 7) * inv_rms) * s1 + tl.load(base_ptr + 7).to(tl.float32)))

    l00 = (tl.load(tp + 8)  * inv_rms) * s2 + tl.load(base_ptr + 8).to(tl.float32)
    l01 = (tl.load(tp + 9)  * inv_rms) * s2 + tl.load(base_ptr + 9).to(tl.float32)
    l02 = (tl.load(tp + 10) * inv_rms) * s2 + tl.load(base_ptr + 10).to(tl.float32)
    l03 = (tl.load(tp + 11) * inv_rms) * s2 + tl.load(base_ptr + 11).to(tl.float32)
    m0 = tl.maximum(tl.maximum(l00, l01), tl.maximum(l02, l03))
    e00 = tl.exp(l00 - m0); e01 = tl.exp(l01 - m0); e02 = tl.exp(l02 - m0); e03 = tl.exp(l03 - m0)
    d0 = (e00 + e01) + (e02 + e03)
    c00 = tl.div_rn(e00, d0) + hc_eps; c01 = tl.div_rn(e01, d0) + hc_eps
    c02 = tl.div_rn(e02, d0) + hc_eps; c03 = tl.div_rn(e03, d0) + hc_eps

    l10 = (tl.load(tp + 12) * inv_rms) * s2 + tl.load(base_ptr + 12).to(tl.float32)
    l11 = (tl.load(tp + 13) * inv_rms) * s2 + tl.load(base_ptr + 13).to(tl.float32)
    l12 = (tl.load(tp + 14) * inv_rms) * s2 + tl.load(base_ptr + 14).to(tl.float32)
    l13 = (tl.load(tp + 15) * inv_rms) * s2 + tl.load(base_ptr + 15).to(tl.float32)
    m1 = tl.maximum(tl.maximum(l10, l11), tl.maximum(l12, l13))
    e10 = tl.exp(l10 - m1); e11 = tl.exp(l11 - m1); e12 = tl.exp(l12 - m1); e13 = tl.exp(l13 - m1)
    d1 = (e10 + e11) + (e12 + e13)
    c10 = tl.div_rn(e10, d1) + hc_eps; c11 = tl.div_rn(e11, d1) + hc_eps
    c12 = tl.div_rn(e12, d1) + hc_eps; c13 = tl.div_rn(e13, d1) + hc_eps

    l20 = (tl.load(tp + 16) * inv_rms) * s2 + tl.load(base_ptr + 16).to(tl.float32)
    l21 = (tl.load(tp + 17) * inv_rms) * s2 + tl.load(base_ptr + 17).to(tl.float32)
    l22 = (tl.load(tp + 18) * inv_rms) * s2 + tl.load(base_ptr + 18).to(tl.float32)
    l23 = (tl.load(tp + 19) * inv_rms) * s2 + tl.load(base_ptr + 19).to(tl.float32)
    m2 = tl.maximum(tl.maximum(l20, l21), tl.maximum(l22, l23))
    e20 = tl.exp(l20 - m2); e21 = tl.exp(l21 - m2); e22 = tl.exp(l22 - m2); e23 = tl.exp(l23 - m2)
    d2 = (e20 + e21) + (e22 + e23)
    c20 = tl.div_rn(e20, d2) + hc_eps; c21 = tl.div_rn(e21, d2) + hc_eps
    c22 = tl.div_rn(e22, d2) + hc_eps; c23 = tl.div_rn(e23, d2) + hc_eps

    l30 = (tl.load(tp + 20) * inv_rms) * s2 + tl.load(base_ptr + 20).to(tl.float32)
    l31 = (tl.load(tp + 21) * inv_rms) * s2 + tl.load(base_ptr + 21).to(tl.float32)
    l32 = (tl.load(tp + 22) * inv_rms) * s2 + tl.load(base_ptr + 22).to(tl.float32)
    l33 = (tl.load(tp + 23) * inv_rms) * s2 + tl.load(base_ptr + 23).to(tl.float32)
    m3 = tl.maximum(tl.maximum(l30, l31), tl.maximum(l32, l33))
    e30 = tl.exp(l30 - m3); e31 = tl.exp(l31 - m3); e32 = tl.exp(l32 - m3); e33 = tl.exp(l33 - m3)
    d3 = (e30 + e31) + (e32 + e33)
    c30 = tl.div_rn(e30, d3) + hc_eps; c31 = tl.div_rn(e31, d3) + hc_eps
    c32 = tl.div_rn(e32, d3) + hc_eps; c33 = tl.div_rn(e33, d3) + hc_eps

    cs0 = (((c00 + c10) + c20) + c30) + hc_eps
    cs1 = (((c01 + c11) + c21) + c31) + hc_eps
    cs2 = (((c02 + c12) + c22) + c32) + hc_eps
    cs3 = (((c03 + c13) + c23) + c33) + hc_eps
    c00 = tl.div_rn(c00, cs0); c10 = tl.div_rn(c10, cs0); c20 = tl.div_rn(c20, cs0); c30 = tl.div_rn(c30, cs0)
    c01 = tl.div_rn(c01, cs1); c11 = tl.div_rn(c11, cs1); c21 = tl.div_rn(c21, cs1); c31 = tl.div_rn(c31, cs1)
    c02 = tl.div_rn(c02, cs2); c12 = tl.div_rn(c12, cs2); c22 = tl.div_rn(c22, cs2); c32 = tl.div_rn(c32, cs2)
    c03 = tl.div_rn(c03, cs3); c13 = tl.div_rn(c13, cs3); c23 = tl.div_rn(c23, cs3); c33 = tl.div_rn(c33, cs3)

    for _ in tl.static_range(0, N_ITERS - 1):
        r0 = ((c00 + c01) + (c02 + c03)) + hc_eps
        r1 = ((c10 + c11) + (c12 + c13)) + hc_eps
        r2 = ((c20 + c21) + (c22 + c23)) + hc_eps
        r3 = ((c30 + c31) + (c32 + c33)) + hc_eps
        c00 = tl.div_rn(c00, r0); c01 = tl.div_rn(c01, r0); c02 = tl.div_rn(c02, r0); c03 = tl.div_rn(c03, r0)
        c10 = tl.div_rn(c10, r1); c11 = tl.div_rn(c11, r1); c12 = tl.div_rn(c12, r1); c13 = tl.div_rn(c13, r1)
        c20 = tl.div_rn(c20, r2); c21 = tl.div_rn(c21, r2); c22 = tl.div_rn(c22, r2); c23 = tl.div_rn(c23, r2)
        c30 = tl.div_rn(c30, r3); c31 = tl.div_rn(c31, r3); c32 = tl.div_rn(c32, r3); c33 = tl.div_rn(c33, r3)

        cs0 = (((c00 + c10) + c20) + c30) + hc_eps
        cs1 = (((c01 + c11) + c21) + c31) + hc_eps
        cs2 = (((c02 + c12) + c22) + c32) + hc_eps
        cs3 = (((c03 + c13) + c23) + c33) + hc_eps
        c00 = tl.div_rn(c00, cs0); c10 = tl.div_rn(c10, cs0); c20 = tl.div_rn(c20, cs0); c30 = tl.div_rn(c30, cs0)
        c01 = tl.div_rn(c01, cs1); c11 = tl.div_rn(c11, cs1); c21 = tl.div_rn(c21, cs1); c31 = tl.div_rn(c31, cs1)
        c02 = tl.div_rn(c02, cs2); c12 = tl.div_rn(c12, cs2); c22 = tl.div_rn(c22, cs2); c32 = tl.div_rn(c32, cs2)
        c03 = tl.div_rn(c03, cs3); c13 = tl.div_rn(c13, cs3); c23 = tl.div_rn(c23, cs3); c33 = tl.div_rn(c33, cs3)

    co = comb_out_ptr + m * 16
    tl.store(co + 0,  c00); tl.store(co + 1,  c01); tl.store(co + 2,  c02); tl.store(co + 3,  c03)
    tl.store(co + 4,  c10); tl.store(co + 5,  c11); tl.store(co + 6,  c12); tl.store(co + 7,  c13)
    tl.store(co + 8,  c20); tl.store(co + 9,  c21); tl.store(co + 10, c22); tl.store(co + 11, c23)
    tl.store(co + 12, c30); tl.store(co + 13, c31); tl.store(co + 14, c32); tl.store(co + 15, c33)

    pp = prev_pre_ptr + m * 4
    pp0 = tl.load(pp + 0).to(tl.float32)
    pp1 = tl.load(pp + 1).to(tl.float32)
    pp2 = tl.load(pp + 2).to(tl.float32)
    pp3 = tl.load(pp + 3).to(tl.float32)

    h_base = h_ptr + m * (4 * D)
    h0 = h_base + 0 * D
    h1 = h_base + 1 * D
    h2 = h_base + 2 * D
    h3 = h_base + 3 * D

    sq_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        v = (
            pp0 * tl.load(h0 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp1 * tl.load(h1 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp2 * tl.load(h2 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp3 * tl.load(h3 + cols, mask=mask, other=0.0).to(tl.float32)
        )
        v_bf = v.to(h_ptr.dtype.element_ty).to(tl.float32)
        sq_acc += tl.where(mask, v_bf * v_bf, 0.0)
    inv_rms_c = tl.rsqrt(tl.sum(sq_acc, axis=0) / D + rms_eps)

    no_row = normed_out_ptr + m * D
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        v = (
            pp0 * tl.load(h0 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp1 * tl.load(h1 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp2 * tl.load(h2 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp3 * tl.load(h3 + cols, mask=mask, other=0.0).to(tl.float32)
        )
        v_bf = v.to(h_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(ln_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(no_row + cols, (w * (v_bf * inv_rms_c)).to(normed_out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _hc_sinkhorn_collapse_rmsnorm_v41_s1_kernel(
    h_ptr,             # [4, D] BF16 (D=5120)
    prev_pre_ptr,      # [4] FP32 (INCOMING pipelined pre_mix!)
    tmp_ptr,           # [25] FP32 (dots[0..23], inv_rms[24])
    base_ptr,          # [24] FP32
    scale_ptr,         # [3] FP32
    ln_w_ptr,          # [D] BF16/FP32
    next_pre_out_ptr,  # [4] FP32 (outgoing pre_mix for NEXT sublayer!)
    post_out_ptr,      # [4] FP32
    comb_out_ptr,      # [16] FP32
    normed_out_ptr,    # [D] BF16
    hc_eps: tl.constexpr,
    rms_eps: tl.constexpr,
    N_ITERS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-block fused V4.1 pipelined HC kernel:
      1) Computes `(next_pre, post, comb)` in FP32 from `tmp_ptr` via `hc_mixes` + 20-iter Sinkhorn.
      2) Collapses `h` using INCOMING `prev_pre` (`sum_k prev_pre[k] * h[k]`, cast to BF16) +
         weighted RMSNorm (`rms_eps=1e-20`) -> `normed_out_ptr`!"""
    inv_rms = tl.load(tmp_ptr + 24)
    s0 = tl.load(scale_ptr + 0).to(tl.float32)
    s1 = tl.load(scale_ptr + 1).to(tl.float32)
    s2 = tl.load(scale_ptr + 2).to(tl.float32)

    # 1) Outgoing next_pre & current post (FP32)
    np0 = tl.sigmoid((tl.load(tmp_ptr + 0) * inv_rms) * s0 + tl.load(base_ptr + 0).to(tl.float32)) + hc_eps
    np1 = tl.sigmoid((tl.load(tmp_ptr + 1) * inv_rms) * s0 + tl.load(base_ptr + 1).to(tl.float32)) + hc_eps
    np2 = tl.sigmoid((tl.load(tmp_ptr + 2) * inv_rms) * s0 + tl.load(base_ptr + 2).to(tl.float32)) + hc_eps
    np3 = tl.sigmoid((tl.load(tmp_ptr + 3) * inv_rms) * s0 + tl.load(base_ptr + 3).to(tl.float32)) + hc_eps
    tl.store(next_pre_out_ptr + 0, np0)
    tl.store(next_pre_out_ptr + 1, np1)
    tl.store(next_pre_out_ptr + 2, np2)
    tl.store(next_pre_out_ptr + 3, np3)

    po0 = 2.0 * tl.sigmoid((tl.load(tmp_ptr + 4) * inv_rms) * s1 + tl.load(base_ptr + 4).to(tl.float32))
    po1 = 2.0 * tl.sigmoid((tl.load(tmp_ptr + 5) * inv_rms) * s1 + tl.load(base_ptr + 5).to(tl.float32))
    po2 = 2.0 * tl.sigmoid((tl.load(tmp_ptr + 6) * inv_rms) * s1 + tl.load(base_ptr + 6).to(tl.float32))
    po3 = 2.0 * tl.sigmoid((tl.load(tmp_ptr + 7) * inv_rms) * s1 + tl.load(base_ptr + 7).to(tl.float32))
    tl.store(post_out_ptr + 0, po0)
    tl.store(post_out_ptr + 1, po1)
    tl.store(post_out_ptr + 2, po2)
    tl.store(post_out_ptr + 3, po3)

    # 2) Comb logits -> row softmax + hc_eps
    l00 = (tl.load(tmp_ptr + 8)  * inv_rms) * s2 + tl.load(base_ptr + 8).to(tl.float32)
    l01 = (tl.load(tmp_ptr + 9)  * inv_rms) * s2 + tl.load(base_ptr + 9).to(tl.float32)
    l02 = (tl.load(tmp_ptr + 10) * inv_rms) * s2 + tl.load(base_ptr + 10).to(tl.float32)
    l03 = (tl.load(tmp_ptr + 11) * inv_rms) * s2 + tl.load(base_ptr + 11).to(tl.float32)
    m0 = tl.maximum(tl.maximum(l00, l01), tl.maximum(l02, l03))
    e00 = tl.exp(l00 - m0); e01 = tl.exp(l01 - m0); e02 = tl.exp(l02 - m0); e03 = tl.exp(l03 - m0)
    d0 = (e00 + e01) + (e02 + e03)
    c00 = tl.div_rn(e00, d0) + hc_eps; c01 = tl.div_rn(e01, d0) + hc_eps
    c02 = tl.div_rn(e02, d0) + hc_eps; c03 = tl.div_rn(e03, d0) + hc_eps

    l10 = (tl.load(tmp_ptr + 12) * inv_rms) * s2 + tl.load(base_ptr + 12).to(tl.float32)
    l11 = (tl.load(tmp_ptr + 13) * inv_rms) * s2 + tl.load(base_ptr + 13).to(tl.float32)
    l12 = (tl.load(tmp_ptr + 14) * inv_rms) * s2 + tl.load(base_ptr + 14).to(tl.float32)
    l13 = (tl.load(tmp_ptr + 15) * inv_rms) * s2 + tl.load(base_ptr + 15).to(tl.float32)
    m1 = tl.maximum(tl.maximum(l10, l11), tl.maximum(l12, l13))
    e10 = tl.exp(l10 - m1); e11 = tl.exp(l11 - m1); e12 = tl.exp(l12 - m1); e13 = tl.exp(l13 - m1)
    d1 = (e10 + e11) + (e12 + e13)
    c10 = tl.div_rn(e10, d1) + hc_eps; c11 = tl.div_rn(e11, d1) + hc_eps
    c12 = tl.div_rn(e12, d1) + hc_eps; c13 = tl.div_rn(e13, d1) + hc_eps

    l20 = (tl.load(tmp_ptr + 16) * inv_rms) * s2 + tl.load(base_ptr + 16).to(tl.float32)
    l21 = (tl.load(tmp_ptr + 17) * inv_rms) * s2 + tl.load(base_ptr + 17).to(tl.float32)
    l22 = (tl.load(tmp_ptr + 18) * inv_rms) * s2 + tl.load(base_ptr + 18).to(tl.float32)
    l23 = (tl.load(tmp_ptr + 19) * inv_rms) * s2 + tl.load(base_ptr + 19).to(tl.float32)
    m2 = tl.maximum(tl.maximum(l20, l21), tl.maximum(l22, l23))
    e20 = tl.exp(l20 - m2); e21 = tl.exp(l21 - m2); e22 = tl.exp(l22 - m2); e23 = tl.exp(l23 - m2)
    d2 = (e20 + e21) + (e22 + e23)
    c20 = tl.div_rn(e20, d2) + hc_eps; c21 = tl.div_rn(e21, d2) + hc_eps
    c22 = tl.div_rn(e22, d2) + hc_eps; c23 = tl.div_rn(e23, d2) + hc_eps

    l30 = (tl.load(tmp_ptr + 20) * inv_rms) * s2 + tl.load(base_ptr + 20).to(tl.float32)
    l31 = (tl.load(tmp_ptr + 21) * inv_rms) * s2 + tl.load(base_ptr + 21).to(tl.float32)
    l32 = (tl.load(tmp_ptr + 22) * inv_rms) * s2 + tl.load(base_ptr + 22).to(tl.float32)
    l33 = (tl.load(tmp_ptr + 23) * inv_rms) * s2 + tl.load(base_ptr + 23).to(tl.float32)
    m3 = tl.maximum(tl.maximum(l30, l31), tl.maximum(l32, l33))
    e30 = tl.exp(l30 - m3); e31 = tl.exp(l31 - m3); e32 = tl.exp(l32 - m3); e33 = tl.exp(l33 - m3)
    d3 = (e30 + e31) + (e32 + e33)
    c30 = tl.div_rn(e30, d3) + hc_eps; c31 = tl.div_rn(e31, d3) + hc_eps
    c32 = tl.div_rn(e32, d3) + hc_eps; c33 = tl.div_rn(e33, d3) + hc_eps

    # 3) Exact Sinkhorn-Knopp: 1 initial col norm + (N_ITERS - 1) alternating (row, col) norms
    cs0 = (((c00 + c10) + c20) + c30) + hc_eps
    cs1 = (((c01 + c11) + c21) + c31) + hc_eps
    cs2 = (((c02 + c12) + c22) + c32) + hc_eps
    cs3 = (((c03 + c13) + c23) + c33) + hc_eps
    c00 = tl.div_rn(c00, cs0); c10 = tl.div_rn(c10, cs0); c20 = tl.div_rn(c20, cs0); c30 = tl.div_rn(c30, cs0)
    c01 = tl.div_rn(c01, cs1); c11 = tl.div_rn(c11, cs1); c21 = tl.div_rn(c21, cs1); c31 = tl.div_rn(c31, cs1)
    c02 = tl.div_rn(c02, cs2); c12 = tl.div_rn(c12, cs2); c22 = tl.div_rn(c22, cs2); c32 = tl.div_rn(c32, cs2)
    c03 = tl.div_rn(c03, cs3); c13 = tl.div_rn(c13, cs3); c23 = tl.div_rn(c23, cs3); c33 = tl.div_rn(c33, cs3)

    for _ in tl.static_range(0, N_ITERS - 1):
        r0 = ((c00 + c01) + (c02 + c03)) + hc_eps
        r1 = ((c10 + c11) + (c12 + c13)) + hc_eps
        r2 = ((c20 + c21) + (c22 + c23)) + hc_eps
        r3 = ((c30 + c31) + (c32 + c33)) + hc_eps
        c00 = tl.div_rn(c00, r0); c01 = tl.div_rn(c01, r0); c02 = tl.div_rn(c02, r0); c03 = tl.div_rn(c03, r0)
        c10 = tl.div_rn(c10, r1); c11 = tl.div_rn(c11, r1); c12 = tl.div_rn(c12, r1); c13 = tl.div_rn(c13, r1)
        c20 = tl.div_rn(c20, r2); c21 = tl.div_rn(c21, r2); c22 = tl.div_rn(c22, r2); c23 = tl.div_rn(c23, r2)
        c30 = tl.div_rn(c30, r3); c31 = tl.div_rn(c31, r3); c32 = tl.div_rn(c32, r3); c33 = tl.div_rn(c33, r3)

        cs0 = (((c00 + c10) + c20) + c30) + hc_eps
        cs1 = (((c01 + c11) + c21) + c31) + hc_eps
        cs2 = (((c02 + c12) + c22) + c32) + hc_eps
        cs3 = (((c03 + c13) + c23) + c33) + hc_eps
        c00 = tl.div_rn(c00, cs0); c10 = tl.div_rn(c10, cs0); c20 = tl.div_rn(c20, cs0); c30 = tl.div_rn(c30, cs0)
        c01 = tl.div_rn(c01, cs1); c11 = tl.div_rn(c11, cs1); c21 = tl.div_rn(c21, cs1); c31 = tl.div_rn(c31, cs1)
        c02 = tl.div_rn(c02, cs2); c12 = tl.div_rn(c12, cs2); c22 = tl.div_rn(c22, cs2); c32 = tl.div_rn(c32, cs2)
        c03 = tl.div_rn(c03, cs3); c13 = tl.div_rn(c13, cs3); c23 = tl.div_rn(c23, cs3); c33 = tl.div_rn(c33, cs3)

    tl.store(comb_out_ptr + 0,  c00); tl.store(comb_out_ptr + 1,  c01)
    tl.store(comb_out_ptr + 2,  c02); tl.store(comb_out_ptr + 3,  c03)
    tl.store(comb_out_ptr + 4,  c10); tl.store(comb_out_ptr + 5,  c11)
    tl.store(comb_out_ptr + 6,  c12); tl.store(comb_out_ptr + 7,  c13)
    tl.store(comb_out_ptr + 8,  c20); tl.store(comb_out_ptr + 9,  c21)
    tl.store(comb_out_ptr + 10, c22); tl.store(comb_out_ptr + 11, c23)
    tl.store(comb_out_ptr + 12, c30); tl.store(comb_out_ptr + 13, c31)
    tl.store(comb_out_ptr + 14, c32); tl.store(comb_out_ptr + 15, c33)

    # 4) Stream collapse using INCOMING `prev_pre` + exact V4.1 weighted RMSNorm
    pp0 = tl.load(prev_pre_ptr + 0).to(tl.float32)
    pp1 = tl.load(prev_pre_ptr + 1).to(tl.float32)
    pp2 = tl.load(prev_pre_ptr + 2).to(tl.float32)
    pp3 = tl.load(prev_pre_ptr + 3).to(tl.float32)

    h0 = h_ptr + 0 * D
    h1 = h_ptr + 1 * D
    h2 = h_ptr + 2 * D
    h3 = h_ptr + 3 * D

    sq_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        v = (
            pp0 * tl.load(h0 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp1 * tl.load(h1 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp2 * tl.load(h2 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp3 * tl.load(h3 + cols, mask=mask, other=0.0).to(tl.float32)
        )
        v_bf = v.to(h_ptr.dtype.element_ty).to(tl.float32)
        sq_acc += tl.where(mask, v_bf * v_bf, 0.0)
    inv_rms_c = tl.rsqrt(tl.sum(sq_acc, axis=0) / D + rms_eps)

    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < D
        v = (
            pp0 * tl.load(h0 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp1 * tl.load(h1 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp2 * tl.load(h2 + cols, mask=mask, other=0.0).to(tl.float32)
            + pp3 * tl.load(h3 + cols, mask=mask, other=0.0).to(tl.float32)
        )
        v_bf = v.to(h_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(ln_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        out_v = w * (v_bf * inv_rms_c)
        tl.store(normed_out_ptr + cols, out_v.to(normed_out_ptr.dtype.element_ty), mask=mask)


def triton_hc_pre_and_norm_v41_s1(
    hidden_streams: torch.Tensor,   # [1, 1, 4, D] BF16 (D=5120)
    prev_pre: torch.Tensor,         # [1, 1, 4] FP32 (incoming pre_mix)
    fn: torch.Tensor,               # [24, 4*D] FP32/BF16
    base: torch.Tensor,             # [24] FP32
    scale: torch.Tensor,            # [3] FP32
    ln_weight: torch.Tensor,        # [D] BF16/FP32
    tmp_buf: Optional[torch.Tensor] = None,
    hc_eps: float = HC_EPS,
    rms_eps: float = RMS_NORM_EPS,
    hc_sinkhorn_iters: int = HC_SINKHORN_ITERS,
    out_next_pre: Optional[torch.Tensor] = None,
    out_post: Optional[torch.Tensor] = None,
    out_comb: Optional[torch.Tensor] = None,
    out_normed: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-overhead 2-kernel S=1 fused V4.1 pipelined HC (`hc_mixes` + `hc_pre(prev_pre)` + `RMSNorm`)."""
    dev = hidden_streams.device
    D = int(hidden_streams.shape[-1])
    d_flat = 4 * D
    if tmp_buf is None:
        tmp_buf = torch.empty((25,), dtype=torch.float32, device=dev)
    if out_next_pre is None:
        out_next_pre = torch.empty((1, 1, 4), dtype=torch.float32, device=dev)
    if out_post is None:
        out_post = torch.empty((1, 1, 4), dtype=torch.float32, device=dev)
    if out_comb is None:
        out_comb = torch.empty((1, 1, 4, 4), dtype=torch.float32, device=dev)
    if out_normed is None:
        out_normed = torch.empty((1, 1, D), dtype=hidden_streams.dtype, device=dev)

    block_dot = 1024 if d_flat >= 1024 else triton.next_power_of_2(d_flat)
    block_d = 1024 if D >= 1024 else triton.next_power_of_2(D)

    _hc_rms_fn_dot_s1_kernel[(24,)](
        hidden_streams.contiguous(),
        fn.contiguous(),
        tmp_buf,
        rms_eps=float(rms_eps),
        D_FLAT=d_flat,
        BLOCK=block_dot,
        num_warps=4,
    )
    _hc_sinkhorn_collapse_rmsnorm_v41_s1_kernel[(1,)](
        hidden_streams.contiguous(),
        prev_pre.contiguous(),
        tmp_buf,
        base.contiguous(),
        scale.contiguous(),
        ln_weight.contiguous(),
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
    return out_next_pre, out_post, out_comb, out_normed


def triton_hc_pre_and_norm_v41(
    hidden_streams: torch.Tensor,   # [B, S, 4, D] BF16 (D=5120)
    prev_pre: torch.Tensor,         # [B, S, 4] FP32 (incoming pre_mix)
    fn: torch.Tensor,               # [24, 4*D] FP32/BF16
    base: torch.Tensor,             # [24] FP32
    scale: torch.Tensor,            # [3] FP32
    ln_weight: torch.Tensor,        # [D] BF16/FP32
    hc_eps: float = HC_EPS,
    rms_eps: float = RMS_NORM_EPS,
    hc_sinkhorn_iters: int = HC_SINKHORN_ITERS,
    tmp_buf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """V4.1 pipelined HyperConnection pre-step (`S >= 1` and `S == 1` fast path):
      - `hc_mixes` produces `(next_pre, post, comb)` in FP32 (`rms_eps=1e-20`, 20-iter Sinkhorn).
      - Collapses `hidden_streams` using incoming `prev_pre` -> `RMSNorm(eps=1e-20)` -> `normed`.
    Returns `(next_pre [B,S,4] fp32, post [B,S,4] fp32, comb [B,S,4,4] fp32, normed [B,S,D] bf16)`."""
    B, S, H, D = hidden_streams.shape
    assert H == 4, f"Expected hc_mult=4, got {H}"
    if B == 1 and S == 1 and hidden_streams.is_cuda:
        return triton_hc_pre_and_norm_v41_s1(
            hidden_streams,
            prev_pre,
            fn,
            base,
            scale,
            ln_weight,
            tmp_buf=tmp_buf,
            hc_eps=hc_eps,
            rms_eps=rms_eps,
            hc_sinkhorn_iters=hc_sinkhorn_iters,
        )

    M = B * S
    if 1 <= M <= 16 and hidden_streams.is_cuda:
        dev = hidden_streams.device
        d_flat = 4 * D
        tmp_m = torch.empty((M, 25), dtype=torch.float32, device=dev)
        out_next_pre = torch.empty((B, S, 4), dtype=torch.float32, device=dev)
        out_post = torch.empty((B, S, 4), dtype=torch.float32, device=dev)
        out_comb = torch.empty((B, S, 4, 4), dtype=torch.float32, device=dev)
        out_normed = torch.empty((B, S, D), dtype=hidden_streams.dtype, device=dev)
        h_c = hidden_streams.contiguous()
        block_dot = 1024 if d_flat >= 1024 else triton.next_power_of_2(d_flat)
        block_d = 1024 if D >= 1024 else triton.next_power_of_2(D)
        _hc_rms_fn_dot_small_m_kernel[(24, M)](
            h_c,
            fn.contiguous(),
            tmp_m,
            rms_eps=float(rms_eps),
            D_FLAT=d_flat,
            BLOCK=block_dot,
            num_warps=4,
        )
        _hc_sinkhorn_collapse_rmsnorm_v41_small_m_kernel[(M,)](
            h_c,
            prev_pre.contiguous(),
            tmp_m,
            base.contiguous(),
            scale.contiguous(),
            ln_weight.contiguous(),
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
        return out_next_pre, out_post, out_comb, out_normed
    h_flat = hidden_streams.flatten(start_dim=2).float()  # [B, S, 4*D]
    rsqrt = torch.rsqrt(h_flat.square().mean(-1, keepdim=True) + float(rms_eps))
    mixes = F.linear(h_flat, fn.float()) * rsqrt  # [B, S, 24] FP32
    pre_w, post_w, comb_w = mixes.split([4, 4, 16], dim=-1)
    pre_b, post_b, comb_b = base.float().split([4, 4, 16])
    s0, s1, s2 = scale.float().unbind(0)

    next_pre = torch.sigmoid(pre_w * s0 + pre_b) + float(hc_eps)
    post = 2.0 * torch.sigmoid(post_w * s1 + post_b)
    comb0 = torch.softmax(comb_w.view(M, 4, 4) * s2 + comb_b.view(4, 4), dim=-1) + float(hc_eps)

    if hidden_streams.is_cuda:
        comb_f32 = torch.empty((M, 16), dtype=torch.float32, device=hidden_streams.device)
        _hc_sinkhorn20_f32_iters_kernel[(M,)](
            comb0.contiguous(),
            comb_f32,
            hc_eps=float(hc_eps),
            N_ITERS=int(hc_sinkhorn_iters),
            num_warps=1,
        )
        comb = comb_f32.view(B, S, 4, 4)
    else:
        c = comb0
        c = c / (c.sum(dim=-2, keepdim=True) + float(hc_eps))
        for _ in range(int(hc_sinkhorn_iters) - 1):
            c = c / (c.sum(dim=-1, keepdim=True) + float(hc_eps))
            c = c / (c.sum(dim=-2, keepdim=True) + float(hc_eps))
        comb = c.view(B, S, 4, 4)

    collapsed = torch.sum(prev_pre.float().unsqueeze(-1) * hidden_streams.float(), dim=2).to(hidden_streams.dtype)
    normed = triton_rmsnorm(collapsed, ln_weight, eps=rms_eps)
    return next_pre, post, comb, normed


def triton_hc_collapse_v41(
    hidden_streams: torch.Tensor,  # [B, S, 4, D] BF16
    pre_mix: torch.Tensor,         # [B, S, 4] FP32
) -> torch.Tensor:
    """Exact V4.1 `Block.hc_pre`: collapses 4 HC copies into `[B, S, D]` (used at final head too)."""
    return torch.sum(pre_mix.float().unsqueeze(-1) * hidden_streams.float(), dim=2).to(hidden_streams.dtype)


@triton.jit
def _hc_post_v41_kernel(
    h_ptr,          # [M, 4, D] BF16
    sub_ptr,        # [M, D] BF16
    post_ptr,       # [M, 4] FP32 or BF16
    comb_ptr,       # [M, 16] FP32 or BF16 (comb^T @ h: sum_i comb[i, j] * h[i])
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


def triton_hc_post_v41(
    hidden_streams: torch.Tensor,  # [B, S, 4, D] BF16 (or sub_out if passed in model.py order)
    sub_out: torch.Tensor,         # [B, S, D] BF16 (or residual if passed in model.py order)
    post: torch.Tensor,            # [B, S, 4] FP32 or BF16
    comb: torch.Tensor,            # [B, S, 4, 4] FP32 or BF16
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact V4.1 `hc_post` with transposed residual mix (`comb^T @ residual`):
    `y[b, s, j, d] = post[b, s, j] * sub_out[b, s, d] + sum_i comb[b, s, i, j] * hidden_streams[b, s, i, d]`."""
    if hidden_streams.ndim < sub_out.ndim:
        hidden_streams, sub_out = sub_out, hidden_streams
    if not hidden_streams.is_cuda:
        y = (
            post.float().unsqueeze(-1) * sub_out.float().unsqueeze(-2)
            + torch.sum(comb.float().unsqueeze(-1) * hidden_streams.float().unsqueeze(-2), dim=2)
        ).to(hidden_streams.dtype)
        if out is not None:
            out.copy_(y)
            return out
        return y
    D = int(hidden_streams.shape[-1])
    M = int(hidden_streams.numel() // (4 * D))
    if out is None:
        out = torch.empty_like(hidden_streams)
    BLOCK_D = 256
    _hc_post_v41_kernel[(M, triton.cdiv(D, BLOCK_D))](
        hidden_streams.contiguous(),
        sub_out.contiguous(),
        post.contiguous(),
        comb.contiguous(),
        out,
        D=D,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return out


# Backwards-compatible alias
triton_hc_writeback = triton_hc_post_v41


# ============================================================================
# 3. V4.1 MOE ROUTER (`sqrt(softplus(logit))`, E=384, E_PAD=512, TOP-6)
# ============================================================================

@triton.jit
def _router_v41_masked_topk6_s1_kernel(
    logits_ptr,        # [E] FP32/BF16 (E=384)
    bias_ptr,          # [E] FP32/BF16
    mask_ptr,          # [E] uint8/bool (ignored when HAS_MASK=False)
    out_idx_ptr,       # [K_TOP] int32
    out_sc_ptr,        # [K_TOP] float32 (unbiased scores gathered)
    out_cov_mass_ptr,  # [1] float32 unmasked Top-K resident mass fraction (used when RECORD_COV=True)
    out_cov_hits_ptr,  # [1] int32 (hit_cnt | (top1_in_mask << 8)) (used when RECORD_COV=True)
    inv_temp,          # float32 (1.0 / gate_temp)
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K_TOP: tl.constexpr,
    HAS_MASK: tl.constexpr,
    RECORD_COV: tl.constexpr,
):
    """Single-block fused V4.1 MoE router (`E=384`, `E_PAD=512`, `K_TOP=6`):
      - `scores = sqrt(softplus(logit / gate_temp))` with stable `where(lg > 20, lg, log(1 + exp(lg)))`
      - `sel = scores + bias` (masked to `-1e9` for disallowed experts, `-1e30` for padded `>= E`)
      - Returns sorted Top-K `(idx_i32, unbiased_scores_f32)` and optional unmasked corridor coverage."""
    offs = tl.arange(0, E_PAD)
    valid = offs < E

    lg = tl.load(logits_ptr + offs, mask=valid, other=0.0).to(tl.float32) * inv_temp
    lg_safe = tl.minimum(lg, 20.0)
    sp = tl.where(lg > 20.0, lg, tl.log(1.0 + tl.exp(lg_safe)))
    sc = tl.sqrt(tl.maximum(sp, 0.0))

    bs = tl.load(bias_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    if HAS_MASK:
        mk = tl.load(mask_ptr + offs, mask=valid, other=0)
        sel = tl.where(valid, tl.where(mk != 0, sc + bs, -1.0e9), -1.0e30)
        if RECORD_COV:
            sel_raw = tl.where(valid, sc + bs, -1.0e30)
            raw_sum = tl.zeros((), dtype=tl.float32)
            hit_sum = tl.zeros((), dtype=tl.float32)
            hit_cnt = tl.zeros((), dtype=tl.int32)
            top1_hit = tl.zeros((), dtype=tl.int32)
            mk_i32 = tl.where(mk != 0, 1, 0)
            for k in tl.static_range(0, K_TOP):
                r_idx = tl.argmax(sel_raw, axis=0)
                is_r = offs == r_idx
                r_sc = tl.sum(tl.where(is_r, sc, 0.0), axis=0)
                r_mk = tl.sum(tl.where(is_r, mk_i32, 0), axis=0)
                raw_sum += r_sc
                hit_sum += tl.where(r_mk != 0, r_sc, 0.0)
                hit_cnt += r_mk
                if k == 0:
                    top1_hit = r_mk
                sel_raw = tl.where(is_r, -1.0e30, sel_raw)
            tl.store(out_cov_mass_ptr, hit_sum / (raw_sum + 1.0e-20))
            tl.store(out_cov_hits_ptr, hit_cnt + (top1_hit << 8))
    else:
        sel = tl.where(valid, sc + bs, -1.0e30)

    for k in tl.static_range(0, K_TOP):
        best_idx = tl.argmax(sel, axis=0)
        best_sc = tl.sum(tl.where(offs == best_idx, sc, 0.0), axis=0)
        tl.store(out_idx_ptr + k, best_idx.to(tl.int32))
        tl.store(out_sc_ptr + k, best_sc)
        sel = tl.where(offs == best_idx, -1.0e30, sel)


@triton.jit
def _router_v41_bf16_gemv_s1_kernel(
    x_ptr,          # [K] BF16/FP32
    w_ptr,          # [E, K] BF16/FP32 (E=384, K=5120)
    out_ptr,        # [E] FP32
    E,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXACT_K: tl.constexpr,
):
    """High-bandwidth S=1 BF16->FP32 router GEMV with zero intermediate FP32 weight copy
    and zero in-loop reductions (`~0.019 ms`, >200 GB/s on consumer GDDR6 GPUs)."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < E
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    w_row_base = w_ptr + offs_n[:, None] * K

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + offs_k
        if EXACT_K:
            xv = tl.load(x_ptr + cols, eviction_policy="evict_last").to(tl.float32)
            wt = tl.load(
                w_row_base + cols[None, :],
                mask=mask_n[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        else:
            mk = cols < K
            xv = tl.load(x_ptr + cols, mask=mk, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wt = tl.load(
                w_row_base + cols[None, :],
                mask=mask_n[:, None] & mk[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        acc += wt * xv[None, :]

    out = tl.sum(acc, axis=1)
    tl.store(out_ptr + offs_n, out, mask=mask_n)


_ROUTER_LOGITS_BUF_CACHE: Dict[Tuple[torch.device, int], torch.Tensor] = {}
_ROUTER_LOGITS_BATCH_CACHE: Dict[Tuple[torch.device, int, int], torch.Tensor] = {}


@triton.jit
def _router_v41_bf16_gemm_small_m_kernel(
    x_ptr,          # [M, K] BF16/FP32
    w_ptr,          # [E, K] BF16/FP32
    out_ptr,        # [M, E] FP32
    M,
    E,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXACT_K: tl.constexpr,
):
    """Small-batch (`1 <= M <= 16`) FP32-exact BF16 router GEMM reading `gate.weight` ONCE across all M tokens."""
    pid = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < E
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        cols = k0 + offs_k
        if EXACT_K:
            xt = tl.load(
                x_ptr + offs_m[:, None] * K + cols[None, :],
                mask=mask_m[:, None],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.bfloat16)
            wt = tl.load(
                w_ptr + offs_n[:, None] * K + cols[None, :],
                mask=mask_n[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)
        else:
            mk = cols < K
            xt = tl.load(
                x_ptr + offs_m[:, None] * K + cols[None, :],
                mask=mask_m[:, None] & mk[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.bfloat16)
            wt = tl.load(
                w_ptr + offs_n[:, None] * K + cols[None, :],
                mask=mask_n[:, None] & mk[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)
        acc = tl.dot(xt, tl.trans(wt), acc)

    tl.store(
        out_ptr + offs_m[:, None] * E + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _router_v41_masked_topk6_batch_kernel(
    logits_ptr,     # [M, E] FP32
    bias_ptr,       # [E] FP32/BF16
    mask_ptr,       # [E] uint8/bool (ignored when HAS_MASK=False)
    out_idx_ptr,    # [M, K_TOP] int32
    out_sc_ptr,     # [M, K_TOP] float32
    inv_temp,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K_TOP: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """Grid=(M,): fused `sqrt(softplus(logit))` + bias + optional mask + sorted Top-K for batch `M`."""
    m = tl.program_id(0)
    offs = tl.arange(0, E_PAD)
    valid = offs < E

    lg = tl.load(logits_ptr + m * E + offs, mask=valid, other=0.0).to(tl.float32) * inv_temp
    lg_safe = tl.minimum(lg, 20.0)
    sp = tl.where(lg > 20.0, lg, tl.log(1.0 + tl.exp(lg_safe)))
    sc = tl.sqrt(tl.maximum(sp, 0.0))

    bs = tl.load(bias_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    if HAS_MASK:
        mk = tl.load(mask_ptr + offs, mask=valid, other=0)
        sel = tl.where(valid, tl.where(mk != 0, sc + bs, -1.0e9), -1.0e30)
    else:
        sel = tl.where(valid, sc + bs, -1.0e30)

    idx_row = out_idx_ptr + m * K_TOP
    sc_row = out_sc_ptr + m * K_TOP
    for k in tl.static_range(0, K_TOP):
        best_idx = tl.argmax(sel, axis=0)
        best_sc = tl.sum(tl.where(offs == best_idx, sc, 0.0), axis=0)
        tl.store(idx_row + k, best_idx.to(tl.int32))
        tl.store(sc_row + k, best_sc)
        sel = tl.where(offs == best_idx, -1.0e30, sel)


def triton_router_v41_linear_topk6_batch(
    x_bf16: torch.Tensor,                       # [..., K] BF16/FP32
    gate_w_bf16: torch.Tensor,                  # [E, K] BF16/FP32
    gate_bias_f32: torch.Tensor,                # [E] FP32/BF16
    mask: Optional[torch.Tensor] = None,        # [E] bool/uint8 or None
    top_k: int = TOP_K_OFFICIAL,
    gate_temp: float = 1.0,
    normalize: bool = False,
    route_scale: float = ROUTED_SCALING_FACTOR,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused small-batch (`1 <= M <= 16`) FP32-exact BF16 Router Linear + `sqrt(softplus)` + bias + Top-K."""
    lead_shape = x_bf16.shape[:-1]
    K = int(x_bf16.shape[-1])
    E = int(gate_w_bf16.shape[0])
    M = int(x_bf16.numel() // K)
    k_top = int(top_k)

    if M == 1 and x_bf16.is_cuda:
        idx1, sc1 = triton_router_v41_linear_topk6_s1(
            x_bf16,
            gate_w_bf16,
            gate_bias_f32,
            mask=mask,
            top_k=k_top,
            gate_temp=gate_temp,
            normalize=normalize,
            route_scale=route_scale,
        )
        return idx1.view(*lead_shape, k_top), sc1.view(*lead_shape, k_top)

    if 1 < M <= 16 and x_bf16.is_cuda:
        dev = x_bf16.device
        key = (dev, M, E)
        lg_buf = _ROUTER_LOGITS_BATCH_CACHE.get(key)
        if lg_buf is None:
            lg_buf = torch.empty((M, E), dtype=torch.float32, device=dev)
            _ROUTER_LOGITS_BATCH_CACHE[key] = lg_buf
        bn = 32 if E >= 64 else 16
        bk = 64 if K >= 64 else triton.next_power_of_2(max(16, K))
        _router_v41_bf16_gemm_small_m_kernel[(triton.cdiv(E, bn),)](
            x_bf16.contiguous().view(M, K),
            gate_w_bf16.contiguous(),
            lg_buf,
            M,
            E,
            K=K,
            BLOCK_N=bn,
            BLOCK_K=bk,
            EXACT_K=(K % bk == 0),
            num_warps=4,
        )
        out_idx = torch.empty((M, k_top), dtype=torch.int32, device=dev)
        out_sc = torch.empty((M, k_top), dtype=torch.float32, device=dev)
        e_pad = triton.next_power_of_2(E)
        has_mask = mask is not None
        mask_arg = mask.contiguous().view(E) if has_mask else lg_buf
        _router_v41_masked_topk6_batch_kernel[(M,)](
            lg_buf,
            gate_bias_f32.contiguous().view(E),
            mask_arg,
            out_idx,
            out_sc,
            float(1.0 / gate_temp),
            E=E,
            E_PAD=e_pad,
            K_TOP=k_top,
            HAS_MASK=has_mask,
            num_warps=4,
        )
        if normalize:
            if k_top > 1:
                out_sc = out_sc / (out_sc.sum(dim=-1, keepdim=True) + 1e-20)
            out_sc = out_sc * float(route_scale)
        return out_idx.view(*lead_shape, k_top), out_sc.view(*lead_shape, k_top)

    lg = F.linear(x_bf16.reshape(M, K).float(), gate_w_bf16.float())
    idx, sc = router_v41_topk_batch(
        lg,
        gate_bias_f32,
        mask=mask,
        top_k=k_top,
        gate_temp=gate_temp,
        normalize=normalize,
        route_scale=route_scale,
    )
    return idx.view(*lead_shape, k_top), sc.view(*lead_shape, k_top)


def triton_router_v41_linear_topk6_s1(
    x_bf16: torch.Tensor,                       # [K] or [1, K] or [1, 1, K] BF16/FP32
    gate_w_bf16: torch.Tensor,                  # [E, K] BF16/FP32 (E=384, K=5120)
    gate_bias_f32: torch.Tensor,                # [E] FP32/BF16
    mask: Optional[torch.Tensor] = None,        # [E] bool/uint8 or None (all allowed)
    top_k: int = TOP_K_OFFICIAL,
    gate_temp: float = 1.0,
    out_idx: Optional[torch.Tensor] = None,
    out_sc: Optional[torch.Tensor] = None,
    logits_buf: Optional[torch.Tensor] = None,  # Optional static [E] FP32 scratch (0 alloc for CUDA Graph)
    normalize: bool = False,
    route_scale: float = ROUTED_SCALING_FACTOR,
    cov_mass_out: Optional[torch.Tensor] = None,
    cov_hits_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused S=1 V4.1 BF16 Router Linear -> FP32 logits + `sqrt(softplus)` + `bias` + Top-K.
    Eliminates BF16->FP32 matrix cast allocation (~0.019 ms CUDA Graph / ~0.026 ms eager vs ~0.156 ms)."""
    E, K = int(gate_w_bf16.shape[0]), int(gate_w_bf16.shape[1])
    k_top = int(top_k)
    dev = x_bf16.device
    if out_idx is None:
        out_idx = torch.empty((k_top,), dtype=torch.int32, device=dev)
    if out_sc is None:
        out_sc = torch.empty((k_top,), dtype=torch.float32, device=dev)

    if x_bf16.is_cuda:
        if logits_buf is None:
            key = (dev, E)
            logits_buf = _ROUTER_LOGITS_BUF_CACHE.get(key)
            if logits_buf is None:
                logits_buf = torch.empty((E,), dtype=torch.float32, device=dev)
                _ROUTER_LOGITS_BUF_CACHE[key] = logits_buf
        logits_1d = logits_buf.view(E)

        block_n = 2 if E >= 64 else (4 if E >= 4 else 1)
        block_k = 256 if K >= 256 else triton.next_power_of_2(max(16, K))
        _router_v41_bf16_gemv_s1_kernel[(triton.cdiv(E, block_n),)](
            x_bf16.contiguous().view(K),
            gate_w_bf16.contiguous(),
            logits_1d,
            E,
            K=K,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            EXACT_K=(K % block_k == 0),
            num_warps=2,
        )
        e_pad = triton.next_power_of_2(E)
        has_mask = mask is not None
        mask_arg = mask.contiguous() if has_mask else logits_1d
        record_cov = bool(has_mask and cov_mass_out is not None and cov_hits_out is not None)
        cov_m_arg = cov_mass_out if record_cov else out_sc
        cov_h_arg = cov_hits_out if record_cov else out_idx
        _router_v41_masked_topk6_s1_kernel[(1,)](
            logits_1d,
            gate_bias_f32.contiguous().view(E),
            mask_arg.view(E),
            out_idx.view(k_top),
            out_sc.view(k_top),
            cov_m_arg,
            cov_h_arg,
            float(1.0 / gate_temp),
            E=E,
            E_PAD=e_pad,
            K_TOP=k_top,
            HAS_MASK=has_mask,
            RECORD_COV=record_cov,
            num_warps=4,
        )
        if normalize:
            if k_top > 1:
                out_sc.div_(out_sc.sum() + 1e-20)
            out_sc.mul_(float(route_scale))
        return out_idx, out_sc

    lg = F.linear(x_bf16.reshape(1, K).float(), gate_w_bf16.float()).view(E)
    if logits_buf is not None:
        logits_buf.view(E).copy_(lg)
    return triton_router_v41_topk6_s1(
        lg,
        gate_bias_f32,
        mask=mask,
        top_k=k_top,
        gate_temp=gate_temp,
        out_idx=out_idx,
        out_sc=out_sc,
        normalize=normalize,
        route_scale=route_scale,
        cov_mass_out=cov_mass_out,
        cov_hits_out=cov_hits_out,
    )


def triton_router_v41_topk6_s1(
    logits: torch.Tensor,                       # [384] or [1, 384] or [1, 1, 384]
    bias: torch.Tensor,                         # [384] FP32/BF16
    mask: Optional[torch.Tensor] = None,        # [384] bool/uint8 or None (all allowed)
    top_k: int = TOP_K_OFFICIAL,
    gate_temp: float = 1.0,
    out_idx: Optional[torch.Tensor] = None,
    out_sc: Optional[torch.Tensor] = None,
    normalize: bool = False,
    route_scale: float = ROUTED_SCALING_FACTOR,
    cov_mass_out: Optional[torch.Tensor] = None,
    cov_hits_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused S=1 V4.1 MoE router returning sorted Top-K `(idx_i32, scores_f32)`.
    By default (`normalize=False`) returns raw gathered unbiased `sqrt(softplus(logit))` scores;
    pass `normalize=True` to additionally apply `scores / (sum + 1e-20) * route_scale`."""
    E = int(logits.shape[-1])
    k_top = int(top_k)
    dev = logits.device
    if out_idx is None:
        out_idx = torch.empty((k_top,), dtype=torch.int32, device=dev)
    if out_sc is None:
        out_sc = torch.empty((k_top,), dtype=torch.float32, device=dev)

    if logits.is_cuda:
        e_pad = triton.next_power_of_2(E)
        has_mask = mask is not None
        mask_arg = mask.contiguous() if has_mask else logits.contiguous()
        record_cov = bool(has_mask and cov_mass_out is not None and cov_hits_out is not None)
        cov_m_arg = cov_mass_out if record_cov else out_sc
        cov_h_arg = cov_hits_out if record_cov else out_idx
        _router_v41_masked_topk6_s1_kernel[(1,)](
            logits.contiguous().view(E),
            bias.contiguous().view(E),
            mask_arg.view(E),
            out_idx.view(k_top),
            out_sc.view(k_top),
            cov_m_arg,
            cov_h_arg,
            float(1.0 / gate_temp),
            E=E,
            E_PAD=e_pad,
            K_TOP=k_top,
            HAS_MASK=has_mask,
            RECORD_COV=record_cov,
            num_warps=4,
        )
    else:
        lg = logits.float().view(E) / float(gate_temp)
        sc = F.softplus(lg).sqrt()
        sel_raw = sc + bias.float().view(E)
        if mask is not None:
            mk_b = mask.view(E).bool()
            if cov_mass_out is not None and cov_hits_out is not None:
                raw_top = sel_raw.topk(k_top, dim=-1, sorted=True).indices
                raw_sc = sc.gather(0, raw_top)
                raw_mk = mk_b.gather(0, raw_top)
                cov_mass_out.fill_(float(raw_sc[raw_mk].sum().item() / (float(raw_sc.sum().item()) + 1e-20)))
                top1_h = 1 if bool(raw_mk[0].item()) else 0
                cov_hits_out.fill_(int(raw_mk.sum().item()) + (top1_h << 8))
            sel = torch.where(mk_b, sel_raw, torch.full_like(sel_raw, -1.0e9))
        else:
            sel = sel_raw
        top_idx = sel.topk(k_top, dim=-1, sorted=True).indices
        out_idx.copy_(top_idx.to(torch.int32))
        out_sc.copy_(sc.gather(0, top_idx))

    if normalize:
        if k_top > 1:
            out_sc.div_(out_sc.sum() + 1e-20)
        out_sc.mul_(float(route_scale))
    return out_idx, out_sc


def router_v41_topk_batch(
    logits: torch.Tensor,                       # [..., E] FP32/BF16
    bias: torch.Tensor,                         # [E] or [..., E] FP32/BF16
    mask: Optional[torch.Tensor] = None,        # [E] or [..., E] bool/uint8
    top_k: int = TOP_K_OFFICIAL,
    gate_temp: float = 1.0,
    normalize: bool = True,
    route_scale: float = ROUTED_SCALING_FACTOR,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact V4.1 batched MoE router (`sqrt(softplus(logit))`) matching `Gate.forward`.
    Returns `(indices_i32, weights_f32)`."""
    lg = logits.float() / float(gate_temp)
    scores = F.softplus(lg).sqrt()
    sel = scores + bias.float()
    if mask is not None:
        sel = torch.where(mask.bool(), sel, torch.full_like(sel, -1.0e9))
    indices = sel.topk(int(top_k), dim=-1, sorted=True).indices
    weights = scores.gather(-1, indices)
    if normalize:
        if int(top_k) > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * float(route_scale)
    return indices.to(torch.int32), weights


# ============================================================================
# 4. V4.1 INTERLEAVED ROPE TABLES (LOCAL theta=10000 & YARN theta=160000)
# ============================================================================

def precompute_v41_rope_cos_sin(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: int,
    beta_slow: int,
    device: torch.device | str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact port of `precompute_freqs_cis` returning FP32 `(cos, sin)` of shape `[seqlen, dim // 2]`.
    Matches `torch.polar(1, freqs)` real & imag components bit-for-bit."""
    freqs = 1.0 / (float(base) ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / float(dim)))
    if original_seq_len > 0:
        def _corrected_dim(rotations: int) -> float:
            return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

        low = max(math.floor(_corrected_dim(beta_fast)), 0)
        high = min(math.ceil(_corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / float(factor) * (1.0 - smooth) + freqs * smooth

    positions = torch.arange(int(seqlen), dtype=torch.float32, device=device)
    angles = torch.outer(positions, freqs)
    return torch.cos(angles).contiguous(), torch.sin(angles).contiguous()


def compute_v41_rope_tables(
    max_seq_len: int,
    device: torch.device | str = "cuda",
    rope_dim: int = QK_ROPE_DIM,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Compute BOTH exact V4.1 interleaved RoPE `(cos, sin)` FP32 tables (`[max_seq_len, 32]`):
      - `"local"`: `theta=10000`, NO YaRN (used by `L0, L1` and `mtp` sliding-only layers)
      - `"yarn"` : `theta=160000`, YaRN `orig=65536, factor=16, beta_fast=32, beta_slow=1`
                   (used by `L2..L39` window KV, compressed KV, and indexer).
    """
    cos_local, sin_local = precompute_v41_rope_cos_sin(
        dim=int(rope_dim),
        seqlen=int(max_seq_len),
        original_seq_len=0,
        base=10000.0,
        factor=16.0,
        beta_fast=32,
        beta_slow=1,
        device=device,
    )
    cos_yarn, sin_yarn = precompute_v41_rope_cos_sin(
        dim=int(rope_dim),
        seqlen=int(max_seq_len),
        original_seq_len=65536,
        base=160000.0,
        factor=16.0,
        beta_fast=32,
        beta_slow=1,
        device=device,
    )
    return {
        "local": (cos_local, sin_local),
        "yarn": (cos_yarn, sin_yarn),
    }


__all__ = [
    "_rmsnorm_weighted_kernel",
    "_rmsnorm_unweighted_kernel",
    "triton_rmsnorm",
    "triton_unweighted_rmsnorm",
    "make_identity_pre_mix",
    "_hc_sinkhorn20_f32_iters_kernel",
    "_hc_rms_fn_dot_s1_kernel",
    "_hc_sinkhorn_collapse_rmsnorm_v41_s1_kernel",
    "triton_hc_pre_and_norm_v41_s1",
    "triton_hc_pre_and_norm_v41",
    "triton_hc_collapse_v41",
    "_hc_post_v41_kernel",
    "triton_hc_post_v41",
    "triton_hc_writeback",
    "_router_v41_bf16_gemv_s1_kernel",
    "_router_v41_masked_topk6_s1_kernel",
    "triton_router_v41_linear_topk6_s1",
    "triton_router_v41_linear_topk6_batch",
    "triton_router_v41_topk6_s1",
    "router_v41_topk_batch",
    "precompute_v41_rope_cos_sin",
    "compute_v41_rope_tables",
]
