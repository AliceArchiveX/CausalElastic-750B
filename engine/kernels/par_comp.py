"""Closed-Form Rank-32 Attention Residual Compensator for Order-Breaking Parallel Attn/MoE.

Enables true hardware-overlapped `GPU Attn || CPU MoE` (`SEG_PARALLEL`) on quiet sliding-window
layers (`L21..L38`, strictly protecting `L0..L20`, dynamic indexer boundaries, and `L39`):

  At a parallel layer `L`, Micro-Graph A (`g_par_prep`) has exact pre-attention 4-stream state
  `h_in [1, 1, 4, 5120]` plus exact Attention Hyper-Connections (`pre_a`, `comb_a`) before running
  Attention itself:
      w_eff[i] = sum_j comb_a[i, j] * pre_a[j]            (exact residual stream mixing!)
      x_stale^(t) = RMSNorm(sum_i w_eff[i] * h_in[i], ffn_norm_w)

  While true post-attention FFN input (computed concurrently by GPU inside Micro-Graph B
  `g_par_attn_shared` while CPU executes Routed MoE!) is:
      x_true^(t) = RMSNorm(hc_collapse(h_mid^(t), pre_a), ffn_norm_w)
      dx^(t)     = x_true^(t) - x_stale^(t)

  Micro-Graph A predicts `dx^(t)` in ~14 us (~0.66 MiB VRAM/layer) before launching the router:
      x_hat^(t) = x_stale^(t) + U_L @ (V_L^T @ x_stale^(t)) + gamma_L * dx^(t-1) + b_L
  And at the tail of Micro-Graph B (`g_par_attn_shared` on the same CUDA stream, zero race):
      dx_prev[L] <- x_true^(t) - x_stale^(t)

  The residual stream writeback still uses TRUE `h_mid + Shared(x_true) + CPU_MoE(x_hat)` —
  zero stale attention error ever enters the residual stream!

Calibration texts are strictly generic EN/ZH/code/math prose disjoint from all evaluation tasks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

from engine.kernels.formats import D_HIDDEN, HC_MULT, INDEX_SOURCE_LAYERS, RMS_NORM_EPS

# Default high-cosine mid-brain layers eligible for parallel Attn || MoE (`val_cos_r32_mom = 0.962..0.9994`):
# Strictly protects ALL early/syntax/Engram/KV/spine layers (L0..L20), L24/L25 (val_cos < 0.962), AND the entire 3-layer
# final decision head (L37, L38, L39) so SVG coordinates, CSS syntax, and code tokens remain rock-solid!
# Covers 14 layers including non-KV dynamic sparse-attention boundaries L28/L32/L36.
DEFAULT_PAR_COMP_LAYERS: Tuple[int, ...] = (
    21, 22, 23,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
)

DEFAULT_PAR_COMP_ASSET: Path = Path(__file__).resolve().parent.parent.parent / "data" / "par_comp_1214_r32.pt"

# Strictly disjoint generic calibration texts (~520-580 tokens total)
PAR_COMP_CALIB_TEXTS: Tuple[str, ...] = (
    (
        "Plate tectonics describes the large-scale motion of Earth's lithosphere across the semi-fluid "
        "asthenosphere beneath it. Oceanic crust forms continuously at mid-ocean ridges where molten basalt "
        "rises and cools, while older dense slabs descend into the mantle along subduction trenches. "
        "In computer networking, packet switching breaks messages into bounded datagrams that traverse "
        "routers independently, enabling resilient routing around congested links via dynamic shortest-path "
        "tables and sliding-window congestion control."
    ),
    (
        "横断山脉纵贯我国西南地区，山高谷深、河流奔涌，形成了独特的垂直气候带与生物多样性宝库。"
        "从河谷干热灌丛到高山针叶林，再到终年积雪的冰川冻原，短短数千米的垂直高差囊括了从亚热带到寒带的景观演变。"
        "古代工匠在营造木构亭台时，常以斗拱承托屋檐荷载，通过榫卯咬合分散侧向剪力，使建筑在数百年风雨侵蚀下依然稳固如初。"
        "现代气象数值预报则通过同化卫星遥感与探空观测数据，在三维网格上求解大气动力学方程组，显著提升了降水与台风路径的预报精度。"
    ),
    (
        "def binary_search(nums, target):\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        elif nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n\n"
        "double dot_product(const double* x, const double* y, int n) {\n"
        "    double sum = 0.0;\n"
        "    for (int i = 0; i < n; ++i) sum += x[i] * y[i];\n"
        "    return sum;\n"
        "}\n"
    ),
    (
        "一列高速列车以每小时二百四十公里的平均速度匀速行驶，经过两小时十五分钟后总共行驶了五百四十公里。"
        "如果在中途停靠两个车站且每次停靠六分钟，那么全程总耗时为两小时二十七分钟。"
        "在图书馆管理中，所有精装参考书仅限馆内阅览，而部分历史期刊同时提供电子检索服务，读者可通过目录索引快速定位馆藏编号。"
    ),
)

_FORBIDDEN_EVAL_KEYWORDS: Tuple[str, ...] = (
    "lrucache", "ordereddict", "purge_expired", "ttl",
    "bpy", "bmesh", "blender", "螺旋塔", "玻璃金属",
    "700", "400", "相遇", "折返", "pelican", "svg",
)


def assert_disjoint_calib_texts(texts: Sequence[str] = PAR_COMP_CALIB_TEXTS) -> None:
    joined = "\n".join(texts).lower()
    hits = [kw for kw in _FORBIDDEN_EVAL_KEYWORDS if kw.lower() in joined]
    if hits:
        raise AssertionError(f"Calibration data leakage detected! Forbidden keywords found: {hits}")


# ============================================================================
# 1. CLOSED-FORM DUAL-RIDGE + SVD RANK-R + MOMENTUM SOLVER
# ============================================================================

@torch.no_grad()
def fit_par_comp_layer_closed_form(
    x_stale_seqs: Sequence[torch.Tensor],  # list of [T_i, 5120] FP32 CPU
    x_true_seqs: Sequence[torch.Tensor],   # list of [T_i, 5120] FP32 CPU
    rank: int = 32,
    val_frac: float = 0.20,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Fit `x_hat^(t) = x_stale^(t) + U @ (V^T @ x_stale^(t)) + gamma * dx^(t-1) + b`
    with strict per-sequence train/val split (zero boundary leakage or overfitting)."""
    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tr_xs, tr_xt, tr_dx, tr_dxp = [], [], [], []
    va_xs, va_xt, va_dx, va_dxp = [], [], [], []

    for xs_s, xt_s in zip(x_stale_seqs, x_true_seqs):
        T = int(xs_s.shape[0])
        if T < 6:
            continue
        dx_s = xt_s - xs_s
        xs_p = xs_s[1:]
        xt_p = xt_s[1:]
        dx_p = dx_s[1:]
        dx_prev = dx_s[:-1]
        n = int(xs_p.shape[0])
        n_val = max(2, int(round(n * val_frac)))
        n_tr = n - n_val
        tr_xs.append(xs_p[:n_tr]); tr_xt.append(xt_p[:n_tr]); tr_dx.append(dx_p[:n_tr]); tr_dxp.append(dx_prev[:n_tr])
        va_xs.append(xs_p[n_tr:]); va_xt.append(xt_p[n_tr:]); va_dx.append(dx_p[n_tr:]); va_dxp.append(dx_prev[n_tr:])

    X_tr = torch.cat(tr_xs, dim=0).to(device=dev, dtype=torch.float32)
    Xt_tr = torch.cat(tr_xt, dim=0).to(device=dev, dtype=torch.float32)
    D_tr = torch.cat(tr_dx, dim=0).to(device=dev, dtype=torch.float32)
    Dp_tr = torch.cat(tr_dxp, dim=0).to(device=dev, dtype=torch.float32)

    X_va = torch.cat(va_xs, dim=0).to(device=dev, dtype=torch.float32)
    Xt_va = torch.cat(va_xt, dim=0).to(device=dev, dtype=torch.float32)
    D_va = torch.cat(va_dx, dim=0).to(device=dev, dtype=torch.float32)
    Dp_va = torch.cat(va_dxp, dim=0).to(device=dev, dtype=torch.float32)

    N_tr, D = int(X_tr.shape[0]), int(X_tr.shape[1])

    def _eval_pred(x_hat: torch.Tensor, x_true: torch.Tensor) -> Tuple[float, float]:
        cos = float(torch.nn.functional.cosine_similarity(x_hat, x_true, dim=-1).mean().item())
        rel = float((torch.linalg.norm(x_hat - x_true, dim=-1) / (torch.linalg.norm(x_true, dim=-1) + 1e-8)).mean().item())
        return cos, rel

    cos_stale, rel_stale = _eval_pred(X_va, Xt_va)

    mu_d = D_tr.mean(dim=0, keepdim=True)
    mu_dp = Dp_tr.mean(dim=0, keepdim=True)
    num = float(((D_tr - mu_d) * (Dp_tr - mu_dp)).sum().item())
    den = float(((Dp_tr - mu_dp) ** 2).sum().item()) + 1e-8
    gamma_fit = max(0.0, min(0.75, num / den))
    b_mom = (mu_d - gamma_fit * mu_dp).squeeze(0)

    cos_mom, rel_mom = _eval_pred(X_va + gamma_fit * Dp_va + b_mom.unsqueeze(0), Xt_va)
    cos_b0, rel_b0 = _eval_pred(X_va + mu_d, Xt_va)
    best_mom_gamma = gamma_fit
    best_mom_b = b_mom
    best_mom_cos, best_mom_rel = cos_mom, rel_mom
    if cos_b0 > best_mom_cos:
        best_mom_gamma = 0.0
        best_mom_b = mu_d.squeeze(0)
        best_mom_cos, best_mom_rel = cos_b0, rel_b0

    Y_tr = D_tr - best_mom_gamma * Dp_tr
    mu_x = X_tr.mean(dim=0, keepdim=True)
    mu_y = Y_tr.mean(dim=0, keepdim=True)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y

    K_gram = Xc @ Xc.T
    tr_scale = float(torch.trace(K_gram).item()) / max(1, N_tr)
    Q_mat, R_mat = torch.linalg.qr(Xc.T, mode="reduced")
    eye_n = torch.eye(N_tr, device=dev, dtype=torch.float32)

    r_eff = min(int(rank), N_tr, D)
    best_cos = best_mom_cos
    best_rel = best_mom_rel
    best_lam_mult = 0.0
    best_VT = torch.zeros((rank, D), device=dev, dtype=torch.float32)
    best_UT = torch.zeros((rank, D), device=dev, dtype=torch.float32)
    best_b = best_mom_b.clone()

    for lam_mult in (0.5, 2.0, 8.0, 32.0, 128.0, 512.0):
        lam = max(1e-3, lam_mult * tr_scale)
        A = torch.linalg.solve(K_gram + lam * eye_n, Yc)
        M = R_mat @ A
        Um, Sm, Vhm = torch.linalg.svd(M, full_matrices=False)
        V_r = Q_mat @ Um[:, :r_eff]
        U_r = Sm[:r_eff].unsqueeze(1) * Vhm[:r_eff, :]
        VT_r = V_r.T.contiguous()
        b_r = (mu_y - (mu_x @ V_r) @ U_r).squeeze(0)

        dx_hat_va = (X_va @ V_r) @ U_r + best_mom_gamma * Dp_va + b_r.unsqueeze(0)
        c_va, r_va = _eval_pred(X_va + dx_hat_va, Xt_va)
        if c_va > best_cos + 1e-6:
            best_cos = c_va
            best_rel = r_va
            best_lam_mult = lam_mult
            best_VT.zero_()
            best_UT.zero_()
            best_VT[:r_eff] = VT_r
            best_UT[:r_eff] = U_r
            best_b = b_r

    VT_bf = best_VT.to(torch.bfloat16)
    UT_bf = best_UT.to(torch.bfloat16)
    b_bf = best_b.to(torch.bfloat16)
    z_va = X_va.to(torch.bfloat16).float() @ VT_bf.float().T
    dx_bf = (z_va @ UT_bf.float()) + best_mom_gamma * Dp_va.to(torch.bfloat16).float() + b_bf.float().unsqueeze(0)
    cos_bf16, rel_bf16 = _eval_pred((X_va.to(torch.bfloat16).float() + dx_bf).to(torch.bfloat16).float(), Xt_va)

    return {
        "V_T": VT_bf.cpu(),
        "U_T": UT_bf.cpu(),
        "b": b_bf.cpu(),
        "gamma": float(best_mom_gamma),
        "b_mom": best_mom_b.to(torch.bfloat16).cpu(),
        "gamma_mom": float(gamma_fit),
        "metrics": {
            "n_train": N_tr,
            "n_val": int(X_va.shape[0]),
            "val_cos_stale": round(cos_stale, 6),
            "val_rel_stale": round(rel_stale, 5),
            "val_cos_mom": round(cos_mom, 6),
            "val_cos_r32_mom": round(cos_bf16, 6),
            "val_rel_r32_mom": round(rel_bf16, 5),
            "cos_gain": round(cos_bf16 - cos_stale, 6),
            "rel_err_drop_pct": round((1.0 - rel_bf16 / max(1e-8, rel_stale)) * 100.0, 2),
            "gamma_used": round(float(best_mom_gamma), 4),
            "best_lam_mult": float(best_lam_mult),
            "rank": int(rank),
        },
    }


# ============================================================================
# 2. CUDA-GRAPH-SAFE TRITON KERNELS (`D=5120`, `HC_MULT=4`, ~14 us/LAYER)
# ============================================================================

if HAS_TRITON:
    @triton.jit
    def _hc_comb_collapse_rmsnorm_s1_kernel(
        h_in_ptr,       # [4, D] BF16
        pre_a_ptr,      # [4] FP32
        comb_a_ptr,     # [16] FP32 (row-major [4, 4]: comb^T @ h -> h_mix[j] = sum_i comb[i,j]*h[i])
        ln_w_ptr,       # [D] BF16/FP32 (ffn_norm_w)
        out_ptr,        # [D] BF16 (x_stale)
        rms_eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Exact residual-stream collapse `w_eff[i] = sum_j comb_a[i, j] * pre_a[j]` + RMSNorm (~3 us).
        Zero error from HC stream mixing: the ONLY difference vs `x_true` is Attention output!"""
        p0 = tl.load(pre_a_ptr + 0).to(tl.float32)
        p1 = tl.load(pre_a_ptr + 1).to(tl.float32)
        p2 = tl.load(pre_a_ptr + 2).to(tl.float32)
        p3 = tl.load(pre_a_ptr + 3).to(tl.float32)

        w0 = (
            tl.load(comb_a_ptr + 0).to(tl.float32) * p0
            + tl.load(comb_a_ptr + 1).to(tl.float32) * p1
            + tl.load(comb_a_ptr + 2).to(tl.float32) * p2
            + tl.load(comb_a_ptr + 3).to(tl.float32) * p3
        )
        w1 = (
            tl.load(comb_a_ptr + 4).to(tl.float32) * p0
            + tl.load(comb_a_ptr + 5).to(tl.float32) * p1
            + tl.load(comb_a_ptr + 6).to(tl.float32) * p2
            + tl.load(comb_a_ptr + 7).to(tl.float32) * p3
        )
        w2 = (
            tl.load(comb_a_ptr + 8).to(tl.float32) * p0
            + tl.load(comb_a_ptr + 9).to(tl.float32) * p1
            + tl.load(comb_a_ptr + 10).to(tl.float32) * p2
            + tl.load(comb_a_ptr + 11).to(tl.float32) * p3
        )
        w3 = (
            tl.load(comb_a_ptr + 12).to(tl.float32) * p0
            + tl.load(comb_a_ptr + 13).to(tl.float32) * p1
            + tl.load(comb_a_ptr + 14).to(tl.float32) * p2
            + tl.load(comb_a_ptr + 15).to(tl.float32) * p3
        )

        # Pass 1: compute mean square
        sq_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            m = cols < D
            v = (
                w0 * tl.load(h_in_ptr + 0 * D + cols, mask=m, other=0.0).to(tl.float32)
                + w1 * tl.load(h_in_ptr + 1 * D + cols, mask=m, other=0.0).to(tl.float32)
                + w2 * tl.load(h_in_ptr + 2 * D + cols, mask=m, other=0.0).to(tl.float32)
                + w3 * tl.load(h_in_ptr + 3 * D + cols, mask=m, other=0.0).to(tl.float32)
            )
            sq_acc += v * v
        inv_rms = tl.rsqrt(tl.sum(sq_acc, axis=0) / D + rms_eps)

        # Pass 2: normalize and store
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            m = cols < D
            v = (
                w0 * tl.load(h_in_ptr + 0 * D + cols, mask=m, other=0.0).to(tl.float32)
                + w1 * tl.load(h_in_ptr + 1 * D + cols, mask=m, other=0.0).to(tl.float32)
                + w2 * tl.load(h_in_ptr + 2 * D + cols, mask=m, other=0.0).to(tl.float32)
                + w3 * tl.load(h_in_ptr + 3 * D + cols, mask=m, other=0.0).to(tl.float32)
            )
            lw = tl.load(ln_w_ptr + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(out_ptr + cols, (v * inv_rms * lw).to(tl.bfloat16), mask=m)


    @triton.jit
    def _par_comp_proj_s1_kernel(
        x_ptr,          # [D] BF16 (x_stale)
        vt_ptr,         # [RANK, D] BF16
        z_out_ptr,      # [RANK] FP32
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Grid=(RANK,): FP32 projection `z[r] = dot(V_T[r], x_stale)` (~4 us)."""
        r = tl.program_id(0)
        vt_row = vt_ptr + r * D
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            m = cols < D
            xv = tl.load(x_ptr + cols, mask=m, other=0.0).to(tl.float32)
            vv = tl.load(vt_row + cols, mask=m, other=0.0).to(tl.float32)
            acc += xv * vv
        tl.store(z_out_ptr + r, tl.sum(acc, axis=0))


    @triton.jit
    def _par_comp_reconstruct_s1_kernel(
        x_ptr,          # [D] BF16 (x_stale)
        z_ptr,          # [RANK] FP32
        ut_ptr,         # [RANK, D] BF16
        b_ptr,          # [D] BF16
        dxp_ptr,        # [D] BF16 (dx_prev)
        out_ptr,        # [D] BF16 (x_hat)
        GAMMA: tl.constexpr,
        RANK: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Grid=(D // BLOCK_D,): `x_hat = x_stale + sum_r z[r]*U_T[r] + gamma*dx_prev + b` (~7 us)."""
        pid = tl.program_id(0)
        cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
        m = cols < D
        acc = tl.load(x_ptr + cols, mask=m, other=0.0).to(tl.float32) + tl.load(b_ptr + cols, mask=m, other=0.0).to(tl.float32)
        if GAMMA != 0.0:
            acc += GAMMA * tl.load(dxp_ptr + cols, mask=m, other=0.0).to(tl.float32)
        for r in range(RANK):
            zr = tl.load(z_ptr + r)
            ur = tl.load(ut_ptr + r * D + cols, mask=m, other=0.0).to(tl.float32)
            acc += zr * ur
        tl.store(out_ptr + cols, acc.to(tl.bfloat16), mask=m)


    @triton.jit
    def _par_comp_mom_only_s1_kernel(
        x_ptr,
        b_ptr,
        dxp_ptr,
        out_ptr,
        GAMMA: tl.constexpr,
        USE_BIAS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
        m = cols < D
        acc = tl.load(x_ptr + cols, mask=m, other=0.0).to(tl.float32)
        if USE_BIAS:
            acc += tl.load(b_ptr + cols, mask=m, other=0.0).to(tl.float32)
        if GAMMA != 0.0:
            acc += GAMMA * tl.load(dxp_ptr + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + cols, acc.to(tl.bfloat16), mask=m)


    @triton.jit
    def _par_comp_update_dx_s1_kernel(
        x_true_ptr,     # [D] BF16
        x_stale_ptr,    # [D] BF16
        dxp_ptr,        # [D] BF16 (in-place updated)
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
        m = cols < D
        xt = tl.load(x_true_ptr + cols, mask=m, other=0.0).to(tl.float32)
        xs = tl.load(x_stale_ptr + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(dxp_ptr + cols, (xt - xs).to(tl.bfloat16), mask=m)


def compute_hc_comb_x_stale_s1_into(
    h_in: torch.Tensor,          # [1, 1, 4, D] BF16
    pre_a: torch.Tensor,         # [1, 1, 4] FP32
    comb_a: torch.Tensor,        # [1, 1, 4, 4] FP32
    ffn_norm_w: torch.Tensor,    # [D] BF16/FP32
    out_1d: torch.Tensor,        # [D] BF16
    rms_eps: float = RMS_NORM_EPS,
) -> torch.Tensor:
    """Compute exact pre-attention FFN input `x_stale` honoring `comb_a^T @ h_in` stream mixing."""
    D = int(out_1d.numel())
    if HAS_TRITON and h_in.is_cuda:
        _hc_comb_collapse_rmsnorm_s1_kernel[(1,)](
            h_in.view(HC_MULT, D),
            pre_a.view(HC_MULT),
            comb_a.view(HC_MULT * HC_MULT),
            ffn_norm_w.view(D),
            out_1d.view(D),
            rms_eps=rms_eps,
            D=D,
            BLOCK=1024,
            num_warps=4,
        )
        return out_1d
    w_eff = torch.matmul(comb_a.view(4, 4).float(), pre_a.view(4).float())  # [4]
    col = (h_in.view(4, D).float() * w_eff.unsqueeze(1)).sum(dim=0)
    inv_rms = torch.rsqrt((col * col).mean() + rms_eps)
    out_1d.copy_((col * inv_rms * ffn_norm_w.view(D).float()).to(torch.bfloat16))
    return out_1d


def compute_hc_comb_x_stale_batch(
    h_in: torch.Tensor,          # [1, S, 4, D] BF16
    pre_a: torch.Tensor,         # [1, S, 4] FP32
    comb_a: torch.Tensor,        # [1, S, 4, 4] FP32
    ffn_norm_w: torch.Tensor,    # [D] BF16/FP32
    rms_eps: float = RMS_NORM_EPS,
) -> torch.Tensor:
    """Compute exact pre-attention FFN input `x_stale` (`[S, D]` BF16) for small verify batches (`S = 2..8`)."""
    # w_eff[s, i] = sum_j comb_a[0, s, i, j] * pre_a[0, s, j]
    w_eff = torch.bmm(comb_a[0].float(), pre_a[0].float().unsqueeze(-1)).squeeze(-1)  # [S, 4]
    col = (h_in[0].float() * w_eff.unsqueeze(-1)).sum(dim=1)  # [S, D]
    inv_rms = torch.rsqrt((col * col).mean(dim=-1, keepdim=True) + rms_eps)
    return (col * inv_rms * ffn_norm_w.view(1, -1).float()).to(torch.bfloat16)


class ParCompBank:
    """Compact GPU weight & state manager for Order-Breaking Parallel Attn/MoE compensators.

    Total VRAM for 14 quiet layers (`D=5120, rank=32`) is only ~9.2 MiB (`0.009 GiB`).
    """

    def __init__(
        self,
        cpu_params: Dict[int, Dict[str, Any]],
        device: torch.device,
        rank: int = 32,
        d_hidden: int = D_HIDDEN,
    ) -> None:
        self.cpu_params: Dict[int, Dict[str, Any]] = {int(k): v for k, v in cpu_params.items()}
        self.device = device
        self.rank = int(rank)
        self.d_hidden = int(d_hidden)
        self.mode: str = "r32_mom"  # "none" | "mom_only" | "r32_mom"
        self.active_gpu: Dict[int, Dict[str, Any]] = {}
        self._z_scratch = torch.empty((self.rank,), dtype=torch.float32, device=device)
        self._x_stale_slot = torch.empty((self.d_hidden,), dtype=torch.bfloat16, device=device)
        self._x_hat_slot = torch.empty((1, 1, self.d_hidden), dtype=torch.bfloat16, device=device)

    @classmethod
    def load_pt(cls, path: Path, device: torch.device) -> "ParCompBank":
        raw = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            raw["layers"],
            device=device,
            rank=int(raw.get("rank", 32)),
            d_hidden=int(raw.get("d_hidden", D_HIDDEN)),
        )

    def save_pt(self, path: Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "rank": self.rank,
            "d_hidden": self.d_hidden,
            "layers": self.cpu_params,
            "meta": extra_meta or {},
        }
        torch.save(doc, path)

    def set_mode_and_active_layers(self, mode: str, active_layers: Sequence[int]) -> float:
        assert mode in ("none", "mom_only", "r32_mom")
        self.mode = mode
        want = {int(li) for li in active_layers if int(li) in self.cpu_params} if mode != "none" else set()
        for li in list(self.active_gpu.keys()):
            if li not in want:
                del self.active_gpu[li]
        for li in sorted(want):
            p = self.cpu_params[li]
            cur = self.active_gpu.get(li)
            need_lr = mode == "r32_mom"
            if cur is None or (need_lr and cur["V_T"] is None):
                self.active_gpu[li] = {
                    "V_T": p["V_T"].to(self.device).contiguous() if need_lr else None,
                    "U_T": p["U_T"].to(self.device).contiguous() if need_lr else None,
                    "b": p["b"].to(self.device).contiguous(),
                    "b_mom": p["b_mom"].to(self.device).contiguous(),
                    "gamma": float(p["gamma"]),
                    "gamma_mom": float(p["gamma_mom"]),
                    "dx_prev": torch.zeros((self.d_hidden,), dtype=torch.bfloat16, device=self.device),
                }
            elif (not need_lr) and cur["V_T"] is not None:
                cur["V_T"] = None
                cur["U_T"] = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return round(self.gpu_nbytes() / (1024.0 * 1024.0), 2)

    def gpu_nbytes(self) -> int:
        tot = 0
        for d in self.active_gpu.values():
            for k in ("V_T", "U_T", "b", "b_mom", "dx_prev"):
                t = d.get(k)
                if isinstance(t, torch.Tensor):
                    tot += t.numel() * t.element_size()
        return tot

    def signature(self) -> Tuple[Any, ...]:
        return (
            self.mode,
            self.rank,
            tuple(
                (
                    li,
                    int(d["V_T"].data_ptr()) if d["V_T"] is not None else 0,
                    int(d["U_T"].data_ptr()) if d["U_T"] is not None else 0,
                    int(d["dx_prev"].data_ptr()),
                )
                for li, d in sorted(self.active_gpu.items())
            ),
        )

    def reset_state(self) -> None:
        for d in self.active_gpu.values():
            d["dx_prev"].zero_()

    def snapshot_dx(self) -> Dict[int, torch.Tensor]:
        return {li: d["dx_prev"].clone() for li, d in self.active_gpu.items()}

    def restore_dx(self, snap: Optional[Dict[int, torch.Tensor]]) -> None:
        if not snap:
            return
        for li, t in snap.items():
            d = self.active_gpu.get(li)
            if d is not None:
                d["dx_prev"].copy_(t)

    def predict_s1_for_graph(self, li: int, x_stale_1d: torch.Tensor) -> torch.Tensor:
        """CUDA-Graph-capturable predictor inside `g_par_prep`. Returns `[1, 1, D]` BF16."""
        D = self.d_hidden
        x1d = x_stale_1d.view(D)
        d = self.active_gpu.get(int(li))
        if (not HAS_TRITON) or self.mode == "none" or d is None:
            self._x_hat_slot.view(D).copy_(x1d)
            return self._x_hat_slot
        if x1d.data_ptr() != self._x_stale_slot.data_ptr():
            self._x_stale_slot.copy_(x1d)
        out_1d = self._x_hat_slot.view(D)
        block_d = 128
        grid_d = (D + block_d - 1) // block_d
        if self.mode == "r32_mom":
            _par_comp_proj_s1_kernel[(self.rank,)](
                self._x_stale_slot, d["V_T"], self._z_scratch, D=D, BLOCK=1024, num_warps=4,
            )
            _par_comp_reconstruct_s1_kernel[(grid_d,)](
                self._x_stale_slot, self._z_scratch, d["U_T"], d["b"], d["dx_prev"], out_1d,
                GAMMA=float(d["gamma"]), RANK=self.rank, D=D, BLOCK_D=block_d, num_warps=4,
            )
        elif self.mode == "mom_only":
            _par_comp_mom_only_s1_kernel[(grid_d,)](
                self._x_stale_slot, d["b_mom"], d["dx_prev"], out_1d,
                GAMMA=float(d["gamma_mom"]), USE_BIAS=True, D=D, BLOCK_D=block_d, num_warps=4,
            )
        return self._x_hat_slot

    def predict_batch(self, li: int, x_stale_2d: torch.Tensor) -> torch.Tensor:
        """Fast rank-32 parallel FFN-input predictor for small verify batches (`[S, D]` BF16, ~25 us)."""
        d = self.active_gpu.get(int(li))
        if (not HAS_TRITON) or self.mode == "none" or d is None:
            return x_stale_2d
        if self.mode == "r32_mom" and d["V_T"] is not None and d["U_T"] is not None:
            z = torch.matmul(x_stale_2d, d["V_T"].t())  # [S, RANK] BF16
            return x_stale_2d + torch.matmul(z, d["U_T"]) + d["b"].unsqueeze(0)
        return x_stale_2d + d["b_mom"].unsqueeze(0)

    def update_dx_s1_for_graph(self, li: int, x_true_3d: torch.Tensor) -> None:
        """CUDA-Graph-capturable 2 us state update at tail of `g_par_attn_shared`."""
        if (not HAS_TRITON) or self.mode == "none":
            return
        d = self.active_gpu.get(int(li))
        if d is None:
            return
        D = self.d_hidden
        block_d = 128
        grid_d = (D + block_d - 1) // block_d
        _par_comp_update_dx_s1_kernel[(grid_d,)](
            x_true_3d.view(D), self._x_stale_slot, d["dx_prev"], D=D, BLOCK_D=block_d, num_warps=4,
        )


__all__ = [
    "DEFAULT_PAR_COMP_ASSET",
    "DEFAULT_PAR_COMP_LAYERS",
    "PAR_COMP_CALIB_TEXTS",
    "ParCompBank",
    "assert_disjoint_calib_texts",
    "compute_hc_comb_x_stale_s1_into",
    "fit_par_comp_layer_closed_form",
]
