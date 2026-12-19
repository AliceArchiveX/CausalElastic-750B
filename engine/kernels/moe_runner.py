"""Hybrid GPU/CPU Sparse MoE Runner & Staged CUDA-Graph Orchestrator for DeepSeek-V4.1-Flash.

Strictly read-only on official dual-drive checkpoints (zero bytes modified, zero mmap commit):
  - Full 40-layer backbone (L0..L39, 384 routed MXFP4 experts/layer = 15,360 total, 0 hash layers)
  - Pipelined 4-stream Hyper-Connections (20-iter Sinkhorn, comb^T @ residual, RMSNorm eps=1e-20)
  - Shared-KV 4-bank Native FP4 Compressor (L2/L8/L14 r=2, L20 r=1) & 8-layer 2-level Indexer
  - Async Windows IOCP Engram NVMe Runtime (L1 & L14 overlapped behind L0/L1..L13 compute)
  - 10-Stage Chained CUDA-Graph + C++ VNNI/FP32 S=1 Orchestrator (honoring elastic routing,
    async NVMe lookahead prefetch + hit promotion, pure zero-ablation, and 40-layer routing trace)
  - Exact 40-layer chunked prefill (`prefill_chunked` / `forward_step`) with pure zero-ablation
"""

from __future__ import annotations

import ctypes
import gc
import inspect
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

from engine.disk_slab_cache import (
    MANIFEST_VERSION,
    DiskBackedSlabCache,
    ZeroTranscodeDiskStore,
    compute_slab_slot_budget,
)
from engine.engram_runtime import (
    ENGRAM_LAYER_TO_SLOT,
    V41EngramModule,
)
from engine.kernels.attn_ops import (
    compute_v41_rope_tables,
    make_identity_pre_mix,
    triton_hc_collapse_v41,
    triton_hc_pre_and_norm_v41,
    triton_hc_pre_and_norm_v41_s1,
    triton_rmsnorm,
    triton_router_v41_linear_topk6_batch,
    triton_router_v41_linear_topk6_s1,
    triton_router_v41_topk6_s1,
)
from engine.kernels.formats import (
    ATTN_SCHEME_MAPS,
    COMPRESS_RATIOS_40,
    CORE_FP8_LAYERS,
    CRITICAL_SPINE_LAYERS,
    D_HIDDEN,
    D_INTER,
    DEFAULT_FP8_CFGS,
    DEFAULT_INT4_CFGS,
    EDGE_Q3_LAYERS,
    ENGRAM_LAYERS,
    FMT_BYTES,
    FMT_MXFP4,
    FMT_MXFP4_EXACT_T,
    FMT_MXFP4_RAW,
    FMT_Q2_G64,
    FMT_Q3_G64,
    HC_EPS,
    HC_MULT,
    HC_SINKHORN_ITERS,
    HEAD_DIM,
    INDEX_SOURCE_LAYERS,
    KV_SOURCE_LAYERS,
    LAYER_INDEX_SOURCE,
    LAYER_KV_SOURCE,
    N_HEADS,
    NUM_EXPERTS,
    NUM_LAYERS,
    O_GROUPS,
    O_LORA_RANK,
    Q_LORA_RANK,
    QK_ROPE_DIM,
    RMS_NORM_EPS,
    ROUTED_SCALING_FACTOR,
    SEG_NORMAL,
    SEG_PARALLEL,
    SLIDING_WINDOW,
    SWIGLU_LIMIT,
    TOP_K_OFFICIAL,
    V41_ALLOWED_QUANT_SCHEMES,
    VOCAB_SIZE,
    SparseScheduleV7,
    V12Profile,
    V14ChainedSegment,
    V14NativeProfiler,
    make_default_v41_profile,
    resolve_gradient_hardware_plan,
)
from engine.kernels.fused_attn import (
    FastFusedQaKvFP8V13,
    launch_write_flag_s1,
    launch_zc_store_x_idx_sc_s1,
    triton_apply_interleaved_rope,
    triton_fp8_act_quant_dequant_1x32,
    triton_fused_qa_kv_norm_rope_v41_s1,
    triton_fused_qb_rope_v41_s1,
    triton_hc_writeback_sum2_zerocopy_s1,
)
from engine.kernels.gpu_diet import (
    OutlierRowMixedLmHeadV15,
    triton_fused_wb_and_hc_pre_norm_v41_s1,
)
from engine.kernels.gpu_hot_hubs import (
    GpuHotHubBank,
    compute_gpu_hot_hub_budget,
)
from engine.kernels.prefill_streamer import GpuPrefillMoeStreamerV41
from engine.kernels.par_comp import (
    DEFAULT_PAR_COMP_LAYERS,
    ParCompBank,
    compute_hc_comb_x_stale_s1_into,
)
from engine.kernels.streaming_prefill import run_streaming_prefill_exact
from engine.kernels.linear_shared import (
    FastFP8LinearV8,
    FastINT4G128LinearV8,
    GpuSharedExpertV8,
    triton_hc_writeback,
    triton_hc_writeback_sum2,
)
from engine.kernels.paged_kv import (
    ROPE_BETA_FAST,
    ROPE_BETA_SLOW,
    ROPE_FACTOR,
    ROPE_ORIG_SEQ_LEN,
    ROPE_THETA_COMP,
    ROPE_THETA_SW,
    SOFTMAX_SCALE_V41,
    V41SharedKVCache,
    fp8_act_quant_dequant_1x32,
    run_compressor_step,
    run_indexer_step,
    run_sparse_attn_v41,
    triton_sparse_attn_v41_s1_into,
)
from engine.kernels.shard_io import (
    BatchedDynamicAlphaKController,
    CPUShadowEmbedding,
    CausalQuantV14ExpertCache,
    DualDriveShardIndex,
)
from engine.native_bridge import (
    ElasticNativeCpuEngine,
    MappedHostBuffer,
    get_elastic_cpu_engine,
)

# 10 contiguous C++ Graph-Orchestrated Stages spanning all 40 layers (L0..L39).
# Dynamic boundaries sit strictly at Engram (L1, L14) and Indexer/Compressor (L2,8,14,20,24,28,32,36).
V41_STAGE_RANGES: Tuple[Tuple[int, int], ...] = (
    (0, 0),    # Stage 0: L0 (Engram L1/L14 NVMe IOCP prefetches behind L0)
    (1, 1),    # Stage 1: L1 (post-Engram slot 0)
    (2, 7),    # Stage 2: L2..L7   (6 layers in one C++ orchestration call)
    (8, 13),   # Stage 3: L8..L13  (6 layers in one C++ orchestration call)
    (14, 19),  # Stage 4: L14..L19 (post-Engram slot 1; 6 layers in one C++ call)
    (20, 23),  # Stage 5: L20..L23 (4 layers in one C++ orchestration call)
    (24, 27),  # Stage 6: L24..L27 (4 layers in one C++ orchestration call)
    (28, 31),  # Stage 7: L28..L31 (4 layers in one C++ orchestration call)
    (32, 35),  # Stage 8: L32..L35 (4 layers in one C++ orchestration call)
    (36, 39),  # Stage 9: L36..L39 + g_tail (HC collapse + RMSNorm + LM Head + argmax)
)
_DYNAMIC_INDEX_LAYERS = frozenset(INDEX_SOURCE_LAYERS)
_KV_SOURCE_SET = frozenset(KV_SOURCE_LAYERS)
_ENGRAM_LAYER_SET = frozenset(ENGRAM_LAYERS)
_CPP_MAX_BATCH_S: int = 256


# ============================================================================
# 1. ZERO-ALLOC S=1 TRITON HELPERS (ROUTER BF16->FP32 GEMV & 4x ROPE GATHER)
# ============================================================================

if HAS_TRITON:
    @triton.jit
    def _bf16_gate_gemv_s1_kernel(
        x_ptr,      # [5120] BF16
        w_ptr,      # [384, 5120] BF16
        out_ptr,    # [384] FP32
        N,
        K: tl.constexpr,
        N_K128: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-alloc S=1 router GEMV promoting BF16 input & gate weight directly to FP32."""
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_k = tl.arange(0, 128)
        for gk in range(0, N_K128):
            k0 = gk * 128
            xv = tl.load(x_ptr + k0 + offs_k).to(tl.float32)
            wt = tl.load(
                w_ptr + offs_n[:, None] * K + (k0 + offs_k[None, :]),
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(wt * xv[None, :], axis=1)
        tl.store(out_ptr + offs_n, acc, mask=mask_n)

    @triton.jit
    def _gather_rope_4x_s1_kernel(
        cos_local_ptr,  # [max_seq, 32] FP32
        sin_local_ptr,  # [max_seq, 32] FP32
        cos_yarn_ptr,   # [max_seq, 32] FP32
        sin_yarn_ptr,   # [max_seq, 32] FP32
        meta_ptr,       # [4] int32 (`meta[0] = past_seen`)
        out_4x_ptr,     # [4, 32] FP32
        HALF_R: tl.constexpr,
    ):
        pos = tl.load(meta_ptr + 0)
        p = tl.arange(0, HALF_R)
        base = pos * HALF_R + p
        tl.store(out_4x_ptr + 0 * HALF_R + p, tl.load(cos_local_ptr + base))
        tl.store(out_4x_ptr + 1 * HALF_R + p, tl.load(sin_local_ptr + base))
        tl.store(out_4x_ptr + 2 * HALF_R + p, tl.load(cos_yarn_ptr + base))
        tl.store(out_4x_ptr + 3 * HALF_R + p, tl.load(sin_yarn_ptr + base))


def run_bf16_gate_gemv_s1(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
    out_f32: torch.Tensor,
) -> torch.Tensor:
    """Compute exact FP32 router logits `[384]` from BF16 `x [5120]` and `w [384, 5120]` with 0 temp VRAM."""
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    if HAS_TRITON and x_bf16.is_cuda and (K % 128 == 0):
        bn = 16
        _bf16_gate_gemv_s1_kernel[(triton.cdiv(N, bn),)](
            x_bf16.contiguous().view(K),
            w_bf16.contiguous(),
            out_f32.view(N),
            N,
            K=K,
            N_K128=K // 128,
            BLOCK_N=bn,
            num_warps=4,
        )
        return out_f32
    res = F.linear(x_bf16.reshape(1, K).float(), w_bf16.float())
    out_f32.view(1, N).copy_(res)
    return out_f32


def _normalize_ablate_map(ablate_map: Optional[Any]) -> Dict[int, Set[int]]:
    """Normalize either `{layer_idx: iterable_of_eids}` or `iterable_of_(layer_idx, eid)` pairs."""
    if not ablate_map:
        return {}
    out: Dict[int, Set[int]] = {}
    if isinstance(ablate_map, dict):
        for li, eids in ablate_map.items():
            li_i = int(li)
            if 0 <= li_i < NUM_LAYERS and eids:
                s = out.setdefault(li_i, set())
                for e in eids:
                    ei = int(e)
                    if 0 <= ei < NUM_EXPERTS:
                        s.add(ei)
    else:
        for pair in ablate_map:
            li_i, ei = int(pair[0]), int(pair[1])
            if 0 <= li_i < NUM_LAYERS and 0 <= ei < NUM_EXPERTS:
                out.setdefault(li_i, set()).add(ei)
    return {k: v for k, v in out.items() if v}


def _merge_ablation_maps(
    base_pairs: Tuple[Tuple[int, int], ...],
    extra_ablate_map: Optional[Any],
) -> Dict[int, Set[int]]:
    """Merge persistent runner ablation pairs with an optional per-call `ablate_map`."""
    merged = _normalize_ablate_map(extra_ablate_map)
    for li, ei in base_pairs:
        if 0 <= li < NUM_LAYERS and 0 <= ei < NUM_EXPERTS:
            merged.setdefault(li, set()).add(ei)
    return merged


def _select_round_robin_hubs(
    hubs_by_layer: Union[Dict[int, Sequence[int]], Sequence[Tuple[int, int]]],
    max_slots: int,
    num_layers: int = NUM_LAYERS,
    num_experts: int = NUM_EXPERTS,
) -> Dict[int, List[int]]:
    """Select up to `max_slots` Universal Hub experts distributed evenly across all layers by rank.

    Within each rank round (rank 0, rank 1, ...), edge layers (`EDGE_Q3_LAYERS`) are prioritized
    first followed by remaining layers in ascending order so tighter VRAM budgets still cover
    all 40 layers before assigning extra slots per layer.
    """
    cap = max(0, int(max_slots))
    if cap == 0:
        return {}

    ranked: Dict[int, List[int]] = {li: [] for li in range(num_layers)}
    seen_per_l: List[Set[int]] = [set() for _ in range(num_layers)]
    if isinstance(hubs_by_layer, dict):
        for li_raw, eids in hubs_by_layer.items():
            li_i = int(li_raw)
            if not (0 <= li_i < num_layers) or not eids:
                continue
            for ei_raw in eids:
                ei_i = int(ei_raw)
                if 0 <= ei_i < num_experts and ei_i not in seen_per_l[li_i]:
                    seen_per_l[li_i].add(ei_i)
                    ranked[li_i].append(ei_i)
    else:
        for pair in hubs_by_layer:
            if len(pair) < 2:
                continue
            li_i, ei_i = int(pair[0]), int(pair[1])
            if 0 <= li_i < num_layers and 0 <= ei_i < num_experts and ei_i not in seen_per_l[li_i]:
                seen_per_l[li_i].add(ei_i)
                ranked[li_i].append(ei_i)

    edge_order = [li for li in EDGE_Q3_LAYERS if 0 <= li < num_layers]
    edge_set = set(edge_order)
    layer_order = edge_order + [li for li in range(num_layers) if li not in edge_set]

    selected: Dict[int, List[int]] = {}
    picked = 0
    max_depth = max((len(v) for v in ranked.values()), default=0)
    for rank in range(max_depth):
        if picked >= cap:
            break
        for li in layer_order:
            if picked >= cap:
                break
            cands = ranked[li]
            if rank < len(cands):
                selected.setdefault(li, []).append(cands[rank])
                picked += 1
    return selected


def _emit_progress_safe(
    cb: Optional[Callable[..., Any]],
    payload: Dict[str, Any],
    done_tokens: int,
    total_tokens: int,
    wall_sec: float,
) -> None:
    """Invoke progress callbacks accepting either `(event_dict,)`, `(done, total)`, or `(done, total, elapsed)`."""
    if cb is None:
        return
    try:
        sig = inspect.signature(cb)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        n_pos = len(pos_params)
    except (TypeError, ValueError):
        n_pos = 1
        has_varargs = False

    if n_pos == 1 and not has_varargs:
        cb(payload)
    elif n_pos == 2 and not has_varargs:
        cb(done_tokens, total_tokens)
    elif n_pos >= 3:
        cb(done_tokens, total_tokens, wall_sec)
    else:
        cb(payload)


def _compute_rope_tables_chunked(
    max_seq_len: int,
    device: torch.device,
    rope_dim: int = QK_ROPE_DIM,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact V4.1 `(cos_local, sin_local, cos_yarn, sin_yarn)` FP32 `[max_seq_len, 32]` with bounded peak VRAM."""
    seq = int(max_seq_len)
    if seq <= 131072:
        tables = compute_v41_rope_tables(seq, device=device, rope_dim=rope_dim)
        return tables["local"][0], tables["local"][1], tables["yarn"][0], tables["yarn"][1]

    half_r = int(rope_dim) // 2
    freqs_local = 1.0 / (ROPE_THETA_SW ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / float(rope_dim)))
    freqs_yarn = 1.0 / (ROPE_THETA_COMP ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / float(rope_dim)))

    def _corrected_dim(rotations: float) -> float:
        return rope_dim * math.log(ROPE_ORIG_SEQ_LEN / (rotations * 2.0 * math.pi)) / (2.0 * math.log(ROPE_THETA_COMP))

    low = max(math.floor(_corrected_dim(float(ROPE_BETA_FAST))), 0)
    high = min(math.ceil(_corrected_dim(float(ROPE_BETA_SLOW))), rope_dim - 1)
    ramp = ((torch.arange(half_r, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
    smooth = 1.0 - ramp
    freqs_yarn = freqs_yarn / float(ROPE_FACTOR) * (1.0 - smooth) + freqs_yarn * smooth

    cos_l = torch.empty((seq, half_r), dtype=torch.float32, device=device)
    sin_l = torch.empty((seq, half_r), dtype=torch.float32, device=device)
    cos_y = torch.empty((seq, half_r), dtype=torch.float32, device=device)
    sin_y = torch.empty((seq, half_r), dtype=torch.float32, device=device)

    chunk = 131072
    for p0 in range(0, seq, chunk):
        p1 = min(seq, p0 + chunk)
        pos = torch.arange(p0, p1, dtype=torch.float32, device=device)
        ang_l = torch.outer(pos, freqs_local)
        cos_l[p0:p1].copy_(torch.cos(ang_l))
        sin_l[p0:p1].copy_(torch.sin(ang_l))
        del ang_l
        ang_y = torch.outer(pos, freqs_yarn)
        cos_y[p0:p1].copy_(torch.cos(ang_y))
        sin_y[p0:p1].copy_(torch.sin(ang_y))
        del ang_y, pos

    return cos_l.contiguous(), sin_l.contiguous(), cos_y.contiguous(), sin_y.contiguous()


# ============================================================================
# 2. LIGHTWEIGHT V4.1 BACKBONE LAYER & GATE CONTAINERS (ZERO HF OVERHEAD)
# ============================================================================

@dataclass
class PrefillBreakdownV41:
    enabled: bool = False
    n_chunks: int = 0
    n_tokens: int = 0
    engram_sec: float = 0.0
    attn_sec: float = 0.0
    shared_sec: float = 0.0
    cpu_moe_sec: float = 0.0
    disk_fetch_sec: float = 0.0
    other_sec: float = 0.0
    total_sec: float = 0.0

    def reset(self) -> None:
        self.n_chunks = 0
        self.n_tokens = 0
        self.engram_sec = 0.0
        self.attn_sec = 0.0
        self.shared_sec = 0.0
        self.cpu_moe_sec = 0.0
        self.disk_fetch_sec = 0.0
        self.other_sec = 0.0
        self.total_sec = 0.0


class V41GateModule(nn.Module):
    """Official DeepSeek-V4.1-Flash MoE router parameters compatible with `BatchedDynamicAlphaKController`
    and `ElasticNativeCpuEngine.upload_lookahead_gates_from_runner`."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        bias_vl: Optional[torch.Tensor] = None,
        gate_temp: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = int(weight.shape[1])
        self.hidden_dim = self.dim
        self.num_experts = int(weight.shape[0])
        self.gate_temp = float(gate_temp)
        self.routed_scaling_factor = ROUTED_SCALING_FACTOR
        self.register_buffer("weight", weight.contiguous(), persistent=False)
        self.register_buffer("bias", bias.contiguous(), persistent=False)
        if bias_vl is not None:
            self.register_buffer("bias_vl", bias_vl.contiguous(), persistent=False)
        else:
            self.bias_vl: Optional[torch.Tensor] = None

    @property
    def e_score_correction_bias(self) -> torch.Tensor:
        return self.bias

    @property
    def nbytes(self) -> int:
        tot = self.weight.numel() * self.weight.element_size() + self.bias.numel() * self.bias.element_size()
        if self.bias_vl is not None:
            tot += self.bias_vl.numel() * self.bias_vl.element_size()
        return tot


class _V41MoEContainer:
    """Thin namespace exposing `.gate` and `.shared_experts` for cross-module bridge discovery."""

    __slots__ = ("gate", "shared_experts")

    def __init__(self, gate: V41GateModule, shared_experts: GpuSharedExpertV8) -> None:
        self.gate = gate
        self.shared_experts = shared_experts


class V41LayerModule:
    """Self-contained GPU backbone layer for DeepSeek-V4.1-Flash (`L0..L39`)."""

    __slots__ = (
        "layer_id",
        "compress_ratio",
        "is_kv_source",
        "is_index_source",
        "uses_yarn_rope",
        "attn_norm_w",
        "ffn_norm_w",
        "q_norm_w",
        "kv_norm_w",
        "attn_sink",
        "hc_attn_fn",
        "hc_attn_base",
        "hc_attn_scale",
        "hc_ffn_fn",
        "hc_ffn_base",
        "hc_ffn_scale",
        "fused_qakv",
        "wq_b",
        "wo_a",
        "wo_b",
        "comp_wkv",
        "comp_wgate",
        "comp_norm",
        "idx_wq_b",
        "idx_weights_proj",
        "idx_wk",
        "idx_k_norm",
        "shared_expert",
        "gate",
        "ffn",
        "mlp",
    )

    def __init__(
        self,
        layer_id: int,
        attn_norm_w: torch.Tensor,
        ffn_norm_w: torch.Tensor,
        q_norm_w: torch.Tensor,
        kv_norm_w: torch.Tensor,
        attn_sink: torch.Tensor,
        hc_attn_fn: torch.Tensor,
        hc_attn_base: torch.Tensor,
        hc_attn_scale: torch.Tensor,
        hc_ffn_fn: torch.Tensor,
        hc_ffn_base: torch.Tensor,
        hc_ffn_scale: torch.Tensor,
        fused_qakv: FastFusedQaKvFP8V13,
        wq_b: Union[FastFP8LinearV8, FastINT4G128LinearV8],
        wo_a: Union[FastFP8LinearV8, FastINT4G128LinearV8],
        wo_b: Union[FastFP8LinearV8, FastINT4G128LinearV8],
        shared_expert: GpuSharedExpertV8,
        gate: V41GateModule,
        comp_wkv: Optional[torch.Tensor] = None,
        comp_wgate: Optional[torch.Tensor] = None,
        comp_norm: Optional[torch.Tensor] = None,
        idx_wq_b: Optional[FastFP8LinearV8] = None,
        idx_weights_proj: Optional[torch.Tensor] = None,
        idx_wk: Optional[torch.Tensor] = None,
        idx_k_norm: Optional[torch.Tensor] = None,
    ) -> None:
        self.layer_id: int = int(layer_id)
        self.compress_ratio: int = int(COMPRESS_RATIOS_40[self.layer_id])
        self.is_kv_source: bool = self.layer_id in _KV_SOURCE_SET
        self.is_index_source: bool = self.layer_id in _DYNAMIC_INDEX_LAYERS
        self.uses_yarn_rope: bool = self.compress_ratio > 0

        self.attn_norm_w = attn_norm_w
        self.ffn_norm_w = ffn_norm_w
        self.q_norm_w = q_norm_w
        self.kv_norm_w = kv_norm_w
        self.attn_sink = attn_sink

        self.hc_attn_fn = hc_attn_fn
        self.hc_attn_base = hc_attn_base
        self.hc_attn_scale = hc_attn_scale
        self.hc_ffn_fn = hc_ffn_fn
        self.hc_ffn_base = hc_ffn_base
        self.hc_ffn_scale = hc_ffn_scale

        self.fused_qakv = fused_qakv
        self.wq_b = wq_b
        self.wo_a = wo_a
        self.wo_b = wo_b

        self.comp_wkv = comp_wkv
        self.comp_wgate = comp_wgate
        self.comp_norm = comp_norm

        self.idx_wq_b = idx_wq_b
        self.idx_weights_proj = idx_weights_proj
        self.idx_wk = idx_wk
        self.idx_k_norm = idx_k_norm

        self.shared_expert = shared_expert
        self.gate = gate
        self.ffn = _V41MoEContainer(gate, shared_expert)
        self.mlp = self.ffn

    def gpu_nbytes(self) -> int:
        tot = (
            self.fused_qakv.nbytes
            + self.wq_b.nbytes
            + self.wo_a.nbytes
            + self.wo_b.nbytes
            + self.shared_expert.nbytes
            + self.gate.nbytes
        )
        if self.idx_wq_b is not None:
            tot += self.idx_wq_b.nbytes
        for t in (
            self.attn_norm_w,
            self.ffn_norm_w,
            self.q_norm_w,
            self.kv_norm_w,
            self.attn_sink,
            self.hc_attn_fn,
            self.hc_attn_base,
            self.hc_attn_scale,
            self.hc_ffn_fn,
            self.hc_ffn_base,
            self.hc_ffn_scale,
            self.comp_wkv,
            self.comp_wgate,
            self.comp_norm,
            self.idx_weights_proj,
            self.idx_wk,
            self.idx_k_norm,
        ):
            if isinstance(t, torch.Tensor) and t.is_cuda:
                tot += t.numel() * t.element_size()
        return tot


# ============================================================================
# 3. HYBRID GPU/CPU ELASTIC V4.1 MOE RUNNER + 10-STAGE CUDA-GRAPH ORCHESTRATOR
# ============================================================================

class ElasticV41MoERunner:
    """Standalone GPU/CPU Hybrid Sparse MoE Runner for DeepSeek-V4.1-Flash (40L x 384E)."""

    def __init__(
        self,
        model_dir: Path,
        engram_dir: Optional[Path],
        cache_dir: Optional[Path],
        shard_idx: DualDriveShardIndex,
        cpu_engine: ElasticNativeCpuEngine,
        expert_cache: CausalQuantV14ExpertCache,
        embed: CPUShadowEmbedding,
        engram: V41EngramModule,
        kv_cache: V41SharedKVCache,
        layers: List[V41LayerModule],
        final_norm_w: torch.Tensor,
        lm_head_mode: str,
        lm_head_mixed: Optional[OutlierRowMixedLmHeadV15],
        lm_head_bf16_cpu: Optional[torch.Tensor],
        gpu: torch.device,
        diet_preset: str = "diet_balanced",
        use_cuda_graphs: bool = True,
        use_fused_wb_hc_s1: bool = True,
        sparse_preset: str = "sparse_balanced",
        spin_timeout_us: int = 4000,
        tok: Any = None,
        eos_token_id: int = 1,
        gpu_hot_hub_vram_gb: float = -1.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.engram_dir = Path(engram_dir) if engram_dir is not None else None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.shard_idx = shard_idx
        self.cpu_engine = cpu_engine
        self.expert_cache = expert_cache
        self.embed = embed
        self.engram = engram
        self.kv_cache = kv_cache
        self.layers = layers
        self.inners = layers  # Alias for native_bridge.upload_lookahead_gates_from_runner
        self.gpu_shared_experts: List[GpuSharedExpertV8] = [ly.shared_expert for ly in layers]
        self.final_norm_w = final_norm_w
        self.lm_head_mode = str(lm_head_mode)
        self.lm_head_mixed = lm_head_mixed
        self.lm_head_bf16_cpu = lm_head_bf16_cpu
        self.gpu = torch.device(gpu)
        self.diet_preset = str(diet_preset)
        self.use_cuda_graphs = bool(use_cuda_graphs and self.gpu.type == "cuda")
        self.use_fused_wb_hc_s1 = bool(use_fused_wb_hc_s1)
        self.spin_timeout_us = int(spin_timeout_us)
        self.tok = tok
        self.eos_token_id = int(eos_token_id)

        self.num_layers: int = NUM_LAYERS
        self.num_experts: int = NUM_EXPERTS
        self.hidden_size: int = D_HIDDEN
        self.inter_size: int = D_INTER
        self.vocab_size: int = VOCAB_SIZE
        self.sliding_window: int = SLIDING_WINDOW
        self.kv_seq_cap: int = int(kv_cache.seq_cap)

        # Zero-sync orchestration knobs (matched to elastic_moe_v41.cpp)
        self.sync_mode: int = 0          # zero-copy UVA flag spin (-4 ms/tok vs event query)
        self.h2d_mode: int = 2           # zero-copy UVA PCIe read in triton_hc_writeback_sum2_zerocopy_s1
        self.layer_beta_overrides: Dict[int, Tuple[float, float]] = {}

        # Controllers, profiles, and profilers
        self.router_ctrl = BatchedDynamicAlphaKController(
            gpu=self.gpu, max_slots=8, num_experts=NUM_EXPERTS, num_layers=NUM_LAYERS,
            routed_scaling_factor=ROUTED_SCALING_FACTOR,
        )
        self.sparse_sched = SparseScheduleV7(preset=sparse_preset, num_layers=NUM_LAYERS)
        # Default to exact official Top-6 so parity tests pass immediately without extra setup
        self.profile: V12Profile = make_default_v41_profile(k_moe=TOP_K_OFFICIAL)
        self.profile.sparse_preset = sparse_preset
        if self.lm_head_mixed is None:
            self.profile.lm_head_in_tail = False
        self.prof = V14NativeProfiler()
        self.v15_prof = self.prof
        self.prefill_prof = PrefillBreakdownV41(enabled=False)
        self.layer_tap_fn: Optional[Callable[[int, torch.Tensor], None]] = None
        # Optional in-memory 4-stream residual steering hooks for live interpretability (None = 0 overhead).
        self._surgery_steer: Optional[Dict[int, torch.Tensor]] = None
        self._surgery_steer_all_tokens: bool = False
        self._closed: bool = False

        # Exact V4.1 Interleaved RoPE Tables: "local" (theta=10000) and "yarn" (theta=160000, orig=65536, factor=16)
        # Cap initial table at 65,536 (32 MiB VRAM vs 512 MiB at 1M!); auto-expands lazily on demand up to 1,048,576!
        self.max_pos_cache: int = min(65536, max(4096, int(self.kv_cache.seq_cap)))
        cos_l, sin_l, cos_y, sin_y = _compute_rope_tables_chunked(self.max_pos_cache, self.gpu, QK_ROPE_DIM)
        self.rope_cos: Dict[str, torch.Tensor] = {"local": cos_l, "yarn": cos_y}
        self.rope_sin: Dict[str, torch.Tensor] = {"local": sin_l, "yarn": sin_y}

        # Pinned CPU embedding staging (zero round-trip for S=1 decode)
        pin_cpu = self.gpu.type == "cuda"
        self._emb_w_cpu: torch.Tensor = self.embed.weight
        self._emb_cpu_pin = torch.empty((D_HIDDEN,), dtype=torch.bfloat16, pin_memory=pin_cpu)
        self._s1_emb_gpu = torch.zeros((1, 1, 1, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)

        # Pinned KV meta staging (`[past_seen, slide_len, c_r2, c_r1, token_seq]`)
        self._meta_host_pin = torch.zeros((5,), dtype=torch.int32, pin_memory=pin_cpu)
        self._meta_cview = (ctypes.c_int32 * 5).from_address(int(self._meta_host_pin.data_ptr()))
        self._s1_seq_gpu = torch.zeros((1,), dtype=torch.int32, device=self.gpu)

        # Pinned CPU buffers for pure-CPU fallback & prefill batching
        self._x_cpu_pin = torch.empty((1, D_HIDDEN), dtype=torch.bfloat16, pin_memory=pin_cpu)
        self._out_cpu_pin = torch.empty((1, D_HIDDEN), dtype=torch.bfloat16, pin_memory=pin_cpu)
        self._idx_cpu_pin = torch.empty((1, TOP_K_OFFICIAL), dtype=torch.int32, pin_memory=pin_cpu)
        self._sc_cpu_pin = torch.empty((1, TOP_K_OFFICIAL), dtype=torch.float32, pin_memory=pin_cpu)
        self._idx_cview = (ctypes.c_int32 * TOP_K_OFFICIAL).from_address(int(self._idx_cpu_pin.data_ptr()))
        self._sc_cview = (ctypes.c_float * TOP_K_OFFICIAL).from_address(int(self._sc_cpu_pin.data_ptr()))

        # Prefill reusable staging buffers (`<= 256` tokens)
        self._pf_x_cpu = torch.empty((_CPP_MAX_BATCH_S, D_HIDDEN), dtype=torch.bfloat16)
        self._pf_idx_cpu = torch.empty((_CPP_MAX_BATCH_S, TOP_K_OFFICIAL), dtype=torch.int32)
        self._pf_sc_cpu = torch.empty((_CPP_MAX_BATCH_S, TOP_K_OFFICIAL), dtype=torch.float32)
        self._pf_out_cpu = torch.empty((_CPP_MAX_BATCH_S, D_HIDDEN), dtype=torch.bfloat16)

        # Pinned small-batch speculative verify buffers (`<= 8` tokens, async PCIe DMA!)
        self._ver_x_cpu = torch.empty((8, D_HIDDEN), dtype=torch.bfloat16, pin_memory=pin_cpu)
        self._ver_idx_cpu = torch.empty((8, TOP_K_OFFICIAL), dtype=torch.int32, pin_memory=pin_cpu)
        self._ver_sc_cpu = torch.empty((8, TOP_K_OFFICIAL), dtype=torch.float32, pin_memory=pin_cpu)
        self._ver_out_cpu = torch.empty((8, D_HIDDEN), dtype=torch.bfloat16, pin_memory=pin_cpu)
        self._ver_out_gpu = torch.empty((8, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)
        # Reusable FP64 & index scratch buffers for 100% bit-exact S=2..8 Intra-Layer Queueing
        self._ver_out_ram_f64 = torch.empty((8, D_HIDDEN), dtype=torch.float64)
        self._ver_out_miss_f64 = torch.empty((8, D_HIDDEN), dtype=torch.float64)
        self._ver_idx_ram = torch.empty((8, TOP_K_OFFICIAL), dtype=torch.int32)
        self._ver_idx_miss = torch.empty((8, TOP_K_OFFICIAL), dtype=torch.int32)
        self._ilq_batch_layers: int = 0
        self._ilq_batch_ram_experts: int = 0
        self._ilq_batch_ssd_experts: int = 0
        self._engram_pf_pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="engram_ver"
        )

        # Optional native 3-layer DSpark 5-token speculative drafter (`mtp.0..2`)
        self.dspark: Optional[Any] = None
        self._last_dspark_main_h: Optional[torch.Tensor] = None
        self._s1_dspark_h_tap: torch.Tensor = torch.zeros((1, 1, 3 * D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)
        self._elastic_enabled: bool = False
        self._elastic_min_k: int = 1
        self._elastic_max_k: int = 6
        self._elastic_edge_top_n: int = 1
        self._elastic_mid_top_n: int = 1
        self._elastic_mass_floor: float = 0.0
        self._elastic_edge_layers: Set[int] = set(EDGE_Q3_LAYERS)
        self._la_batch_tok_id: int = 1_000_000

        # Optional Idle-VRAM GPU Hot-Hub Bank (`-1.0` auto-size, `0.0` disabled, `> 0.0` explicit GiB cap)
        self.gpu_hot_hub_vram_gb: float = float(gpu_hot_hub_vram_gb)
        self.gpu_hot_hubs: Optional[GpuHotHubBank] = None
        self._gpu_hub_sets: List[Set[int]] = [set() for _ in range(NUM_LAYERS)]
        self._gpu_hub_mask_active: bool = False
        self._gpu_pf_streamer: Optional[GpuPrefillMoeStreamerV41] = None
        self._force_cpu_prefill: bool = False
        self._lookahead_raw_mode: bool = False

        # UVA Mapped Host Buffers (`D_HIDDEN = 5120 -> 10,240 B`) for zero-copy PCIe GPU<->CPU handoff
        self._x_mapped: Optional[MappedHostBuffer] = None
        self._idx_mapped: Optional[MappedHostBuffer] = None
        self._sc_mapped: Optional[MappedHostBuffer] = None
        self._out_mapped: Optional[MappedHostBuffer] = None
        self._flag_mapped: Optional[MappedHostBuffer] = None
        self._idx_mapped_cview: Any = None
        self._sc_mapped_cview: Any = None
        if self.gpu.type == "cuda":
            self._x_mapped = MappedHostBuffer(D_HIDDEN * 2)
            self._idx_mapped = MappedHostBuffer(64)
            self._sc_mapped = MappedHostBuffer(64)
            self._out_mapped = MappedHostBuffer(D_HIDDEN * 2)
            self._flag_mapped = MappedHostBuffer(64 * 4)
            self._idx_mapped_cview = self._idx_mapped.as_int32_array(TOP_K_OFFICIAL)
            self._sc_mapped_cview = self._sc_mapped.as_float_array(TOP_K_OFFICIAL)
        self._token_seq: int = 0

        # Static S=1 GPU buffers (0 runtime allocation in decode; CUDA-Graph safe!)
        self._s1_pre_mix_init = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, device=self.gpu)
        self._s1_rope_4x = torch.zeros((4, QK_ROPE_DIM // 2), dtype=torch.float32, device=self.gpu)
        self._s1_cos_local = self._s1_rope_4x[0]
        self._s1_sin_local = self._s1_rope_4x[1]
        self._s1_cos_yarn = self._s1_rope_4x[2]
        self._s1_sin_yarn = self._s1_rope_4x[3]

        # Ping-pong per-segment HC handoff buffers (slot = li & 1; zero read/write aliasing)
        self._pp_h_mid: List[torch.Tensor] = [
            torch.zeros((1, 1, HC_MULT, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu) for _ in range(2)
        ]
        self._pp_pre_f: List[torch.Tensor] = [
            torch.zeros((1, 1, HC_MULT), dtype=torch.float32, device=self.gpu) for _ in range(2)
        ]
        self._pp_post_f: List[torch.Tensor] = [
            torch.zeros((1, 1, HC_MULT), dtype=torch.float32, device=self.gpu) for _ in range(2)
        ]
        self._pp_comb_f: List[torch.Tensor] = [
            torch.zeros((1, 1, HC_MULT, HC_MULT), dtype=torch.float32, device=self.gpu) for _ in range(2)
        ]
        self._pp_normed_f: List[torch.Tensor] = [
            torch.zeros((1, 1, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu) for _ in range(2)
        ]

        # Sequential S=1 activation scratch (single-stream def_stream)
        self._s1_h_in = torch.zeros((1, 1, HC_MULT, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)
        self._s1_pre_a = torch.zeros((1, 1, HC_MULT), dtype=torch.float32, device=self.gpu)
        self._s1_post_a = torch.zeros((1, 1, HC_MULT), dtype=torch.float32, device=self.gpu)
        self._s1_comb_a = torch.zeros((1, 1, HC_MULT, HC_MULT), dtype=torch.float32, device=self.gpu)
        self._s1_normed_a = torch.zeros((1, 1, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)
        self._s1_qakv = torch.zeros((Q_LORA_RANK + HEAD_DIM,), dtype=torch.bfloat16, device=self.gpu)
        self._s1_qr = torch.zeros((1, 1, Q_LORA_RANK), dtype=torch.bfloat16, device=self.gpu)
        self._s1_kv_new = torch.zeros((1, 1, HEAD_DIM), dtype=torch.bfloat16, device=self.gpu)
        self._s1_q = torch.zeros((1, 1, N_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=self.gpu)
        self._s1_attn_o = torch.zeros((1, 1, N_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=self.gpu)
        self._s1_oa_out = torch.zeros((O_GROUPS * O_LORA_RANK,), dtype=torch.bfloat16, device=self.gpu)
        self._s1_attn_proj = torch.zeros((1, 1, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)
        self._s1_router_logits = torch.zeros((NUM_EXPERTS,), dtype=torch.float32, device=self.gpu)
        self._hc_dot_tmp = torch.empty((25,), dtype=torch.float32, device=self.gpu)
        self._rt_idx_gpu = torch.empty((TOP_K_OFFICIAL,), dtype=torch.int32, device=self.gpu)
        self._rt_sc_gpu = torch.empty((TOP_K_OFFICIAL,), dtype=torch.float32, device=self.gpu)
        self._mlp_gpu_buf = torch.zeros((1, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)
        self._s1_mlp_gpu = self._mlp_gpu_buf.view(1, 1, D_HIDDEN)

        # Shared-expert overlap stream & static scratch
        self._s1_shared_act_f32 = torch.empty((D_INTER,), dtype=torch.float32, device=self.gpu)
        self._s1_shared_gpu = torch.zeros((1, 1, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)

        # Tail static buffers
        self._s1_h_fin = torch.zeros((1, 1, HC_MULT, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)
        self._s1_h_normed = torch.zeros((1, 1, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu)
        self._s1_logits_gpu: Optional[torch.Tensor] = (
            torch.empty((1, 1, VOCAB_SIZE), dtype=torch.float32, device=self.gpu)
            if self.lm_head_mixed is not None
            else None
        )
        self._s1_next_tok_gpu = torch.zeros((1,), dtype=torch.int32, device=self.gpu)
        self._next_tok_pin = torch.zeros((1,), dtype=torch.int32, pin_memory=pin_cpu)
        self._next_tok_cview = (ctypes.c_int32 * 1).from_address(int(self._next_tok_pin.data_ptr()))

        # Per-layer static router masks (`[384]` bool on GPU) + unmasked coverage telemetry (`[40]`)
        self._graph_mask_bufs: List[torch.Tensor] = [
            torch.ones((NUM_EXPERTS,), dtype=torch.bool, device=self.gpu) for _ in range(NUM_LAYERS)
        ]
        self._corridor_raw_mass_gpu = torch.ones((NUM_LAYERS,), dtype=torch.float32, device=self.gpu)
        self._corridor_raw_hits_gpu = torch.full(
            (NUM_LAYERS,), TOP_K_OFFICIAL | (1 << 8), dtype=torch.int32, device=self.gpu
        )
        self._resident_corridor_mask_active: bool = False
        self._synced_mask_obj: Any = object()
        self._sync_graph_masks()

        # CUDA streams & events
        self._shared_stream: Optional[torch.cuda.Stream] = None
        self._d2h_event: Optional[torch.cuda.Event] = None
        self._shared_done_ev: Optional[torch.cuda.Event] = None
        self._tail_event: Optional[torch.cuda.Event] = None
        if self.gpu.type == "cuda":
            self._shared_stream = torch.cuda.Stream(device=self.gpu)
            self._d2h_event = torch.cuda.Event()
            self._shared_done_ev = torch.cuda.Event()
            self._tail_event = torch.cuda.Event()
            self._d2h_event.record()
            self._shared_done_ev.record()
            self._tail_event.record()
            torch.cuda.synchronize()

        # CUDA Graph state
        self._graph_pool: Any = None
        self._shared_graph_pool: Any = None
        self._segments: List[V14ChainedSegment] = []
        self._shared_graphs_by_key: Dict[Tuple[int, ...], List[torch.cuda.CUDAGraph]] = {}
        self._active_shared_key: Optional[Tuple[int, ...]] = None
        self._g_tail: Optional[torch.cuda.CUDAGraph] = None
        self._g_tail_exec_ptr: int = 0
        self._s1_graphs_captured: bool = False
        self._captured_graph_sig: Optional[Tuple[Any, ...]] = None
        self._plan_synced_engine: Any = None
        self._mode_b_plan_synced_engine: Any = None

        # Routing & ablation state (mirrored for Mode B & stats)
        self._eff_k_active_sum: int = 0
        self._eff_k_active_cnt: int = 0
        self._eff_k_all40_sum: int = 0
        self._eff_k_tokens: int = 0
        self._last_routing_py: List[List[Any]] = []
        self._last_routing_from_cpp: bool = False
        self._batch_mass_sum: Optional[List[float]] = None
        self._batch_zh_crit: List[int] = []
        self._batch_anchor_zh: List[bool] = []
        self._batch_health_layers: int = 0
        self._ablate_pairs: Tuple[Tuple[int, int], ...] = ()
        self._lookahead_ready: bool = False

        # Order-Breaking Parallel Attn/MoE (`SEG_PARALLEL`) compensator bank & dual-graph slots
        self.par_comp: Optional[ParCompBank] = None
        self._par_layers: Tuple[int, ...] = ()
        self._par_active: bool = False
        self._par_graphs_prep: Dict[int, torch.cuda.CUDAGraph] = {}
        self._par_graphs_attn_by_key: Dict[Tuple[int, ...], Dict[int, torch.cuda.CUDAGraph]] = {}
        self._g_dyn_entry: Dict[int, torch.cuda.CUDAGraph] = {}
        self._par_comp_calib_cb: Optional[Callable[..., None]] = None

    # ========================================================================
    # LIFECYCLE, CACHE MANAGEMENT & CONFIGURATION
    # ========================================================================

    def reset_all_caches(self, batch_size: int = 1) -> V41SharedKVCache:
        """Reset `V41SharedKVCache`, `V41EngramModule.hash_state`, and `V41DSparkDrafter` cleanly."""
        self.kv_cache.reset()
        self.engram.reset(batch_size=int(batch_size))
        if self.dspark is not None:
            self.dspark.reset()
        if self.par_comp is not None:
            self.par_comp.reset_state()
        self._last_dspark_main_h = None
        return self.kv_cache

    def enable_dspark(
        self,
        diet_preset: str = "diet_balanced",
        expert_fmt: str = "q2_g64",
        max_cached_experts: int = 192,
        num_io_workers: int = 4,
    ) -> Any:
        """Load and attach the native 3-layer V4.1 DSpark 5-token block drafter (`~0.419 GiB` VRAM)."""
        from engine.dspark_drafter import V41DSparkDrafter

        if self.dspark is not None:
            try:
                self.dspark.close()
            except Exception:
                pass
            self.dspark = None

        self.dspark = V41DSparkDrafter.from_runner(
            self,
            diet_preset=str(diet_preset),
            expert_fmt=str(expert_fmt),
            max_cached_experts=int(max_cached_experts),
            num_io_workers=int(num_io_workers),
        )
        self._last_dspark_main_h = None
        return self.dspark

    def disable_dspark(self) -> None:
        if self.dspark is not None:
            try:
                self.dspark.close()
            except Exception:
                pass
            self.dspark = None
        self._last_dspark_main_h = None

    # ------------------------------------------------------------------------
    # GPU IDLE-VRAM HOT-HUB BANK (`INT4-g128`) & C++ SKIP MASK SYNC
    # ------------------------------------------------------------------------

    def _sync_cpp_gpu_hub_mask(self, active: bool) -> None:
        """Idempotently synchronize C++ `g_gpu_hub_mask` with `self.gpu_hot_hubs`."""
        want = bool(active and self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled)
        if want == self._gpu_hub_mask_active:
            return
        if not want:
            self.cpu_engine.clear_gpu_hub_mask()
            self._gpu_hub_mask_active = False
            return
        assert self.gpu_hot_hubs is not None
        self.cpu_engine.clear_gpu_hub_mask()
        for li in range(NUM_LAYERS):
            h_ids = self.gpu_hot_hubs.get_layer_hub_ids(li)
            self._gpu_hub_sets[li] = set(h_ids)
            if h_ids:
                self.cpu_engine.set_gpu_hub_mask(li, h_ids)
        self._gpu_hub_mask_active = True

    def _resolve_s1_gpu_hub_k_eff(self) -> Tuple[bool, Tuple[int, ...]]:
        """Compute exact per-layer S=1 `k_eff` matching C++ `em_run_all_segments_s1`.

        Returns `(can_use_gpu_hubs, k_eff_tuple)`. When non-elastic dynamic-K (`k_min < k_max` with
        `adapt_tau < 1.0` or `adapt_r_min > 0.0`) is configured, CPU's `k_use` varies per token, so
        GPU hubs are cleanly paused for exact denominator lockstep.
        """
        if self.gpu_hot_hubs is None or not self.gpu_hot_hubs.enabled:
            return False, ()
        el_on = bool(self.cpu_engine.get_elastic_enabled())
        if el_on:
            k_tup = tuple(
                max(1, min(TOP_K_OFFICIAL, int(self._elastic_max_k), int(self.profile.k_max[li])))
                for li in range(NUM_LAYERS)
            )
            return True, k_tup

        tau = float(self.profile.adapt_tau)
        r_min = float(self.profile.adapt_r_min)
        fixed_tau = (tau >= 1.0) and (r_min <= 0.0)
        k_list: List[int] = []
        for li in range(NUM_LAYERS):
            k_min_l = int(self.profile.k_min[li])
            k_max_l = int(self.profile.k_max[li])
            if (k_min_l < k_max_l) and (not fixed_tau):
                return False, ()
            k_list.append(max(1, min(TOP_K_OFFICIAL, k_max_l)))
        return True, tuple(k_list)

    def _discover_fallback_hubs_by_layer(self) -> Dict[int, List[int]]:
        """Deterministic per-layer hub ordering from prior bank, protected keys, or RAM-resident cache slabs."""
        out: Dict[int, List[int]] = {}
        prior_path = Path(__file__).resolve().parent.parent.parent / "data" / "routing_prior_v41.npz"
        if prior_path.is_file():
            try:
                with np.load(prior_path, allow_pickle=False) as z:
                    gp = z["global_prior"].astype(np.float32) if "global_prior" in z.files else None
                    uh = z["universal_hubs"].astype(np.int32) if "universal_hubs" in z.files else None
                for li in range(NUM_LAYERS):
                    ranked: List[int] = []
                    seen: Set[int] = set()
                    if uh is not None and uh.ndim == 2 and li < uh.shape[0]:
                        for e in uh[li].tolist():
                            ei = int(e)
                            if 0 <= ei < NUM_EXPERTS and ei not in seen:
                                seen.add(ei)
                                ranked.append(ei)
                    if gp is not None and gp.shape == (NUM_LAYERS, NUM_EXPERTS):
                        for e in np.argsort(-gp[li]).tolist():
                            ei = int(e)
                            if 0 <= ei < NUM_EXPERTS and ei not in seen:
                                seen.add(ei)
                                ranked.append(ei)
                    if ranked:
                        out[li] = ranked
                if out:
                    return out
            except Exception:
                out.clear()

        ec = getattr(self, "expert_cache", None)
        if ec is None:
            return out
        prot = getattr(ec, "protected_keys", None)
        if prot:
            for li, ei in sorted(prot):
                li_i, ei_i = int(li), int(ei)
                if 0 <= li_i < NUM_LAYERS and 0 <= ei_i < NUM_EXPERTS:
                    out.setdefault(li_i, []).append(ei_i)
        if getattr(ec, "cache", None):
            seen_by_l: Dict[int, Set[int]] = {li: set(es) for li, es in out.items()}
            for li, ei in sorted(ec.cache.keys()):
                li_i, ei_i = int(li), int(ei)
                if 0 <= li_i < NUM_LAYERS and 0 <= ei_i < NUM_EXPERTS:
                    s_l = seen_by_l.setdefault(li_i, set())
                    if ei_i not in s_l:
                        s_l.add(ei_i)
                        out.setdefault(li_i, []).append(ei_i)
        return out

    @torch.no_grad()
    def attach_gpu_hot_hubs(
        self,
        hub_ids_by_layer: Optional[Union[Dict[int, Sequence[int]], Sequence[Tuple[int, int]]]] = None,
        max_vram_gb: Optional[float] = None,
        safety_headroom_gb: Optional[float] = None,
        source: str = "auto",
        use_ols: bool = True,
        num_io_workers: int = 4,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        quant_mode: str = "mxfp4",
        dynamic_swap_enabled: bool = True,
        layer_fmt_map: Optional[Dict[int, int]] = None,
    ) -> Dict[str, Any]:
        """Allocate and pin Universal Core Hubs in idle GPU VRAM (`mxfp4` lossless default or `int4_g128`)
        and register C++ skip masks.

        Always queries live free VRAM via `compute_gpu_hot_hub_budget(...)` AFTER GPU backbone, KV cache,
        Engram, and optional DSpark are allocated so OOM never occurs. When `max_vram_gb < 0.0` (default
        `-1.0`), auto-sizes to `max(0.0, free_vram - 1.25 GiB)`.
        """
        self.detach_gpu_hot_hubs()

        qmode = str(quant_mode).lower().strip()
        req_gb = self.gpu_hot_hub_vram_gb if max_vram_gb is None else float(max_vram_gb)
        self.gpu_hot_hub_vram_gb = req_gb
        eff_headroom = (
            (0.70 if req_gb < 0.0 else 0.58)
            if safety_headroom_gb is None
            else max(0.0, float(safety_headroom_gb))
        )
        if req_gb == 0.0 or self.gpu.type != "cuda" or not torch.cuda.is_available():
            return {
                "enabled": False,
                "loaded": 0,
                "max_slots": 0,
                "vram_gib": 0.0,
                "quant_mode": qmode,
                "source": "disabled",
            }

        budget = compute_gpu_hot_hub_budget(
            max_vram_gb=req_gb,
            safety_headroom_gb=eff_headroom,
            device=self.gpu,
            num_layers=NUM_LAYERS,
            num_experts=NUM_EXPERTS,
            quant_mode=qmode,
        )
        max_slots = int(budget["max_slots"])
        if max_slots <= 0:
            return {
                "enabled": False,
                "loaded": 0,
                "max_slots": 0,
                "vram_gib": 0.0,
                "quant_mode": qmode,
                "budget": budget,
                "source": "budget_zero",
            }

        raw_hubs = hub_ids_by_layer if hub_ids_by_layer is not None else self._discover_fallback_hubs_by_layer()
        if not raw_hubs:
            return {
                "enabled": False,
                "loaded": 0,
                "max_slots": max_slots,
                "vram_gib": 0.0,
                "quant_mode": qmode,
                "budget": budget,
                "source": "no_hub_list",
            }

        selected = _select_round_robin_hubs(raw_hubs, max_slots=max_slots, num_layers=NUM_LAYERS, num_experts=NUM_EXPERTS)
        total_sel = sum(len(v) for v in selected.values())
        if total_sel <= 0:
            return {
                "enabled": False,
                "loaded": 0,
                "max_slots": max_slots,
                "vram_gib": 0.0,
                "quant_mode": qmode,
                "budget": budget,
                "source": "empty_selection",
            }

        eff_fmt_map: Optional[Dict[int, int]] = layer_fmt_map
        if eff_fmt_map is None:
            if isinstance(self.expert_cache, DiskBackedSlabCache) and self.expert_cache.disk_store is not None:
                eff_fmt_map = dict(self.expert_cache.disk_store.layer_fmt)
            elif getattr(self.expert_cache, "layer_fmt_map", None):
                eff_fmt_map = dict(self.expert_cache.layer_fmt_map)

        bank = GpuHotHubBank(
            max_slots=total_sel,
            device=self.gpu,
            swiglu_limit=SWIGLU_LIMIT,
            routed_scaling_factor=ROUTED_SCALING_FACTOR,
            num_layers=NUM_LAYERS,
            num_experts=NUM_EXPERTS,
            max_k=TOP_K_OFFICIAL,
            quant_mode=qmode,
            layer_fmt_map=eff_fmt_map,
            dynamic_swap_enabled=bool(dynamic_swap_enabled),
        )

        src = str(source).lower().strip()
        if qmode == "mxfp4" and src == "auto":
            src = "shard_index"
        elif qmode == "q2q3_slab" and src == "auto":
            src = "expert_cache_first"
        load_info: Optional[Dict[str, Any]] = None
        last_exc: Optional[Exception] = None
        try:
            if src == "expert_cache_first":
                if self.expert_cache is not None and getattr(self.expert_cache, "cache", None):
                    load_info = bank.load_from_expert_cache(
                        self.expert_cache,
                        selected,
                        use_ols=bool(use_ols),
                    )
                if load_info is None or int(load_info.get("loaded", 0)) < max(1, bank.capacity // 2):
                    cdir_q: Optional[Path] = None
                    if isinstance(self.expert_cache, DiskBackedSlabCache) and self.expert_cache.disk_store is not None:
                        cdir_q = self.expert_cache.disk_store.cache_dir
                    elif self.cache_dir is not None and self.cache_dir.is_dir():
                        cdir_q = self.cache_dir
                    if cdir_q is not None:
                        load_info = bank.load_from_qbin_dir(
                            cdir_q,
                            selected,
                            layer_fmt_map=eff_fmt_map,
                            use_ols=bool(use_ols),
                            progress_cb=progress_cb,
                        )
            elif src in ("auto", "shard_index") and self.shard_idx is not None:
                try:
                    load_info = bank.load_from_shard_index(
                        self.shard_idx,
                        selected,
                        use_ols=bool(use_ols),
                        num_io_workers=int(num_io_workers),
                        progress_cb=progress_cb,
                    )
                except Exception as exc:
                    last_exc = exc
                    if src == "shard_index":
                        raise

            if (load_info is None or int(load_info.get("loaded", 0)) == 0) and src in ("auto", "qbin_dir"):
                cdir: Optional[Path] = None
                fmt_map: Optional[Dict[int, int]] = None
                if isinstance(self.expert_cache, DiskBackedSlabCache) and self.expert_cache.disk_store is not None:
                    cdir = self.expert_cache.disk_store.cache_dir
                    fmt_map = dict(self.expert_cache.disk_store.layer_fmt)
                elif self.cache_dir is not None and self.cache_dir.is_dir():
                    cdir = self.cache_dir
                    fmt_map = getattr(self.expert_cache, "layer_fmt_map", None)
                if cdir is not None:
                    try:
                        load_info = bank.load_from_qbin_dir(
                            cdir,
                            selected,
                            layer_fmt_map=fmt_map,
                            use_ols=bool(use_ols),
                            progress_cb=progress_cb,
                        )
                    except Exception as exc:
                        last_exc = exc
                        if src == "qbin_dir":
                            raise

            if (load_info is None or int(load_info.get("loaded", 0)) == 0) and src in ("auto", "expert_cache"):
                if self.expert_cache is not None and getattr(self.expert_cache, "cache", None):
                    load_info = bank.load_from_expert_cache(
                        self.expert_cache,
                        selected,
                        use_ols=bool(use_ols),
                    )
        except Exception:
            bank.teardown()
            self.cpu_engine.clear_gpu_hub_mask()
            raise

        if load_info is None or bank.num_loaded == 0:
            bank.teardown()
            self.cpu_engine.clear_gpu_hub_mask()
            return {
                "enabled": False,
                "loaded": 0,
                "max_slots": max_slots,
                "vram_gib": 0.0,
                "budget": budget,
                "source": "load_skipped",
                "error": str(last_exc) if last_exc is not None else "",
            }

        if self._ablate_pairs:
            bank.set_ablation_mask(self._ablate_pairs)

        self.gpu_hot_hubs = bank
        self._gpu_hub_mask_active = False
        self._sync_cpp_gpu_hub_mask(True)

        # Reclaim CPU slab slots duplicated by static GPU hubs (skip when dynamic_swap_enabled=True
        # so evicted GPU hubs remain warm in CPU RAM with zero SSD penalty!)
        ec = self.expert_cache
        reclaimed_cpu_slots = 0
        if (not bool(dynamic_swap_enabled)) and ec is not None and getattr(ec, "cache", None):
            hub_keys = [(li_h, ei_h) for li_h in range(NUM_LAYERS) for ei_h in self._gpu_hub_sets[li_h]]
            for hk in hub_keys:
                if hasattr(ec, "protected_keys"):
                    ec.protected_keys.discard(hk)
                if hk in ec.cache:
                    if hasattr(ec, "_pop_cache_key") and hasattr(ec, "_recycle_pools"):
                        vbuf, vfmt = ec._pop_cache_key(hk)
                        pk_v = FMT_MXFP4_RAW if int(vfmt) in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T) else int(vfmt)
                        ec._recycle_pools.setdefault(pk_v, []).append(vbuf)
                    else:
                        self.cpu_engine.evict_expert(hk[0], hk[1])
                        ec.cache.pop(hk, None)
                    reclaimed_cpu_slots += 1

        # Invalidate cached hub-dependent g_shared variants and refresh cleanly without wiping KV
        shared_only = self._shared_graphs_by_key.get(())
        self._shared_graphs_by_key.clear()
        if shared_only is not None:
            self._shared_graphs_by_key[()] = shared_only
        self._active_shared_key = None
        if self._s1_graphs_captured:
            self._ensure_s1_shared_graphs_for_current_mode()

        summary = bank.summary()
        summary.update(
            {
                "enabled": True,
                "loaded": int(bank.num_loaded),
                "reclaimed_cpu_slots": int(reclaimed_cpu_slots),
                "vram_gib": round(bank.vram_gb, 4),
                "load_sec": load_info.get("load_sec", 0.0),
                "source": load_info.get("source", src),
                "budget": budget,
            }
        )
        return summary

    def detach_gpu_hot_hubs(self) -> None:
        """Clear C++ GPU hub skip mask, tear down `GpuHotHubBank`, and revert `g_shared` to shared-only."""
        try:
            self.cpu_engine.clear_gpu_hub_mask()
        except Exception:
            pass
        self._gpu_hub_mask_active = False
        self._gpu_hub_sets = [set() for _ in range(NUM_LAYERS)]

        # Drop hub-referencing g_shared graphs BEFORE freeing bank GPU tensors
        shared_only = self._shared_graphs_by_key.get(())
        self._shared_graphs_by_key.clear()
        if shared_only is not None:
            self._shared_graphs_by_key[()] = shared_only
        self._active_shared_key = None

        if self.gpu_hot_hubs is not None:
            try:
                self.gpu_hot_hubs.teardown()
            except Exception:
                pass
            self.gpu_hot_hubs = None

        if self._s1_graphs_captured and (not self._closed):
            self._ensure_s1_shared_graphs_for_current_mode()

    def new_cache(self, batch_size: int = 1) -> V41SharedKVCache:
        """Alias resetting both KV cache and Engram N-gram rolling hash state."""
        return self.reset_all_caches(batch_size=batch_size)

    def _release_cuda_graphs(self) -> None:
        self._segments = []
        self._shared_graphs_by_key.clear()
        self._par_graphs_prep.clear()
        self._par_graphs_attn_by_key.clear()
        self._g_dyn_entry.clear()
        self._par_active = False
        self._active_shared_key = None
        self._g_tail = None
        self._g_tail_exec_ptr = 0
        self._graph_pool = None
        self._shared_graph_pool = None
        self._s1_graphs_captured = False
        self._captured_graph_sig = None
        self._plan_synced_engine = None

    def attach_par_comp(
        self,
        bank_or_path: Union[ParCompBank, Path, str],
        active_layers: Sequence[int] = DEFAULT_PAR_COMP_LAYERS,
        mode: str = "r32_mom",
    ) -> Dict[str, Any]:
        """Attach closed-form Rank-32 residual compensator for high-cosine `GPU Attn || CPU MoE`.

        Strictly protects early syntax/Engram/KV layers (`L0..L14`), KV sources (`L20`), and final `L39`,
        while supporting both standard layers (`L15..L38`) and non-KV dynamic indexer boundaries (`L28/32/36`).
        """
        bank = (
            bank_or_path
            if isinstance(bank_or_path, ParCompBank)
            else ParCompBank.load_pt(Path(bank_or_path), device=self.gpu)
        )
        valid_layers = tuple(
            sorted(
                int(li)
                for li in active_layers
                if 15 <= int(li) <= 38
                and int(li) not in KV_SOURCE_LAYERS
                and int(li) in bank.cpu_params
            )
        )
        vram_mb = bank.set_mode_and_active_layers(mode=mode, active_layers=valid_layers)
        self.par_comp = bank
        self._par_layers = valid_layers
        self._par_active = False
        return {
            "mode": mode,
            "layers": list(valid_layers),
            "n_layers": len(valid_layers),
            "vram_mb": vram_mb,
        }

    def detach_par_comp(self) -> None:
        if self._par_active:
            self.set_parallel_layers_active(False)
        self.par_comp = None
        self._par_layers = ()
        self._par_graphs_prep.clear()
        self._par_graphs_attn_by_key.clear()

    def set_parallel_layers_active(self, enabled: bool) -> bool:
        """Instant (<0.01 ms) toggle between `SEG_NORMAL` (lossless/breakout) and `SEG_PARALLEL` (fast flat-road)."""
        want = bool(
            enabled
            and self.par_comp is not None
            and self._par_layers
            and self._s1_graphs_captured
            and self._plan_synced_engine is self.cpu_engine
            and self._active_shared_key in self._par_graphs_attn_by_key
        )
        if want == self._par_active:
            return self._par_active
        lib = self.cpu_engine.lib
        par_attn_map = self._par_graphs_attn_by_key.get(self._active_shared_key or (), {})
        for li in self._par_layers:
            seg = self._segments[li]
            br1, br2 = self._get_layer_betas(li)
            if want:
                g_ch_exec = int(self._par_graphs_prep[li].raw_cuda_graph_exec())
                g_sh_exec = int(par_attn_map[li].raw_cuda_graph_exec())
                seg_t = SEG_PARALLEL
            else:
                g_ch_exec = int(seg.g_chain.raw_cuda_graph_exec())  # type: ignore[union-attr]
                g_sh_exec = int(seg.g_shared.raw_cuda_graph_exec())  # type: ignore[union-attr]
                seg_t = SEG_NORMAL
            lib.em_set_plan_segment(
                li,
                li,
                0,
                TOP_K_OFFICIAL,
                int(self.profile.k_min[li]),
                int(self.profile.k_max[li]),
                float(ROUTED_SCALING_FACTOR),
                float(SWIGLU_LIMIT),
                float(br1),
                float(br2),
                g_ch_exec,
                g_sh_exec,
            )
            lib.em_set_segment_type(li, seg_t)
        self._par_active = want
        return self._par_active

    def expand_rope_table(self, max_pos: int) -> None:
        """Expand both `"local"` and `"yarn"` FP32 interleaved RoPE tables up to `max_pos`."""
        target = int(max_pos)
        if target <= self.max_pos_cache:
            return
        self._release_cuda_graphs()
        self.rope_cos.clear()
        self.rope_sin.clear()
        if self.gpu.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()
        cos_l, sin_l, cos_y, sin_y = _compute_rope_tables_chunked(target, self.gpu, QK_ROPE_DIM)
        self.rope_cos = {"local": cos_l, "yarn": cos_y}
        self.rope_sin = {"local": sin_l, "yarn": sin_y}
        self.max_pos_cache = target

    def configure_kv_cache(
        self,
        seq_cap: int = 131072,
        force_host_tier: bool = False,
        enable_host_tier: bool = True,
        nvme_tier_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Reallocate `V41SharedKVCache` cleanly (freeing graphs & old KV first so PeakVRAM never spikes)."""
        self._release_cuda_graphs()
        old_kv = self.kv_cache
        self.kv_cache = None  # type: ignore[assignment]
        if old_kv is not None:
            try:
                old_kv.close()
            except Exception:
                pass
            del old_kv
        if self.gpu.type == "cuda":
            torch.cuda.synchronize()
        gc.collect()
        if self.gpu.type == "cuda":
            torch.cuda.empty_cache()

        cap_i = int(seq_cap)
        if cap_i > self.max_pos_cache:
            self.expand_rope_table(cap_i)

        self.kv_cache = V41SharedKVCache(
            seq_cap=cap_i,
            device=self.gpu,
            max_batch_size=1,
            enable_host_tier=bool(enable_host_tier),
            force_host_tier=bool(force_host_tier),
            nvme_tier_dir=nvme_tier_dir,
        )
        self.kv_seq_cap = cap_i
        self.engram.reset(batch_size=1)
        return {
            "seq_cap": cap_i,
            "tier_mode": self.kv_cache.tier_mode,
            "kv_gpu_mb": round(self.kv_cache.gpu_nbytes() / (1024**2), 2),
            "kv_host_mb": round(self.kv_cache.host_nbytes() / (1024**2), 2),
        }

    def shutdown(self) -> None:
        """Release all CUDA graphs, UVA mapped buffers, native threads, NVMe handles, and slabs."""
        if self._closed:
            return
        self._closed = True
        try:
            self.cpu_engine.decode_spin_end()
        except Exception:
            pass
        try:
            if self._lookahead_ready:
                self.cpu_engine.shutdown_lookahead_store()
                self._lookahead_ready = False
        except Exception:
            pass
        self._release_cuda_graphs()
        self.detach_gpu_hot_hubs()
        if self._gpu_pf_streamer is not None:
            try:
                self._gpu_pf_streamer.release(empty_cache=False)
            except Exception:
                pass
            self._gpu_pf_streamer = None
        if self.gpu.type == "cuda":
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        for buf in (self._x_mapped, self._idx_mapped, self._sc_mapped, self._out_mapped, self._flag_mapped):
            if buf is not None:
                try:
                    buf.free()
                except Exception:
                    pass
        self._x_mapped = self._idx_mapped = self._sc_mapped = self._out_mapped = self._flag_mapped = None
        try:
            if self.dspark is not None:
                self.dspark.close()
                self.dspark = None
        except Exception:
            pass
        self._last_dspark_main_h = None
        try:
            self.engram.close()
        except Exception:
            pass
        try:
            if self.kv_cache is not None:
                self.kv_cache.close()
        except Exception:
            pass
        try:
            self.expert_cache.clear_ram_cache()
            if isinstance(self.expert_cache, DiskBackedSlabCache) and self.expert_cache.disk_store is not None:
                self.expert_cache.disk_store.close()
            self.expert_cache.pool.shutdown(wait=False)
        except Exception:
            pass
        try:
            self.shard_idx.close()
        except Exception:
            pass
        if self._engram_pf_pool is not None:
            try:
                self._engram_pf_pool.shutdown(wait=False)
            except Exception:
                pass
            self._engram_pf_pool = None
        self.layers.clear()
        self.gpu_shared_experts.clear()
        self.rope_cos.clear()
        self.rope_sin.clear()
        self.embed = None           # type: ignore[assignment]
        self._emb_w_cpu = None      # type: ignore[assignment]
        self.lm_head_mixed = None
        self.lm_head_bf16_cpu = None
        self.engram = None          # type: ignore[assignment]
        self.kv_cache = None        # type: ignore[assignment]
        gc.collect()
        if self.gpu.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def close(self) -> None:
        self.shutdown()

    # ========================================================================
    # PROFILE, ELASTIC ROUTING, LOOKAHEAD, ABLATION & TELEMETRY
    # ========================================================================

    def _get_layer_betas(self, li: int) -> Tuple[float, float]:
        if li in self.layer_beta_overrides:
            return self.layer_beta_overrides[li]
        br1, _, br2, _ = self.sparse_sched.per_layer[li]
        return float(br1), float(br2)

    def set_layerwise_betas(self, overrides: Dict[int, Tuple[float, float]]) -> None:
        self.layer_beta_overrides = {int(k): (float(v[0]), float(v[1])) for k, v in overrides.items()}
        if self._s1_graphs_captured or self._mode_b_plan_synced_engine is self.cpu_engine:
            br1s = [self._get_layer_betas(li)[0] for li in range(NUM_LAYERS)]
            br2s = [self._get_layer_betas(li)[1] for li in range(NUM_LAYERS)]
            self.cpu_engine.update_all_segment_betas(br1s, br2s)

    def set_elastic_routing(
        self,
        enabled: bool,
        min_k: int = 1,
        max_k: int = 6,
        edge_top_n: int = 1,
        mid_top_n: int = 1,
        edge_layers: Sequence[int] = EDGE_Q3_LAYERS,
        mass_floor: float = 0.0,
    ) -> None:
        self._elastic_enabled = bool(enabled)
        self._elastic_min_k = max(0, min(TOP_K_OFFICIAL, int(min_k)))
        self._elastic_max_k = max(1, min(TOP_K_OFFICIAL, int(max_k)))
        self._elastic_edge_top_n = max(0, min(self._elastic_max_k, int(edge_top_n)))
        self._elastic_mid_top_n = max(0, min(self._elastic_max_k, int(mid_top_n)))
        self._elastic_mass_floor = max(0.0, min(1.0, float(mass_floor)))
        self._elastic_edge_layers = {int(x) for x in edge_layers}
        self.cpu_engine.set_elastic_routing(
            enabled=bool(enabled),
            min_k=self._elastic_min_k,
            max_k=self._elastic_max_k,
            edge_top_n=self._elastic_edge_top_n,
            mid_top_n=self._elastic_mid_top_n,
            edge_layers=edge_layers,
            num_layers=NUM_LAYERS,
            mass_floor=self._elastic_mass_floor,
        )
        if self._s1_graphs_captured and self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled:
            self._ensure_s1_shared_graphs_for_current_mode()

    def set_intra_layer_queue(self, enabled: bool) -> None:
        """Toggle 100% lossless Intra-Layer RAM-First + Async-SSD Concurrent Queueing (S=1 & S=2..8)."""
        if hasattr(self.cpu_engine, "set_intra_layer_queue"):
            self.cpu_engine.set_intra_layer_queue(bool(enabled))
        if (not enabled) and isinstance(self.expert_cache, DiskBackedSlabCache):
            self.expert_cache.reclaim_ilq_free_slots()

    def get_intra_layer_queue(self) -> bool:
        if hasattr(self.cpu_engine, "get_intra_layer_queue"):
            return bool(self.cpu_engine.get_intra_layer_queue())
        return False

    def reset_ilq_stats(self) -> None:
        self._ilq_batch_layers = 0
        self._ilq_batch_ram_experts = 0
        self._ilq_batch_ssd_experts = 0
        if hasattr(self.cpu_engine, "reset_ilq_stats"):
            self.cpu_engine.reset_ilq_stats()

    def get_ilq_stats(self) -> Dict[str, int]:
        st = self.cpu_engine.get_ilq_stats() if hasattr(self.cpu_engine, "get_ilq_stats") else {}
        st["batch_layers_overlapped"] = int(self._ilq_batch_layers)
        st["batch_ram_experts"] = int(self._ilq_batch_ram_experts)
        st["batch_ssd_experts"] = int(self._ilq_batch_ssd_experts)
        return st

    def set_surgery_steer(
        self,
        layer_vecs: Optional[Dict[int, torch.Tensor]],
        all_tokens: bool = False,
    ) -> int:
        """Install in-memory per-layer `[4, 5120]` additive 4-stream steering vectors (None clears)."""
        if not layer_vecs:
            self._surgery_steer = None
            self._surgery_steer_all_tokens = False
            return 0
        out: Dict[int, torch.Tensor] = {}
        for li, vec in layer_vecs.items():
            li_i = int(li)
            if 0 <= li_i < NUM_LAYERS:
                out[li_i] = vec.detach().to(device=self.gpu, dtype=torch.float32).reshape(HC_MULT, D_HIDDEN).contiguous()
        if not out:
            self._surgery_steer = None
            self._surgery_steer_all_tokens = False
            return 0
        self._surgery_steer = out
        self._surgery_steer_all_tokens = bool(all_tokens)
        return len(out)

    def clear_surgery_steer(self) -> None:
        self._surgery_steer = None
        self._surgery_steer_all_tokens = False

    def _has_active_surgery_hook(self) -> bool:
        if self._surgery_steer is not None:
            return True
        eng = getattr(self, "engram", None)
        return bool(eng is not None and getattr(eng, "_row_overrides", None) is not None)

    def _apply_surgery_steer_inplace(self, li: int, h: torch.Tensor) -> None:
        st = self._surgery_steer
        if st is None:
            return
        dv = st.get(int(li))
        if dv is None:
            return
        orig_dtype = h.dtype
        if h.ndim == 2:
            h.copy_((h.float() + dv).to(orig_dtype))
        elif h.ndim == 4:
            if self._surgery_steer_all_tokens or h.shape[1] == 1:
                h.copy_((h.float() + dv.view(1, 1, HC_MULT, D_HIDDEN)).to(orig_dtype))
            else:
                h[:, -1:, :, :].copy_((h[:, -1:, :, :].float() + dv.view(1, 1, HC_MULT, D_HIDDEN)).to(orig_dtype))

    def set_ablation_mask(self, pairs: Sequence[Tuple[int, int]]) -> None:
        clean = tuple((int(li), int(ei)) for li, ei in pairs if 0 <= int(li) < NUM_LAYERS and 0 <= int(ei) < NUM_EXPERTS)
        self._ablate_pairs = clean
        self.cpu_engine.set_ablation_mask(clean)
        if self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled:
            self.gpu_hot_hubs.set_ablation_mask(clean)

    def clear_ablation_mask(self) -> None:
        self._ablate_pairs = ()
        self.cpu_engine.clear_ablation_mask()
        if self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled:
            self.gpu_hot_hubs.clear_ablation_mask()

    def setup_lookahead(
        self,
        enabled: bool = True,
        n_q2_slots: int = 32,
        n_q3_slots: int = 8,
        n_io_threads: int = 2,
        lead_d1: int = 2,
        lead_d2: int = 3,
        lead_d3: int = 1,
        pred_k1: int = 6,
        pred_k2: int = 4,
        pred_k3: int = 2,
        max_enq_per_layer: int = 2,
    ) -> int:
        """Attach the disk slab store + upload quantized official gates to C++ async lookahead prefetcher."""
        if not isinstance(self.expert_cache, DiskBackedSlabCache):
            return 0
        opened = self.expert_cache.attach_lookahead_to_engine(
            n_q2_slots=int(n_q2_slots),
            n_q3_slots=int(n_q3_slots),
            n_io_threads=int(n_io_threads),
        )
        if opened <= 0:
            return opened
        self.cpu_engine.upload_lookahead_gates_from_runner(self)
        self.cpu_engine.set_lookahead_config(
            enabled=bool(enabled),
            lead_d1=int(lead_d1),
            lead_d2=int(lead_d2),
            lead_d3=int(lead_d3),
            pred_k1=int(pred_k1),
            pred_k2=int(pred_k2),
            pred_k3=int(pred_k3),
            max_enq_per_layer=int(max_enq_per_layer),
        )
        self._lookahead_ready = True
        self._lookahead_raw_mode = False
        return opened

    def setup_lookahead_mxfp4_raw(
        self,
        enabled: bool = False,
        n_raw_slots: int = 32,
        n_io_threads: int = 4,
        lead_d: Sequence[int] = (3, 5, 7, 2, 4, 6),
        pred_k: Sequence[int] = (6, 5, 4, 6, 5, 4),
        max_enq_per_layer: int = 4,
    ) -> int:
        """Wire official read-only `.safetensors` shards into C++ 5-8L async raw-MXFP4 lookahead store."""
        if not hasattr(self.cpu_engine, "init_lookahead_mxfp4_raw"):
            return 0
        opened = int(
            self.cpu_engine.init_lookahead_mxfp4_raw(
                shard_index=self.shard_idx,
                n_raw_slots=int(n_raw_slots),
                n_io_threads=int(n_io_threads),
            )
        )
        if opened <= 0:
            return opened
        self.cpu_engine.upload_lookahead_gates_from_runner(self)
        if hasattr(self.cpu_engine, "set_lookahead_config_v2"):
            self.cpu_engine.set_lookahead_config_v2(
                enabled=bool(enabled),
                lead_d=list(lead_d),
                pred_k=list(pred_k),
                max_enq_per_layer=int(max_enq_per_layer),
            )
        self._lookahead_ready = True
        self._lookahead_raw_mode = True
        return opened

    def setup_lookahead_q2q3_hybrid(
        self,
        enabled: bool = False,
        n_q2_slots: int = 32,
        n_q3_slots: int = 12,
        n_io_threads: int = 4,
        lead_d: Sequence[int] = (2, 3, 4, 1, 0, 0),
        pred_k: Sequence[int] = (3, 2, 2, 2, 0, 0),
        max_enq_per_layer: int = 2,
    ) -> int:
        """Wire unified Q2_G64/Q3_G64 C++ async Lookahead + ILQ (matching `.qbin` + zero-disk direct-safetensors)."""
        if not isinstance(self.expert_cache, DiskBackedSlabCache):
            return 0
        opened = int(
            self.expert_cache.attach_lookahead_q2q3_hybrid_to_engine(
                n_q2_slots=int(n_q2_slots),
                n_q3_slots=int(n_q3_slots),
                n_io_threads=int(n_io_threads),
            )
        )
        if opened <= 0:
            return opened
        self.cpu_engine.upload_lookahead_gates_from_runner(self)
        if hasattr(self.cpu_engine, "set_lookahead_config_v2"):
            self.cpu_engine.set_lookahead_config_v2(
                enabled=bool(enabled),
                lead_d=list(lead_d),
                pred_k=list(pred_k),
                max_enq_per_layer=int(max_enq_per_layer),
            )
        self._lookahead_ready = True
        self._lookahead_raw_mode = False
        return opened

    def apply_profile(self, profile: V12Profile, recapture_if_needed: bool = True) -> float:
        if int(profile.hc_sinkhorn_iters) != HC_SINKHORN_ITERS:
            raise ValueError(f"V4.1 requires hc_sinkhorn_iters={HC_SINKHORN_ITERS}, got {profile.hc_sinkhorn_iters}")
        if profile.quant_scheme_name not in V41_ALLOWED_QUANT_SCHEMES:
            raise ValueError(
                f"Unsupported V4.1 quant scheme {profile.quant_scheme_name!r}; allowed: {V41_ALLOWED_QUANT_SCHEMES}"
            )
        if len(profile.layer_modes) != NUM_LAYERS or len(profile.k_min) != NUM_LAYERS or len(profile.k_max) != NUM_LAYERS:
            raise ValueError(f"Profile must specify {NUM_LAYERS} layers")
        self.profile = profile
        self.sparse_sched.set_preset(profile.sparse_preset)
        if self.lm_head_mixed is None:
            self.profile.lm_head_in_tail = False
        new_sig = self._graph_signature(self.profile)
        if recapture_if_needed and self.use_cuda_graphs and self._all_layers_normal() and (new_sig != self._captured_graph_sig):
            return self.capture_s1_chained_graphs(force=True)
        if self._s1_graphs_captured or self._mode_b_plan_synced_engine is self.cpu_engine:
            self._update_native_plan_params_only()
            if self._s1_graphs_captured and self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled:
                self._ensure_s1_shared_graphs_for_current_mode()
        return 0.0

    def _sync_graph_masks(self) -> None:
        cur = self.router_ctrl.allowed_masks
        # Preserve active resident-corridor mask unless an explicit external router mask overrides it.
        if self._resident_corridor_mask_active and cur is None:
            return
        if cur is self._synced_mask_obj:
            return
        for li in range(NUM_LAYERS):
            if cur is None:
                self._graph_mask_bufs[li].fill_(True)
            else:
                m = cur.get(li)
                if m is None:
                    self._graph_mask_bufs[li].fill_(True)
                else:
                    self._graph_mask_bufs[li].copy_(m.to(device=self.gpu, dtype=torch.bool))
        self._synced_mask_obj = cur

    def set_resident_corridor_mask(self, enabled: bool) -> None:
        """Fast (<0.1 ms) GPU router mask toggle locking Top-6 to resident (RAM + GPU-Hub) experts.

        Zero CUDA Graph recapture required because `_graph_mask_bufs[li]` are static captured buffers.
        Also preserves true unmasked Top-6 coverage telemetry in `_corridor_raw_mass_gpu` / `_corridor_raw_hits_gpu`.
        """
        if not enabled:
            self._resident_corridor_mask_active = False
            self._synced_mask_obj = None
            for li in range(NUM_LAYERS):
                self._graph_mask_bufs[li].fill_(True)
            return
        mask_cpu = torch.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=torch.bool)
        for li_k, ei_k in self.expert_cache.cache.keys():
            if 0 <= li_k < NUM_LAYERS and 0 <= ei_k < NUM_EXPERTS:
                mask_cpu[li_k, ei_k] = True
        if getattr(self, "_gpu_hub_mask_active", False) and getattr(self, "_gpu_hub_sets", None):
            for li_g, s_g in enumerate(self._gpu_hub_sets):
                for ei_g in s_g:
                    if 0 <= ei_g < NUM_EXPERTS:
                        mask_cpu[li_g, ei_g] = True
        # Safety guard: if any layer has fewer than TOP_K_OFFICIAL resident experts, leave it unmasked
        row_cnt = mask_cpu.sum(dim=1)
        for li in range(NUM_LAYERS):
            if int(row_cnt[li].item()) < TOP_K_OFFICIAL:
                mask_cpu[li].fill_(True)
        mask_gpu = mask_cpu.to(device=self.gpu, non_blocking=False)
        for li in range(NUM_LAYERS):
            self._graph_mask_bufs[li].copy_(mask_gpu[li])
        self._resident_corridor_mask_active = True
        self._synced_mask_obj = object()

    def get_last_corridor_health(self) -> Tuple[List[float], List[int]]:
        if self._resident_corridor_mask_active:
            masses = [float(x) for x in self._corridor_raw_mass_gpu.detach().cpu().tolist()]
            raw_h = [int(x) for x in self._corridor_raw_hits_gpu.detach().cpu().tolist()]
            n_hits = [h & 0xFF for h in raw_h]
            return masses, n_hits
        if hasattr(self.cpu_engine, "get_last_corridor_health"):
            return self.cpu_engine.get_last_corridor_health(NUM_LAYERS)
        return [1.0] * NUM_LAYERS, [TOP_K_OFFICIAL] * NUM_LAYERS

    def get_last_batch_corridor_health(self) -> Optional[Tuple[List[float], List[int], List[bool]]]:
        """Return per-token `(mean_ram_mass, zero_hit_crit_layers, anchor_zero_hit)` from the last elastic `S<=16` verify."""
        nl = int(self._batch_health_layers)
        b_ms = self._batch_mass_sum
        if b_ms is None or nl <= 0:
            return None
        inv_nl = 1.0 / float(nl)
        return ([m * inv_nl for m in b_ms], list(self._batch_zh_crit), list(self._batch_anchor_zh))

    def get_last_corridor_top1_hits(self) -> Optional[List[bool]]:
        """When masked corridor is active, returns per-layer bool whether TRUE unmasked Top-1 was in RAM."""
        if not self._resident_corridor_mask_active:
            return None
        raw_h = [int(x) for x in self._corridor_raw_hits_gpu.detach().cpu().tolist()]
        return [bool((h >> 8) & 1) for h in raw_h]

    def reset_eff_k_stats(self) -> None:
        self._eff_k_active_sum = 0
        self._eff_k_active_cnt = 0
        self._eff_k_all40_sum = 0
        self._eff_k_tokens = 0

    def get_last_routing(self, num_layers: int = NUM_LAYERS) -> List[List[Any]]:
        """Return the last S=1 token's `[layer_idx, expert_id, norm_weight]` routing trace across all 40 layers."""
        if self._last_routing_from_cpp:
            return self.cpu_engine.get_last_routing(int(num_layers))
        return list(self._last_routing_py)

    def get_routing_stats(self) -> Dict[str, Any]:
        """Return consolidated routing, expert cache, lookahead, and Engram runtime statistics."""
        toks = max(1, self._eff_k_tokens)
        ec = self.expert_cache
        req = int(ec.stat_requests)
        misses = int(ec.stat_misses)
        hit_rate = round(100.0 * (req - misses) / max(1, req), 2) if req > 0 else 100.0
        stats: Dict[str, Any] = {
            "tokens_decoded": int(self._eff_k_tokens),
            "avg_eff_k_active_moe": round(self._eff_k_active_sum / max(1, self._eff_k_active_cnt), 3),
            "avg_eff_k_all40_moe": round(self._eff_k_all40_sum / float(NUM_LAYERS * toks), 3),
            "elastic_enabled": bool(self.cpu_engine.get_elastic_enabled()),
            "cuda_graphs_captured": bool(self._s1_graphs_captured),
            "cache_resident_experts": len(ec.cache),
            "cache_requests": req,
            "cache_misses": misses,
            "cache_hit_rate_pct": hit_rate,
            "lookahead": self.cpu_engine.get_lookahead_stats(),
            "engram": self.engram.get_stats(),
            "kv_seq_len": int(self.kv_cache.get_seq_length()),
            "kv_tier_mode": self.kv_cache.tier_mode,
        }
        if isinstance(ec, DiskBackedSlabCache):
            stats["disk_hits"] = int(ec.stat_disk_hits)
            stats["lookahead_promotions"] = int(ec.stat_lookahead_promotions)
            stats["live_transcodes"] = int(ec.stat_live_transcodes)
        if self.dspark is not None:
            stats["dspark"] = self.dspark.stats()
        if self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled:
            stats["gpu_hot_hubs"] = self.gpu_hot_hubs.summary()
        stats["fused_s25_enabled"] = (
            bool(self.cpu_engine.get_fused_batch_enabled())
            if hasattr(self.cpu_engine, "get_fused_batch_enabled")
            else True
        )
        return stats

    def vram_breakdown_mb(self) -> Dict[str, float]:
        layers_b = sum(ly.gpu_nbytes() for ly in self.layers)
        engram_b = self.engram.gpu_nbytes()
        kv_b = self.kv_cache.gpu_nbytes()
        lm_b = self.lm_head_mixed.nbytes if self.lm_head_mixed is not None else 0
        dspark_b = self.dspark.gpu_nbytes() if self.dspark is not None else 0
        hubs_b = self.gpu_hot_hubs.nbytes if (self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled) else 0
        par_b = self.par_comp.gpu_nbytes() if self.par_comp is not None else 0
        rope_b = sum(t.numel() * t.element_size() for t in list(self.rope_cos.values()) + list(self.rope_sin.values()))
        mb = 1024.0 * 1024.0
        alloc = (torch.cuda.memory_allocated(self.gpu) / mb) if self.gpu.type == "cuda" else 0.0
        return {
            "layers_40_mb": round(layers_b / mb, 2),
            "engram_gpu_mb": round(engram_b / mb, 2),
            "kv_cache_gpu_mb": round(kv_b / mb, 2),
            "lm_head_gpu_mb": round(lm_b / mb, 2),
            "dspark_gpu_mb": round(dspark_b / mb, 2),
            "gpu_hot_hubs_mb": round(hubs_b / mb, 2),
            "par_comp_gpu_mb": round(par_b / mb, 2),
            "rope_tables_mb": round(rope_b / mb, 2),
            "torch_allocated_mb": round(alloc, 2),
        }

    # ========================================================================
    # 10-STAGE CUDA-GRAPH CAPTURE & NATIVE C++ PLAN SYNCHRONIZATION
    # ========================================================================

    def _all_layers_normal(self) -> bool:
        return all(m == "NORMAL" for m in self.profile.layer_modes)

    def _graph_signature(self, p: V12Profile) -> Tuple[Any, ...]:
        kv = self.kv_cache
        return (
            tuple(p.layer_modes),
            int(p.hc_sinkhorn_iters),
            bool(p.lm_head_in_tail and self.lm_head_mixed is not None),
            bool(self.use_fused_wb_hc_s1),
            self.lm_head_mode,
            int(kv.seq_cap),
            kv.tier_mode,
            int(kv.window_kv.data_ptr()),
            int(kv.gpu_gathered_ckv_w.data_ptr()),
            int(kv.ckv_w[2].data_ptr()) if kv.tier_mode == "gpu" else 0,
            int(self.rope_cos["local"].data_ptr()),
            int(self.rope_cos["yarn"].data_ptr()),
            self.par_comp.signature() if self.par_comp is not None else None,
            self._par_layers,
        )

    def _set_cpp_stage_header(self, n_segs: int, tail_exec_ptr: int) -> None:
        """Configure C++ `g_plan` header for a contiguous stage slice without modifying `g_plan.segs[]`."""
        assert self._shared_stream is not None
        assert self._d2h_event is not None and self._shared_done_ev is not None and self._tail_event is not None
        assert self._x_mapped is not None and self._idx_mapped is not None and self._sc_mapped is not None
        assert self._out_mapped is not None and self._flag_mapped is not None
        self.cpu_engine.lib.em_set_plan_header(
            int(n_segs),
            int(torch.cuda.current_stream(self.gpu).cuda_stream),
            int(self._shared_stream.cuda_stream),
            int(self._d2h_event.cuda_event),
            int(self._shared_done_ev.cuda_event),
            int(self._tail_event.cuda_event),
            int(tail_exec_ptr),
            self._x_mapped.host_ptr,
            self._idx_mapped.host_ptr,
            self._sc_mapped.host_ptr,
            self._out_mapped.host_ptr,
            int(self._mlp_gpu_buf.data_ptr()),
            self._flag_mapped.host_ptr,
        )

    def _sync_native_plan_to_cpp(self) -> None:
        if not self._s1_graphs_captured or len(self._segments) != NUM_LAYERS or self._g_tail is None:
            return
        lib = self.cpu_engine.lib
        self._g_tail_exec_ptr = int(self._g_tail.raw_cuda_graph_exec())
        assert self._g_tail_exec_ptr != 0
        self._set_cpp_stage_header(NUM_LAYERS, self._g_tail_exec_ptr)
        par_attn_map = (
            self._par_graphs_attn_by_key.get(self._active_shared_key or (), {})
            if self._par_active
            else {}
        )
        par_set = set(self._par_layers) if (self._par_active and par_attn_map) else set()
        for seg_idx, seg in enumerate(self._segments):
            li = seg.layer_idx
            br1, br2 = self._get_layer_betas(li)
            if li in par_set and li in self._par_graphs_prep and li in par_attn_map:
                g_ch_exec = int(self._par_graphs_prep[li].raw_cuda_graph_exec())
                g_sh_exec = int(par_attn_map[li].raw_cuda_graph_exec())
                seg_t = SEG_PARALLEL
            else:
                g_ch_exec = int(seg.g_chain.raw_cuda_graph_exec())  # type: ignore[union-attr]
                g_sh_exec = int(seg.g_shared.raw_cuda_graph_exec())  # type: ignore[union-attr]
                seg_t = SEG_NORMAL
            assert g_ch_exec != 0 and g_sh_exec != 0
            lib.em_set_plan_segment(
                seg_idx,
                li,
                0,  # V4.1 has 0 hash layers
                TOP_K_OFFICIAL,
                int(self.profile.k_min[li]),
                int(self.profile.k_max[li]),
                float(ROUTED_SCALING_FACTOR),
                float(SWIGLU_LIMIT),
                float(br1),
                float(br2),
                g_ch_exec,
                g_sh_exec,
            )
            lib.em_set_segment_type(seg_idx, seg_t)
        self._plan_synced_engine = self.cpu_engine
        self._mode_b_plan_synced_engine = self.cpu_engine

    def _sync_mode_b_plan_to_cpp(self) -> None:
        """Register all 40 segment parameters into C++ for eager Mode B `resume_cpu_first=1` orchestration."""
        if self.gpu.type != "cuda" or not self.cpu_engine.cudart_ready:
            return
        lib = self.cpu_engine.lib
        self._set_cpp_stage_header(NUM_LAYERS, 0)
        for li in range(NUM_LAYERS):
            br1, br2 = self._get_layer_betas(li)
            lib.em_set_plan_segment(
                li,
                li,
                0,
                TOP_K_OFFICIAL,
                int(self.profile.k_min[li]),
                int(self.profile.k_max[li]),
                float(ROUTED_SCALING_FACTOR),
                float(SWIGLU_LIMIT),
                float(br1),
                float(br2),
                0,
                0,
            )
            lib.em_set_segment_type(li, SEG_NORMAL)
        self._plan_synced_engine = None
        self._mode_b_plan_synced_engine = self.cpu_engine

    def _update_native_plan_params_only(self) -> None:
        if self._s1_graphs_captured and self._plan_synced_engine is not self.cpu_engine:
            self._sync_native_plan_to_cpp()
            return
        lib = self.cpu_engine.lib
        for li in range(NUM_LAYERS):
            br1, br2 = self._get_layer_betas(li)
            lib.em_update_segment_params(
                li, int(self.profile.k_min[li]), int(self.profile.k_max[li]), float(br1), float(br2)
            )

    def _run_s1_pre_attn_hc_only(
        self, li: int, h_in: torch.Tensor, pre_in: torch.Tensor
    ) -> None:
        """S=1 Attention Hyper-Connection pre-mix & RMSNorm into static `_s1_pre_a/_post_a/_comb_a/_normed_a`."""
        ly = self.layers[li]
        n_it = int(self.profile.hc_sinkhorn_iters)
        triton_hc_pre_and_norm_v41_s1(
            h_in,
            pre_in,
            ly.hc_attn_fn,
            ly.hc_attn_base,
            ly.hc_attn_scale,
            ly.attn_norm_w,
            tmp_buf=self._hc_dot_tmp,
            hc_eps=HC_EPS,
            rms_eps=RMS_NORM_EPS,
            hc_sinkhorn_iters=n_it,
            out_next_pre=self._s1_pre_a,
            out_post=self._s1_post_a,
            out_comb=self._s1_comb_a,
            out_normed=self._s1_normed_a,
        )

    def _run_s1_pre_attn_body_after_hc(self, li: int) -> None:
        """S=1 Fused [wq_a; wkv] + Norm/RoPE/FP8-KV + SW Ring Write + Fused wq_b/RoPE."""
        ly = self.layers[li]
        cos_s = self._s1_cos_yarn if ly.uses_yarn_rope else self._s1_cos_local
        sin_s = self._s1_sin_yarn if ly.uses_yarn_rope else self._s1_sin_local
        ly.fused_qakv.forward_s1_into(self._s1_normed_a, self._s1_qakv)
        triton_fused_qa_kv_norm_rope_v41_s1(
            self._s1_qakv,
            ly.q_norm_w,
            ly.kv_norm_w,
            cos_s,
            sin_s,
            eps_qa=RMS_NORM_EPS,
            eps_kv=RMS_NORM_EPS,
            d_qa=Q_LORA_RANK,
            d_kv=HEAD_DIM,
            quant_fp8=True,
            out_q_res=self._s1_qr,
            out_kv=self._s1_kv_new,
        )
        self.kv_cache.write_window_kv_s1(li, self._s1_kv_new, start_pos=None, apply_fp8_roundtrip=False)
        triton_fused_qb_rope_v41_s1(
            self._s1_qr,
            ly.wq_b,
            cos_s,
            sin_s,
            n_heads=N_HEADS,
            head_dim=HEAD_DIM,
            out=self._s1_q,
        )

    def _run_s1_pre_attn_into_static(
        self, li: int, h_in: torch.Tensor, pre_in: torch.Tensor
    ) -> None:
        """S=1 Attention HC + Fused [wq_a; wkv] + Norm/RoPE/FP8-KV + SW Ring Write + Fused wq_b/RoPE."""
        self._run_s1_pre_attn_hc_only(li, h_in, pre_in)
        self._run_s1_pre_attn_body_after_hc(li)

    def _run_s1_post_indexer_to_router_into_static(
        self, li: int, seg_idx: int, h_in: torch.Tensor, run_router: bool = True
    ) -> None:
        """S=1 Sparse Attention + InvRoPE + FP8-1x32 + wo_a + wo_b + Fused WB/HC-FFN + optional Router/ZC D2H."""
        ly = self.layers[li]
        c_slot = li & 1
        n_it = int(self.profile.hc_sinkhorn_iters)
        cos_full = self.rope_cos["yarn"] if ly.uses_yarn_rope else self.rope_cos["local"]
        sin_full = self.rope_sin["yarn"] if ly.uses_yarn_rope else self.rope_sin["local"]

        triton_sparse_attn_v41_s1_into(
            self._s1_q,
            li,
            self.kv_cache,
            ly.attn_sink,
            self._s1_attn_o,
            rope_cos=cos_full,
            rope_sin=sin_full,
            topk_idxs=None,
            softmax_scale=SOFTMAX_SCALE_V41,
            apply_inv_rope=True,
        )
        o_grp = self._s1_attn_o.view(1, 1, O_GROUPS, (N_HEADS * HEAD_DIM) // O_GROUPS)
        triton_fp8_act_quant_dequant_1x32(o_grp, inplace=True)
        ly.wo_a.forward_s1_into(o_grp, self._s1_oa_out)
        ly.wo_b.forward_s1_into(self._s1_oa_out, self._s1_attn_proj)

        if self.use_fused_wb_hc_s1:
            triton_fused_wb_and_hc_pre_norm_v41_s1(
                h_in,
                self._s1_attn_proj,
                self._s1_post_a,
                self._s1_comb_a,
                self._s1_pre_a,
                ly.hc_ffn_fn,
                ly.hc_ffn_base,
                ly.hc_ffn_scale,
                ly.ffn_norm_w,
                tmp_buf=self._hc_dot_tmp,
                hc_eps=HC_EPS,
                rms_eps=RMS_NORM_EPS,
                hc_sinkhorn_iters=n_it,
                out_h_mid=self._pp_h_mid[c_slot],
                out_next_pre=self._pp_pre_f[c_slot],
                out_post=self._pp_post_f[c_slot],
                out_comb=self._pp_comb_f[c_slot],
                out_normed=self._pp_normed_f[c_slot],
            )
        else:
            triton_hc_writeback(
                h_in, self._s1_attn_proj, self._s1_post_a, self._s1_comb_a, out=self._pp_h_mid[c_slot]
            )
            triton_hc_pre_and_norm_v41_s1(
                self._pp_h_mid[c_slot],
                self._s1_pre_a,
                ly.hc_ffn_fn,
                ly.hc_ffn_base,
                ly.hc_ffn_scale,
                ly.ffn_norm_w,
                tmp_buf=self._hc_dot_tmp,
                hc_eps=HC_EPS,
                rms_eps=RMS_NORM_EPS,
                hc_sinkhorn_iters=n_it,
                out_next_pre=self._pp_pre_f[c_slot],
                out_post=self._pp_post_f[c_slot],
                out_comb=self._pp_comb_f[c_slot],
                out_normed=self._pp_normed_f[c_slot],
            )

        if not run_router:
            return

        # Fused BF16->FP32 Router GEMV + Masked sqrt(softplus) Top-6 + Unmasked Coverage Telemetry + ZC PCIe Handoff + Flag
        triton_router_v41_linear_topk6_s1(
            self._pp_normed_f[c_slot],
            ly.gate.weight,
            ly.gate.bias,
            mask=self._graph_mask_bufs[li],
            top_k=TOP_K_OFFICIAL,
            gate_temp=ly.gate.gate_temp,
            out_idx=self._rt_idx_gpu,
            out_sc=self._rt_sc_gpu,
            logits_buf=self._s1_router_logits,
            normalize=False,
            cov_mass_out=self._corridor_raw_mass_gpu[li : li + 1],
            cov_hits_out=self._corridor_raw_hits_gpu[li : li + 1],
        )
        assert self._x_mapped is not None and self._idx_mapped is not None and self._sc_mapped is not None
        assert self._flag_mapped is not None
        launch_zc_store_x_idx_sc_s1(
            self._pp_normed_f[c_slot].view(D_HIDDEN),
            self._rt_idx_gpu,
            self._rt_sc_gpu,
            self._x_mapped.dev_ptr,
            self._idx_mapped.dev_ptr,
            self._sc_mapped.dev_ptr,
            TOP_K_OFFICIAL,
        )
        launch_write_flag_s1(self._flag_mapped.dev_ptr, seg_idx, self._s1_seq_gpu)

    @torch.no_grad()
    def _capture_shared_graphs_for_key(
        self,
        key: Tuple[int, ...],
        init_scratch: bool = True,
    ) -> List[torch.cuda.CUDAGraph]:
        """Capture all 40 per-layer `g_shared` CUDA graphs (`shared_expert` + optional GPU hot-hubs).

        Touches ONLY static scratch buffers (`_pp_normed_f`, `_rt_idx_gpu`, `_rt_sc_gpu`,
        `_s1_shared_act_f32`, `_s1_shared_gpu`, `gpu_hot_hubs._s1_act_buf`) and NEVER touches
        `kv_cache`, so switching between `k=6` (exact) and `k=4` (elastic) or attaching/detaching
        `gpu_hot_hubs` is 100% live-KV safe!
        """
        assert self._shared_stream is not None
        if self._shared_graph_pool is None:
            self._shared_graph_pool = torch.cuda.graphs.graph_pool_handle()
        def_s = torch.cuda.current_stream(self.gpu)
        sh_s = self._shared_stream
        hubs = self.gpu_hot_hubs if (key and self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled) else None

        if init_scratch:
            self._rt_idx_gpu.zero_()
            self._rt_sc_gpu.fill_(1.0)

        graphs: List[torch.cuda.CUDAGraph] = []
        sh_s.wait_stream(def_s)
        for li in range(NUM_LAYERS):
            c_slot = li & 1
            gsh = self.gpu_shared_experts[li]
            nf_1d = self._pp_normed_f[c_slot].view(D_HIDDEN)
            sh_out_1d = self._s1_shared_gpu.view(D_HIDDEN)
            use_hub_li = bool(hubs is not None and (hubs.dynamic_swap_enabled or hubs._layer_hub_counts[li] > 0))
            k_li = int(key[li]) if use_hub_li else 0

            def _body_shared(
                _gsh: GpuSharedExpertV8 = gsh,
                _nf: torch.Tensor = nf_1d,
                _out: torch.Tensor = sh_out_1d,
                _li: int = li,
                _use_hub: bool = use_hub_li,
                _k: int = k_li,
            ) -> None:
                _gsh.forward_s1_into(_nf, self._s1_shared_act_f32, _out)
                if _use_hub:
                    assert hubs is not None
                    hubs.forward_layer_s1_into(
                        _nf,
                        self._rt_idx_gpu,
                        self._rt_sc_gpu,
                        _li,
                        _out,
                        k_eff=_k,
                        accumulate=True,
                        normalize_weights=True,
                        routed_scaling_factor=ROUTED_SCALING_FACTOR,
                    )

            with torch.cuda.stream(sh_s):
                for _ in range(2):
                    _body_shared()
            g_sh = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_sh, pool=self._shared_graph_pool, stream=sh_s):
                _body_shared()
            graphs.append(g_sh)
        def_s.wait_stream(sh_s)
        self._shared_graphs_by_key[key] = graphs
        return graphs

    def _ensure_s1_shared_graphs_for_current_mode(self) -> Tuple[bool, Tuple[int, ...]]:
        """Ensure C++ `g_gpu_hub_mask` and captured `g_shared` graphs match exact S=1 `k_eff`."""
        can_use_hubs, k_tuple = self._resolve_s1_gpu_hub_k_eff()
        self._sync_cpp_gpu_hub_mask(can_use_hubs)
        if not self._s1_graphs_captured or len(self._segments) != NUM_LAYERS:
            return can_use_hubs, k_tuple
        want_key: Tuple[int, ...] = k_tuple if can_use_hubs else ()
        if want_key != self._active_shared_key:
            graphs = self._shared_graphs_by_key.get(want_key)
            if graphs is None:
                graphs = self._capture_shared_graphs_for_key(want_key, init_scratch=True)
            for li in range(NUM_LAYERS):
                self._segments[li].g_shared = graphs[li]
            self._active_shared_key = want_key
            self._sync_native_plan_to_cpp()
        return can_use_hubs, k_tuple

    @torch.no_grad()
    def capture_s1_chained_graphs(self, force: bool = False) -> float:
        """Capture all 40 per-layer CUDA graphs (`g_chain` + `g_shared`) plus `g_tail` for 10-stage C++ orchestration.

        Note: Resets `self.kv_cache` after warmup & capture — always capture BEFORE prefill!
        """
        if not self.use_cuda_graphs or self.gpu.type != "cuda" or not HAS_TRITON or not self.cpu_engine.cudart_ready:
            return 0.0
        if not self._all_layers_normal():
            return 0.0
        sig = self._graph_signature(self.profile)
        if not force and self._s1_graphs_captured and sig == self._captured_graph_sig:
            self._ensure_s1_shared_graphs_for_current_mode()
            self._sync_native_plan_to_cpp()
            return 0.0

        t0 = time.perf_counter()
        self._release_cuda_graphs()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

        self._graph_pool = torch.cuda.graphs.graph_pool_handle()
        self._shared_graph_pool = torch.cuda.graphs.graph_pool_handle()
        self._sync_graph_masks()
        self.kv_cache.reset()
        self.kv_cache.prepare_s1_meta(0)
        assert self._flag_mapped is not None and self._out_mapped is not None and self._shared_stream is not None
        self._flag_mapped.zero()
        self._s1_seq_gpu.zero_()
        self._gather_step_rope_s1()

        warm_s = torch.cuda.Stream(device=self.gpu)
        def_s = torch.cuda.current_stream(self.gpu)
        out_dev_u64 = self._out_mapped.dev_ptr

        segments: List[V14ChainedSegment] = []

        for li in range(NUM_LAYERS):
            # In 1M tiered mode, mark gather cache valid for this index group so graph capture
            # binds the static 144 KiB GPU gather buffer pointers with zero synchronous D2H.
            if self.kv_cache.tier_mode != "gpu" and li >= 2:
                idx_src = LAYER_INDEX_SOURCE[li]
                assert idx_src is not None
                self.kv_cache._gathered_index_source = idx_src
                self.kv_cache._gathered_seq_step = self.kv_cache.seq_len

            is_dyn_idx = li in _DYNAMIC_INDEX_LAYERS
            p_slot = (li - 1) & 1
            c_slot = li & 1

            def _body_chain(_li: int = li, _dyn: bool = is_dyn_idx, _p: int = p_slot) -> None:
                if _li == 0:
                    self._s1_h_in.copy_(self._s1_emb_gpu.expand(1, 1, HC_MULT, D_HIDDEN))
                    self._run_s1_pre_attn_into_static(0, self._s1_h_in, self._s1_pre_mix_init)
                    self._run_s1_post_indexer_to_router_into_static(0, 0, self._s1_h_in)
                elif _li == 1:
                    # L0 writeback + Engram L1 ran in Python right before Stage 1, writing self._s1_h_in
                    self._run_s1_pre_attn_into_static(1, self._s1_h_in, self._pp_pre_f[0])
                    self._run_s1_post_indexer_to_router_into_static(1, 1, self._s1_h_in)
                elif _dyn:
                    # Prev writeback (+ Engram L14) + pre_attn + Compressor + Indexer ran right before this stage
                    self._run_s1_post_indexer_to_router_into_static(_li, _li, self._s1_h_in)
                else:
                    triton_hc_writeback_sum2_zerocopy_s1(
                        self._pp_h_mid[_p],
                        out_dev_u64,
                        self._s1_shared_gpu,
                        self._pp_post_f[_p],
                        self._pp_comb_f[_p],
                        out=self._s1_h_in,
                    )
                    if _li in (37, 38, 39):
                        off = (_li - 37) * D_HIDDEN
                        torch.mean(self._s1_h_in, dim=2, out=self._s1_dspark_h_tap[:, :, off : off + D_HIDDEN])
                    self._run_s1_pre_attn_into_static(_li, self._s1_h_in, self._pp_pre_f[_p])
                    self._run_s1_post_indexer_to_router_into_static(_li, _li, self._s1_h_in)

            warm_s.wait_stream(def_s)
            with torch.cuda.stream(warm_s):
                for _ in range(2):
                    _body_chain()
            def_s.wait_stream(warm_s)

            g_chain = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_chain, pool=self._graph_pool):
                _body_chain()

            seg = V14ChainedSegment(li, (), seg_type=SEG_NORMAL)
            seg.g_chain = g_chain
            seg.out_h_mid = self._pp_h_mid[c_slot]
            seg.out_post_f = self._pp_post_f[c_slot]
            seg.out_comb_f = self._pp_comb_f[c_slot]
            seg.out_normed_f = self._pp_normed_f[c_slot]
            segments.append(seg)

        # Capture `g_shared` (shared_expert + optional GPU hot hubs) for the active S=1 `k_eff`
        can_use_hubs, k_tuple = self._resolve_s1_gpu_hub_k_eff()
        self._sync_cpp_gpu_hub_mask(can_use_hubs)
        active_key: Tuple[int, ...] = k_tuple if can_use_hubs else ()
        active_sh_graphs = self._capture_shared_graphs_for_key(active_key, init_scratch=False)
        for li in range(NUM_LAYERS):
            segments[li].g_shared = active_sh_graphs[li]
        self._active_shared_key = active_key

        # Pre-capture elastic `k_eff` variants (`k=4` + configured `max_k`) when GPU hot hubs are active
        # so toggling `exact (k=6) <-> causal corridor (k=4 / k=6)` + 11L Parallel is an instant 0-ms pointer swap!
        par_keys: List[Tuple[int, ...]] = [active_key]
        if self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled:
            cand_k_vals = sorted({int(self._elastic_max_k), 3, 4, TOP_K_OFFICIAL})
            for kv in cand_k_vals:
                el_key = tuple(
                    max(1, min(TOP_K_OFFICIAL, kv, int(self.profile.k_max[li])))
                    for li in range(NUM_LAYERS)
                )
                if el_key not in self._shared_graphs_by_key:
                    self._capture_shared_graphs_for_key(el_key, init_scratch=False)
                if el_key not in par_keys:
                    par_keys.append(el_key)

        # Capture 9 Dynamic Stage Entry CUDA Graphs (`L1, 2, 8, 14, 20, 24, 28, 32, 36`):
        # Eliminates ~6-8 ms/tok of eager Python/Triton dispatch at stage boundaries (100% bit-exact!).
        self._g_dyn_entry = {}
        for _, (seg_lo_d, _) in enumerate(V41_STAGE_RANGES):
            if seg_lo_d <= 0:
                continue
            li_d = int(seg_lo_d)
            p_slot_d = (li_d - 1) & 1
            is_eng_d = li_d in _ENGRAM_LAYER_SET
            eng_slot_d = ENGRAM_LAYER_TO_SLOT[li_d] if is_eng_d else -1
            is_idx_d = li_d in _DYNAMIC_INDEX_LAYERS

            def _body_dyn_entry(
                _li: int = li_d,
                _p: int = p_slot_d,
                _is_eng: bool = is_eng_d,
                _eslot: int = eng_slot_d,
                _is_idx: bool = is_idx_d,
            ) -> None:
                triton_hc_writeback_sum2_zerocopy_s1(
                    self._pp_h_mid[_p],
                    out_dev_u64,
                    self._s1_shared_gpu,
                    self._pp_post_f[_p],
                    self._pp_comb_f[_p],
                    out=self._s1_h_in,
                )
                if _is_eng:
                    self.engram.run_gpu_s1_for_graph(_eslot, self._s1_h_in)
                if _is_idx:
                    self._run_s1_pre_attn_into_static(_li, self._s1_h_in, self._pp_pre_f[_p])

            warm_s.wait_stream(def_s)
            with torch.cuda.stream(warm_s):
                for _ in range(2):
                    _body_dyn_entry()
            def_s.wait_stream(warm_s)

            g_de = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_de, pool=self._graph_pool):
                _body_dyn_entry()
            self._g_dyn_entry[li_d] = g_de

        # Optional: Capture 2-Graph Split (`g_par_prep` + `g_par_attn_shared` on `def_s`) for high-cosine `L15..L38`
        # enabling true hardware-overlapped `GPU Attn || CPU MoE` with 0-ms toggle back to `SEG_NORMAL`!
        if self.par_comp is not None and self._par_layers:
            assert self._x_mapped is not None and self._idx_mapped is not None and self._sc_mapped is not None
            pc = self.par_comp
            for li in self._par_layers:
                if self.kv_cache.tier_mode != "gpu" and li >= 2:
                    idx_src = LAYER_INDEX_SOURCE[li]
                    assert idx_src is not None
                    self.kv_cache._gathered_index_source = idx_src
                    self.kv_cache._gathered_seq_step = self.kv_cache.seq_len
                p_slot = (li - 1) & 1
                is_dyn_par = li in _DYNAMIC_INDEX_LAYERS

                def _body_par_prep(_li: int = li, _p: int = p_slot, _dyn_p: bool = is_dyn_par) -> None:
                    if not _dyn_p:
                        triton_hc_writeback_sum2_zerocopy_s1(
                            self._pp_h_mid[_p],
                            out_dev_u64,
                            self._s1_shared_gpu,
                            self._pp_post_f[_p],
                            self._pp_comb_f[_p],
                            out=self._s1_h_in,
                        )
                        if _li in (37, 38, 39):
                            off = (_li - 37) * D_HIDDEN
                            torch.mean(self._s1_h_in, dim=2, out=self._s1_dspark_h_tap[:, :, off : off + D_HIDDEN])
                        self._run_s1_pre_attn_hc_only(_li, self._s1_h_in, self._pp_pre_f[_p])
                    ly_p = self.layers[_li]
                    compute_hc_comb_x_stale_s1_into(
                        self._s1_h_in,
                        self._s1_pre_a,
                        self._s1_comb_a,
                        ly_p.ffn_norm_w,
                        pc._x_stale_slot,
                        rms_eps=RMS_NORM_EPS,
                    )
                    x_hat = pc.predict_s1_for_graph(_li, pc._x_stale_slot)
                    triton_router_v41_linear_topk6_s1(
                        x_hat,
                        ly_p.gate.weight,
                        ly_p.gate.bias,
                        mask=self._graph_mask_bufs[_li],
                        top_k=TOP_K_OFFICIAL,
                        gate_temp=ly_p.gate.gate_temp,
                        out_idx=self._rt_idx_gpu,
                        out_sc=self._rt_sc_gpu,
                        logits_buf=self._s1_router_logits,
                        normalize=False,
                        cov_mass_out=self._corridor_raw_mass_gpu[_li : _li + 1],
                        cov_hits_out=self._corridor_raw_hits_gpu[_li : _li + 1],
                    )
                    launch_zc_store_x_idx_sc_s1(
                        x_hat.view(D_HIDDEN),
                        self._rt_idx_gpu,
                        self._rt_sc_gpu,
                        self._x_mapped.dev_ptr,
                        self._idx_mapped.dev_ptr,
                        self._sc_mapped.dev_ptr,
                        TOP_K_OFFICIAL,
                    )
                    launch_write_flag_s1(self._flag_mapped.dev_ptr, _li, self._s1_seq_gpu)

                warm_s.wait_stream(def_s)
                with torch.cuda.stream(warm_s):
                    for _ in range(2):
                        _body_par_prep()
                def_s.wait_stream(warm_s)

                g_pp = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_pp, pool=self._graph_pool):
                    _body_par_prep()
                self._par_graphs_prep[li] = g_pp

            for pkey in par_keys:
                hubs_p = (
                    self.gpu_hot_hubs
                    if (pkey and self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled)
                    else None
                )
                attn_map: Dict[int, torch.cuda.CUDAGraph] = {}
                for li in self._par_layers:
                    if self.kv_cache.tier_mode != "gpu" and li >= 2:
                        idx_src = LAYER_INDEX_SOURCE[li]
                        assert idx_src is not None
                        self.kv_cache._gathered_index_source = idx_src
                        self.kv_cache._gathered_seq_step = self.kv_cache.seq_len
                    c_slot = li & 1
                    gsh_p = self.gpu_shared_experts[li]
                    use_hub_p = bool(hubs_p is not None and (hubs_p.dynamic_swap_enabled or hubs_p._layer_hub_counts[li] > 0))
                    k_p = int(pkey[li]) if use_hub_p else 0
                    is_dyn_par_a = li in _DYNAMIC_INDEX_LAYERS

                    def _body_par_attn_sh(
                        _li: int = li,
                        _c: int = c_slot,
                        _gsh: GpuSharedExpertV8 = gsh_p,
                        _uh: bool = use_hub_p,
                        _k: int = k_p,
                        _dyn_p: bool = is_dyn_par_a,
                    ) -> None:
                        if not _dyn_p:
                            self._run_s1_pre_attn_body_after_hc(_li)
                        self._run_s1_post_indexer_to_router_into_static(_li, _li, self._s1_h_in, run_router=False)
                        nf_1d = self._pp_normed_f[_c].view(D_HIDDEN)
                        sh_out_1d = self._s1_shared_gpu.view(D_HIDDEN)
                        _gsh.forward_s1_into(nf_1d, self._s1_shared_act_f32, sh_out_1d)
                        if _uh:
                            assert hubs_p is not None
                            hubs_p.forward_layer_s1_into(
                                nf_1d,
                                self._rt_idx_gpu,
                                self._rt_sc_gpu,
                                _li,
                                sh_out_1d,
                                k_eff=_k,
                                accumulate=True,
                                normalize_weights=True,
                                routed_scaling_factor=ROUTED_SCALING_FACTOR,
                            )
                        pc.update_dx_s1_for_graph(_li, self._pp_normed_f[_c])

                    warm_s.wait_stream(def_s)
                    with torch.cuda.stream(warm_s):
                        for _ in range(2):
                            _body_par_attn_sh()
                    def_s.wait_stream(warm_s)

                    g_pa = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_pa, pool=self._shared_graph_pool):
                        _body_par_attn_sh()
                    attn_map[li] = g_pa
                self._par_graphs_attn_by_key[pkey] = attn_map

        # Capture `g_tail` (L39 writeback + final HC collapse + RMSNorm + optional mixed LM Head & argmax)
        last_slot = (NUM_LAYERS - 1) & 1
        do_lm_in_tail = bool(self.profile.lm_head_in_tail and self.lm_head_mixed is not None and self._s1_logits_gpu is not None)

        def _body_tail() -> None:
            triton_hc_writeback_sum2_zerocopy_s1(
                self._pp_h_mid[last_slot],
                out_dev_u64,
                self._s1_shared_gpu,
                self._pp_post_f[last_slot],
                self._pp_comb_f[last_slot],
                out=self._s1_h_fin,
            )
            h_col = triton_hc_collapse_v41(self._s1_h_fin, self._pp_pre_f[last_slot])
            triton_rmsnorm(h_col, self.final_norm_w, eps=RMS_NORM_EPS, out=self._s1_h_normed)
            if do_lm_in_tail:
                assert self.lm_head_mixed is not None and self._s1_logits_gpu is not None
                self.lm_head_mixed(self._s1_h_normed, out=self._s1_logits_gpu)
                self._s1_next_tok_gpu.copy_(
                    torch.argmax(self._s1_logits_gpu[0, -1], dim=-1, keepdim=True).to(torch.int32)
                )
                self._next_tok_pin.copy_(self._s1_next_tok_gpu, non_blocking=True)

        warm_s.wait_stream(def_s)
        with torch.cuda.stream(warm_s):
            for _ in range(2):
                _body_tail()
        def_s.wait_stream(warm_s)

        g_tail = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_tail, pool=self._graph_pool):
            _body_tail()

        self._segments = segments
        self._g_tail = g_tail
        self.kv_cache.reset()
        if self.par_comp is not None:
            self.par_comp.reset_state()
        torch.cuda.synchronize()
        self._s1_graphs_captured = True
        self._captured_graph_sig = sig
        self._sync_native_plan_to_cpp()
        return (time.perf_counter() - t0) * 1000.0

    # ========================================================================
    # LM HEAD EVALUATION (MIXED GPU FP32 OR EXACT CPU BF16->FP32)
    # ========================================================================

    @torch.no_grad()
    def run_lm_head(
        self,
        h_normed_gpu: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute exact FP32 logits `[..., 129280]` from final normalized hidden states."""
        if self.lm_head_mixed is not None:
            return self.lm_head_mixed(h_normed_gpu, out=out)
        assert self.lm_head_bf16_cpu is not None, "Neither lm_head_mixed nor lm_head_bf16_cpu is loaded"
        orig_shape = h_normed_gpu.shape
        x2d_cpu = h_normed_gpu.reshape(-1, D_HIDDEN).detach().to(device="cpu", dtype=torch.float32)
        n_tok = int(x2d_cpu.shape[0])
        logits_cpu = torch.empty((n_tok, VOCAB_SIZE), dtype=torch.float32)
        chunk = 8192
        for r0 in range(0, VOCAB_SIZE, chunk):
            r1 = min(VOCAB_SIZE, r0 + chunk)
            logits_cpu[:, r0:r1] = F.linear(x2d_cpu, self.lm_head_bf16_cpu[r0:r1].float())
        res = logits_cpu.view(*orig_shape[:-1], VOCAB_SIZE).to(device=h_normed_gpu.device, non_blocking=(self.gpu.type == "cuda"))
        if out is not None:
            out.copy_(res)
            return out
        return res

    # ========================================================================
    # FAST S=1 DECODE PATH (10-STAGE CUDA-GRAPH + EAGER TRITON/C++ DIRECT)
    # ========================================================================

    def _gather_step_rope_s1(self) -> None:
        if HAS_TRITON and self.gpu.type == "cuda":
            _gather_rope_4x_s1_kernel[(1,)](
                self.rope_cos["local"],
                self.rope_sin["local"],
                self.rope_cos["yarn"],
                self.rope_sin["yarn"],
                self.kv_cache.gpu_meta,
                self._s1_rope_4x,
                HALF_R=QK_ROPE_DIM // 2,
                num_warps=1,
            )
            return
        pos = int(self.kv_cache.get_seq_length())
        self._s1_rope_4x[0].copy_(self.rope_cos["local"][pos])
        self._s1_rope_4x[1].copy_(self.rope_sin["local"][pos])
        self._s1_rope_4x[2].copy_(self.rope_cos["yarn"][pos])
        self._s1_rope_4x[3].copy_(self.rope_sin["yarn"][pos])

    def _prepare_s1_token_inputs(self, input_ids: Optional[torch.Tensor], token_id_int: Optional[int], past_seen: int) -> Tuple[int, int]:
        """Stage token embedding, KV metadata, RoPE step slice, and async Engram NVMe prefetch BEFORE L0."""
        tok_int = int(token_id_int) if token_id_int is not None else int(input_ids[0, 0].item())  # type: ignore[index]

        self._token_seq += 1
        if self._token_seq >= 2_000_000_000:
            self._token_seq = 1
            if self._flag_mapped is not None:
                self._flag_mapped.zero()
        t_seq = self._token_seq

        if past_seen == 0 and self.engram.hash_state.seq_pos != 0:
            self.engram.reset(batch_size=1)

        # Fire async Windows IOCP NVMe Engram prefetch for BOTH L1 & L14 BEFORE L0 starts!
        self.engram.prefetch_s1(t_seq, tok_int, is_valid=True)

        # Zero-roundtrip CPU -> Pinned -> GPU embedding copy
        self._emb_cpu_pin.copy_(self._emb_w_cpu[tok_int])
        self._s1_emb_gpu.view(D_HIDDEN).copy_(self._emb_cpu_pin, non_blocking=(self.gpu.type == "cuda"))

        # Single non-blocking H2D for KV meta (`[past_seen, slide_len, c_r2, c_r1]`) + `t_seq`
        mv = self._meta_cview
        mv[0] = past_seen
        mv[1] = min(SLIDING_WINDOW, past_seen + 1)
        mv[2] = (past_seen + 1) // 2
        mv[3] = past_seen + 1
        mv[4] = t_seq
        non_blk = self.gpu.type == "cuda"
        self.kv_cache.gpu_meta.copy_(self._meta_host_pin[:4], non_blocking=non_blk)
        self._s1_seq_gpu.copy_(self._meta_host_pin[4:5], non_blocking=non_blk)
        self._gather_step_rope_s1()
        return tok_int, t_seq

    def _run_dynamic_stage_entry_s1(self, li: int, past_seen: int, t_seq: int, p_on: bool) -> None:
        """Run dynamic boundary work right before Stage `li` (`L1`, `L2, 8, 14, 20, 24, 28, 32, 36`)."""
        assert self._out_mapped is not None
        g_de = self._g_dyn_entry.get(li)
        if g_de is not None:
            is_eng = li in _ENGRAM_LAYER_SET
            eng_valid = True
            if is_eng:
                te0 = time.perf_counter() if p_on else 0.0
                eng_slot = ENGRAM_LAYER_TO_SLOT[li]
                eng_valid = self.engram.prepare_host_s1(eng_slot, t_seq)
                if eng_valid:
                    self.engram._gpu_emb_s1.copy_(self.engram._host_emb_s1[eng_slot], non_blocking=True)
                if p_on:
                    self.prof.engram_wait_ms += (time.perf_counter() - te0) * 1000.0
            if eng_valid:
                g_de.replay()
                if li not in _DYNAMIC_INDEX_LAYERS:
                    return
                ly = self.layers[li]
                freqs_yarn = (self.rope_cos["yarn"], self.rope_sin["yarn"])
                if ly.is_kv_source:
                    assert ly.comp_wkv is not None and ly.comp_norm is not None
                    run_compressor_step(
                        layer_id=li,
                        x=self._s1_normed_a,
                        cache=self.kv_cache,
                        start_pos=past_seen,
                        wkv_weight=ly.comp_wkv,
                        norm_weight=ly.comp_norm,
                        freqs_cis_comp=freqs_yarn,
                        wgate_weight=ly.comp_wgate,
                        wk_weight=ly.idx_wk,
                        k_norm_weight=ly.idx_k_norm,
                        store_ckv=True,
                    )
                # Exact bit-identical shortcut: L24/28/32/36 share L20's ratio=1 bank; when c_len <= 512 on GPU,
                # L20 already wrote exact `[0..past_seen, -1..]` into `cur_topk_idxs_s1`!
                if li in (24, 28, 32, 36) and self.kv_cache.tier_mode == "gpu" and (past_seen + 1) <= 512:
                    return
                assert ly.idx_wq_b is not None and ly.idx_weights_proj is not None
                run_indexer_step(
                    layer_id=li,
                    x=self._s1_normed_a,
                    qr=self._s1_qr,
                    cache=self.kv_cache,
                    start_pos=past_seen,
                    wq_b=ly.idx_wq_b,
                    weights_proj=ly.idx_weights_proj,
                    freqs_cis_comp=freqs_yarn,
                    pad_s1_to_topk=True,
                )
                if self.kv_cache.tier_mode != "gpu" and ((past_seen + 1) // ly.compress_ratio) == 0:
                    self.kv_cache._gathered_remapped_idxs_s1.fill_(-1)
                    self.kv_cache._gathered_index_source = li
                    self.kv_cache._gathered_seq_step = past_seen
                return

        prev_li = li - 1
        p_slot = prev_li & 1

        # Complete previous layer's HC writeback into static `self._s1_h_in`
        triton_hc_writeback_sum2_zerocopy_s1(
            self._pp_h_mid[p_slot],
            self._out_mapped.dev_ptr,
            self._s1_shared_gpu,
            self._pp_post_f[p_slot],
            self._pp_comb_f[p_slot],
            out=self._s1_h_in,
        )

        # Engram L1 (slot 0) or L14 (slot 1): lock-free wait + 12 KiB H2D + wkv + signed-sqrt gate
        if li in _ENGRAM_LAYER_SET:
            te0 = time.perf_counter() if p_on else 0.0
            self.engram.apply_layer_s1(ENGRAM_LAYER_TO_SLOT[li], t_seq, self._s1_h_in, inplace=True)
            if p_on:
                self.prof.engram_wait_ms += (time.perf_counter() - te0) * 1000.0

        # L1 has no Compressor/Indexer — its full attention runs inside Stage 1's CUDA Graph
        if li not in _DYNAMIC_INDEX_LAYERS:
            return

        # Dynamic Compressor + Indexer pre-step (`L2, 8, 14, 20, 24, 28, 32, 36`)
        ly = self.layers[li]
        self._run_s1_pre_attn_into_static(li, self._s1_h_in, self._pp_pre_f[p_slot])
        freqs_yarn = (self.rope_cos["yarn"], self.rope_sin["yarn"])

        if ly.is_kv_source:
            assert ly.comp_wkv is not None and ly.comp_norm is not None
            run_compressor_step(
                layer_id=li,
                x=self._s1_normed_a,
                cache=self.kv_cache,
                start_pos=past_seen,
                wkv_weight=ly.comp_wkv,
                norm_weight=ly.comp_norm,
                freqs_cis_comp=freqs_yarn,
                wgate_weight=ly.comp_wgate,
                wk_weight=ly.idx_wk,
                k_norm_weight=ly.idx_k_norm,
                store_ckv=True,
            )

        assert ly.idx_wq_b is not None and ly.idx_weights_proj is not None
        run_indexer_step(
            layer_id=li,
            x=self._s1_normed_a,
            qr=self._s1_qr,
            cache=self.kv_cache,
            start_pos=past_seen,
            wq_b=ly.idx_wq_b,
            weights_proj=ly.idx_weights_proj,
            freqs_cis_comp=freqs_yarn,
            pad_s1_to_topk=True,
        )
        # Ensure 1M tiered remap buffer is cleared when no complete compressed groups exist yet (pos=0, r=2)
        if self.kv_cache.tier_mode != "gpu" and ((past_seen + 1) // ly.compress_ratio) == 0:
            self.kv_cache._gathered_remapped_idxs_s1.fill_(-1)
            self.kv_cache._gathered_index_source = li
            self.kv_cache._gathered_seq_step = past_seen

    def _run_cpp_stage_with_miss_loop(
        self,
        seg_lo: int,
        seg_hi: int,
        tail_exec_ptr: int,
        t_seq: int,
        sync_tail: bool,
        p_on: bool,
        t_arr: Any,
        resume_first_only: bool = False,
    ) -> None:
        """Execute contiguous C++ segment range `[seg_lo .. seg_hi]` with cold-miss retry handling
        and zero-copy Intra-Layer Queue Main RAM slab slot handoff."""
        ce = self.cpu_engine
        ec = self.expert_cache
        is_slab = isinstance(ec, DiskBackedSlabCache)
        is_zero_miss_fast_pass = bool(
            self._resident_corridor_mask_active
            or (
                self._elastic_enabled
                and self._elastic_min_k == 0
                and self._elastic_edge_top_n == 0
                and self._elastic_mid_top_n == 0
                and self._elastic_mass_floor <= 0.0
            )
        )
        ilq_zc_active = bool(
            is_slab
            and (not is_zero_miss_fast_pass)
            and hasattr(ce, "get_intra_layer_queue")
            and ce.get_intra_layer_queue()
            and hasattr(ce, "is_lookahead_initialized")
            and ce.is_lookahead_initialized()
        )
        if is_slab and (not ilq_zc_active) and ec._ilq_owned_bufs:
            ec.reclaim_ilq_free_slots()
        stage_fmts = (
            {int(ec.layer_fmt_map.get(li_s, FMT_MXFP4_RAW)) for li_s in range(seg_lo, seg_hi + 1)}
            if ilq_zc_active
            else ()
        )

        self._set_cpp_stage_header(seg_hi + 1, tail_exec_ptr)
        start_seg = seg_lo
        resume_cpu = 1 if resume_first_only else 0
        stage_layers = max(1, int(seg_hi) - int(seg_lo) + 1)
        ilq_zc_target = min(20, stage_layers * 3 + 2)
        while True:
            if ilq_zc_active:
                ec.replenish_ilq_free_slots(stage_fmts, target_count=ilq_zc_target)
            rc = int(
                ce.lib.em_run_all_segments_s1(
                    start_seg,
                    resume_cpu,
                    t_seq,
                    float(self.profile.adapt_tau),
                    float(self.profile.adapt_r_min),
                    int(self.sync_mode),
                    int(self.h2d_mode),
                    1 if (tail_exec_ptr != 0 and (sync_tail or p_on or not self.profile.lm_head_in_tail)) else 0,
                    0,  # prefetch_l3_mode = 0
                    t_arr,
                    ce._c_eff_k,
                )
            )
            if ilq_zc_active:
                ec.commit_ilq_promoted_slots()
            if rc == 0:
                if is_slab and self._lookahead_ready and hasattr(ce, "drain_lookahead_hits"):
                    la_hits = ce.drain_lookahead_hits()
                    if la_hits:
                        ec.promote_from_lookahead_hits(la_hits)
                return
            if rc <= -1000:
                raise RuntimeError(f"em_run_all_segments_s1 CUDA error rc={rc} (stage {seg_lo}..{seg_hi})")
            miss_seg = (-rc) - 1
            li = miss_seg
            k_chk = int(self.profile.k_max[li])
            idx_v = self._idx_mapped_cview
            t_dk0 = time.perf_counter()
            valid_e = sorted({idx_v[j] for j in range(k_chk) if 0 <= idx_v[j] < NUM_EXPERTS})
            if valid_e:
                ec.fetch_layer_experts(li, valid_e)
            if p_on:
                self.prof.disk_fetch_ms += (time.perf_counter() - t_dk0) * 1000.0
            start_seg = miss_seg
            resume_cpu = 1

    def _run_s1_cpu_layer_eager(
        self,
        li: int,
        t_seq: int,
        p_on: bool,
        t_arr: Any,
        ablated_set: Optional[Set[int]] = None,
        gpu_hub_k_eff: int = 0,
    ) -> None:
        """Run one S=1 CPU routed MoE layer in eager Mode B while honoring C++ elastic routing,
        GPU hot-hub split, lookahead staging, zero-ablation, and `get_last_routing(40)`."""
        ce = self.cpu_engine
        assert self._shared_stream is not None and self._d2h_event is not None and self._shared_done_ev is not None
        def_s = torch.cuda.current_stream(self.gpu)
        sh_s = self._shared_stream
        c_slot = li & 1
        gsh = self.gpu_shared_experts[li]
        hubs = self.gpu_hot_hubs if (gpu_hub_k_eff > 0 and self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled) else None
        nf_1d = self._pp_normed_f[c_slot].view(D_HIDDEN)
        sh_out_1d = self._s1_shared_gpu.view(D_HIDDEN)

        # If per-call `ablate_map` is NOT overriding C++'s ablation mask and CUDA mapped path is active,
        # delegate straight to C++ `em_run_all_segments_s1(start_seg=li, n_segs=li+1, resume_cpu_first=1)`
        # so ALL C++ elastic routing, lookahead staging, `g_ablate_mask`, `g_gpu_hub_mask`, and `get_last_routing` run natively!
        if self.gpu.type == "cuda" and ce.cudart_ready and ablated_set is None:
            if self._mode_b_plan_synced_engine is not ce:
                self._sync_mode_b_plan_to_cpp()
            self._d2h_event.record(def_s)
            with torch.cuda.stream(sh_s):
                sh_s.wait_event(self._d2h_event)
                gsh.forward_s1_into(nf_1d, self._s1_shared_act_f32, sh_out_1d)
                if hubs is not None:
                    hubs.forward_layer_s1_into(
                        nf_1d,
                        self._rt_idx_gpu,
                        self._rt_sc_gpu,
                        li,
                        sh_out_1d,
                        k_eff=gpu_hub_k_eff,
                        accumulate=True,
                        normalize_weights=True,
                        routed_scaling_factor=ROUTED_SCALING_FACTOR,
                    )
                self._shared_done_ev.record(sh_s)
            self._d2h_event.synchronize()
            self._run_cpp_stage_with_miss_loop(
                seg_lo=li,
                seg_hi=li,
                tail_exec_ptr=0,
                t_seq=t_seq,
                sync_tail=False,
                p_on=p_on,
                t_arr=t_arr,
                resume_first_only=True,
            )
            self._last_routing_from_cpp = True
            return

        # Pure-Python / per-call `ablate_map` / CPU-only fallback honoring exact textbook Zero-Ablation
        self._x_cpu_pin[0].copy_(nf_1d, non_blocking=(self.gpu.type == "cuda"))
        self._idx_cpu_pin[0].copy_(self._rt_idx_gpu, non_blocking=(self.gpu.type == "cuda"))
        self._sc_cpu_pin[0].copy_(self._rt_sc_gpu, non_blocking=(self.gpu.type == "cuda"))

        k_use = gpu_hub_k_eff if gpu_hub_k_eff > 0 else int(self.profile.k_max[li])
        if self.gpu.type == "cuda":
            self._d2h_event.record(def_s)
            with torch.cuda.stream(sh_s):
                sh_s.wait_event(self._d2h_event)
                gsh.forward_s1_into(nf_1d, self._s1_shared_act_f32, sh_out_1d)
                if hubs is not None:
                    hubs.forward_layer_s1_into(
                        nf_1d,
                        self._rt_idx_gpu,
                        self._rt_sc_gpu,
                        li,
                        sh_out_1d,
                        k_eff=k_use,
                        accumulate=True,
                        normalize_weights=True,
                        routed_scaling_factor=ROUTED_SCALING_FACTOR,
                    )
                self._shared_done_ev.record(sh_s)
            self._d2h_event.synchronize()
        else:
            sh_out = gsh.forward_batch(self._pp_normed_f[c_slot])
            self._s1_shared_gpu.copy_(sh_out)

        br1, br2 = self._get_layer_betas(li)
        idx_list = [int(self._idx_cview[j]) for j in range(k_use)]
        sc_list = [float(self._sc_cview[j]) for j in range(k_use)]
        gpu_hub_set = self._gpu_hub_sets[li] if (hubs is not None and self._gpu_hub_mask_active) else ()

        full_denom = sum(sc_list) + 1e-20
        kept_idx: List[int] = []
        kept_sc: List[float] = []
        for e, s_val in zip(idx_list, sc_list):
            if 0 <= e < NUM_EXPERTS and (ablated_set is None or e not in ablated_set) and (e not in gpu_hub_set):
                kept_idx.append(e)
                kept_sc.append(s_val)

        if not kept_idx:
            self._out_cpu_pin.zero_()
            eff_k = 0
        else:
            kept_denom = sum(kept_sc) + 1e-20
            eff_r_scale = ROUTED_SCALING_FACTOR * (kept_denom / full_denom)
            idx_t = torch.tensor(kept_idx, dtype=torch.int32)
            sc_t = torch.tensor(kept_sc, dtype=torch.float32)
            rc, _ = ce.run_s1_direct(
                li,
                self._x_cpu_pin[0],
                idx_t,
                sc_t,
                self._out_cpu_pin[0],
                k_use=len(kept_idx),
                r_scale=eff_r_scale,
                is_hash=False,
                swiglu_limit=SWIGLU_LIMIT,
                beta_r_s1=br1,
                beta_r_s2=br2,
            )
            if rc != 0:
                t_dk0 = time.perf_counter()
                self.expert_cache.fetch_layer_experts(li, sorted(set(kept_idx)))
                if p_on:
                    self.prof.disk_fetch_ms += (time.perf_counter() - t_dk0) * 1000.0
                rc2, _ = ce.run_s1_direct(
                    li,
                    self._x_cpu_pin[0],
                    idx_t,
                    sc_t,
                    self._out_cpu_pin[0],
                    k_use=len(kept_idx),
                    r_scale=eff_r_scale,
                    is_hash=False,
                    swiglu_limit=SWIGLU_LIMIT,
                    beta_r_s1=br1,
                    beta_r_s2=br2,
                )
                if rc2 != 0:
                    raise RuntimeError(f"S=1 direct MoE still missed after fetch at L{li}: eids={kept_idx}")
            eff_k = len(kept_idx)

        ws = sum(abs(v) for v in kept_sc) + 1e-8
        for e, s_val in zip(kept_idx, kept_sc):
            self._last_routing_py.append([li, e, round(abs(s_val) / ws, 4)])
        self._last_routing_from_cpp = False
        ce._c_eff_k[0] += eff_k
        ce._c_eff_k[1] += 1

        if self._out_mapped is not None:
            ctypes.memmove(self._out_mapped.host_ptr, int(self._out_cpu_pin.data_ptr()), D_HIDDEN * 2)
        else:
            self._mlp_gpu_buf.copy_(self._out_cpu_pin, non_blocking=(self.gpu.type == "cuda"))
        if self.gpu.type == "cuda":
            def_s.wait_event(self._shared_done_ev)

    @torch.no_grad()
    def forward_s1_fast(
        self,
        input_ids: Optional[torch.Tensor] = None,
        cache: Optional[V41SharedKVCache] = None,
        token_id_int: Optional[int] = None,
        sync_tail: bool = True,
        ablate_map: Optional[Any] = None,
        max_layer: Optional[int] = None,
    ) -> Tuple[torch.Tensor, V41SharedKVCache]:
        """Ultra-fast `S=1` decode path supporting BOTH 10-stage CUDA-Graph orchestration AND direct Triton+C++ S=1.

        Overlaps Engram L1/L14 Windows IOCP NVMe reads behind L0/L1..L13 compute and natively honors
        C++ elastic routing, lookahead prefetch + LRU hit promotion, pure zero-ablation, and routing traces.
        """
        kv_cache = self.kv_cache if cache is None else cache
        if kv_cache is not self.kv_cache or self.gpu.type != "cuda" or not HAS_TRITON:
            assert input_ids is not None or token_id_int is not None
            inp = (
                input_ids
                if input_ids is not None
                else torch.tensor([[int(token_id_int)]], dtype=torch.long, device=self.gpu)
            )
            return self._forward_batch_exact(
                inp, cache=kv_cache, return_all_logits=False, max_layer=max_layer, ablate_map=ablate_map
            )

        prof = self.prof
        p_on = prof.enabled
        t_tot0 = time.perf_counter() if p_on else 0.0

        past_seen = kv_cache.get_seq_length()
        if past_seen >= kv_cache.seq_cap:
            raise ValueError(f"KV cache capacity reached: past_seen={past_seen} >= seq_cap={kv_cache.seq_cap}")
        if past_seen >= self.max_pos_cache:
            self.expand_rope_table(min(kv_cache.seq_cap, max(past_seen + 1024, self.max_pos_cache * 2)))

        ce = self.cpu_engine
        extra_abl = _normalize_ablate_map(ablate_map)
        merged_abl = _merge_ablation_maps(self._ablate_pairs, extra_abl)
        temp_cpp_abl = bool(extra_abl) and ce.cudart_ready
        last_li = NUM_LAYERS if max_layer is None else min(NUM_LAYERS, int(max_layer))

        use_graph_mode = (
            self.use_cuda_graphs
            and ce.cudart_ready
            and self._all_layers_normal()
            and (last_li == NUM_LAYERS)
            and (self.layer_tap_fn is None)
            and (not self._has_active_surgery_hook())
        )

        if use_graph_mode:
            if (not self._s1_graphs_captured) or (self._graph_signature(self.profile) != self._captured_graph_sig):
                # Capture graphs only if cache is empty; otherwise fall back to Mode B to avoid wiping live KV!
                if past_seen == 0:
                    self.capture_s1_chained_graphs(force=True)
                else:
                    use_graph_mode = False
            elif self._plan_synced_engine is not ce:
                self._sync_native_plan_to_cpp()

        # Synchronize GPU hot-hub `k_eff`, C++ skip mask, and `g_shared` variant cleanly (zero KV wipe!)
        can_use_hubs, s1_hub_k_tuple = self._ensure_s1_shared_graphs_for_current_mode()

        self._sync_graph_masks()
        _, t_seq = self._prepare_s1_token_inputs(input_ids, token_id_int, past_seen)

        t_arr = ce._c_timings if p_on else ce._null_timings
        if p_on:
            for i in range(6):
                ce._c_timings[i] = 0.0
        ce._c_eff_k[0] = 0
        ce._c_eff_k[1] = 0

        temp_hub_abl = bool(extra_abl) and self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled
        if temp_cpp_abl or temp_hub_abl:
            temp_pairs = [(li_a, ei_a) for li_a, s_a in merged_abl.items() for ei_a in s_a]
            if temp_cpp_abl:
                ce.set_ablation_mask(temp_pairs)
            if temp_hub_abl:
                assert self.gpu_hot_hubs is not None
                self.gpu_hot_hubs.set_ablation_mask(temp_pairs)

        try:
            if use_graph_mode:
                # ================================================================
                # MODE A: 10-STAGE CHAINED CUDA-GRAPH + C++ ORCHESTRATOR
                #   - Stage 0 triggers `submit_token_start` & clears `g_v20_last_k` ONCE
                #   - Stages 1..9 preserve `la_tok_id` & accumulate `g_v20_last_idx[0..39]`
                # ================================================================
                for st_idx, (seg_lo, seg_hi) in enumerate(V41_STAGE_RANGES):
                    if seg_lo > 0:
                        self._run_dynamic_stage_entry_s1(seg_lo, past_seen, t_seq, p_on)
                    is_last_stage = (st_idx == len(V41_STAGE_RANGES) - 1)
                    tail_ptr = self._g_tail_exec_ptr if is_last_stage else 0
                    self._run_cpp_stage_with_miss_loop(
                        seg_lo=seg_lo,
                        seg_hi=seg_hi,
                        tail_exec_ptr=tail_ptr,
                        t_seq=t_seq,
                        sync_tail=sync_tail,
                        p_on=p_on,
                        t_arr=t_arr,
                        resume_first_only=False,
                    )

                self._last_routing_from_cpp = True
                do_lm_in_tail = bool(self.profile.lm_head_in_tail and self._s1_logits_gpu is not None)
                logits_out = self._s1_logits_gpu if do_lm_in_tail else self.run_lm_head(self._s1_h_normed)
            else:
                # ================================================================
                # MODE B: DIRECT EAGER TRITON + C++ S=1 FAST LOOP
                #   - Zero graph capture; supports `use_cuda_graphs=False`, `ablate_map`,
                #     `max_layer < 40`, `layer_tap_fn`, and `ROUTED_SKIP` / `FULL_SKIP`
                # ================================================================
                self._last_routing_py = []
                freqs_yarn = (self.rope_cos["yarn"], self.rope_sin["yarn"])
                modes = self.profile.layer_modes

                self._s1_h_in.copy_(self._s1_emb_gpu.expand(1, 1, HC_MULT, D_HIDDEN))
                cur_pre = self._s1_pre_mix_init

                for li in range(last_li):
                    if li in _ENGRAM_LAYER_SET:
                        te0 = time.perf_counter() if p_on else 0.0
                        self.engram.apply_layer_s1(ENGRAM_LAYER_TO_SLOT[li], t_seq, self._s1_h_in, inplace=True)
                        if p_on:
                            prof.engram_wait_ms += (time.perf_counter() - te0) * 1000.0

                    l_mode = modes[li]
                    if l_mode == "FULL_SKIP":
                        if self.layer_tap_fn is not None:
                            self.layer_tap_fn(li, self._s1_h_in)
                        if self._surgery_steer is not None:
                            self._apply_surgery_steer_inplace(li, self._s1_h_in)
                        continue

                    ly = self.layers[li]
                    c_slot = li & 1
                    if li in (37, 38, 39):
                        off = (li - 37) * D_HIDDEN
                        torch.mean(self._s1_h_in, dim=2, out=self._s1_dspark_h_tap[:, :, off : off + D_HIDDEN])
                    self._run_s1_pre_attn_into_static(li, self._s1_h_in, cur_pre)

                    if ly.is_kv_source:
                        assert ly.comp_wkv is not None and ly.comp_norm is not None
                        run_compressor_step(
                            layer_id=li,
                            x=self._s1_normed_a,
                            cache=kv_cache,
                            start_pos=past_seen,
                            wkv_weight=ly.comp_wkv,
                            norm_weight=ly.comp_norm,
                            freqs_cis_comp=freqs_yarn,
                            wgate_weight=ly.comp_wgate,
                            wk_weight=ly.idx_wk,
                            k_norm_weight=ly.idx_k_norm,
                            store_ckv=True,
                        )
                    if ly.is_index_source:
                        assert ly.idx_wq_b is not None and ly.idx_weights_proj is not None
                        run_indexer_step(
                            layer_id=li,
                            x=self._s1_normed_a,
                            qr=self._s1_qr,
                            cache=kv_cache,
                            start_pos=past_seen,
                            wq_b=ly.idx_wq_b,
                            weights_proj=ly.idx_weights_proj,
                            freqs_cis_comp=freqs_yarn,
                            pad_s1_to_topk=True,
                        )
                        if kv_cache.tier_mode != "gpu" and ((past_seen + 1) // ly.compress_ratio) == 0:
                            kv_cache._gathered_remapped_idxs_s1.fill_(-1)
                            kv_cache._gathered_index_source = li
                            kv_cache._gathered_seq_step = past_seen

                    self._run_s1_post_indexer_to_router_into_static(
                        li, li, self._s1_h_in, run_router=(l_mode != "ROUTED_SKIP")
                    )

                    if l_mode == "ROUTED_SKIP":
                        gsh = self.gpu_shared_experts[li]
                        gsh.forward_s1_into(
                            self._pp_normed_f[c_slot].view(D_HIDDEN),
                            self._s1_shared_act_f32,
                            self._s1_shared_gpu.view(D_HIDDEN),
                        )
                        triton_hc_writeback(
                            self._pp_h_mid[c_slot],
                            self._s1_shared_gpu,
                            self._pp_post_f[c_slot],
                            self._pp_comb_f[c_slot],
                            out=self._s1_h_in,
                        )
                    else:
                        # When `ce.cudart_ready`, C++ handles merged ablation via `g_ablate_mask`;
                        # pass `ablated_set=None` so all layers run uniformly through C++.
                        py_abl = None if ce.cudart_ready else merged_abl.get(li)
                        hub_k_li = int(s1_hub_k_tuple[li]) if can_use_hubs else 0
                        self._run_s1_cpu_layer_eager(
                            li, t_seq, p_on, t_arr, ablated_set=py_abl, gpu_hub_k_eff=hub_k_li
                        )
                        if self._out_mapped is not None:
                            triton_hc_writeback_sum2_zerocopy_s1(
                                self._pp_h_mid[c_slot],
                                self._out_mapped.dev_ptr,
                                self._s1_shared_gpu,
                                self._pp_post_f[c_slot],
                                self._pp_comb_f[c_slot],
                                out=self._s1_h_in,
                            )
                        else:
                            triton_hc_writeback_sum2(
                                self._pp_h_mid[c_slot],
                                self._s1_mlp_gpu,
                                self._s1_shared_gpu,
                                self._pp_post_f[c_slot],
                                self._pp_comb_f[c_slot],
                                out=self._s1_h_in,
                            )

                    cur_pre = self._pp_pre_f[c_slot]
                    if self.layer_tap_fn is not None:
                        self.layer_tap_fn(li, self._s1_h_in)
                    if self._surgery_steer is not None:
                        self._apply_surgery_steer_inplace(li, self._s1_h_in)

                if self._last_routing_from_cpp and ((not self._all_layers_normal()) or (last_li < NUM_LAYERS)):
                    executed_norm = {i for i in range(last_li) if modes[i] == "NORMAL"}
                    self._last_routing_py = [row for row in ce.get_last_routing(last_li) if row[0] in executed_norm]
                    self._last_routing_from_cpp = False

                h_col = triton_hc_collapse_v41(self._s1_h_in, cur_pre)
                triton_rmsnorm(h_col, self.final_norm_w, eps=RMS_NORM_EPS, out=self._s1_h_normed)
                logits_out = self.run_lm_head(self._s1_h_normed)
        finally:
            if temp_cpp_abl:
                ce.set_ablation_mask(self._ablate_pairs)
            if temp_hub_abl and self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled:
                self.gpu_hot_hubs.set_ablation_mask(self._ablate_pairs)

        # Advance KV cache + update 40L LRU recency + promote C++ lookahead staging hits
        kv_cache.advance_s1()
        if isinstance(self.expert_cache, DiskBackedSlabCache):
            if self._last_routing_from_cpp:
                self.expert_cache.touch_routed_keys(ce.get_last_routing(NUM_LAYERS))
            if hasattr(ce, "drain_lookahead_hits"):
                la_hits = ce.drain_lookahead_hits()
                if la_hits:
                    self.expert_cache.promote_from_lookahead_hits(la_hits)

        ek_sum = int(ce._c_eff_k[0])
        ek_cnt = int(ce._c_eff_k[1])
        self._eff_k_active_sum += ek_sum
        self._eff_k_active_cnt += ek_cnt
        self._eff_k_all40_sum += ek_sum
        self._eff_k_tokens += 1

        if p_on:
            prof.gpu_wait_ms += float(ce._c_timings[0])
            prof.cpu_routed_ms += float(ce._c_timings[1])
            prof.h2d_post_ms += float(ce._c_timings[2])
            prof.tail_wait_ms += float(ce._c_timings[3])
            prof.orch_total_ms += float(ce._c_timings[4])
            prof.shared_exposed_ms += float(ce._c_timings[5])
            prof.eff_k_active_sum += ek_sum
            prof.eff_k_active_cnt += ek_cnt
            prof.eff_k_all40_sum += ek_sum
            prof.total_ms += (time.perf_counter() - t_tot0) * 1000.0
            prof.n_calls += 1

        return logits_out, kv_cache

    # ========================================================================
    # EXACT 40-LAYER PREFILL & GENERAL BATCH STEP (`S >= 1`)
    # ========================================================================

    def _run_small_batch_cpu_moe_with_ilq(
        self,
        li: int,
        S: int,
        k_eff: int,
        x_c: torch.Tensor,
        idx_c: torch.Tensor,
        sc_c: torch.Tensor,
        out_c: torch.Tensor,
        batch_fn: Callable[..., Tuple[int, List[int]]],
        gpu_hub_set: Any,
        br1: float,
        br2: float,
        pf_on: bool,
    ) -> Tuple[int, List[int]]:
        """Execute S<=8 CPU MoE with 100% bit-exact Intra-Layer RAM-First + Concurrent Async-SSD Queueing.

        When a layer has BOTH resident RAM experts (`ram_eids`) AND missing SSD experts (`miss_eids`),
        acquires sealed slab buffers with `ram_eids` pinned (zero use-after-evict!), launches async NVMe
        reads of `miss_eids` on `expert_cache.pool`, CONCURRENTLY computes `ram_eids` into FP32 on all
        16 CPU cores (keeping `sc_c` intact so `full_denom` is bit-exact), then commits `miss_eids`
        zero-copy, computes `miss_eids` into FP32, and writes `(out_ram_f32 + out_miss_f32)` -> BF16 RNE.
        """
        tc0 = time.perf_counter() if pf_on else 0.0
        rc, missing_list = batch_fn(
            li,
            x_c,
            idx_c,
            sc_c,
            out_c,
            k_use=k_eff,
            is_hash=False,
            r_scale=ROUTED_SCALING_FACTOR,
            swiglu_limit=SWIGLU_LIMIT,
            beta_r_s1=br1,
            beta_r_s2=br2,
        )
        if rc == 0:
            if pf_on:
                self.prefill_prof.cpu_moe_sec += time.perf_counter() - tc0
            return 0, []

        ec = self.expert_cache
        is_slab = isinstance(ec, DiskBackedSlabCache)
        if is_slab and ec._ilq_owned_bufs:
            ec.reclaim_ilq_free_slots()

        need_all = sorted(
            {
                int(e)
                for e in idx_c[:, :k_eff].reshape(-1).tolist()
                if 0 <= int(e) < NUM_EXPERTS and int(e) not in gpu_hub_set
            }
        )
        miss_cpp_set = set(missing_list)
        cache_dict = ec.cache
        ram_eids = [e for e in need_all if ((li, e) in cache_dict) and (e not in miss_cpp_set)]
        miss_eids = [e for e in need_all if ((li, e) not in cache_dict) or (e in miss_cpp_set)]

        ilq_on = bool(
            hasattr(self.cpu_engine, "get_intra_layer_queue")
            and self.cpu_engine.get_intra_layer_queue()
        )
        can_ilq_batch = bool(
            ilq_on
            and is_slab
            and (2 <= S <= 8)
            and len(ram_eids) > 0
            and len(miss_eids) > 0
        )
        if can_ilq_batch:
            assert isinstance(ec, DiskBackedSlabCache)
            t_fmt = int(ec.layer_fmt_map.get(li, FMT_MXFP4_RAW))
            fmt_cap = int(ec.fmt_max_slots.get(t_fmt, ec.max_experts))
            if (len(ram_eids) + len(miss_eids)) > max(1, fmt_cap - 2):
                can_ilq_batch = False

        if can_ilq_batch:
            assert isinstance(ec, DiskBackedSlabCache)
            td0 = time.perf_counter() if pf_on else 0.0
            pinned_keys: Set[Tuple[int, int]] = {(li, e) for e in need_all}
            # 1) Acquire sealed slab buffers BEFORE CPU compute starts (pinned_keys prevents any ram_eid eviction!)
            target_fmt, stage_bufs = ec.acquire_staging_buffers(li, miss_eids, pinned_keys=pinned_keys)
            # 2) Dispatch async NVMe reads ONLY at BELOW_NORMAL while Queue 1 computes on CPU, then
            #    run ONE all-core AVX-512 `transcode_mxfp4_batch_mt` right after Queue 1 finishes (7ms vs 58ms!).
            use_mt_stage = bool(
                int(target_fmt) in (FMT_Q2_G64, FMT_Q3_G64)
                and hasattr(self.cpu_engine, "transcode_mxfp4_batch_mt")
                and hasattr(ec, "_read_one_stage_raw")
            )
            ilq_raw_bufs: Optional[List[torch.Tensor]] = (
                [torch.empty((int(FMT_BYTES[FMT_MXFP4_RAW]),), dtype=torch.uint8) for _ in miss_eids]
                if use_mt_stage
                else None
            )
            if use_mt_stage and ilq_raw_bufs is not None:
                futs = [
                    ec.pool.submit(ec._read_one_stage_raw, li, eid, target_fmt, buf, rbuf, True)
                    for eid, buf, rbuf in zip(miss_eids, stage_bufs, ilq_raw_bufs)
                ]
            else:
                futs = [
                    ec.pool.submit(ec._read_one_into, li, eid, target_fmt, buf, True)
                    for eid, buf in zip(miss_eids, stage_bufs)
                ]
            # 3) Prepare masked index copies keeping sc_c 100% intact for exact official Top-K denominator!
            k_raw = int(idx_c.shape[1])
            idx_ram = self._ver_idx_ram[:S, :k_raw]
            idx_miss = self._ver_idx_miss[:S, :k_raw]
            if not idx_ram.is_contiguous():
                idx_ram = idx_ram.contiguous()
            if not idx_miss.is_contiguous():
                idx_miss = idx_miss.contiguous()
            idx_ram.copy_(idx_c)
            idx_miss.copy_(idx_c)
            ram_set = set(ram_eids)
            miss_set = set(miss_eids)
            ram_np = idx_ram.numpy()
            miss_np = idx_miss.numpy()
            for t in range(S):
                for j in range(k_eff):
                    v = int(ram_np[t, j])
                    if v not in ram_set:
                        ram_np[t, j] = -1
                    if v not in miss_set:
                        miss_np[t, j] = -1

            # 4) CONCURRENTLY compute Queue 1 (ram_eids) into bit-exact FP64 while parking 2-4 headroom CPUs for NVMe!
            out_ram_f64 = self._ver_out_ram_f64[:S]
            rc_ram = -1
            ram_err: Optional[BaseException] = None
            try:
                rc_ram, _ = batch_fn(
                    li,
                    x_c,
                    idx_ram,
                    sc_c,
                    out_ram_f64,
                    k_use=k_eff,
                    is_hash=False,
                    r_scale=ROUTED_SCALING_FACTOR,
                    swiglu_limit=SWIGLU_LIMIT,
                    beta_r_s1=br1,
                    beta_r_s2=br2,
                    io_headroom=4,
                )
            except BaseException as exc:
                ram_err = exc

            # 5) Always reap ALL async I/O futures before touching cache or recycling buffers!
            fetched: List[Tuple[int, int, torch.Tensor, int, bool]] = []
            io_err: Optional[BaseException] = None
            if use_mt_stage and ilq_raw_bufs is not None:
                staged_raw: List[Tuple[int, int, torch.Tensor, int, bool, bool]] = []
                for fut in futs:
                    try:
                        staged_raw.append(fut.result())
                    except BaseException as exc:
                        if io_err is None:
                            io_err = exc
                if io_err is None and ram_err is None:
                    fetched = ec.finalize_mt_staged_transcodes(staged_raw, ilq_raw_bufs)
                del ilq_raw_bufs
            else:
                for fut in futs:
                    try:
                        fetched.append(fut.result())
                    except BaseException as exc:
                        if io_err is None:
                            io_err = exc
            if io_err is not None or ram_err is not None:
                ec.release_staging_buffers(target_fmt, stage_bufs)
                raise (ram_err if ram_err is not None else io_err)  # type: ignore[misc]

            # 6) CPU finished reading ram_eids -> zero-copy commit miss_eids into sealed Main RAM LRU!
            ec.commit_staged_experts(li, fetched, pinned_keys=pinned_keys, n_requests=len(need_all))
            if pf_on:
                self.prefill_prof.disk_fetch_sec += time.perf_counter() - td0
            if rc_ram != 0:
                raise RuntimeError(f"ILQ Queue-1 RAM batch missed unexpectedly at L{li} (S={S}): rc={rc_ram}")

            # 7) Compute Queue 2 (miss_eids) into FP64 (2T OS headroom avoids 16T tid=0 convoy) -> BF16 RNE!
            tc2 = time.perf_counter() if pf_on else 0.0
            out_miss_f64 = self._ver_out_miss_f64[:S]
            rc_miss, missing2 = batch_fn(
                li,
                x_c,
                idx_miss,
                sc_c,
                out_miss_f64,
                k_use=k_eff,
                is_hash=False,
                r_scale=ROUTED_SCALING_FACTOR,
                swiglu_limit=SWIGLU_LIMIT,
                beta_r_s1=br1,
                beta_r_s2=br2,
                io_headroom=2,
            )
            if rc_miss != 0:
                return rc_miss, missing2
            torch.add(out_ram_f64, out_miss_f64, out=out_ram_f64)
            out_c.copy_(out_ram_f64.float())
            if pf_on:
                self.prefill_prof.cpu_moe_sec += time.perf_counter() - tc2
            self._ilq_batch_layers += 1
            self._ilq_batch_ram_experts += len(ram_eids)
            self._ilq_batch_ssd_experts += len(miss_eids)
            return 0, []

        # Standard non-queued fallback (when ILQ is OFF, or n_ram == 0, or S == 1)
        td0 = time.perf_counter() if pf_on else 0.0
        if need_all:
            ec.fetch_layer_experts(li, need_all)
        if pf_on:
            self.prefill_prof.disk_fetch_sec += time.perf_counter() - td0
            tc0 = time.perf_counter()
        rc2, missing2 = batch_fn(
            li,
            x_c,
            idx_c,
            sc_c,
            out_c,
            k_use=k_eff,
            is_hash=False,
            r_scale=ROUTED_SCALING_FACTOR,
            swiglu_limit=SWIGLU_LIMIT,
            beta_r_s1=br1,
            beta_r_s2=br2,
        )
        if pf_on:
            self.prefill_prof.cpu_moe_sec += time.perf_counter() - tc0
        return rc2, missing2

    def _run_prefill_cpu_moe_chunk(
        self,
        li: int,
        normed_f_2d: torch.Tensor,  # [S, 5120] BF16 on GPU
        r_indices: torch.Tensor,    # [S, K] int64/int32 on GPU
        r_scores: torch.Tensor,     # [S, K] float32 on GPU
        ablated_set: Optional[Set[int]],
        pf_on: bool,
        k_use: Optional[int] = None,
        elastic_in_ram_only: bool = False,
        elastic_min_k: Optional[int] = None,
        elastic_edge_top_n: Optional[int] = None,
        elastic_mid_top_n: Optional[int] = None,
        pre_staged_cpu: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        protect_last_token: bool = False,
        protect_first_token: bool = True,
        protect_all_tokens: bool = False,
    ) -> torch.Tensor:
        """Execute CPU VNNI/FP32 batch MoE for `[S, 5120]` with pure zero-ablation, optional elastic
        in-RAM Top-K zero-renorm (matching S=1 C++ elastic routing), and LRU-safe miss fetch."""
        S = int(normed_f_2d.shape[0])
        k_raw = int(r_indices.shape[1])
        k_eff = k_raw if k_use is None else max(1, min(k_raw, int(k_use)))
        br1, br2 = self._get_layer_betas(li)

        # Fast single-chunk pinned-DMA path for small speculative verify batches (`S <= 8`)
        gpu_hub_set = self._gpu_hub_sets[li] if self._gpu_hub_mask_active else ()
        if pre_staged_cpu is not None and S <= 8:
            x_c, idx_c, sc_c, out_c = pre_staged_cpu
            if elastic_in_ram_only:
                self._apply_elastic_in_ram_selection(
                    li=li,
                    idx_c=idx_c,
                    k_eff=k_eff,
                    ablated_set=ablated_set,
                    min_k=self._elastic_min_k if elastic_min_k is None else int(elastic_min_k),
                    edge_top_n=self._elastic_edge_top_n if elastic_edge_top_n is None else int(elastic_edge_top_n),
                    mid_top_n=self._elastic_mid_top_n if elastic_mid_top_n is None else int(elastic_mid_top_n),
                    protect_last_token=protect_last_token,
                    protect_first_token=protect_first_token,
                    protect_all_tokens=protect_all_tokens,
                    sc_c=sc_c,
                    mass_floor=self._elastic_mass_floor,
                )
            elif ablated_set:
                idx_np = idx_c.numpy()
                for ei in ablated_set:
                    idx_np[idx_np == ei] = -1

            batch_fn = (
                self.cpu_engine.run_batch_fused
                if (2 <= S <= 8 and hasattr(self.cpu_engine, "run_batch_fused"))
                else self.cpu_engine.run_prefill_layer_direct
            )
            rc2, missing2 = self._run_small_batch_cpu_moe_with_ilq(
                li=li,
                S=S,
                k_eff=k_eff,
                x_c=x_c,
                idx_c=idx_c,
                sc_c=sc_c,
                out_c=out_c,
                batch_fn=batch_fn,
                gpu_hub_set=gpu_hub_set,
                br1=br1,
                br2=br2,
                pf_on=pf_on,
            )
            if rc2 != 0:
                raise RuntimeError(f"Verify CPU MoE still missed at L{li} (S={S}): missing={missing2}")
            if self.gpu.type == "cuda":
                out_g = self._ver_out_gpu[:S]
                out_g.copy_(out_c, non_blocking=True)
                return out_g
            return out_c.to(device=self.gpu)

        # GPU Tensor-Core double-buffered prefill streamer for S >= 16 (5-8x faster than CPU, 0% quant for MXFP4_RAW!)
        use_gpu_streamer = bool(
            S >= 16
            and self.gpu.type == "cuda"
            and HAS_TRITON
            and (not self._force_cpu_prefill)
            and pre_staged_cpu is None
        )
        if use_gpu_streamer and self._gpu_pf_streamer is None:
            try:
                self._gpu_pf_streamer = GpuPrefillMoeStreamerV41(self.gpu)
            except Exception:
                use_gpu_streamer = False

        out_full_gpu: Optional[torch.Tensor] = (
            torch.empty((S, D_HIDDEN), dtype=torch.bfloat16, device=self.gpu) if use_gpu_streamer else None
        )
        out_full: Optional[torch.Tensor] = (
            None if use_gpu_streamer else torch.empty((S, D_HIDDEN), dtype=torch.bfloat16)
        )

        # Sub-batch at <= 256 (`MAX_BATCH_S` in native DLL)
        c0 = 0
        sub_cap = _CPP_MAX_BATCH_S
        while c0 < S:
            c1 = min(S, c0 + sub_cap)
            sub_s = c1 - c0

            if use_gpu_streamer and sub_s >= 16 and self._gpu_pf_streamer is not None:
                if elastic_in_ram_only:
                    idx_c = self._pf_idx_cpu[:sub_s, :k_raw]
                    idx_c.copy_(r_indices[c0:c1].to(torch.int32), non_blocking=False)
                    self._apply_elastic_in_ram_selection(
                        li=li,
                        idx_c=idx_c,
                        k_eff=k_eff,
                        ablated_set=ablated_set,
                        min_k=self._elastic_min_k if elastic_min_k is None else int(elastic_min_k),
                        edge_top_n=self._elastic_edge_top_n if elastic_edge_top_n is None else int(elastic_edge_top_n),
                        mid_top_n=self._elastic_mid_top_n if elastic_mid_top_n is None else int(elastic_mid_top_n),
                        protect_last_token=(protect_last_token and c1 == S),
                        protect_first_token=(protect_first_token and c0 == 0),
                    )
                    need_all = sorted(
                        {
                            int(e)
                            for e in idx_c[:, :k_eff].reshape(-1).tolist()
                            if 0 <= int(e) < NUM_EXPERTS and int(e) not in gpu_hub_set
                        }
                    )
                    r_idx_gpu = idx_c[:, :k_eff].to(device=self.gpu, non_blocking=False)
                    abl_arg = None
                else:
                    idx_slice = r_indices[c0:c1, :k_eff]
                    uniq_e = torch.unique(idx_slice).detach().cpu().tolist()
                    need_all = sorted(
                        {
                            int(e)
                            for e in uniq_e
                            if 0 <= int(e) < NUM_EXPERTS
                            and int(e) not in gpu_hub_set
                            and (ablated_set is None or int(e) not in ablated_set)
                        }
                    )
                    r_idx_gpu = idx_slice
                    abl_arg = ablated_set

                if need_all and len(need_all) > max(1, int(self.expert_cache.max_experts) - 4) and sub_s > 16:
                    sub_cap = max(16, sub_s // 2)
                    continue

                td0 = time.perf_counter() if pf_on else 0.0
                bundles_by_eid = self.expert_cache.fetch_layer_experts(li, need_all) if need_all else {}
                if pf_on:
                    self.prefill_prof.disk_fetch_sec += time.perf_counter() - td0
                    tc0 = time.perf_counter()

                sub_out_gpu, fallback_eids = self._gpu_pf_streamer.run_streamed_cpu_experts_batch(
                    x_2d_bf16=normed_f_2d[c0:c1],
                    r_indices=r_idx_gpu,
                    r_scores=r_scores[c0:c1, :k_eff],
                    bundles_by_eid=bundles_by_eid,
                    r_scale=ROUTED_SCALING_FACTOR,
                    swiglu_limit=SWIGLU_LIMIT,
                    ablation_set=abl_arg,
                    gpu_skip_set=(set(gpu_hub_set) if gpu_hub_set else None),
                )
                if not fallback_eids:
                    if pf_on:
                        self.prefill_prof.cpu_moe_sec += time.perf_counter() - tc0
                    assert out_full_gpu is not None
                    out_full_gpu[c0:c1].copy_(sub_out_gpu)
                    c0 = c1
                    continue

            if sub_s <= 8 and self.gpu.type == "cuda":
                x_c = self._ver_x_cpu[:sub_s]
                idx_c = self._ver_idx_cpu[:sub_s, :k_raw]
                sc_c = self._ver_sc_cpu[:sub_s, :k_raw]
                out_c = self._ver_out_cpu[:sub_s]
            else:
                x_c = self._pf_x_cpu[:sub_s]
                idx_c = self._pf_idx_cpu[:sub_s, :k_raw]
                sc_c = self._pf_sc_cpu[:sub_s, :k_raw]
                out_c = self._pf_out_cpu[:sub_s]

            x_c.copy_(normed_f_2d[c0:c1], non_blocking=False)
            idx_c.copy_(r_indices[c0:c1].to(torch.int32), non_blocking=False)
            sc_c.copy_(r_scores[c0:c1].float(), non_blocking=False)

            if elastic_in_ram_only:
                self._apply_elastic_in_ram_selection(
                    li=li,
                    idx_c=idx_c,
                    k_eff=k_eff,
                    ablated_set=ablated_set,
                    min_k=self._elastic_min_k if elastic_min_k is None else int(elastic_min_k),
                    edge_top_n=self._elastic_edge_top_n if elastic_edge_top_n is None else int(elastic_edge_top_n),
                    mid_top_n=self._elastic_mid_top_n if elastic_mid_top_n is None else int(elastic_mid_top_n),
                    protect_last_token=(protect_last_token and c1 == S),
                    protect_first_token=(protect_first_token and c0 == 0),
                    sc_c=sc_c,
                    mass_floor=self._elastic_mass_floor,
                    tok_offset=c0,
                )
            elif ablated_set:
                # Pure textbook zero-ablation: set ablated indices to -1 while keeping `sc_c` intact so
                # C++ computes the exact un-inflated official Top-K denominator and outputs 0.0 for ablated experts.
                idx_np = idx_c.numpy()
                for ei in ablated_set:
                    idx_np[idx_np == ei] = -1

            idx_arg = idx_c if idx_c.is_contiguous() else idx_c.contiguous()
            sc_arg = sc_c if sc_c.is_contiguous() else sc_c.contiguous()

            batch_fn_sub = (
                self.cpu_engine.run_batch_fused
                if (2 <= sub_s <= 8 and hasattr(self.cpu_engine, "run_batch_fused"))
                else self.cpu_engine.run_prefill_layer_direct
            )
            if 2 <= sub_s <= 8:
                rc2, missing2 = self._run_small_batch_cpu_moe_with_ilq(
                    li=li,
                    S=sub_s,
                    k_eff=k_eff,
                    x_c=x_c,
                    idx_c=idx_arg,
                    sc_c=sc_arg,
                    out_c=out_c,
                    batch_fn=batch_fn_sub,
                    gpu_hub_set=gpu_hub_set,
                    br1=br1,
                    br2=br2,
                    pf_on=pf_on,
                )
                if rc2 < 0 and sub_s > 1:
                    sub_cap = max(1, sub_s // 2)
                    continue
                if rc2 != 0:
                    raise RuntimeError(f"Prefill CPU MoE still missed at L{li} (S={sub_s}): missing={missing2}")
            else:
                tc0 = time.perf_counter() if pf_on else 0.0
                rc, _ = batch_fn_sub(
                    li,
                    x_c,
                    idx_arg,
                    sc_arg,
                    out_c,
                    k_use=k_eff,
                    is_hash=False,
                    r_scale=ROUTED_SCALING_FACTOR,
                    swiglu_limit=SWIGLU_LIMIT,
                    beta_r_s1=br1,
                    beta_r_s2=br2,
                )
                if rc < 0:
                    td0 = time.perf_counter() if pf_on else 0.0
                    # Touch ALL CPU experts needed by this sub-chunk (strictly within `:k_eff`, excluding GPU hubs)
                    # so LRU never evicts a sibling hit and GPU hubs never trigger redundant NVMe reads.
                    need_all = sorted(
                        {
                            int(e)
                            for e in idx_arg[:, :k_eff].reshape(-1).tolist()
                            if 0 <= int(e) < NUM_EXPERTS and int(e) not in gpu_hub_set
                        }
                    )
                    if need_all:
                        self.expert_cache.fetch_layer_experts(li, need_all)
                    if pf_on:
                        self.prefill_prof.disk_fetch_sec += time.perf_counter() - td0
                        tc0 = time.perf_counter()
                    rc2, missing2 = batch_fn_sub(
                        li,
                        x_c,
                        idx_arg,
                        sc_arg,
                        out_c,
                        k_use=k_eff,
                        is_hash=False,
                        r_scale=ROUTED_SCALING_FACTOR,
                        swiglu_limit=SWIGLU_LIMIT,
                        beta_r_s1=br1,
                        beta_r_s2=br2,
                    )
                    if rc2 < 0 and sub_s > 1:
                        # Extremely tight RAM budget where unique experts in sub_s exceeded cache cap: halve & retry
                        sub_cap = max(1, sub_s // 2)
                        continue
                    if rc2 != 0:
                        raise RuntimeError(f"Prefill CPU MoE still missed at L{li} (S={sub_s}): missing={missing2}")
                if pf_on:
                    self.prefill_prof.cpu_moe_sec += time.perf_counter() - tc0

            if out_full_gpu is not None:
                out_full_gpu[c0:c1].copy_(out_c.to(device=self.gpu, non_blocking=False))
            else:
                assert out_full is not None
                out_full[c0:c1].copy_(out_c)
            c0 = c1

        if out_full_gpu is not None:
            return out_full_gpu
        assert out_full is not None
        return out_full.to(device=self.gpu, non_blocking=(self.gpu.type == "cuda"))

    def _apply_elastic_in_ram_selection(
        self,
        li: int,
        idx_c: torch.Tensor,       # [S, k_raw] int32 CPU (mutated in-place: dropped slots -> -1)
        k_eff: int,
        ablated_set: Optional[Set[int]],
        min_k: int = 1,
        edge_top_n: int = 1,
        mid_top_n: int = 1,
        protect_last_token: bool = False,
        protect_first_token: bool = True,
        protect_all_tokens: bool = False,
        sc_c: Optional[torch.Tensor] = None,
        mass_floor: Optional[float] = None,
        tok_offset: int = 0,
    ) -> None:
        """Apply exact S=1-matched elastic in-RAM Top-K selection with MMSE Zero-Renorm & optional mass floor.

        Supports `min_k = 0` / `edge_top_n = 0` / `mid_top_n = 0` (true 0-SSD-miss in-RAM fast verify!)
        and `mass_floor in (0, 1]` (promotes highest-ranked unselected Top-K expert only when resident
        weight mass fraction `< mass_floor`).
        """
        sub_s = int(idx_c.shape[0])
        req_n = min(k_eff, max(0, int(edge_top_n if li in self._elastic_edge_layers else mid_top_n)))
        min_k_l = min(k_eff, max(0, int(min_k)))
        mf = float(self._elastic_mass_floor if mass_floor is None else mass_floor)
        b_ms = self._batch_mass_sum
        track_health = bool(b_ms is not None and sc_c is not None and (tok_offset + sub_s) <= len(b_ms))
        sc_np = sc_c.numpy() if (sc_c is not None and (mf > 0.0 or track_health)) else None
        cache_dict = self.expert_cache.cache
        gpu_hub_set = self._gpu_hub_sets[li] if self._gpu_hub_mask_active else ()
        idx_np = idx_c.numpy()
        fetched_sim: Set[int] = set()
        tot_kept = 0

        for t in range(sub_s):
            row = idx_np[t]
            kept_j: Set[int] = set()
            kept_e: Set[int] = set()
            is_mandatory_tok = protect_all_tokens or (protect_first_token and t == 0) or (protect_last_token and t == sub_s - 1)
            if is_mandatory_tok:
                for j in range(req_n):
                    e = int(row[j])
                    if 0 <= e < NUM_EXPERTS and (not ablated_set or e not in ablated_set):
                        kept_j.add(j)
                        kept_e.add(e)
                        if (e not in gpu_hub_set) and ((li, e) not in cache_dict):
                            fetched_sim.add(e)
                for j in range(req_n, k_eff):
                    e = int(row[j])
                    if 0 <= e < NUM_EXPERTS and e not in kept_e and (not ablated_set or e not in ablated_set):
                        if (e in gpu_hub_set) or ((li, e) in cache_dict) or (e in fetched_sim):
                            kept_j.add(j)
                            kept_e.add(e)
            else:
                for j in range(k_eff):
                    e = int(row[j])
                    if 0 <= e < NUM_EXPERTS and e not in kept_e and (not ablated_set or e not in ablated_set):
                        if (e in gpu_hub_set) or ((li, e) in cache_dict) or (e in fetched_sim):
                            kept_j.add(j)
                            kept_e.add(e)
                if li in self._elastic_edge_layers and req_n >= 1 and 0 not in kept_j:
                    e0 = int(row[0])
                    if 0 <= e0 < NUM_EXPERTS and e0 not in kept_e and (not ablated_set or e0 not in ablated_set):
                        kept_j.add(0)
                        kept_e.add(e0)
                        if (e0 not in gpu_hub_set) and ((li, e0) not in cache_dict):
                            fetched_sim.add(e0)

            # Optional Step 2.5: Dynamic routing weight-mass floor (matches C++ `em_set_elastic_mass_floor`)
            if sc_np is not None and mf > 0.0:
                srow = sc_np[t]
                full_d = 1e-20
                sel_d = 0.0
                for j in range(k_eff):
                    sv = float(srow[j])
                    if sv > 0.0:
                        full_d += sv
                        if j in kept_j:
                            sel_d += sv
                if (sel_d / full_d) < mf:
                    for j in range(k_eff):
                        if (sel_d / full_d) >= mf or len(kept_j) >= k_eff:
                            break
                        if j in kept_j:
                            continue
                        e = int(row[j])
                        if 0 <= e < NUM_EXPERTS and e not in kept_e and (not ablated_set or e not in ablated_set):
                            kept_j.add(j)
                            kept_e.add(e)
                            sv = float(srow[j])
                            if sv > 0.0:
                                sel_d += sv
                            if (e not in gpu_hub_set) and ((li, e) not in cache_dict):
                                fetched_sim.add(e)

            if len(kept_j) < min_k_l:
                for j in range(k_eff):
                    if len(kept_j) >= min_k_l:
                        break
                    e = int(row[j])
                    if 0 <= e < NUM_EXPERTS and e not in kept_e and (not ablated_set or e not in ablated_set):
                        kept_j.add(j)
                        kept_e.add(e)
                        if (e not in gpu_hub_set) and ((li, e) not in cache_dict):
                            fetched_sim.add(e)
            if track_health and sc_np is not None and b_ms is not None:
                srow_h = sc_np[t]
                fd_h = 0.0
                sd_h = 0.0
                for j in range(k_eff):
                    sv_h = float(srow_h[j])
                    if sv_h > 0.0:
                        fd_h += sv_h
                        if j in kept_j:
                            sd_h += sv_h
                ti_h = tok_offset + t
                b_ms[ti_h] += (sd_h / fd_h) if fd_h > 1e-19 else 1.0
                if not kept_j:
                    if li in CRITICAL_SPINE_LAYERS:
                        self._batch_zh_crit[ti_h] += 1
                    if li == 0 or li == NUM_LAYERS - 1:
                        self._batch_anchor_zh[ti_h] = True
            for j in range(k_eff):
                if j not in kept_j:
                    row[j] = -1
            tot_kept += len(kept_j)

        if track_health and tok_offset == 0:
            self._batch_health_layers += 1
        self._eff_k_active_sum += tot_kept
        self._eff_k_active_cnt += sub_s
        self._eff_k_all40_sum += tot_kept

    @torch.no_grad()
    def _forward_batch_exact(
        self,
        input_ids: torch.Tensor,
        cache: Optional[V41SharedKVCache] = None,
        return_all_logits: bool = False,
        max_layer: Optional[int] = None,
        ablate_map: Optional[Any] = None,
        image_mask: Optional[torch.Tensor] = None,
        emit_progress: Optional[Callable[..., Any]] = None,
        capture_dspark_h: bool = False,
        k_moe_override: Optional[int] = None,
        elastic_in_ram_only: bool = False,
        protect_last_token: bool = False,
        protect_first_token: bool = True,
        protect_all_tokens: bool = False,
    ) -> Any:
        """Exact 40-layer DeepSeek-V4.1-Flash forward matching official `model.py` mathematically (`S >= 1`).

        When `capture_dspark_h=True`, taps `h.mean(dim=2)` right before L37, L38, L39 (matching
        official `model.py:1268-1270`), concatenates to `[1, S, 15360]`, and returns
        `(logits_out, kv_cache, main_h37_38_39)`. Otherwise returns `(logits_out, kv_cache)`.
        """
        ids = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
        B, S = int(ids.shape[0]), int(ids.shape[1])
        assert B == 1, f"ElasticV41MoERunner supports batch_size=1, got B={B}"

        kv_cache = self.kv_cache if cache is None else cache
        past_seen = kv_cache.get_seq_length()
        end_pos = past_seen + S
        if end_pos > kv_cache.seq_cap:
            raise ValueError(f"Sequence end_pos={end_pos} exceeds kv_cache.seq_cap={kv_cache.seq_cap}")
        if end_pos > self.max_pos_cache:
            self.expand_rope_table(min(kv_cache.seq_cap, max(end_pos + 1024, self.max_pos_cache * 2)))

        if past_seen == 0 and self.engram.hash_state.seq_pos != 0:
            self.engram.reset(batch_size=B)

        if elastic_in_ram_only and S <= 16:
            self._batch_mass_sum = [0.0] * S
            self._batch_zh_crit = [0] * S
            self._batch_anchor_zh = [False] * S
            self._batch_health_layers = 0
        else:
            self._batch_mass_sum = None
            self._batch_health_layers = 0

        pf = self.prefill_prof
        pf_on = pf.enabled
        t_all0 = time.perf_counter()

        # 1. Exact Engram N-Gram hashes `[1, S, 2, 24]` + async background NVMe prefetch for small verify batches!
        engram_mask = None if image_mask is None else ~image_mask
        engram_hashes = self.engram.hash_state.update_batch(ids, token_mask=engram_mask)
        eng_futs: Optional[Dict[int, Any]] = None
        if 2 <= S <= 16 and self._engram_pf_pool is not None and (not pf_on):
            eng_futs = {
                0: self._engram_pf_pool.submit(self.engram.fetch_embeddings_batch, 0, engram_hashes[:, :, 0, :]),
                1: self._engram_pf_pool.submit(self.engram.fetch_embeddings_batch, 1, engram_hashes[:, :, 1, :]),
            }

        # 2. CPU shadow embedding -> 4-stream HC expansion & initial identity `pre_mix = [1, 0, 0, 0]`
        h = self.embed(ids).unsqueeze(2).repeat(1, 1, HC_MULT, 1).contiguous()
        pre_mix = make_identity_pre_mix(h, hc_mult=HC_MULT)

        cos_local_full, sin_local_full = self.rope_cos["local"], self.rope_sin["local"]
        cos_yarn_full, sin_yarn_full = self.rope_cos["yarn"], self.rope_sin["yarn"]
        cos_local_pos = cos_local_full[past_seen:end_pos]
        sin_local_pos = sin_local_full[past_seen:end_pos]
        cos_yarn_pos = cos_yarn_full[past_seen:end_pos]
        sin_yarn_pos = sin_yarn_full[past_seen:end_pos]
        freqs_local_full = (cos_local_full, sin_local_full)
        freqs_yarn_full = (cos_yarn_full, sin_yarn_full)

        abl_dict = _merge_ablation_maps(self._ablate_pairs, ablate_map)
        last_li = NUM_LAYERS if max_layer is None else min(NUM_LAYERS, int(max_layer))
        modes = self.profile.layer_modes
        n_it = int(self.profile.hc_sinkhorn_iters)
        k_moe_use = TOP_K_OFFICIAL if k_moe_override is None else max(1, min(TOP_K_OFFICIAL, int(k_moe_override)))
        use_fast_triton_sw = bool(2 <= S <= 16 and self.gpu.type == "cuda" and HAS_TRITON and kv_cache.max_batch_size == 1)
        can_overlap_shared = bool(S <= 8 and self.gpu.type == "cuda" and (not pf_on))
        dspark_taps: List[torch.Tensor] = []

        # Ensure GPU hot-hub bank + C++ skip mask + per-call ablation mirror stay in exact lockstep
        gpu_hubs_on = bool(self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled)
        self._sync_cpp_gpu_hub_mask(gpu_hubs_on)
        extra_abl_batch = _normalize_ablate_map(ablate_map)
        temp_hub_abl_batch = bool(extra_abl_batch and gpu_hubs_on)
        if temp_hub_abl_batch:
            assert self.gpu_hot_hubs is not None
            self.gpu_hot_hubs.set_ablation_mask(
                [(li_a, ei_a) for li_a, s_a in abl_dict.items() for ei_a in s_a]
            )

        # Force official Top-6 extraction from GPU router (trimmed to `k_moe_use` on CPU with exact zero-renorm!)
        saved_k = self.router_ctrl.fixed_k
        saved_dyn = self.router_ctrl.dynamic_enabled
        self.router_ctrl.dynamic_enabled = False
        self.router_ctrl.fixed_k = TOP_K_OFFICIAL

        try:
            for li in range(last_li):
                # Engram injection at L1 (slot 0) and L14 (slot 1) BEFORE Attention HC
                if li in _ENGRAM_LAYER_SET:
                    te0 = time.perf_counter() if pf_on else 0.0
                    slot = ENGRAM_LAYER_TO_SLOT[li]
                    pf_emb = eng_futs[slot].result() if (eng_futs is not None and slot in eng_futs) else None
                    h = self.engram.apply_layer_batch(
                        slot,
                        engram_hashes[:, :, slot, :],
                        h,
                        token_mask=engram_mask,
                        prefetched_emb_cpu=pf_emb,
                    )
                    if pf_on:
                        if self.gpu.type == "cuda":
                            torch.cuda.synchronize()
                        pf.engram_sec += time.perf_counter() - te0

                # DSpark target hidden tap: attention input of L37, L38, L39 (matching `model.py:1268-1270`!)
                if li in (37, 38, 39):
                    if capture_dspark_h:
                        dspark_taps.append(h.mean(dim=2))
                    if S == 1:
                        off = (li - 37) * D_HIDDEN
                        torch.mean(h, dim=2, out=self._s1_dspark_h_tap[:, :, off : off + D_HIDDEN])

                l_mode = modes[li]
                if l_mode == "FULL_SKIP":
                    if self.layer_tap_fn is not None:
                        self.layer_tap_fn(li, h)
                    if self._surgery_steer is not None:
                        self._apply_surgery_steer_inplace(li, h)
                    continue

                ly = self.layers[li]
                ta0 = time.perf_counter() if pf_on else 0.0

                # Attention Hyper-Connection
                attn_pre, attn_post, attn_comb, normed_a = triton_hc_pre_and_norm_v41(
                    h,
                    pre_mix,
                    ly.hc_attn_fn,
                    ly.hc_attn_base,
                    ly.hc_attn_scale,
                    ly.attn_norm_w,
                    hc_eps=HC_EPS,
                    rms_eps=RMS_NORM_EPS,
                    hc_sinkhorn_iters=n_it,
                    tmp_buf=self._hc_dot_tmp if S == 1 else None,
                )

                # Attention: [wq_a; wkv] -> RMSNorm -> Interleaved RoPE -> Window KV FP8 1x32
                pos_cos = cos_yarn_pos if ly.uses_yarn_rope else cos_local_pos
                pos_sin = sin_yarn_pos if ly.uses_yarn_rope else sin_local_pos
                freqs_full = freqs_yarn_full if ly.uses_yarn_rope else freqs_local_full

                q_a, kv_raw = ly.fused_qakv.forward_batch(normed_a)
                qr = triton_rmsnorm(q_a, ly.q_norm_w, eps=RMS_NORM_EPS)
                q = ly.wq_b.forward_batch(qr).view(B, S, N_HEADS, HEAD_DIM)
                triton_apply_interleaved_rope(q, pos_cos, pos_sin, inverse=False, inplace=True)

                kv = triton_rmsnorm(kv_raw, ly.kv_norm_w, eps=RMS_NORM_EPS)
                triton_apply_interleaved_rope(kv, pos_cos, pos_sin, inverse=False, inplace=True)
                fp8_act_quant_dequant_1x32(kv, inplace=True)
                win_kv, win_idxs = kv_cache.update_window_kv(
                    li, kv, start_pos=past_seen, apply_fp8_roundtrip=False, build_win_idxs=(not use_fast_triton_sw)
                )

                # Shared Compressor (L2, L8, L14, L20)
                if ly.is_kv_source:
                    assert ly.comp_wkv is not None and ly.comp_norm is not None
                    run_compressor_step(
                        layer_id=li,
                        x=normed_a,
                        cache=kv_cache,
                        start_pos=past_seen,
                        wkv_weight=ly.comp_wkv,
                        norm_weight=ly.comp_norm,
                        freqs_cis_comp=freqs_yarn_full,
                        wgate_weight=ly.comp_wgate,
                        wk_weight=ly.idx_wk,
                        k_norm_weight=ly.idx_k_norm,
                        store_ckv=True,
                    )

                # 8-Layer Indexer (L2, L8, L14, L20, L24, L28, L32, L36)
                if ly.is_index_source:
                    assert ly.idx_wq_b is not None and ly.idx_weights_proj is not None
                    run_indexer_step(
                        layer_id=li,
                        x=normed_a,
                        qr=qr,
                        cache=kv_cache,
                        start_pos=past_seen,
                        wq_b=ly.idx_wq_b,
                        weights_proj=ly.idx_weights_proj,
                        freqs_cis_comp=freqs_yarn_full,
                        pad_s1_to_topk=(S == 1),
                    )

                # Sparse Attention (<= 128 window + <= 512 compressed) + Inverse RoPE
                o = run_sparse_attn_v41(
                    q=q,
                    layer_id=li,
                    cache=kv_cache,
                    attn_sink=ly.attn_sink,
                    start_pos=past_seen,
                    freqs_cis=freqs_full,
                    window_kv=win_kv,
                    window_topk_idxs=win_idxs,
                    comp_topk_idxs=(kv_cache.cur_topk_idxs if ly.compress_ratio > 0 else None),
                    softmax_scale=SOFTMAX_SCALE_V41,
                    apply_inv_rope=True,
                )

                # FP8 1x32 quant-dequant -> Grouped wo_a (8 groups) -> wo_b -> Attention HC writeback
                o_grp = o.view(B, S, O_GROUPS, (N_HEADS * HEAD_DIM) // O_GROUPS)
                fp8_act_quant_dequant_1x32(o_grp, inplace=True)
                attn_out = ly.wo_b.forward_batch(ly.wo_a.forward_batch(o_grp))
                h_mid = triton_hc_writeback(h, attn_out, attn_post, attn_comb)

                # FFN Hyper-Connection
                ffn_pre, ffn_post, ffn_comb, normed_f = triton_hc_pre_and_norm_v41(
                    h_mid,
                    attn_pre,
                    ly.hc_ffn_fn,
                    ly.hc_ffn_base,
                    ly.hc_ffn_scale,
                    ly.ffn_norm_w,
                    hc_eps=HC_EPS,
                    rms_eps=RMS_NORM_EPS,
                    hc_sinkhorn_iters=n_it,
                    tmp_buf=self._hc_dot_tmp if S == 1 else None,
                )
                if pf_on:
                    if self.gpu.type == "cuda":
                        torch.cuda.synchronize()
                    pf.attn_sec += time.perf_counter() - ta0

                # MoE FFN (GPU Shared Expert overlapped behind CPU Routed Experts for S <= 8!)
                if l_mode == "ROUTED_SKIP":
                    ts0 = time.perf_counter() if pf_on else 0.0
                    shared_out = ly.shared_expert.forward_batch(normed_f)
                    if pf_on:
                        if self.gpu.type == "cuda":
                            torch.cuda.synchronize()
                        pf.shared_sec += time.perf_counter() - ts0
                    h = triton_hc_writeback(h_mid, shared_out, ffn_post, ffn_comb)
                elif can_overlap_shared:
                    if image_mask is None and getattr(self.router_ctrl, "active_mask", None) is None:
                        r_indices, r_scores = triton_router_v41_linear_topk6_batch(
                            normed_f.view(S, D_HIDDEN),
                            ly.gate.weight,
                            ly.gate.bias,
                            mask=None,
                            top_k=TOP_K_OFFICIAL,
                            gate_temp=1.0,
                            normalize=False,
                        )
                    else:
                        r_indices, r_scores = self.router_ctrl.gpu_topk6_raw(li, ly.gate, normed_f, image_mask=image_mask)
                    k_r = int(r_indices.shape[-1])
                    x_c = self._ver_x_cpu[:S]
                    idx_c = self._ver_idx_cpu[:S, :k_r]
                    sc_c = self._ver_sc_cpu[:S, :k_r]
                    out_c = self._ver_out_cpu[:S]
                    x_c.copy_(normed_f.view(S, D_HIDDEN), non_blocking=True)
                    idx_src_g = r_indices.view(S, k_r)
                    if idx_src_g.dtype != torch.int32:
                        idx_src_g = idx_src_g.to(torch.int32)
                    sc_src_g = r_scores.view(S, k_r)
                    if sc_src_g.dtype != torch.float32:
                        sc_src_g = sc_src_g.float()
                    idx_c.copy_(idx_src_g, non_blocking=True)
                    sc_c.copy_(sc_src_g, non_blocking=False)
                    # Launch GPU shared_expert + GPU hot-hubs ASYNC right before CPU routed MoE -> 100% hidden!
                    shared_out = ly.shared_expert.forward_batch(normed_f)
                    if gpu_hubs_on:
                        assert self.gpu_hot_hubs is not None
                        if not shared_out.is_contiguous():
                            shared_out = shared_out.contiguous()
                        self.gpu_hot_hubs.forward_layer_batch_into(
                            normed_f.view(S, D_HIDDEN),
                            r_indices.view(S, k_r),
                            r_scores.view(S, k_r),
                            li,
                            shared_out.view(S, D_HIDDEN),
                            k_eff=k_moe_use,
                            accumulate=True,
                            normalize_weights=True,
                            routed_scaling_factor=ROUTED_SCALING_FACTOR,
                        )
                    routed_gpu = self._run_prefill_cpu_moe_chunk(
                        li=li,
                        normed_f_2d=normed_f.view(S, D_HIDDEN),
                        r_indices=r_indices.view(S, k_r),
                        r_scores=r_scores.view(S, k_r),
                        ablated_set=abl_dict.get(li),
                        pf_on=False,
                        k_use=k_moe_use,
                        elastic_in_ram_only=elastic_in_ram_only,
                        pre_staged_cpu=(x_c, idx_c, sc_c, out_c),
                        protect_last_token=protect_last_token,
                        protect_first_token=protect_first_token,
                        protect_all_tokens=protect_all_tokens,
                    ).view(B, S, D_HIDDEN)
                    h = triton_hc_writeback_sum2(h_mid, routed_gpu, shared_out, ffn_post, ffn_comb)
                else:
                    ts0 = time.perf_counter() if pf_on else 0.0
                    shared_out = ly.shared_expert.forward_batch(normed_f)
                    if pf_on:
                        if self.gpu.type == "cuda":
                            torch.cuda.synchronize()
                        pf.shared_sec += time.perf_counter() - ts0
                    r_indices, r_scores = self.router_ctrl.gpu_topk6_raw(li, ly.gate, normed_f, image_mask=image_mask)
                    if gpu_hubs_on:
                        assert self.gpu_hot_hubs is not None
                        if not shared_out.is_contiguous():
                            shared_out = shared_out.contiguous()
                        self.gpu_hot_hubs.forward_layer_batch_into(
                            normed_f.view(S, D_HIDDEN),
                            r_indices.view(S, -1),
                            r_scores.view(S, -1),
                            li,
                            shared_out.view(S, D_HIDDEN),
                            k_eff=k_moe_use,
                            accumulate=True,
                            normalize_weights=True,
                            routed_scaling_factor=ROUTED_SCALING_FACTOR,
                        )
                    routed_gpu = self._run_prefill_cpu_moe_chunk(
                        li=li,
                        normed_f_2d=normed_f.view(S, D_HIDDEN),
                        r_indices=r_indices.view(S, -1),
                        r_scores=r_scores.view(S, -1),
                        ablated_set=abl_dict.get(li),
                        pf_on=pf_on,
                        k_use=k_moe_use,
                        elastic_in_ram_only=elastic_in_ram_only,
                        protect_last_token=protect_last_token,
                        protect_first_token=protect_first_token,
                        protect_all_tokens=protect_all_tokens,
                    ).view(B, S, D_HIDDEN)
                    h = triton_hc_writeback_sum2(h_mid, routed_gpu, shared_out, ffn_post, ffn_comb)

                pre_mix = ffn_pre
                if self.layer_tap_fn is not None:
                    self.layer_tap_fn(li, h)
                if self._surgery_steer is not None:
                    self._apply_surgery_steer_inplace(li, h)

                if emit_progress is not None and (li % 4 == 3 or li == last_li - 1):
                    _emit_progress_safe(
                        emit_progress,
                        {
                            "type": "progress",
                            "layer": li + 1,
                            "total_layers": last_li,
                            "done_tokens": end_pos,
                            "total_tokens": end_pos,
                            "cached_experts": len(self.expert_cache.cache),
                        },
                        end_pos,
                        end_pos,
                        time.perf_counter() - t_all0,
                    )
        finally:
            self.router_ctrl.fixed_k = saved_k
            self.router_ctrl.dynamic_enabled = saved_dyn
            if temp_hub_abl_batch and self.gpu_hot_hubs is not None and self.gpu_hot_hubs.enabled:
                self.gpu_hot_hubs.set_ablation_mask(self._ablate_pairs)

        if elastic_in_ram_only:
            self._eff_k_tokens += S

        # 4. Advance KV cache by S
        kv_cache.advance_batch(S)

        # 5. Final HC collapse + RMSNorm + FP32 LM Head
        if return_all_logits:
            h_fin = triton_hc_collapse_v41(h, pre_mix)
        else:
            h_fin = triton_hc_collapse_v41(h[:, -1:, :, :], pre_mix[:, -1:, :])
        h_normed = triton_rmsnorm(h_fin, self.final_norm_w, eps=RMS_NORM_EPS)
        logits_out = self.run_lm_head(h_normed)

        if pf_on:
            if self.gpu.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t_all0
            pf.n_chunks += 1
            pf.n_tokens += S
            pf.total_sec += dt
            pf.other_sec = max(
                0.0,
                pf.total_sec - (pf.engram_sec + pf.attn_sec + pf.shared_sec + pf.cpu_moe_sec + pf.disk_fetch_sec),
            )
        if capture_dspark_h:
            main_h37_38_39 = torch.cat(dspark_taps, dim=-1).contiguous()
            self._last_dspark_main_h = main_h37_38_39
            return logits_out, kv_cache, main_h37_38_39
        return logits_out, kv_cache

    @torch.no_grad()
    def verify_dspark_block(
        self,
        ids_1_to_5: Union[Sequence[int], torch.Tensor],
        cache: Optional[V41SharedKVCache] = None,
        k_moe: Optional[int] = None,
        elastic_in_ram_only: Optional[bool] = None,
        capture_dspark_h: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], V41SharedKVCache]:
        """Run one fast `S = 1..5` speculative verification pass returning `(target_logits, main_h37_38_39, cache)`.

        Uses zero-alloc small-M Tensor-Core GPU kernels, Triton batched sparse attention, overlapped
        GPU shared_expert, and C++ VNNI CPU MoE honoring exact elastic in-RAM Top-K zero-renorm!
        """
        if isinstance(ids_1_to_5, torch.Tensor):
            ids_t = ids_1_to_5.to(device=self.gpu, dtype=torch.long)
            if ids_t.ndim == 1:
                ids_t = ids_t.unsqueeze(0)
        else:
            ids_t = torch.tensor([[int(x) for x in ids_1_to_5]], dtype=torch.long, device=self.gpu)

        use_el = self.cpu_engine.get_elastic_enabled() if elastic_in_ram_only is None else bool(elastic_in_ram_only)
        if k_moe is None:
            k_use = int(self._elastic_max_k) if use_el else int(self.profile.k_max[0])
        else:
            k_use = int(k_moe)

        # Keep bit-exact FP32 `q2_kernel_mode=3` during `S=2..8` speculative verify (proven BOTH faster
        # and ~2x lower max-KL than `q2_kernel_mode=1` on Q2/Q3), and protect ALL `S` verify tokens equally
        # so accepted positions `t=1..S-1` never drop Rank-1 experts on mid layers!
        self._la_batch_tok_id += 1
        try:
            res = self._forward_batch_exact(
                input_ids=ids_t,
                cache=cache,
                return_all_logits=True,
                capture_dspark_h=bool(capture_dspark_h),
                k_moe_override=k_use,
                elastic_in_ram_only=use_el,
                protect_all_tokens=True,
            )
            if capture_dspark_h:
                logits_out, kv_cache, main_h = res
            else:
                logits_out, kv_cache = res
                main_h = None
        finally:
            if self._gpu_pf_streamer is not None and self._gpu_pf_streamer.is_allocated:
                self._gpu_pf_streamer.release(empty_cache=False)
        return logits_out, main_h, kv_cache

    @torch.no_grad()
    def forward_step(
        self,
        input_ids: torch.Tensor,
        cache: Optional[V41SharedKVCache] = None,
        return_all_logits: bool = False,
        max_layer: Optional[int] = None,
        token_id_int: Optional[int] = None,
        sync_tail: bool = True,
        ablate_map: Optional[Any] = None,
        image_mask: Optional[torch.Tensor] = None,
        emit_progress: Optional[Callable[..., Any]] = None,
    ) -> Tuple[torch.Tensor, V41SharedKVCache]:
        """Unified forward step dispatching `S == 1` to `forward_s1_fast` and `S > 1` to exact batch prefill."""
        ids = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
        B, S = int(ids.shape[0]), int(ids.shape[1])
        assert B == 1

        kv_cache = self.kv_cache if cache is None else cache
        can_use_s1 = (
            S == 1
            and self.gpu.type == "cuda"
            and HAS_TRITON
            and (kv_cache is self.kv_cache)
            and (not return_all_logits)
            and (image_mask is None)
            and (emit_progress is None)
        )
        if can_use_s1:
            return self.forward_s1_fast(
                input_ids=ids,
                cache=kv_cache,
                token_id_int=token_id_int,
                sync_tail=sync_tail,
                ablate_map=ablate_map,
                max_layer=max_layer,
            )

        return self._forward_batch_exact(
            input_ids=ids,
            cache=kv_cache,
            return_all_logits=return_all_logits,
            max_layer=max_layer,
            ablate_map=ablate_map,
            image_mask=image_mask,
            emit_progress=emit_progress,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Optional[V41SharedKVCache] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, V41SharedKVCache]:
        if cache is None:
            cache = self.new_cache()
        return self.forward_step(input_ids, cache=cache, **kwargs)

    @torch.no_grad()
    def prefill_chunked(
        self,
        token_ids: Union[Sequence[int], torch.Tensor, np.ndarray],
        chunk_size: int = 128,
        cache: Optional[V41SharedKVCache] = None,
        emit_progress: Optional[Callable[..., Any]] = None,
        ablate_map: Optional[Any] = None,
        capture_graphs_before: bool = True,
        return_all_logits: bool = False,
        elastic_in_ram_only: bool = False,
        k_moe_override: Optional[int] = None,
        use_vnni_prefill: bool = False,
        stop_event: Optional[Any] = None,
        causal_light_cone: bool = True,
    ) -> Tuple[torch.Tensor, V41SharedKVCache, Dict[str, Any]]:
        """Chunked long-context prefill with optional Elastic In-RAM VNNI acceleration & pure zero-ablation.

        Captures CUDA graphs BEFORE prefill when `use_cuda_graphs=True` and `cache` is fresh so live KV
        is never wiped after prefill.
        """
        if int(chunk_size) <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if isinstance(token_ids, torch.Tensor):
            ids_list = [int(x) for x in token_ids.detach().reshape(-1).cpu().tolist()]
        elif isinstance(token_ids, np.ndarray):
            ids_list = [int(x) for x in token_ids.reshape(-1).tolist()]
        else:
            ids_list = [int(x) for x in token_ids]
        N = len(ids_list)
        if N == 0:
            raise ValueError("token_ids must be non-empty")

        if (
            (not elastic_in_ram_only)
            and (not use_vnni_prefill)
            and N >= 8
            and self.gpu.type == "cuda"
            and HAS_TRITON
            and self._all_layers_normal()
            and (not self._force_cpu_prefill)
        ):
            r_slots = 10 if int(self.expert_cache.max_experts) < 1400 else 14
            return run_streaming_prefill_exact(
                runner=self,
                token_ids=ids_list,
                cache=cache,
                super_chunk_size=1024,
                attn_sub_chunk=min(128, int(chunk_size)),
                return_all_logits=return_all_logits,
                ablate_map=ablate_map,
                emit_progress=emit_progress,
                stop_event=stop_event,
                capture_dspark_h=False,
                capture_graphs_before=capture_graphs_before,
                k_moe_override=k_moe_override,
                ring_slots=r_slots,
                causal_light_cone=bool(causal_light_cone),
            )

        if cache is None:
            cache = self.reset_all_caches(batch_size=1)
        elif cache.get_seq_length() == 0 and self.engram.hash_state.seq_pos != 0:
            self.engram.reset(batch_size=1)

        if (
            capture_graphs_before
            and self.use_cuda_graphs
            and self.gpu.type == "cuda"
            and HAS_TRITON
            and self.cpu_engine.cudart_ready
            and self._all_layers_normal()
            and cache is self.kv_cache
            and cache.get_seq_length() == 0
        ):
            if (not self._s1_graphs_captured) or (self._graph_signature(self.profile) != self._captured_graph_sig):
                self.capture_s1_chained_graphs(force=True)
            elif self._plan_synced_engine is not self.cpu_engine:
                self._sync_native_plan_to_cpp()

        step = min(int(chunk_size), 64) if elastic_in_ram_only else int(chunk_size)
        n_chunks = (N + step - 1) // step
        t0 = time.perf_counter()
        last_logits: Optional[torch.Tensor] = None
        all_logits_parts: List[torch.Tensor] = []

        k_pf_use: Optional[int] = (
            int(k_moe_override)
            if k_moe_override is not None
            else (int(self._elastic_max_k) if elastic_in_ram_only else None)
        )

        # Activate fast 15-bit INT16 VPMADDWD VNNI batch kernel (`q2_kernel_mode=1`) during elastic S>=2 prefill,
        # restoring exact `q2_kernel_mode` cleanly in `finally`!
        saved_q2_mode: Optional[int] = None
        if use_vnni_prefill and N >= 2 and hasattr(self.cpu_engine, "get_q2_kernel_mode"):
            cur_q2 = int(self.cpu_engine.get_q2_kernel_mode())
            if cur_q2 != 1:
                saved_q2_mode = cur_q2
                self.cpu_engine.set_q2_kernel_mode(1)

        seed_dspark = bool(
            self.dspark is not None
            and cache is self.kv_cache
            and ablate_map is None
            and not self._ablate_pairs
        )
        if seed_dspark and cache.get_seq_length() == 0:
            self.dspark.reset()

        try:
            for ci, off in enumerate(range(0, N, step), start=1):
                if stop_event is not None and stop_event.is_set():
                    break
                end_i = min(N, off + step)
                seg = ids_list[off:end_i]
                inp = torch.tensor([seg], dtype=torch.long, device=self.gpu)

                def _chunk_prog_cb(ev: Any, *, _ci: int = ci, _done: int = off, _end: int = end_i) -> None:
                    if emit_progress is None:
                        return
                    ev_out = dict(ev) if isinstance(ev, dict) else {"progress": ev}
                    ev_out["chunk"] = _ci
                    ev_out["total_chunks"] = n_chunks
                    ev_out["done_tokens"] = _done
                    ev_out["total_tokens"] = N
                    _emit_progress_safe(emit_progress, ev_out, _done, N, time.perf_counter() - t0)

                chunk_start_pos = cache.get_seq_length()
                need_dspark_cap = bool(seed_dspark and (end_i > N - SLIDING_WINDOW))
                is_final_chunk = end_i >= N
                if need_dspark_cap:
                    last_logits, cache, main_h_chunk = self._forward_batch_exact(
                        inp,
                        cache=cache,
                        return_all_logits=return_all_logits,
                        ablate_map=ablate_map,
                        emit_progress=_chunk_prog_cb if emit_progress is not None else None,
                        capture_dspark_h=True,
                        k_moe_override=k_pf_use,
                        elastic_in_ram_only=elastic_in_ram_only,
                        protect_last_token=is_final_chunk,
                        protect_first_token=(not elastic_in_ram_only),
                    )
                    assert self.dspark is not None
                    self.dspark.seed_prefill(main_h_chunk, start_pos=chunk_start_pos)
                else:
                    last_logits, cache = self._forward_batch_exact(
                        inp,
                        cache=cache,
                        return_all_logits=return_all_logits,
                        ablate_map=ablate_map,
                        emit_progress=_chunk_prog_cb if emit_progress is not None else None,
                        k_moe_override=k_pf_use,
                        elastic_in_ram_only=elastic_in_ram_only,
                        protect_last_token=is_final_chunk,
                        protect_first_token=(not elastic_in_ram_only),
                    )
                if return_all_logits:
                    all_logits_parts.append(last_logits)
                if emit_progress is not None:
                    _emit_progress_safe(
                        emit_progress,
                        {
                            "type": "progress",
                            "chunk": ci,
                            "total_chunks": n_chunks,
                            "layer": NUM_LAYERS,
                            "total_layers": NUM_LAYERS,
                            "done_tokens": end_i,
                            "total_tokens": N,
                            "cached_experts": len(self.expert_cache.cache),
                        },
                        end_i,
                        N,
                        time.perf_counter() - t0,
                    )
        finally:
            if saved_q2_mode is not None:
                self.cpu_engine.set_q2_kernel_mode(saved_q2_mode)
            if self._gpu_pf_streamer is not None and self._gpu_pf_streamer.is_allocated:
                self._gpu_pf_streamer.release(empty_cache=False)

        if self.gpu.type == "cuda":
            torch.cuda.synchronize()
        pf_sec = time.perf_counter() - t0
        out_logits = (
            (torch.cat(all_logits_parts, dim=1) if all_logits_parts else None)
            if return_all_logits
            else last_logits
        )
        return out_logits, cache, {
            "n_prompt_tokens": N,
            "chunk_size": step,
            "n_chunks": n_chunks,
            "prefill_sec": round(pf_sec, 4),
            "prefill_tok_per_s": round(N / max(1e-6, pf_sec), 2),
            "stopped": bool(stop_event is not None and stop_event.is_set()),
        }

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 48,
        stop_eos: bool = True,
        chunk_size: int = 128,
    ) -> Dict[str, Any]:
        """Greedy prefill + S=1 decode benchmark helper with automatic hot-spin worker management."""
        self.expert_cache.reset_stats()
        logits, cache, pf_info = self.prefill_chunked(
            prompt_ids, chunk_size=chunk_size, cache=None, capture_graphs_before=True
        )
        first_logits = logits[0, -1].detach().float().cpu().clone()
        nxt = int(first_logits.argmax().item())
        gen: List[int] = [nxt]

        self.expert_cache.reset_stats()
        self.reset_eff_k_stats()
        if self.gpu.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.gpu)
            torch.cuda.synchronize()

        use_fast_next = bool(
            self.use_cuda_graphs
            and self._s1_graphs_captured
            and self.cpu_engine.cudart_ready
            and self._all_layers_normal()
            and self.profile.lm_head_in_tail
            and self._s1_logits_gpu is not None
            and (self.layer_tap_fn is None)
            and (not self._has_active_surgery_hook())
        )
        tok_buf = torch.empty((1, 1), dtype=torch.long, device=self.gpu)
        t_d0 = time.perf_counter()
        n_dec = 0

        try:
            if self.spin_timeout_us > 0:
                self.cpu_engine.decode_spin_begin(self.spin_timeout_us)
            for dec_i in range(max(0, int(max_new_tokens) - 1)):
                if stop_eos and nxt == self.eos_token_id:
                    break
                tok_buf[0, 0] = nxt
                lg, cache = self.forward_s1_fast(
                    input_ids=tok_buf, cache=cache, token_id_int=nxt, sync_tail=True
                )
                if use_fast_next:
                    nxt = int(self._next_tok_cview[0])
                else:
                    nxt = int(lg[0, -1].argmax().item())
                gen.append(nxt)
                n_dec += 1
        finally:
            self.cpu_engine.decode_spin_end()

        if self.gpu.type == "cuda":
            torch.cuda.synchronize()
        decode_sec = time.perf_counter() - t_d0
        s_per_tok = decode_sec / max(1, n_dec)
        text = ""
        if self.tok is not None:
            try:
                text = self.tok.decode(gen, skip_special_tokens=True).strip()
            except TypeError:
                text = self.tok.decode(gen).strip()
            except Exception:
                text = ""
        r_stats = self.get_routing_stats()
        peak_gb = (torch.cuda.max_memory_allocated(self.gpu) / (1024**3)) if self.gpu.type == "cuda" else 0.0
        return {
            "gen_ids": gen,
            "text": text,
            "n_tokens": len(gen),
            "n_decode_calls": n_dec,
            "prefill_sec": pf_info["prefill_sec"],
            "prefill_tok_per_s": pf_info["prefill_tok_per_s"],
            "decode_sec": round(decode_sec, 4),
            "decode_s_per_tok": round(s_per_tok, 4),
            "decode_tok_per_s": round(1.0 / max(1e-6, s_per_tok), 3),
            "decode_misses": int(self.expert_cache.stat_misses),
            "decode_requests": int(self.expert_cache.stat_requests),
            "avg_eff_k_active_moe": r_stats["avg_eff_k_active_moe"],
            "avg_eff_k_all40_moe": r_stats["avg_eff_k_all40_moe"],
            "peak_vram_gb": round(peak_gb, 3),
        }

    @torch.no_grad()
    def generate_dspark(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 64,
        stop_eos: bool = True,
        chunk_size: int = 128,
        conf_threshold: float = 0.25,
        max_draft: int = 4,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        k_moe: Optional[int] = None,
        elastic_in_ram_only: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Lossless DSpark 5-token block speculative generation & benchmark helper."""
        if self.dspark is None:
            raise RuntimeError("DSpark drafter not enabled; call `runner.enable_dspark(...)` first")
        dspark = self.dspark
        dspark.reset_stats()
        self.expert_cache.reset_stats()
        logits, cache, pf_info = self.prefill_chunked(
            prompt_ids, chunk_size=chunk_size, cache=None, capture_graphs_before=True
        )
        first_logits = logits[0, -1].detach().float()
        if float(temperature) <= 0.0:
            nxt = int(first_logits.argmax().item())
        else:
            from engine.dspark_drafter import _sample_from_logits

            nxt = _sample_from_logits(first_logits, temperature=temperature, top_p=top_p, top_k=top_k)

        gen: List[int] = [nxt]
        self.expert_cache.reset_stats()
        self.reset_eff_k_stats()
        dspark.reset_stats()
        if self.gpu.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.gpu)
            torch.cuda.synchronize()

        n_steps = 0
        total_emitted = 0
        total_drafted = 0
        total_draft_acc = 0
        draft_sec = 0.0
        verify_sec = 0.0
        peak_rss_gb = psutil.Process().memory_info().rss / (1024**3)
        t_d0 = time.perf_counter()

        try:
            if self.spin_timeout_us > 0:
                self.cpu_engine.decode_spin_begin(self.spin_timeout_us)
            while len(gen) < int(max_new_tokens):
                if stop_eos and nxt == self.eos_token_id:
                    break
                cur_seq = cache.get_seq_length()
                if cur_seq + 2 >= cache.seq_cap:
                    break
                rem_new = int(max_new_tokens) - len(gen)
                step_max_d = min(int(max_draft), rem_new, max(0, cache.seq_cap - cur_seq - 2))

                td0 = time.perf_counter()
                draft_toks, _ = dspark.draft_block(
                    accepted_tok_id=nxt,
                    last_main_h37_38_39=None,
                    cur_pos=cur_seq - 1,
                    conf_threshold=float(conf_threshold),
                    max_draft=step_max_d,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                )
                draft_sec += time.perf_counter() - td0
                total_drafted += len(draft_toks)

                verify_ids = [nxt] + list(draft_toks)
                k_ver = len(verify_ids)
                kv_snap = cache.snapshot_speculative_state(max_draft_len=k_ver)
                eng_snap = self.engram.snapshot_state()

                tv0 = time.perf_counter()
                t_logits, main_h, cache = self.verify_dspark_block(
                    verify_ids,
                    cache=cache,
                    k_moe=k_moe,
                    elastic_in_ram_only=elastic_in_ram_only,
                )
                acc_drafts, n_acc, bonus_tok = dspark.verify_and_accept(
                    t_logits[0],
                    draft_toks,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                )
                assert bonus_tok is not None

                # Truncate cleanly at EOS or max_new_tokens BEFORE committing to KV/Engram/DSpark
                stop_hit = False
                kept_drafts: List[int] = []
                for dt_id in acc_drafts:
                    if len(gen) + len(kept_drafts) >= int(max_new_tokens):
                        stop_hit = True
                        break
                    if stop_eos and dt_id == self.eos_token_id:
                        kept_drafts.append(dt_id)
                        stop_hit = True
                        break
                    kept_drafts.append(dt_id)

                eff_acc = len(kept_drafts)
                committed_len = 1 + (eff_acc - 1 if (stop_hit and kept_drafts and kept_drafts[-1] == self.eos_token_id) else eff_acc)
                cache.rollback_speculative_state(kv_snap, accepted_len=committed_len)
                if committed_len < k_ver:
                    self.engram.rollback_to(eng_snap, verify_ids[:committed_len])
                dspark.commit_accepted(main_h[:, :committed_len, :], start_pos=cur_seq)
                verify_sec += time.perf_counter() - tv0

                gen.extend(kept_drafts)
                emitted_now = len(kept_drafts)
                total_draft_acc += eff_acc

                if (not stop_hit) and len(gen) < int(max_new_tokens):
                    gen.append(int(bonus_tok))
                    emitted_now += 1
                    nxt = int(bonus_tok)
                    if stop_eos and nxt == self.eos_token_id:
                        stop_hit = True
                else:
                    nxt = kept_drafts[-1] if kept_drafts else int(bonus_tok)

                total_emitted += emitted_now
                n_steps += 1
                rss_now = psutil.Process().memory_info().rss / (1024**3)
                if rss_now > peak_rss_gb:
                    peak_rss_gb = rss_now
                if stop_hit:
                    break
        finally:
            self.cpu_engine.decode_spin_end()

        if self.gpu.type == "cuda":
            torch.cuda.synchronize()
        decode_sec = time.perf_counter() - t_d0
        text = ""
        if self.tok is not None:
            try:
                text = self.tok.decode(gen, skip_special_tokens=True).strip()
            except Exception:
                text = ""
        peak_vram_gb = (torch.cuda.max_memory_allocated(self.gpu) / (1024**3)) if self.gpu.type == "cuda" else 0.0
        r_stats = self.get_routing_stats()
        return {
            "gen_ids": gen,
            "text": text,
            "n_tokens": len(gen),
            "n_emitted_spec": total_emitted,
            "n_steps": n_steps,
            "alpha": round(total_emitted / max(1, n_steps), 3),
            "draft_accept_rate_pct": round(100.0 * total_draft_acc / max(1, total_drafted), 1),
            "avg_draft_ms": round(1000.0 * draft_sec / max(1, n_steps), 2),
            "avg_verify_ms": round(1000.0 * verify_sec / max(1, n_steps), 2),
            "decode_sec": round(decode_sec, 4),
            "decode_tok_per_s": round(total_emitted / max(1e-6, decode_sec), 3),
            "prefill_sec": pf_info["prefill_sec"],
            "decode_misses": int(self.expert_cache.stat_misses),
            "decode_requests": int(self.expert_cache.stat_requests),
            "avg_eff_k_active_moe": r_stats["avg_eff_k_active_moe"],
            "peak_vram_gb": round(peak_vram_gb, 3),
            "peak_rss_gb": round(peak_rss_gb, 3),
            "dspark_stats": dspark.stats(),
        }


# ============================================================================
# 4. STRICTLY READ-ONLY DUAL-DRIVE V4.1 RUNNER LOADER
# ============================================================================

class _RustTokenizerCompat:
    """Thin HF-fast-compatible wrapper around Rust `tokenizers.Tokenizer` (zero transformers dependency).

    Exposes `.backend_tokenizer` pointing directly to the underlying `tokenizers.Tokenizer`
    so DeepSeek-V4.1's official `encoding.tokenize_prompt(prompt, tok)` works natively.
    """

    is_fast: bool = True

    def __init__(self, raw_tok: Any, eos_token_id: int = 1, bos_token_id: int = 0, pad_token_id: int = 2) -> None:
        self._raw = raw_tok
        self.backend_tokenizer = raw_tok
        self.eos_token_id = int(eos_token_id)
        self.bos_token_id = int(bos_token_id)
        self.pad_token_id = int(pad_token_id)
        self.bos_token: Optional[str] = raw_tok.id_to_token(self.bos_token_id)
        self.eos_token: Optional[str] = raw_tok.id_to_token(self.eos_token_id)
        self.pad_token: Optional[str] = raw_tok.id_to_token(self.pad_token_id)

    @property
    def vocab_size(self) -> int:
        return int(self._raw.get_vocab_size(with_added_tokens=False))

    def __len__(self) -> int:
        return int(self._raw.get_vocab_size(with_added_tokens=True))

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._raw.get_vocab(with_added_tokens=True))

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        enc = self._raw.encode(str(text), add_special_tokens=bool(add_special_tokens))
        return [int(x) for x in enc.ids]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        ids_int = [int(x) for x in token_ids]
        return str(self._raw.decode(ids_int, skip_special_tokens=bool(skip_special_tokens)))

    def convert_tokens_to_ids(self, token: Any) -> Any:
        if isinstance(token, str):
            tid = self._raw.token_to_id(token)
            return int(tid) if tid is not None else -1
        return [self.convert_tokens_to_ids(t) for t in token]

    def convert_ids_to_tokens(self, ids: Any) -> Any:
        if isinstance(ids, (int, np.integer)):
            return self._raw.id_to_token(int(ids))
        return [self._raw.id_to_token(int(i)) for i in ids]

    def token_to_id(self, token: str) -> Optional[int]:
        return self._raw.token_to_id(token)

    def id_to_token(self, tid: int) -> Optional[str]:
        return self._raw.id_to_token(int(tid))


def _load_tokenizer_best_effort(model_dir: Path) -> Tuple[Any, int]:
    """Load tokenizer + EOS token ID strictly read-only without requiring transformers."""
    eos_id = 1
    bos_id = 0
    pad_id = 2
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
            raw_eos = cfg.get("eos_token_id", text_cfg.get("eos_token_id"))
            if raw_eos is not None:
                eos_id = int(raw_eos[0] if isinstance(raw_eos, list) else raw_eos)
            raw_bos = cfg.get("bos_token_id", text_cfg.get("bos_token_id"))
            if raw_bos is not None:
                bos_id = int(raw_bos)
            raw_pad = cfg.get("pad_token_id", text_cfg.get("pad_token_id"))
            if raw_pad is not None:
                pad_id = int(raw_pad)
        except Exception:
            pass

    tok_json = model_dir / "tokenizer.json"
    try:
        from tokenizers import Tokenizer

        if tok_json.is_file():
            raw = Tokenizer.from_file(str(tok_json))
            return _RustTokenizerCompat(raw, eos_token_id=eos_id, bos_token_id=bos_id, pad_token_id=pad_id), eos_id
    except Exception:
        pass

    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        if getattr(tok, "eos_token_id", None) is not None:
            eos_id = int(tok.eos_token_id)
        return tok, eos_id
    except Exception:
        return None, eos_id


def _has_valid_v41_disk_cache(cache_dir: Optional[Path]) -> Tuple[bool, Optional[Dict[str, Any]]]:
    if cache_dir is None:
        return False, None
    mp = Path(cache_dir) / "manifest.json"
    if not mp.is_file():
        return False, None
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return False, None
    ok = (
        int(meta.get("version", -1)) == MANIFEST_VERSION
        and int(meta.get("num_layers", -1)) == NUM_LAYERS
        and int(meta.get("num_experts", -1)) == NUM_EXPERTS
        and int(meta.get("hidden_size", -1)) == D_HIDDEN
        and int(meta.get("moe_intermediate_size", -1)) == D_INTER
    )
    return ok, (meta if ok else None)


def load_v41_elastic_runner(
    model_dir: Path,
    engram_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    isa: str = "auto",
    num_threads: int = 0,
    q2_kernel_mode: int = 3,
    kv_seq_cap: int = 131072,
    diet_preset: str = "auto",
    lm_head_mode: str = "mixed",
    engram_cache_mb: int = 128,
    use_cuda_graphs: bool = True,
    ram_cap_gb: float = 22.0,
    gpu_hot_hub_vram_gb: float = -1.0,
    prefer_mxfp4_raw: bool = True,
    turbo_lossy: bool = False,
) -> ElasticV41MoERunner:
    """Strictly read-only dual-drive loader for DeepSeek-V4.1-Flash (`ElasticV41MoERunner`).

    Defaults to 100% lossless untouched official `FMT_MXFP4_RAW` experts (0% Q2/Q3 quant, 0 GB extra
    disk cache) with monotonic gradient VRAM scaling (`resolve_gradient_hardware_plan`).
    Opt-in Q3/Q2 acceleration is enabled only when `prefer_mxfp4_raw=False`.
    """
    t0 = time.perf_counter()
    preset = str(diet_preset).lower().strip()
    if preset == "auto":
        tot_vram_gib = (
            torch.cuda.get_device_properties(0).total_memory / float(1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        grad_plan = resolve_gradient_hardware_plan(
            total_vram_gib=tot_vram_gib,
            total_ram_gib=float(ram_cap_gb) * 1.45 if float(ram_cap_gb) > 0 else 64.0,
            turbo_lossy=bool(turbo_lossy or (not prefer_mxfp4_raw)),
            diet_preset="auto",
        )
        preset = str(grad_plan["diet_preset"])
    if preset not in ATTN_SCHEME_MAPS:
        raise ValueError(f"Unknown diet_preset={diet_preset!r}; choices: ['auto', *ATTN_SCHEME_MAPS.keys()]")
    lm_mode = str(lm_head_mode).lower().strip()
    if lm_mode not in ("mixed", "bf16_cpu"):
        raise ValueError(f"lm_head_mode must be 'mixed' or 'bf16_cpu', got {lm_head_mode!r}")

    attn_map = ATTN_SCHEME_MAPS[preset]
    m_dir = Path(model_dir)
    e_dir = Path(engram_dir) if engram_dir is not None else None
    c_dir = Path(cache_dir) if cache_dir is not None else None
    gpu = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    eff_threads = int(num_threads) if int(num_threads) > 0 else max(4, min(16, int(os.cpu_count() or 12)))
    cpu_engine = get_elastic_cpu_engine(
        isa=isa,
        num_threads=eff_threads,
        q2_kernel_mode=int(q2_kernel_mode),
        init_cudart=(gpu.type == "cuda"),
    )

    shard_idx = DualDriveShardIndex(m_dir, engram_dir=e_dir)
    tok, eos_id = _load_tokenizer_best_effort(m_dir)

    # 1. CPU shadow embedding (0 VRAM)
    embed = CPUShadowEmbedding.from_shard_index(
        shard_idx, target_device=gpu, tensor_name="embed.weight", pin_memory=False
    )

    # 2. LM Head (mixed INT4/INT8 GPU FP32 logits OR exact BF16 CPU fallback)
    head_w_cpu = shard_idx.read_tensor("head.weight").contiguous()
    if lm_mode == "mixed":
        lm_head_mixed: Optional[OutlierRowMixedLmHeadV15] = OutlierRowMixedLmHeadV15.from_bf16_cpu(
            head_w_cpu, gpu, bpe_head_rows=8192, outlier_tail_rows=2048
        )
        lm_head_bf16_cpu: Optional[torch.Tensor] = None
        del head_w_cpu
    else:
        lm_head_mixed = None
        lm_head_bf16_cpu = head_w_cpu

    # 3. Final RMSNorm weight (`[5120]` BF16 on GPU)
    final_norm_w = shard_idx.read_tensor("norm.weight").to(device=gpu, dtype=torch.bfloat16).contiguous()

    # 4. Sequential per-layer backbone loading (L0..L39; frees host temps per layer!)
    layers: List[V41LayerModule] = []
    bn_qb_f, nw_qb_f = DEFAULT_FP8_CFGS["q_b_proj"]
    bn_qb_i, nw_qb_i = DEFAULT_INT4_CFGS["q_b_proj"]
    bn_oa_f, nw_oa_f = DEFAULT_FP8_CFGS["o_a_proj"]
    bn_oa_i, nw_oa_i = DEFAULT_INT4_CFGS["o_a_proj"]
    bn_ob_f, nw_ob_f = DEFAULT_FP8_CFGS["o_b_proj"]
    bn_ob_i, nw_ob_i = DEFAULT_INT4_CFGS["o_b_proj"]
    bn_iq, nw_iq = DEFAULT_FP8_CFGS["indexer_qb"]

    for li in range(NUM_LAYERS):
        pfx = f"layers.{li}."

        attn_norm_w = shard_idx.read_tensor(pfx + "attn_norm.weight").to(device=gpu, dtype=torch.bfloat16).contiguous()
        ffn_norm_w = shard_idx.read_tensor(pfx + "ffn_norm.weight").to(device=gpu, dtype=torch.bfloat16).contiguous()
        q_norm_w = shard_idx.read_tensor(pfx + "attn.q_norm.weight").to(device=gpu, dtype=torch.bfloat16).contiguous()
        kv_norm_w = shard_idx.read_tensor(pfx + "attn.kv_norm.weight").to(device=gpu, dtype=torch.bfloat16).contiguous()
        attn_sink = shard_idx.read_tensor(pfx + "attn.attn_sink").to(device=gpu, dtype=torch.float32).contiguous()

        hc_attn_fn = shard_idx.read_tensor(pfx + "hc_attn_fn").to(device=gpu, dtype=torch.float32).contiguous()
        hc_attn_base = shard_idx.read_tensor(pfx + "hc_attn_base").to(device=gpu, dtype=torch.float32).contiguous()
        hc_attn_scale = shard_idx.read_tensor(pfx + "hc_attn_scale").to(device=gpu, dtype=torch.float32).contiguous()
        hc_ffn_fn = shard_idx.read_tensor(pfx + "hc_ffn_fn").to(device=gpu, dtype=torch.float32).contiguous()
        hc_ffn_base = shard_idx.read_tensor(pfx + "hc_ffn_base").to(device=gpu, dtype=torch.float32).contiguous()
        hc_ffn_scale = shard_idx.read_tensor(pfx + "hc_ffn_scale").to(device=gpu, dtype=torch.float32).contiguous()

        # Fused [wq_a; wkv] native FP8 [32, 32] UE8M0
        w_qa = shard_idx.read_tensor(pfx + "attn.wq_a.weight").to(gpu)
        s_qa = shard_idx.read_tensor(pfx + "attn.wq_a.scale").to(gpu)
        w_kv = shard_idx.read_tensor(pfx + "attn.wkv.weight").to(gpu)
        s_kv = shard_idx.read_tensor(pfx + "attn.wkv.scale").to(gpu)
        fused_qakv = FastFusedQaKvFP8V13.from_raw(w_qa, s_qa, w_kv, s_kv, block_n=8, num_warps=4)
        del w_qa, s_qa, w_kv, s_kv

        # wq_b (`[32768, 1280]`)
        w_qb = shard_idx.read_tensor(pfx + "attn.wq_b.weight")
        s_qb = shard_idx.read_tensor(pfx + "attn.wq_b.scale")
        if attn_map["q_b"] == "fp8":
            wq_b: Union[FastFP8LinearV8, FastINT4G128LinearV8] = FastFP8LinearV8(
                w_qb.to(gpu), s_qb.to(gpu), n_groups=1, block_n=bn_qb_f, num_warps=nw_qb_f
            )
        else:
            wq_b = FastINT4G128LinearV8.from_fp8(
                w_qb, s_qb, n_groups=1, symmetric=False, device=gpu, block_n=bn_qb_i, num_warps=nw_qb_i
            )
        del w_qb, s_qb

        # wo_a (`[8192, 4096]`, n_groups=8)
        w_oa = shard_idx.read_tensor(pfx + "attn.wo_a.weight")
        s_oa = shard_idx.read_tensor(pfx + "attn.wo_a.scale")
        oa_scheme = attn_map["o_a"]
        oa_is_fp8 = (oa_scheme == "fp8") or (oa_scheme == "core_fp8" and li in CORE_FP8_LAYERS)
        if oa_is_fp8:
            wo_a: Union[FastFP8LinearV8, FastINT4G128LinearV8] = FastFP8LinearV8(
                w_oa.to(gpu), s_oa.to(gpu), n_groups=O_GROUPS, block_n=bn_oa_f, num_warps=nw_oa_f
            )
        else:
            wo_a = FastINT4G128LinearV8.from_fp8(
                w_oa, s_oa, n_groups=O_GROUPS, symmetric=False, device=gpu, block_n=bn_oa_i, num_warps=nw_oa_i
            )
        del w_oa, s_oa

        # wo_b (`[5120, 8192]`, n_groups=1)
        w_ob = shard_idx.read_tensor(pfx + "attn.wo_b.weight")
        s_ob = shard_idx.read_tensor(pfx + "attn.wo_b.scale")
        if attn_map["o_b"] == "fp8":
            wo_b: Union[FastFP8LinearV8, FastINT4G128LinearV8] = FastFP8LinearV8(
                w_ob.to(gpu), s_ob.to(gpu), n_groups=1, block_n=bn_ob_f, num_warps=nw_ob_f
            )
        else:
            wo_b = FastINT4G128LinearV8.from_fp8(
                w_ob, s_ob, n_groups=1, symmetric=False, device=gpu, block_n=bn_ob_i, num_warps=nw_ob_i
            )
        del w_ob, s_ob

        # GPU Shared Expert (H=5120, I=2304, swiglu_limit=10.0)
        sw1_w = shard_idx.read_tensor(pfx + "ffn.shared_experts.w1.weight")
        sw1_s = shard_idx.read_tensor(pfx + "ffn.shared_experts.w1.scale")
        sw3_w = shard_idx.read_tensor(pfx + "ffn.shared_experts.w3.weight")
        sw3_s = shard_idx.read_tensor(pfx + "ffn.shared_experts.w3.scale")
        sw2_w = shard_idx.read_tensor(pfx + "ffn.shared_experts.w2.weight")
        sw2_s = shard_idx.read_tensor(pfx + "ffn.shared_experts.w2.scale")
        sh_mode = "fp8" if (preset == "all_fp8" or li in CORE_FP8_LAYERS) else "int4"
        shared_expert = GpuSharedExpertV8(
            w1_w=sw1_w,
            w1_s=sw1_s,
            w3_w=sw3_w,
            w3_s=sw3_s,
            w2_w=sw2_w,
            w2_s=sw2_s,
            device=gpu,
            mode=sh_mode,
            swiglu_limit=SWIGLU_LIMIT,
        )
        del sw1_w, sw1_s, sw3_w, sw3_s, sw2_w, sw2_s

        # MoE Router Gate (weight BF16, bias FP32, optional bias_vl FP32)
        gate_w = shard_idx.read_tensor(pfx + "ffn.gate.weight").to(device=gpu, dtype=torch.bfloat16).contiguous()
        gate_b = shard_idx.read_tensor(pfx + "ffn.gate.bias").to(device=gpu, dtype=torch.float32).contiguous()
        k_bvl = pfx + "ffn.gate.bias_vl"
        gate_b_vl = (
            shard_idx.read_tensor(k_bvl).to(device=gpu, dtype=torch.float32).contiguous()
            if shard_idx.has_tensor(k_bvl)
            else None
        )
        gate = V41GateModule(gate_w, gate_b, bias_vl=gate_b_vl)

        # Compressor on KV source layers (L2, L8, L14 ratio=2 FP32; L20 ratio=1 BF16)
        comp_wkv: Optional[torch.Tensor] = None
        comp_wgate: Optional[torch.Tensor] = None
        comp_norm: Optional[torch.Tensor] = None
        if li in _KV_SOURCE_SET:
            ratio = COMPRESS_RATIOS_40[li]
            c_dt = torch.float32 if ratio > 1 else torch.bfloat16
            comp_wkv = shard_idx.read_tensor(pfx + "attn.compressor.wkv.weight").to(device=gpu, dtype=c_dt).contiguous()
            if ratio > 1:
                comp_wgate = (
                    shard_idx.read_tensor(pfx + "attn.compressor.wgate.weight")
                    .to(device=gpu, dtype=torch.float32)
                    .contiguous()
                )
            comp_norm = (
                shard_idx.read_tensor(pfx + "attn.compressor.norm.weight")
                .to(device=gpu, dtype=torch.bfloat16)
                .contiguous()
            )

        # Indexer on L2, L8, L14, L20, L24, L28, L32, L36 (+ wk/k_norm on L2, L8, L14, L20)
        idx_wq_b: Optional[FastFP8LinearV8] = None
        idx_weights_proj: Optional[torch.Tensor] = None
        idx_wk: Optional[torch.Tensor] = None
        idx_k_norm: Optional[torch.Tensor] = None
        if li in _DYNAMIC_INDEX_LAYERS:
            iw_qb = shard_idx.read_tensor(pfx + "attn.indexer.wq_b.weight").to(gpu)
            is_qb = shard_idx.read_tensor(pfx + "attn.indexer.wq_b.scale").to(gpu)
            idx_wq_b = FastFP8LinearV8(iw_qb, is_qb, n_groups=1, block_n=bn_iq, num_warps=nw_iq)
            del iw_qb, is_qb
            idx_weights_proj = (
                shard_idx.read_tensor(pfx + "attn.indexer.weights_proj.weight")
                .to(device=gpu, dtype=torch.bfloat16)
                .contiguous()
            )
            if li in _KV_SOURCE_SET:
                idx_wk = (
                    shard_idx.read_tensor(pfx + "attn.indexer.wk.weight")
                    .to(device=gpu, dtype=torch.bfloat16)
                    .contiguous()
                )
                idx_k_norm = (
                    shard_idx.read_tensor(pfx + "attn.indexer.k_norm.weight")
                    .to(device=gpu, dtype=torch.bfloat16)
                    .contiguous()
                )

        layers.append(
            V41LayerModule(
                layer_id=li,
                attn_norm_w=attn_norm_w,
                ffn_norm_w=ffn_norm_w,
                q_norm_w=q_norm_w,
                kv_norm_w=kv_norm_w,
                attn_sink=attn_sink,
                hc_attn_fn=hc_attn_fn,
                hc_attn_base=hc_attn_base,
                hc_attn_scale=hc_attn_scale,
                hc_ffn_fn=hc_ffn_fn,
                hc_ffn_base=hc_ffn_base,
                hc_ffn_scale=hc_ffn_scale,
                fused_qakv=fused_qakv,
                wq_b=wq_b,
                wo_a=wo_a,
                wo_b=wo_b,
                shared_expert=shared_expert,
                gate=gate,
                comp_wkv=comp_wkv,
                comp_wgate=comp_wgate,
                comp_norm=comp_norm,
                idx_wq_b=idx_wq_b,
                idx_weights_proj=idx_weights_proj,
                idx_wk=idx_wk,
                idx_k_norm=idx_k_norm,
            )
        )
        if (li & 7) == 7:
            gc.collect()

    # 5. Engram Runtime (L1 & L14 async Windows IOCP NVMe direct)
    tok_src: Any = (m_dir / "tokenizer.json") if (m_dir / "tokenizer.json").is_file() else tok
    engram = V41EngramModule(
        tokenizer_or_path=tok_src,
        shard_index=shard_idx,
        engram_dir=e_dir,
        device=gpu,
        wkv_mode=attn_map["engram_wkv"],
        native_bridge=cpu_engine,
        cache_mb=int(engram_cache_mb),
        use_direct_io=True,
    )

    # 6. Shared-KV Cache (GPU-resident <= 131,072; tiered host-pinned or lazy NVMe CKV up to 1,048,576)
    kv_host_tier = bool(float(ram_cap_gb) >= 34.0)
    kv_cache = V41SharedKVCache(
        seq_cap=int(kv_seq_cap),
        device=gpu,
        max_batch_size=1,
        enable_host_tier=kv_host_tier,
    )

    # 7. Expert Cache: Default 100% lossless untouched official `MXFP4_RAW` sealed OS slabs (0 GB disk cache!),
    #    or opt-in Q2/Q3 `DiskBackedSlabCache` ONLY when `prefer_mxfp4_raw=False` and v2 cache is present.
    has_v2_cache, v2_meta = _has_valid_v41_disk_cache(c_dir) if (not prefer_mxfp4_raw) else (False, None)
    if (not prefer_mxfp4_raw) and has_v2_cache and c_dir is not None and v2_meta is not None:
        scheme_name = str(v2_meta.get("scheme_name", "V41_EDGE5_Q3_MID35_Q2"))
        disk_store = ZeroTranscodeDiskStore(
            cache_dir=c_dir,
            model_dir=m_dir,
            create_if_missing=False,
            scheme_name=scheme_name,
        )
        fmt_budget = compute_slab_slot_budget(float(ram_cap_gb), layer_fmt_map=disk_store.layer_fmt)
        max_slots = max(32, sum(fmt_budget.values()))
        expert_cache: CausalQuantV14ExpertCache = DiskBackedSlabCache(
            shard_index=shard_idx,
            cpu_engine=cpu_engine,
            disk_store=disk_store,
            max_experts=max_slots,
            num_io_workers=8,
            lazy_persist=False,
        )
        expert_cache.fmt_max_slots = dict(fmt_budget)
        cache_kind = f"DiskBackedSlabCache({scheme_name}, cached={disk_store.cached_count()}/15360, budget={max_slots})"
    else:
        raw_fmt_map = {li: FMT_MXFP4_RAW for li in range(NUM_LAYERS)}
        fmt_budget = compute_slab_slot_budget(float(ram_cap_gb), layer_fmt_map=raw_fmt_map)
        max_slots = max(32, sum(fmt_budget.values()))
        expert_cache = DiskBackedSlabCache(
            shard_index=shard_idx,
            cpu_engine=cpu_engine,
            disk_store=None,
            max_experts=max_slots,
            num_io_workers=8,
            lazy_persist=False,
            scheme_name="MXFP4_RAW",
        )
        expert_cache.fmt_max_slots = dict(fmt_budget)
        cache_kind = f"DiskBackedSlabCache(MXFP4_RAW 0%-quant direct-safetensors, budget={max_slots})"

    gc.collect()
    if gpu.type == "cuda":
        torch.cuda.empty_cache()

    runner = ElasticV41MoERunner(
        model_dir=m_dir,
        engram_dir=e_dir,
        cache_dir=c_dir,
        shard_idx=shard_idx,
        cpu_engine=cpu_engine,
        expert_cache=expert_cache,
        embed=embed,
        engram=engram,
        kv_cache=kv_cache,
        layers=layers,
        final_norm_w=final_norm_w,
        lm_head_mode=lm_mode,
        lm_head_mixed=lm_head_mixed,
        lm_head_bf16_cpu=lm_head_bf16_cpu,
        gpu=gpu,
        diet_preset=preset,
        use_cuda_graphs=use_cuda_graphs,
        tok=tok,
        eos_token_id=eos_id,
        gpu_hot_hub_vram_gb=float(gpu_hot_hub_vram_gb),
    )

    vram_gb = (torch.cuda.memory_allocated(gpu) / (1024**3)) if gpu.type == "cuda" else 0.0
    rss_gb = psutil.Process().memory_info().rss / (1024**3)
    print(
        f"[V4.1 ElasticMoE Ready in {time.perf_counter() - t0:.1f}s] "
        f"diet={preset} lm={lm_mode} kv={kv_seq_cap}({kv_cache.tier_mode}) | "
        f"cache={cache_kind} | ISA={cpu_engine.isa_name} T={cpu_engine.num_threads} | "
        f"VRAM={vram_gb:.3f}GiB | RSS={rss_gb:.2f}GiB",
        flush=True,
    )
    return runner


__all__ = [
    "V41_STAGE_RANGES",
    "PrefillBreakdownV41",
    "V41GateModule",
    "V41LayerModule",
    "ElasticV41MoERunner",
    "run_bf16_gate_gemv_s1",
    "load_v41_elastic_runner",
]
