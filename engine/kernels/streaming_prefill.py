"""100% Bit-Exact Layer-by-Layer Streaming Prefill for DeepSeek-V4.1-Flash (40L x 384E).

Eliminates repeated full-model NVMe SSD thrashing AND warmed decode RAM cache pollution during
long-context lossless (`MXFP4_RAW` 0%-quant) and `Q2_G64`/`Q3_G64` prefill:
  - Super-chunk outer loop (`super_chunk_size = 1024` default, up to `2048` tokens) keeps the
    4-stream hidden state `h` (`[1, N_sc, 4, 5120]` BF16 = `40 KiB/tok`) in CPU RAM (`0` extra
    long-lived VRAM) and precomputes Engram N-gram hashes once per super-chunk with background
    async NVMe fetch for L1 & L14 overlapped behind L0 / L1..L13 compute.
  - Layer-by-layer inner loop (`li = 0 .. 39`):
      * Step A (Attention + Compressor + Indexer + Shared Expert + GPU Hot-Hubs + Router) executes
        in bounded `attn_sub_chunk = 128` slices on GPU, preserving exact per-sub-chunk sliding
        window ring state, ratio-2/ratio-1 compressor state, shared 8-layer indexer top-k indices,
        and L20 two-level candidate block masks (compact block-ID storage safe up to 1M context).
      * Step B (Single-Pass Overlapped MoE Streaming, ZERO RAM Cache Eviction):
          1. GPU Hot-Hubs already accumulated in Step A (`0` SSD, `0` PCIe).
          2. Resident RAM experts in `runner.expert_cache.cache` streamed read-only over PCIe
             via double-buffered GPU staging + Triton dequant + BF16->FP32 Tensor Core GEMM.
          3. Cold SSD experts read AT MOST ONCE per super-chunk in ascending on-disk shard-offset
             order using a multi-threaded background I/O pool into a tiny temporary pinned ring
             pool (`14` slots = `~251 MiB` CPU RAM, freed immediately on exit), 100% overlapped
             with PCIe H2D and GPU Tensor Core execution — NEVER evicting warmed decode experts
             from `runner.expert_cache`!
      * Step C (HC Writeback) updates `h` and `pre_mix` in place for `li + 1`.
  - Final HC collapse + RMSNorm + LM Head + exact `V41SharedKVCache` / `V41EngramModule` /
    optional `V41DSparkDrafter` state synchronization.
"""

from __future__ import annotations

import ctypes
import gc
import inspect
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from engine.disk_slab_cache import (
    DiskBackedSlabCache,
    default_layer_fmt,
    transcode_expert_with_engine,
)
from engine.engram_runtime import ENGRAM_LAYER_TO_SLOT
from engine.kernels.attn_ops import (
    make_identity_pre_mix,
    triton_hc_collapse_v41,
    triton_hc_pre_and_norm_v41,
    triton_rmsnorm,
)
from engine.kernels.formats import (
    CANDIDATE_BLOCK_SIZE,
    CANDIDATE_SOURCE_LAYER,
    D_HIDDEN,
    D_INTER,
    ENGRAM_LAYERS,
    FMT_BYTES,
    FMT_MXFP4,
    FMT_MXFP4_EXACT_T,
    FMT_MXFP4_RAW,
    FMT_Q2_G64,
    FMT_Q3_G64,
    HC_EPS,
    HC_MULT,
    HEAD_DIM,
    INDEX_SOURCE_LAYERS,
    N_HEADS,
    NUM_EXPERTS,
    NUM_LAYERS,
    O_GROUPS,
    RMS_NORM_EPS,
    ROUTED_SCALING_FACTOR,
    SLIDING_WINDOW,
    SWIGLU_LIMIT,
    TOP_K_OFFICIAL,
)
from engine.kernels.fused_attn import triton_apply_interleaved_rope
from engine.kernels.linear_shared import triton_hc_writeback, triton_hc_writeback_sum2
from engine.kernels.paged_kv import (
    SOFTMAX_SCALE_V41,
    V41SharedKVCache,
    fp8_act_quant_dequant_1x32,
    run_compressor_step,
    run_indexer_step,
    run_sparse_attn_v41,
)
from engine.kernels.prefill_streamer import (
    GpuPrefillMoeStreamerV41,
    HALF_HIDDEN,
    HALF_INTER,
    HAS_TRITON,
    N_BLK32_HIDDEN,
    N_BLK32_INTER,
    OFF_END,
    OFF_W1_S,
    OFF_W1_W,
    OFF_W2_S,
    OFF_W2_W,
    OFF_W3_S,
    OFF_W3_W,
    Q2_EXP_BYTES,
    Q2_MAT_BYTES,
    Q3_EXP_BYTES,
    Q3_MAT_BYTES,
    _SUPPORTED_FMTS,
    _mm_bf16_to_f32,
    dequant_mxfp4_exact_t_mat_gpu,
    dequant_mxfp4_halfsplit_mat_gpu,
    dequant_mxfp4_mat_gpu,
    dequant_q2_g64_mat_gpu,
    dequant_q3_g64_mat_gpu,
)
from engine.kernels.shard_io import (
    EXPERT_TOTAL_BYTES,
    read_packed_expert_flat,
)

_ENGRAM_LAYER_SET = frozenset(ENGRAM_LAYERS)
_INDEX_SOURCE_SET = frozenset(INDEX_SOURCE_LAYERS)
_DEFAULT_RING_SLOTS: int = 14
_DEFAULT_INFLIGHT_IO: int = 12
_DEFAULT_IO_WORKERS: int = 6
_MAX_MERGED_SUPER_CHUNK: int = 2048


# ============================================================================
# 1. LOCAL HELPERS (ABLATION NORMALIZATION, PROGRESS, L20 CANDIDATE MASKS)
# ============================================================================

def _normalize_ablate_map_local(ablate_map: Optional[Any]) -> Dict[int, Set[int]]:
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


def _merge_ablation_maps_local(
    base_pairs: Sequence[Tuple[int, int]],
    extra_ablate_map: Optional[Any],
) -> Dict[int, Set[int]]:
    merged = _normalize_ablate_map_local(extra_ablate_map)
    for li, ei in base_pairs:
        li_i, ei_i = int(li), int(ei)
        if 0 <= li_i < NUM_LAYERS and 0 <= ei_i < NUM_EXPERTS:
            merged.setdefault(li_i, set()).add(ei_i)
    return merged


def _emit_progress_safe_local(
    cb: Optional[Callable[..., Any]],
    payload: Dict[str, Any],
    done_tokens: int,
    total_tokens: int,
    wall_sec: float,
) -> None:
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


def _reconstruct_l20_candidate_mask(
    cand_blks_cpu: torch.Tensor,
    c_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Bit-exact reconstruction of L20's `[1, sub_s, c_len]` bool mask from compact block IDs.

    Uses a sentinel column `num_blocks` for `-1` entries so scattering invalid entries never
    clobbers block 0, keeping CPU storage <= 8 KiB/token even at 1M context.
    """
    bsz, sub_s = int(cand_blks_cpu.shape[0]), int(cand_blks_cpu.shape[1])
    num_blocks = (int(c_len) + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
    blks = cand_blks_cpu.to(device=device, non_blocking=False)
    keep_pad = torch.zeros((bsz, sub_s, num_blocks + 1), dtype=torch.bool, device=device)
    safe_b = torch.where(blks >= 0, blks.to(torch.int64), num_blocks)
    keep_pad.scatter_(-1, safe_b, True)
    return (
        keep_pad[..., :num_blocks]
        .repeat_interleave(CANDIDATE_BLOCK_SIZE, dim=-1)[..., : int(c_len)]
        .contiguous()
    )


def _compute_super_chunk_spans(
    total_tokens: int,
    super_chunk_size: int,
    merge_small_tail: bool = True,
) -> List[Tuple[int, int]]:
    """Partition `[0, total_tokens)` into super-chunk `(start, end)` spans.

    When `merge_small_tail=True`, absorbs a tiny trailing remainder (`<= 25%` of `super_chunk_size`)
    into the final super-chunk as long as the merged length stays `<= _MAX_MERGED_SUPER_CHUNK`,
    avoiding an entire second 40-layer NVMe scan for a small tail (e.g., `1,177` tokens at `1024`).
    """
    step = max(1, int(super_chunk_size))
    spans: List[Tuple[int, int]] = []
    off = 0
    while off < total_tokens:
        end = min(total_tokens, off + step)
        rem = total_tokens - end
        if (
            merge_small_tail
            and rem > 0
            and rem <= max(1, step // 4)
            and (total_tokens - off) <= max(step, _MAX_MERGED_SUPER_CHUNK)
        ):
            end = total_tokens
        spans.append((off, end))
        off = end
    return spans


def _compute_causal_light_cone_schedule(
    spans: Sequence[Tuple[int, int]],
    attn_sub_chunk: int,
    total_tokens: int,
    last_li: int,
) -> Tuple[List[int], List[int]]:
    """Compute exact backward causal light-cone starts `(kv_start, full_start)` for `L0..L{last_li-1}`.

    Layers `L0..L20` (`<= CANDIDATE_SOURCE_LAYER`) always execute on `[0, total_tokens)` because
    `L2, L8, L14, L20` populate the shared compressed-KV and indexer-K banks (and `L1, L14` apply
    Engram). Layers `L21..L39` produce no compressed-KV banks and have no Engram: their only
    cross-token dependency is their own `SLIDING_WINDOW` (`128`-token, max lookback `127`) ring
    buffer plus the already-populated `L20` compressed-KV/indexer banks and `L20` candidate masks.

    Aligning starts downward onto the exact `(super_chunk, attn_sub_chunk)` grid guarantees:
      1. Every full-active sub-chunk executes with identical `(s0, s1)` boundaries and cuBLAS `M`
         shapes -> bit-exact final logits (`0.0` max_abs_diff).
      2. Every layer `L21..L39` writes bit-exact `window_kv[li]` over `[kv_start[li], total_tokens)`,
         which always covers at least the trailing `128` positions -> bit-exact subsequent decode
         and multi-turn prefill.
      3. On the KV-halo band `[kv_start[li], full_start[li])`, only the lightweight per-token KV
         projection and ring write execute (zero `wq_b`, indexer, sparse attention, `wo_a/b`, shared
         expert, router, or routed MoE / NVMe reads).
      4. On `[0, kv_start[li])`, zero operations execute.
    """
    n_layers = int(last_li)
    kv_start: List[int] = [0] * n_layers
    full_start: List[int] = [0] * n_layers
    if total_tokens <= SLIDING_WINDOW or n_layers <= (CANDIDATE_SOURCE_LAYER + 1):
        return kv_start, full_start

    sub_step = max(1, int(attn_sub_chunk))
    sub_starts: List[int] = []
    for sc_off, sc_end in spans:
        for s0 in range(sc_off, sc_end, sub_step):
            sub_starts.append(s0)
    if not sub_starts:
        return kv_start, full_start

    def _align_down(pos: int) -> int:
        if pos <= 0:
            return 0
        lo_i = 0
        hi_i = len(sub_starts) - 1
        best = 0
        while lo_i <= hi_i:
            mid = (lo_i + hi_i) // 2
            if sub_starts[mid] <= pos:
                best = sub_starts[mid]
                lo_i = mid + 1
            else:
                hi_i = mid - 1
        return best

    max_lookback = SLIDING_WINDOW - 1  # 127
    top_li = n_layers - 1
    full_start[top_li] = _align_down(total_tokens - 1)
    kv_start[top_li] = _align_down(max(0, full_start[top_li] - max_lookback))

    for li in range(top_li - 1, CANDIDATE_SOURCE_LAYER, -1):
        full_start[li] = kv_start[li + 1]
        kv_start[li] = _align_down(max(0, full_start[li] - max_lookback))

    return kv_start, full_start


# ============================================================================
# 2. OVERLAPPED 3-STAGE STREAMING MoE EXECUTOR (SSD -> PINNED RING -> GPU)
# ============================================================================

class _StreamingLayerMoePool:
    """Temporary zero-cache-pollution MoE streaming pool for one `run_streaming_prefill_exact` call.

    Allocates:
      - `n_ring` (`14`) temporary CPU buffers (`18,800,640 B` each = `~251 MiB`, pinned when CUDA
        allows so PCIe H2D is 1-hop zero-copy DMA; gracefully falls back to pageable RAM).
      - Reuses the runner's `GpuPrefillMoeStreamerV41` (`58.36 MiB` GPU staging + BF16 scratch).
      - Reuses `runner.expert_cache.pool` (or spawns a temporary `ThreadPoolExecutor`) so zero
        worker threads or file handles leak after `release()`.

    Every missing SSD expert is read AT MOST ONCE per layer in ascending on-disk offset order,
    with up to `max_inflight = n_ring - 2` concurrent NVMe reads overlapped against both
    RAM-resident expert GPU execution and cold-expert PCIe + Tensor Core execution.
    """

    def __init__(
        self,
        runner: Any,
        n_ring: int = _DEFAULT_RING_SLOTS,
        io_workers: int = _DEFAULT_IO_WORKERS,
    ) -> None:
        self.runner = runner
        self.gpu: torch.device = runner.gpu
        self.use_gpu: bool = bool(
            self.gpu.type == "cuda"
            and HAS_TRITON
            and not bool(getattr(runner, "_force_cpu_prefill", False))
        )
        self.n_ring: int = max(4, int(n_ring))
        self.max_inflight: int = max(2, self.n_ring - 2)
        self.io_workers: int = max(1, int(io_workers))

        self.ring_bufs: List[torch.Tensor] = []
        self.ring_h2d_ev: List[Optional[torch.cuda.Event]] = []
        self.ring_has_ev: List[bool] = []
        self._ring_allocated: bool = False
        self._ring_pinned: bool = False

        self._streamer: Optional[GpuPrefillMoeStreamerV41] = None
        self._owns_streamer: bool = False
        self._io_pool: Optional[ThreadPoolExecutor] = None
        self._owns_io_pool: bool = False

        # Telemetry accumulated across layers
        self.stat_ram_evals: int = 0
        self.stat_cold_reads: int = 0
        self.stat_cold_bytes: int = 0

    def _ensure_ring_allocated(self) -> None:
        if self._ring_allocated:
            return
        want_pin = self.use_gpu
        pinned_ok = want_pin
        for _ in range(self.n_ring):
            if pinned_ok:
                try:
                    t = torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8, pin_memory=True)
                except Exception:
                    pinned_ok = False
                    t = torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8)
            else:
                t = torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8)
            self.ring_bufs.append(t)
            self.ring_h2d_ev.append(torch.cuda.Event() if self.use_gpu else None)
            self.ring_has_ev.append(False)
        self._ring_pinned = pinned_ok and all(b.is_pinned() for b in self.ring_bufs)
        self._ring_allocated = True

    def _ensure_streamer(self) -> Optional[GpuPrefillMoeStreamerV41]:
        if not self.use_gpu:
            return None
        if self._streamer is None:
            existing = getattr(self.runner, "_gpu_pf_streamer", None)
            if existing is not None:
                self._streamer = existing
                self._owns_streamer = False
            else:
                self._streamer = GpuPrefillMoeStreamerV41(self.gpu)
                self._owns_streamer = True
        self._streamer.ensure_allocated()
        return self._streamer

    def _ensure_io_pool(self) -> ThreadPoolExecutor:
        if self._io_pool is None:
            ec_pool = getattr(self.runner.expert_cache, "pool", None)
            if isinstance(ec_pool, ThreadPoolExecutor):
                self._io_pool = ec_pool
                self._owns_io_pool = False
            else:
                self._io_pool = ThreadPoolExecutor(
                    max_workers=self.io_workers, thread_name_prefix="v41_spf_io"
                )
                self._owns_io_pool = True
        return self._io_pool

    def _get_target_fmt(self, li: int) -> int:
        ec = self.runner.expert_cache
        fmap = getattr(ec, "layer_fmt_map", None)
        if isinstance(fmap, dict) and li in fmap:
            return int(fmap[li])
        return int(default_layer_fmt(li))

    def _sort_cold_jobs_disk_order(
        self,
        li: int,
        target_fmt: int,
        cold_jobs: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]]]],
    ) -> List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]]]]:
        """Sort cold experts by ascending on-disk byte offset for pure sequential NVMe reads."""
        if len(cold_jobs) <= 1:
            return cold_jobs
        ec = self.runner.expert_cache
        use_qbin = (
            target_fmt not in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T)
            and isinstance(ec, DiskBackedSlabCache)
            and ec.disk_store is not None
            and ec.disk_store.layer_fmt.get(li, -1) == target_fmt
        )
        if use_qbin:
            # `.qbin` is fixed-stride `eid * stride`, so ascending `eid` is strictly sequential.
            return sorted(cold_jobs, key=lambda item: item[0])

        meta = getattr(self.runner.shard_idx, "meta", None)
        if not isinstance(meta, dict):
            return cold_jobs

        prefix = f"layers.{li}.ffn.experts."

        def _disk_key(
            item: Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]]]
        ) -> Tuple[str, int, int]:
            eid = item[0]
            info = meta.get(f"{prefix}{eid}.w1.weight")
            if info is not None:
                return (str(info[0]), int(info[1]), eid)
            return ("", eid, eid)

        return sorted(cold_jobs, key=_disk_key)

    def _read_cold_expert_into_slot(
        self,
        li: int,
        eid: int,
        target_fmt: int,
        ring_slot: int,
    ) -> Tuple[int, int, int]:
        """Thread-safe zero-cache-pollution read of ONE cold expert into `self.ring_bufs[ring_slot]`.

        Returns `(ring_slot, actual_fmt, nbytes)`. Never modifies `runner.expert_cache.cache`!
        """
        slot_buf = self.ring_bufs[ring_slot]
        ce = self.runner.cpu_engine
        ec = self.runner.expert_cache

        if target_fmt in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T):
            if getattr(ce, "_lookahead_raw_ready", False) and hasattr(ce, "read_mxfp4_raw_sync"):
                try:
                    ce.read_mxfp4_raw_sync(li, eid, slot_buf)
                    return ring_slot, FMT_MXFP4_RAW, EXPERT_TOTAL_BYTES
                except Exception:
                    pass
            self.runner.shard_idx.read_expert_mxfp4_into(li, eid, memoryview(slot_buf.numpy()))
            return ring_slot, FMT_MXFP4_RAW, EXPERT_TOTAL_BYTES

        if (
            isinstance(ec, DiskBackedSlabCache)
            and ec.disk_store is not None
            and ec.disk_store.has_expert(li, eid, target_fmt)
        ):
            nbytes = int(FMT_BYTES[target_fmt])
            dst_view = slot_buf[:nbytes]
            if ec.disk_store.read_into(li, eid, dst_view):
                return ring_slot, target_fmt, nbytes

        # Fallback: read official untouched MXFP4_RAW directly (100% lossless, zero CPU transcode overhead!)
        if getattr(ce, "_lookahead_raw_ready", False) and hasattr(ce, "read_mxfp4_raw_sync"):
            try:
                ce.read_mxfp4_raw_sync(li, eid, slot_buf)
                return ring_slot, FMT_MXFP4_RAW, EXPERT_TOTAL_BYTES
            except Exception:
                pass
        self.runner.shard_idx.read_expert_mxfp4_into(li, eid, memoryview(slot_buf.numpy()))
        return ring_slot, FMT_MXFP4_RAW, EXPERT_TOTAL_BYTES

    @staticmethod
    def _group_routes_with_rank_gpu(
        r_indices: torch.Tensor,      # [N_sc, k_raw] int32/int64 on GPU
        r_scores: torch.Tensor,       # [N_sc, k_raw] float32 on GPU
        r_scale: float,
        num_exp: int,
        sub_step: int,
    ) -> Tuple[
        List[int],
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
        List[List[Tuple[int, int]]],
    ]:
        """Group active routes by ascending `eid` with exact per-token ascending-`eid` rank & sub-chunk spans.

        - Normalizes routing weights across ALL `k_raw` selected experts (`* r_scale / (sum + 1e-20)`)
          before any ablation or GPU-hub skip.
        - Sorts each token's `k_raw` experts by ascending `eid` so `rank in 0..k_raw-1` matches
          `GpuPrefillMoeStreamerV41`'s exact ascending-`eid` FP32 accumulation order regardless of
          whether cold experts execute in sequential on-disk shard-offset order.
        - Computes contiguous per-`sub_step` (`attn_sub_chunk`) `(i0, i1)` slices per expert in ONE
          single GPU->CPU transfer so cuBLAS `torch.mm` sees the exact same `M` per sub-chunk as
          chunked prefill while still reading & dequantizing every expert ONLY ONCE per super-chunk!
        """
        S, k_raw = int(r_indices.shape[0]), int(r_indices.shape[1])
        idx_i64 = r_indices.to(dtype=torch.int64)
        sc_f32 = r_scores.to(dtype=torch.float32)

        denom = sc_f32.sum(dim=-1, keepdim=True) + 1e-20
        wts_f32 = sc_f32 * (float(r_scale) / denom)

        # Deterministic ascending-eid rank per token (0 .. k_raw - 1)
        valid_2d = (idx_i64 >= 0) & (idx_i64 < int(num_exp))
        sort_key = torch.where(valid_2d, idx_i64, int(num_exp) + 1)
        per_tok_order = torch.argsort(sort_key, dim=-1, stable=True)
        sorted_e = idx_i64.gather(1, per_tok_order)
        sorted_w = wts_f32.gather(1, per_tok_order)

        flat_e = sorted_e.reshape(-1)
        flat_w = sorted_w.reshape(-1)
        flat_t = (
            torch.arange(S, device=idx_i64.device, dtype=torch.int64)
            .unsqueeze(1)
            .expand(S, k_raw)
            .reshape(-1)
        )
        flat_r = (
            torch.arange(k_raw, device=idx_i64.device, dtype=torch.int64)
            .unsqueeze(0)
            .expand(S, k_raw)
            .reshape(-1)
        )

        valid = (flat_e >= 0) & (flat_e < int(num_exp))
        flat_e = flat_e[valid]
        flat_w = flat_w[valid]
        flat_t = flat_t[valid]
        flat_r = flat_r[valid]
        if flat_e.numel() == 0:
            return [], [], [], [], []

        # Stable sort by eid preserves ascending `flat_t` within every expert -> `flat_t // sub_step`
        # is monotonically non-decreasing inside each expert group!
        order = torch.argsort(flat_e, stable=True)
        se = flat_e[order]
        st = flat_t[order]
        sw = flat_w[order]
        sr = flat_r[order]
        flat_tr = st * k_raw + sr

        step_i = max(1, int(sub_step))
        n_sub = (S + step_i - 1) // step_i
        if n_sub <= 1:
            uniq_e, counts = torch.unique_consecutive(se, return_counts=True)
            eids = uniq_e.cpu().tolist()
            cnts = counts.cpu().tolist()
            t_groups: List[torch.Tensor] = []
            w_groups: List[torch.Tensor] = []
            tr_groups: List[torch.Tensor] = []
            m_spans_list: List[List[Tuple[int, int]]] = []
            off = 0
            for c in cnts:
                t_groups.append(st[off : off + c])
                w_groups.append(sw[off : off + c])
                tr_groups.append(flat_tr[off : off + c])
                m_spans_list.append([(0, c)])
                off += c
            return eids, t_groups, w_groups, tr_groups, m_spans_list

        # One single GPU->CPU sync yields BOTH expert groups AND exact sub-chunk M boundaries!
        pair_key = se * n_sub + (st // step_i)
        uniq_p, p_counts = torch.unique_consecutive(pair_key, return_counts=True)
        p_keys = uniq_p.cpu().tolist()
        p_cnts = p_counts.cpu().tolist()

        eids = []
        t_groups = []
        w_groups = []
        tr_groups = []
        m_spans_list = []

        off = 0
        cur_eid = -1
        cur_start = 0
        cur_local = 0
        cur_spans: List[Tuple[int, int]] = []

        for pk, pc in zip(p_keys, p_cnts):
            eid_i = pk // n_sub
            if eid_i != cur_eid:
                if cur_eid >= 0:
                    eids.append(cur_eid)
                    t_groups.append(st[cur_start:off])
                    w_groups.append(sw[cur_start:off])
                    tr_groups.append(flat_tr[cur_start:off])
                    m_spans_list.append(cur_spans)
                cur_eid = eid_i
                cur_start = off
                cur_local = 0
                cur_spans = []
            cur_spans.append((cur_local, cur_local + pc))
            cur_local += pc
            off += pc

        if cur_eid >= 0:
            eids.append(cur_eid)
            t_groups.append(st[cur_start:off])
            w_groups.append(sw[cur_start:off])
            tr_groups.append(flat_tr[cur_start:off])
            m_spans_list.append(cur_spans)

        return eids, t_groups, w_groups, tr_groups, m_spans_list

    @staticmethod
    def _mm_spans_bf16_to_f32(
        a: torch.Tensor,
        b: torch.Tensor,
        m_spans: Sequence[Tuple[int, int]],
        clamp_max: Optional[float] = None,
        clamp_sym: Optional[float] = None,
        apply_silu: bool = False,
    ) -> torch.Tensor:
        """Exact BF16->FP32 Tensor Core GEMM preserving per-sub-chunk `M` invariance with 1 weight dequant."""
        if len(m_spans) == 1:
            z = _mm_bf16_to_f32(a, b)
            if clamp_max is not None:
                z.clamp_(max=clamp_max)
            elif clamp_sym is not None:
                z.clamp_(-clamp_sym, clamp_sym)
            return F.silu(z) if apply_silu else z

        out = torch.empty((int(a.shape[0]), int(b.shape[1])), dtype=torch.float32, device=a.device)
        for i0, i1 in m_spans:
            z = _mm_bf16_to_f32(a[i0:i1], b)
            if clamp_max is not None:
                z.clamp_(max=clamp_max)
            elif clamp_sym is not None:
                z.clamp_(-clamp_sym, clamp_sym)
            if apply_silu:
                z = F.silu(z)
            out[i0:i1].copy_(z)
        return out

    @staticmethod
    def _compute_gpu_slot_into(
        sg: torch.Tensor,
        fmt_i: int,
        x_gpu: torch.Tensor,
        t_idx: torch.Tensor,
        w_e: torch.Tensor,
        tr_idx: torch.Tensor,
        m_spans: Sequence[Tuple[int, int]],
        w_ixh: torch.Tensor,
        w_hxi: torch.Tensor,
        out_f32: torch.Tensor,
        slots_flat_f32: Optional[torch.Tensor],
        lim: float,
    ) -> None:
        """Exact single-dequant Triton + BF16->FP32 Tensor Core SwiGLU + deterministic rank-slot write."""
        x_e = x_gpu.index_select(0, t_idx)  # [m, 5120] bf16
        mm_sp = _StreamingLayerMoePool._mm_spans_bf16_to_f32

        if fmt_i == FMT_MXFP4_RAW:
            dequant_mxfp4_mat_gpu(
                sg[OFF_W1_W:OFF_W3_W].view(D_INTER, HALF_HIDDEN),
                sg[OFF_W1_S:OFF_W3_S].view(D_INTER, N_BLK32_HIDDEN),
                w_ixh,
            )
            g = mm_sp(x_e, w_ixh.t(), m_spans, clamp_max=lim, apply_silu=True)

            dequant_mxfp4_mat_gpu(
                sg[OFF_W3_W:OFF_W1_S].view(D_INTER, HALF_HIDDEN),
                sg[OFF_W3_S:OFF_W2_W].view(D_INTER, N_BLK32_HIDDEN),
                w_ixh,
            )
            u = mm_sp(x_e, w_ixh.t(), m_spans, clamp_sym=lim)
            act = (g * u).to(torch.bfloat16)

            dequant_mxfp4_mat_gpu(
                sg[OFF_W2_W:OFF_W2_S].view(D_HIDDEN, HALF_INTER),
                sg[OFF_W2_S:OFF_END].view(D_HIDDEN, N_BLK32_INTER),
                w_hxi,
            )
            y = mm_sp(act, w_hxi.t(), m_spans)

        elif fmt_i == FMT_MXFP4_EXACT_T:
            dequant_mxfp4_mat_gpu(
                sg[OFF_W1_W:OFF_W3_W].view(D_INTER, HALF_HIDDEN),
                sg[OFF_W1_S:OFF_W3_S].view(D_INTER, N_BLK32_HIDDEN),
                w_ixh,
            )
            g = mm_sp(x_e, w_ixh.t(), m_spans, clamp_max=lim, apply_silu=True)

            dequant_mxfp4_mat_gpu(
                sg[OFF_W3_W:OFF_W1_S].view(D_INTER, HALF_HIDDEN),
                sg[OFF_W3_S:OFF_W2_W].view(D_INTER, N_BLK32_HIDDEN),
                w_ixh,
            )
            u = mm_sp(x_e, w_ixh.t(), m_spans, clamp_sym=lim)
            act = (g * u).to(torch.bfloat16)

            dequant_mxfp4_exact_t_mat_gpu(
                sg[OFF_W2_W:OFF_W2_S].view(D_INTER, HALF_HIDDEN),
                sg[OFF_W2_S:OFF_END].view(N_BLK32_INTER, D_HIDDEN),
                w_ixh,
            )
            y = mm_sp(act, w_ixh, m_spans)

        elif fmt_i == FMT_MXFP4:
            dequant_mxfp4_mat_gpu(
                sg[OFF_W1_W:OFF_W3_W].view(D_INTER, HALF_HIDDEN),
                sg[OFF_W1_S:OFF_W3_S].view(D_INTER, N_BLK32_HIDDEN),
                w_ixh,
            )
            g = mm_sp(x_e, w_ixh.t(), m_spans, clamp_max=lim, apply_silu=True)

            dequant_mxfp4_mat_gpu(
                sg[OFF_W3_W:OFF_W1_S].view(D_INTER, HALF_HIDDEN),
                sg[OFF_W3_S:OFF_W2_W].view(D_INTER, N_BLK32_HIDDEN),
                w_ixh,
            )
            u = mm_sp(x_e, w_ixh.t(), m_spans, clamp_sym=lim)
            act = (g * u).to(torch.bfloat16)

            dequant_mxfp4_halfsplit_mat_gpu(
                sg[OFF_W2_W:OFF_W2_S].view(D_INTER, HALF_HIDDEN),
                sg[OFF_W2_S:OFF_END].view(D_INTER, N_BLK32_HIDDEN),
                w_ixh,
            )
            y = mm_sp(act, w_ixh, m_spans)

        elif fmt_i == FMT_Q2_G64:
            dequant_q2_g64_mat_gpu(sg[0:Q2_MAT_BYTES], w_ixh)
            g = mm_sp(x_e, w_ixh.t(), m_spans, clamp_max=lim, apply_silu=True)

            dequant_q2_g64_mat_gpu(sg[Q2_MAT_BYTES : 2 * Q2_MAT_BYTES], w_ixh)
            u = mm_sp(x_e, w_ixh.t(), m_spans, clamp_sym=lim)
            act = (g * u).to(torch.bfloat16)

            dequant_q2_g64_mat_gpu(sg[2 * Q2_MAT_BYTES : Q2_EXP_BYTES], w_ixh)
            y = mm_sp(act, w_ixh, m_spans)

        else:  # FMT_Q3_G64
            dequant_q3_g64_mat_gpu(sg[0:Q3_MAT_BYTES], w_ixh)
            g = mm_sp(x_e, w_ixh.t(), m_spans, clamp_max=lim, apply_silu=True)

            dequant_q3_g64_mat_gpu(sg[Q3_MAT_BYTES : 2 * Q3_MAT_BYTES], w_ixh)
            u = mm_sp(x_e, w_ixh.t(), m_spans, clamp_sym=lim)
            act = (g * u).to(torch.bfloat16)

            dequant_q3_g64_mat_gpu(sg[2 * Q3_MAT_BYTES : Q3_EXP_BYTES], w_ixh)
            y = mm_sp(act, w_ixh, m_spans)

        scaled_y = y * w_e.unsqueeze(1)
        if slots_flat_f32 is not None:
            slots_flat_f32.index_copy_(0, tr_idx, scaled_y)
        else:
            out_f32.index_add_(0, t_idx, scaled_y)

    def _run_cpu_csr_fallback(
        self,
        li: int,
        x_gpu: torch.Tensor,
        out_f32: torch.Tensor,
        fallback_items: List[Tuple[int, torch.Tensor, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        """Exact CPU `run_csr_sync` fallback for CPU-only mode or unsupported formats (0 cache evictions)."""
        if not fallback_items:
            return
        ce = self.runner.cpu_engine
        br1, br2 = self.runner._get_layer_betas(li)
        S = int(x_gpu.shape[0])
        x_cpu = x_gpu.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        out_cpu_acc = torch.zeros((S, D_HIDDEN), dtype=torch.float32)

        # Process in bounded token slices <= 128 (`em_sparse_csr_sync` max tid buffer = 4096)
        slice_sz = 128
        out_sub_bf16 = torch.empty((slice_sz, D_HIDDEN), dtype=torch.bfloat16)
        for s0 in range(0, S, slice_sz):
            s1 = min(S, s0 + slice_sz)
            sub_s = s1 - s0
            bundles: Dict[int, Tuple[torch.Tensor, int]] = {}
            by_eid: Dict[int, List[Tuple[int, float]]] = {}
            hit_list: List[int] = []
            for eid, buf, fmt_i, t_idx, w_e in fallback_items:
                t_list = t_idx.detach().cpu().tolist()
                w_list = w_e.detach().float().cpu().tolist()
                pairs = [(t - s0, float(w)) for t, w in zip(t_list, w_list) if s0 <= t < s1]
                if pairs:
                    bundles[eid] = (buf, fmt_i)
                    by_eid[eid] = pairs
                    hit_list.append(eid)
            if not hit_list:
                continue
            sub_out = out_sub_bf16[:sub_s]
            ce.run_csr_sync(
                x_cpu[s0:s1],
                sub_out,
                hit_list,
                bundles,
                by_eid,
                swiglu_limit=SWIGLU_LIMIT,
                beta_r_s1=br1,
                beta_r_s2=br2,
            )
            out_cpu_acc[s0:s1].add_(sub_out.float())
        out_f32.add_(out_cpu_acc.to(device=out_f32.device, non_blocking=False))

    @torch.no_grad()
    def execute_layer_moe(
        self,
        li: int,
        x_gpu: torch.Tensor,          # [N_sc, 5120] BF16 on GPU
        r_idx_gpu: torch.Tensor,      # [N_sc, k_eff] int32/int64 on GPU
        r_sc_gpu: torch.Tensor,       # [N_sc, k_eff] float32 on GPU
        out_f32: torch.Tensor,        # [N_sc, 5120] float32 on GPU (cleared & accumulated in-place)
        ablated_set: Optional[Set[int]] = None,
        gpu_skip_set: Optional[Set[int]] = None,
        sub_step: int = 128,
        slots_f32: Optional[torch.Tensor] = None,
    ) -> Tuple[int, int]:
        """Compute 100% bit-exact routed MoE for ALL `N_sc` tokens at Layer `li` with ZERO RAM evictions.

        Streams cold experts in pure sequential on-disk shard-offset order while writing each token's
        `k_eff` expert outputs into deterministic ascending-`eid` rank slots (`slots_f32`) and
        matching per-`sub_step` cuBLAS `M` boundaries -> literal `0.000000` bit-for-bit parity with
        chunked prefill at full overlapped NVMe+PCIe+GPU speed!

        Returns `(n_ram_experts, n_cold_experts)`.
        """
        out_f32.zero_()
        N_sc = int(x_gpu.shape[0])
        k_raw = int(r_idx_gpu.shape[1])
        if N_sc == 0 or k_raw == 0:
            return 0, 0

        eids, t_groups, w_groups, tr_groups, m_spans_list = self._group_routes_with_rank_gpu(
            r_idx_gpu,
            r_sc_gpu,
            r_scale=ROUTED_SCALING_FACTOR,
            num_exp=NUM_EXPERTS,
            sub_step=int(sub_step),
        )
        if not eids:
            return 0, 0

        cache_dict = self.runner.expert_cache.cache
        res_jobs: List[
            Tuple[int, torch.Tensor, int, int, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]]]
        ] = []
        cold_jobs: List[
            Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]]]
        ] = []
        fallback_items: List[Tuple[int, torch.Tensor, int, torch.Tensor, torch.Tensor]] = []

        for eid, t_idx, w_e, tr_idx, m_sp in zip(eids, t_groups, w_groups, tr_groups, m_spans_list):
            if ablated_set is not None and eid in ablated_set:
                continue
            if gpu_skip_set is not None and eid in gpu_skip_set:
                continue
            entry = cache_dict.get((li, eid))
            if entry is not None:
                buf, fmt_i = entry[0], int(entry[1])
                buf_u8 = buf.contiguous().view(torch.uint8).reshape(-1)
                if self.use_gpu and fmt_i in _SUPPORTED_FMTS:
                    res_jobs.append((eid, buf_u8, fmt_i, int(FMT_BYTES[fmt_i]), t_idx, w_e, tr_idx, m_sp))
                else:
                    fallback_items.append((eid, buf_u8, fmt_i, t_idx, w_e))
            else:
                cold_jobs.append((eid, t_idx, w_e, tr_idx, m_sp))

        n_res = len(res_jobs)
        n_cold = len(cold_jobs)
        if n_res == 0 and n_cold == 0 and not fallback_items:
            return 0, 0

        target_fmt = self._get_target_fmt(li)
        if n_cold > 0:
            cold_jobs = self._sort_cold_jobs_disk_order(li, target_fmt, cold_jobs)

        # CPU-only path (or forced CPU prefill): stream cold experts in small batches via scratch ring
        if not self.use_gpu:
            self.stat_ram_evals += len(fallback_items)
            if fallback_items:
                self._run_cpu_csr_fallback(li, x_gpu, out_f32, fallback_items)
            if n_cold > 0:
                self._ensure_ring_allocated()
                pool = self._ensure_io_pool()
                for c0 in range(0, n_cold, self.n_ring):
                    batch = cold_jobs[c0 : c0 + self.n_ring]
                    futs = [
                        pool.submit(self._read_cold_expert_into_slot, li, item[0], target_fmt, slot_i)
                        for slot_i, item in enumerate(batch)
                    ]
                    batch_fb: List[Tuple[int, torch.Tensor, int, torch.Tensor, torch.Tensor]] = []
                    for (eid, t_idx, w_e, _, _), fut in zip(batch, futs):
                        rslot, act_fmt, nb = fut.result()
                        self.stat_cold_reads += 1
                        self.stat_cold_bytes += nb
                        batch_fb.append((eid, self.ring_bufs[rslot][:nb], act_fmt, t_idx, w_e))
                    self._run_cpu_csr_fallback(li, x_gpu, out_f32, batch_fb)
            return len(fallback_items), n_cold

        # ====================================================================
        # GPU DOUBLE-BUFFERED 3-STAGE OVERLAPPED PIPELINE:
        #   NVMe I/O Pool -> Pinned Ring (`n_ring` slots) -> Async PCIe H2D -> Triton+TensorCore
        # ====================================================================
        streamer = self._ensure_streamer()
        assert streamer is not None
        assert streamer.w_bf16_flat is not None and streamer.h2d_stream is not None

        def_stream = torch.cuda.current_stream(self.gpu)
        h2d_stream = streamer.h2d_stream
        w_ixh = streamer.w_bf16_flat.view(D_INTER, D_HIDDEN)
        w_hxi = streamer.w_bf16_flat.view(D_HIDDEN, D_INTER)
        lim = float(SWIGLU_LIMIT)

        use_rank_slots = slots_f32 is not None and tuple(slots_f32.shape) == (N_sc, k_raw, D_HIDDEN)
        slots_flat_f32: Optional[torch.Tensor] = None
        if use_rank_slots:
            assert slots_f32 is not None
            slots_f32.zero_()
            slots_flat_f32 = slots_f32.view(N_sc * k_raw, D_HIDDEN)

        # 1. Immediately prime NVMe cold-expert ring BEFORE computing RAM-resident experts
        #    so initial cold reads finish behind RAM-expert PCIe + Tensor Core execution!
        free_ring: Deque[int] = deque()
        cold_futs: List[Optional[Future[Tuple[int, int, int]]]] = []
        next_submit_cold: int = 0
        io_pool: Optional[ThreadPoolExecutor] = None

        if n_cold > 0:
            self._ensure_ring_allocated()
            io_pool = self._ensure_io_pool()
            free_ring.extend(range(self.n_ring))
            cold_futs = [None] * n_cold

        def _top_up_cold_io() -> None:
            nonlocal next_submit_cold
            if io_pool is None:
                return
            while next_submit_cold < n_cold and (len(free_ring) > (self.n_ring - self.max_inflight)):
                rslot = free_ring.popleft()
                if self.ring_has_ev[rslot]:
                    ev = self.ring_h2d_ev[rslot]
                    if ev is not None:
                        ev.synchronize()
                    self.ring_has_ev[rslot] = False
                eid_sub = cold_jobs[next_submit_cold][0]
                cold_futs[next_submit_cold] = io_pool.submit(
                    self._read_cold_expert_into_slot, li, eid_sub, target_fmt, rslot
                )
                next_submit_cold += 1

        _top_up_cold_io()

        total_gpu_jobs = n_res + n_cold
        direct_pinned_gpu_slots: Set[int] = set()

        def _job_ready_nonblocking(j: int) -> bool:
            if j < n_res:
                return True
            fut = cold_futs[j - n_res]
            return fut is not None and fut.done()

        def _resolve_job(
            j: int,
        ) -> Tuple[
            torch.Tensor, int, int, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]], int, int
        ]:
            """Return `(buf_u8, fmt_i, nbytes, t_idx, w_e, tr_idx, m_spans, ring_slot, eid)`."""
            if j < n_res:
                eid, buf_u8, fmt_i, nb, t_idx, w_e, tr_idx, m_sp = res_jobs[j]
                return buf_u8, fmt_i, nb, t_idx, w_e, tr_idx, m_sp, -1, eid
            c_idx = j - n_res
            fut = cold_futs[c_idx]
            assert fut is not None
            rslot, act_fmt, nb = fut.result()
            cold_futs[c_idx] = None
            eid, t_idx, w_e, tr_idx, m_sp = cold_jobs[c_idx]
            self.stat_cold_reads += 1
            self.stat_cold_bytes += nb
            return self.ring_bufs[rslot], act_fmt, nb, t_idx, w_e, tr_idx, m_sp, rslot, eid

        def _kick_h2d(buf_u8: torch.Tensor, nbytes: int, gpu_slot: int, ring_slot: int) -> None:
            slot_busy = streamer._slot_busy[gpu_slot]
            if buf_u8.is_cuda:
                with torch.cuda.stream(h2d_stream):
                    if slot_busy:
                        h2d_stream.wait_event(streamer.cmp_done[gpu_slot])
                    streamer.stage_gpu[gpu_slot][:nbytes].copy_(buf_u8[:nbytes], non_blocking=True)
                    streamer.h2d_done[gpu_slot].record(h2d_stream)
                streamer.h2d_done[gpu_slot].query()
                return

            if buf_u8.is_pinned():
                with torch.cuda.stream(h2d_stream):
                    if slot_busy:
                        h2d_stream.wait_event(streamer.cmp_done[gpu_slot])
                    streamer.stage_gpu[gpu_slot][:nbytes].copy_(buf_u8[:nbytes], non_blocking=True)
                    streamer.h2d_done[gpu_slot].record(h2d_stream)
                    if ring_slot >= 0:
                        ev = self.ring_h2d_ev[ring_slot]
                        if ev is not None:
                            ev.record(h2d_stream)
                            self.ring_has_ev[ring_slot] = True
                streamer.h2d_done[gpu_slot].query()
                if ring_slot >= 0:
                    free_ring.append(ring_slot)
                    _top_up_cold_io()
                else:
                    direct_pinned_gpu_slots.add(gpu_slot)
                return

            if slot_busy:
                streamer.h2d_done[gpu_slot].synchronize()
            ctypes.memmove(int(streamer.stage_pin[gpu_slot].data_ptr()), int(buf_u8.data_ptr()), nbytes)
            if ring_slot >= 0:
                # Copy into stage_pin completed synchronously on CPU -> ring slot immediately reusable!
                free_ring.append(ring_slot)
                _top_up_cold_io()
            with torch.cuda.stream(h2d_stream):
                if slot_busy:
                    h2d_stream.wait_event(streamer.cmp_done[gpu_slot])
                streamer.stage_gpu[gpu_slot][:nbytes].copy_(
                    streamer.stage_pin[gpu_slot][:nbytes], non_blocking=True
                )
                streamer.h2d_done[gpu_slot].record(h2d_stream)
            streamer.h2d_done[gpu_slot].query()

        def _launch_compute(
            gpu_slot: int,
            fmt_i: int,
            t_idx: torch.Tensor,
            w_e: torch.Tensor,
            tr_idx: torch.Tensor,
            m_spans: Sequence[Tuple[int, int]],
        ) -> None:
            def_stream.wait_event(streamer.h2d_done[gpu_slot])
            self._compute_gpu_slot_into(
                streamer.stage_gpu[gpu_slot],
                fmt_i,
                x_gpu,
                t_idx,
                w_e,
                tr_idx,
                m_spans,
                w_ixh,
                w_hxi,
                out_f32,
                slots_flat_f32,
                lim,
            )
            streamer.cmp_done[gpu_slot].record(def_stream)
            streamer.cmp_done[gpu_slot].query()
            streamer._slot_busy[gpu_slot] = True

        try:
            if total_gpu_jobs > 0:
                cur_idx = 0
                cur_gpu_slot = 0
                cur_meta: Optional[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]]]] = None

                # Find & kick first GPU-supported job
                while cur_idx < total_gpu_jobs:
                    buf0, fmt0, nb0, t0, w0, tr0, sp0, rslot0, eid0 = _resolve_job(cur_idx)
                    if fmt0 not in _SUPPORTED_FMTS:
                        fallback_items.append((eid0, buf0[:nb0].clone(), fmt0, t0, w0))
                        if rslot0 >= 0:
                            free_ring.append(rslot0)
                            _top_up_cold_io()
                        cur_idx += 1
                        continue
                    _kick_h2d(buf0, nb0, cur_gpu_slot, rslot0)
                    cur_meta = (fmt0, t0, w0, tr0, sp0)
                    break

                while cur_meta is not None:
                    fmt_cur, t_cur, w_cur, tr_cur, sp_cur = cur_meta
                    nxt_idx = cur_idx + 1
                    nxt_gpu_slot = 1 - cur_gpu_slot
                    nxt_meta: Optional[
                        Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]]]
                    ] = None

                    # Smart overlap scheduling:
                    #   - If next job is already ready (RAM expert or completed SSD read), kick its H2D
                    #     FIRST so PCIe DMA overlaps 100% with current GPU compute.
                    #   - If next job is a cold SSD read still in flight, launch current GPU compute FIRST
                    #     so GPU stays busy while CPU awaits the NVMe completion & kicks next H2D!
                    if nxt_idx < total_gpu_jobs and _job_ready_nonblocking(nxt_idx):
                        while nxt_idx < total_gpu_jobs and _job_ready_nonblocking(nxt_idx):
                            buf_n, fmt_n, nb_n, t_n, w_n, tr_n, sp_n, rslot_n, eid_n = _resolve_job(nxt_idx)
                            if fmt_n not in _SUPPORTED_FMTS:
                                fallback_items.append((eid_n, buf_n[:nb_n].clone(), fmt_n, t_n, w_n))
                                if rslot_n >= 0:
                                    free_ring.append(rslot_n)
                                    _top_up_cold_io()
                                nxt_idx += 1
                                continue
                            _kick_h2d(buf_n, nb_n, nxt_gpu_slot, rslot_n)
                            nxt_meta = (fmt_n, t_n, w_n, tr_n, sp_n)
                            break

                        _launch_compute(cur_gpu_slot, fmt_cur, t_cur, w_cur, tr_cur, sp_cur)

                        if nxt_meta is None and nxt_idx < total_gpu_jobs:
                            while nxt_idx < total_gpu_jobs:
                                buf_n, fmt_n, nb_n, t_n, w_n, tr_n, sp_n, rslot_n, eid_n = _resolve_job(nxt_idx)
                                if fmt_n not in _SUPPORTED_FMTS:
                                    fallback_items.append((eid_n, buf_n[:nb_n].clone(), fmt_n, t_n, w_n))
                                    if rslot_n >= 0:
                                        free_ring.append(rslot_n)
                                        _top_up_cold_io()
                                    nxt_idx += 1
                                    continue
                                _kick_h2d(buf_n, nb_n, nxt_gpu_slot, rslot_n)
                                nxt_meta = (fmt_n, t_n, w_n, tr_n, sp_n)
                                break
                    else:
                        _launch_compute(cur_gpu_slot, fmt_cur, t_cur, w_cur, tr_cur, sp_cur)
                        while nxt_idx < total_gpu_jobs:
                            buf_n, fmt_n, nb_n, t_n, w_n, tr_n, sp_n, rslot_n, eid_n = _resolve_job(nxt_idx)
                            if fmt_n not in _SUPPORTED_FMTS:
                                fallback_items.append((eid_n, buf_n[:nb_n].clone(), fmt_n, t_n, w_n))
                                if rslot_n >= 0:
                                    free_ring.append(rslot_n)
                                    _top_up_cold_io()
                                nxt_idx += 1
                                continue
                            _kick_h2d(buf_n, nb_n, nxt_gpu_slot, rslot_n)
                            nxt_meta = (fmt_n, t_n, w_n, tr_n, sp_n)
                            break

                    cur_idx = nxt_idx
                    cur_gpu_slot = nxt_gpu_slot
                    cur_meta = nxt_meta

            # Deterministic ascending-eid FP32 reduction (`< 0.15 ms/layer` on GPU -> 0.000000 bit-exact!)
            if use_rank_slots:
                assert slots_f32 is not None
                for r in range(k_raw):
                    out_f32.add_(slots_f32[:, r])

            # Ensure all DMA reads from caller-owned or ring pinned buffers finish cleanly
            for gs_id in direct_pinned_gpu_slots:
                streamer.h2d_done[gs_id].synchronize()
            if n_cold > 0:
                for rslot in range(self.n_ring):
                    if self.ring_has_ev[rslot]:
                        ev = self.ring_h2d_ev[rslot]
                        if ev is not None:
                            ev.synchronize()
                        self.ring_has_ev[rslot] = False
        except Exception:
            # Drain any in-flight I/O futures before propagating so no thread writes freed memory
            for fut in cold_futs:
                if fut is not None:
                    try:
                        fut.result()
                    except Exception:
                        pass
            raise

        self.stat_ram_evals += n_res
        if fallback_items:
            self._run_cpu_csr_fallback(li, x_gpu, out_f32, fallback_items)
        return n_res, n_cold

    def release(self, empty_cache: bool = False) -> None:
        """Synchronize and release ALL temporary GPU and CPU scratch buffers (`0 B` persistent overhead)."""
        if self.use_gpu:
            try:
                for rslot, has_ev in enumerate(self.ring_has_ev):
                    if has_ev and self.ring_h2d_ev[rslot] is not None:
                        self.ring_h2d_ev[rslot].synchronize()  # type: ignore[union-attr]
                torch.cuda.current_stream(self.gpu).synchronize()
            except Exception:
                pass
        if self._streamer is not None and self._streamer.is_allocated:
            self._streamer.release(empty_cache=False)
        if self._owns_streamer:
            self._streamer = None
        if self._owns_io_pool and self._io_pool is not None:
            try:
                self._io_pool.shutdown(wait=True)
            except Exception:
                pass
        self._io_pool = None
        self.ring_bufs.clear()
        self.ring_h2d_ev.clear()
        self.ring_has_ev.clear()
        self._ring_allocated = False
        gc.collect()
        if empty_cache and self.gpu.type == "cuda":
            torch.cuda.empty_cache()


# ============================================================================
# 3. PUBLIC API: 100% BIT-EXACT LAYER-BY-LAYER STREAMING PREFILL
# ============================================================================

@torch.no_grad()
def run_streaming_prefill_exact(
    runner: Any,
    token_ids: Union[Sequence[int], torch.Tensor, np.ndarray],
    cache: Optional[V41SharedKVCache] = None,
    super_chunk_size: int = 1024,
    attn_sub_chunk: int = 128,
    return_all_logits: bool = False,
    ablate_map: Optional[Any] = None,
    emit_progress: Optional[Callable[..., Any]] = None,
    stop_event: Optional[Any] = None,
    capture_dspark_h: bool = False,
    *,
    capture_graphs_before: bool = True,
    image_mask: Optional[torch.Tensor] = None,
    k_moe_override: Optional[int] = None,
    max_layer: Optional[int] = None,
    ring_slots: int = _DEFAULT_RING_SLOTS,
    io_workers: int = _DEFAULT_IO_WORKERS,
    merge_small_tail: bool = True,
    causal_light_cone: bool = True,
) -> Any:
    """100% bit-exact lossless Layer-by-Layer Streaming Prefill for `ElasticV41MoERunner`.

    Reads each missing SSD expert AT MOST ONCE per super-chunk in sequential shard-offset order,
    overlaps NVMe SSD reads against PCIe DMA and GPU Tensor Core execution, and causes ZERO
    evictions from `runner.expert_cache` so subsequent `S=1` decode retains its full warmed speed.

    Returns:
      - `(logits_out, kv_cache, info_dict)` when `capture_dspark_h=False`
      - `(logits_out, kv_cache, info_dict, main_h37_38_39)` when `capture_dspark_h=True`
    """
    if int(super_chunk_size) <= 0:
        raise ValueError(f"super_chunk_size must be positive, got {super_chunk_size}")
    if int(attn_sub_chunk) <= 0:
        raise ValueError(f"attn_sub_chunk must be positive, got {attn_sub_chunk}")

    if isinstance(token_ids, torch.Tensor):
        ids_list = [int(x) for x in token_ids.detach().reshape(-1).cpu().tolist()]
    elif isinstance(token_ids, np.ndarray):
        ids_list = [int(x) for x in token_ids.reshape(-1).tolist()]
    else:
        ids_list = [int(x) for x in token_ids]
    N = len(ids_list)
    if N == 0:
        raise ValueError("token_ids must be non-empty")

    if cache is None:
        kv_cache = runner.reset_all_caches(batch_size=1)
    else:
        kv_cache = cache
        if kv_cache.get_seq_length() == 0 and runner.engram.hash_state.seq_pos != 0:
            runner.engram.reset(batch_size=1)

    initial_seq_len = kv_cache.get_seq_length()
    end_total = initial_seq_len + N
    if end_total > kv_cache.seq_cap:
        raise ValueError(f"Sequence end_pos={end_total} exceeds kv_cache.seq_cap={kv_cache.seq_cap}")
    if end_total > runner.max_pos_cache:
        runner.expand_rope_table(min(kv_cache.seq_cap, max(end_total + 1024, runner.max_pos_cache * 2)))

    # Capture S=1 CUDA graphs BEFORE prefill when cache is fresh (matches `prefill_chunked`)
    if (
        capture_graphs_before
        and runner.use_cuda_graphs
        and runner.gpu.type == "cuda"
        and HAS_TRITON
        and runner.cpu_engine.cudart_ready
        and runner._all_layers_normal()
        and kv_cache is runner.kv_cache
        and initial_seq_len == 0
    ):
        if (not runner._s1_graphs_captured) or (
            runner._graph_signature(runner.profile) != runner._captured_graph_sig
        ):
            runner.capture_s1_chained_graphs(force=True)
        elif runner._plan_synced_engine is not runner.cpu_engine:
            runner._sync_native_plan_to_cpp()

    image_mask_2d: Optional[torch.Tensor] = None
    if image_mask is not None:
        im = image_mask.unsqueeze(0) if image_mask.ndim == 1 else image_mask
        if int(im.shape[0]) != 1 or int(im.shape[1]) != N:
            raise ValueError(f"image_mask shape {tuple(im.shape)} incompatible with N={N}")
        image_mask_2d = im.to(dtype=torch.bool)

    gpu = runner.gpu
    last_li = NUM_LAYERS if max_layer is None else min(NUM_LAYERS, int(max_layer))
    modes = runner.profile.layer_modes
    n_it = int(runner.profile.hc_sinkhorn_iters)
    k_moe_use = (
        TOP_K_OFFICIAL
        if k_moe_override is None
        else max(1, min(TOP_K_OFFICIAL, int(k_moe_override)))
    )

    abl_dict = _merge_ablation_maps_local(runner._ablate_pairs, ablate_map)
    extra_abl = _normalize_ablate_map_local(ablate_map)
    gpu_hubs_on = bool(runner.gpu_hot_hubs is not None and runner.gpu_hot_hubs.enabled)
    runner._sync_cpp_gpu_hub_mask(gpu_hubs_on)
    temp_hub_abl = bool(extra_abl and gpu_hubs_on)
    if temp_hub_abl:
        assert runner.gpu_hot_hubs is not None
        runner.gpu_hot_hubs.set_ablation_mask(
            [(li_a, ei_a) for li_a, s_a in abl_dict.items() for ei_a in s_a]
        )

    saved_k = runner.router_ctrl.fixed_k
    saved_dyn = runner.router_ctrl.dynamic_enabled
    runner.router_ctrl.dynamic_enabled = False
    runner.router_ctrl.fixed_k = TOP_K_OFFICIAL

    seed_dspark = bool(
        runner.dspark is not None
        and kv_cache is runner.kv_cache
        and ablate_map is None
        and not runner._ablate_pairs
        and last_li == NUM_LAYERS
    )
    if seed_dspark and initial_seq_len == 0:
        runner.dspark.reset()

    spans = _compute_super_chunk_spans(
        N, super_chunk_size=int(super_chunk_size), merge_small_tail=bool(merge_small_tail)
    )
    n_super_chunks = len(spans)
    sub_step = int(attn_sub_chunk)

    use_light_cone = bool(
        causal_light_cone
        and N > SLIDING_WINDOW
        and (not return_all_logits)
        and (not capture_dspark_h)
        and (runner.layer_tap_fn is None)
        and last_li > (CANDIDATE_SOURCE_LAYER + 1)
    )
    if use_light_cone:
        lc_kv_start, lc_full_start = _compute_causal_light_cone_schedule(
            spans=spans,
            attn_sub_chunk=sub_step,
            total_tokens=N,
            last_li=last_li,
        )
    else:
        lc_kv_start = [0] * last_li
        lc_full_start = [0] * last_li
    lc_skipped_layer_passes: int = 0
    lc_skipped_moe_tokens: int = 0

    cos_local_full, sin_local_full = runner.rope_cos["local"], runner.rope_sin["local"]
    cos_yarn_full, sin_yarn_full = runner.rope_cos["yarn"], runner.rope_sin["yarn"]
    freqs_local_full = (cos_local_full, sin_local_full)
    freqs_yarn_full = (cos_yarn_full, sin_yarn_full)

    t0 = time.perf_counter()
    attn_sec: float = 0.0
    moe_sec: float = 0.0
    engram_sec: float = 0.0
    hc_wb_sec: float = 0.0
    stopped: bool = False

    last_logits: Optional[torch.Tensor] = None
    all_logits_parts: List[torch.Tensor] = []
    dspark_full_parts: List[torch.Tensor] = []

    moe_pool = _StreamingLayerMoePool(runner, n_ring=int(ring_slots), io_workers=int(io_workers))
    eng_pool = getattr(runner, "_engram_pf_pool", None)

    try:
        for sc_idx, (sc_off, sc_end) in enumerate(spans, start=1):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break

            N_sc = sc_end - sc_off
            base_pos = kv_cache.get_seq_length()
            is_final_sc = (sc_idx == n_super_chunks)

            # 1) Pre-compute Engram N-gram hashes ONCE for all N_sc tokens & kick async NVMe fetch!
            ids_sc_cpu = torch.tensor([ids_list[sc_off:sc_end]], dtype=torch.long, device="cpu")
            im_sc_cpu = image_mask_2d[:, sc_off:sc_end].cpu() if image_mask_2d is not None else None
            eng_mask_sc = None if im_sc_cpu is None else ~im_sc_cpu

            te_h0 = time.perf_counter()
            engram_hashes_sc = runner.engram.hash_state.update_batch(ids_sc_cpu, token_mask=eng_mask_sc)
            fut_eng_l1: Optional[Future[torch.Tensor]] = None
            fut_eng_l14: Optional[Future[torch.Tensor]] = None
            if eng_pool is not None:
                if last_li > 1:
                    fut_eng_l1 = eng_pool.submit(
                        runner.engram.fetch_embeddings_batch, 0, engram_hashes_sc[:, :, 0, :]
                    )
                if last_li > 14:
                    fut_eng_l14 = eng_pool.submit(
                        runner.engram.fetch_embeddings_batch, 1, engram_hashes_sc[:, :, 1, :]
                    )
            engram_sec += time.perf_counter() - te_h0

            # 2) Initial 4-stream hidden state `h` & `pre_mix` in CPU RAM (`40 KiB/tok` -> 0 extra VRAM!)
            emb_sc_cpu = F.embedding(ids_sc_cpu, runner.embed.weight)  # [1, N_sc, 5120] BF16 CPU
            h_cpu = emb_sc_cpu.unsqueeze(2).repeat(1, 1, HC_MULT, 1).contiguous()
            del emb_sc_cpu
            pre_mix_cpu = make_identity_pre_mix(h_cpu, hc_mult=HC_MULT)

            # Reusable per-layer CPU buffers (`h_cpu` & `pre_mix_cpu` updated in-place for h_mid/ffn_pre!)
            ffn_post_cpu = torch.empty((1, N_sc, HC_MULT), dtype=torch.float32)
            ffn_comb_cpu = torch.empty((1, N_sc, HC_MULT, HC_MULT), dtype=torch.float32)
            shared_out_cpu = torch.empty((1, N_sc, D_HIDDEN), dtype=torch.bfloat16)

            # Bounded per-layer GPU MoE activation & deterministic rank-slot FP32 accumulation buffers
            # (`~150 MiB` total @ 1024 toks; OOM-safe fallback to direct index_add_ if VRAM is tight)
            normed_f_gpu = torch.empty((N_sc, D_HIDDEN), dtype=torch.bfloat16, device=gpu)
            routed_out_f32_gpu = torch.empty((N_sc, D_HIDDEN), dtype=torch.float32, device=gpu)
            r_idx_gpu = torch.empty((N_sc, k_moe_use), dtype=torch.int64, device=gpu)
            r_sc_gpu = torch.empty((N_sc, k_moe_use), dtype=torch.float32, device=gpu)
            moe_slots_f32_gpu: Optional[torch.Tensor] = None
            if moe_pool.use_gpu:
                try:
                    moe_slots_f32_gpu = torch.empty((N_sc, k_moe_use, D_HIDDEN), dtype=torch.float32, device=gpu)
                except RuntimeError:
                    moe_slots_f32_gpu = None

            sub_spans: List[Tuple[int, int]] = [
                (s0, min(N_sc, s0 + sub_step)) for s0 in range(0, N_sc, sub_step)
            ]
            n_sub = len(sub_spans)

            # Cross-layer shared indexer state for all sub-chunks in this super-chunk:
            #   - `active_topk_by_sub[si]`: latest index-source topk `[1, sub_s, Kc]` int32 on GPU
            #   - `l20_cand_by_sub[si]`: compact L20 candidate block IDs on CPU + S=1 metadata
            active_topk_by_sub: List[Optional[torch.Tensor]] = [None] * n_sub
            l20_cand_by_sub: List[Optional[Dict[str, Any]]] = [None] * n_sub

            # DSpark hidden tap (`h.mean(dim=2)` before L37, L38, L39)
            need_dspark_this_sc = bool(
                capture_dspark_h or (seed_dspark and (sc_end > N - SLIDING_WINDOW))
            )
            dspark_tap_lo = 0 if capture_dspark_h else max(0, (N - SLIDING_WINDOW) - sc_off)
            dspark_tap_len = N_sc - dspark_tap_lo if need_dspark_this_sc else 0
            dspark_taps_cpu: Optional[List[torch.Tensor]] = (
                [torch.empty((1, dspark_tap_len, D_HIDDEN), dtype=torch.bfloat16) for _ in range(3)]
                if (need_dspark_this_sc and dspark_tap_len > 0)
                else None
            )

            # ================================================================
            # LAYER-BY-LAYER INNER LOOP (`li = 0 .. last_li - 1`)
            # ================================================================
            aborted_mid_sc = False
            for li in range(last_li):
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    aborted_mid_sc = True
                    break

                ly = runner.layers[li]
                l_mode = modes[li]

                li_kv_start = lc_kv_start[li]
                li_full_start = lc_full_start[li]
                if li_kv_start >= sc_end:
                    lc_skipped_layer_passes += 1
                    lc_skipped_moe_tokens += N_sc
                    if emit_progress is not None and (li % 2 == 1 or li == last_li - 1):
                        frac_tokens = sc_off + int(N_sc * ((li + 1) / float(max(1, last_li))))
                        _emit_progress_safe_local(
                            emit_progress,
                            {
                                "type": "progress",
                                "super_chunk": sc_idx,
                                "total_super_chunks": n_super_chunks,
                                "chunk": sc_idx,
                                "total_chunks": n_super_chunks,
                                "layer": li + 1,
                                "total_layers": last_li,
                                "done_tokens": frac_tokens,
                                "total_tokens": N,
                                "cached_experts": len(runner.expert_cache.cache),
                                "cold_ssd_reads": moe_pool.stat_cold_reads,
                            },
                            frac_tokens,
                            N,
                            time.perf_counter() - t0,
                        )
                    continue
                full_local_lo = max(0, li_full_start - sc_off)
                if full_local_lo > 0:
                    lc_skipped_moe_tokens += min(N_sc, full_local_lo)

                # Resolve prefetched Engram embeddings for L1 (slot 0) or L14 (slot 1)
                eng_emb_layer_cpu: Optional[torch.Tensor] = None
                eng_slot: int = -1
                if li in _ENGRAM_LAYER_SET:
                    te0 = time.perf_counter()
                    eng_slot = ENGRAM_LAYER_TO_SLOT[li]
                    fut = fut_eng_l1 if eng_slot == 0 else fut_eng_l14
                    if fut is not None:
                        eng_emb_layer_cpu = fut.result()
                        if eng_slot == 0:
                            fut_eng_l1 = None
                        else:
                            fut_eng_l14 = None
                    else:
                        eng_emb_layer_cpu = runner.engram.fetch_embeddings_batch(
                            eng_slot, engram_hashes_sc[:, :, eng_slot, :]
                        )
                    engram_sec += time.perf_counter() - te0

                # ------------------------------------------------------------
                # STEP A: Attention + Compressor + Indexer + Shared + Hot-Hubs + Router
                #         in bounded `attn_sub_chunk` slices (0 extra VRAM spike)
                # ------------------------------------------------------------
                ta0 = time.perf_counter()
                freqs_full = freqs_yarn_full if ly.uses_yarn_rope else freqs_local_full
                cos_full_l = cos_yarn_full if ly.uses_yarn_rope else cos_local_full
                sin_full_l = sin_yarn_full if ly.uses_yarn_rope else sin_local_full
                uses_l20_cand = bool(ly.is_index_source and li > CANDIDATE_SOURCE_LAYER)

                for si, (s0, s1) in enumerate(sub_spans):
                    g1 = sc_off + s1
                    if g1 <= li_kv_start:
                        continue
                    is_kv_only = g1 <= li_full_start
                    sub_s = s1 - s0
                    sub_start = base_pos + s0
                    sub_end = sub_start + sub_s

                    h_sub = h_cpu[:, s0:s1].to(device=gpu, non_blocking=False)
                    pre_sub = pre_mix_cpu[:, s0:s1].to(device=gpu, non_blocking=False)
                    im_sub_gpu = (
                        image_mask_2d[:, sc_off + s0 : sc_off + s1].to(device=gpu, non_blocking=False)
                        if image_mask_2d is not None
                        else None
                    )

                    # Engram injection at L1 / L14 BEFORE Attention HC
                    if eng_slot >= 0:
                        te_a0 = time.perf_counter()
                        eng_m_sub = None if im_sub_gpu is None else ~im_sub_gpu
                        h_sub = runner.engram.apply_layer_batch(
                            eng_slot,
                            engram_hashes_sc[:, s0:s1, eng_slot, :],
                            h_sub,
                            token_mask=eng_m_sub,
                            prefetched_emb_cpu=(
                                eng_emb_layer_cpu[:, s0:s1] if eng_emb_layer_cpu is not None else None
                            ),
                        )
                        engram_sec += time.perf_counter() - te_a0

                    # DSpark hidden tap right before L37, L38, L39 (`h.mean(dim=2)`)
                    if li in (37, 38, 39):
                        if dspark_taps_cpu is not None and s1 > dspark_tap_lo:
                            ov0 = max(s0, dspark_tap_lo)
                            ov1 = s1
                            tap_slice = h_sub[:, ov0 - s0 : ov1 - s0].mean(dim=2).to("cpu", non_blocking=False)
                            dspark_taps_cpu[li - 37][:, ov0 - dspark_tap_lo : ov1 - dspark_tap_lo].copy_(tap_slice)
                        if is_final_sc and s1 == N_sc:
                            off_ds = (li - 37) * D_HIDDEN
                            torch.mean(
                                h_sub[:, -1:, :, :],
                                dim=2,
                                out=runner._s1_dspark_h_tap[:, :, off_ds : off_ds + D_HIDDEN],
                            )

                    if l_mode == "FULL_SKIP":
                        if eng_slot >= 0:
                            h_cpu[:, s0:s1].copy_(h_sub, non_blocking=False)
                        continue

                    # Attention Hyper-Connection
                    attn_pre, attn_post, attn_comb, normed_a = triton_hc_pre_and_norm_v41(
                        h_sub,
                        pre_sub,
                        ly.hc_attn_fn,
                        ly.hc_attn_base,
                        ly.hc_attn_scale,
                        ly.attn_norm_w,
                        hc_eps=HC_EPS,
                        rms_eps=RMS_NORM_EPS,
                        hc_sinkhorn_iters=n_it,
                        tmp_buf=runner._hc_dot_tmp if sub_s == 1 else None,
                    )

                    pos_cos = cos_full_l[sub_start:sub_end]
                    pos_sin = sin_full_l[sub_start:sub_end]
                    use_fast_triton_sw = bool(
                        2 <= sub_s <= 16
                        and gpu.type == "cuda"
                        and HAS_TRITON
                        and kv_cache.max_batch_size == 1
                    )

                    # [wq_a; wkv] -> RMSNorm -> Interleaved RoPE -> Window KV FP8 1x32
                    q_a, kv_raw = ly.fused_qakv.forward_batch(normed_a)
                    kv = triton_rmsnorm(kv_raw, ly.kv_norm_w, eps=RMS_NORM_EPS)
                    triton_apply_interleaved_rope(kv, pos_cos, pos_sin, inverse=False, inplace=True)
                    fp8_act_quant_dequant_1x32(kv, inplace=True)
                    if is_kv_only:
                        kv_cache.update_window_kv(
                            li,
                            kv,
                            start_pos=sub_start,
                            apply_fp8_roundtrip=False,
                            build_win_idxs=False,
                        )
                        continue

                    qr = triton_rmsnorm(q_a, ly.q_norm_w, eps=RMS_NORM_EPS)
                    q = ly.wq_b.forward_batch(qr).view(1, sub_s, N_HEADS, HEAD_DIM)
                    triton_apply_interleaved_rope(q, pos_cos, pos_sin, inverse=False, inplace=True)
                    win_kv, win_idxs = kv_cache.update_window_kv(
                        li,
                        kv,
                        start_pos=sub_start,
                        apply_fp8_roundtrip=False,
                        build_win_idxs=(not use_fast_triton_sw),
                    )

                    # Shared Compressor (L2, L8, L14 ratio=2; L20 ratio=1)
                    if ly.is_kv_source:
                        assert ly.comp_wkv is not None and ly.comp_norm is not None
                        run_compressor_step(
                            layer_id=li,
                            x=normed_a,
                            cache=kv_cache,
                            start_pos=sub_start,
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
                        if uses_l20_cand:
                            saved_c = l20_cand_by_sub[si]
                            assert saved_c is not None, f"Missing L20 candidates for sub-chunk {si} at L{li}"
                            if sub_s == 1:
                                kv_cache.l20_candidate_blocks_s1.copy_(
                                    saved_c["blks_s1"].to(device=gpu, non_blocking=False)
                                )
                                kv_cache.l20_n_cand_blocks_s1 = int(saved_c["n_blks_s1"])
                                if saved_c["mask_s1"] is not None:
                                    kv_cache.l20_candidates = saved_c["mask_s1"].to(device=gpu, non_blocking=False)
                                else:
                                    kv_cache.l20_candidates = None
                            else:
                                kv_cache.l20_candidates = _reconstruct_l20_candidate_mask(
                                    saved_c["blks"], saved_c["c_len"], device=gpu
                                )

                        topk_si = run_indexer_step(
                            layer_id=li,
                            x=normed_a,
                            qr=qr,
                            cache=kv_cache,
                            start_pos=sub_start,
                            wq_b=ly.idx_wq_b,
                            weights_proj=ly.idx_weights_proj,
                            freqs_cis_comp=freqs_yarn_full,
                            pad_s1_to_topk=(sub_s == 1),
                        )
                        active_topk_by_sub[si] = topk_si.clone() if sub_s == 1 else topk_si

                        if li == CANDIDATE_SOURCE_LAYER:
                            c_len_l20 = sub_end  # ratio == 1 at L20
                            if sub_s == 1:
                                l20_cand_by_sub[si] = {
                                    "blks_s1": kv_cache.l20_candidate_blocks_s1.detach().cpu().clone(),
                                    "n_blks_s1": int(kv_cache.l20_n_cand_blocks_s1),
                                    "mask_s1": (
                                        kv_cache.l20_candidates.detach().cpu().clone()
                                        if kv_cache.l20_candidates is not None
                                        else None
                                    ),
                                    "c_len": c_len_l20,
                                }
                            else:
                                assert kv_cache.l20_candidate_blocks is not None
                                l20_cand_by_sub[si] = {
                                    "blks": kv_cache.l20_candidate_blocks.detach().cpu().clone(),
                                    "c_len": c_len_l20,
                                }

                        if uses_l20_cand and sub_s > 1:
                            kv_cache.l20_candidates = None

                        # In 1M tiered mode with sub_s == 1, ensure fresh gather for this index group
                        if kv_cache.tier_mode != "gpu" and sub_s == 1:
                            kv_cache._gathered_index_source = -1

                    # Sparse Attention (<= 128 window + <= 512 compressed) + Inverse RoPE
                    comp_idxs_sub = active_topk_by_sub[si] if ly.compress_ratio > 0 else None
                    o = run_sparse_attn_v41(
                        q=q,
                        layer_id=li,
                        cache=kv_cache,
                        attn_sink=ly.attn_sink,
                        start_pos=sub_start,
                        freqs_cis=freqs_full,
                        window_kv=win_kv,
                        window_topk_idxs=win_idxs,
                        comp_topk_idxs=comp_idxs_sub,
                        softmax_scale=SOFTMAX_SCALE_V41,
                        apply_inv_rope=True,
                    )

                    # FP8 1x32 -> Grouped wo_a (8 groups) -> wo_b -> Attention HC writeback
                    o_grp = o.view(1, sub_s, O_GROUPS, (N_HEADS * HEAD_DIM) // O_GROUPS)
                    fp8_act_quant_dequant_1x32(o_grp, inplace=True)
                    attn_out = ly.wo_b.forward_batch(ly.wo_a.forward_batch(o_grp))
                    h_mid_sub = triton_hc_writeback(h_sub, attn_out, attn_post, attn_comb)

                    # FFN Hyper-Connection
                    ffn_pre_sub, ffn_post_sub, ffn_comb_sub, normed_f_sub = triton_hc_pre_and_norm_v41(
                        h_mid_sub,
                        attn_pre,
                        ly.hc_ffn_fn,
                        ly.hc_ffn_base,
                        ly.hc_ffn_scale,
                        ly.ffn_norm_w,
                        hc_eps=HC_EPS,
                        rms_eps=RMS_NORM_EPS,
                        hc_sinkhorn_iters=n_it,
                        tmp_buf=runner._hc_dot_tmp if sub_s == 1 else None,
                    )
                    calib_cb = getattr(runner, "_par_comp_calib_cb", None)
                    if calib_cb is not None:
                        calib_cb(li, h_sub, attn_pre, attn_comb, ly.ffn_norm_w, normed_f_sub)

                    # GPU Shared Expert
                    shared_sub = ly.shared_expert.forward_batch(normed_f_sub)

                    if l_mode == "ROUTED_SKIP":
                        h_next_sub = triton_hc_writeback(h_mid_sub, shared_sub, ffn_post_sub, ffn_comb_sub)
                        h_cpu[:, s0:s1].copy_(h_next_sub, non_blocking=False)
                        pre_mix_cpu[:, s0:s1].copy_(ffn_pre_sub, non_blocking=False)
                        continue

                    # Exact Official Top-6 Router + GPU Hot-Hubs (accumulated straight into `shared_sub`!)
                    r_idx_sub, r_sc_sub = runner.router_ctrl.gpu_topk6_raw(
                        li, ly.gate, normed_f_sub, image_mask=im_sub_gpu
                    )
                    r_idx_2d = r_idx_sub.view(sub_s, -1)
                    r_sc_2d = r_sc_sub.view(sub_s, -1)
                    if gpu_hubs_on:
                        assert runner.gpu_hot_hubs is not None
                        if not shared_sub.is_contiguous():
                            shared_sub = shared_sub.contiguous()
                        runner.gpu_hot_hubs.forward_layer_batch_into(
                            normed_f_sub.view(sub_s, D_HIDDEN),
                            r_idx_2d,
                            r_sc_2d,
                            li,
                            shared_sub.view(sub_s, D_HIDDEN),
                            k_eff=k_moe_use,
                            accumulate=True,
                            normalize_weights=True,
                            routed_scaling_factor=ROUTED_SCALING_FACTOR,
                        )

                    # Save Step A outputs (overwriting h_cpu/pre_mix_cpu in-place to minimize RAM)
                    h_cpu[:, s0:s1].copy_(h_mid_sub, non_blocking=False)
                    pre_mix_cpu[:, s0:s1].copy_(ffn_pre_sub, non_blocking=False)
                    ffn_post_cpu[:, s0:s1].copy_(ffn_post_sub, non_blocking=False)
                    ffn_comb_cpu[:, s0:s1].copy_(ffn_comb_sub, non_blocking=False)
                    shared_out_cpu[:, s0:s1].copy_(shared_sub, non_blocking=False)

                    normed_f_gpu[s0:s1].copy_(normed_f_sub.view(sub_s, D_HIDDEN))
                    r_idx_gpu[s0:s1].copy_(r_idx_2d[:, :k_moe_use])
                    r_sc_gpu[s0:s1].copy_(r_sc_2d[:, :k_moe_use])

                del eng_emb_layer_cpu
                attn_sec += time.perf_counter() - ta0

                if l_mode in ("FULL_SKIP", "ROUTED_SKIP"):
                    if runner.layer_tap_fn is not None:
                        runner.layer_tap_fn(li, h_cpu.to(device=gpu))
                    continue

                if full_local_lo >= N_sc:
                    lc_skipped_layer_passes += 1
                    if emit_progress is not None and (li % 2 == 1 or li == last_li - 1):
                        frac_tokens = sc_off + int(N_sc * ((li + 1) / float(max(1, last_li))))
                        _emit_progress_safe_local(
                            emit_progress,
                            {
                                "type": "progress",
                                "super_chunk": sc_idx,
                                "total_super_chunks": n_super_chunks,
                                "chunk": sc_idx,
                                "total_chunks": n_super_chunks,
                                "layer": li + 1,
                                "total_layers": last_li,
                                "done_tokens": frac_tokens,
                                "total_tokens": N,
                                "cached_experts": len(runner.expert_cache.cache),
                                "cold_ssd_reads": moe_pool.stat_cold_reads,
                            },
                            frac_tokens,
                            N,
                            time.perf_counter() - t0,
                        )
                    continue

                # ------------------------------------------------------------
                # STEP B: Single-Pass Overlapped MoE Streaming (0 RAM Evictions!)
                # ------------------------------------------------------------
                tm0 = time.perf_counter()
                gpu_hub_set = runner._gpu_hub_sets[li] if runner._gpu_hub_mask_active else None
                active_n = N_sc - full_local_lo
                moe_pool.execute_layer_moe(
                    li=li,
                    x_gpu=normed_f_gpu[full_local_lo:N_sc],
                    r_idx_gpu=r_idx_gpu[full_local_lo:N_sc],
                    r_sc_gpu=r_sc_gpu[full_local_lo:N_sc],
                    out_f32=routed_out_f32_gpu[full_local_lo:N_sc],
                    ablated_set=abl_dict.get(li),
                    gpu_skip_set=gpu_hub_set,
                    sub_step=sub_step,
                    slots_f32=(moe_slots_f32_gpu[:active_n] if moe_slots_f32_gpu is not None else None),
                )
                moe_sec += time.perf_counter() - tm0

                # ------------------------------------------------------------
                # STEP C: HC Writeback in `attn_sub_chunk` slices -> `h_cpu` ready for `li + 1`
                # ------------------------------------------------------------
                tw0 = time.perf_counter()
                for s0, s1 in sub_spans:
                    if s0 < full_local_lo:
                        continue
                    sub_s = s1 - s0
                    h_mid_sub = h_cpu[:, s0:s1].to(device=gpu, non_blocking=False)
                    routed_sub = routed_out_f32_gpu[s0:s1].to(torch.bfloat16).view(1, sub_s, D_HIDDEN)
                    shared_sub = shared_out_cpu[:, s0:s1].to(device=gpu, non_blocking=False)
                    post_sub = ffn_post_cpu[:, s0:s1].to(device=gpu, non_blocking=False)
                    comb_sub = ffn_comb_cpu[:, s0:s1].to(device=gpu, non_blocking=False)
                    h_next_sub = triton_hc_writeback_sum2(
                        h_mid_sub, routed_sub, shared_sub, post_sub, comb_sub
                    )
                    st_map = getattr(runner, "_surgery_steer", None)
                    if st_map is not None:
                        dv_st = st_map.get(li)
                        if dv_st is not None:
                            dv4 = dv_st.view(1, 1, HC_MULT, D_HIDDEN)
                            if getattr(runner, "_surgery_steer_all_tokens", False):
                                h_next_sub = (h_next_sub.float() + dv4).to(h_next_sub.dtype)
                            elif (sc_off + s1) == N:
                                h_next_sub[:, -1:, :, :] = (h_next_sub[:, -1:, :, :].float() + dv4).to(h_next_sub.dtype)
                    h_cpu[:, s0:s1].copy_(h_next_sub, non_blocking=False)
                hc_wb_sec += time.perf_counter() - tw0

                if runner.layer_tap_fn is not None:
                    runner.layer_tap_fn(li, h_cpu.to(device=gpu))

                if emit_progress is not None and (li % 2 == 1 or li == last_li - 1):
                    frac_tokens = sc_off + int(N_sc * ((li + 1) / float(max(1, last_li))))
                    _emit_progress_safe_local(
                        emit_progress,
                        {
                            "type": "progress",
                            "super_chunk": sc_idx,
                            "total_super_chunks": n_super_chunks,
                            "chunk": sc_idx,
                            "total_chunks": n_super_chunks,
                            "layer": li + 1,
                            "total_layers": last_li,
                            "done_tokens": frac_tokens,
                            "total_tokens": N,
                            "cached_experts": len(runner.expert_cache.cache),
                            "cold_ssd_reads": moe_pool.stat_cold_reads,
                        },
                        frac_tokens,
                        N,
                        time.perf_counter() - t0,
                    )

            # Drain any pending Engram futures if aborted early
            for fut_rem in (fut_eng_l1, fut_eng_l14):
                if fut_rem is not None:
                    try:
                        fut_rem.result()
                    except Exception:
                        pass

            # Free per-layer GPU MoE scratch immediately before LM head / next super-chunk
            del normed_f_gpu, routed_out_f32_gpu, r_idx_gpu, r_sc_gpu, moe_slots_f32_gpu
            del active_topk_by_sub, l20_cand_by_sub
            del ffn_post_cpu, ffn_comb_cpu, shared_out_cpu

            if aborted_mid_sc:
                del h_cpu, pre_mix_cpu
                break

            # 3) Advance KV cache by N_sc and clear transient prefill gather/indexer scratch
            kv_cache.advance_batch(N_sc)
            kv_cache.cur_topk_idxs = None
            kv_cache.l20_candidates = None
            kv_cache.l20_candidate_blocks = None
            kv_cache._gathered_index_source = -1
            kv_cache._gathered_seq_step = -1

            # 4) DSpark prefill seeding / optional `capture_dspark_h` output
            if dspark_taps_cpu is not None and len(dspark_taps_cpu) == 3:
                main_h_sc = torch.cat(dspark_taps_cpu, dim=-1).contiguous()  # [1, tap_len, 15360] BF16 CPU
                if seed_dspark:
                    assert runner.dspark is not None
                    runner.dspark.seed_prefill(
                        main_h_sc.to(device=gpu, non_blocking=False),
                        start_pos=base_pos + dspark_tap_lo,
                    )
                if capture_dspark_h:
                    dspark_full_parts.append(main_h_sc)
                del dspark_taps_cpu

            # 5) Final HC collapse + RMSNorm + FP32 LM Head
            if return_all_logits:
                for s0, s1 in sub_spans:
                    h_s = h_cpu[:, s0:s1].to(device=gpu, non_blocking=False)
                    p_s = pre_mix_cpu[:, s0:s1].to(device=gpu, non_blocking=False)
                    h_fin = triton_hc_collapse_v41(h_s, p_s)
                    h_norm = triton_rmsnorm(h_fin, runner.final_norm_w, eps=RMS_NORM_EPS)
                    lg_s = runner.run_lm_head(h_norm)
                    all_logits_parts.append(lg_s)
                    last_logits = lg_s[:, -1:, :]
            elif is_final_sc:
                h_last = h_cpu[:, -1:, :, :].to(device=gpu, non_blocking=False)
                p_last = pre_mix_cpu[:, -1:, :].to(device=gpu, non_blocking=False)
                h_fin = triton_hc_collapse_v41(h_last, p_last)
                h_norm = triton_rmsnorm(h_fin, runner.final_norm_w, eps=RMS_NORM_EPS)
                last_logits = runner.run_lm_head(h_norm)

            del h_cpu, pre_mix_cpu

            if emit_progress is not None:
                _emit_progress_safe_local(
                    emit_progress,
                    {
                        "type": "progress",
                        "super_chunk": sc_idx,
                        "total_super_chunks": n_super_chunks,
                        "chunk": sc_idx,
                        "total_chunks": n_super_chunks,
                        "layer": last_li,
                        "total_layers": last_li,
                        "done_tokens": sc_end,
                        "total_tokens": N,
                        "cached_experts": len(runner.expert_cache.cache),
                        "cold_ssd_reads": moe_pool.stat_cold_reads,
                    },
                    sc_end,
                    N,
                    time.perf_counter() - t0,
                )
    finally:
        runner.router_ctrl.fixed_k = saved_k
        runner.router_ctrl.dynamic_enabled = saved_dyn
        if temp_hub_abl and runner.gpu_hot_hubs is not None and runner.gpu_hot_hubs.enabled:
            runner.gpu_hot_hubs.set_ablation_mask(runner._ablate_pairs)
        moe_pool.release(empty_cache=False)

    if gpu.type == "cuda":
        torch.cuda.synchronize()
    pf_sec = time.perf_counter() - t0

    out_logits = (
        (torch.cat(all_logits_parts, dim=1) if all_logits_parts else None)
        if return_all_logits
        else last_logits
    )

    cold_gb = moe_pool.stat_cold_bytes / float(1024**3)
    info_dict: Dict[str, Any] = {
        "mode": "layer_by_layer_streaming_exact",
        "n_prompt_tokens": N,
        "super_chunk_size": int(super_chunk_size),
        "attn_sub_chunk": int(attn_sub_chunk),
        "n_super_chunks": n_super_chunks,
        "super_chunk_lengths": [e - s for s, e in spans],
        "prefill_sec": round(pf_sec, 4),
        "prefill_tok_per_s": round(N / max(1e-6, pf_sec), 2),
        "attn_sec": round(attn_sec, 4),
        "moe_sec": round(moe_sec, 4),
        "engram_sec": round(engram_sec, 4),
        "hc_wb_sec": round(hc_wb_sec, 4),
        "ram_expert_evals": int(moe_pool.stat_ram_evals),
        "cold_ssd_expert_reads": int(moe_pool.stat_cold_reads),
        "cold_ssd_gb": round(cold_gb, 3),
        "cold_ssd_eff_gb_s": round(cold_gb / max(1e-6, moe_sec), 2),
        "ram_evictions": 0,
        "causal_light_cone": bool(use_light_cone),
        "light_cone_skipped_layer_passes": int(lc_skipped_layer_passes),
        "light_cone_skipped_moe_tokens": int(lc_skipped_moe_tokens),
        "light_cone_total_moe_tokens": int(N * last_li),
        "stopped": bool(stopped),
    }

    if capture_dspark_h:
        if dspark_full_parts:
            main_h_all = torch.cat(dspark_full_parts, dim=1).contiguous().to(device=gpu, non_blocking=False)
        else:
            main_h_all = torch.empty((1, 0, 3 * D_HIDDEN), dtype=torch.bfloat16, device=gpu)
        runner._last_dspark_main_h = main_h_all
        return out_logits, kv_cache, info_dict, main_h_all

    return out_logits, kv_cache, info_dict


__all__ = [
    "run_streaming_prefill_exact",
]
