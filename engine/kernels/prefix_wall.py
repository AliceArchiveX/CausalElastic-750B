"""100% Bit-Exact 4-Source-Layer Prefix KV + Engram Hash Wall for DeepSeek-V4.1-Flash.

Exploits DeepSeek-V4.1-Flash's compact KV architecture:
  - 40 sliding-window rings (`[40, 128, 512]` BF16 = 5.00 MiB constant)
  - 4 shared compressed-KV banks (`L2, L8, L14` r=2; `L20` r=1 -> 720 B/tok)
  - 4 shared indexer-K banks (`L2, L8, L14` r=2; `L20` r=1 -> 170 B/tok)
  - 3 ratio-2 FP32 partial-group states (`L2, L8, L14` -> 24 KiB constant)
  - 2-layer `V41NgramHashState` rolling 3-token lookback (`32 B` constant)
  - Optional last-token FP32 logits (`0.49 MiB`) for zero-prefill 100% exact hits

Total snapshot footprint for a 2,000-token prefix is only ~7.3 MiB in host RAM,
bounded by a strict `max_total_bytes <= 256 MiB` LRU budget so 22G/44G RSS caps
are never breached. Boundary-exact prefix matching guarantees `0.000000` drift.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from engine.engram_runtime import V41NgramHashSnapshot
from engine.kernels.formats import COMPRESS_RATIOS_40, KV_SOURCE_LAYERS


@dataclass
class PrefixWallSnapshot:
    """Self-contained CPU host snapshot of exact V4.1 KV + Engram state at boundary `seq_len`."""

    token_ids: Tuple[int, ...]
    seq_len: int
    mode: str  # "exact" (reusable by both exact & fast modes) or "turbo_lossy"
    window_kv: torch.Tensor                  # [40, 128, 512] BF16 CPU
    ckv_len: Dict[int, int]                  # bank_li -> committed compressed slots
    ckv_w: Dict[int, torch.Tensor]           # bank_li -> [c_len, 256] uint8 CPU
    ckv_s_u8: Dict[int, torch.Tensor]        # bank_li -> [c_len, 32] uint8 CPU (float8_e4m3fn bitview)
    ik_w: Dict[int, torch.Tensor]            # bank_li -> [c_len, 64] uint8 CPU
    ik_s: Dict[int, torch.Tensor]            # bank_li -> [c_len, 4] uint8 CPU
    kv_state: Dict[int, torch.Tensor]        # ratio-2 bank_li -> [2, 512] FP32 CPU
    score_state: Dict[int, torch.Tensor]     # ratio-2 bank_li -> [2, 512] FP32 CPU
    engram_snap: V41NgramHashSnapshot
    last_logits: Optional[torch.Tensor]      # [VOCAB_SIZE] FP32 CPU (for 100% full-prefix hit)
    prompt_mass: Optional[np.ndarray]        # [40, 384] FP32 CPU
    nbytes: int


def _tensor_nbytes(t: Optional[torch.Tensor]) -> int:
    if t is None:
        return 0
    return int(t.numel()) * int(t.element_size())


class PrefixKVWall:
    """Bounded host-RAM LRU cache of exact V4.1 prefix KV + Engram boundary snapshots."""

    def __init__(
        self,
        max_snapshots: int = 2,
        max_total_bytes: int = 256 * 1024 * 1024,
        min_tokens: int = 64,
    ) -> None:
        self.max_snapshots: int = max(1, int(max_snapshots))
        self.max_total_bytes: int = max(8 * 1024 * 1024, int(max_total_bytes))
        self.min_tokens: int = max(1, int(min_tokens))
        self._entries: OrderedDict[Tuple[Tuple[int, ...], str], PrefixWallSnapshot] = OrderedDict()
        self._total_bytes: int = 0
        self.stat_saves: int = 0
        self.stat_hits: int = 0
        self.stat_exact_zero_prefill_hits: int = 0
        self.stat_evictions: int = 0
        self.stat_skipped_oversize: int = 0

    @property
    def total_bytes(self) -> int:
        return int(self._total_bytes)

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def stats(self) -> Dict[str, Any]:
        return {
            "snapshots": len(self._entries),
            "max_snapshots": self.max_snapshots,
            "total_mb": round(self._total_bytes / (1024.0 * 1024.0), 2),
            "cap_mb": round(self.max_total_bytes / (1024.0 * 1024.0), 2),
            "saves": self.stat_saves,
            "hits": self.stat_hits,
            "exact_zero_prefill_hits": self.stat_exact_zero_prefill_hits,
            "evictions": self.stat_evictions,
            "skipped_oversize": self.stat_skipped_oversize,
            "lengths": [s.seq_len for s in self._entries.values()],
        }

    def _estimate_snapshot_bytes(self, kv_cache: Any, seq_len: int, has_logits: bool) -> int:
        tot = _tensor_nbytes(kv_cache.window_kv)
        for bank_li in KV_SOURCE_LAYERS:
            ratio = COMPRESS_RATIOS_40[bank_li]
            c_len = int(seq_len) // ratio
            if c_len > 0:
                # ckv_w (256) + ckv_s (32) + ik_w (64) + ik_s (4) = 356 B/slot
                tot += c_len * (256 + 32 + 64 + 4)
        for bank_li in kv_cache.kv_state:
            tot += _tensor_nbytes(kv_cache.kv_state[bank_li])
            tot += _tensor_nbytes(kv_cache.score_state[bank_li])
        if has_logits:
            tot += 129280 * 4
        tot += 40 * 384 * 4  # prompt_mass
        return int(tot)

    @torch.no_grad()
    def save_snapshot(
        self,
        token_ids: Sequence[int],
        kv_cache: Any,
        engram: Any,
        last_logits_1d: Optional[torch.Tensor] = None,
        prompt_mass: Optional[np.ndarray] = None,
        mode: str = "exact",
    ) -> Optional[PrefixWallSnapshot]:
        """Capture an exact host-RAM snapshot at the current KV + Engram boundary."""
        if kv_cache is None or engram is None:
            return None
        if getattr(kv_cache, "max_batch_size", 1) != 1:
            return None
        seq_len = int(kv_cache.get_seq_length())
        if seq_len < self.min_tokens or len(token_ids) != seq_len:
            return None
        if int(engram.hash_state.seq_pos) != seq_len:
            return None

        tok_tuple = tuple(int(x) for x in token_ids)
        mode_norm = "exact" if mode == "exact" else str(mode)
        key = (tok_tuple, mode_norm)

        # If exact same boundary already exists, refresh LRU and optionally attach logits
        if key in self._entries:
            existing = self._entries[key]
            self._entries.move_to_end(key)
            if existing.last_logits is None and last_logits_1d is not None:
                lg_cpu = last_logits_1d.detach().float().reshape(-1).cpu().clone()
                add_b = _tensor_nbytes(lg_cpu)
                if self._total_bytes + add_b <= self.max_total_bytes:
                    existing.last_logits = lg_cpu
                    existing.nbytes += add_b
                    self._total_bytes += add_b
            return existing

        est_bytes = self._estimate_snapshot_bytes(kv_cache, seq_len, has_logits=(last_logits_1d is not None))
        if est_bytes > self.max_total_bytes:
            self.stat_skipped_oversize += 1
            return None

        # Copy compact tensors to CPU host RAM
        win_cpu = kv_cache.window_kv.detach().to(device="cpu", non_blocking=False).clone()
        ckv_len: Dict[int, int] = {}
        ckv_w: Dict[int, torch.Tensor] = {}
        ckv_s_u8: Dict[int, torch.Tensor] = {}
        ik_w: Dict[int, torch.Tensor] = {}
        ik_s: Dict[int, torch.Tensor] = {}

        for bank_li in KV_SOURCE_LAYERS:
            ratio = COMPRESS_RATIOS_40[bank_li]
            c_len = seq_len // ratio
            ckv_len[bank_li] = c_len
            if c_len > 0:
                ckv_w[bank_li] = kv_cache.ckv_w[bank_li][:c_len].detach().to(device="cpu", non_blocking=False).clone()
                ckv_s_u8[bank_li] = (
                    kv_cache.ckv_s[bank_li].view(torch.uint8)[:c_len].detach().to(device="cpu", non_blocking=False).clone()
                )
                ik_w[bank_li] = kv_cache.ik_w[bank_li][:c_len].detach().to(device="cpu", non_blocking=False).clone()
                ik_s[bank_li] = kv_cache.ik_s[bank_li][:c_len].detach().to(device="cpu", non_blocking=False).clone()
            else:
                ckv_w[bank_li] = torch.empty((0, kv_cache.ckv_w[bank_li].shape[-1]), dtype=torch.uint8)
                ckv_s_u8[bank_li] = torch.empty((0, kv_cache.ckv_s[bank_li].shape[-1]), dtype=torch.uint8)
                ik_w[bank_li] = torch.empty((0, kv_cache.ik_w[bank_li].shape[-1]), dtype=torch.uint8)
                ik_s[bank_li] = torch.empty((0, kv_cache.ik_s[bank_li].shape[-1]), dtype=torch.uint8)

        kv_state: Dict[int, torch.Tensor] = {}
        score_state: Dict[int, torch.Tensor] = {}
        for bank_li in kv_cache.kv_state:
            kv_state[bank_li] = kv_cache.kv_state[bank_li].detach().to(device="cpu", non_blocking=False).clone()
            score_state[bank_li] = kv_cache.score_state[bank_li].detach().to(device="cpu", non_blocking=False).clone()

        eng_snap = engram.snapshot_state()
        lg_cpu = (
            last_logits_1d.detach().float().reshape(-1).cpu().clone()
            if last_logits_1d is not None
            else None
        )
        pm_cpu = prompt_mass.astype(np.float32, copy=True) if prompt_mass is not None else None

        actual_bytes = _tensor_nbytes(win_cpu) + _tensor_nbytes(lg_cpu)
        for bank_li in KV_SOURCE_LAYERS:
            actual_bytes += (
                _tensor_nbytes(ckv_w[bank_li])
                + _tensor_nbytes(ckv_s_u8[bank_li])
                + _tensor_nbytes(ik_w[bank_li])
                + _tensor_nbytes(ik_s[bank_li])
            )
        for bank_li in kv_state:
            actual_bytes += _tensor_nbytes(kv_state[bank_li]) + _tensor_nbytes(score_state[bank_li])
        if pm_cpu is not None:
            actual_bytes += int(pm_cpu.nbytes)

        if actual_bytes > self.max_total_bytes:
            self.stat_skipped_oversize += 1
            return None

        while self._entries and (
            len(self._entries) >= self.max_snapshots
            or (self._total_bytes + actual_bytes) > self.max_total_bytes
        ):
            _, old = self._entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - old.nbytes)
            self.stat_evictions += 1

        snap = PrefixWallSnapshot(
            token_ids=tok_tuple,
            seq_len=seq_len,
            mode=mode_norm,
            window_kv=win_cpu,
            ckv_len=ckv_len,
            ckv_w=ckv_w,
            ckv_s_u8=ckv_s_u8,
            ik_w=ik_w,
            ik_s=ik_s,
            kv_state=kv_state,
            score_state=score_state,
            engram_snap=eng_snap,
            last_logits=lg_cpu,
            prompt_mass=pm_cpu,
            nbytes=actual_bytes,
        )
        self._entries[key] = snap
        self._total_bytes += actual_bytes
        self.stat_saves += 1
        return snap

    @torch.no_grad()
    def save_prefix_slice(
        self,
        token_ids: Sequence[int],
        slice_len: int,
        kv_cache: Any,
        engram: Any,
        mode: str = "exact",
    ) -> Optional[PrefixWallSnapshot]:
        """Capture an exact host-RAM snapshot of the first `slice_len` tokens after a full prefill.

        Only safe when `total_len <= window_cap` (128, so the sliding-window ring has not wrapped)
        and `slice_len` is divisible by every KV compression ratio (2, so partial-group state resets
        cleanly to `0 / -inf`). Rebuilds the rolling Engram hash state on CPU without mutating
        live `engram.hash_state`.
        """
        if kv_cache is None or engram is None or not hasattr(engram, "hash_state"):
            return None
        if getattr(kv_cache, "max_batch_size", 1) != 1:
            return None
        total_len = int(kv_cache.get_seq_length())
        win_cap = int(kv_cache.window_kv.shape[1]) if kv_cache.window_kv.ndim == 3 else 0
        cut = int(slice_len)
        if total_len <= 0 or total_len > 128 or total_len > win_cap or len(token_ids) != total_len:
            return None
        if cut < self.min_tokens or cut >= total_len or (cut % 2) != 0:
            return None
        if any((cut % COMPRESS_RATIOS_40[li]) != 0 for li in KV_SOURCE_LAYERS):
            return None
        hs = engram.hash_state
        if int(hs.seq_pos) != total_len or getattr(hs, "_hist_batch", None) is None or hs._hist_batch.shape[0] != 1:
            return None

        tok_tuple = tuple(int(x) for x in token_ids[:cut])
        mode_norm = "exact" if mode == "exact" else str(mode)
        key = (tok_tuple, mode_norm)
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]

        est_bytes = self._estimate_snapshot_bytes(kv_cache, cut, has_logits=False)
        if est_bytes > self.max_total_bytes:
            self.stat_skipped_oversize += 1
            return None

        win_cpu = torch.zeros_like(kv_cache.window_kv, device="cpu")
        win_cpu[:, :cut, :].copy_(kv_cache.window_kv[:, :cut, :].detach().to(device="cpu", non_blocking=False))

        ckv_len: Dict[int, int] = {}
        ckv_w: Dict[int, torch.Tensor] = {}
        ckv_s_u8: Dict[int, torch.Tensor] = {}
        ik_w: Dict[int, torch.Tensor] = {}
        ik_s: Dict[int, torch.Tensor] = {}
        for bank_li in KV_SOURCE_LAYERS:
            ratio = COMPRESS_RATIOS_40[bank_li]
            c_len = cut // ratio
            ckv_len[bank_li] = c_len
            if c_len > 0:
                ckv_w[bank_li] = kv_cache.ckv_w[bank_li][:c_len].detach().to(device="cpu", non_blocking=False).clone()
                ckv_s_u8[bank_li] = (
                    kv_cache.ckv_s[bank_li].view(torch.uint8)[:c_len].detach().to(device="cpu", non_blocking=False).clone()
                )
                ik_w[bank_li] = kv_cache.ik_w[bank_li][:c_len].detach().to(device="cpu", non_blocking=False).clone()
                ik_s[bank_li] = kv_cache.ik_s[bank_li][:c_len].detach().to(device="cpu", non_blocking=False).clone()
            else:
                ckv_w[bank_li] = torch.empty((0, kv_cache.ckv_w[bank_li].shape[-1]), dtype=torch.uint8)
                ckv_s_u8[bank_li] = torch.empty((0, kv_cache.ckv_s[bank_li].shape[-1]), dtype=torch.uint8)
                ik_w[bank_li] = torch.empty((0, kv_cache.ik_w[bank_li].shape[-1]), dtype=torch.uint8)
                ik_s[bank_li] = torch.empty((0, kv_cache.ik_s[bank_li].shape[-1]), dtype=torch.uint8)

        kv_state: Dict[int, torch.Tensor] = {}
        score_state: Dict[int, torch.Tensor] = {}
        for bank_li in kv_cache.kv_state:
            kv_state[bank_li] = torch.zeros_like(kv_cache.kv_state[bank_li], device="cpu")
            score_state[bank_li] = torch.full_like(kv_cache.score_state[bank_li], -float("inf"), device="cpu")

        orig_hist = hs._hist_batch.copy()
        orig_pos = int(hs._pos)
        try:
            zero_snap = V41NgramHashSnapshot(hist_batch=np.full_like(orig_hist, hs.DEAD), pos=0)
            hs.rollback_to(zero_snap, accepted_tokens=tok_tuple)
            eng_snap = hs.snapshot_state()
        finally:
            hs._hist_batch = orig_hist
            hs._pos = orig_pos

        actual_bytes = _tensor_nbytes(win_cpu)
        for bank_li in KV_SOURCE_LAYERS:
            actual_bytes += (
                _tensor_nbytes(ckv_w[bank_li])
                + _tensor_nbytes(ckv_s_u8[bank_li])
                + _tensor_nbytes(ik_w[bank_li])
                + _tensor_nbytes(ik_s[bank_li])
            )
        for bank_li in kv_state:
            actual_bytes += _tensor_nbytes(kv_state[bank_li]) + _tensor_nbytes(score_state[bank_li])

        if actual_bytes > self.max_total_bytes:
            self.stat_skipped_oversize += 1
            return None

        while self._entries and (
            len(self._entries) >= self.max_snapshots
            or (self._total_bytes + actual_bytes) > self.max_total_bytes
        ):
            _, old = self._entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - old.nbytes)
            self.stat_evictions += 1

        snap = PrefixWallSnapshot(
            token_ids=tok_tuple,
            seq_len=cut,
            mode=mode_norm,
            window_kv=win_cpu,
            ckv_len=ckv_len,
            ckv_w=ckv_w,
            ckv_s_u8=ckv_s_u8,
            ik_w=ik_w,
            ik_s=ik_s,
            kv_state=kv_state,
            score_state=score_state,
            engram_snap=eng_snap,
            last_logits=None,
            prompt_mass=None,
            nbytes=actual_bytes,
        )
        self._entries[key] = snap
        self._total_bytes += actual_bytes
        self.stat_saves += 1
        return snap

    def find_best_match(
        self,
        new_ids: Sequence[int],
        target_mode: str = "exact",
        allow_exact_full_match: bool = True,
    ) -> Optional[Tuple[PrefixWallSnapshot, int]]:
        """Find longest exact boundary snapshot matching a prefix of `new_ids`.

        Snapshots saved with `mode="exact"` are 100% lossless and valid for BOTH `"exact"` and
        `"turbo_lossy"`. Snapshots saved with `mode="turbo_lossy"` are only matched by `"turbo_lossy"`.
        """
        n_new = len(new_ids)
        if n_new < self.min_tokens or not self._entries:
            return None
        new_tuple = tuple(int(x) for x in new_ids)

        best_key: Optional[Tuple[Tuple[int, ...], str]] = None
        best_snap: Optional[PrefixWallSnapshot] = None
        best_len: int = 0

        for key, snap in self._entries.items():
            if snap.mode != "exact" and snap.mode != target_mode:
                continue
            p = snap.seq_len
            if p < self.min_tokens or p > n_new:
                continue
            if p == n_new and ((not allow_exact_full_match) or snap.last_logits is None):
                continue
            if p <= best_len:
                continue
            if new_tuple[:p] == snap.token_ids:
                best_key = key
                best_snap = snap
                best_len = p

        if best_snap is None or best_key is None:
            return None
        self._entries.move_to_end(best_key)
        return best_snap, best_len

    @torch.no_grad()
    def restore_snapshot(
        self,
        snap: PrefixWallSnapshot,
        runner: Any,
        kv_cache: Optional[Any] = None,
    ) -> float:
        """Restore exact KV + Engram state from `snap` into `runner` (< 20 ms).

        Ensures S=1 CUDA Graphs are captured BEFORE restoring so live KV is never wiped.
        Returns elapsed restore wall time in milliseconds.
        """
        t0 = time.perf_counter()
        cache = runner.kv_cache if kv_cache is None else kv_cache
        assert cache is not None, "PrefixKVWall.restore_snapshot requires a valid V41SharedKVCache"
        if snap.seq_len > int(cache.seq_cap):
            raise ValueError(f"Snapshot seq_len={snap.seq_len} exceeds cache.seq_cap={cache.seq_cap}")
        if snap.seq_len > int(getattr(runner, "max_pos_cache", snap.seq_len)):
            runner.expand_rope_table(min(int(cache.seq_cap), max(snap.seq_len + 1024, int(runner.max_pos_cache) * 2)))

        # Capture S=1 CUDA graphs BEFORE restoring KV (graph capture resets `runner.kv_cache`!)
        if (
            getattr(runner, "use_cuda_graphs", False)
            and cache is getattr(runner, "kv_cache", None)
            and getattr(runner, "gpu", torch.device("cpu")).type == "cuda"
            and hasattr(runner, "_all_layers_normal")
            and runner._all_layers_normal()
            and getattr(runner.cpu_engine, "cudart_ready", False)
        ):
            if (not getattr(runner, "_s1_graphs_captured", False)) or (
                runner._graph_signature(runner.profile) != getattr(runner, "_captured_graph_sig", None)
            ):
                runner.capture_s1_chained_graphs(force=True)
            elif getattr(runner, "_plan_synced_engine", None) is not runner.cpu_engine:
                runner._sync_native_plan_to_cpp()

        cache.reset()
        dev = cache.device
        cache.window_kv.copy_(snap.window_kv.to(device=dev, non_blocking=False))

        for bank_li in KV_SOURCE_LAYERS:
            c_len = int(snap.ckv_len[bank_li])
            if c_len > 0:
                ckv_dev = cache.ckv_w[bank_li].device
                cache.ckv_w[bank_li][:c_len].copy_(snap.ckv_w[bank_li].to(device=ckv_dev, non_blocking=False))
                cache.ckv_s[bank_li].view(torch.uint8)[:c_len].copy_(
                    snap.ckv_s_u8[bank_li].to(device=ckv_dev, non_blocking=False)
                )
                ik_dev = cache.ik_w[bank_li].device
                cache.ik_w[bank_li][:c_len].copy_(snap.ik_w[bank_li].to(device=ik_dev, non_blocking=False))
                cache.ik_s[bank_li][:c_len].copy_(snap.ik_s[bank_li].to(device=ik_dev, non_blocking=False))
            cache.ckv_len[bank_li] = c_len

        for bank_li in cache.kv_state:
            cache.kv_state[bank_li].copy_(snap.kv_state[bank_li].to(device=dev, non_blocking=False))
            cache.score_state[bank_li].copy_(snap.score_state[bank_li].to(device=dev, non_blocking=False))

        cache.seq_len = int(snap.seq_len)
        cache._sync_gpu_meta(cache.seq_len)

        runner.engram.rollback_to(snap.engram_snap, accepted_tokens=())
        if getattr(runner, "dspark", None) is not None:
            runner.dspark.reset()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        self.stat_hits += 1
        return (time.perf_counter() - t0) * 1000.0


__all__ = [
    "PrefixKVWall",
    "PrefixWallSnapshot",
]
