"""Zero-Transcode Causal-Graded NVMe Cache & Sealed VirtualAlloc Slab Pool for DeepSeek-V4.1-Flash.

Strictly read-only on official model weights (0 bytes modified).
Stores pre-folded runtime expert buffers locally in fixed-stride flat layer files (`L00.qbin`..`L39.qbin`):
  - Default scheme `V41_EDGE5_Q3_MID35_Q2` (`166.113 GiB` total for all 15,360 experts):
      * 5 Edge layers (`L00, L01, L02, L38, L39`): `Q3_G64` (`15,482,880 B` = `14.765625 MiB` / expert)
      * 35 Mid layers (`L03..L37`):                `Q2_G64` (`11,059,200 B` = `10.546875 MiB` / expert)
  - Zero hash layers (`40` MoE layers x `384` routed experts = `15,360` total; `bitmap.bin = 15,360 B`).
  - Sealed per-format 4 KB page-aligned OS slabs (`VirtualAlloc` on Windows) for 0.00 GiB runtime drift:
      * Sealed `22.0 GiB` budget: `2,007` slots (`320 Q3 + 1,687 Q2` = `21.990 GiB`)
      * Wide   `44.0 GiB` budget: `4,015` slots (`640 Q3 + 3,375 Q2` = `43.990 GiB`)
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
import ctypes
import gc
import hashlib
import inspect
import json
import math
import os
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
import psutil
import torch

from engine.kernels.formats import (
    D_HIDDEN,
    D_INTER,
    EDGE_Q3_LAYERS as _EDGE_Q3_LAYERS_TUPLE,
    FMT_BYTES,
    FMT_MXFP4,
    FMT_MXFP4_EXACT_T,
    FMT_MXFP4_RAW,
    FMT_NAMES,
    FMT_Q2_G64,
    FMT_Q2_G128,
    FMT_Q3_G64,
    FMT_Q3_K256,
    NUM_EXPERTS,
    NUM_LAYERS,
    TOTAL_EXPERTS,
    build_v41_fmt_map,
)
from engine.kernels.shard_io import (
    CausalQuantV14ExpertCache,
    DualDriveShardIndex,
    read_packed_expert_flat,
)

MANIFEST_VERSION: int = 2
EDGE_Q3_LAYERS: FrozenSet[int] = frozenset(_EDGE_Q3_LAYERS_TUPLE)
assert NUM_LAYERS == 40
assert NUM_EXPERTS == 384
assert TOTAL_EXPERTS == 15360
assert EDGE_Q3_LAYERS == frozenset({0, 1, 2, 38, 39})

# Locked V4.1 edge-heavy slab budgets (5L Q3 @ 15,482,880 B + 35L Q2 @ 11,059,200 B)
V41_SLAB_BUDGET_22G: Dict[int, int] = {FMT_Q3_G64: 320, FMT_Q2_G64: 1687}  # 2,007 slots = 21.990 GiB
V41_SLAB_BUDGET_44G: Dict[int, int] = {FMT_Q3_G64: 640, FMT_Q2_G64: 3375}  # 4,015 slots = 43.990 GiB

_TRANSCODE_ARITY_CACHE: Dict[int, int] = {}

# Empirical 40-layer U-shaped active-expert profile (wide shallow/late & L15 spine, narrow mid L20..L34)
DEFAULT_V41_LAYER_ACTIVE_PROFILE: Tuple[float, ...] = (
    220.0, 180.0, 176.0, 135.0, 158.0, 154.0, 110.0, 104.0,
    114.0, 111.0, 116.0, 107.0, 142.0, 167.0, 127.0, 174.0,
    101.0, 134.0, 127.0, 192.0, 101.0, 126.0, 123.0, 144.0,
    101.0,  81.0,  92.0, 117.0,  81.0, 131.0, 115.0, 127.0,
    123.0, 114.0, 131.0, 134.0, 139.0, 156.0, 157.0, 175.0,
)
assert len(DEFAULT_V41_LAYER_ACTIVE_PROFILE) == NUM_LAYERS

_SPINE_QUOTA_BOOST_LAYERS: FrozenSet[int] = frozenset({0, 1, 2, 3, 15, 38, 39})


def _slab_pool_key(fmt: int) -> int:
    """Map formats sharing identical 18,800,640 B MXFP4 slab geometry to one unified OS slab pool."""
    f = int(fmt)
    return FMT_MXFP4_RAW if f in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T) else f


def compute_nonuniform_layer_quotas(
    total_slots: int,
    global_prior: Optional[Any] = None,
    layer_fmt_map: Optional[Dict[int, int]] = None,
    fmt_max_slots: Optional[Dict[int, int]] = None,
    min_per_layer: int = 8,
) -> Dict[int, int]:
    """Allocate non-uniform per-layer slot quotas summing strictly to `total_slots`.

    Combines the empirical U-shaped 40-layer active-expert profile with optional
    `global_prior` per-layer effective entropy (`exp(H(p_l))`), giving wider quotas
    to high-entropy shallow/late & critical-spine layers (`L0..L5`, `L15`, `L36..L39`)
    and leaner quotas to narrow mid layers (`L20..L34`) while preserving exact RAM caps.
    """
    emp = np.asarray(DEFAULT_V41_LAYER_ACTIVE_PROFILE, dtype=np.float64)
    emp = emp / max(1e-9, float(emp.mean()))

    weights = emp.copy()
    if global_prior is not None:
        try:
            gp = np.asarray(global_prior, dtype=np.float64)
            if gp.shape == (NUM_LAYERS, NUM_EXPERTS):
                p = np.clip(gp, 0.0, None)
                rs = p.sum(axis=1, keepdims=True)
                p = np.where(rs > 1e-12, p / np.maximum(rs, 1e-12), 1.0 / NUM_EXPERTS)
                ent = -(p * np.log(np.maximum(p, 1e-12))).sum(axis=1)
                neff = np.exp(ent)
                neff = neff / max(1e-9, float(neff.mean()))
                weights = 0.65 * emp + 0.35 * neff
        except Exception:
            pass

    for li in _SPINE_QUOTA_BOOST_LAYERS:
        weights[li] *= 1.12
    # Gentle tempering so narrow mid layers stay well-provisioned (zero starvation on 22G!)
    weights = np.power(np.maximum(weights, 1e-6), 0.85)

    def _alloc_group(layers: List[int], budget: int) -> Dict[int, int]:
        n_l = len(layers)
        if n_l == 0:
            return {}
        b = max(0, min(int(budget), n_l * NUM_EXPERTS))
        lo = min(int(min_per_layer), b // max(1, n_l))
        q = {li: lo for li in layers}
        rem = b - lo * n_l
        if rem <= 0:
            return q
        while rem > 0:
            elig = [li for li in layers if q[li] < NUM_EXPERTS]
            if not elig:
                break
            w_sum = sum(float(weights[li]) for li in elig)
            if w_sum <= 1e-12:
                w_sum = float(len(elig))
            raw_add = {li: rem * (float(weights[li]) / w_sum) for li in elig}
            added = 0
            fracs: List[Tuple[float, int]] = []
            for li in elig:
                room = NUM_EXPERTS - q[li]
                inc = min(room, int(math.floor(raw_add[li])))
                q[li] += inc
                added += inc
                if q[li] < NUM_EXPERTS:
                    fracs.append((raw_add[li] - math.floor(raw_add[li]), li))
            rem -= added
            if rem <= 0:
                break
            fracs.sort(key=lambda x: (-x[0], x[1]))
            if not fracs:
                break
            given_round = 0
            for _, li in fracs:
                if rem <= 0:
                    break
                if q[li] < NUM_EXPERTS:
                    q[li] += 1
                    rem -= 1
                    given_round += 1
            if given_round == 0:
                break
        return q

    if fmt_max_slots and layer_fmt_map is not None:
        pool_layers: Dict[int, List[int]] = {}
        for li in range(NUM_LAYERS):
            pk = _slab_pool_key(int(layer_fmt_map.get(li, FMT_MXFP4_RAW)))
            pool_layers.setdefault(pk, []).append(li)
        pool_caps: Dict[int, int] = {}
        for f, cnt in fmt_max_slots.items():
            pk = _slab_pool_key(int(f))
            pool_caps[pk] = pool_caps.get(pk, 0) + int(cnt)
        quotas: Dict[int, int] = {}
        for pk, l_list in pool_layers.items():
            quotas.update(_alloc_group(l_list, pool_caps.get(pk, 0)))
        for li in range(NUM_LAYERS):
            quotas.setdefault(li, 0)
        return quotas

    return _alloc_group(list(range(NUM_LAYERS)), int(total_slots))


def default_layer_fmt(li: int) -> int:
    return FMT_Q3_G64 if int(li) in EDGE_Q3_LAYERS else FMT_Q2_G64


def default_cache_dir_for_model(model_dir: Path | str) -> Path:
    """Resolve a clean sibling cache folder next to the read-only official model folder."""
    p = Path(model_dir).resolve()
    if p == p.parent:
        drv = (p.drive or "root").replace(":", "").replace("\\", "").replace("/", "") or "root"
        return Path(tempfile.gettempdir()) / f".causal_elastic_v41_cache_{drv}"
    return p.parent / f".causal_elastic_v41_cache_{p.name}"


def compute_model_sha256(model_dir: Path | str) -> str:
    """Deterministic fingerprint of the official read-only V4.1 checkpoint metadata."""
    md = Path(model_dir)
    h = hashlib.sha256()
    h.update((md / "config.json").read_bytes())
    h.update((md / "model.safetensors.index.json").read_bytes())
    return h.hexdigest()


def compute_slab_slot_budget(
    ram_budget_gib: float,
    layer_fmt_map: Optional[Dict[int, int]] = None,
    q3_byte_share: Optional[float] = None,
) -> Dict[int, int]:
    """Compute sealed per-format slot counts fitting strictly within `ram_budget_gib`.

    Under `V41_EDGE5_Q3_MID35_Q2` (`q3_byte_share=0.21`, ~1.33x edge density):
      - `22.0 GiB` -> `{FMT_Q3_G64: 320, FMT_Q2_G64: 1687}` (`2,007` slots, `21.990 GiB`)
      - `44.0 GiB` -> `{FMT_Q3_G64: 640, FMT_Q2_G64: 3375}` (`4,015` slots, `43.990 GiB`)
    Under `V41_EDGE10_Q3_MID30_Q2` (`10` Q3 edge layers + `30` Q2 mid layers):
      - Automatically scales `q3_byte_share` proportionally (~0.343) for balanced per-layer coverage.
    """
    budget_bytes = int(float(ram_budget_gib) * (1024**3))
    if budget_bytes <= 0:
        raise ValueError(f"ram_budget_gib must be positive, got {ram_budget_gib}")

    fmt_map = layer_fmt_map if layer_fmt_map is not None else {li: default_layer_fmt(li) for li in range(NUM_LAYERS)}
    layers_by_fmt: Dict[int, int] = {}
    for li in range(NUM_LAYERS):
        f = int(fmt_map.get(li, default_layer_fmt(li)))
        layers_by_fmt[f] = layers_by_fmt.get(f, 0) + 1

    # Single-format schemes (ALL_Q2_G64, ALL_Q3_G64, MXFP4_REF)
    if len(layers_by_fmt) == 1:
        only_fmt = next(iter(layers_by_fmt.keys()))
        max_slots = layers_by_fmt[only_fmt] * NUM_EXPERTS
        n_slots = min(max_slots, budget_bytes // int(FMT_BYTES[only_fmt]))
        return {only_fmt: int(n_slots)}

    # Mixed Q3 + Q2 edge-heavy scheme
    if set(layers_by_fmt.keys()) == {FMT_Q3_G64, FMT_Q2_G64}:
        q3_stride = int(FMT_BYTES[FMT_Q3_G64])
        q2_stride = int(FMT_BYTES[FMT_Q2_G64])
        n_q3_l = layers_by_fmt[FMT_Q3_G64]
        n_q2_l = layers_by_fmt[FMT_Q2_G64]
        max_q3 = n_q3_l * NUM_EXPERTS
        max_q2 = n_q2_l * NUM_EXPERTS
        if q3_byte_share is None:
            if n_q3_l == 5:
                eff_share = 0.21
            else:
                w_q3 = float(n_q3_l) * float(q3_stride) * 1.12
                w_q2 = float(n_q2_l) * float(q2_stride)
                eff_share = w_q3 / max(1.0, w_q3 + w_q2)
        else:
            eff_share = float(q3_byte_share)
        q3_bytes_target = int(budget_bytes * eff_share)
        n_q3 = min(max_q3, q3_bytes_target // q3_stride)
        rem_bytes = max(0, budget_bytes - n_q3 * q3_stride)
        n_q2 = min(max_q2, rem_bytes // q2_stride)
        # If Q2 hit its layer ceiling, donate leftover budget back to Q3
        rem_after_q2 = budget_bytes - (n_q3 * q3_stride + n_q2 * q2_stride)
        if n_q3 < max_q3 and rem_after_q2 >= q3_stride:
            extra_q3 = min(max_q3 - n_q3, rem_after_q2 // q3_stride)
            n_q3 += extra_q3
        return {FMT_Q3_G64: int(n_q3), FMT_Q2_G64: int(n_q2)}

    # Generic fallback proportional to layer counts
    out: Dict[int, int] = {}
    used = 0
    fmts_sorted = sorted(layers_by_fmt.keys())
    for i, f in enumerate(fmts_sorted):
        stride = int(FMT_BYTES[f])
        cap = layers_by_fmt[f] * NUM_EXPERTS
        if i + 1 == len(fmts_sorted):
            alloc_b = max(0, budget_bytes - used)
        else:
            alloc_b = int(budget_bytes * (layers_by_fmt[f] / float(NUM_LAYERS)))
        cnt = min(cap, alloc_b // stride)
        out[f] = int(cnt)
        used += cnt * stride
    return out


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Crash-safe atomic file write via sibling `.tmp` + `fsync` + `os.replace`."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_exact(fh: Any, mv: memoryview) -> None:
    """Looping write on an unbuffered FileIO handle to guarantee zero short writes."""
    total = len(mv)
    sent = 0
    while sent < total:
        n = fh.write(mv[sent:])
        if not n:
            raise IOError(f"Short write: {sent} != {total}")
        sent += n


def _as_uint8_tensor(obj: Any, expected_bytes: int) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        t = obj.contiguous().view(torch.uint8).reshape(-1)
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        t = torch.frombuffer(bytearray(obj), dtype=torch.uint8)
    else:
        raise TypeError(f"Unsupported transcoder return type: {type(obj).__name__}")
    if int(t.numel()) != int(expected_bytes):
        raise ValueError(f"Transcoded buffer size mismatch: {int(t.numel())} != {int(expected_bytes)}")
    return t


def _fn_accepts_dst(fn: Callable[..., Any]) -> bool:
    fid = id(fn)
    cached = _TRANSCODE_ARITY_CACHE.get(fid)
    if cached is not None:
        return cached >= 2
    try:
        sig = inspect.signature(fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        arity = len(params)
    except (TypeError, ValueError):
        arity = 1
    _TRANSCODE_ARITY_CACHE[fid] = arity
    return arity >= 2


def transcode_expert_with_engine(
    cpu_engine: Any,
    raw_mxfp4_buf: torch.Tensor,
    target_fmt: int,
    dst_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dispatch MXFP4 -> `{Q2_G64, Q3_G64, MXFP4}` transcoding across V4.1 `native_bridge` interfaces.

    Cleanly supports:
      - `cpu_engine.transcode_mxfp4_to_q2(raw[, dst])` / `transcode_mxfp4_to_q3(raw[, dst])`
      - `cpu_engine.transcode_mxfp4_to_q2_g64(raw[, dst])` / `transcode_mxfp4_to_q3_g64(raw[, dst])`
      - `cpu_engine.transcode_expert(raw, target_fmt)`
      - Direct pass-through for `FMT_MXFP4` when engine exposes `repack` or returns raw buffer.
    """
    fmt = int(target_fmt)
    expected = int(FMT_BYTES[fmt])

    specialized: Optional[Callable[..., Any]] = None
    if fmt == FMT_Q2_G64:
        specialized = getattr(cpu_engine, "transcode_mxfp4_to_q2", None) or getattr(
            cpu_engine, "transcode_mxfp4_to_q2_g64", None
        )
    elif fmt == FMT_Q3_G64:
        specialized = getattr(cpu_engine, "transcode_mxfp4_to_q3", None) or getattr(
            cpu_engine, "transcode_mxfp4_to_q3_g64", None
        )

    if specialized is not None:
        if dst_buf is not None and _fn_accepts_dst(specialized):
            ret = specialized(raw_mxfp4_buf, dst_buf)
            if ret is None:
                return dst_buf
            out = _as_uint8_tensor(ret, expected)
            if out.data_ptr() != dst_buf.data_ptr():
                dst_buf.copy_(out)
                return dst_buf
            return dst_buf
        ret = specialized(raw_mxfp4_buf)
        out = _as_uint8_tensor(ret, expected)
        if dst_buf is not None:
            if out.data_ptr() != dst_buf.data_ptr():
                dst_buf.copy_(out)
            return dst_buf
        return out

    generic = getattr(cpu_engine, "transcode_expert", None)
    if generic is not None:
        if dst_buf is not None:
            try:
                ret = generic(raw_mxfp4_buf, fmt, dst_buf)
            except TypeError:
                ret = generic(raw_mxfp4_buf, fmt)
        else:
            ret = generic(raw_mxfp4_buf, fmt)
        out = _as_uint8_tensor(ret, expected)
        if dst_buf is not None:
            if out.data_ptr() != dst_buf.data_ptr():
                dst_buf.copy_(out)
            return dst_buf
        return out

    if fmt == FMT_MXFP4:
        out = _as_uint8_tensor(raw_mxfp4_buf, expected)
        if dst_buf is not None:
            dst_buf.copy_(out)
            return dst_buf
        return out.clone()

    raise AttributeError(
        f"Native CPU engine {type(cpu_engine).__name__} exposes neither "
        f"transcode_mxfp4_to_q2/q3 nor transcode_expert"
    )


class ZeroTranscodeDiskStore:
    """Thread-safe fixed-stride NVMe store for pre-folded V4.1 runtime expert buffers (`40L x 384E`)."""

    def __init__(
        self,
        cache_dir: Path | str,
        model_dir: Path | str,
        create_if_missing: bool = True,
        scheme_name: str = "V41_EDGE5_Q3_MID35_Q2",
        layer_fmt_map: Optional[Dict[int, int]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.model_dir = Path(model_dir)
        self.model_sha256 = compute_model_sha256(self.model_dir)
        self.scheme_name = str(scheme_name).upper().strip()
        self.manifest_path = self.cache_dir / "manifest.json"
        self.bitmap_path = self.cache_dir / "bitmap.bin"
        self._write_lock = threading.Lock()
        self._reader_lock = threading.Lock()
        self._all_readers: List[Any] = []
        self._tls = threading.local()

        if layer_fmt_map is not None:
            self.layer_fmt: Dict[int, int] = {li: int(layer_fmt_map[li]) for li in range(NUM_LAYERS)}
        else:
            self.layer_fmt = build_v41_fmt_map(self.scheme_name, num_layers=NUM_LAYERS)
        self.layer_stride: Dict[int, int] = {li: int(FMT_BYTES[self.layer_fmt[li]]) for li in range(NUM_LAYERS)}

        if create_if_missing:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bitmap = bytearray(TOTAL_EXPERTS)
        self._load_or_init_metadata(create_if_missing)

    def _build_manifest_dict(self) -> Dict[str, Any]:
        edge_q3 = sorted(li for li, fmt in self.layer_fmt.items() if fmt == FMT_Q3_G64)
        return {
            "version": MANIFEST_VERSION,
            "model_sha256": self.model_sha256,
            "scheme_name": self.scheme_name,
            "hidden_size": D_HIDDEN,
            "moe_intermediate_size": D_INTER,
            "num_layers": NUM_LAYERS,
            "num_experts": NUM_EXPERTS,
            "total_experts": TOTAL_EXPERTS,
            "edge_q3_layers": edge_q3,
            "fmt_bytes": {FMT_NAMES[k]: int(v) for k, v in FMT_BYTES.items()},
            "q3_stride_bytes": int(FMT_BYTES[FMT_Q3_G64]),
            "q2_stride_bytes": int(FMT_BYTES[FMT_Q2_G64]),
            "layer_fmt": {str(li): int(self.layer_fmt[li]) for li in range(NUM_LAYERS)},
            "cached_experts": self.cached_count(),
            "completed_layers": self.completed_layers(),
        }

    def _load_or_init_metadata(self, create_if_missing: bool) -> None:
        if self.manifest_path.is_file() and self.bitmap_path.is_file():
            try:
                meta = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            geom_ok = (
                meta.get("version") == MANIFEST_VERSION
                and meta.get("model_sha256") == self.model_sha256
                and int(meta.get("hidden_size", -1)) == D_HIDDEN
                and int(meta.get("moe_intermediate_size", -1)) == D_INTER
                and int(meta.get("num_layers", -1)) == NUM_LAYERS
                and int(meta.get("num_experts", -1)) == NUM_EXPERTS
            )
            if geom_ok:
                raw_bm = self.bitmap_path.read_bytes()
                if len(raw_bm) == TOTAL_EXPERTS:
                    stored_lfmt = meta.get("layer_fmt")
                    if isinstance(stored_lfmt, dict) and len(stored_lfmt) == NUM_LAYERS:
                        for li in range(NUM_LAYERS):
                            if int(stored_lfmt.get(str(li), -1)) == self.layer_fmt[li]:
                                s = li * NUM_EXPERTS
                                self.bitmap[s : s + NUM_EXPERTS] = raw_bm[s : s + NUM_EXPERTS]
                    else:
                        self.bitmap[:] = raw_bm
                    if create_if_missing and meta.get("scheme_name") != self.scheme_name:
                        self.flush_metadata_atomic()
                    return

        if create_if_missing:
            self.flush_metadata_atomic()

    def layer_file(self, li: int) -> Path:
        return self.cache_dir / f"L{int(li):02d}.qbin"

    def cached_count(self) -> int:
        return self.bitmap.count(1)

    def layer_cached_count(self, li: int) -> int:
        s = int(li) * NUM_EXPERTS
        return self.bitmap[s : s + NUM_EXPERTS].count(1)

    def is_layer_complete(self, li: int) -> bool:
        return self.layer_cached_count(li) == NUM_EXPERTS

    def completed_layers(self) -> List[int]:
        return [li for li in range(NUM_LAYERS) if self.is_layer_complete(li)]

    def is_complete(self) -> bool:
        return self.cached_count() == TOTAL_EXPERTS

    def has_expert(self, li: int, eid: int, target_fmt: int) -> bool:
        li_i, eid_i = int(li), int(eid)
        if not (0 <= li_i < NUM_LAYERS and 0 <= eid_i < NUM_EXPERTS):
            return False
        if int(target_fmt) != self.layer_fmt.get(li_i, -1):
            return False
        return self.bitmap[li_i * NUM_EXPERTS + eid_i] == 1

    def _get_reader(self, li: int) -> Optional[Any]:
        handles: Optional[Dict[int, Any]] = getattr(self._tls, "readers", None)
        if handles is None:
            handles = {}
            self._tls.readers = handles
        fh = handles.get(li)
        if fh is None or fh.closed:
            p = self.layer_file(li)
            if not p.is_file():
                return None
            fh = open(p, "rb", buffering=0)
            handles[li] = fh
            with self._reader_lock:
                self._all_readers.append(fh)
        return fh

    def close_thread_readers(self) -> None:
        handles: Optional[Dict[int, Any]] = getattr(self._tls, "readers", None)
        if handles:
            for fh in list(handles.values()):
                try:
                    fh.close()
                except Exception:
                    pass
            handles.clear()

    def close(self) -> None:
        with self._reader_lock:
            for fh in self._all_readers:
                try:
                    fh.close()
                except Exception:
                    pass
            self._all_readers.clear()
        self.close_thread_readers()

    def read_into(self, li: int, eid: int, dst_buf: torch.Tensor) -> bool:
        li_i, eid_i = int(li), int(eid)
        stride = self.layer_stride[li_i]
        if int(dst_buf.numel()) != stride:
            return False
        fh = self._get_reader(li_i)
        if fh is None:
            return False
        fh.seek(eid_i * stride)
        mv = memoryview(dst_buf.numpy())
        got = 0
        while got < stride:
            n = fh.readinto(mv[got:])
            if not n:
                return False
            got += n
        return True

    def write_expert(self, li: int, eid: int, buf: torch.Tensor, fmt: int, flush_bitmap: bool = True) -> None:
        li_i, eid_i = int(li), int(eid)
        if int(fmt) != self.layer_fmt[li_i]:
            return
        stride = self.layer_stride[li_i]
        if int(buf.numel()) != stride:
            raise ValueError(f"write_expert size mismatch for L{li_i}.E{eid_i}: {int(buf.numel())} != {stride}")
        p = self.layer_file(li_i)
        with self._write_lock:
            mode = "r+b" if p.is_file() else "w+b"
            with open(p, mode, buffering=0) as fw:
                fw.seek(eid_i * stride)
                _write_exact(fw, memoryview(buf.numpy()))
            self.bitmap[li_i * NUM_EXPERTS + eid_i] = 1
            if flush_bitmap:
                if not self.bitmap_path.is_file():
                    _atomic_write_bytes(self.bitmap_path, bytes(self.bitmap))
                else:
                    with open(self.bitmap_path, "r+b", buffering=0) as fb:
                        fb.seek(li_i * NUM_EXPERTS + eid_i)
                        fb.write(b"\x01")

    def clear_layer_bitmap(self, li: int) -> None:
        li_i = int(li)
        with self._write_lock:
            s = li_i * NUM_EXPERTS
            self.bitmap[s : s + NUM_EXPERTS] = bytes(NUM_EXPERTS)

    def flush_bitmap(self) -> None:
        """Atomically persist `bitmap.bin` (`15,360 B`)."""
        with self._write_lock:
            _atomic_write_bytes(self.bitmap_path, bytes(self.bitmap))

    def flush_manifest(self) -> None:
        """Atomically persist `manifest.json` (version 2)."""
        with self._write_lock:
            payload = (json.dumps(self._build_manifest_dict(), indent=2) + "\n").encode("utf-8")
            _atomic_write_bytes(self.manifest_path, payload)

    def flush_metadata_atomic(self) -> None:
        """Atomically persist both `bitmap.bin` (`15,360 B`) and `manifest.json` (version 2)."""
        with self._write_lock:
            _atomic_write_bytes(self.bitmap_path, bytes(self.bitmap))
            payload = (json.dumps(self._build_manifest_dict(), indent=2) + "\n").encode("utf-8")
            _atomic_write_bytes(self.manifest_path, payload)


class ZeroBloatSlabAllocator:
    """Zero-bloat, 4096-byte page-aligned OS slab allocator (`VirtualAlloc` on Windows).

    Both V4.1 `Q3_G64` (`15,482,880 B = 3780 x 4KB`) and `Q2_G64` (`11,059,200 B = 2700 x 4KB`)
    are exact 4 KB multiples, so every slot sliced from a `VirtualAlloc` slab is automatically
    4096-byte aligned for AVX-512 SIMD & direct NVMe DMA with 0.00 GiB runtime drift.
    """

    def __init__(self, chunk_slots: int = 32, max_slab_slots: int = 512) -> None:
        self.chunk_slots = max(8, int(chunk_slots))
        self.max_slab_slots = max(16, int(max_slab_slots))
        self._lock = threading.Lock()
        self._free_slots: Dict[int, List[torch.Tensor]] = {}
        self._slabs: List[Tuple[int, Any, torch.Tensor]] = []
        self._allocated_by_fmt: Dict[int, int] = {}
        self.sealed: bool = False
        self.total_alloc_bytes: int = 0
        self.n_grow_calls: int = 0
        self._is_win = os.name == "nt"
        self._k32 = None
        if self._is_win:
            k32 = ctypes.windll.kernel32
            k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
            k32.VirtualAlloc.restype = ctypes.c_void_p
            k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
            k32.VirtualFree.restype = ctypes.c_int
            self._k32 = k32

    def _grow_locked(self, target_fmt: int, n_slots: int) -> None:
        fmt = int(target_fmt)
        stride = int(FMT_BYTES[fmt])
        rem = int(n_slots)
        pool = self._free_slots.setdefault(fmt, [])
        while rem > 0:
            take = min(rem, self.max_slab_slots)
            total_bytes = take * stride
            if self._is_win and self._k32 is not None:
                ptr = self._k32.VirtualAlloc(None, total_bytes, 0x3000, 0x04)
                if not ptr:
                    raise MemoryError(f"VirtualAlloc failed for {total_bytes / (1024**2):.1f} MiB slab (fmt={fmt})")
                raw_arr = (ctypes.c_uint8 * total_bytes).from_address(ptr)
                base_t = torch.frombuffer(raw_arr, dtype=torch.uint8)
                self._slabs.append((int(ptr), raw_arr, base_t))
            else:
                base_t = torch.empty((total_bytes,), dtype=torch.uint8)
                self._slabs.append((0, None, base_t))
            self.total_alloc_bytes += total_bytes
            self.n_grow_calls += 1
            self._allocated_by_fmt[fmt] = self._allocated_by_fmt.get(fmt, 0) + take
            for i in range(take - 1, -1, -1):
                pool.append(base_t[i * stride : (i + 1) * stride])
            rem -= take

    def preallocate(self, fmt_counts: Dict[int, int], seal: bool = False) -> None:
        with self._lock:
            for fmt, cnt in fmt_counts.items():
                f = int(fmt)
                pool = self._free_slots.setdefault(f, [])
                need = int(cnt) - len(pool)
                if need > 0:
                    self._grow_locked(f, need)
            if seal:
                self.sealed = True

    def alloc_slot(self, target_fmt: int) -> torch.Tensor:
        with self._lock:
            fmt = int(target_fmt)
            pool = self._free_slots.setdefault(fmt, [])
            if not pool:
                if self.sealed:
                    raise RuntimeError(f"ZeroBloatSlabAllocator is sealed; cannot grow fmt={fmt}")
                self._grow_locked(fmt, self.chunk_slots)
            return pool.pop()

    def free_slot_count(self, target_fmt: int) -> int:
        with self._lock:
            return len(self._free_slots.get(int(target_fmt), ()))

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "sealed": self.sealed,
                "slab_gib": round(self.total_alloc_bytes / (1024**3), 3),
                "total_alloc_bytes": self.total_alloc_bytes,
                "n_slabs": len(self._slabs),
                "allocated_slots": {FMT_NAMES[k]: v for k, v in sorted(self._allocated_by_fmt.items())},
                "free_slots": {FMT_NAMES[k]: len(v) for k, v in sorted(self._free_slots.items())},
            }

    def release_all(self) -> None:
        with self._lock:
            self._free_slots.clear()
            self._allocated_by_fmt.clear()
            slabs = self._slabs
            self._slabs = []
            self.sealed = False
            self.total_alloc_bytes = 0
            self.n_grow_calls = 0
        ptrs = [p for (p, _, _) in slabs if p]
        slabs.clear()
        gc.collect()
        if self._is_win and self._k32 is not None:
            for ptr in ptrs:
                try:
                    self._k32.VirtualFree(ctypes.c_void_p(ptr), 0, 0x8000)
                except Exception:
                    pass


class DiskBackedSlabCache(CausalQuantV14ExpertCache):
    """Sealed per-format OS-slab expert cache backed by zero-transcode V4.1 NVMe store & `native_bridge`.

    Zero hash layers (`40` MoE layers x `384` routed experts). Cleanly wired to `native_bridge`:
      - Registers/evicts 4 KB-aligned slab pointers via `cpu_engine.register_expert / evict_expert`
      - Promotes async lookahead staging hits directly into sealed RAM LRU with zero disk I/O
      - Supports edge-heavy `22.0 GiB` (`320 Q3 + 1,687 Q2`) & `44.0 GiB` (`640 Q3 + 3,375 Q2`) sealed slabs
    """

    def __init__(
        self,
        shard_index: DualDriveShardIndex,
        cpu_engine: Any,
        disk_store: Optional[ZeroTranscodeDiskStore] = None,
        max_experts: int = 2007,
        num_io_workers: int = 8,
        lazy_persist: bool = True,
        scheme_name: Optional[str] = None,
    ) -> None:
        eff_scheme = (
            str(scheme_name).upper().strip()
            if scheme_name
            else (disk_store.scheme_name if disk_store is not None else "MXFP4_RAW")
        )
        super().__init__(
            shard_index=shard_index,
            cpu_engine=cpu_engine,
            max_experts=max_experts,
            num_io_workers=num_io_workers,
            scheme_name=eff_scheme,
        )
        self.disk_store: Optional[ZeroTranscodeDiskStore] = disk_store
        if disk_store is not None and eff_scheme == disk_store.scheme_name:
            self.layer_fmt_map = dict(disk_store.layer_fmt)
        else:
            self.layer_fmt_map = build_v41_fmt_map(eff_scheme, num_layers=NUM_LAYERS)
        self.lazy_persist = bool(lazy_persist and disk_store is not None)
        self._slab_alloc = ZeroBloatSlabAllocator(chunk_slots=32)
        self._recycle_pools: Dict[int, List[torch.Tensor]] = {
            FMT_Q2_G64: [],
            FMT_Q3_G64: [],
            FMT_MXFP4: [],
            FMT_MXFP4_RAW: [],
        }
        self.fmt_max_slots: Dict[int, int] = {}
        self._fmt_resident: Dict[int, int] = {FMT_Q2_G64: 0, FMT_Q3_G64: 0, FMT_MXFP4: 0, FMT_MXFP4_RAW: 0}
        # Global Flexible LRU default (use_shielded_ghost_lru=False avoids 72%-floor thrashing)
        self.use_shielded_ghost_lru: bool = False
        self.layer_quotas: Dict[int, int] = {}
        self._layer_resident: List[int] = [0] * NUM_LAYERS
        self.promoted_corridor_keys: OrderedDict[Tuple[int, int], int] = OrderedDict()
        self._probation_lru: OrderedDict[Tuple[int, int], None] = OrderedDict()
        self._corridor_lru: OrderedDict[Tuple[int, int], None] = OrderedDict()
        self._ghost_history: OrderedDict[Tuple[int, int], int] = OrderedDict()
        self._newly_inserted_this_tok: Set[Tuple[int, int]] = set()
        self.layer_min_floors: Dict[int, int] = {}
        self.stat_disk_hits: int = 0
        self.stat_lookahead_promotions: int = 0
        self.stat_ilq_promotions: int = 0
        self.stat_live_transcodes: int = 0
        self.stat_ghost_hits: int = 0
        self.stat_corridor_promotions: int = 0
        self.stat_two_strike_promotions: int = 0
        self.stat_quota_evictions: int = 0
        self._periph_max_slots: int = 0
        self._periph_slab: Optional[torch.Tensor] = None
        self._periph_free: List[torch.Tensor] = []
        self._periph_lru: OrderedDict[Tuple[int, int], torch.Tensor] = OrderedDict()
        self.stat_periph_compactions: int = 0
        self.stat_periph_ema_compactions: int = 0
        self.stat_periph_evictions: int = 0
        self._ilq_owned_bufs: Dict[int, Tuple[torch.Tensor, int]] = {}
        self._pending_exact_t_keys: List[Tuple[int, int]] = []
        self._io_tls = threading.local()
        self._is_win_io = os.name == "nt"
        self._k32_io = ctypes.windll.kernel32 if self._is_win_io else None

    def reset_stats(self) -> None:
        super().reset_stats()
        self.stat_disk_hits = 0
        self.stat_lookahead_promotions = 0
        self.stat_periph_compactions = 0
        self.stat_periph_ema_compactions = 0
        self.stat_periph_evictions = 0
        self.stat_ilq_promotions = 0
        self.stat_live_transcodes = 0
        self.stat_ghost_hits = 0
        self.stat_corridor_promotions = 0
        self.stat_two_strike_promotions = 0
        self.stat_quota_evictions = 0

    def set_layer_quotas(self, quotas: Optional[Dict[int, int]]) -> None:
        """Install non-uniform per-layer slot quotas & 72% minimum reservation floors."""
        if not quotas:
            self.layer_quotas = {}
            self.layer_min_floors = {}
            return
        self.layer_quotas = {int(li): max(1, min(NUM_EXPERTS, int(q))) for li, q in quotas.items() if 0 <= int(li) < NUM_LAYERS}
        # Minimum floor reservation (~72% of target quota) protects wide shallow/late/spine layers
        # while keeping ~28% of RAM elastically shared across layers by true LRU recency!
        self.layer_min_floors = {li: max(4, int(round(q * 0.72))) for li, q in self.layer_quotas.items()}

    def reset_session_promotions(self) -> None:
        """Clear per-session Two-Strike promoted corridor pins on conversation reset."""
        self.promoted_corridor_keys.clear()

    def promote_two_strike_key(self, li: int, eid: int) -> bool:
        """Promote & pin a 2nd-strike corner-breakout expert into the active session corridor.

        Respects a per-layer cap (`<= 50%` of that layer's quota) so promoted corridor entries
        never starve shielded universal hubs or transient slots.
        """
        key = (int(li), int(eid))
        if not (0 <= key[0] < NUM_LAYERS and 0 <= key[1] < NUM_EXPERTS):
            return False
        if key in self.protected_keys:
            return False
        if key in self.promoted_corridor_keys:
            self.promoted_corridor_keys.move_to_end(key)
            if key in self.cache:
                self._touch_key(key)
            return False
        layer_q = self.layer_quotas.get(key[0], max(8, self.max_experts // NUM_LAYERS))
        max_prom_l = max(2, min(16, int(layer_q * 0.25)))
        layer_prom = [k for k in self.promoted_corridor_keys.keys() if k[0] == key[0]]
        while len(layer_prom) >= max_prom_l:
            old_k = layer_prom.pop(0)
            self.promoted_corridor_keys.pop(old_k, None)
        self.promoted_corridor_keys[key] = 1
        self.stat_two_strike_promotions += 1
        if key in self.cache:
            self._probation_lru.pop(key, None)
            self._corridor_lru[key] = None
            self._corridor_lru.move_to_end(key)
        return True

    def convert_resident_mxfp4_format(
        self, target_fmt: int, layers: Optional[Set[int]] = None
    ) -> Dict[str, Any]:
        """In-place 0%-quant conversion of resident MXFP4 slabs between `FMT_MXFP4_RAW` and `FMT_MXFP4_EXACT_T`.

        When `layers` is provided, converts ONLY those layers to `target_fmt` (and converts other
        layers back to `FMT_MXFP4_RAW` if needed) so non-sparse spine layers incur 0.00 ms repack overhead.
        Allocates 0.00 GiB extra persistent RAM and keeps all OS slabs sealed.
        """
        t0 = time.perf_counter()
        tgt = int(target_fmt)
        if tgt not in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T):
            raise ValueError(f"Unsupported MXFP4 target_fmt={tgt}")
        self.reclaim_ilq_free_slots()
        self._pending_exact_t_keys.clear()
        to_et_keys: List[Tuple[int, int]] = []
        to_et_ptrs: List[int] = []
        to_raw_keys: List[Tuple[int, int]] = []
        to_raw_ptrs: List[int] = []
        for k, (buf, cf) in self.cache.items():
            if int(cf) not in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T):
                continue
            want_f = tgt if (layers is None or k[0] in layers) else FMT_MXFP4_RAW
            if int(cf) != want_f:
                if want_f == FMT_MXFP4_EXACT_T:
                    to_et_keys.append(k)
                    to_et_ptrs.append(int(buf.data_ptr()))
                else:
                    to_raw_keys.append(k)
                    to_raw_ptrs.append(int(buf.data_ptr()))
        if self.cpu_engine is not None and hasattr(self.cpu_engine, "repack_mxfp4_exact_t_batch_mt"):
            if to_et_ptrs:
                self.cpu_engine.repack_mxfp4_exact_t_batch_mt(to_et_ptrs, to_exact_t=True)
                for k in to_et_keys:
                    buf, _ = self.cache[k]
                    self.cache[k] = (buf, FMT_MXFP4_EXACT_T)
                    self.cpu_engine.register_expert(k[0], k[1], int(buf.data_ptr()), FMT_MXFP4_EXACT_T)
            if to_raw_ptrs:
                self.cpu_engine.repack_mxfp4_exact_t_batch_mt(to_raw_ptrs, to_exact_t=False)
                for k in to_raw_keys:
                    buf, _ = self.cache[k]
                    self.cache[k] = (buf, FMT_MXFP4_RAW)
                    self.cpu_engine.register_expert(k[0], k[1], int(buf.data_ptr()), FMT_MXFP4_RAW)
        for li in range(NUM_LAYERS):
            if int(self.layer_fmt_map.get(li, tgt)) in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T):
                self.layer_fmt_map[li] = tgt if (layers is None or li in layers) else FMT_MXFP4_RAW
        return {
            "converted": len(to_et_keys) + len(to_raw_keys),
            "target_fmt": FMT_NAMES.get(tgt, str(tgt)),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def convert_single_resident_mxfp4(self, key: Tuple[int, int], target_fmt: int) -> bool:
        """Convert one resident MXFP4 expert in-place between `FMT_MXFP4_RAW` and `FMT_MXFP4_EXACT_T`."""
        tgt = int(target_fmt)
        item = self.cache.get(key)
        if item is None:
            return False
        buf, cf = item
        if int(cf) == tgt or int(cf) not in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T):
            return False
        if self.cpu_engine is None or not hasattr(self.cpu_engine, "repack_mxfp4_exact_t_batch_mt"):
            return False
        ptr = int(buf.data_ptr())
        self.cpu_engine.repack_mxfp4_exact_t_batch_mt([ptr], to_exact_t=(tgt == FMT_MXFP4_EXACT_T))
        self.cache[key] = (buf, tgt)
        self.cpu_engine.register_expert(key[0], key[1], ptr, tgt)
        return True

    def flush_pending_exact_t_conversions(self) -> int:
        """Batch-repack newly ILQ-loaded `FMT_MXFP4_RAW` experts into `FMT_MXFP4_EXACT_T` in one MT call.

        Preserves 100% `FMT_MXFP4_EXACT_T` uniformity across all resident slabs in Fast Mode so every
        layer hits the load-balanced 72*U SwiGLU double-skip kernel instead of falling back to mixed RAW.
        """
        if not self._pending_exact_t_keys:
            return 0
        pending = self._pending_exact_t_keys
        self._pending_exact_t_keys = []
        if self.cpu_engine is None or not hasattr(self.cpu_engine, "repack_mxfp4_exact_t_batch_mt"):
            return 0
        seen: Set[Tuple[int, int]] = set()
        keys_to_conv: List[Tuple[int, int]] = []
        ptrs: List[int] = []
        for k in pending:
            if k in seen:
                continue
            seen.add(k)
            if int(self.layer_fmt_map.get(k[0], FMT_MXFP4_RAW)) != FMT_MXFP4_EXACT_T:
                continue
            item = self.cache.get(k)
            if item is None:
                continue
            buf, cf = item
            if int(cf) == FMT_MXFP4_RAW:
                keys_to_conv.append(k)
                ptrs.append(int(buf.data_ptr()))
        if not ptrs:
            return 0
        self.cpu_engine.repack_mxfp4_exact_t_batch_mt(ptrs, to_exact_t=True)
        for k in keys_to_conv:
            buf, _ = self.cache[k]
            self.cache[k] = (buf, FMT_MXFP4_EXACT_T)
            self.cpu_engine.register_expert(k[0], k[1], int(buf.data_ptr()), FMT_MXFP4_EXACT_T)
        return len(keys_to_conv)

    def _touch_key(self, key: Tuple[int, int]) -> None:
        """Record a RAM cache hit (Global Flexible LRU or optional SLRU corridor promotion)."""
        if key not in self.cache:
            return
        self.cache.move_to_end(key)
        if not self.use_shielded_ghost_lru:
            return
        if key in self._probation_lru:
            self._probation_lru.pop(key, None)
            self._corridor_lru[key] = None
            self._corridor_lru.move_to_end(key)
            self.stat_corridor_promotions += 1
        else:
            self._corridor_lru[key] = None
            self._corridor_lru.move_to_end(key)

    def touch_routed_keys(self, routing: Sequence[Sequence[Any]]) -> None:
        """Fast (~0.03 ms/tok) post-S=1 LRU recency update across all 40 layers."""
        if not routing:
            self._newly_inserted_this_tok.clear()
            return
        cache = self.cache
        plru = self._periph_lru
        if not self.use_shielded_ghost_lru:
            for row in routing:
                if len(row) >= 2:
                    k = (int(row[0]), int(row[1]))
                    if k in cache:
                        cache.move_to_end(k)
                    elif plru and k in plru:
                        plru.move_to_end(k)
            self._newly_inserted_this_tok.clear()
            return
        fresh = self._newly_inserted_this_tok
        for row in routing:
            if len(row) >= 2:
                k = (int(row[0]), int(row[1]))
                if k in cache:
                    if k in fresh:
                        # Newly loaded on THIS token: keep at MRU of probation without premature promotion!
                        cache.move_to_end(k)
                        if k in self._probation_lru:
                            self._probation_lru.move_to_end(k)
                    else:
                        self._touch_key(k)
                elif plru and k in plru:
                    plru.move_to_end(k)
        fresh.clear()

    def _record_ghost(self, key: Tuple[int, int]) -> None:
        self._ghost_history[key] = 1
        self._ghost_history.move_to_end(key)
        max_ghost = max(2048, 2 * int(self.max_experts))
        while len(self._ghost_history) > max_ghost:
            self._ghost_history.popitem(last=False)

    def _set_io_thread_priority(self, below_normal: bool) -> None:
        """Keep concurrent ILQ NVMe readers at BELOW_NORMAL so they run on parked headroom CPUs
        without EVER preempting PersistentV10Pool compute threads (tid=0 NORMAL, workers ABOVE_NORMAL)."""
        if (not self._is_win_io) or self._k32_io is None:
            return
        if threading.current_thread() is threading.main_thread():
            return
        target = -1 if below_normal else 0  # THREAD_PRIORITY_BELOW_NORMAL / THREAD_PRIORITY_NORMAL
        if getattr(self._io_tls, "prio", 0) == target:
            return
        try:
            h_cur = self._k32_io.GetCurrentThread()
            self._k32_io.SetThreadPriority(h_cur, target)
            self._io_tls.prio = target
        except Exception:
            pass

    def commit_ilq_promoted_slots(self) -> int:
        """Zero-copy commit of C++ Intra-Layer Queue loaded Main RAM slab buffers into Python LRU dict."""
        ce = self.cpu_engine
        if ce is None or not hasattr(ce, "drain_ilq_promoted"):
            return 0
        promoted_items = ce.drain_ilq_promoted()
        if not promoted_items:
            return 0
        committed = 0
        for li, eid, fmt, ptr in promoted_items:
            key = (int(li), int(eid))
            if int(ptr) == 0:
                if key in self.cache:
                    self._touch_key(key)
                continue
            owned = self._ilq_owned_bufs.pop(int(ptr), None)
            if owned is None:
                continue
            buf, buf_fmt = owned
            pool_key = _slab_pool_key(buf_fmt)
            if key in self.cache:
                old_buf, old_fmt = self.cache[key]
                self._touch_key(key)
                ce.register_expert(key[0], key[1], int(old_buf.data_ptr()), int(old_fmt))
                self._recycle_pools.setdefault(pool_key, []).append(buf)
                continue
            if self._periph_lru and key in self._periph_lru:
                old_kb = self._periph_lru.pop(key)
                if hasattr(ce, "evict_periphery"):
                    ce.evict_periphery(key[0], key[1])
                self._periph_free.append(old_kb)
            self.cache[key] = (buf, int(fmt))
            if int(fmt) == FMT_MXFP4_RAW and int(self.layer_fmt_map.get(key[0], FMT_MXFP4_RAW)) == FMT_MXFP4_EXACT_T:
                self._pending_exact_t_keys.append(key)
            self._fmt_resident[pool_key] = self._fmt_resident.get(pool_key, 0) + 1
            if 0 <= key[0] < NUM_LAYERS:
                self._layer_resident[key[0]] += 1
            if self.use_shielded_ghost_lru:
                is_ghost = (self._ghost_history.pop(key, 0) != 0)
                if is_ghost:
                    self.stat_ghost_hits += 1
                if is_ghost or (key in self.protected_keys) or (key in self.promoted_corridor_keys):
                    self._probation_lru.pop(key, None)
                    self._corridor_lru[key] = None
                    self._corridor_lru.move_to_end(key)
                else:
                    self._corridor_lru.pop(key, None)
                    self._probation_lru[key] = None
                    self._probation_lru.move_to_end(key)
                    self._newly_inserted_this_tok.add(key)
            self.stat_disk_hits += 1
            self.stat_ilq_promotions += 1
            committed += 1
        return committed

    def reclaim_ilq_free_slots(self) -> int:
        """Reclaim all unused zero-copy slab slots loaned to C++ Intra-Layer Queue back into `_recycle_pools`."""
        self.commit_ilq_promoted_slots()
        ce = self.cpu_engine
        reclaimed = 0
        if ce is not None and hasattr(ce, "reclaim_ilq_free_slots"):
            items = ce.reclaim_ilq_free_slots()
            for _, ptr in items:
                owned = self._ilq_owned_bufs.pop(int(ptr), None)
                if owned is not None:
                    buf, buf_fmt = owned
                    self._recycle_pools.setdefault(_slab_pool_key(buf_fmt), []).append(buf)
                    reclaimed += 1
        if self._ilq_owned_bufs:
            for _, (buf, buf_fmt) in list(self._ilq_owned_bufs.items()):
                self._recycle_pools.setdefault(_slab_pool_key(buf_fmt), []).append(buf)
                reclaimed += 1
            self._ilq_owned_bufs.clear()
        return reclaimed

    def replenish_ilq_free_slots(self, target_fmts: Sequence[int], target_count: int = 12) -> int:
        """Keep up to `target_count` sealed OS slab slots pre-handed to C++ ILQ for zero-memcpy promotion."""
        ce = self.cpu_engine
        if ce is None or not hasattr(ce, "is_lookahead_initialized"):
            return 0
        if (not ce.is_lookahead_initialized()) or (not ce.get_intra_layer_queue()):
            return 0
        pushed = 0
        for fmt_in in sorted({_slab_pool_key(int(f)) for f in target_fmts}):
            cap = int(self.fmt_max_slots.get(fmt_in, self.max_experts))
            want = min(int(target_count), max(0, cap // 16))
            if want <= 0:
                continue
            cur = int(ce.ilq_free_slot_count(fmt_in))
            need = want - cur
            for _ in range(max(0, need)):
                try:
                    buf = self._acquire_buffer(fmt_in, pending_inserts=0)
                except Exception:
                    break
                ptr = int(buf.data_ptr())
                if ce.ilq_push_free_slot(fmt_in, ptr):
                    self._ilq_owned_bufs[ptr] = (buf, fmt_in)
                    pushed += 1
                else:
                    self._recycle_pools.setdefault(fmt_in, []).append(buf)
                    break
        return pushed

    def acquire_staging_buffers(
        self,
        layer_idx: int,
        miss_eids: Sequence[int],
        pinned_keys: Set[Tuple[int, int]],
    ) -> Tuple[int, List[torch.Tensor]]:
        """Acquire sealed OS slab buffers for async S=2..8 Queue 2 SSD reads BEFORE CPU compute starts.

        Guarantees zero eviction of any key in `pinned_keys` (all Queue 1 RAM experts stay untouched).
        """
        li = int(layer_idx)
        target_fmt = int(self.layer_fmt_map.get(li, default_layer_fmt(li)))
        for k in pinned_keys:
            if k in self.cache:
                self._touch_key(k)
        bufs: List[torch.Tensor] = []
        n_miss = len(miss_eids)
        for i in range(n_miss):
            bufs.append(self._acquire_buffer(target_fmt, pending_inserts=i, pinned_keys=pinned_keys))
        return target_fmt, bufs

    def release_staging_buffers(self, target_fmt: int, bufs: Sequence[torch.Tensor]) -> None:
        pool = self._recycle_pools.setdefault(_slab_pool_key(target_fmt), [])
        for buf in bufs:
            pool.append(buf)

    def commit_staged_experts(
        self,
        layer_idx: int,
        fetched: Sequence[Tuple[int, int, torch.Tensor, int, bool]],
        pinned_keys: Set[Tuple[int, int]],
        n_requests: int = 0,
    ) -> None:
        """Zero-copy commit of async-loaded S=2..8 Queue 2 experts into sealed Main RAM LRU."""
        self.stat_requests += int(n_requests)
        n_miss = len(fetched)
        self.stat_misses += n_miss
        self.stat_moe_misses += n_miss
        for f_li, eid, buf, fmt, is_hit in fetched:
            if is_hit:
                self.stat_disk_hits += 1
            else:
                self.stat_live_transcodes += 1
            key = (int(f_li), int(eid))
            if key in self.cache:
                old_buf, old_fmt = self.cache[key]
                self._touch_key(key)
                self.cpu_engine.register_expert(key[0], key[1], int(old_buf.data_ptr()), int(old_fmt))
                self._recycle_pools.setdefault(_slab_pool_key(fmt), []).append(buf)
                continue
            self._evict_if_needed(pinned_keys=pinned_keys, target_fmt=fmt)
            self._put_cache_key(key, buf, fmt)

    def init_periphery_k256(self, max_slots: int) -> None:
        """Allocate a single sealed contiguous `FMT_Q3_K256` periphery pool (9 slots == 1 full Q3_G64)."""
        self.clear_periphery_k256(free_ema=False)
        n = max(0, int(max_slots))
        if n <= 0:
            return
        stride = int(FMT_BYTES[FMT_Q3_K256])
        slab = torch.empty((n, stride), dtype=torch.uint8)
        self._periph_slab = slab
        self._periph_max_slots = n
        self._periph_free = [slab[i] for i in range(n - 1, -1, -1)]
        self._periph_lru.clear()

    def clear_periphery_k256(self, free_ema: bool = False) -> None:
        if self.cpu_engine is not None and hasattr(self.cpu_engine, "clear_periphery"):
            try:
                self.cpu_engine.clear_periphery(free_ema=bool(free_ema))
            except Exception:
                pass
        self._periph_lru.clear()
        self._periph_free.clear()
        self._periph_slab = None
        self._periph_max_slots = 0

    def _demote_to_periphery_k256(self, key: Tuple[int, int], src_q3: torch.Tensor) -> None:
        """Compact an evicted full `Q3_G64` expert into a Top-256 `K256` periphery slot (~0.08 ms, 0 SSD)."""
        if self._periph_max_slots <= 0 or self.cpu_engine is None:
            return
        if not hasattr(self.cpu_engine, "compact_q3_to_k256"):
            return
        li, eid = int(key[0]), int(key[1])
        if key in self._periph_lru:
            kbuf = self._periph_lru.pop(key)
        elif self._periph_free:
            kbuf = self._periph_free.pop()
        elif self._periph_lru:
            old_k, kbuf = self._periph_lru.popitem(last=False)
            self.cpu_engine.evict_periphery(old_k[0], old_k[1])
            self.stat_periph_evictions += 1
        else:
            return
        rc = self.cpu_engine.compact_q3_to_k256(li, eid, src_q3, kbuf)
        if rc >= 0:
            self._periph_lru[key] = kbuf
            self.cpu_engine.register_periphery(li, eid, int(kbuf.data_ptr()))
            self.stat_periph_compactions += 1
            if rc == 1:
                self.stat_periph_ema_compactions += 1
        else:
            self._periph_free.append(kbuf)

    def clear_ram_cache(self) -> None:
        self.reclaim_ilq_free_slots()
        self.clear_periphery_k256(free_ema=False)
        super().clear_ram_cache()
        for pool in self._recycle_pools.values():
            pool.clear()
        self.fmt_max_slots.clear()
        self._fmt_resident = {FMT_Q2_G64: 0, FMT_Q3_G64: 0, FMT_MXFP4: 0, FMT_MXFP4_RAW: 0}
        self._layer_resident = [0] * NUM_LAYERS
        self.promoted_corridor_keys.clear()
        self._probation_lru.clear()
        self._corridor_lru.clear()
        self._ghost_history.clear()
        self._newly_inserted_this_tok.clear()
        self._pending_exact_t_keys.clear()
        gc.collect()
        self._slab_alloc.release_all()

    def attach_lookahead_to_engine(
        self,
        n_q2_slots: int = 32,
        n_q3_slots: int = 8,
        n_io_threads: int = 2,
    ) -> int:
        """Wire this `ZeroTranscodeDiskStore` into `native_bridge`'s C++ async lookahead NVMe store."""
        if self.cpu_engine is None or self.disk_store is None or not hasattr(self.cpu_engine, "init_lookahead_store"):
            return 0
        return int(
            self.cpu_engine.init_lookahead_store(
                cache_dir=self.disk_store.cache_dir,
                layer_fmt=self.disk_store.layer_fmt,
                layer_stride=self.disk_store.layer_stride,
                bitmap=self.disk_store.bitmap,
                n_q2_slots=int(n_q2_slots),
                n_q3_slots=int(n_q3_slots),
                n_io_threads=int(n_io_threads),
            )
        )

    def attach_lookahead_mxfp4_raw_to_engine(
        self,
        n_raw_slots: int = 32,
        n_io_threads: int = 4,
    ) -> int:
        """Wire read-only official `.safetensors` shards directly into C++ async raw-MXFP4 lookahead store."""
        if self.cpu_engine is None or not hasattr(self.cpu_engine, "init_lookahead_mxfp4_raw"):
            return 0
        return int(
            self.cpu_engine.init_lookahead_mxfp4_raw(
                shard_index=self.idx,
                n_raw_slots=int(n_raw_slots),
                n_io_threads=int(n_io_threads),
            )
        )

    def attach_lookahead_q2q3_hybrid_to_engine(
        self,
        n_q2_slots: int = 32,
        n_q3_slots: int = 12,
        n_io_threads: int = 4,
    ) -> int:
        """Wire unified Q2_G64/Q3_G64 C++ Lookahead + ILQ (matching `.qbin` + zero-disk direct-safetensors)."""
        if self.cpu_engine is None or not hasattr(self.cpu_engine, "init_lookahead_q2q3_hybrid"):
            return 0
        layer_fmt = {li: int(self.layer_fmt_map.get(li, default_layer_fmt(li))) for li in range(NUM_LAYERS)}
        layer_stride = {li: int(FMT_BYTES[layer_fmt[li]]) for li in range(NUM_LAYERS)}
        qbin_bm: Optional[bytearray] = None
        c_dir: Optional[Path] = None
        if self.disk_store is not None:
            bm = bytearray(TOTAL_EXPERTS)
            matched_any = False
            for li in range(NUM_LAYERS):
                if int(self.disk_store.layer_fmt.get(li, -1)) == layer_fmt[li]:
                    s = li * NUM_EXPERTS
                    sl = self.disk_store.bitmap[s : s + NUM_EXPERTS]
                    if sl.count(1) > 0:
                        bm[s : s + NUM_EXPERTS] = sl
                        matched_any = True
            if matched_any:
                qbin_bm = bm
                c_dir = self.disk_store.cache_dir
        return int(
            self.cpu_engine.init_lookahead_q2q3_hybrid(
                layer_fmt=layer_fmt,
                layer_stride=layer_stride,
                shard_index=self.idx,
                cache_dir=c_dir,
                qbin_bitmap=qbin_bm,
                n_q2_slots=int(n_q2_slots),
                n_q3_slots=int(n_q3_slots),
                n_io_threads=int(n_io_threads),
            )
        )

    def _pop_cache_key(self, key: Tuple[int, int], record_ghost: bool = True) -> Tuple[torch.Tensor, int]:
        self.cpu_engine.evict_expert(key[0], key[1])
        vbuf, vfmt = self.cache.pop(key)
        if record_ghost and int(vfmt) == FMT_Q3_G64 and self._periph_max_slots > 0:
            self._demote_to_periphery_k256(key, vbuf)
        pk = _slab_pool_key(vfmt)
        self._fmt_resident[pk] = max(0, self._fmt_resident.get(pk, 0) - 1)
        if 0 <= key[0] < NUM_LAYERS:
            self._layer_resident[key[0]] = max(0, self._layer_resident[key[0]] - 1)
        self._probation_lru.pop(key, None)
        self._corridor_lru.pop(key, None)
        if record_ghost and self.use_shielded_ghost_lru:
            self._record_ghost(key)
        return vbuf, vfmt

    def _put_cache_key(
        self, key: Tuple[int, int], buf: torch.Tensor, fmt: int, force_corridor: bool = False
    ) -> None:
        if self._periph_lru and key in self._periph_lru:
            old_kb = self._periph_lru.pop(key)
            if self.cpu_engine is not None and hasattr(self.cpu_engine, "evict_periphery"):
                self.cpu_engine.evict_periphery(key[0], key[1])
            self._periph_free.append(old_kb)
        pk = _slab_pool_key(fmt)
        if key in self.cache:
            _, old_fmt = self.cache[key]
            old_pk = _slab_pool_key(old_fmt)
            self._fmt_resident[old_pk] = max(0, self._fmt_resident.get(old_pk, 0) - 1)
        else:
            if 0 <= key[0] < NUM_LAYERS:
                self._layer_resident[key[0]] += 1
        self.cache[key] = (buf, int(fmt))
        self.cache.move_to_end(key)
        self._fmt_resident[pk] = self._fmt_resident.get(pk, 0) + 1
        if self.use_shielded_ghost_lru:
            is_ghost = (self._ghost_history.pop(key, 0) != 0)
            if is_ghost:
                self.stat_ghost_hits += 1
            if force_corridor or is_ghost or (key in self.protected_keys) or (key in self.promoted_corridor_keys):
                self._probation_lru.pop(key, None)
                self._corridor_lru[key] = None
                self._corridor_lru.move_to_end(key)
            else:
                self._corridor_lru.pop(key, None)
                self._probation_lru[key] = None
                self._probation_lru.move_to_end(key)
                self._newly_inserted_this_tok.add(key)
        self.cpu_engine.register_expert(key[0], key[1], int(buf.data_ptr()), int(fmt))

    def _evict_one_of_fmt(
        self, target_fmt: int, pinned_keys: Optional[Set[Tuple[int, int]]] = None
    ) -> Optional[torch.Tensor]:
        pool_key = _slab_pool_key(target_fmt)
        pinned = pinned_keys
        victim = None

        if self.use_shielded_ghost_lru:
            prot = self.protected_keys
            prom = self.promoted_corridor_keys
            floors = self.layer_min_floors
            lres = self._layer_resident
            pool_cap = int(self.fmt_max_slots.get(pool_key, self.max_experts))
            corridor_cap = max(NUM_LAYERS * 6, int(pool_cap * 0.65))

            def _pick_from_seg(seg: OrderedDict) -> Optional[Tuple[int, int]]:
                fb = None
                shielded_any = False
                for k in seg.keys():
                    item = self.cache.get(k)
                    if item is None or _slab_pool_key(item[1]) != pool_key:
                        continue
                    if (pinned is not None and k in pinned) or (k in prot) or (k in prom):
                        continue
                    if floors and lres[k[0]] <= floors.get(k[0], 0):
                        # Shield layer at/below its non-uniform minimum floor; record fallback only
                        shielded_any = True
                        if fb is None:
                            fb = k
                        continue
                    if shielded_any:
                        self.stat_quota_evictions += 1
                    return k
                return fb

            # Maintain strict 65/35 SLRU balance so `_probation_lru` ALWAYS retains >= 35% of RAM
            # for newly-active session experts while 1-shot cold scans evict before warm corridor entries!
            if len(self._corridor_lru) > corridor_cap:
                victim = _pick_from_seg(self._corridor_lru)
                if victim is None:
                    victim = _pick_from_seg(self._probation_lru)
            else:
                victim = _pick_from_seg(self._probation_lru)
                if victim is None:
                    victim = _pick_from_seg(self._corridor_lru)

        # Legacy flat LRU fallback / Tier 5 emergency fallback
        if victim is None:
            for k, (_, vfmt) in self.cache.items():
                if _slab_pool_key(vfmt) == pool_key and (k not in self.protected_keys) and (k not in self.promoted_corridor_keys) and (pinned is None or k not in pinned):
                    victim = k
                    break
        if victim is None:
            for k, (_, vfmt) in self.cache.items():
                if _slab_pool_key(vfmt) == pool_key and (pinned is None or k not in pinned):
                    victim = k
                    break
        if victim is not None:
            vbuf, _ = self._pop_cache_key(victim, record_ghost=True)
            return vbuf
        return None

    def _evict_if_needed(
        self, pinned_keys: Optional[Set[Tuple[int, int]]] = None, target_fmt: Optional[int] = None
    ) -> None:
        if target_fmt is not None:
            pool_key = _slab_pool_key(target_fmt)
            if pool_key in self.fmt_max_slots:
                q_cap = self.fmt_max_slots[pool_key]
                while self._fmt_resident.get(pool_key, 0) >= q_cap:
                    vbuf = self._evict_one_of_fmt(pool_key, pinned_keys=pinned_keys)
                    if vbuf is None:
                        break
                    self._recycle_pools.setdefault(pool_key, []).append(vbuf)
                return
        while len(self.cache) >= self.max_experts and len(self.cache) > 0:
            victim = None
            for k in self.cache.keys():
                if k not in self.protected_keys and k not in self.promoted_corridor_keys and (pinned_keys is None or k not in pinned_keys):
                    victim = k
                    break
            if victim is None:
                for k in self.cache.keys():
                    if pinned_keys is None or k not in pinned_keys:
                        victim = k
                        break
            if victim is None:
                break
            vbuf, vfmt = self._pop_cache_key(victim)
            self._recycle_pools.setdefault(_slab_pool_key(vfmt), []).append(vbuf)

    def _acquire_buffer(
        self,
        target_fmt: int,
        pending_inserts: int = 0,
        pinned_keys: Optional[Set[Tuple[int, int]]] = None,
    ) -> torch.Tensor:
        pool_key = _slab_pool_key(target_fmt)
        pool = self._recycle_pools.get(pool_key)
        if pool:
            return pool.pop()
        if pool_key in self.fmt_max_slots:
            if self._slab_alloc.free_slot_count(pool_key) > 0:
                return self._slab_alloc.alloc_slot(pool_key)
            if not self._slab_alloc.sealed:
                owned_fmt = sum(1 for _, f in self._ilq_owned_bufs.values() if _slab_pool_key(f) == pool_key)
                if (self._fmt_resident.get(pool_key, 0) + int(pending_inserts) + owned_fmt) < self.fmt_max_slots[pool_key]:
                    return self._slab_alloc.alloc_slot(pool_key)
            vbuf = self._evict_one_of_fmt(pool_key, pinned_keys=pinned_keys)
            if vbuf is not None:
                return vbuf
            return self._slab_alloc.alloc_slot(pool_key)
        if (len(self.cache) + int(pending_inserts)) >= self.max_experts and len(self.cache) > 0:
            vbuf = self._evict_one_of_fmt(pool_key, pinned_keys=pinned_keys)
            if vbuf is not None:
                return vbuf
        return self._slab_alloc.alloc_slot(pool_key)

    def promote_from_lookahead_hits(self, hits: Sequence[Tuple[int, int]]) -> int:
        """Zero-disk-I/O promotion: copy verified lookahead staging hits into the sealed Main RAM LRU pool.

        For zero-disk MXFP4_RAW lookahead hits targeting Q2/Q3 Main RAM, copies raw payloads safely
        via 0.5 ms memcpy and runs ONE main-thread batched `transcode_mxfp4_batch_mt` (~2 ms/expert).
        """
        if not hits:
            return 0
        if self.cpu_engine is None or not hasattr(self.cpu_engine, "copy_lookahead_slot"):
            return 0
        promoted = 0
        pinned = {(int(li), int(e)) for li, e in hits}
        staged_et: List[Tuple[Tuple[int, int], torch.Tensor]] = []
        staged_tc: List[Tuple[Tuple[int, int], torch.Tensor, torch.Tensor, int]] = []
        raw_pool: List[torch.Tensor] = getattr(self, "_la_raw_scratch_pool", None)
        if raw_pool is None:
            raw_pool = []
            self._la_raw_scratch_pool = raw_pool
        has_mt_tc = hasattr(self.cpu_engine, "transcode_mxfp4_batch_mt")
        for li, eid in hits:
            key = (int(li), int(eid))
            if key in self.cache:
                self._touch_key(key)
                continue
            target_fmt = int(self.layer_fmt_map.get(key[0], default_layer_fmt(key[0])))
            buf = self._acquire_buffer(target_fmt, pending_inserts=0, pinned_keys=pinned)
            if self.cpu_engine.copy_lookahead_slot(key[0], key[1], int(buf.data_ptr()), int(buf.numel())):
                if target_fmt == FMT_MXFP4_EXACT_T:
                    staged_et.append((key, buf))
                else:
                    self._put_cache_key(key, buf, target_fmt)
                    self.stat_disk_hits += 1
                    self.stat_lookahead_promotions += 1
                    promoted += 1
            elif target_fmt in (FMT_Q2_G64, FMT_Q3_G64) and has_mt_tc:
                rbuf = raw_pool.pop() if raw_pool else torch.empty((int(FMT_BYTES[FMT_MXFP4_RAW]),), dtype=torch.uint8)
                if self.cpu_engine.copy_lookahead_slot(key[0], key[1], int(rbuf.data_ptr()), int(rbuf.numel())):
                    staged_tc.append((key, buf, rbuf, target_fmt))
                else:
                    raw_pool.append(rbuf)
                    self._recycle_pools.setdefault(_slab_pool_key(target_fmt), []).append(buf)
            else:
                self._recycle_pools.setdefault(_slab_pool_key(target_fmt), []).append(buf)
        if staged_tc:
            try:
                self.cpu_engine.transcode_mxfp4_batch_mt(
                    [int(rb.data_ptr()) for _, _, rb, _ in staged_tc],
                    [int(b.data_ptr()) for _, b, _, _ in staged_tc],
                    [int(f) for _, _, _, f in staged_tc],
                )
                for key, buf, rbuf, target_fmt in staged_tc:
                    self._put_cache_key(key, buf, target_fmt)
                    self.stat_disk_hits += 1
                    self.stat_lookahead_promotions += 1
                    promoted += 1
                    if len(raw_pool) < 8:
                        raw_pool.append(rbuf)
            except Exception:
                for _, buf, rbuf, target_fmt in staged_tc:
                    self._recycle_pools.setdefault(_slab_pool_key(target_fmt), []).append(buf)
                    if len(raw_pool) < 8:
                        raw_pool.append(rbuf)
        if staged_et:
            if hasattr(self.cpu_engine, "repack_mxfp4_exact_t_batch_mt"):
                ptrs = [int(b.data_ptr()) for _, b in staged_et]
                self.cpu_engine.repack_mxfp4_exact_t_batch_mt(ptrs, to_exact_t=True)
            elif hasattr(self.cpu_engine, "repack_mxfp4_raw_to_exact_t_st"):
                for _, b in staged_et:
                    self.cpu_engine.repack_mxfp4_raw_to_exact_t_st(b)
            for key, buf in staged_et:
                self._put_cache_key(key, buf, FMT_MXFP4_EXACT_T)
                self.stat_disk_hits += 1
                self.stat_lookahead_promotions += 1
                promoted += 1
        return promoted

    def _read_one_into(
        self,
        li: int,
        eid: int,
        target_fmt: int,
        dst_buf: Optional[torch.Tensor],
        ilq_overlap: bool = False,
        use_mt_transcode: bool = False,
    ) -> Tuple[int, int, torch.Tensor, int, bool]:
        if int(target_fmt) in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T):
            self._set_io_thread_priority(ilq_overlap)
            buf = dst_buf if dst_buf is not None else self._slab_alloc.alloc_slot(FMT_MXFP4_RAW)
            loaded = False
            if hasattr(self.cpu_engine, "copy_lookahead_slot") and self.cpu_engine.copy_lookahead_slot(
                int(li), int(eid), int(buf.data_ptr()), int(buf.numel())
            ):
                loaded = True
            if (not loaded) and getattr(self.cpu_engine, "_lookahead_raw_ready", False) and hasattr(
                self.cpu_engine, "read_mxfp4_raw_sync"
            ):
                try:
                    self.cpu_engine.read_mxfp4_raw_sync(int(li), int(eid), buf)
                    loaded = True
                except Exception:
                    pass
            if not loaded:
                self.idx.read_expert_mxfp4_into(int(li), int(eid), memoryview(buf.numpy()))
            if int(target_fmt) == FMT_MXFP4_EXACT_T and hasattr(self.cpu_engine, "repack_mxfp4_raw_to_exact_t_st"):
                self.cpu_engine.repack_mxfp4_raw_to_exact_t_st(buf)
                return li, eid, buf, FMT_MXFP4_EXACT_T, True
            return li, eid, buf, FMT_MXFP4_RAW, True

        buf = dst_buf if dst_buf is not None else self._slab_alloc.alloc_slot(target_fmt)
        if hasattr(self.cpu_engine, "copy_lookahead_slot") and self.cpu_engine.copy_lookahead_slot(
            int(li), int(eid), int(buf.data_ptr()), int(buf.numel())
        ):
            return li, eid, buf, target_fmt, True

        if self.disk_store is not None and self.disk_store.has_expert(li, eid, target_fmt):
            self._set_io_thread_priority(ilq_overlap)
            if self.disk_store.read_into(li, eid, buf):
                return li, eid, buf, target_fmt, True

        # Zero-disk / hybrid on-the-fly SIMD C++ transcode directly from read-only official MXFP4!
        raw = getattr(self._io_tls, "raw_scratch", None)
        if raw is None or int(raw.numel()) != int(FMT_BYTES[FMT_MXFP4_RAW]):
            raw = torch.empty((int(FMT_BYTES[FMT_MXFP4_RAW]),), dtype=torch.uint8)
            self._io_tls.raw_scratch = raw
        loaded_raw = False
        if hasattr(self.cpu_engine, "copy_lookahead_slot") and self.cpu_engine.copy_lookahead_slot(
            int(li), int(eid), int(raw.data_ptr()), int(raw.numel())
        ):
            loaded_raw = True
        if (not loaded_raw) and getattr(self.cpu_engine, "_lookahead_raw_ready", False) and hasattr(
            self.cpu_engine, "read_mxfp4_raw_sync"
        ):
            try:
                self.cpu_engine.read_mxfp4_raw_sync(int(li), int(eid), raw)
                loaded_raw = True
            except Exception:
                pass
        if not loaded_raw:
            self.idx.read_expert_mxfp4_into(int(li), int(eid), memoryview(raw.numpy()))
        if use_mt_transcode and hasattr(self.cpu_engine, "transcode_expert_mt") and int(target_fmt) in (FMT_Q2_G64, FMT_Q3_G64):
            buf = self.cpu_engine.transcode_expert_mt(raw, target_fmt, dst_buf=buf)
        else:
            buf = transcode_expert_with_engine(self.cpu_engine, raw, target_fmt, dst_buf=buf)
        if self.lazy_persist and self.disk_store is not None:
            self.disk_store.write_expert(li, eid, buf, target_fmt, flush_bitmap=True)
        return li, eid, buf, target_fmt, False

    def _read_one_stage_raw(
        self,
        li: int,
        eid: int,
        target_fmt: int,
        dst_buf: torch.Tensor,
        raw_buf: Optional[torch.Tensor],
        ilq_overlap: bool = False,
    ) -> Tuple[int, int, torch.Tensor, int, bool, bool]:
        """Async I/O helper: hit lookahead/`.qbin` directly OR stage raw MXFP4 for all-core MT batch transcode."""
        if int(target_fmt) not in (FMT_Q2_G64, FMT_Q3_G64) or raw_buf is None or not hasattr(self.cpu_engine, "transcode_mxfp4_batch_mt"):
            f_li, f_eid, f_buf, f_fmt, is_hit = self._read_one_into(li, eid, target_fmt, dst_buf, ilq_overlap=ilq_overlap, use_mt_transcode=False)
            return f_li, f_eid, f_buf, f_fmt, is_hit, False

        if hasattr(self.cpu_engine, "copy_lookahead_slot"):
            if self.cpu_engine.copy_lookahead_slot(int(li), int(eid), int(dst_buf.data_ptr()), int(dst_buf.numel())):
                return li, eid, dst_buf, target_fmt, True, False
            if self.cpu_engine.copy_lookahead_slot(int(li), int(eid), int(raw_buf.data_ptr()), int(raw_buf.numel())):
                return li, eid, dst_buf, target_fmt, True, True

        if self.disk_store is not None and self.disk_store.has_expert(li, eid, target_fmt):
            self._set_io_thread_priority(ilq_overlap)
            if self.disk_store.read_into(li, eid, dst_buf):
                return li, eid, dst_buf, target_fmt, True, False

        self._set_io_thread_priority(ilq_overlap)
        loaded_raw = False
        if getattr(self.cpu_engine, "_lookahead_raw_ready", False) and hasattr(
            self.cpu_engine, "read_mxfp4_raw_sync"
        ):
            try:
                self.cpu_engine.read_mxfp4_raw_sync(int(li), int(eid), raw_buf)
                loaded_raw = True
            except Exception:
                pass
        if not loaded_raw:
            self.idx.read_expert_mxfp4_into(int(li), int(eid), memoryview(raw_buf.numpy()))
        return li, eid, dst_buf, target_fmt, False, True

    def finalize_mt_staged_transcodes(
        self,
        staged: Sequence[Tuple[int, int, torch.Tensor, int, bool, bool]],
        raw_bufs: Sequence[Optional[torch.Tensor]],
    ) -> List[Tuple[int, int, torch.Tensor, int, bool]]:
        """Run ONE all-core AVX-512 `transcode_mxfp4_batch_mt` across all raw-staged misses (7ms vs 58ms!)."""
        raw_ptrs: List[int] = []
        dst_ptrs: List[int] = []
        tc_fmts: List[int] = []
        tc_items: List[Tuple[int, int, torch.Tensor, int]] = []
        out: List[Tuple[int, int, torch.Tensor, int, bool]] = []
        for (f_li, eid, buf, fmt, is_hit, needs_tc), rbuf in zip(staged, raw_bufs):
            if needs_tc and rbuf is not None:
                raw_ptrs.append(int(rbuf.data_ptr()))
                dst_ptrs.append(int(buf.data_ptr()))
                tc_fmts.append(int(fmt))
                tc_items.append((f_li, eid, buf, fmt))
            out.append((f_li, eid, buf, fmt, is_hit))
        if raw_ptrs and self.cpu_engine is not None and hasattr(self.cpu_engine, "transcode_mxfp4_batch_mt"):
            self.cpu_engine.transcode_mxfp4_batch_mt(raw_ptrs, dst_ptrs, tc_fmts)
            if self.lazy_persist and self.disk_store is not None:
                for f_li, eid, buf, fmt in tc_items:
                    self.disk_store.write_expert(f_li, eid, buf, fmt, flush_bitmap=True)
        return out

    def preload_causal_domain(
        self,
        moe_pairs: Sequence[Tuple[int, int]],
        hash_pairs: Sequence[Tuple[int, int]] = (),
        layer_fmt_map: Optional[Dict[int, int]] = None,
        evict_unlisted: bool = True,
        fmt_max_slots: Optional[Dict[int, int]] = None,
        seal_after: bool = False,
        ram_budget_gib: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Preload `(layer_idx, expert_id)` pairs into sealed per-format OS slabs.

        `hash_pairs` is accepted as an optional no-op kwarg for API parity (V4.1 has 0 hash layers).
        """
        _ = hash_pairs  # V4.1 has zero hash layers
        t0 = time.perf_counter()
        self.reclaim_ilq_free_slots()
        if layer_fmt_map is not None:
            self.layer_fmt_map = {int(k): int(v) for k, v in layer_fmt_map.items()}
        want_moe = {(int(li), int(e)): int(self.layer_fmt_map[int(li)]) for li, e in moe_pairs}

        if evict_unlisted and len(self.cache) > 0:
            stale = [k for k, (_, cf) in list(self.cache.items()) if want_moe.get(k, -1) != cf]
            for k in stale:
                vbuf, vfmt = self._pop_cache_key(k, record_ghost=False)
                self.protected_keys.discard(k)
                self._recycle_pools.setdefault(_slab_pool_key(vfmt), []).append(vbuf)

        if fmt_max_slots is None and ram_budget_gib is not None:
            fmt_max_slots = compute_slab_slot_budget(ram_budget_gib, layer_fmt_map=self.layer_fmt_map)

        if fmt_max_slots:
            self._slab_alloc.sealed = False
            norm_quotas: Dict[int, int] = {}
            for kf, vf in fmt_max_slots.items():
                pk = _slab_pool_key(int(kf))
                norm_quotas[pk] = norm_quotas.get(pk, 0) + int(vf)
            self.fmt_max_slots = norm_quotas
            self.max_experts = sum(self.fmt_max_slots.values())
        elif self.max_experts < len(want_moe):
            self.max_experts = len(want_moe)

        for k in self.cache.keys():
            if k in want_moe:
                self.protected_keys.add(k)
            else:
                self.protected_keys.discard(k)

        to_load: List[Tuple[int, int, int]] = []
        fmt_need: Dict[int, int] = {}
        for (li, e), fmt in want_moe.items():
            if (li, e) not in self.cache:
                to_load.append((li, e, fmt))
                pk = _slab_pool_key(fmt)
                fmt_need[pk] = fmt_need.get(pk, 0) + 1

        slab_pre: Dict[int, int] = {}
        target_totals = dict(self.fmt_max_slots) if self.fmt_max_slots else {}
        for pk, cnt in fmt_need.items():
            target_totals[pk] = max(target_totals.get(pk, 0), self._fmt_resident.get(pk, 0) + cnt)
        for pk, tot_want in target_totals.items():
            already_owned = (
                self._fmt_resident.get(pk, 0)
                + len(self._recycle_pools.get(pk, []))
                + self._slab_alloc.free_slot_count(pk)
            )
            if tot_want > already_owned:
                slab_pre[pk] = tot_want - already_owned
        if slab_pre:
            self._slab_alloc.preallocate(slab_pre)

        layer_tot: Dict[int, int] = {}
        for li_m, _ in want_moe.keys():
            layer_tot[li_m] = layer_tot.get(li_m, 0) + 1
        layer_loaded: Dict[int, int] = {}
        chunk_sz = 64
        for off in range(0, len(to_load), chunk_sz):
            sub = to_load[off : off + chunk_sz]
            bufs = [self._acquire_buffer(it[2], pending_inserts=i) for i, it in enumerate(sub)]
            fetched = list(
                self.pool.map(
                    lambda pair: self._read_one_into(pair[0][0], pair[0][1], pair[0][2], pair[1]),
                    zip(sub, bufs),
                )
            )
            for li, eid, buf, fmt, is_hit in fetched:
                if is_hit:
                    self.stat_disk_hits += 1
                else:
                    self.stat_live_transcodes += 1
                self._evict_if_needed(target_fmt=fmt)
                key = (li, eid)
                idx_l = layer_loaded.get(li, 0)
                layer_loaded[li] = idx_l + 1
                in_corr = (idx_l < max(6, int(layer_tot.get(li, 1) * 0.60)))
                self._put_cache_key(key, buf, fmt, force_corridor=in_corr)
                self.protected_keys.add(key)
            del fetched

        if seal_after and self.fmt_max_slots:
            self._slab_alloc.sealed = True

        fmt_counts: Dict[int, int] = {}
        tot_bytes = 0
        for _, (buf, fmt) in self.cache.items():
            fmt_counts[fmt] = fmt_counts.get(fmt, 0) + 1
            tot_bytes += int(buf.numel())
        gc.collect()
        return {
            "wall_sec": round(time.perf_counter() - t0, 2),
            "reused_experts": len(want_moe) - len(to_load),
            "transcoded_experts": len(to_load),
            "total_experts": len(self.cache),
            "total_gb": round(tot_bytes / (1024**3), 3),
            "slab_gb": round(self._slab_alloc.total_alloc_bytes / (1024**3), 3),
            "sealed": self._slab_alloc.sealed,
            "rss_gb": round(psutil.Process().memory_info().rss / (1024**3), 2),
            "fmt_counts": {FMT_NAMES[k]: v for k, v in sorted(fmt_counts.items())},
        }

    def fetch_layer_experts(self, layer_idx: int, expert_ids: Sequence[int]) -> Dict[int, Tuple[torch.Tensor, int]]:
        li = int(layer_idx)
        target_fmt = int(self.layer_fmt_map.get(li, default_layer_fmt(li)))
        pinned_keys: Set[Tuple[int, int]] = {(li, int(e)) for e in expert_ids}
        missing: List[int] = []
        for e in expert_ids:
            ei = int(e)
            self.stat_requests += 1
            key = (li, ei)
            if key not in self.cache:
                missing.append(ei)
            else:
                self._touch_key(key)

        if missing:
            uniq = sorted(set(missing))
            n_miss = len(uniq)
            self.stat_misses += n_miss
            self.stat_moe_misses += n_miss
            bufs = [
                self._acquire_buffer(target_fmt, pending_inserts=i, pinned_keys=pinned_keys)
                for i in range(n_miss)
            ]
            if n_miss == 1:
                fetched = [self._read_one_into(li, uniq[0], target_fmt, bufs[0], use_mt_transcode=True)]
            elif int(target_fmt) in (FMT_Q2_G64, FMT_Q3_G64) and hasattr(self.cpu_engine, "transcode_mxfp4_batch_mt"):
                raw_bufs = [torch.empty((int(FMT_BYTES[FMT_MXFP4_RAW]),), dtype=torch.uint8) for _ in range(n_miss)]
                staged = list(
                    self.pool.map(
                        lambda item: self._read_one_stage_raw(li, item[0], target_fmt, item[1], item[2], ilq_overlap=False),
                        zip(uniq, bufs, raw_bufs),
                    )
                )
                fetched = self.finalize_mt_staged_transcodes(staged, raw_bufs)
                del raw_bufs
            else:
                fetched = list(
                    self.pool.map(
                        lambda pair: self._read_one_into(li, pair[0], target_fmt, pair[1]),
                        zip(uniq, bufs),
                    )
                )
            for f_li, eid, buf, fmt, is_hit in fetched:
                if is_hit:
                    self.stat_disk_hits += 1
                else:
                    self.stat_live_transcodes += 1
                self._evict_if_needed(pinned_keys=pinned_keys, target_fmt=fmt)
                self._put_cache_key((f_li, eid), buf, fmt)

        return {int(e): self.cache[(li, int(e))] for e in expert_ids}

    def slab_summary(self) -> Dict[str, Any]:
        info = self._slab_alloc.summary()
        info["resident_experts"] = len(self.cache)
        info["resident_by_fmt"] = {FMT_NAMES[k]: v for k, v in sorted(self._fmt_resident.items()) if v > 0}
        info["disk_cached_experts"] = self.disk_store.cached_count() if self.disk_store is not None else TOTAL_EXPERTS
        info["total_model_experts"] = TOTAL_EXPERTS
        info["shielded_ghost_lru"] = bool(self.use_shielded_ghost_lru)
        info["probation_len"] = len(self._probation_lru)
        info["corridor_len"] = len(self._corridor_lru)
        info["ghost_len"] = len(self._ghost_history)
        info["promoted_corridor_len"] = len(self.promoted_corridor_keys)
        info["ghost_hits"] = int(self.stat_ghost_hits)
        info["corridor_promotions"] = int(self.stat_corridor_promotions)
        info["two_strike_promotions"] = int(self.stat_two_strike_promotions)
        info["quota_evictions"] = int(self.stat_quota_evictions)
        return info


# Backward-compatibility alias
ZeroTranscodeExpertCache = DiskBackedSlabCache


def attach_disk_slab_cache_to_runner(
    runner: Any,
    model_dir: Path | str,
    cache_dir: Optional[Path | str] = None,
    max_experts: int = 2007,
    num_io_workers: int = 8,
    scheme_name: str = "V41_EDGE5_Q3_MID35_Q2",
) -> DiskBackedSlabCache:
    """Replace a runner's base RAM expert cache with a V4.1 `DiskBackedSlabCache`."""
    old_cache = runner.expert_cache
    c_dir = Path(cache_dir) if cache_dir else default_cache_dir_for_model(model_dir)
    store = ZeroTranscodeDiskStore(
        cache_dir=c_dir,
        model_dir=model_dir,
        create_if_missing=True,
        scheme_name=scheme_name,
    )
    new_cache = DiskBackedSlabCache(
        shard_index=old_cache.idx,
        cpu_engine=runner.cpu_engine,
        disk_store=store,
        max_experts=max_experts,
        num_io_workers=num_io_workers,
        lazy_persist=True,
    )
    if getattr(old_cache, "layer_fmt_map", None):
        new_cache.layer_fmt_map = dict(old_cache.layer_fmt_map)
    old_cache.clear_ram_cache()
    try:
        old_cache.pool.shutdown(wait=False)
    except Exception:
        pass
    runner.expert_cache = new_cache
    return new_cache


class AsyncDripWarmer:
    """Zero-contention background expert drip-warmer (pure NVMe DMA read + main-thread MT batch transcode).

    Design invariant:
      - ONE daemon worker thread at `THREAD_PRIORITY_BELOW_NORMAL` performs ONLY pure NVMe DMA reads
        (`read_mxfp4_raw_sync` or pre-encoded `.qbin` `read_into`) into a tiny bounded raw staging ring.
      - NEVER runs CPU transcoding or touches `expert_cache.cache` on the background thread, so DDR5
        bandwidth, L3 cache, and AVX-512 turbo clocks stay 100% clean during the main decode pass.
      - Between tokens (every `commit_interval` steps), the main thread drains finished raw buffers,
        runs ONE all-core `transcode_mxfp4_batch_mt` (~2 ms/expert) directly into sealed LRU slab slots,
        and promotes them into the active session corridor with zero extra RSS growth.
    """

    def __init__(
        self,
        cpu_engine: Any,
        layer_fmt_map: Dict[int, int],
        disk_store: Optional[ZeroTranscodeDiskStore] = None,
        *,
        ring_slots: int = 4,
        min_hits: int = 2,
        min_mass: float = 0.28,
        high_cov_skip_mass: float = 0.88,
    ) -> None:
        self.cpu_engine = cpu_engine
        self.layer_fmt_map = layer_fmt_map
        self.disk_store = disk_store
        self.ring_slots = max(1, int(ring_slots))
        self.min_hits = max(1, int(min_hits))
        self.min_mass = float(min_mass)
        self.high_cov_skip_mass = float(high_cov_skip_mass)

        raw_bytes = int(FMT_BYTES[FMT_MXFP4_RAW])
        self._free_raw: "queue.Queue[torch.Tensor]" = queue.Queue()
        for _ in range(self.ring_slots):
            self._free_raw.put(torch.empty((raw_bytes,), dtype=torch.uint8))
        # (layer_idx, expert_id, target_fmt, is_preencoded, buf)
        self._ready: "queue.Queue[Tuple[int, int, int, bool, torch.Tensor]]" = queue.Queue()

        self._lock = threading.Lock()
        self._pending_scores: Dict[Tuple[int, int], float] = {}
        self._in_flight: Set[Tuple[int, int]] = set()
        self._miss_cnt: Dict[Tuple[int, int], int] = defaultdict(int)
        self._miss_mass: Dict[Tuple[int, int], float] = defaultdict(float)

        self._wake = threading.Event()
        self._idle_ev = threading.Event()
        self._idle_ev.set()
        self._paused = True
        self._stop = False
        self._err_logged = False

        # Telemetry
        self.stat_committed = 0
        self.stat_bg_reads = 0
        self.stat_preencoded_reads = 0
        self.stat_skipped_already_in = 0
        self.stat_bg_read_ms = 0.0
        self.stat_commit_tc_ms = 0.0
        self.stat_commit_calls = 0
        self.last_avg_mass = 0.0

        self._thread = threading.Thread(target=self._worker, name="AsyncDripWarmerDMA", daemon=True)
        self._thread.start()

    @staticmethod
    def _set_below_normal_priority() -> None:
        if os.name == "nt":
            try:
                k32 = ctypes.windll.kernel32
                k32.SetThreadPriority(k32.GetCurrentThread(), -1)  # THREAD_PRIORITY_BELOW_NORMAL
            except Exception:
                pass

    def reset_session(self) -> None:
        """Reset per-conversation miss tallies and discard stale queued candidates."""
        with self._lock:
            self._pending_scores.clear()
        self._miss_cnt.clear()
        self._miss_mass.clear()
        while True:
            try:
                li, eid, _, _, buf = self._ready.get_nowait()
            except queue.Empty:
                break
            self._free_raw.put(buf)
            with self._lock:
                self._in_flight.discard((li, eid))

    def decay_session(self, factor: float = 0.5) -> None:
        """Soft-decay tallies on multi-turn follow-up so prior domain warmth carries over smoothly."""
        f = max(0.0, min(1.0, float(factor)))
        for k in list(self._miss_mass.keys()):
            nv = self._miss_mass[k] * f
            if nv < 0.05:
                del self._miss_mass[k]
                self._miss_cnt.pop(k, None)
            else:
                self._miss_mass[k] = nv
                self._miss_cnt[k] = max(0, int(self._miss_cnt.get(k, 0) * f))

    def set_paused(self, paused: bool, wait_idle: bool = False) -> None:
        """Pause background NVMe DMA (e.g. during urgent breakouts or between turns)."""
        p = bool(paused)
        self._paused = p
        if not p:
            self._wake.set()
        elif wait_idle:
            self._idle_ev.wait(timeout=0.25)

    def _worker(self) -> None:
        self._set_below_normal_priority()
        while not self._stop:
            if self._paused:
                self._idle_ev.set()
                self._wake.wait(timeout=0.05)
                self._wake.clear()
                continue

            cand: Optional[Tuple[int, int]] = None
            with self._lock:
                if self._pending_scores:
                    cand = max(self._pending_scores.items(), key=lambda kv: kv[1])[0]
                    del self._pending_scores[cand]
                    self._in_flight.add(cand)
            if cand is None:
                self._idle_ev.set()
                self._wake.wait(timeout=0.03)
                self._wake.clear()
                continue

            raw_buf: Optional[torch.Tensor] = None
            while (not self._stop) and (not self._paused):
                try:
                    raw_buf = self._free_raw.get(timeout=0.02)
                    break
                except queue.Empty:
                    self._idle_ev.set()
                    continue
            if self._stop or raw_buf is None:
                with self._lock:
                    self._in_flight.discard(cand)
                    if not self._stop and cand not in self._pending_scores:
                        self._pending_scores[cand] = 0.5
                continue

            li, eid = cand
            target_fmt = int(self.layer_fmt_map.get(li, default_layer_fmt(li)))
            self._idle_ev.clear()
            ok = False
            is_preencoded = False
            try:
                t0 = time.perf_counter()
                ds = self.disk_store
                if ds is not None and ds.has_expert(li, eid, target_fmt):
                    fbytes = int(FMT_BYTES[target_fmt])
                    if fbytes <= int(raw_buf.numel()) and ds.read_into(li, eid, raw_buf[:fbytes]):
                        ok = True
                        is_preencoded = True
                        self.stat_preencoded_reads += 1
                if (not ok) and getattr(self.cpu_engine, "_lookahead_raw_ready", False):
                    self.cpu_engine.read_mxfp4_raw_sync(li, eid, raw_buf)
                    ok = True
                if ok:
                    self.stat_bg_read_ms += (time.perf_counter() - t0) * 1000.0
                    self.stat_bg_reads += 1
            except Exception as exc:
                if not self._err_logged:
                    self._err_logged = True
                    print(f"[AsyncDripWarmer WARN] L{li} E{eid}: {exc!r}", flush=True)
            finally:
                self._idle_ev.set()

            if ok and (not self._stop):
                self._ready.put((li, eid, target_fmt, is_preencoded, raw_buf))
            else:
                self._free_raw.put(raw_buf)
                with self._lock:
                    self._in_flight.discard(cand)

    def observe_skipped(
        self,
        skipped: Sequence[Tuple[int, int, float]],
        ram_masses: Optional[Sequence[float]],
        resident_cache: Dict[Tuple[int, int], Any],
        gpu_hub_sets: Optional[Sequence[Set[int]]] = None,
    ) -> None:
        """Main-thread ~0.015 ms tally of skipped Top-K experts after a fast elastic pass."""
        if self._stop or not skipped:
            return
        avg_mass = (
            (sum(float(x) for x in ram_masses) / float(len(ram_masses)))
            if (ram_masses and len(ram_masses) > 0)
            else 0.0
        )
        self.last_avg_mass = avg_mass
        high_cov = avg_mass >= self.high_cov_skip_mass
        to_submit: List[Tuple[Tuple[int, int], float]] = []
        for li, eid, share in skipped:
            sh = float(share)
            if high_cov and sh < 0.16:
                continue
            key = (int(li), int(eid))
            if key in resident_cache or (gpu_hub_sets is not None and key[0] < len(gpu_hub_sets) and key[1] in gpu_hub_sets[key[0]]):
                continue
            l_mass = float(ram_masses[key[0]]) if (ram_masses and key[0] < len(ram_masses)) else 0.70
            # Skip low-weight tail misses on already well-covered layers so they never evict core domain hubs.
            if l_mass >= 0.78 and sh < 0.20:
                continue
            cnt = self._miss_cnt[key] + 1
            self._miss_cnt[key] = cnt
            if l_mass <= 0.01:
                layer_boost = 4.0   # 0-hit starved layer: promote immediately!
            elif l_mass < 0.35:
                layer_boost = 2.2
            elif l_mass < 0.65:
                layer_boost = 1.2
            else:
                layer_boost = 0.75
            new_mass = self._miss_mass[key] + sh * layer_boost
            self._miss_mass[key] = new_mass
            if cnt >= self.min_hits or new_mass >= self.min_mass:
                to_submit.append((key, new_mass))

        if to_submit:
            with self._lock:
                for key, sc in to_submit:
                    if key not in self._in_flight and sc > self._pending_scores.get(key, 0.0):
                        self._pending_scores[key] = sc
                if len(self._pending_scores) > 256:
                    top_items = sorted(self._pending_scores.items(), key=lambda kv: kv[1], reverse=True)[:128]
                    self._pending_scores = dict(top_items)
            if not self._paused:
                self._wake.set()

    def boost_flip_misses(
        self,
        skipped: Sequence[Tuple[int, int, float]],
        resident_cache: Dict[Tuple[int, int], Any],
        gpu_hub_sets: Optional[Sequence[Set[int]]] = None,
    ) -> None:
        """Error-driven 1-shot priority boost for missing experts present on a Top-1 flipped breakout."""
        if self._stop or not skipped:
            return
        changed = False
        with self._lock:
            for li, eid, share in skipped:
                if float(share) < 0.10:
                    continue
                key = (int(li), int(eid))
                if key in self._in_flight or key in resident_cache:
                    continue
                if gpu_hub_sets is not None and key[0] < len(gpu_hub_sets) and key[1] in gpu_hub_sets[key[0]]:
                    continue
                sc = self._miss_mass.get(key, 0.0) + 2.5 * float(share) + 1.0
                self._miss_mass[key] = sc
                self._pending_scores[key] = max(self._pending_scores.get(key, 0.0), sc)
                changed = True
            if changed and len(self._pending_scores) > 256:
                top_items = sorted(self._pending_scores.items(), key=lambda kv: kv[1], reverse=True)[:128]
                self._pending_scores = dict(top_items)
        if changed and (not self._paused):
            self._wake.set()

    def try_commit_batch(
        self,
        slab_cache: DiskBackedSlabCache,
        gpu_hub_sets: Optional[Sequence[Set[int]]] = None,
        max_items: int = 4,
    ) -> int:
        """Main-thread between-token drain: ONE all-core MT transcode (~2 ms/expert) into sealed LRU slots."""
        if self._stop or self._ready.empty():
            return 0
        drained: List[Tuple[int, int, int, bool, torch.Tensor]] = []
        lim = max(1, int(max_items))
        while len(drained) < lim:
            try:
                drained.append(self._ready.get_nowait())
            except queue.Empty:
                break
        if not drained:
            return 0

        t0 = time.perf_counter()
        self.stat_commit_calls += 1
        committed = 0
        pinned = {(li, eid) for li, eid, _, _, _ in drained}
        tc_items: List[Tuple[Tuple[int, int], torch.Tensor, torch.Tensor, int]] = []
        et_items: List[Tuple[Tuple[int, int], torch.Tensor]] = []
        release_bufs: List[Tuple[Tuple[int, int], torch.Tensor]] = []
        has_mt_tc = hasattr(self.cpu_engine, "transcode_mxfp4_batch_mt")

        try:
            for li, eid, target_fmt, is_preencoded, raw_buf in drained:
                key = (li, eid)
                release_bufs.append((key, raw_buf))
                if key in slab_cache.cache or (
                    gpu_hub_sets is not None and li < len(gpu_hub_sets) and eid in gpu_hub_sets[li]
                ):
                    self.stat_skipped_already_in += 1
                    continue
                if is_preencoded or target_fmt == FMT_MXFP4_RAW:
                    dst = slab_cache._acquire_buffer(target_fmt, pending_inserts=0, pinned_keys=pinned)
                    fbytes = int(FMT_BYTES[target_fmt])
                    dst[:fbytes].copy_(raw_buf[:fbytes])
                    slab_cache._put_cache_key(key, dst, target_fmt, force_corridor=True)
                    slab_cache.promote_two_strike_key(li, eid)
                    committed += 1
                elif target_fmt == FMT_MXFP4_EXACT_T:
                    dst = slab_cache._acquire_buffer(FMT_MXFP4_EXACT_T, pending_inserts=0, pinned_keys=pinned)
                    dst.copy_(raw_buf[: int(dst.numel())])
                    et_items.append((key, dst))
                elif target_fmt in (FMT_Q2_G64, FMT_Q3_G64) and has_mt_tc:
                    dst = slab_cache._acquire_buffer(target_fmt, pending_inserts=0, pinned_keys=pinned)
                    tc_items.append((key, raw_buf, dst, target_fmt))

            if tc_items:
                try:
                    self.cpu_engine.transcode_mxfp4_batch_mt(
                        [int(rb.data_ptr()) for _, rb, _, _ in tc_items],
                        [int(db.data_ptr()) for _, _, db, _ in tc_items],
                        [int(f) for _, _, _, f in tc_items],
                    )
                    for key, _, dst, target_fmt in tc_items:
                        slab_cache._put_cache_key(key, dst, target_fmt, force_corridor=True)
                        slab_cache.promote_two_strike_key(key[0], key[1])
                        committed += 1
                except Exception:
                    for _, _, dst, target_fmt in tc_items:
                        slab_cache._recycle_pools.setdefault(_slab_pool_key(target_fmt), []).append(dst)

            if et_items:
                if hasattr(self.cpu_engine, "repack_mxfp4_exact_t_batch_mt"):
                    self.cpu_engine.repack_mxfp4_exact_t_batch_mt(
                        [int(db.data_ptr()) for _, db in et_items], to_exact_t=True
                    )
                for key, dst in et_items:
                    slab_cache._put_cache_key(key, dst, FMT_MXFP4_EXACT_T, force_corridor=True)
                    slab_cache.promote_two_strike_key(key[0], key[1])
                    committed += 1
        finally:
            with self._lock:
                for key, raw_buf in release_bufs:
                    self._in_flight.discard(key)
                    self._free_raw.put(raw_buf)
            if not self._paused:
                self._wake.set()

        self.stat_committed += committed
        self.stat_commit_tc_ms += (time.perf_counter() - t0) * 1000.0
        return committed

    def stats(self) -> Dict[str, Any]:
        nb = max(1, int(self.stat_bg_reads))
        nc = max(1, int(self.stat_commit_calls))
        return {
            "committed": int(self.stat_committed),
            "bg_reads": int(self.stat_bg_reads),
            "preencoded_reads": int(self.stat_preencoded_reads),
            "skipped_already_in": int(self.stat_skipped_already_in),
            "avg_bg_read_ms": round(self.stat_bg_read_ms / nb, 2) if self.stat_bg_reads else 0.0,
            "commit_tc_ms_total": round(self.stat_commit_tc_ms, 2),
            "avg_commit_ms": round(self.stat_commit_tc_ms / nc, 2) if self.stat_commit_calls else 0.0,
            "commit_calls": int(self.stat_commit_calls),
            "ring_slots": int(self.ring_slots),
        }

    def stop(self) -> None:
        """Stop worker thread cleanly and release bounded raw staging buffers."""
        self._stop = True
        self._paused = True
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        while True:
            try:
                self._ready.get_nowait()
            except queue.Empty:
                break
        while True:
            try:
                self._free_raw.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self._pending_scores.clear()
            self._in_flight.clear()


attach_zero_transcode_cache_to_runner = attach_disk_slab_cache_to_runner


__all__ = [
    "AsyncDripWarmer",
    "DEFAULT_V41_LAYER_ACTIVE_PROFILE",
    "DiskBackedSlabCache",
    "EDGE_Q3_LAYERS",
    "MANIFEST_VERSION",
    "NUM_EXPERTS",
    "NUM_LAYERS",
    "TOTAL_EXPERTS",
    "V41_SLAB_BUDGET_22G",
    "V41_SLAB_BUDGET_44G",
    "ZeroBloatSlabAllocator",
    "ZeroTranscodeDiskStore",
    "ZeroTranscodeExpertCache",
    "attach_disk_slab_cache_to_runner",
    "attach_zero_transcode_cache_to_runner",
    "compute_model_sha256",
    "compute_nonuniform_layer_quotas",
    "compute_slab_slot_budget",
    "default_cache_dir_for_model",
    "default_layer_fmt",
    "transcode_expert_with_engine",
]
