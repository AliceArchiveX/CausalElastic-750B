"""Read-only dual-drive safetensors zero-mmap reader, CPU shadow embedding, V4.1 router controller,
and base CPU expert cache for DeepSeek-V4.1-Flash.

Strictly read-only on official model directories (0 bytes modified, 0 bytes OS pagefile mmap commit):
  - Transparently resolves backbone shards (`00001..00046`) and Engram shards (`00047..00048`)
    across single-drive or dual-drive layouts via `model.safetensors.index.json`,
    optional `DUAL_DRIVE_MANIFEST.json`, and optional explicit `engram_dir`.
  - Native V4.1 checkpoint naming (`layers.{li}.ffn.experts.{ei}.w{1,2,3}.{weight,scale}`).
  - Exact 18,800,640 B contiguous MXFP4 expert payload layout matching C++ transcoders.
  - 40 MoE layers (L0..L39), 384 routed experts/layer (15,360 total), 0 hash layers.
"""

from __future__ import annotations

import gc
import json
import math
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.kernels.formats import (
    D_HIDDEN,
    D_INTER,
    EDGE_Q3_LAYERS,
    FMT_BYTES,
    FMT_MXFP4,
    FMT_NAMES,
    FMT_Q2_G64,
    FMT_Q2_G128,
    FMT_Q3_G64,
    NUM_EXPERTS,
    NUM_LAYERS,
    ROUTED_SCALING_FACTOR,
    TOP_K_OFFICIAL,
    VOCAB_SIZE,
    build_v41_fmt_map,
)

# Compatibility aliases used by downstream modules
FMT_BYTES_V14 = FMT_BYTES
FMT_NAMES_V14 = FMT_NAMES

_E8M0_DTYPE: torch.dtype = getattr(torch, "float8_e8m0fnu", torch.uint8)
_MAX_SAFETENSORS_HDR_BYTES: int = 256 * 1024 * 1024


def _is_unc_path_str(raw: str) -> bool:
    return raw.strip().replace("/", "\\").startswith("\\\\")


ST_DTYPE_MAP: Dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": _E8M0_DTYPE,
}

# ============================================================================
# EXACT BYTE LAYOUT OF ONE DEEPSEEK-V4.1-FLASH MXFP4 ROUTED EXPERT (18,800,640 B)
#   H = 5120, I = 2304, FP4 packed (2 vals/byte), UE8M0 block-32 scale
# ============================================================================
EXPERT_W1_W_SHAPE: Tuple[int, int] = (D_INTER, D_HIDDEN // 2)     # (2304, 2560)
EXPERT_W3_W_SHAPE: Tuple[int, int] = (D_INTER, D_HIDDEN // 2)     # (2304, 2560)
EXPERT_W1_S_SHAPE: Tuple[int, int] = (D_INTER, D_HIDDEN // 32)    # (2304, 160)
EXPERT_W3_S_SHAPE: Tuple[int, int] = (D_INTER, D_HIDDEN // 32)    # (2304, 160)
EXPERT_W2_W_SHAPE: Tuple[int, int] = (D_HIDDEN, D_INTER // 2)     # (5120, 1152)
EXPERT_W2_S_SHAPE: Tuple[int, int] = (D_HIDDEN, D_INTER // 32)    # (5120, 72)

EXPERT_W1_W_BYTES: int = EXPERT_W1_W_SHAPE[0] * EXPERT_W1_W_SHAPE[1]  # 5,898,240
EXPERT_W3_W_BYTES: int = EXPERT_W3_W_SHAPE[0] * EXPERT_W3_W_SHAPE[1]  # 5,898,240
EXPERT_W1_S_BYTES: int = EXPERT_W1_S_SHAPE[0] * EXPERT_W1_S_SHAPE[1]  #   368,640
EXPERT_W3_S_BYTES: int = EXPERT_W3_S_SHAPE[0] * EXPERT_W3_S_SHAPE[1]  #   368,640
EXPERT_W2_W_BYTES: int = EXPERT_W2_W_SHAPE[0] * EXPERT_W2_W_SHAPE[1]  # 5,898,240
EXPERT_W2_S_BYTES: int = EXPERT_W2_S_SHAPE[0] * EXPERT_W2_S_SHAPE[1]  #   368,640

EXPERT_GU_W_BYTES: int = EXPERT_W1_W_BYTES + EXPERT_W3_W_BYTES        # 11,796,480
EXPERT_GU_S_BYTES: int = EXPERT_W1_S_BYTES + EXPERT_W3_S_BYTES        #    737,280
EXPERT_DN_W_BYTES: int = EXPERT_W2_W_BYTES                            #  5,898,240
EXPERT_DN_S_BYTES: int = EXPERT_W2_S_BYTES                            #    368,640
EXPERT_TOTAL_BYTES: int = (
    EXPERT_GU_W_BYTES + EXPERT_GU_S_BYTES + EXPERT_DN_W_BYTES + EXPERT_DN_S_BYTES
)  # 18,800,640

_OFF_W1_W: int = 0                                   #          0
_OFF_W3_W: int = _OFF_W1_W + EXPERT_W1_W_BYTES       #  5,898,240
_OFF_W1_S: int = _OFF_W3_W + EXPERT_W3_W_BYTES       # 11,796,480
_OFF_W3_S: int = _OFF_W1_S + EXPERT_W1_S_BYTES       # 12,165,120
_OFF_W2_W: int = _OFF_W3_S + EXPERT_W3_S_BYTES       # 12,533,760
_OFF_W2_S: int = _OFF_W2_W + EXPERT_W2_W_BYTES       # 18,432,000
_OFF_END: int = _OFF_W2_S + EXPERT_W2_S_BYTES        # 18,800,640

_OFF_GU_W: int = _OFF_W1_W
_OFF_GU_S: int = _OFF_W1_S
_OFF_DN_W: int = _OFF_W2_W
_OFF_DN_S: int = _OFF_W2_S

EXPERT_MXFP4_OFFSETS: Tuple[int, int, int, int, int, int, int] = (
    _OFF_W1_W,
    _OFF_W3_W,
    _OFF_W1_S,
    _OFF_W3_S,
    _OFF_W2_W,
    _OFF_W2_S,
    _OFF_END,
)
assert EXPERT_MXFP4_OFFSETS == (0, 5898240, 11796480, 12165120, 12533760, 18432000, 18800640)
assert EXPERT_TOTAL_BYTES == FMT_BYTES[FMT_MXFP4]


def _read_exact(fh: Any, mv: memoryview, label: str = "") -> None:
    """Looping `readinto` on an unbuffered file object to guarantee zero short reads."""
    total = len(mv)
    got = 0
    while got < total:
        n = fh.readinto(mv[got:])
        if not n:
            raise IOError(f"Short read{f' on {label}' if label else ''}: {got} != {total}")
        got += n


def _set_module_param_or_buf(model: nn.Module, dotted_name: str, tensor: torch.Tensor) -> None:
    parts = dotted_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    leaf = parts[-1]
    if leaf in parent._parameters:
        parent._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in parent._buffers:
        parent._buffers[leaf] = tensor
    else:
        raise KeyError(f"Neither param nor buffer: {dotted_name}")


class DualDriveShardIndex:
    """Zero-mmap read-only safetensors offset index supporting single-drive and dual-drive V4.1 layouts.

    Reads `model.safetensors.index.json` plus optional `DUAL_DRIVE_MANIFEST.json` (and/or an explicit
    `engram_dir` override) so backbone shards (`00001..00046`) and Engram shards (`00047..00048`)
    resolve transparently without modifying official checkpoint folders or committing OS pagefile mmap.
    """

    def __init__(
        self,
        model_dir: Path | str,
        engram_dir: Optional[Path | str] = None,
        manifest_path: Optional[Path | str] = None,
        require_all_shards: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self._explicit_engram_dir: Optional[Path] = Path(engram_dir) if engram_dir else None
        self.engram_dir: Optional[Path] = self._explicit_engram_dir
        self.manifest_data: Optional[Dict[str, Any]] = None
        self.engram_shards: Tuple[str, ...] = ()
        self._engram_shard_set: Set[str] = set()
        self._manifest_file_dirs: Dict[str, Path] = {}

        # Load optional DUAL_DRIVE_MANIFEST.json (never required for single-drive checkpoints)
        mp = Path(manifest_path) if manifest_path else (self.model_dir / "DUAL_DRIVE_MANIFEST.json")
        if mp.is_file():
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            self.manifest_data = manifest
            raw_engram_shards = manifest.get("engram_shards") or []
            self.engram_shards = tuple(str(s) for s in raw_engram_shards)
            self._engram_shard_set = set(self.engram_shards)
            if self.engram_dir is None and manifest.get("engram_dir") and not _is_unc_path_str(str(manifest["engram_dir"])):
                self.engram_dir = Path(manifest["engram_dir"])
            for entry in manifest.get("files") or ():
                rel = entry.get("path")
                ddir = entry.get("drive_dir")
                if rel and ddir and not _is_unc_path_str(str(ddir)):
                    self._manifest_file_dirs[str(rel)] = Path(ddir)

        idx_path = self.model_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing safetensors index: {idx_path}")
        idx_json = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = idx_json["weight_map"]
        self.shards: List[str] = sorted(set(weight_map.values()))
        self.shard_paths: Dict[str, Path] = {}
        self.missing_shards: List[str] = []

        # key -> (shard_name, abs_byte_offset, nbytes, shape, torch_dtype)
        self.meta: Dict[str, Tuple[str, int, int, Tuple[int, ...], torch.dtype]] = {}
        self.dtype_strs: Dict[str, str] = {}

        for fn in self.shards:
            try:
                p = self.resolve_shard_path(fn)
            except FileNotFoundError:
                if require_all_shards:
                    raise
                self.missing_shards.append(fn)
                continue
            with open(p, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                if hdr_len == 0 or hdr_len > _MAX_SAFETENSORS_HDR_BYTES:
                    raise ValueError(f"Invalid safetensors header length {hdr_len} in {fn}")
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            base = 8 + hdr_len
            for k, info in hdr.items():
                if k == "__metadata__":
                    continue
                s, e = info["data_offsets"]
                dt_str = str(info["dtype"])
                if dt_str not in ST_DTYPE_MAP:
                    raise ValueError(f"Unsupported safetensors dtype {dt_str!r} for tensor {k!r} in {fn}")
                self.meta[k] = (fn, base + int(s), int(e - s), tuple(int(d) for d in info["shape"]), ST_DTYPE_MAP[dt_str])
                self.dtype_strs[k] = dt_str

        self._tls = threading.local()
        self._all_fhs: List[Any] = []
        self._fh_lock = threading.Lock()

    def resolve_shard_path(self, shard_name: str) -> Path:
        """Resolve a shard filename to its read-only absolute Path across backbone & Engram drives."""
        cached = self.shard_paths.get(shard_name)
        if cached is not None:
            return cached
        if (
            not shard_name
            or "\\" in shard_name
            or shard_name.startswith("/")
            or Path(shard_name).is_absolute()
            or ".." in Path(shard_name).parts
        ):
            raise ValueError(f"Unsafe shard path in index/manifest: {shard_name!r}")

        candidates: List[Path] = []
        if self._explicit_engram_dir is not None and shard_name in self._engram_shard_set:
            candidates.append(self._explicit_engram_dir / shard_name)
        candidates.append(self.model_dir / shard_name)
        if self._explicit_engram_dir is not None and shard_name not in self._engram_shard_set:
            candidates.append(self._explicit_engram_dir / shard_name)
        mdir = self._manifest_file_dirs.get(shard_name)
        if mdir is not None:
            candidates.append(mdir / shard_name)
        if self.engram_dir is not None:
            candidates.append(self.engram_dir / shard_name)

        seen: Set[str] = set()
        for cand in candidates:
            key = str(cand)
            if key in seen:
                continue
            seen.add(key)
            try:
                if _is_unc_path_str(str(cand.resolve(strict=False))):
                    continue
            except OSError:
                continue
            if cand.is_file():
                self.shard_paths[shard_name] = cand
                return cand

        searched = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(f"Shard {shard_name!r} not found in any configured drive (searched: {searched})")

    def __contains__(self, tensor_name: str) -> bool:
        return tensor_name in self.meta

    def __len__(self) -> int:
        return len(self.meta)

    def has_tensor(self, tensor_name: str) -> bool:
        return tensor_name in self.meta

    def get_tensor_file_offset(self, tensor_name: str) -> Tuple[Path, int, Tuple[int, ...], str, int]:
        """Return `(shard_path, abs_byte_offset, shape, dtype_str, nbytes)` for direct OS/IOCP reads.

        Used directly by `V41EngramModule` to pass exact byte offsets (`w_off`, `s_off`) for L1 & L14
        Engram embedding tables straight to the C++ IOCP backend.
        """
        fn, abs_off, nbytes, shape, _ = self.meta[tensor_name]
        return self.resolve_shard_path(fn), int(abs_off), shape, self.dtype_strs[tensor_name], int(nbytes)

    def get_layer_shard_name(self, layer_idx: int) -> str:
        """Return the shard filename owning routed experts for `layer_idx` (`0..39`)."""
        key = f"layers.{int(layer_idx)}.ffn.experts.0.w1.weight"
        return self.meta[key][0]

    def get_layer_shard_path(self, layer_idx: int) -> Path:
        """Return the resolved Path of the shard owning routed experts for `layer_idx` (`0..39`)."""
        return self.resolve_shard_path(self.get_layer_shard_name(layer_idx))

    def _get_fh(self, shard_name: str) -> Any:
        fhs = getattr(self._tls, "fhs", None)
        if fhs is None:
            fhs = {}
            self._tls.fhs = fhs
        fh = fhs.get(shard_name)
        if fh is None or fh.closed:
            fh = open(self.resolve_shard_path(shard_name), "rb", buffering=0)
            fhs[shard_name] = fh
            with self._fh_lock:
                self._all_fhs.append(fh)
        return fh

    def read_tensor(self, tensor_name: str) -> torch.Tensor:
        """Zero-mmap read of any tensor across backbone or Engram shards into a CPU `torch.Tensor`."""
        fn, off, nb, shape, dt = self.meta[tensor_name]
        fh = self._get_fh(fn)
        fh.seek(off)
        buf = torch.empty((nb,), dtype=torch.uint8)
        _read_exact(fh, memoryview(buf.numpy()), label=tensor_name)
        return buf.view(dt).view(shape)

    def read_expert_mxfp4_into(self, layer_idx: int, expert_id: int, dst_mv: memoryview) -> None:
        """Zero-copy read of ONE V4.1 MXFP4 expert (`18,800,640 B`) directly into `dst_mv`.

        Exact contiguous layout expected by C++ MXFP4->Q2/Q3 transcoders and kernels:
          - [       0 :  5898240] w1.weight [2304, 2560] I8
          - [ 5898240 : 11796480] w3.weight [2304, 2560] I8
          - [11796480 : 12165120] w1.scale  [2304,  160] F8_E8M0
          - [12165120 : 12533760] w3.scale  [2304,  160] F8_E8M0
          - [12533760 : 18432000] w2.weight [5120, 1152] I8
          - [18432000 : 18800640] w2.scale  [5120,   72] F8_E8M0
        """
        li = int(layer_idx)
        ei = int(expert_id)
        if not (0 <= li < NUM_LAYERS):
            raise ValueError(f"layer_idx out of range [0, {NUM_LAYERS}): {li}")
        if not (0 <= ei < NUM_EXPERTS):
            raise ValueError(f"expert_id out of range [0, {NUM_EXPERTS}): {ei}")
        if len(dst_mv) != EXPERT_TOTAL_BYTES:
            raise ValueError(f"dst_mv length {len(dst_mv)} != expected {EXPERT_TOTAL_BYTES}")

        prefix = f"layers.{li}.ffn.experts.{ei}."
        m_w1 = self.meta[prefix + "w1.weight"]
        m_w2 = self.meta[prefix + "w2.weight"]
        m_w3 = self.meta[prefix + "w3.weight"]
        m_s1 = self.meta[prefix + "w1.scale"]
        m_s2 = self.meta[prefix + "w2.scale"]
        m_s3 = self.meta[prefix + "w3.scale"]

        if (
            m_w1[2] != EXPERT_W1_W_BYTES
            or m_w3[2] != EXPERT_W3_W_BYTES
            or m_s1[2] != EXPERT_W1_S_BYTES
            or m_s3[2] != EXPERT_W3_S_BYTES
            or m_w2[2] != EXPERT_W2_W_BYTES
            or m_s2[2] != EXPERT_W2_S_BYTES
        ):
            raise ValueError(
                f"Unexpected MXFP4 byte sizes for L{li}.E{ei}: "
                f"w1={m_w1[2]}, w3={m_w3[2]}, s1={m_s1[2]}, s3={m_s3[2]}, w2={m_w2[2]}, s2={m_s2[2]}"
            )

        # Read in ascending on-disk offset order (scales first, then weights; skips redundant seeks when contiguous)
        plan = (
            (m_s1, _OFF_W1_S, _OFF_W1_S + EXPERT_W1_S_BYTES, "w1.scale"),
            (m_s2, _OFF_W2_S, _OFF_W2_S + EXPERT_W2_S_BYTES, "w2.scale"),
            (m_s3, _OFF_W3_S, _OFF_W3_S + EXPERT_W3_S_BYTES, "w3.scale"),
            (m_w1, _OFF_W1_W, _OFF_W1_W + EXPERT_W1_W_BYTES, "w1.weight"),
            (m_w2, _OFF_W2_W, _OFF_W2_W + EXPERT_W2_W_BYTES, "w2.weight"),
            (m_w3, _OFF_W3_W, _OFF_W3_W + EXPERT_W3_W_BYTES, "w3.weight"),
        )
        cur_fn: Optional[str] = None
        cur_fh: Any = None
        cur_pos: int = -1
        for meta_item, dst_start, dst_end, tag in plan:
            fn, off, nb, _, _ = meta_item
            if fn != cur_fn:
                cur_fh = self._get_fh(fn)
                cur_fn = fn
                cur_pos = -1
            if off != cur_pos:
                cur_fh.seek(off)
            _read_exact(cur_fh, dst_mv[dst_start:dst_end], label=prefix + tag)
            cur_pos = off + nb

    def read_expert_mxfp4_raw(self, layer_idx: int, expert_id: int) -> bytes:
        """Read ONE V4.1 MXFP4 routed expert and return exact `18,800,640 B` contiguous `bytes`."""
        buf = bytearray(EXPERT_TOTAL_BYTES)
        self.read_expert_mxfp4_into(layer_idx, expert_id, memoryview(buf))
        return bytes(buf)

    def read_expert_bundle(
        self, layer_idx: int, expert_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-copy read of ONE 18.80 MB V4.1 MXFP4 expert as contiguous CPU tensor views:
        `(gate_up_w [4608,2560] int8, gate_up_s [4608,160] ue8m0, down_w [5120,1152] int8, down_s [5120,72] ue8m0)`."""
        flat = torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8)
        self.read_expert_mxfp4_into(layer_idx, expert_idx, memoryview(flat.numpy()))
        gu_w = flat[_OFF_GU_W:_OFF_GU_S].view(torch.int8).view(2 * D_INTER, D_HIDDEN // 2)
        gu_s = flat[_OFF_GU_S:_OFF_DN_W].view(_E8M0_DTYPE).view(2 * D_INTER, D_HIDDEN // 32)
        dn_w = flat[_OFF_DN_W:_OFF_DN_S].view(torch.int8).view(D_HIDDEN, D_INTER // 2)
        dn_s = flat[_OFF_DN_S:_OFF_END].view(_E8M0_DTYPE).view(D_HIDDEN, D_INTER // 32)
        return gu_w, gu_s, dn_w, dn_s

    def close(self) -> None:
        with self._fh_lock:
            for fh in self._all_fhs:
                try:
                    fh.close()
                except Exception:
                    pass
            self._all_fhs.clear()
        fhs = getattr(self._tls, "fhs", None)
        if fhs is not None:
            fhs.clear()

    def __enter__(self) -> "DualDriveShardIndex":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# Canonical backward-compatibility alias
ZeroMMapShardIndex = DualDriveShardIndex


def read_packed_expert_flat(
    shard_idx: DualDriveShardIndex,
    layer_idx: int,
    expert_idx: int,
    dst_flat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-copy direct-IO read of ONE 18,800,640 B V4.1 MXFP4 expert into a contiguous `uint8` CPU tensor
    (or directly into a pre-allocated reusable buffer `dst_flat`)."""
    flat = dst_flat if dst_flat is not None else torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8)
    if int(flat.numel()) != EXPERT_TOTAL_BYTES or flat.dtype != torch.uint8:
        raise ValueError(
            f"dst_flat must be contiguous uint8[{EXPERT_TOTAL_BYTES}], got {flat.dtype}{tuple(flat.shape)}"
        )
    shard_idx.read_expert_mxfp4_into(layer_idx, expert_idx, memoryview(flat.numpy()))
    return flat


class CPUShadowEmbedding(nn.Module):
    """Keeps the 129,280 x 5,120 BF16 `embed.weight` (1.233 GiB) on CPU pinned/paged RAM;
    returns `(..., 5120)` BF16 directly on `target_device`."""

    def __init__(
        self,
        weight_cpu: torch.Tensor,
        target_device: Optional[torch.device] = None,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()
        if weight_cpu.device.type != "cpu":
            weight_cpu = weight_cpu.detach().cpu()
        if pin_memory and torch.cuda.is_available() and not weight_cpu.is_pinned():
            weight_cpu = weight_cpu.pin_memory()
        self.weight = nn.Parameter(weight_cpu, requires_grad=False)
        self.num_embeddings: int = int(weight_cpu.shape[0])
        self.embedding_dim: int = int(weight_cpu.shape[1])
        self.target_device: Optional[torch.device] = target_device

    @classmethod
    def from_shard_index(
        cls,
        shard_idx: DualDriveShardIndex,
        target_device: Optional[torch.device] = None,
        tensor_name: str = "embed.weight",
        pin_memory: bool = False,
    ) -> "CPUShadowEmbedding":
        weight_cpu = shard_idx.read_tensor(tensor_name)
        if tuple(weight_cpu.shape) != (VOCAB_SIZE, D_HIDDEN):
            raise ValueError(
                f"Expected embed.weight shape ({VOCAB_SIZE}, {D_HIDDEN}), got {tuple(weight_cpu.shape)}"
            )
        return cls(weight_cpu=weight_cpu, target_device=target_device, pin_memory=pin_memory)

    @property
    def nbytes(self) -> int:
        return int(self.weight.numel() * self.weight.element_size())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids_cpu = input_ids if input_ids.device.type == "cpu" else input_ids.cpu()
        out_cpu = F.embedding(ids_cpu, self.weight)
        dev = self.target_device if self.target_device is not None else input_ids.device
        if dev.type == "cpu":
            return out_cpu
        return out_cpu.to(dev, non_blocking=True)


class TurboProfiler:
    """Lightweight CUDA-event profiler collecting GPU-side breakdowns with near-zero CPU stall."""

    def __init__(self) -> None:
        self.enabled: bool = False
        self.reset()

    def reset(self) -> None:
        self.layer_dma_ev: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.layer_wait_ev: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.exp_dma_ev: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.exp_cmp_ev: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.exp_wall_sec: float = 0.0
        self.cpu_stage_sec: float = 0.0
        self.layer_host_sec: float = 0.0

    def summarize(self, total_decode_sec: float, disk_sec: float) -> Dict[str, float]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        layer_dma_s = sum(a.elapsed_time(b) for a, b in self.layer_dma_ev) / 1000.0
        layer_wait_s = sum(a.elapsed_time(b) for a, b in self.layer_wait_ev) / 1000.0
        exp_dma_s = sum(a.elapsed_time(b) for a, b in self.exp_dma_ev) / 1000.0
        exp_cmp_s = sum(a.elapsed_time(b) for a, b in self.exp_cmp_ev) / 1000.0
        attn_other_s = max(0.0, total_decode_sec - self.exp_wall_sec - layer_wait_s)
        return {
            "total_decode_sec": round(total_decode_sec, 4),
            "stream_layer_dma_sec": round(layer_dma_s, 4),
            "stream_layer_wait_sec": round(layer_wait_s, 4),
            "expert_h2d_dma_sec": round(exp_dma_s, 4),
            "expert_cpu_stage_sec": round(self.cpu_stage_sec, 4),
            "expert_cmp_gpu_sec": round(exp_cmp_s, 4),
            "expert_wall_total_sec": round(self.exp_wall_sec, 4),
            "disk_read_sec": round(disk_sec, 4),
            "attn_shared_other_sec": round(attn_other_s, 4),
        }


class BatchedDynamicAlphaKController:
    """V4.1 zero-sync router controller (40 MoE layers, 384 experts/layer, 0 hash layers).

    Matches official DeepSeek-V4.1-Flash `Gate` math:
      - `scores = torch.sqrt(F.softplus(logits.float()))` (optionally divided by `gate_temp`)
      - `noaux_tc` flat Top-6 selection via `scores + gate.bias` (or `gate.bias_vl` on image spans)
      - Routing weights from unbiased `scores`, L1-normalized with `+ 1e-20`, scaled by `1.5`
      - Per-slot isolated dynamic-k state (`k in {3, 4, 6}`) protecting edge layers `li <= 2 or li >= 38`
    """

    def __init__(
        self,
        gpu: Optional[torch.device] = None,
        max_slots: int = 8,
        num_experts: int = NUM_EXPERTS,
        num_layers: int = NUM_LAYERS,
        routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
    ) -> None:
        self.gpu: torch.device = gpu if gpu is not None else torch.device("cpu")
        self.max_slots = int(max_slots)
        self.num_experts = int(num_experts)
        self.num_layers = int(num_layers)
        self.routed_scaling_factor = float(routed_scaling_factor)

        self.allowed_masks: Optional[Dict[int, torch.Tensor]] = None
        self.fixed_k: int = TOP_K_OFFICIAL
        self.dynamic_enabled: bool = False
        self.tau_r3: float = 0.65
        self.tau_r4: float = 0.80
        self.alpha_early_guard: float = 0.15
        self.protect_edge_layers: bool = True

        # Per-slot isolated entropy state (L0 -> L12 slope guards L21..L39)
        self._slot_h0: List[float] = [0.0] * self.max_slots
        self._slot_alpha_high: List[bool] = [False] * self.max_slots
        self.k_counts: Dict[int, int] = {3: 0, 4: 0, 6: 0}

    def clear_mask(self) -> None:
        self.allowed_masks = None

    def set_mask_lists(self, allowed_by_layer: Dict[int, Sequence[int]]) -> None:
        masks: Dict[int, torch.Tensor] = {}
        for l, eids in allowed_by_layer.items():
            m = torch.zeros((self.num_experts,), dtype=torch.bool, device=self.gpu)
            for e in eids:
                ei = int(e)
                if 0 <= ei < self.num_experts:
                    m[ei] = True
            masks[int(l)] = m
        self.allowed_masks = masks

    def set_k_act(self, k: int) -> None:
        ki = int(k)
        if not (1 <= ki <= TOP_K_OFFICIAL):
            raise ValueError(f"k_act must be in [1, {TOP_K_OFFICIAL}], got {ki}")
        self.dynamic_enabled = False
        self.fixed_k = ki

    def set_fixed_k(self, k: int) -> None:
        self.set_k_act(k)

    def set_dynamic_k(
        self,
        tau_r3: float,
        tau_r4: float,
        alpha_guard: float = 0.15,
        protect_edges: bool = True,
    ) -> None:
        self.dynamic_enabled = True
        self.tau_r3 = float(tau_r3)
        self.tau_r4 = float(tau_r4)
        self.alpha_early_guard = float(alpha_guard)
        self.protect_edge_layers = bool(protect_edges)
        self.reset_k_counts()

    def reset_k_counts(self) -> None:
        self.k_counts = {3: 0, 4: 0, 6: 0}

    def k_stats(self) -> Dict[str, Any]:
        tot = sum(self.k_counts.values())
        if tot == 0:
            return {"avg_k": float(self.fixed_k), "pct_k3": 0.0, "pct_k4": 0.0, "pct_k6": 100.0}
        avg_k = (3 * self.k_counts[3] + 4 * self.k_counts[4] + 6 * self.k_counts[6]) / float(tot)
        return {
            "avg_k": round(avg_k, 3),
            "pct_k3": round(100.0 * self.k_counts[3] / tot, 1),
            "pct_k4": round(100.0 * self.k_counts[4] / tot, 1),
            "pct_k6": round(100.0 * self.k_counts[6] / tot, 1),
        }

    @staticmethod
    def score_logits(logits: torch.Tensor, gate_temp: float = 1.0) -> torch.Tensor:
        """Official DeepSeek-V4.1 `sqrt(softplus(logits))` router scoring in FP32."""
        x = logits.float()
        if gate_temp != 1.0:
            x = x / float(gate_temp)
        return torch.sqrt(F.softplus(x))

    @staticmethod
    def _is_edge_layer(li: int) -> bool:
        return li <= 2 or li >= (NUM_LAYERS - 2)  # L0, L1, L2, L38, L39

    def gpu_topk6_raw(
        self,
        li: int,
        gate: nn.Module,
        normed_f: torch.Tensor,
        image_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute masked flat Top-6 indices `[S, k_top]` and unbiased `sqrt(softplus)` scores `[S, k_top]`.

        Uses `gate.bias` (native V4.1 parameter name; optional `gate.bias_vl` when `image_mask` is given).
        Uses per-slot `F.linear` for `1 < S <= 8` to preserve exact S=1 == S=2..8 bit-invariance.
        """
        S = int(normed_f.shape[1]) if normed_f.ndim >= 3 else int(normed_f.shape[0])
        k_top = TOP_K_OFFICIAL if self.dynamic_enabled else int(self.fixed_k)
        need_sort = self.dynamic_enabled
        m = self.allowed_masks.get(int(li)) if self.allowed_masks is not None else None

        hidden_dim = int(getattr(gate, "hidden_dim", getattr(gate, "dim", D_HIDDEN)))
        gate_temp = float(getattr(gate, "gate_temp", 1.0))
        w_f32 = gate.weight.float()
        bias = gate.bias.float()
        bias_vl = getattr(gate, "bias_vl", None)
        if bias_vl is not None:
            bias_vl = bias_vl.float()

        def _score_one(flat_x: torch.Tensor, im_slice: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
            logits = F.linear(flat_x.float(), w_f32)
            scores = self.score_logits(logits, gate_temp=gate_temp)
            b_use = bias
            if im_slice is not None and bias_vl is not None:
                b_use = torch.where(im_slice.reshape(-1, 1), bias_vl, bias)
            sel = scores + b_use
            if m is not None:
                sel = sel.masked_fill(~m.to(sel.device).unsqueeze(0), -1e9)
            idx = torch.topk(sel, k_top, dim=-1, sorted=need_sort).indices
            sc = scores.gather(1, idx)
            return idx, sc

        if normed_f.ndim >= 3 and 1 < S <= 8:
            idx_l, sc_l = [], []
            for si in range(S):
                flat = normed_f[:, si : si + 1].reshape(-1, hidden_dim)
                im_sl = image_mask[:, si : si + 1] if (image_mask is not None and image_mask.ndim >= 2) else None
                idx, sc = _score_one(flat, im_sl)
                idx_l.append(idx)
                sc_l.append(sc)
            return torch.cat(idx_l, dim=0), torch.cat(sc_l, dim=0)

        flat = normed_f.reshape(-1, hidden_dim)
        return _score_one(flat, image_mask)

    def select_and_build_csr(
        self,
        li: int,
        S: int,
        idx_2d: List[List[int]],
        raw_sc_2d: List[List[float]],
        num_experts: int = NUM_EXPERTS,
        routed_scaling_factor: Optional[float] = None,
        record_k_stats: bool = True,
    ) -> Tuple[List[int], Dict[int, List[Tuple[int, float]]]]:
        """CPU-side per-slot dynamic-k selection + L1 weight renormalization (`* 1.5`) + ascending CSR build."""
        r_scale = self.routed_scaling_factor if routed_scaling_factor is None else float(routed_scaling_factor)
        by_eid: Dict[int, List[Tuple[int, float]]] = {}

        if not self.dynamic_enabled:
            for si in range(S):
                row_e = idx_2d[si]
                row_s = raw_sc_2d[si]
                denom = sum(row_s) + 1e-20
                scale = r_scale / denom
                for sk in range(len(row_e)):
                    e = row_e[sk]
                    if 0 <= e < num_experts:
                        by_eid.setdefault(e, []).append((si, row_s[sk] * scale))
            return sorted(by_eid.keys()), by_eid

        # Dynamic-k with strict per-slot state isolation across all 40 MoE layers (L0..L39)
        if S > len(self._slot_h0):
            grow = S - len(self._slot_h0)
            self._slot_h0.extend([0.0] * grow)
            self._slot_alpha_high.extend([False] * grow)

        for si in range(S):
            row_e = idx_2d[si]
            row_s = raw_sc_2d[si]
            tot6 = sum(row_s) + 1e-12

            if li == 0:
                self._slot_alpha_high[si] = False
                h0 = 0.0
                for v in row_s:
                    p = v / tot6
                    h0 -= p * math.log(p + 1e-12)
                self._slot_h0[si] = h0
            elif li == 12:
                h12 = 0.0
                for v in row_s:
                    p = v / tot6
                    h12 -= p * math.log(p + 1e-12)
                self._slot_alpha_high[si] = ((h12 - self._slot_h0[si]) / 12.0) > self.alpha_early_guard

            if self.protect_edge_layers and self._is_edge_layer(li):
                k_use = min(TOP_K_OFFICIAL, len(row_e))
            elif self._slot_alpha_high[si] and li >= 21:
                k_use = min(TOP_K_OFFICIAL, len(row_e))
            else:
                r3 = (row_s[0] + row_s[1] + row_s[2]) / tot6
                if r3 >= self.tau_r3:
                    k_use = 3
                else:
                    r4 = (row_s[0] + row_s[1] + row_s[2] + row_s[3]) / tot6
                    k_use = 4 if r4 >= self.tau_r4 else min(TOP_K_OFFICIAL, len(row_e))

            if record_k_stats and S == 1:
                self.k_counts[k_use] = self.k_counts.get(k_use, 0) + 1

            denom = sum(row_s[:k_use]) + 1e-20
            scale = r_scale / denom
            for sk in range(k_use):
                e = row_e[sk]
                if 0 <= e < num_experts:
                    by_eid.setdefault(e, []).append((si, row_s[sk] * scale))

        return sorted(by_eid.keys()), by_eid


class CausalQuantV14ExpertCache:
    """Base CPU expert cache for 40-layer, 384-expert DeepSeek-V4.1-Flash (0 hash layers).

    Supports `MXFP4 / Q3_G64 / Q2_G64 / Q2_G128` using exact V4.1 `FMT_BYTES` from `formats.py`.
    """

    def __init__(
        self,
        shard_index: DualDriveShardIndex,
        cpu_engine: Any,
        max_experts: int = 2007,
        num_io_workers: int = 8,
        scheme_name: str = "V41_EDGE5_Q3_MID35_Q2",
    ) -> None:
        self.idx = shard_index
        self.cpu_engine = cpu_engine
        self.max_experts = int(max_experts)
        self.pool = ThreadPoolExecutor(max_workers=int(num_io_workers))

        self.layer_fmt_map: Dict[int, int] = build_v41_fmt_map(scheme_name, num_layers=NUM_LAYERS)
        self.cache: OrderedDict[Tuple[int, int], Tuple[torch.Tensor, int]] = OrderedDict()
        self.protected_keys: Set[Tuple[int, int]] = set()
        self.stat_requests: int = 0
        self.stat_misses: int = 0
        self.stat_moe_misses: int = 0

    def reset_stats(self) -> None:
        self.stat_requests = 0
        self.stat_misses = 0
        self.stat_moe_misses = 0

    def sync_ptrs_to_engine(self, new_engine: Any) -> None:
        self.cpu_engine = new_engine
        new_engine.clear_experts()
        for (li, eid), (buf, fmt) in self.cache.items():
            new_engine.register_expert(li, eid, int(buf.data_ptr()), int(fmt))

    def clear_ram_cache(self) -> None:
        if self.cpu_engine is not None and hasattr(self.cpu_engine, "clear_experts"):
            self.cpu_engine.clear_experts()
        self.cache.clear()
        self.protected_keys.clear()
        gc.collect()

    def evict_layer(self, layer_idx: int) -> int:
        li = int(layer_idx)
        keys = [k for k in self.cache.keys() if k[0] == li]
        for k in keys:
            self.cpu_engine.evict_expert(k[0], k[1])
            self.cache.pop(k, None)
            self.protected_keys.discard(k)
        return len(keys)

    def _evict_if_needed(self) -> None:
        while len(self.cache) >= self.max_experts and len(self.cache) > 0:
            victim = None
            for k in self.cache.keys():
                if k not in self.protected_keys:
                    victim = k
                    break
            if victim is None:
                victim = next(iter(self.cache.keys()))
            self.cpu_engine.evict_expert(victim[0], victim[1])
            self.cache.pop(victim, None)

    def _read_and_transcode_one(self, li: int, eid: int, target_fmt: int) -> Tuple[int, int, torch.Tensor, int]:
        raw = read_packed_expert_flat(self.idx, li, eid)
        dst = self.cpu_engine.transcode_expert(raw, target_fmt)
        del raw
        return li, eid, dst, target_fmt

    def read_q3_buffers_for_gpu_upload(self, li: int, eids: Sequence[int]) -> List[torch.Tensor]:
        """Obtain `Q3_G64` CPU buffers for uploading a layer to GPU (reuses cached Q3 when present)."""
        out: List[Optional[torch.Tensor]] = [None] * len(eids)
        missing_pos: List[Tuple[int, int]] = []
        for pos, eid in enumerate(eids):
            key = (int(li), int(eid))
            entry = self.cache.get(key)
            if entry is not None and entry[1] == FMT_Q3_G64:
                out[pos] = entry[0]
            else:
                missing_pos.append((pos, int(eid)))
        if missing_pos:
            fetched = list(
                self.pool.map(lambda it: self._read_and_transcode_one(int(li), it[1], FMT_Q3_G64), missing_pos)
            )
            for (pos, _), (_, _, buf, _) in zip(missing_pos, fetched):
                out[pos] = buf
            del fetched
        return [b for b in out if b is not None]

    def fetch_layer_experts(self, layer_idx: int, expert_ids: Sequence[int]) -> Dict[int, Tuple[torch.Tensor, int]]:
        li = int(layer_idx)
        target_fmt = int(self.layer_fmt_map.get(li, FMT_Q3_G64 if li in EDGE_Q3_LAYERS else FMT_Q2_G64))
        missing: List[int] = []
        for e in expert_ids:
            ei = int(e)
            self.stat_requests += 1
            key = (li, ei)
            if key not in self.cache:
                missing.append(ei)
            else:
                self.cache.move_to_end(key)

        if missing:
            uniq = sorted(set(missing))
            n_miss = len(uniq)
            self.stat_misses += n_miss
            self.stat_moe_misses += n_miss
            fetched = list(self.pool.map(lambda e: self._read_and_transcode_one(li, e, target_fmt), uniq))
            for f_li, eid, buf, fmt in fetched:
                self._evict_if_needed()
                self.cache[(f_li, eid)] = (buf, fmt)
                self.cpu_engine.register_expert(f_li, eid, int(buf.data_ptr()), fmt)

        return {int(e): self.cache[(li, int(e))] for e in expert_ids}

    def preload_causal_domain(
        self,
        moe_pairs: Sequence[Tuple[int, int]],
        hash_pairs: Sequence[Tuple[int, int]] = (),
        layer_fmt_map: Optional[Dict[int, int]] = None,
        evict_unlisted: bool = True,
    ) -> Dict[str, Any]:
        """Preload `(layer_idx, expert_id)` pairs into CPU RAM (`hash_pairs` kept as no-op kwarg)."""
        _ = hash_pairs  # V4.1 has zero hash layers
        t0 = time.perf_counter()
        if layer_fmt_map is not None:
            self.layer_fmt_map = {int(k): int(v) for k, v in layer_fmt_map.items()}
        want_moe = {(int(li), int(e)): int(self.layer_fmt_map[int(li)]) for li, e in moe_pairs}

        stale: List[Tuple[int, int]] = []
        for k, (_, cur_fmt) in list(self.cache.items()):
            if evict_unlisted:
                if want_moe.get(k, -1) != cur_fmt:
                    stale.append(k)
            else:
                tgt_fmt = int(self.layer_fmt_map.get(k[0], cur_fmt))
                if tgt_fmt != cur_fmt:
                    stale.append(k)
        for k in stale:
            self.cpu_engine.evict_expert(k[0], k[1])
            self.cache.pop(k, None)
            self.protected_keys.discard(k)
        if stale:
            gc.collect()

        self.max_experts = max(self.max_experts, len(want_moe) + 32)
        for k in self.cache.keys():
            if k in want_moe:
                self.protected_keys.add(k)
            else:
                self.protected_keys.discard(k)

        to_load: List[Tuple[int, int, int]] = [
            (li, e, fmt) for (li, e), fmt in want_moe.items() if (li, e) not in self.cache
        ]

        chunk_sz = 64
        for off in range(0, len(to_load), chunk_sz):
            sub = to_load[off : off + chunk_sz]
            fetched = list(self.pool.map(lambda it: self._read_and_transcode_one(it[0], it[1], it[2]), sub))
            for li, eid, buf, fmt in fetched:
                self._evict_if_needed()
                key = (li, eid)
                self.cache[key] = (buf, fmt)
                self.protected_keys.add(key)
                self.cpu_engine.register_expert(li, eid, int(buf.data_ptr()), fmt)
            del fetched

        fmt_counts = {FMT_MXFP4: 0, FMT_Q3_G64: 0, FMT_Q2_G64: 0, FMT_Q2_G128: 0}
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
            "counts_by_fmt": {FMT_NAMES_V14[k]: v for k, v in fmt_counts.items() if v > 0},
            "expert_bytes_gb": round(tot_bytes / (1024**3), 3),
            "rss_gb": round(psutil.Process().memory_info().rss / (1024**3), 2),
        }


__all__ = [
    "BatchedDynamicAlphaKController",
    "CPUShadowEmbedding",
    "CausalQuantV14ExpertCache",
    "DualDriveShardIndex",
    "EXPERT_DN_S_BYTES",
    "EXPERT_DN_W_BYTES",
    "EXPERT_GU_S_BYTES",
    "EXPERT_GU_W_BYTES",
    "EXPERT_MXFP4_OFFSETS",
    "EXPERT_TOTAL_BYTES",
    "EXPERT_W1_S_BYTES",
    "EXPERT_W1_W_BYTES",
    "EXPERT_W2_S_BYTES",
    "EXPERT_W2_W_BYTES",
    "EXPERT_W3_S_BYTES",
    "EXPERT_W3_W_BYTES",
    "FMT_BYTES_V14",
    "FMT_NAMES_V14",
    "ST_DTYPE_MAP",
    "TurboProfiler",
    "ZeroMMapShardIndex",
    "read_packed_expert_flat",
]
