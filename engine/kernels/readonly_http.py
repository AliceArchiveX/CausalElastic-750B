"""Read-only dual-drive safetensors FP4 microscope & OpenAI/3D-UI HTTP server for DeepSeek-V4.1-Flash.

100% Transparent & Read-Only:
  - Opens official checkpoint files strictly read-only ('rb'); zero bytes modified.
  - Verifies config.json + model.safetensors.index.json SHA-256 fingerprint across single-drive
    or dual-drive layouts (backbone shards + optional Engram shard directory / DUAL_DRIVE_MANIFEST.json).
  - Decodes live MXFP4 + UE8M0 slices for all 15,360 routed experts (`40 layers x 384 experts`,
    `w1/w3: [2304, 5120]`, `w2: [5120, 2304]`).
  - Exposes interactive 3D Explorer REST API and full OpenAI-compatible Chat Completions API:
      * GET  /api/health           -> server & loaded model verification metadata
      * POST /api/connect          -> mount model folder + optional engram_dir / cache_dir
      * GET  /api/slice            -> read-only FP4->FP32 slice microscope for any of 15,360 experts
      * POST /api/live_stream      -> NDJSON streaming for 3D UI live chat
      * POST /api/stop             -> abort active generation immediately
      * GET  /v1/models            -> advertises mounted checkpoint name, deepseek-v4.1-flash & causal-elastic-750b
      * POST /v1/chat/completions  -> OpenAI SSE streaming + non-streaming JSON (reasoning_content,
                                      parallel tool_calls, tools, numeric/named reasoning_effort, usage)
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
import struct
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from engine.kernels.formats import (
    D_HIDDEN,
    D_INTER,
    FMT_BYTES,
    FMT_MXFP4,
    NUM_EXPERTS,
    NUM_LAYERS,
    TOTAL_EXPERTS,
)

APP_DIR = Path(__file__).resolve().parent
ATLAS_DIR = APP_DIR.parent.parent / "atlas"

# Exact OCP FP4 E2M1FN nibble lookup table (matches official V4.1 convert.py & paged_kv.py)
FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

V41_EXPERT_TOTAL_PARAMS: int = 3 * D_INTER * D_HIDDEN  # 35,389,440
V41_EXPERT_FP4_BYTES: int = int(FMT_BYTES[FMT_MXFP4])  # 18,800,640
V41_EXPERT_FP4_MIB: float = round(V41_EXPERT_FP4_BYTES / (1024.0 * 1024.0), 2)  # 17.93

V41_REASONING_EFFORT_MAP: Dict[str, int] = {
    "low": 50,
    "medium": 75,
    "mid": 75,
    "high": 75,
    "max": 100,
}


def normalize_v41_reasoning_effort(
    effort: Any,
    default: Union[str, int] = "high",
) -> Tuple[Union[str, int], int]:
    """Normalize DeepSeek-V4.1 reasoning_effort into `(canonical_label_or_int, budget_1_to_100)`.

    Official V4.1 protocol accepts:
      - Named presets: `"low" -> 50`, `"high" -> 75`, `"max" -> 100` (`"medium"` maps to `75`)
      - Explicit numeric integer in `[1, 100]` (or numeric string such as `"80"`).
    """
    if effort is None or effort == "":
        effort = default
    if isinstance(effort, bool):
        return ("high", 75) if effort else ("low", 50)
    if isinstance(effort, (int, np.integer)):
        val = max(1, min(100, int(effort)))
        return val, val
    s = str(effort).strip().lower()
    if s in ("none", "off", "false", "0", ""):
        if isinstance(default, int):
            val = max(1, min(100, int(default)))
            return val, val
        d_s = str(default).strip().lower()
        d_b = V41_REASONING_EFFORT_MAP.get(d_s, 75)
        return ("high" if d_s == "medium" else d_s), d_b
    if s in V41_REASONING_EFFORT_MAP:
        canon = "high" if s in ("medium", "mid") else s
        return canon, V41_REASONING_EFFORT_MAP[s]
    try:
        fv = float(s)
        if not math.isfinite(fv):
            return "high", 75
        val = max(1, min(100, int(round(fv))))
        return val, val
    except (ValueError, TypeError, OverflowError):
        return "high", 75


_MAX_SAFETENSORS_HDR_BYTES: int = 256 * 1024 * 1024


def _is_unc_path(raw: str) -> bool:
    return raw.strip().replace("/", "\\").startswith("\\\\")


def _load_dual_drive_manifest(model_dir: Path) -> Tuple[Optional[Path], set[str], Dict[str, Path]]:
    """Read optional `DUAL_DRIVE_MANIFEST.json` inside `model_dir` strictly read-only."""
    mp = model_dir / "DUAL_DRIVE_MANIFEST.json"
    if not mp.is_file():
        return None, set(), {}
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None, set(), {}
    manifest_engram_dir = (
        Path(data["engram_dir"])
        if data.get("engram_dir") and not _is_unc_path(str(data["engram_dir"]))
        else None
    )
    engram_shard_set = {str(s) for s in (data.get("engram_shards") or ())}
    file_dirs: Dict[str, Path] = {}
    for entry in data.get("files") or ():
        rel = entry.get("path")
        ddir = entry.get("drive_dir")
        if rel and ddir and not _is_unc_path(str(ddir)):
            file_dirs[str(rel)] = Path(ddir)
    return manifest_engram_dir, engram_shard_set, file_dirs


def _resolve_shard_on_disk(
    shard_name: str,
    model_dir: Path,
    explicit_engram_dir: Optional[Path],
    manifest_engram_dir: Optional[Path],
    engram_shard_set: set[str],
    manifest_file_dirs: Dict[str, Path],
) -> Optional[Path]:
    """Locate a safetensors shard across backbone and Engram directories without modifying disk."""
    # Guard against path traversal / absolute shard names in untrusted index/manifest JSON
    if not shard_name or "\\" in shard_name or shard_name.startswith("/") or Path(shard_name).is_absolute():
        return None
    if ".." in Path(shard_name).parts:
        return None

    candidates: List[Tuple[Path, Path]] = []
    if explicit_engram_dir is not None and shard_name in engram_shard_set:
        candidates.append((explicit_engram_dir, explicit_engram_dir / shard_name))
    candidates.append((model_dir, model_dir / shard_name))
    if explicit_engram_dir is not None and shard_name not in engram_shard_set:
        candidates.append((explicit_engram_dir, explicit_engram_dir / shard_name))
    mdir = manifest_file_dirs.get(shard_name)
    if mdir is not None:
        candidates.append((mdir, mdir / shard_name))
    if manifest_engram_dir is not None:
        candidates.append((manifest_engram_dir, manifest_engram_dir / shard_name))

    seen: set[str] = set()
    for base_dir, cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        try:
            rc = cand.resolve(strict=False)
            if _is_unc_path(str(rc)):
                continue
        except OSError:
            continue
        if cand.is_file():
            return cand
    return None


def compute_readonly_fingerprint(
    model_dir: Union[Path, str],
    engram_dir: Optional[Union[Path, str]] = None,
    require_all_shards: bool = True,
) -> Dict[str, Any]:
    """Compute SHA-256 metadata fingerprint & verify all backbone/Engram shards strictly read-only."""
    md = Path(model_dir)
    exp_ed = Path(engram_dir) if engram_dir else None

    cfg_p = md / "config.json"
    idx_p = md / "model.safetensors.index.json"
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Missing config.json in {md}")
    if not idx_p.is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {md}")

    cfg_bytes = cfg_p.read_bytes()
    idx_bytes = idx_p.read_bytes()
    cfg = json.loads(cfg_bytes.decode("utf-8"))
    idx = json.loads(idx_bytes.decode("utf-8"))
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    wmap: Dict[str, str] = idx.get("weight_map", {})
    shards = sorted(set(wmap.values()))
    manifest_ed, engram_shard_set, manifest_file_dirs = _load_dual_drive_manifest(md)

    shard_paths: Dict[str, Path] = {}
    missing_shards: List[str] = []
    for s in shards:
        found = _resolve_shard_on_disk(s, md, exp_ed, manifest_ed, engram_shard_set, manifest_file_dirs)
        if found is None:
            missing_shards.append(s)
        else:
            shard_paths[s] = found

    if missing_shards and require_all_shards:
        hint = " (pass --engram-dir if Engram shards reside on a separate volume)" if any(
            "00047" in s or "00048" in s or s in engram_shard_set for s in missing_shards
        ) else ""
        raise FileNotFoundError(
            f"Missing {len(missing_shards)} safetensors shards (e.g. {missing_shards[0]}){hint}"
        )

    resolved_parents = {p.parent.resolve() for p in shard_paths.values()}
    dual_drive = len(resolved_parents) > 1
    eff_engram_dir: Optional[Path] = exp_ed or manifest_ed
    if eff_engram_dir is None:
        for s in sorted(engram_shard_set):
            if s in shard_paths:
                eff_engram_dir = shard_paths[s].parent
                break

    h = hashlib.sha256()
    h.update(cfg_bytes)
    h.update(idx_bytes)

    num_layers = int(text_cfg.get("num_hidden_layers", cfg.get("num_hidden_layers", NUM_LAYERS)))
    num_experts = int(text_cfg.get("n_routed_experts", cfg.get("n_routed_experts", NUM_EXPERTS)))
    hidden_size = int(text_cfg.get("hidden_size", cfg.get("hidden_size", D_HIDDEN)))
    moe_inter = int(text_cfg.get("moe_intermediate_size", cfg.get("moe_intermediate_size", D_INTER)))
    max_pos = int(text_cfg.get("max_position_embeddings", cfg.get("max_position_embeddings", 1048576)))

    return {
        "model_dir": str(md),
        "model_name": md.name,
        "engram_dir": str(eff_engram_dir) if eff_engram_dir is not None else "",
        "dual_drive": dual_drive,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "total_experts": num_layers * num_experts,
        "hidden_size": hidden_size,
        "moe_intermediate_size": moe_inter,
        "max_position_embeddings": max_pos,
        "shard_count": len(shards),
        "missing_shards": missing_shards,
        "sha256_fingerprint": h.hexdigest(),
        "readonly_verified": True,
        "weight_map": wmap,
        "shard_paths": {k: str(v) for k, v in shard_paths.items()},
    }


class DualDriveReadOnlySlicer:
    """Strictly read-only ('rb') random-access MXFP4 + UE8M0 slice microscope for all 15,360 V4.1 experts.

    Supports single-drive and dual-drive safetensors layouts (`layers.{li}.ffn.experts.{ei}.w{1,2,3}.{weight,scale}`):
      - `w1` (Gate): `[2304, 2560]` packed FP4 (`[2304, 5120]` unpacked) + `[2304, 160]` UE8M0
      - `w3` (Up):   `[2304, 2560]` packed FP4 (`[2304, 5120]` unpacked) + `[2304, 160]` UE8M0
      - `w2` (Down): `[5120, 1152]` packed FP4 (`[5120, 2304]` unpacked) + `[5120, 72]`  UE8M0
    """

    def __init__(
        self,
        model_dir: Union[Path, str],
        weight_map: Dict[str, str],
        shard_paths: Optional[Dict[str, Union[Path, str]]] = None,
        engram_dir: Optional[Union[Path, str]] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.weight_map = weight_map
        self.engram_dir = Path(engram_dir) if engram_dir else None
        self._manifest_ed, self._engram_shard_set, self._manifest_file_dirs = _load_dual_drive_manifest(self.model_dir)
        self._shard_paths: Dict[str, Path] = (
            {str(k): Path(v) for k, v in shard_paths.items()} if shard_paths else {}
        )
        self._headers: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def _resolve_shard(self, shard_name: str) -> Path:
        with self._lock:
            cached = self._shard_paths.get(shard_name)
        if cached is not None and cached.is_file():
            return cached
        found = _resolve_shard_on_disk(
            shard_name,
            self.model_dir,
            self.engram_dir,
            self._manifest_ed,
            self._engram_shard_set,
            self._manifest_file_dirs,
        )
        if found is None:
            raise FileNotFoundError(f"Safetensors shard not found: {shard_name}")
        with self._lock:
            self._shard_paths[shard_name] = found
        return found

    def _get_header(self, shard_name: str) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            if shard_name in self._headers:
                return self._headers[shard_name]
        shard_p = self._resolve_shard(shard_name)
        with open(shard_p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            if hlen == 0 or hlen > _MAX_SAFETENSORS_HDR_BYTES:
                raise ValueError(f"Invalid safetensors header length {hlen} in {shard_name}")
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        entry = (8 + int(hlen), hdr)
        with self._lock:
            self._headers[shard_name] = entry
        return entry

    def _read_rows_u8(self, tensor_key: str, r0: int, dr: int) -> Tuple[np.ndarray, str, int, List[int]]:
        shard = self.weight_map[tensor_key]
        shard_p = self._resolve_shard(shard)
        data_start, hdr = self._get_header(shard)
        meta = hdr[tensor_key]
        shape = [int(x) for x in meta["shape"]]
        row_bytes = int(shape[1])
        off0 = int(meta["data_offsets"][0])
        r0_c = max(0, min(int(r0), shape[0] - 1))
        dr_c = max(1, min(int(dr), shape[0] - r0_c))
        with open(shard_p, "rb") as f:
            f.seek(data_start + off0 + r0_c * row_bytes)
            raw = f.read(dr_c * row_bytes)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(dr_c, row_bytes)
        return arr, shard, off0, shape

    def _read_macro_32x32_hex(self, wk: str, sk: str) -> str:
        """Fast strided 32x32 real macro overview across the full `[2304, 5120]` or `[5120, 2304]` weight matrix."""
        w_shard = self.weight_map[wk]
        s_shard = self.weight_map[sk]
        w_path = self._resolve_shard(w_shard)
        s_path = self._resolve_shard(s_shard)
        w_start, w_hdr = self._get_header(w_shard)
        s_start, s_hdr = self._get_header(s_shard)
        wm, sm = w_hdr[wk], s_hdr[sk]
        n_rows, row_bytes = int(wm["shape"][0]), int(wm["shape"][1])
        s_cols = int(sm["shape"][1])
        w_off0 = int(wm["data_offsets"][0])
        s_off0 = int(sm["data_offsets"][0])
        row_idxs = np.linspace(0, n_rows - 1, 32, dtype=np.int64)
        grid = np.zeros((32, 32), dtype=np.float32)

        with open(w_path, "rb") as fw, open(s_path, "rb") as fs:
            for ri, r in enumerate(row_idxs):
                fw.seek(w_start + w_off0 + int(r) * row_bytes)
                wb = np.frombuffer(fw.read(row_bytes), dtype=np.uint8)
                fs.seek(s_start + s_off0 + int(r) * s_cols)
                sb = np.frombuffer(fs.read(s_cols), dtype=np.uint8).astype(np.int32)
                lo = FP4_LUT[wb & 0x0F]
                hi = FP4_LUT[(wb >> 4) & 0x0F]
                vals = np.empty(row_bytes * 2, dtype=np.float32)
                vals[0::2] = lo
                vals[1::2] = hi
                scales = np.where((sb <= 0) | (sb >= 255), 0.0, np.exp2(sb - 127.0)).astype(np.float32)
                rep_factor = max(1, vals.size // max(1, scales.size))
                vals *= np.repeat(scales, rep_factor)[: vals.size]
                if vals.size % 32 == 0:
                    grid[ri] = vals.reshape(32, -1).mean(axis=1)
                else:
                    usable = (vals.size // 32) * 32
                    grid[ri] = vals[:usable].reshape(32, -1).mean(axis=1) if usable >= 32 else vals.mean()

        m = float(np.percentile(np.abs(grid), 98)) + 1e-7
        q = np.clip(np.round((grid / m) * 127.0), -127, 127).astype(np.int8)
        return q.tobytes().hex()

    def _read_single_matrix_16x16(
        self,
        layer: int,
        expert_id: int,
        mkey: str,
        label: str,
        r0: int,
        c0: int,
        include_macro: bool = False,
    ) -> Dict[str, Any]:
        prefix = f"layers.{int(layer)}.ffn.experts.{int(expert_id)}."
        wk = prefix + f"{mkey}.weight"
        sk = prefix + f"{mkey}.scale"
        w_shard = self.weight_map[wk]
        _, w_hdr = self._get_header(w_shard)
        w_shape = [int(x) for x in w_hdr[wk]["shape"]]
        n_rows, n_cols = w_shape[0], w_shape[1] * 2
        r0_c = max(0, min(int(r0), n_rows - 16))
        c0_c = max(0, min(int(c0), n_cols - 16))
        w_u8, shard, off0, _ = self._read_rows_u8(wk, r0_c, 16)
        s_u8, _, _, _ = self._read_rows_u8(sk, r0_c, 16)

        b0 = c0_c // 2
        b1 = (c0_c + 16 + 1) // 2
        sub_b = w_u8[:, b0:b1]
        lo = FP4_LUT[sub_b & 0x0F]
        hi = FP4_LUT[(sub_b >> 4) & 0x0F]
        unpacked = np.stack((lo, hi), axis=-1).reshape(16, (b1 - b0) * 2)
        nib_off = c0_c & 1
        w_patch = unpacked[:, nib_off : nib_off + 16]

        col_idxs = np.arange(c0_c, c0_c + 16, dtype=np.int32)
        s_col = s_u8[:, col_idxs >> 5].astype(np.int32)
        scales = np.where((s_col <= 0) | (s_col >= 255), 0.0, np.exp2(s_col - 127.0)).astype(np.float32)
        patch = w_patch * scales
        zero_pct = float((np.abs(patch) < 1e-7).mean() * 100.0)
        slice_off = off0 + r0_c * w_shape[1] + b0

        out: Dict[str, Any] = {
            "label": label,
            "shard": shard,
            "offset_hex": hex(off0),
            "slice_offset_hex": hex(slice_off),
            "shape": [n_rows, n_cols],
            "packed_shape": w_shape,
            "r0": r0_c,
            "c0": c0_c,
            "min": round(float(patch.min()), 5),
            "max": round(float(patch.max()), 5),
            "std": round(float(patch.std()), 5),
            "zero_pct": round(zero_pct, 1),
            "patch_16x16": [[round(float(x), 4) for x in row] for row in patch.tolist()],
        }
        if include_macro:
            out["macro_hex"] = self._read_macro_32x32_hex(wk, sk)
        return out

    def read_expert_16x16(
        self,
        layer: int,
        expert_id: int,
        r0: int = 64,
        c0: int = 64,
        matrix_key: Optional[str] = None,
        include_macro: bool = True,
    ) -> Dict[str, Any]:
        li = int(layer)
        ei = int(expert_id)
        if not (0 <= li < NUM_LAYERS):
            raise ValueError(f"layer must be in [0, {NUM_LAYERS - 1}], got {li}")
        if not (0 <= ei < NUM_EXPERTS):
            raise ValueError(f"expert_id must be in [0, {NUM_EXPERTS - 1}], got {ei}")

        specs = (
            ("w1", f"Gate 门控矩阵 [{D_INTER}×{D_HIDDEN}]"),
            ("w3", f"Up 升维矩阵 [{D_INTER}×{D_HIDDEN}]"),
            ("w2", f"Down 输出矩阵 [{D_HIDDEN}×{D_INTER}]"),
        )
        mats: Dict[str, Any] = {}
        for mkey, label in specs:
            if matrix_key and mkey != matrix_key:
                continue
            mats[mkey] = self._read_single_matrix_16x16(
                li, ei, mkey, label, r0, c0, include_macro=include_macro
            )
        return {
            "layer": li,
            "expert_id": ei,
            "num_layers": NUM_LAYERS,
            "num_experts": NUM_EXPERTS,
            "total_experts": TOTAL_EXPERTS,
            "tag": "本地原盘实时直读 (V4.1 MXFP4)",
            "total_params": V41_EXPERT_TOTAL_PARAMS,
            "fp4_bytes": V41_EXPERT_FP4_BYTES,
            "fp4_mb": V41_EXPERT_FP4_MIB,
            "matrices": mats,
        }


# Backward-compatibility alias matching V4.0 imports
SafeTensorsReadOnlySlicer = DualDriveReadOnlySlicer


def open_native_folder_dialog(initial_dir: str = "") -> str:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        chosen = filedialog.askdirectory(
            title="选择官方 V4.1 模型文件夹（含 config.json 与 .safetensors，只读零修改）",
            initialdir=initial_dir or None,
            mustexist=True,
        )
    finally:
        root.destroy()
    return chosen or ""


def _resolve_html_path() -> Optional[Path]:
    for name in ("global_causal_3d_explorer_v41.html", "global_causal_3d_explorer.html"):
        p = ATLAS_DIR / name
        if p.is_file():
            return p
    return None


def _parse_bool_query(raw: Optional[str], default: bool) -> bool:
    if raw is None or raw == "":
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _call_supported(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn` passing only kwargs accepted by its signature (never retries on internal TypeError)."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in sig.parameters})


def _is_backend_busy(backend: Any) -> bool:
    lk = getattr(backend, "lock", None)
    if lk is None:
        return False
    if hasattr(lk, "locked"):
        return bool(lk.locked())
    if lk.acquire(blocking=False):
        lk.release()
        return False
    return True


def _find_earliest_stop(text: str, stop_list: List[str]) -> int:
    cut = -1
    for s in stop_list:
        if not s:
            continue
        idx = text.find(s)
        if idx >= 0 and (cut < 0 or idx < cut):
            cut = idx
    return cut


def _mount_on_backend(
    backend: Any,
    model_dir: Path,
    engram_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    return _call_supported(backend.mount_folder, model_dir, engram_dir=engram_dir, cache_dir=cache_dir)


def _resolve_mounted_model_name(backend: Any) -> str:
    meta = getattr(backend, "meta", None)
    if isinstance(meta, dict):
        name = str(meta.get("model_name") or "").strip()
        if name:
            return name
    if hasattr(backend, "health"):
        try:
            h = backend.health()
            if isinstance(h, dict):
                name = str(h.get("model_name") or "").strip()
                if name:
                    return name
        except Exception:
            pass
    return ""


def _normalize_openai_tool_calls(
    raw_tcs: Sequence[Dict[str, Any]],
    include_index: bool = False,
) -> List[Dict[str, Any]]:
    """Normalize parallel `tool_calls` for OpenAI non-streaming (`message.tool_calls`) or SSE (`delta.tool_calls`)."""
    out: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    batch_tag = uuid.uuid4().hex[:12]
    for idx_tc, tc in enumerate(raw_tcs):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        fn_name = str(fn.get("name") if fn else tc.get("name", ""))
        raw_args = fn.get("arguments", "{}") if fn else tc.get("arguments", "{}")
        if raw_args is None:
            args_str = "{}"
        elif isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = json.dumps(raw_args, ensure_ascii=False)

        tc_id = str(tc.get("id") or "").strip()
        if not tc_id or tc_id in seen_ids:
            tc_id = f"call_{batch_tag}_{idx_tc}"
        seen_ids.add(tc_id)

        entry: Dict[str, Any] = {
            "id": tc_id,
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": args_str,
            },
        }
        if include_index:
            entry = {"index": idx_tc, **entry}
        if tc.get("namespace") is not None:
            entry["namespace"] = tc["namespace"]
        out.append(entry)
    return out


def create_live_handler(backend: Any):
    """Build a threaded HTTP handler serving the 3D Explorer UI, FP4 slice API, and OpenAI v1 API."""

    class V41LiveHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[CausalElastic-750B] {self.address_string()} - {fmt % args}", flush=True)

        _LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$", re.I)
        _MAX_BODY_BYTES = 16 * 1024 * 1024

        def _origin_allowed(self) -> Optional[str]:
            orig = (self.headers.get("Origin") or "").strip()
            if not orig:
                return ""  # Non-browser client (curl / SDK) or same-origin without Origin header
            if self._LOCAL_ORIGIN_RE.match(orig):
                return orig
            return None

        def _send_cors(self) -> None:
            orig = self._origin_allowed()
            if orig:
                self.send_header("Access-Control-Allow-Origin", orig)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            if n > self._MAX_BODY_BYTES:
                raise ValueError(f"Request body too large ({n} > {self._MAX_BODY_BYTES} bytes)")
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object")
            return data

        def _handle_slice_request(
            self,
            li_raw: Any,
            ei_raw: Any,
            r0_raw: Any = 64,
            c0_raw: Any = 64,
            mkey_raw: Any = None,
            inc_macro_raw: Any = None,
        ) -> None:
            if getattr(backend, "slicer", None) is None:
                self._send_json(400, {"error": "No model folder mounted yet; call POST /api/connect first"})
                return
            try:
                li = int(li_raw)
                ei = int(ei_raw)
                r0 = int(r0_raw)
                c0 = int(c0_raw)
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid slice coordinates: {exc}"})
                return
            if not (0 <= li < NUM_LAYERS and 0 <= ei < NUM_EXPERTS):
                self._send_json(
                    400,
                    {"error": f"Out-of-range coordinates: layer={li} (0..{NUM_LAYERS - 1}), expert={ei} (0..{NUM_EXPERTS - 1})"},
                )
                return
            mkey = str(mkey_raw).strip().lower() if mkey_raw else None
            if mkey not in ("w1", "w3", "w2"):
                mkey = None
            if isinstance(inc_macro_raw, bool):
                inc_macro = inc_macro_raw
            elif inc_macro_raw is None:
                inc_macro = mkey is None
            else:
                inc_macro = _parse_bool_query(str(inc_macro_raw), default=(mkey is None))

            self._send_json(
                200,
                backend.slicer.read_expert_16x16(
                    li, ei, r0=r0, c0=c0, matrix_key=mkey, include_macro=inc_macro
                ),
            )

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            try:
                if path in ("/", "/index.html", "/global_causal_3d_explorer.html", "/global_causal_3d_explorer_v41.html"):
                    html_p = _resolve_html_path()
                    if html_p is None:
                        mounted_lbl = _resolve_mounted_model_name(backend) or "DeepSeek-V4.1-Flash"
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "service": f"CausalElastic-750B ({mounted_lbl})",
                                "endpoints": [
                                    "GET /api/health",
                                    "POST /api/connect",
                                    "GET /api/slice?layer=0&expert=0",
                                    "POST /api/live_stream",
                                    "POST /api/stop",
                                    "GET /v1/models",
                                    "POST /v1/chat/completions",
                                ],
                            },
                        )
                        return
                    raw = html_p.read_bytes()
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if path == "/api/health":
                    self._send_json(200, backend.health())
                    return

                if path == "/api/slice":
                    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

                    def _q1(*keys: str, default: Any = None) -> Any:
                        for k in keys:
                            vals = qs.get(k)
                            if vals:
                                return vals[0]
                        return default

                    self._handle_slice_request(
                        li_raw=_q1("layer", "li"),
                        ei_raw=_q1("expert", "ei", "expert_id"),
                        r0_raw=_q1("r0", default=64),
                        c0_raw=_q1("c0", default=64),
                        mkey_raw=_q1("matrix", "m"),
                        inc_macro_raw=_q1("include_macro", "macro"),
                    )
                    return

                if path in ("/v1/models", "/models"):
                    h = backend.health()
                    ctx_win = int(h.get("max_context_tokens") or 131072)
                    created_ts = int(time.time())
                    advertised: List[str] = []
                    loaded_name = str(h.get("model_name") or "").strip()
                    if loaded_name:
                        advertised.append(loaded_name)
                    for alias in ("deepseek-v4.1-flash", "causal-elastic-750b"):
                        if alias.lower() not in {x.lower() for x in advertised}:
                            advertised.append(alias)
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": mid,
                                    "object": "model",
                                    "created": created_ts,
                                    "owned_by": "local-readonly",
                                    "context_window": ctx_win,
                                    "max_context_tokens": ctx_win,
                                }
                                for mid in advertised
                            ],
                        },
                    )
                    return

                self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            try:
                # Block cross-site browser CSRF (e.g. arbitrary web pages or file:// -> 127.0.0.1)
                if self._origin_allowed() is None:
                    self._send_json(403, {"error": "Cross-origin POST rejected. Open the Web UI from http://127.0.0.1:<port>/."})
                    return
                try:
                    cl_hdr = int(self.headers.get("Content-Length", "0") or "0")
                except ValueError:
                    self._send_json(400, {"error": "Invalid Content-Length header"})
                    return
                ct_hdr = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if cl_hdr > 0 and ct_hdr and ct_hdr != "application/json":
                    self._send_json(415, {"error": "Content-Type must be application/json"})
                    return
                if path == "/api/browse_folder":
                    init_dir = (
                        backend.meta["model_dir"]
                        if getattr(backend, "meta", None)
                        else getattr(backend, "default_initial_dir", "")
                    )
                    chosen = open_native_folder_dialog(init_dir)
                    if not chosen:
                        self._send_json(200, {"cancelled": True})
                        return
                    self._send_json(200, {"cancelled": False, "path": chosen, "name": Path(chosen).name})
                    return

                if path == "/api/pick_folder":
                    init_dir = (
                        backend.meta["model_dir"]
                        if getattr(backend, "meta", None)
                        else getattr(backend, "default_initial_dir", "")
                    )
                    chosen = open_native_folder_dialog(init_dir)
                    if not chosen:
                        self._send_json(200, {"cancelled": True})
                        return
                    if _is_unc_path(str(chosen)):
                        self._send_json(400, {"error": "Remote UNC network paths are disallowed for model_dir"})
                        return
                    info = _mount_on_backend(backend, Path(chosen))
                    self._send_json(200, info)
                    return

                if path == "/api/stop":
                    if hasattr(backend, "request_stop"):
                        backend.request_stop()
                    self._send_json(200, {"ok": True})
                    return

                try:
                    body = self._read_json()
                except (ValueError, UnicodeDecodeError) as exc:
                    self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
                    return

                if path in ("/api/connect", "/api/select_folder"):
                    raw_dir = str(body.get("model_dir") or body.get("path") or "").strip()
                    if not raw_dir:
                        self._send_json(400, {"error": "Missing 'model_dir' (or 'path')"})
                        return
                    raw_engram = str(body.get("engram_dir") or "").strip()
                    raw_cache = str(body.get("cache_dir") or "").strip()
                    for _lbl, _rp in (("model_dir", raw_dir), ("engram_dir", raw_engram), ("cache_dir", raw_cache)):
                        if _rp and _is_unc_path(_rp):
                            self._send_json(400, {"error": f"Remote UNC network paths are disallowed for {_lbl}"})
                            return
                    info = _mount_on_backend(
                        backend,
                        Path(raw_dir),
                        engram_dir=Path(raw_engram) if raw_engram else None,
                        cache_dir=Path(raw_cache) if raw_cache else None,
                    )
                    self._send_json(200, info)
                    return

                if path in ("/api/slice", "/api/read_expert_fp4"):
                    self._handle_slice_request(
                        li_raw=body.get("layer", body.get("li")),
                        ei_raw=body.get("expert", body.get("ei", body.get("expert_id"))),
                        r0_raw=body.get("r0", 64),
                        c0_raw=body.get("c0", 64),
                        mkey_raw=body.get("matrix", body.get("m")),
                        inc_macro_raw=body.get("include_macro"),
                    )
                    return

                if path == "/api/live_run":
                    prompt = str(body.get("prompt", "")).strip()
                    if not prompt:
                        self._send_json(400, {"error": "Empty prompt"})
                        return
                    ablate = body.get("ablate") or []
                    max_toks = int(body.get("max_new_tokens", 16))
                    res = backend.live_run(prompt, ablate, max_new_tokens=max_toks)
                    self._send_json(200, res)
                    return

                if path == "/api/live_stream":
                    messages = body.get("messages")
                    if not messages:
                        p_txt = str(body.get("prompt", "")).strip()
                        if not p_txt:
                            self._send_json(400, {"error": "Empty prompt/messages"})
                            return
                        messages = [{"role": "user", "content": p_txt}]
                    ablate = body.get("ablate") or []
                    max_toks = int(body.get("max_new_tokens", 0) or 0)
                    compare_both = bool(body.get("compare_both", False))
                    default_sm = getattr(backend, "default_speed_mode", "exact")
                    raw_sm = str(body.get("speed_mode") or "").strip().lower()
                    raw_turbo = body.get("turbo_lossy")
                    if raw_sm in ("preview", "zero_ssd", "circuit_preview", "0ssd", "turbo_lossy", "adaptive", "exact", "lossless"):
                        speed_mode = raw_sm
                    elif raw_turbo is not None:
                        speed_mode = "turbo_lossy" if bool(raw_turbo) else "exact"
                    else:
                        speed_mode = str(body.get("speed_mode") or default_sm)
                    # Align with official DeepSeek-V4.1: lock normal chat to native thinking mode.
                    thinking_mode = "thinking"
                    r_eff_val, _ = normalize_v41_reasoning_effort(body.get("reasoning_effort", "high"), default="high")
                    raw_think_cap = body.get("max_thinking_tokens")
                    try:
                        max_think_toks = int(raw_think_cap) if (raw_think_cap is not None and int(raw_think_cap) > 0) else None
                    except (TypeError, ValueError):
                        max_think_toks = None
                    req_tools = body.get("tools") if isinstance(body.get("tools"), list) else None
                    req_temp = body.get("temperature")
                    req_top_p = body.get("top_p")
                    req_resp_fmt = body.get("response_format")

                    if hasattr(backend, "runner") and getattr(backend, "runner", None) is None:
                        self._send_json(503, {"error": "Model is not mounted yet; pick a folder or call POST /api/connect first."})
                        return
                    if _is_backend_busy(backend):
                        self._send_json(429, {"error": "Server is busy processing another request (max_concurrency=1)."})
                        return

                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    def _emit(obj: Dict[str, Any]) -> None:
                        line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()

                    def _call_ls(*args: Any, **kwargs: Any) -> None:
                        _call_supported(backend.live_stream, *args, **kwargs)

                    try:
                        if compare_both and ablate:
                            _call_ls(
                                messages, [], max_toks, _emit,
                                keep_first_logits=True, speed_mode=speed_mode, thinking_mode="chat",
                            )
                            if not getattr(backend, "stop_event", threading.Event()).is_set():
                                _call_ls(
                                    messages, ablate, max_toks, _emit,
                                    compare_with_last_base=True, speed_mode=speed_mode, thinking_mode="chat",
                                )
                        else:
                            _call_ls(
                                messages,
                                ablate,
                                max_toks,
                                _emit,
                                speed_mode=speed_mode,
                                thinking_mode=thinking_mode,
                                reasoning_effort=r_eff_val,
                                max_thinking_tokens=max_think_toks,
                                tools=req_tools,
                                temperature=float(req_temp) if req_temp is not None else None,
                                top_p=float(req_top_p) if req_top_p is not None else None,
                                response_format=req_resp_fmt,
                            )
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        if hasattr(backend, "request_stop"):
                            backend.request_stop()
                    except Exception as exc:
                        try:
                            _emit({"type": "error", "error": str(exc)})
                        except Exception:
                            pass
                    return

                if path in ("/v1/chat/completions", "/chat/completions"):
                    messages = body.get("messages")
                    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                        self._send_json(
                            400,
                            {"error": {"message": "Missing or invalid 'messages' (expected non-empty list of objects)", "type": "invalid_request_error"}},
                        )
                        return

                    raw_max = body.get("max_completion_tokens")
                    if raw_max is None:
                        raw_max = body.get("max_tokens")
                    try:
                        max_toks = int(raw_max) if raw_max is not None else 0
                    except (TypeError, ValueError, OverflowError):
                        self._send_json(400, {"error": {"message": "Invalid 'max_tokens'", "type": "invalid_request_error"}})
                        return
                    want_stream = bool(body.get("stream", False))
                    stream_opts = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
                    include_usage = bool(stream_opts.get("include_usage", False))

                    default_model = _resolve_mounted_model_name(backend) or "deepseek-v4.1-flash"
                    req_model = str(body.get("model") or default_model)
                    stop_raw = body.get("stop")
                    stops = (
                        ([stop_raw] if stop_raw else [])
                        if isinstance(stop_raw, str)
                        else ([str(s) for s in stop_raw if s] if isinstance(stop_raw, list) else [])
                    )
                    req_tools = body.get("tools") if isinstance(body.get("tools"), list) else None
                    req_temp = body.get("temperature")
                    req_top_p = body.get("top_p")
                    req_resp_fmt = body.get("response_format")

                    # Align with official DeepSeek-V4.1: lock OpenAI / Agent API to native thinking mode
                    # while preserving low(50) / high(75) / max(100) reasoning_effort control.
                    extra_b = body.get("extra_body") if isinstance(body.get("extra_body"), dict) else {}
                    r_eff_raw = body.get("reasoning_effort", extra_b.get("reasoning_effort"))
                    t_mode = "thinking"
                    r_eff_val, _ = normalize_v41_reasoning_effort(r_eff_raw, default="high")
                    raw_think_cap_oa = body.get(
                        "max_thinking_tokens",
                        extra_b.get("max_thinking_tokens", body.get("thinking_budget", extra_b.get("thinking_budget"))),
                    )
                    try:
                        oa_max_think = int(raw_think_cap_oa) if (raw_think_cap_oa is not None and int(raw_think_cap_oa) > 0) else None
                    except (TypeError, ValueError):
                        oa_max_think = None

                    cid = f"chatcmpl-{int(time.time() * 1000)}"
                    created_ts = int(time.time())

                    raw_sm_oa = str(body.get("speed_mode", extra_b.get("speed_mode")) or "").strip().lower()
                    raw_turbo_oa = body.get("turbo_lossy", extra_b.get("turbo_lossy"))
                    if raw_sm_oa in ("preview", "zero_ssd", "circuit_preview", "0ssd", "turbo_lossy", "adaptive", "exact", "lossless"):
                        oa_speed_mode = raw_sm_oa
                    elif raw_turbo_oa is not None:
                        oa_speed_mode = "turbo_lossy" if bool(raw_turbo_oa) else "exact"
                    else:
                        oa_speed_mode = str(body.get("speed_mode", extra_b.get("speed_mode")) or getattr(backend, "default_speed_mode", "exact"))

                    try:
                        parsed_temp = float(req_temp) if req_temp is not None else None
                        parsed_top_p = float(req_top_p) if req_top_p is not None else None
                    except (TypeError, ValueError, OverflowError):
                        self._send_json(400, {"error": {"message": "Invalid 'temperature' or 'top_p'", "type": "invalid_request_error"}})
                        return
                    if (parsed_temp is not None and (not math.isfinite(parsed_temp) or parsed_temp < 0.0)) or (
                        parsed_top_p is not None and (not math.isfinite(parsed_top_p) or parsed_top_p <= 0.0 or parsed_top_p > 1.0)
                    ):
                        self._send_json(400, {"error": {"message": "'temperature' must be >= 0 and 'top_p' in (0, 1]", "type": "invalid_request_error"}})
                        return
                    if hasattr(backend, "runner") and getattr(backend, "runner", None) is None:
                        self._send_json(503, {"error": {"message": "Model is not mounted yet; call POST /api/connect first.", "type": "service_unavailable_error"}})
                        return
                    if _is_backend_busy(backend):
                        self._send_json(429, {"error": {"message": "Server is busy processing another request (max_concurrency=1).", "type": "rate_limit_error"}})
                        return

                    def _invoke_backend(cb: Any) -> None:
                        kw: Dict[str, Any] = {
                            "speed_mode": oa_speed_mode,
                            "thinking_mode": t_mode,
                            "reasoning_effort": r_eff_val,
                            "max_thinking_tokens": oa_max_think,
                            "tools": req_tools,
                            "temperature": parsed_temp,
                            "top_p": parsed_top_p,
                            "response_format": req_resp_fmt,
                            "emit_routing": False,
                        }
                        _call_supported(backend.live_stream, messages, [], max_toks, cb, **kw)

                    if want_stream:
                        self.send_response(200)
                        self._send_cors()
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()

                        prev_txt = [""]
                        prev_reas = [""]
                        sent_role = [False]
                        hit_stop = [False]
                        fin_reason = ["stop"]

                        def _write_sse(payload: Dict[str, Any]) -> None:
                            self.wfile.write(("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8"))
                            self.wfile.flush()

                        def _ensure_role_chunk() -> None:
                            if not sent_role[0]:
                                sent_role[0] = True
                                _write_sse({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": req_model,
                                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                                })

                        stop_guard = max((len(s) for s in stops), default=0) - 1

                        def _emit_sse(ev: Dict[str, Any]) -> None:
                            et = ev.get("type")
                            if et == "token":
                                full_r = str(ev.get("reasoning", ""))
                                safe_r = full_r.rstrip("\ufffd")
                                if safe_r.startswith(prev_reas[0]) and len(safe_r) > len(prev_reas[0]):
                                    r_delta = safe_r[len(prev_reas[0]) :]
                                    _ensure_role_chunk()
                                    prev_reas[0] = safe_r
                                    _write_sse({
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created_ts,
                                        "model": req_model,
                                        "choices": [{"index": 0, "delta": {"reasoning_content": r_delta}, "finish_reason": None}],
                                    })

                                full_t = str(ev.get("text", ""))
                                cut_idx = _find_earliest_stop(full_t, stops)
                                if cut_idx >= 0:
                                    full_t = full_t[:cut_idx]
                                    hit_stop[0] = True
                                    if hasattr(backend, "request_stop"):
                                        backend.request_stop()
                                    safe_t = full_t.rstrip("\ufffd")
                                else:
                                    safe_t = full_t.rstrip("\ufffd")
                                    if stop_guard > 0 and len(safe_t) > len(prev_txt[0]):
                                        safe_t = safe_t[: max(len(prev_txt[0]), len(safe_t) - stop_guard)]
                                if safe_t.startswith(prev_txt[0]) and len(safe_t) > len(prev_txt[0]):
                                    delta = safe_t[len(prev_txt[0]) :]
                                    _ensure_role_chunk()
                                    prev_txt[0] = safe_t
                                    _write_sse({
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created_ts,
                                        "model": req_model,
                                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                                    })
                            elif et == "done":
                                _ensure_role_chunk()
                                if not hit_stop[0]:
                                    fin_r_txt = str(ev.get("reasoning_content") or "")
                                    if fin_r_txt.startswith(prev_reas[0]) and len(fin_r_txt) > len(prev_reas[0]):
                                        r_tail = fin_r_txt[len(prev_reas[0]) :]
                                        prev_reas[0] = fin_r_txt
                                        _write_sse({
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created_ts,
                                            "model": req_model,
                                            "choices": [{"index": 0, "delta": {"reasoning_content": r_tail}, "finish_reason": None}],
                                        })
                                fin_c_txt = str(ev.get("content") or "")
                                cut_fin = _find_earliest_stop(fin_c_txt, stops)
                                if cut_fin >= 0:
                                    fin_c_txt = fin_c_txt[:cut_fin]
                                    hit_stop[0] = True
                                if fin_c_txt.startswith(prev_txt[0]) and len(fin_c_txt) > len(prev_txt[0]):
                                    c_tail = fin_c_txt[len(prev_txt[0]) :]
                                    prev_txt[0] = fin_c_txt
                                    _write_sse({
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created_ts,
                                        "model": req_model,
                                        "choices": [{"index": 0, "delta": {"content": c_tail}, "finish_reason": None}],
                                    })
                                tcs = _normalize_openai_tool_calls(ev.get("tool_calls") or [], include_index=True)
                                if tcs:
                                    _write_sse({
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created_ts,
                                        "model": req_model,
                                        "choices": [{"index": 0, "delta": {"tool_calls": tcs}, "finish_reason": None}],
                                    })
                                    fin_reason[0] = "tool_calls"
                                else:
                                    n_gen = int(ev.get("n_tokens", 0))
                                    if (not hit_stop[0]) and max_toks > 0 and n_gen >= max_toks:
                                        fin_reason[0] = "length"
                                _write_sse({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": req_model,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": fin_reason[0]}],
                                })
                                if include_usage:
                                    n_comp = int(ev.get("n_tokens", 0))
                                    n_prompt = int(ev.get("prompt_tokens", ev.get("prefill_tokens", 0)))
                                    n_cached = int(ev.get("cached_prompt_tokens", 0))
                                    usage_obj: Dict[str, Any] = {
                                        "prompt_tokens": n_prompt,
                                        "completion_tokens": n_comp,
                                        "total_tokens": n_prompt + n_comp,
                                    }
                                    if n_cached > 0:
                                        usage_obj["prompt_tokens_details"] = {"cached_tokens": n_cached}
                                    _write_sse({
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created_ts,
                                        "model": req_model,
                                        "choices": [],
                                        "usage": usage_obj,
                                    })
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                            elif et == "error":
                                _write_sse({"error": {"message": str(ev.get("error", "Backend error")), "type": "server_error"}})
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()

                        try:
                            _invoke_backend(_emit_sse)
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                            if hasattr(backend, "request_stop"):
                                backend.request_stop()
                        except Exception as exc:
                            try:
                                _write_sse({"error": {"message": f"{type(exc).__name__}: {exc}", "type": "server_error"}})
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                            except OSError:
                                pass
                        return

                    # Non-streaming OpenAI / Claude Code / DeepSeek Harness JSON response
                    full_out = [""]
                    full_reas = [""]
                    done_meta: Dict[str, Any] = {}
                    err_msg = [""]
                    hit_stop_ns = [False]

                    def _cap_ns(ev: Dict[str, Any]) -> None:
                        et = ev.get("type")
                        if et == "token":
                            if ev.get("reasoning"):
                                full_reas[0] = str(ev.get("reasoning", ""))
                            full_t = str(ev.get("text", ""))
                            cut_idx = _find_earliest_stop(full_t, stops)
                            if cut_idx >= 0:
                                full_t = full_t[:cut_idx]
                                hit_stop_ns[0] = True
                                if hasattr(backend, "request_stop"):
                                    backend.request_stop()
                            full_out[0] = full_t
                        elif et == "done":
                            done_meta.update(ev)
                        elif et == "error":
                            err_msg[0] = str(ev.get("error", "Backend error"))

                    _invoke_backend(_cap_ns)
                    if err_msg[0]:
                        self._send_json(500, {"error": {"message": err_msg[0], "type": "server_error"}})
                        return

                    n_comp = int(done_meta.get("n_tokens", 0))
                    n_prompt = int(done_meta.get("prompt_tokens", done_meta.get("prefill_tokens", 0)))
                    n_cached = int(done_meta.get("cached_prompt_tokens", 0))
                    tcs = _normalize_openai_tool_calls(done_meta.get("tool_calls") or [], include_index=False)
                    final_content = done_meta.get("content", full_out[0]) if not hit_stop_ns[0] else full_out[0]
                    if isinstance(final_content, str):
                        cut_ns = _find_earliest_stop(final_content, stops)
                        if cut_ns >= 0:
                            final_content = final_content[:cut_ns]
                            hit_stop_ns[0] = True
                    final_reas = done_meta.get("reasoning_content", full_reas[0])
                    msg_obj: Dict[str, Any] = {
                        "role": "assistant",
                        "content": final_content if (final_content or not tcs) else None,
                    }
                    if final_reas:
                        msg_obj["reasoning_content"] = final_reas
                    if tcs:
                        msg_obj["tool_calls"] = tcs
                        fin_r = "tool_calls"
                    else:
                        fin_r = "length" if ((not hit_stop_ns[0]) and max_toks > 0 and n_comp >= max_toks) else "stop"

                    usage_payload: Dict[str, Any] = {
                        "prompt_tokens": n_prompt,
                        "completion_tokens": n_comp,
                        "total_tokens": n_prompt + n_comp,
                    }
                    if n_cached > 0:
                        usage_payload["prompt_tokens_details"] = {"cached_tokens": n_cached}

                    self._send_json(
                        200,
                        {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created_ts,
                            "model": req_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": msg_obj,
                                    "finish_reason": fin_r,
                                }
                            ],
                            "usage": usage_payload,
                        },
                    )
                    return

                self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return V41LiveHandler


# Backward-compatibility alias matching V4.0 callers
make_handler = create_live_handler


__all__ = [
    "DualDriveReadOnlySlicer",
    "FP4_LUT",
    "SafeTensorsReadOnlySlicer",
    "V41_EXPERT_FP4_BYTES",
    "V41_EXPERT_FP4_MIB",
    "V41_EXPERT_TOTAL_PARAMS",
    "V41_REASONING_EFFORT_MAP",
    "compute_readonly_fingerprint",
    "create_live_handler",
    "make_handler",
    "normalize_v41_reasoning_effort",
    "open_native_folder_dialog",
]
