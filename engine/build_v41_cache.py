"""Resumable offline NVMe expert cache builder for DeepSeek-V4.1-Flash.

Strictly read-only on the official checkpoint directories (0 bytes modified).
Streams layer-by-layer (1 shard = 1 layer = 384 MXFP4 experts = 6.72 GiB sequential read),
runs multi-threaded C++ MXFP4 -> Q2_G64 / Q3_G64 transcoding via `engine.native_bridge`,
writes `L{li:02d}.qbin` sequentially to the target cache directory, and atomically checkpoints
`bitmap.bin` (`15,360 B`) + `manifest.json` (version 2) after every layer for 100% resumability.

Usage:
  python -B -m engine.build_v41_cache \\
      --model-dir /path/to/DeepSeek-V4.1-Flash \\
      --cache-dir /path/to/v41_cache \\
      --scheme V41_EDGE5_Q3_MID35_Q2 \\
      --layers 0..39

  # Dry-run plan & shard validation (writes 0 bytes, no DLL required):
  python -B -m engine.build_v41_cache --model-dir /path/to/model --layers 0..39 --dry-run

  # Single-layer smoke test:
  python -B -m engine.build_v41_cache --model-dir /path/to/model --cache-dir /path/to/cache --layers 0
"""

from __future__ import annotations

import argparse
import inspect
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from engine.disk_slab_cache import (
    MANIFEST_VERSION,
    ZeroTranscodeDiskStore,
    _write_exact,
    default_cache_dir_for_model,
    transcode_expert_with_engine,
)
from engine.kernels.formats import (
    FMT_BYTES,
    FMT_NAMES,
    NUM_EXPERTS,
    NUM_LAYERS,
    TOTAL_EXPERTS,
    V41_ALLOWED_QUANT_SCHEMES,
    build_v41_fmt_map,
)
from engine.kernels.shard_io import (
    DualDriveShardIndex,
    EXPERT_TOTAL_BYTES,
    read_packed_expert_flat,
)

GIB = float(1024**3)
GB = 1e9


def parse_layers_spec(spec: str, num_layers: int = NUM_LAYERS) -> List[int]:
    """Parse layer selection specs such as `'0'`, `'0..39'`, `'0-4'`, `'0..2,38..39'`, or `'all'`."""
    s = str(spec).strip().lower()
    if not s or s == "all":
        return list(range(num_layers))

    chosen: set[int] = set()
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            bounds = tok.split("..")
            if len(bounds) != 2:
                raise ValueError(f"Invalid layer range token: {tok!r}")
            lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            if lo > hi:
                raise ValueError(f"Descending layer range not allowed: {tok!r}")
            for li in range(lo, hi + 1):
                chosen.add(li)
        elif "-" in tok:
            bounds = tok.split("-")
            if len(bounds) != 2:
                raise ValueError(f"Invalid layer range token: {tok!r}")
            lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            if lo > hi:
                raise ValueError(f"Descending layer range not allowed: {tok!r}")
            for li in range(lo, hi + 1):
                chosen.add(li)
        else:
            chosen.add(int(tok))

    if not chosen:
        raise ValueError(f"Empty layer specification: {spec!r}")
    out = sorted(chosen)
    for li in out:
        if not (0 <= li < num_layers):
            raise ValueError(f"Layer index {li} out of valid range [0, {num_layers - 1}]")
    return out


def _parse_int_csv(raw: str) -> Tuple[int, ...]:
    if not raw or not raw.strip():
        return ()
    return tuple(sorted({int(x.strip()) for x in raw.split(",") if x.strip()}))


def _format_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        return f"{sec:4.1f}s"
    mins, rem = divmod(sec, 60.0)
    if mins < 60.0:
        return f"{int(mins):2d}m{rem:04.1f}s"
    hrs, mins = divmod(mins, 60.0)
    return f"{int(hrs)}h{int(mins):02d}m"


def _load_native_cpu_engine(
    isa: str = "auto",
    num_threads: int = 12,
    q2_kernel_mode: int = 3,
) -> Tuple[Any, Callable[[], None]]:
    """Lazily initialize the multi-threaded V4.1 C++ engine from `engine.native_bridge`."""
    from engine import native_bridge  # type: ignore

    factory = getattr(native_bridge, "get_elastic_cpu_engine", None) or getattr(
        native_bridge, "get_v41_cpu_engine", None
    )
    if factory is None:
        raise RuntimeError(
            "engine.native_bridge does not expose get_elastic_cpu_engine / get_v41_cpu_engine"
        )

    sig = inspect.signature(factory)
    kwargs: Dict[str, Any] = {}
    if "isa" in sig.parameters:
        kwargs["isa"] = isa
    if "num_threads" in sig.parameters:
        kwargs["num_threads"] = int(num_threads)
    if "q2_kernel_mode" in sig.parameters:
        kwargs["q2_kernel_mode"] = int(q2_kernel_mode)
    if "init_cudart" in sig.parameters:
        kwargs["init_cudart"] = False

    eng = factory(**kwargs)
    shutdown_fn = getattr(native_bridge, "shutdown_all_native", None)
    if shutdown_fn is None:
        shutdown_fn = getattr(eng, "shutdown", lambda: None)
    return eng, shutdown_fn


def _validate_selected_layers(idx: DualDriveShardIndex, layers: Sequence[int]) -> Dict[int, Path]:
    """Verify every selected layer's shard exists and all 384 MXFP4 experts are indexed."""
    layer_shards: Dict[int, Path] = {}
    for li in layers:
        shard_path = idx.get_layer_shard_path(li)
        layer_shards[li] = shard_path
        for ei in range(NUM_EXPERTS):
            prefix = f"layers.{li}.ffn.experts.{ei}."
            for suffix in ("w1.weight", "w3.weight", "w1.scale", "w3.scale", "w2.weight", "w2.scale"):
                k = prefix + suffix
                if k not in idx:
                    raise KeyError(f"Missing expected MXFP4 expert tensor in shard index: {k}")
    return layer_shards


def _transcode_layer_pipelined(
    idx: DualDriveShardIndex,
    eng: Any,
    store: ZeroTranscodeDiskStore,
    li: int,
    missing: List[int],
    fmt: int,
    stride: int,
    workers: int = 8,
    io_prefetch: int = 2,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[int, float, float]:
    """3-stage overlapped streaming pipeline for ONE layer (1 shard = up to 384 experts):
      Stage 1 (Reader thread):        sequential NVMe read from source shard -> raw ring buffer
      Stage 2 (N C++ worker threads): parallel GIL-free MXFP4 -> Q2/Q3 transcode into out ring buffer
      Stage 3 (Writer thread):        sequential write to `L{li:02d}.qbin` + in-memory bitmap mark

    Returns `(written_count, read_bytes, write_bytes)`.
    """
    layer_file = store.layer_file(li)
    target_file_size = NUM_EXPERTS * stride
    if not layer_file.is_file() or layer_file.stat().st_size < target_file_size:
        with open(layer_file, "wb") as fw_init:
            fw_init.truncate(target_file_size)

    # Synchronous un-pipelined fallback when io_prefetch <= 0 and workers <= 1
    if io_prefetch <= 0 and workers <= 1:
        raw_buf = torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8)
        out_buf = torch.empty((stride,), dtype=torch.uint8)
        done = 0
        with open(layer_file, "r+b", buffering=0) as fw:
            for eid in missing:
                read_packed_expert_flat(idx, li, eid, dst_flat=raw_buf)
                transcode_expert_with_engine(eng, raw_buf, fmt, dst_buf=out_buf)
                fw.seek(eid * stride)
                _write_exact(fw, memoryview(out_buf.numpy()))
                store.bitmap[li * NUM_EXPERTS + eid] = 1
                done += 1
                if progress_cb is not None and (done % 32 == 0 or done == len(missing)):
                    progress_cb(done, len(missing))
            fw.flush()
            os.fsync(fw.fileno())
        return done, float(done * EXPERT_TOTAL_BYTES), float(done * stride)

    w_cnt = max(1, min(int(workers), len(missing)))
    depth = max(1, int(io_prefetch))
    n_raw_slots = w_cnt + depth
    n_out_slots = w_cnt + depth
    raw_slots = [torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8) for _ in range(n_raw_slots)]
    out_slots = [torch.empty((stride,), dtype=torch.uint8) for _ in range(n_out_slots)]

    q_raw_free: queue.Queue[int] = queue.Queue()
    q_read_ready: queue.Queue[Optional[Tuple[int, int]]] = queue.Queue(maxsize=n_raw_slots)
    q_out_free: queue.Queue[int] = queue.Queue()
    q_write_ready: queue.Queue[Optional[Tuple[int, int]]] = queue.Queue(maxsize=n_out_slots)

    for i in range(n_raw_slots):
        q_raw_free.put(i)
    for i in range(n_out_slots):
        q_out_free.put(i)

    abort_ev = threading.Event()
    errors: List[BaseException] = []
    err_lock = threading.Lock()
    written_count = 0

    def _record_error(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)
        abort_ev.set()

    def _reader_worker() -> None:
        try:
            for eid in missing:
                if abort_ev.is_set():
                    break
                while not abort_ev.is_set():
                    try:
                        slot_i = q_raw_free.get(timeout=0.1)
                        break
                    except queue.Empty:
                        continue
                else:
                    break
                read_packed_expert_flat(idx, li, eid, dst_flat=raw_slots[slot_i])
                while not abort_ev.is_set():
                    try:
                        q_read_ready.put((eid, slot_i), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                else:
                    q_raw_free.put(slot_i)
                    break
        except BaseException as exc:
            _record_error(exc)
        finally:
            for _ in range(w_cnt):
                while True:
                    try:
                        q_read_ready.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        if abort_ev.is_set():
                            try:
                                q_read_ready.get_nowait()
                            except queue.Empty:
                                pass

    def _transcode_worker() -> None:
        try:
            while not abort_ev.is_set():
                try:
                    item = q_read_ready.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                eid, raw_i = item
                if abort_ev.is_set():
                    q_raw_free.put(raw_i)
                    break
                while not abort_ev.is_set() and t_writer.is_alive():
                    try:
                        out_i = q_out_free.get(timeout=0.1)
                        break
                    except queue.Empty:
                        continue
                else:
                    q_raw_free.put(raw_i)
                    break
                try:
                    transcode_expert_with_engine(eng, raw_slots[raw_i], fmt, dst_buf=out_slots[out_i])
                except BaseException as exc:
                    q_raw_free.put(raw_i)
                    q_out_free.put(out_i)
                    _record_error(exc)
                    break
                q_raw_free.put(raw_i)
                while not abort_ev.is_set() and t_writer.is_alive():
                    try:
                        q_write_ready.put((eid, out_i), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                else:
                    q_out_free.put(out_i)
                    break
        except BaseException as exc:
            _record_error(exc)

    def _writer_worker() -> None:
        nonlocal written_count
        try:
            with open(layer_file, "r+b", buffering=0) as fw:
                while True:
                    item = q_write_ready.get()
                    if item is None:
                        break
                    eid, out_i = item
                    fw.seek(eid * stride)
                    _write_exact(fw, memoryview(out_slots[out_i].numpy()))
                    store.bitmap[li * NUM_EXPERTS + eid] = 1
                    written_count += 1
                    q_out_free.put(out_i)
                    if progress_cb is not None and (written_count % 32 == 0 or written_count == len(missing)):
                        progress_cb(written_count, len(missing))
                fw.flush()
                os.fsync(fw.fileno())
        except BaseException as exc:
            _record_error(exc)

    t_writer = threading.Thread(target=_writer_worker, name=f"v41-writer-L{li:02d}", daemon=True)
    t_reader = threading.Thread(target=_reader_worker, name=f"v41-reader-L{li:02d}", daemon=True)
    t_workers = [
        threading.Thread(target=_transcode_worker, name=f"v41-tc{wi}-L{li:02d}", daemon=True)
        for wi in range(w_cnt)
    ]
    t_writer.start()
    for tw in t_workers:
        tw.start()
    t_reader.start()

    interrupted = False
    try:
        while any(tw.is_alive() for tw in t_workers):
            for tw in t_workers:
                tw.join(timeout=0.1)
    except KeyboardInterrupt:
        interrupted = True
        abort_ev.set()
    finally:
        if interrupted or errors:
            abort_ev.set()
            # Ensure reader and workers exit without blocking on queues
            for _ in range(50):
                if not t_reader.is_alive() and not any(tw.is_alive() for tw in t_workers):
                    break
                try:
                    q_read_ready.get_nowait()
                except queue.Empty:
                    pass
                for tw in t_workers:
                    tw.join(timeout=0.05)
                t_reader.join(timeout=0.05)
        else:
            t_reader.join()
            for tw in t_workers:
                tw.join()
        # Drain writer cleanly so every transcoded buffer already enqueued is durably written
        while t_writer.is_alive():
            try:
                q_write_ready.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        t_writer.join()

    if interrupted:
        raise KeyboardInterrupt()
    if errors:
        raise errors[0]

    return written_count, float(written_count * EXPERT_TOTAL_BYTES), float(written_count * stride)


def build_v41_cache(
    model_dir: Path | str,
    cache_dir: Optional[Path | str] = None,
    engram_dir: Optional[Path | str] = None,
    scheme: str = "V41_EDGE5_Q3_MID35_Q2",
    layers: Sequence[int] = tuple(range(NUM_LAYERS)),
    core_q3_layers: Sequence[int] = (),
    isa: str = "auto",
    num_threads: int = 12,
    workers: int = 8,
    q2_kernel_mode: int = 3,
    io_prefetch: int = 2,
    force: bool = False,
    dry_run: bool = False,
    cpu_engine: Optional[Any] = None,
) -> Dict[str, Any]:
    """Stream official V4.1 MXFP4 shards into a resumable zero-transcode NVMe expert cache.

    If `dry_run=True`, validates shards/metadata and prints the exact execution plan without writing
    any files or loading the native C++ DLL.
    """
    m_dir = Path(model_dir)
    c_dir = Path(cache_dir) if cache_dir else default_cache_dir_for_model(m_dir)
    c_res = c_dir.resolve(strict=False)
    for _ro_lbl, _ro_p in (("model_dir", m_dir), ("engram_dir", Path(engram_dir) if engram_dir else None)):
        if _ro_p is not None and c_res.is_relative_to(_ro_p.resolve(strict=False)):
            raise ValueError(f"cache_dir ({c_res}) must NOT be inside read-only {_ro_lbl} ({_ro_p})")
    scheme_norm = str(scheme).upper().strip()
    sel_layers = sorted({int(li) for li in layers})
    layer_fmt_map = build_v41_fmt_map(scheme_norm, core_q3_layers=core_q3_layers, num_layers=NUM_LAYERS)

    # Open read-only dual-drive index (allow missing Engram shards during expert cache build)
    idx = DualDriveShardIndex(m_dir, engram_dir=engram_dir, require_all_shards=False)
    try:
        layer_shards = _validate_selected_layers(idx, sel_layers)

        # In dry-run mode, inspect any existing cache strictly read-only (never create dirs/files)
        store = ZeroTranscodeDiskStore(
            cache_dir=c_dir,
            model_dir=m_dir,
            create_if_missing=(not dry_run),
            scheme_name=scheme_norm,
            layer_fmt_map=layer_fmt_map,
        )

        selected_total = len(sel_layers) * NUM_EXPERTS
        plan_rows: List[Tuple[int, str, int, int, int, int]] = []
        tot_missing = 0
        tot_read_bytes = 0
        tot_write_bytes = 0
        tot_full_cache_bytes = 0

        for li in sel_layers:
            fmt = store.layer_fmt[li]
            stride = store.layer_stride[li]
            cached_li = 0 if force else store.layer_cached_count(li)
            miss_li = NUM_EXPERTS - cached_li
            tot_missing += miss_li
            tot_read_bytes += miss_li * EXPERT_TOTAL_BYTES
            tot_write_bytes += miss_li * stride
            tot_full_cache_bytes += NUM_EXPERTS * stride
            plan_rows.append((li, layer_shards[li].name, fmt, stride, cached_li, miss_li))

        print(
            f"[V41-CacheBuild] model={m_dir}\n"
            f"[V41-CacheBuild] cache={c_dir} (manifest v{MANIFEST_VERSION})\n"
            f"[V41-CacheBuild] scheme={scheme_norm} | layers={len(sel_layers)}/{NUM_LAYERS} "
            f"| selected={selected_total} | missing={tot_missing} "
            f"| workers={workers} | cpp_threads={num_threads} | prefetch={io_prefetch}",
            flush=True,
        )
        print(
            f"[V41-CacheBuild] planned I/O: read={tot_read_bytes / GIB:.2f} GiB -> "
            f"write={tot_write_bytes / GIB:.3f} GiB (selected full size={tot_full_cache_bytes / GIB:.3f} GiB)",
            flush=True,
        )

        if dry_run:
            for li, shard_name, fmt, stride, cached_li, miss_li in plan_rows:
                print(
                    f"  [DRY-RUN L{li:02d} {FMT_NAMES[fmt]:6s}] shard={shard_name} | "
                    f"cached={cached_li:3d}/{NUM_EXPERTS} | todo={miss_li:3d} | "
                    f"read={(miss_li * EXPERT_TOTAL_BYTES) / GIB:4.2f} GiB -> "
                    f"out={(NUM_EXPERTS * stride) / GIB:4.2f} GiB",
                    flush=True,
                )
            store.close()
            return {
                "dry_run": True,
                "model_dir": str(m_dir),
                "cache_dir": str(c_dir),
                "scheme": scheme_norm,
                "layers": sel_layers,
                "selected_experts": selected_total,
                "already_cached": selected_total - tot_missing,
                "missing_experts": tot_missing,
                "planned_read_gib": round(tot_read_bytes / GIB, 3),
                "planned_write_gib": round(tot_write_bytes / GIB, 3),
                "full_selected_gib": round(tot_full_cache_bytes / GIB, 3),
            }

        if tot_missing == 0:
            store.flush_metadata_atomic()
            print(
                f"[V41-CacheBuild] All {selected_total} selected experts are already 100% cached "
                f"(overall {store.cached_count()}/{TOTAL_EXPERTS}).",
                flush=True,
            )
            store.close()
            return {
                "dry_run": False,
                "scheme": scheme_norm,
                "layers": sel_layers,
                "transcoded_now": 0,
                "cached_total": store.cached_count(),
                "total_experts": TOTAL_EXPERTS,
                "wall_sec": 0.0,
            }

        owns_engine = cpu_engine is None
        shutdown_fn: Callable[[], None] = lambda: None
        if owns_engine:
            eng, shutdown_fn = _load_native_cpu_engine(
                isa=isa, num_threads=num_threads, q2_kernel_mode=q2_kernel_mode
            )
        else:
            eng = cpu_engine

        t_start = time.perf_counter()
        done_now = 0
        read_bytes_done = 0.0
        write_bytes_done = 0.0
        layers_processed = 0

        try:
            for li, shard_name, fmt, stride, _, _ in plan_rows:
                if force:
                    store.clear_layer_bitmap(li)
                missing = [eid for eid in range(NUM_EXPERTS) if not store.has_expert(li, eid, fmt)]
                if not missing:
                    print(
                        f"  [L{li:02d} {FMT_NAMES[fmt]:6s}] skip (384/384 cached)",
                        flush=True,
                    )
                    continue

                t_layer = time.perf_counter()
                last_log = [t_layer]

                def _on_progress(layer_done: int, layer_total: int) -> None:
                    now = time.perf_counter()
                    if layer_done < layer_total and (now - last_log[0]) < 2.0:
                        return
                    last_log[0] = now
                    dt_l = max(1e-3, now - t_layer)
                    r_gbs = (layer_done * EXPERT_TOTAL_BYTES) / GB / dt_l
                    w_gbs = (layer_done * stride) / GB / dt_l
                    tot_done_est = done_now + layer_done
                    dt_all = max(1e-3, now - t_start)
                    rem = max(0, tot_missing - tot_done_est)
                    eta_s = rem / max(1e-3, tot_done_est / dt_all)
                    print(
                        f"  [L{li:02d} {FMT_NAMES[fmt]:6s}] {layer_done:3d}/{layer_total:3d} "
                        f"| R={r_gbs:4.2f} GB/s W={w_gbs:4.2f} GB/s "
                        f"| sel={tot_done_est:5d}/{tot_missing} | ETA={_format_duration(eta_s)}",
                        flush=True,
                    )

                written_li, r_b, w_b = _transcode_layer_pipelined(
                    idx=idx,
                    eng=eng,
                    store=store,
                    li=li,
                    missing=missing,
                    fmt=fmt,
                    stride=stride,
                    workers=workers,
                    io_prefetch=io_prefetch,
                    progress_cb=_on_progress,
                )
                # Atomic checkpoint of bitmap.bin + manifest.json immediately after each layer
                store.flush_metadata_atomic()

                done_now += written_li
                read_bytes_done += r_b
                write_bytes_done += w_b
                layers_processed += 1

                dt_l = max(1e-3, time.perf_counter() - t_layer)
                dt_all = max(1e-3, time.perf_counter() - t_start)
                r_gbs = (r_b / GB) / dt_l
                w_gbs = (w_b / GB) / dt_l
                eps = done_now / dt_all
                eta_s = max(0, tot_missing - done_now) / max(1e-3, eps)
                cached_all = store.cached_count()
                print(
                    f"  [L{li:02d} {FMT_NAMES[fmt]:6s}] DONE +{written_li:3d} ({shard_name}) in {dt_l:5.1f}s "
                    f"| R={r_gbs:4.2f} GB/s W={w_gbs:4.2f} GB/s "
                    f"| total={cached_all:5d}/{TOTAL_EXPERTS} ({100.0 * cached_all / TOTAL_EXPERTS:5.1f}%) "
                    f"| ETA={_format_duration(eta_s)}",
                    flush=True,
                )
        finally:
            # Always persist atomic checkpoint even on KeyboardInterrupt or error
            store.flush_metadata_atomic()
            store.close()
            if owns_engine:
                try:
                    shutdown_fn()
                except Exception:
                    pass

        wall = max(1e-3, time.perf_counter() - t_start)
        summary = {
            "dry_run": False,
            "model_dir": str(m_dir),
            "cache_dir": str(c_dir),
            "scheme": scheme_norm,
            "layers": sel_layers,
            "layers_processed": layers_processed,
            "transcoded_now": done_now,
            "cached_total": store.cached_count(),
            "total_experts": TOTAL_EXPERTS,
            "wall_sec": round(wall, 2),
            "read_gb_per_s": round((read_bytes_done / GB) / wall, 2),
            "write_gb_per_s": round((write_bytes_done / GB) / wall, 2),
            "experts_per_s": round(done_now / wall, 2),
        }
        print(
            f"[V41-CacheBuild] COMPLETE: +{done_now} experts in {_format_duration(wall)} "
            f"| avg R={summary['read_gb_per_s']:.2f} GB/s W={summary['write_gb_per_s']:.2f} GB/s "
            f"| cached={summary['cached_total']}/{TOTAL_EXPERTS}",
            flush=True,
        )
        return summary
    finally:
        idx.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build Resumable V4.1 Zero-Transcode NVMe Expert Cache (Read-Only on Official Checkpoint)"
    )
    ap.add_argument(
        "--model-dir",
        required=True,
        help="Path to read-only official DeepSeek-V4.1-Flash directory",
    )
    ap.add_argument(
        "--engram-dir",
        default="",
        help="Optional override path for Engram shards (if separated from model-dir)",
    )
    ap.add_argument(
        "--cache-dir",
        default="",
        help="Target output directory for L00..L39.qbin, bitmap.bin, and manifest.json",
    )
    ap.add_argument(
        "--scheme",
        default="V41_EDGE5_Q3_MID35_Q2",
        choices=list(V41_ALLOWED_QUANT_SCHEMES),
        help="Per-layer expert quantization scheme (default: V41_EDGE5_Q3_MID35_Q2)",
    )
    ap.add_argument(
        "--core-q3-layers",
        default="",
        help="Optional comma-separated extra layers to upgrade to Q3_G64 (e.g. '14,20')",
    )
    ap.add_argument(
        "--layers",
        default="0..39",
        help="Layer selection: single ('0'), range ('0..39'), or comma list ('0..2,38..39')",
    )
    ap.add_argument(
        "--isa",
        default="auto",
        choices=["auto", "avx512", "avx2"],
        help="Native C++ SIMD ISA backend (default: auto)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel GIL-free C++ transcoder worker threads across experts (default: 8)",
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=12,
        help="C++ engine internal thread count passed to native_bridge (default: 12)",
    )
    ap.add_argument(
        "--q2-kernel-mode",
        type=int,
        default=3,
        help="Native engine Q2 kernel mode parameter (default: 3)",
    )
    ap.add_argument(
        "--io-prefetch",
        type=int,
        default=2,
        help="Async reader/writer ring-buffer depth (0 disables pipelining; default: 2)",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Re-transcode selected layers even if already marked present in bitmap.bin",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate shards and print exact I/O & cache plan without writing files or loading C++ DLL",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    layers = parse_layers_spec(args.layers, num_layers=NUM_LAYERS)
    core_q3 = _parse_int_csv(args.core_q3_layers)
    try:
        build_v41_cache(
            model_dir=Path(args.model_dir),
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            engram_dir=Path(args.engram_dir) if args.engram_dir else None,
            scheme=args.scheme,
            layers=layers,
            core_q3_layers=core_q3,
            isa=args.isa,
            num_threads=args.threads,
            workers=args.workers,
            q2_kernel_mode=args.q2_kernel_mode,
            io_prefetch=args.io_prefetch,
            force=args.force,
            dry_run=args.dry_run,
        )
    except KeyboardInterrupt:
        print("\n[V41-CacheBuild] Interrupted by user; atomic checkpoint saved. Re-run to resume.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
