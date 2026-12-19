"""CausalElastic-750B Local Server: 3D Causal Circuit Explorer + OpenAI / Agent API for DeepSeek-V4.1-Flash.

Usage:
  python -B -m engine.server \\
      --model-dir /path/to/DeepSeek-V4.1-Flash \\
      --engram-dir /path/to/DeepSeek-V4.1-Flash-Engram \\
      --cache-dir /path/to/v41_cache \\
      --port 8787 --ctx-len 131072 --ram-cap-gb 22.0 --diet diet_balanced [--no-browser]
"""

from __future__ import annotations

import argparse
import atexit
import os
import signal
import socket
import sys
import threading
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional

sys.dont_write_bytecode = True
for _st in (sys.stdout, sys.stderr):
    if _st is not None and hasattr(_st, "reconfigure"):
        try:
            _st.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

_DIET_CHOICES = ("auto", "diet_balanced", "diet_tight", "keep_ob_fp8", "diet_plus_ob_fp8", "all_fp8")


def _preflight_check_env() -> Optional[str]:
    """Verify Windows x64 + CUDA PyTorch >= 2.7 + Ampere+ (sm_80) + Triton + AVX2 before importing runtime."""
    if sys.platform != "win32":
        return (
            "[ERROR] v1.0 currently supports Windows x64 + NVIDIA CUDA only (Linux .so loader is not implemented yet).\n"
            "  当前 v1.0 仅支持 Windows x64 + NVIDIA CUDA，暂不支持在 Linux/macOS 上直接运行。"
        )
    if sys.getwindowsversion().build >= 22000:
        try:
            import ctypes
            if int(ctypes.WinDLL("kernel32").IsProcessorFeaturePresent(40)) == 0:
                return (
                    "[ERROR] CPU lacks AVX2 instructions (requires a 2013+ x64 CPU with AVX2; AVX-512 recommended).\n"
                    "  检测到 CPU 不支持 AVX2 指令集（需要 2013 年后的 x64 CPU，推荐 AVX-512）。"
                )
        except Exception:
            pass
    try:
        import torch  # type: ignore
    except Exception as exc:
        return (
            f"[ERROR] PyTorch is not installed ({exc}). Install CUDA PyTorch >= 2.7 first:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
            "  未检测到 PyTorch，请先安装 CUDA 版 PyTorch >= 2.7（不要直接 pip install torch，否则默认装 CPU 版）。"
        )
    if not hasattr(torch, "float8_e8m0fnu") or not hasattr(getattr(torch.cuda, "CUDAGraph", object), "raw_cuda_graph_exec"):
        return (
            f"[ERROR] PyTorch {torch.__version__} is too old (missing float8_e8m0fnu / CUDAGraph API; requires >= 2.7.0).\n"
            "  Note: PyTorch cu124 wheels stop at 2.6.0. Reinstall with cu128 or cu126:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
            f"  当前 PyTorch 版本过低（{torch.__version__}，需要 >= 2.7.0；cu124 最高仅 2.6.0），请改用 cu128 或 cu126 索引安装。"
        )
    if not torch.cuda.is_available():
        return (
            f"[ERROR] CUDA GPU is unavailable (PyTorch {torch.__version__}). Install CUDA PyTorch and an up-to-date NVIDIA driver:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
            f"  未检测到可用 CUDA 显卡（当前 PyTorch {torch.__version__}，可能误装了 CPU 版或缺少 NVIDIA 驱动）。"
        )
    try:
        major, minor = torch.cuda.get_device_capability(0)
        if major < 8:
            name = torch.cuda.get_device_name(0)
            return (
                f"[ERROR] GPU '{name}' (compute capability sm_{major}{minor}) is unsupported; requires NVIDIA Ampere+ (sm_80+, e.g. RTX 30/40/50) for native BF16 Triton kernels.\n"
                f"  检测到显卡 '{name}'（sm_{major}{minor}）不支持；本引擎需要 NVIDIA RTX 30/40/50（Ampere sm_80+）及以上以支持原生 BF16。"
            )
    except Exception:
        pass
    try:
        import triton  # type: ignore  # noqa: F401
    except Exception as exc:
        return (
            f"[ERROR] Triton is not installed ({exc}). Install triton-windows matching your PyTorch minor version:\n"
            "  pip install triton-windows>=3.3.0   (PyTorch 2.7->3.3, 2.8->3.4, 2.9->3.5+)\n"
            "  未检测到 triton-windows，请先运行 pip install -r requirements.txt（不要加 --upgrade）。"
        )
    return None


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """Prevent Windows SO_REUSEADDR from silently allowing two servers to shadow the same port."""

    allow_reuse_address = False


def _auto_worker_threads() -> int:
    """Choose balanced CPU worker threads leaving headroom for Python/CUDA/NVMe/OS."""
    n = int(os.cpu_count() or 12)
    if n >= 20:
        return 16
    if n >= 12:
        return max(4, n - 3)
    if n >= 6:
        return max(4, n - 2)
    return max(2, n - 1)


def _port_already_listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=0.4):
            return True
    except OSError:
        return False


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "CausalElastic-750B (DeepSeek-V4.1-Flash): "
            "3D Causal Circuit Explorer + Elastic Local Inference & OpenAI/Agent API"
        )
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    ap.add_argument(
        "--model-dir",
        default=os.environ.get("DEEPSEEK_MODEL_DIR", "").strip().strip('"'),
        help="Optional official DeepSeek-V4.1-Flash model folder (100%% read-only; or set DEEPSEEK_MODEL_DIR)",
    )
    ap.add_argument(
        "--engram-dir",
        default=os.environ.get("DEEPSEEK_ENGRAM_DIR", "").strip().strip('"'),
        help="Optional separate volume folder containing Engram shards (00047..00048, 100%% read-only; or set DEEPSEEK_ENGRAM_DIR)",
    )
    ap.add_argument(
        "--cache-dir",
        default="",
        help="Optional zero-transcode NVMe expert cache folder (L00.qbin..L39.qbin)",
    )
    ap.add_argument(
        "--ctx-len",
        type=int,
        default=131072,
        help="Context window length (default: 131072 GPU-resident; up to 1048576 tiered 1M)",
    )
    ap.add_argument(
        "--ram-cap-gb",
        type=float,
        default=22.0,
        help="Sealed host RAM cap in GiB (22.0 default for 32 GB PCs; 44.0 wide mode for 64 GB PCs; 0 = auto-detect)",
    )
    ap.add_argument(
        "--diet",
        default="auto",
        choices=_DIET_CHOICES,
        help="GPU attention precision: auto (adaptive: diet_balanced <14.5GB, diet_plus_ob_fp8 <22.5GB, all_fp8 >=22.5GB; strict: all_fp8 >=11.5GB) or explicit preset",
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU native MoE worker threads (0 = auto balanced up to 16 threads for peak DDR5 bandwidth)",
    )
    ap.add_argument(
        "--isa",
        default="auto",
        choices=("auto", "avx512", "avx2"),
        help="Native SIMD kernel ISA (default: auto)",
    )
    ap.add_argument(
        "--gpu-hubs-gb",
        type=float,
        default=-1.0,
        help="GPU idle-VRAM budget in GiB for pinned Universal Hub experts (-1.0 = auto-size from live free VRAM with adaptive headroom; 0.0 = disabled; >0.0 = explicit GiB cap)",
    )
    ap.add_argument(
        "--turbo-lossy",
        "--fast-mode",
        dest="turbo_lossy",
        action="store_true",
        default=True,
        help="Default Dynamic-Precision Adaptive Mode: official read-only 475 GB direct boot, uniform 40-layer Q3_G64 + K256 periphery pool (1/9 size, 0 extra RAM), Tier 1 (e7=3, mid=1, mf=0.50) -> Tier 2 escalation with mass-aware 0-SSD corridor guard (S=1 & Suffix-PLD), 2-hit transient MXFP4_RAW admission with 256-tok decay, async DMA drip-warming, and dynamic RAM-matched GPU Hot-Hubs. Web UI switches Adaptive <-> 0-SSD Circuit Preview in 0 ms; switching to Exact Top-6 reloads resident CPU RAM slabs.",
    )
    ap.add_argument(
        "--strict-exact",
        dest="turbo_lossy",
        action="store_false",
        help="Strict Original Precision Mode: 0%% MoE compression (native MXFP4_RAW) + full 40-layer Exact Top-6 routing + ILQ + Lookahead v2 + untouched MXFP4 GPU Hot-Hubs.",
    )
    ap.add_argument(
        "--s1-lookahead",
        dest="s1_lookahead",
        action="store_true",
        default=True,
        help="Enable speculative S=1 NVMe lookahead prefetching v2 alongside Intra-Layer Queue (default: ON)",
    )
    ap.add_argument(
        "--no-s1-lookahead",
        dest="s1_lookahead",
        action="store_false",
        help="Disable speculative S=1 NVMe lookahead prefetching",
    )
    ap.add_argument(
        "--dspark",
        action="store_true",
        help="Enable native 3-layer DSpark 5-token block speculative decoding (best on 44G+ code workloads)",
    )
    ap.add_argument(
        "--dspark-adaptive",
        dest="dspark_adaptive",
        action="store_true",
        default=True,
        help="Enable online adaptive alpha bypass between DSpark and S=1 CUDA-Graph (default: enabled with --dspark)",
    )
    ap.add_argument(
        "--no-dspark-adaptive",
        dest="dspark_adaptive",
        action="store_false",
        help="Disable online adaptive alpha bypass (force always-on DSpark for benchmarking)",
    )
    ap.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    env_err = _preflight_check_env()
    if env_err is not None:
        print("============================================================", flush=True)
        print(f"  {env_err}", flush=True)
        print("============================================================", flush=True)
        return 1

    from engine.kernels.readonly_http import create_live_handler
    from engine.runtime import ElasticV41LocalBackend

    if _port_already_listening(args.host, int(args.port)):
        print("============================================================", flush=True)
        print(f"  [ERROR] Port {args.port} is ALREADY occupied by another running process!", flush=True)
        print(f"  检测到端口 {args.port} 已被另一个服务占用，请先关闭旧窗口或指定 --port 8788。", flush=True)
        print("============================================================", flush=True)
        return 1

    eff_threads = int(args.threads) if int(args.threads) > 0 else _auto_worker_threads()
    backend = ElasticV41LocalBackend(
        model_dir=Path(args.model_dir) if args.model_dir else None,
        engram_dir=Path(args.engram_dir) if args.engram_dir else None,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        kv_seq_cap=int(args.ctx_len),
        ram_cap_gb=float(args.ram_cap_gb),
        diet_preset=str(args.diet),
        num_threads=eff_threads,
        isa=str(args.isa),
        use_dspark=bool(args.dspark),
        dspark_adaptive=bool(args.dspark_adaptive),
        gpu_hot_hub_vram_gb=float(args.gpu_hubs_gb),
        turbo_lossy=bool(args.turbo_lossy),
        s1_lookahead=bool(args.s1_lookahead),
    )

    srv_ref: List[Optional[ExclusiveThreadingHTTPServer]] = [None]
    shutdown_started = threading.Event()

    def _safe_shutdown() -> None:
        backend.shutdown()

    atexit.register(_safe_shutdown)

    def _handle_signal(signum: int, _frame: object) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        print(f"\n[CausalElastic-750B] Signal {signum} received; shutting down cleanly...", flush=True)
        backend.request_stop()
        srv = srv_ref[0]
        if srv is not None:
            threading.Thread(target=srv.shutdown, daemon=True).start()
        else:
            backend.shutdown()
            raise SystemExit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    if args.model_dir:
        print(f"[CausalElastic-750B] Mounting official V4.1 model (100% read-only): {args.model_dir}", flush=True)
        backend.mount_folder(
            Path(args.model_dir),
            engram_dir=Path(args.engram_dir) if args.engram_dir else None,
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        )

    url = f"http://{args.host}:{args.port}/"
    srv = ExclusiveThreadingHTTPServer((args.host, int(args.port)), create_live_handler(backend))
    srv_ref[0] = srv

    ram_lbl = f"{args.ram_cap_gb:.1f} GiB sealed" if args.ram_cap_gb > 0.0 else "auto-detect"
    mounted_name = (
        str((backend.meta or {}).get("model_name") or "").strip()
        or "DeepSeek-V4.1-Flash"
    )
    req_hubs_gb = float(args.gpu_hubs_gb)
    gh_info = backend.gpu_hot_hubs_info or {}
    gh_qm = str(gh_info.get("quant_mode") or "mxfp4").lower()
    hub_q_lbl = "MXFP4 (0%-quant lossless)" if gh_qm == "mxfp4" else f"{gh_qm} (dynamic RAM-matched)"
    if req_hubs_gb < 0.0:
        if gh_info.get("enabled"):
            hubs_lbl = (
                f"auto -> {float(gh_info.get('vram_gib', 0.0)):.2f} GiB "
                f"({int(gh_info.get('loaded', 0))} slots) {hub_q_lbl}"
            )
        else:
            hubs_lbl = f"auto (adaptive VRAM headroom) {hub_q_lbl}"
    elif req_hubs_gb == 0.0:
        hubs_lbl = "disabled"
    else:
        if gh_info.get("enabled"):
            hubs_lbl = (
                f"{req_hubs_gb:.2f} GiB cap -> {float(gh_info.get('vram_gib', 0.0)):.2f} GiB "
                f"({int(gh_info.get('loaded', 0))} slots) {hub_q_lbl}"
            )
        else:
            hubs_lbl = f"{req_hubs_gb:.2f} GiB {hub_q_lbl}"
    ds_lbl = (
        ("on (adaptive)" if args.dspark_adaptive else "on (always-on)")
        if args.dspark
        else "off"
    )
    mode_lbl = (
        "DYNAMIC-PRECISION ADAPTIVE (Default · Official 475 GB Direct Read · All-40L Q3_G64 + K256 + Tier 1->2 + Mass-Aware Guard + Transient MXFP4_RAW + GPU Hot-Hubs)"
        if args.turbo_lossy
        else "STRICT ORIGINAL PRECISION (--strict-exact · 0% Compression · Native MXFP4_RAW + Exact Top-6 + ILQ + Lookahead v2 + GPU Hot-Hubs)"
    )
    print("============================================================", flush=True)
    print(f"  CausalElastic-750B Server Ready ({mounted_name})", flush=True)
    print(f"  Mode                  : {mode_lbl}", flush=True)
    print(f"  3D Causal Explorer UI : {url}", flush=True)
    print(f"  OpenAI / Agent API    : {url}v1", flush=True)
    print(f"  Context Window        : {int(args.ctx_len):,} tokens", flush=True)
    print(f"  Host RAM Budget       : {ram_lbl} | Attention Diet: {args.diet}", flush=True)
    print(f"  GPU Hot-Hubs / DSpark : {hubs_lbl} | DSpark: {ds_lbl}", flush=True)
    print("============================================================", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            srv.server_close()
        except Exception:
            pass
        backend.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
