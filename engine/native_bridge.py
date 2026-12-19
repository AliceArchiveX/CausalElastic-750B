"""Standalone zero-copy ctypes bridge for DeepSeek-V4.1-Flash Native C++/CUDA Orchestrator.

Loads dual-ISA native SIMD kernels from `engine/bin/`:
  - `elastic_moe_v41_avx512.dll` (AVX-512 VNNI + tiled register-resident Phase-3 + Engram IOCP)
  - `elastic_moe_v41_avx2.dll`   (Universal AVX2 + Engram IOCP)

Locked V4.1 geometry:
  - 40 MoE layers (L0..L39, 0 hash layers), 384 routed experts/layer, H=5120, I=2304
  - Async Windows IOCP OVERLAPPED ReadFile Engram fetcher for L1 & L14 FP8-E4M3FN tables
"""

from __future__ import annotations

import array
import atexit
import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from engine.kernels.formats import (
    D_HIDDEN,
    D_INTER,
    EDGE_Q3_LAYERS,
    FMT_BYTES,
    FMT_MXFP4,
    FMT_MXFP4_EXACT_T,
    FMT_MXFP4_RAW,
    FMT_Q2_G64,
    FMT_Q2_G128,
    FMT_Q3_G64,
    NUM_EXPERTS,
    NUM_LAYERS,
    SEG_NORMAL,
)

BIN_DIR = Path(__file__).resolve().parent / "bin"
DLL_AVX512 = BIN_DIR / "elastic_moe_v41_avx512.dll"
DLL_AVX2 = BIN_DIR / "elastic_moe_v41_avx2.dll"
DEFAULT_EDGE_EXACT2_LAYERS: Tuple[int, ...] = tuple(EDGE_Q3_LAYERS)  # (0, 1, 2, 38, 39)

N_GRP64: int = D_HIDDEN // 64  # 80
ENGRAM_ROWS_PER_TOK: int = 24
ENGRAM_DIM: int = 256
ENGRAM_OUT_DIM: int = ENGRAM_ROWS_PER_TOK * ENGRAM_DIM  # 6144

_ENGINES: Dict[str, "ElasticNativeCpuEngine"] = {}
_CUDART_LIB: Optional[ctypes.CDLL] = None
_CUDART_PATH: Optional[str] = None


def get_cudart_dll_path() -> str:
    global _CUDART_PATH
    if _CUDART_PATH is None:
        torch_root = Path(torch.__file__).resolve().parent
        search_dirs = [
            torch_root / "lib",
            torch_root.parent / "nvidia" / "cuda_runtime" / "bin",
            Path(sys.prefix) / "Library" / "bin",
        ]
        cands: List[Path] = []
        for d in search_dirs:
            if d.is_dir():
                cands = sorted(d.glob("cudart64_*.dll"))
                if cands:
                    break
        if not cands:
            raise FileNotFoundError(f"Could not locate cudart64_*.dll in {[str(d) for d in search_dirs]}")
        _CUDART_PATH = str(cands[0])
    return _CUDART_PATH


def get_cudart_lib() -> ctypes.CDLL:
    global _CUDART_LIB
    if _CUDART_LIB is None:
        lib = ctypes.CDLL(get_cudart_dll_path())
        lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        lib.cudaHostAlloc.restype = ctypes.c_int
        lib.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        lib.cudaHostGetDevicePointer.restype = ctypes.c_int
        lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
        lib.cudaFreeHost.restype = ctypes.c_int
        _CUDART_LIB = lib
    return _CUDART_LIB


class MappedHostBuffer:
    """CUDA UVA mapped pinned host memory accessible simultaneously by CPU and GPU kernels."""

    def __init__(self, nbytes: int, zero_init: bool = True) -> None:
        self.nbytes = int(nbytes)
        self._cudart = get_cudart_lib()
        hp = ctypes.c_void_p(0)
        rc = self._cudart.cudaHostAlloc(ctypes.byref(hp), self.nbytes, 2)  # cudaHostAllocMapped
        if rc != 0 or not hp.value:
            raise RuntimeError(f"cudaHostAllocMapped({self.nbytes}) failed rc={rc}")
        dp = ctypes.c_void_p(0)
        rc2 = self._cudart.cudaHostGetDevicePointer(ctypes.byref(dp), hp, 0)
        if rc2 != 0 or not dp.value:
            self._cudart.cudaFreeHost(hp)
            raise RuntimeError(f"cudaHostGetDevicePointer failed rc={rc2}")
        self.host_ptr: int = int(hp.value)
        self.dev_ptr: int = int(dp.value)
        self._hp = hp
        if zero_init:
            ctypes.memset(self.host_ptr, 0, self.nbytes)

    def as_int32_array(self, count: int):
        return (ctypes.c_int32 * count).from_address(self.host_ptr)

    def as_float_array(self, count: int):
        return (ctypes.c_float * count).from_address(self.host_ptr)

    def zero(self) -> None:
        if self.host_ptr:
            ctypes.memset(self.host_ptr, 0, self.nbytes)

    def free(self) -> None:
        if self._hp and self._hp.value:
            try:
                self._cudart.cudaFreeHost(self._hp)
            except Exception:
                pass
            self._hp = ctypes.c_void_p(0)
            self.host_ptr = 0
            self.dev_ptr = 0

    def __del__(self) -> None:
        self.free()


def detect_host_isa() -> str:
    if sys.platform == "win32" and sys.getwindowsversion().build >= 22000:
        if int(ctypes.WinDLL("kernel32").IsProcessorFeaturePresent(40)) == 0:
            raise RuntimeError("CPU does not support AVX2 (required by native V4.1 kernels; 2013+ x64 CPU needed).")
    if DLL_AVX2.exists():
        lib = ctypes.CDLL(str(DLL_AVX2))
        lib.em_host_supports_avx512_vnni.restype = ctypes.c_int
        if lib.em_host_supports_avx512_vnni() == 1 and DLL_AVX512.exists():
            return "avx512"
        return "avx2"
    if DLL_AVX512.exists():
        return "avx512"
    raise FileNotFoundError(f"Native V4.1 DLLs not found in {BIN_DIR}")


def _as_i64_ptr(obj: Optional[Union[torch.Tensor, int]]) -> ctypes.POINTER(ctypes.c_int64):
    if obj is None:
        return ctypes.POINTER(ctypes.c_int64)()
    if isinstance(obj, torch.Tensor):
        if obj.dtype != torch.int64 or not obj.is_contiguous() or obj.device.type != "cpu":
            raise ValueError("Expected contiguous CPU int64 tensor for Engram row IDs")
        return ctypes.cast(int(obj.data_ptr()), ctypes.POINTER(ctypes.c_int64))
    return ctypes.cast(int(obj), ctypes.POINTER(ctypes.c_int64))


def _as_void_ptr(obj: Optional[Union[torch.Tensor, int]]) -> ctypes.c_void_p:
    if obj is None:
        return ctypes.c_void_p(0)
    if isinstance(obj, torch.Tensor):
        if obj.dtype != torch.bfloat16 or not obj.is_contiguous() or obj.device.type != "cpu":
            raise ValueError("Expected contiguous CPU bfloat16 tensor for Engram output buffer")
        return ctypes.c_void_p(int(obj.data_ptr()))
    return ctypes.c_void_p(int(obj))


class ElasticNativeCpuEngine:
    """Native multi-thread AVX-512 VNNI / AVX2 MoE engine + Zero-RAM Engram IOCP fetcher."""

    def __init__(
        self,
        isa: str = "auto",
        num_threads: int = 12,
        q2_kernel_mode: int = 3,
        init_cudart: bool = True,
    ) -> None:
        req = isa.lower().strip()
        if req == "auto":
            req = detect_host_isa()
        if req == "avx512":
            dll_path = DLL_AVX512
        elif req == "avx2":
            dll_path = DLL_AVX2
        else:
            raise ValueError(f"Unsupported ISA: {isa}")
        if not dll_path.exists():
            raise FileNotFoundError(f"Missing native V4.1 DLL: {dll_path}")

        self.dll_path = dll_path
        self.lib = ctypes.CDLL(str(dll_path))
        self._bind()
        self.isa_name: str = self.lib.em_get_isa_name().decode("ascii")
        self.supports_avx512_vnni: bool = (int(self.lib.em_host_supports_avx512_vnni()) == 1)
        self.cudart_ready: bool = False
        if init_cudart:
            cudart_path = get_cudart_dll_path()
            # Preload via Unicode LoadLibraryExW so em_init_cudart (LoadLibraryA) matches the already-loaded
            # module by pure-ASCII basename even when PyTorch lives under a non-ASCII (e.g. CJK) path.
            try:
                get_cudart_lib()
            except Exception:
                pass
            rc_cu = -1
            tried_args: List[bytes] = []
            try:
                tried_args.append(os.path.basename(cudart_path).encode("ascii"))
            except UnicodeEncodeError:
                pass
            try:
                tried_args.append(cudart_path.encode("mbcs", errors="strict"))
            except (LookupError, UnicodeEncodeError):
                pass
            tried_args.append(cudart_path.encode("utf-8"))
            for arg_b in tried_args:
                rc_cu = int(self.lib.em_init_cudart(arg_b))
                if rc_cu == 0:
                    break
            if rc_cu != 0:
                raise RuntimeError(f"em_init_cudart({cudart_path}) failed rc={rc_cu}")
            self.cudart_ready = True
        self.set_num_threads(num_threads)
        self.set_q2_kernel_mode(q2_kernel_mode)

        self._c_ptrs = (ctypes.c_uint64 * NUM_EXPERTS)()
        self._c_fmts = (ctypes.c_uint8 * NUM_EXPERTS)()
        self._c_offs = (ctypes.c_int32 * (NUM_EXPERTS + 1))()
        self._c_tids = (ctypes.c_int32 * 4096)()
        self._c_wts = (ctypes.c_float * 4096)()
        self._c_stats = (ctypes.c_int32 * 3)()
        self._null_stats = ctypes.POINTER(ctypes.c_int32)()
        self._c_timings = (ctypes.c_double * 6)()
        self._null_timings = ctypes.POINTER(ctypes.c_double)()
        self._c_eff_k = (ctypes.c_int32 * 2)()
        self._c_h0 = (ctypes.c_int32 * 8)()
        self._c_h1 = (ctypes.c_int32 * 8)()
        self._c_h2 = (ctypes.c_int32 * 8)()
        self._c_br1 = (ctypes.c_float * 64)()
        self._c_br2 = (ctypes.c_float * 64)()
        self._c_missing = (ctypes.c_int32 * NUM_EXPERTS)()
        self._c_exact_n = (ctypes.c_int32 * 64)()
        self._c_rt_idx = (ctypes.c_int32 * (64 * 6))()
        self._c_rt_sc = (ctypes.c_float * (64 * 6))()
        self._c_rt_k = (ctypes.c_int32 * 64)()
        self._c_corr_mass = (ctypes.c_float * 64)()
        self._c_corr_nsel = (ctypes.c_int32 * 64)()
        self._c_la_stats = (ctypes.c_int64 * 7)()
        self._c_la_hit_li = (ctypes.c_int32 * 128)()
        self._c_la_hit_eid = (ctypes.c_int32 * 128)()
        self._c_la_lead_d = (ctypes.c_int32 * 6)()
        self._c_la_pred_k = (ctypes.c_int32 * 6)()
        self._c_ilq_stats = (ctypes.c_int64 * 6)()
        self._c_ilq_p_li = (ctypes.c_int32 * 256)()
        self._c_ilq_p_eid = (ctypes.c_int32 * 256)()
        self._c_ilq_p_fmt = (ctypes.c_uint8 * 256)()
        self._c_ilq_p_ptr = (ctypes.c_uint64 * 256)()
        self._c_ilq_r_fmt = (ctypes.c_uint8 * 256)()
        self._c_ilq_r_ptr = (ctypes.c_uint64 * 256)()
        self._c_engram_stats = (ctypes.c_int64 * 6)()

    def _bind(self) -> None:
        c_vp = ctypes.c_void_p
        c_i = ctypes.c_int
        c_i32 = ctypes.c_int32
        c_i64 = ctypes.c_int64
        c_f = ctypes.c_float
        c_u8 = ctypes.c_uint8
        c_u16 = ctypes.c_uint16
        c_u64 = ctypes.c_uint64
        c_u64p = ctypes.POINTER(c_u64)
        c_u8p = ctypes.POINTER(c_u8)
        c_u16p = ctypes.POINTER(c_u16)
        c_i32p = ctypes.POINTER(c_i32)
        c_i64p = ctypes.POINTER(c_i64)
        c_fp = ctypes.POINTER(c_f)
        c_dp = ctypes.POINTER(ctypes.c_double)

        self.lib.em_get_isa_name.restype = ctypes.c_char_p
        self.lib.em_host_supports_avx512.restype = c_i
        self.lib.em_host_supports_avx512_vnni.argtypes = []
        self.lib.em_host_supports_avx512_vnni.restype = c_i
        self.lib.em_set_num_threads.argtypes = [c_i]
        self.lib.em_get_num_threads.restype = c_i
        self.lib.em_set_pin_affinity.argtypes = [c_i]
        self.lib.em_decode_spin_begin.argtypes = [c_i]
        self.lib.em_decode_spin_end.argtypes = []
        self.lib.em_shutdown.argtypes = []

        self.lib.em_register_expert.argtypes = [c_i, c_i, c_u64, c_u8]
        self.lib.em_evict_expert.argtypes = [c_i, c_i]
        self.lib.em_clear_experts.argtypes = []
        if hasattr(self.lib, "em_register_periphery"):
            self.lib.em_register_periphery.argtypes = [c_i, c_i, c_u64]
            self.lib.em_evict_periphery.argtypes = [c_i, c_i]
            self.lib.em_clear_periphery.argtypes = [c_i]
            self.lib.em_set_periphery_active.argtypes = [c_i, c_i]
            self.lib.em_get_periphery_hits.argtypes = []
            self.lib.em_get_periphery_hits.restype = ctypes.c_int64
            self.lib.em_reset_periphery_hits.argtypes = []
            self.lib.em_compact_q3_to_k256.argtypes = [c_i, c_i, c_vp, c_vp]
            self.lib.em_compact_q3_to_k256.restype = c_i

        self.lib.em_transcode_mxfp4_to_q2_g64_st.argtypes = [c_vp, c_vp]
        self.lib.em_transcode_mxfp4_to_q3_g64_st.argtypes = [c_vp, c_vp]
        self.lib.em_transcode_mxfp4_to_q2_g128_st.argtypes = [c_vp, c_vp]
        self.lib.em_repack_mxfp4_dn_t_inplace_st.argtypes = [c_vp]
        self.lib.em_repack_mxfp4_raw_to_exact_t_st.argtypes = [c_vp]
        self.lib.em_repack_mxfp4_exact_t_to_raw_st.argtypes = [c_vp]
        self.lib.em_repack_mxfp4_exact_t_batch_mt.argtypes = [c_u64p, c_i, c_i]
        self.lib.em_transcode_mxfp4_batch_mt.argtypes = [c_u64p, c_u64p, c_u8p, c_i]
        self.lib.em_transcode_mxfp4_batch_mt.restype = None
        self.lib.em_unpack_q3_to_soa_st.argtypes = [c_vp, c_u16p, c_u8p, c_u16p]

        self.lib.em_sparse_s1_direct.argtypes = [
            c_i, c_vp, c_i, c_vp, c_vp,
            c_i, c_i, c_i, c_f, c_f, c_f, c_f, c_vp, c_i, c_i32p,
        ]
        self.lib.em_sparse_s1_direct.restype = c_i

        self.lib.em_sparse_csr_sync.argtypes = [
            c_vp, c_i, c_i, c_i,
            c_u64p, c_u8p, c_i32p, c_i32p, c_fp,
            c_f, c_f, c_f, c_vp, c_i, c_i32p,
        ]

        self.lib.em_init_cudart.argtypes = [ctypes.c_char_p]
        self.lib.em_init_cudart.restype = c_i
        self.lib.em_set_plan_header.argtypes = [
            c_i, c_u64, c_u64, c_u64, c_u64, c_u64, c_u64,
            c_u64, c_u64, c_u64, c_u64, c_u64, c_u64,
        ]
        self.lib.em_set_plan_segment.argtypes = [
            c_i, c_i, c_i, c_i, c_i, c_i, c_f, c_f, c_f, c_f, c_u64, c_u64,
        ]
        self.lib.em_update_segment_params.argtypes = [c_i, c_i, c_i, c_f, c_f]
        self.lib.em_set_segment_type.argtypes = [c_i, c_i]
        self.lib.em_set_hash_hints.argtypes = [c_i32p, c_i, c_i32p, c_i, c_i32p, c_i]
        self.lib.em_run_all_segments_s1.argtypes = [
            c_i, c_i, c_i32, c_f, c_f, c_i, c_i, c_i, c_i, c_dp, c_i32p,
        ]
        self.lib.em_run_all_segments_s1.restype = c_i

        self.lib.em_update_all_segment_betas.argtypes = [c_i, c_fp, c_fp]
        self.lib.em_update_all_segment_betas.restype = None

        self.lib.em_set_q2_kernel_mode.argtypes = [c_i]
        self.lib.em_set_q2_kernel_mode.restype = None
        self.lib.em_get_q2_kernel_mode.argtypes = []
        self.lib.em_get_q2_kernel_mode.restype = c_i

        self.lib.em_set_fused_batch_enabled.argtypes = [c_i]
        self.lib.em_set_fused_batch_enabled.restype = None
        self.lib.em_get_fused_batch_enabled.argtypes = []
        self.lib.em_get_fused_batch_enabled.restype = c_i

        self.lib.em_q2q3_prefill_batch_vnni.argtypes = [
            c_i, c_vp, c_i, c_i, c_i32p, c_fp,
            c_i, c_i, c_i, c_f, c_f, c_f, c_f,
            c_vp, c_i, c_i32p, c_i,
        ]
        self.lib.em_q2q3_prefill_batch_vnni.restype = c_i

        self.lib.em_run_batch_fused_v41.argtypes = [
            c_i, c_vp, c_i, c_i, c_i32p, c_fp,
            c_i, c_i, c_i, c_f, c_f, c_f, c_f,
            c_vp, c_i, c_i32p, c_i,
        ]
        self.lib.em_run_batch_fused_v41.restype = c_i

        self.lib.em_set_elastic_routing.argtypes = [c_i, c_i, c_i, c_i32p, c_i]
        self.lib.em_set_elastic_routing.restype = None
        self.lib.em_get_elastic_enabled.argtypes = []
        self.lib.em_get_elastic_enabled.restype = c_i
        self.lib.em_set_elastic_mass_floor.argtypes = [c_f]
        self.lib.em_set_elastic_mass_floor.restype = None
        self.lib.em_get_elastic_mass_floor.argtypes = []
        self.lib.em_get_elastic_mass_floor.restype = c_f
        self.lib.em_get_last_routing.argtypes = [c_i32p, c_fp, c_i32p, c_i]
        self.lib.em_get_last_routing.restype = None
        self.lib.em_get_last_corridor_health.argtypes = [c_fp, c_i32p, c_i]
        self.lib.em_get_last_corridor_health.restype = None
        if hasattr(self.lib, "em_get_last_skipped_routing"):
            self.lib.em_get_last_skipped_routing.argtypes = [c_i32p, c_fp, c_i32p, c_i]
            self.lib.em_get_last_skipped_routing.restype = None

        self.lib.em_init_lookahead_store.argtypes = [
            ctypes.c_char_p, c_u8p, c_u64p, c_u8p, c_i, c_i, c_i,
        ]
        self.lib.em_init_lookahead_store.restype = c_i
        self.lib.em_init_lookahead_mxfp4_raw.argtypes = [
            ctypes.POINTER(ctypes.c_char_p), c_i, ctypes.POINTER(ctypes.c_int16), c_u64p, c_i, c_i,
        ]
        self.lib.em_init_lookahead_mxfp4_raw.restype = c_i
        self.lib.em_init_lookahead_q2q3_hybrid.argtypes = [
            ctypes.c_char_p, c_u8p, c_u64p, c_u8p,
            ctypes.POINTER(ctypes.c_char_p), c_i, ctypes.POINTER(ctypes.c_int16), c_u64p,
            c_i, c_i, c_i,
        ]
        self.lib.em_init_lookahead_q2q3_hybrid.restype = c_i
        self.lib.em_read_mxfp4_raw_sync.argtypes = [c_i, c_i, c_vp]
        self.lib.em_read_mxfp4_raw_sync.restype = c_i
        self.lib.em_set_lookahead_gate.argtypes = [c_i, c_vp, c_vp, c_vp]
        self.lib.em_set_lookahead_gate.restype = c_i
        self.lib.em_set_lookahead_config.argtypes = [c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i]
        self.lib.em_set_lookahead_config.restype = None
        self.lib.em_set_lookahead_config_v2.argtypes = [c_i, c_i32p, c_i32p, c_i]
        self.lib.em_set_lookahead_config_v2.restype = None
        self.lib.em_set_lookahead_prompt_prior.argtypes = [c_fp, c_f]
        self.lib.em_set_lookahead_prompt_prior.restype = None
        self.lib.em_lookahead_submit_layer_x.argtypes = [c_u64, c_i, c_vp]
        self.lib.em_lookahead_submit_layer_x.restype = None
        self.lib.em_lookahead_try_resolve.argtypes = [c_i, c_i, c_i, c_u64p, c_u8p, c_i32p]
        self.lib.em_lookahead_try_resolve.restype = c_i
        self.lib.em_lookahead_unpin_slot.argtypes = [c_i]
        self.lib.em_lookahead_unpin_slot.restype = None
        self.lib.em_clear_lookahead_staging.argtypes = []
        self.lib.em_clear_lookahead_staging.restype = None
        self.lib.em_reset_lookahead_stats.argtypes = []
        self.lib.em_reset_lookahead_stats.restype = None
        self.lib.em_get_lookahead_stats.argtypes = [c_i64p]
        self.lib.em_get_lookahead_stats.restype = None
        self.lib.em_drain_lookahead_hits.argtypes = [c_i32p, c_i32p, c_i]
        self.lib.em_drain_lookahead_hits.restype = c_i
        self.lib.em_copy_lookahead_slot.argtypes = [c_i, c_i, c_vp, ctypes.c_size_t]
        self.lib.em_copy_lookahead_slot.restype = c_i
        self.lib.em_shutdown_lookahead_store.argtypes = []
        self.lib.em_shutdown_lookahead_store.restype = None

        # Intra-Layer RAM-First + Async-SSD Concurrent Queue C ABI
        self.lib.em_set_intra_layer_queue.argtypes = [c_i]
        self.lib.em_set_intra_layer_queue.restype = None
        self.lib.em_get_intra_layer_queue.argtypes = []
        self.lib.em_get_intra_layer_queue.restype = c_i
        self.lib.em_set_ilq_promote_min_hits.argtypes = [c_i, c_i]
        self.lib.em_set_ilq_promote_min_hits.restype = None
        self.lib.em_reset_ilq_miss_seen.argtypes = []
        self.lib.em_reset_ilq_miss_seen.restype = None
        self.lib.em_decay_ilq_miss_seen.argtypes = []
        self.lib.em_decay_ilq_miss_seen.restype = None
        self.lib.em_is_lookahead_initialized.argtypes = []
        self.lib.em_is_lookahead_initialized.restype = c_i
        self.lib.em_reset_ilq_stats.argtypes = []
        self.lib.em_reset_ilq_stats.restype = None
        self.lib.em_get_ilq_stats.argtypes = [c_i64p]
        self.lib.em_get_ilq_stats.restype = None
        self.lib.em_ilq_push_free_slot.argtypes = [c_u8, c_u64]
        self.lib.em_ilq_push_free_slot.restype = c_i
        self.lib.em_ilq_free_slot_count.argtypes = [c_u8]
        self.lib.em_ilq_free_slot_count.restype = c_i
        self.lib.em_ilq_drain_promoted.argtypes = [c_i32p, c_i32p, c_u8p, c_u64p, c_i]
        self.lib.em_ilq_drain_promoted.restype = c_i
        self.lib.em_ilq_reclaim_free_slots.argtypes = [c_u8p, c_u64p, c_i]
        self.lib.em_ilq_reclaim_free_slots.restype = c_i
        self.lib.em_set_ablation_mask.argtypes = [c_i32p, c_i32p, c_i]
        self.lib.em_set_ablation_mask.restype = None
        self.lib.em_clear_ablation_mask.argtypes = []
        self.lib.em_clear_ablation_mask.restype = None

        self.lib.em_set_gpu_hub_mask.argtypes = [c_i, c_i32p, c_i]
        self.lib.em_set_gpu_hub_mask.restype = None
        self.lib.em_clear_gpu_hub_mask.argtypes = []
        self.lib.em_clear_gpu_hub_mask.restype = None

        # Zero-RAM Async Windows IOCP Engram Fetcher C ABI
        self.lib.em_engram_init.argtypes = [
            ctypes.c_char_p, c_u64, c_u64, c_u64,
            ctypes.c_char_p, c_u64, c_u64, c_u64,
            c_i, c_i,
        ]
        self.lib.em_engram_init.restype = c_i
        self.lib.em_engram_prefetch_s1.argtypes = [c_u64, c_i64p, c_vp, c_i64p, c_vp]
        self.lib.em_engram_prefetch_s1.restype = c_i
        self.lib.em_engram_wait_s1.argtypes = [c_i, c_u64]
        self.lib.em_engram_wait_s1.restype = c_i
        self.lib.em_engram_fetch_batch.argtypes = [c_i, c_i64p, c_i, c_vp]
        self.lib.em_engram_fetch_batch.restype = c_i
        self.lib.em_engram_get_stats.argtypes = [c_i64p]
        self.lib.em_engram_get_stats.restype = None
        self.lib.em_engram_shutdown.argtypes = []
        self.lib.em_engram_shutdown.restype = None

    def set_num_threads(self, n: int) -> None:
        self.lib.em_set_num_threads(int(n))
        self.num_threads = int(self.lib.em_get_num_threads())

    def set_pin_affinity(self, enable: bool) -> None:
        self.lib.em_set_pin_affinity(1 if enable else 0)

    def decode_spin_begin(self, timeout_us: int = 4000) -> None:
        self.lib.em_decode_spin_begin(int(timeout_us))

    def decode_spin_end(self) -> None:
        self.lib.em_decode_spin_end()

    def register_expert(self, layer_idx: int, eid: int, ptr: int, fmt: int) -> None:
        self.lib.em_register_expert(int(layer_idx), int(eid), int(ptr), int(fmt))

    def evict_expert(self, layer_idx: int, eid: int) -> None:
        self.lib.em_evict_expert(int(layer_idx), int(eid))

    def clear_experts(self) -> None:
        self.lib.em_clear_experts()

    def register_periphery(self, layer_idx: int, eid: int, ptr: int) -> None:
        if hasattr(self.lib, "em_register_periphery"):
            self.lib.em_register_periphery(int(layer_idx), int(eid), int(ptr))

    def evict_periphery(self, layer_idx: int, eid: int) -> None:
        if hasattr(self.lib, "em_evict_periphery"):
            self.lib.em_evict_periphery(int(layer_idx), int(eid))

    def clear_periphery(self, free_ema: bool = False) -> None:
        if hasattr(self.lib, "em_clear_periphery"):
            self.lib.em_clear_periphery(1 if free_ema else 0)

    def set_periphery_active(self, active: bool, track_ema: bool = True) -> None:
        if hasattr(self.lib, "em_set_periphery_active"):
            self.lib.em_set_periphery_active(1 if active else 0, 1 if track_ema else 0)

    def get_periphery_hits(self) -> int:
        if hasattr(self.lib, "em_get_periphery_hits"):
            return int(self.lib.em_get_periphery_hits())
        return 0

    def reset_periphery_hits(self) -> None:
        if hasattr(self.lib, "em_reset_periphery_hits"):
            self.lib.em_reset_periphery_hits()

    def compact_q3_to_k256(self, layer_idx: int, eid: int, src_q3: torch.Tensor, dst_k256: torch.Tensor) -> int:
        if not hasattr(self.lib, "em_compact_q3_to_k256"):
            return -1
        return int(self.lib.em_compact_q3_to_k256(
            int(layer_idx), int(eid),
            ctypes.c_void_p(int(src_q3.data_ptr())),
            ctypes.c_void_p(int(dst_k256.data_ptr())),
        ))

    def shutdown(self) -> None:
        try:
            self.lib.em_decode_spin_end()
            self.lib.em_clear_experts()
            self.lib.em_engram_shutdown()
            self.lib.em_shutdown()
        except Exception:
            pass

    def set_q2_kernel_mode(self, mode: int) -> None:
        self.lib.em_set_q2_kernel_mode(int(mode))

    def get_q2_kernel_mode(self) -> int:
        return int(self.lib.em_get_q2_kernel_mode())

    def transcode_expert(
        self,
        raw_mxfp4_buf: torch.Tensor,
        target_fmt: int,
        dst_buf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if target_fmt == FMT_Q2_G128:
            dst = dst_buf if dst_buf is not None else torch.empty((FMT_BYTES[FMT_Q2_G128],), dtype=torch.uint8)
            self.lib.em_transcode_mxfp4_to_q2_g128_st(
                ctypes.c_void_p(int(raw_mxfp4_buf.data_ptr())),
                ctypes.c_void_p(int(dst.data_ptr())),
            )
            return dst
        if target_fmt == FMT_Q2_G64:
            dst = dst_buf if dst_buf is not None else torch.empty((FMT_BYTES[FMT_Q2_G64],), dtype=torch.uint8)
            self.lib.em_transcode_mxfp4_to_q2_g64_st(
                ctypes.c_void_p(int(raw_mxfp4_buf.data_ptr())),
                ctypes.c_void_p(int(dst.data_ptr())),
            )
            return dst
        if target_fmt == FMT_Q3_G64:
            dst = dst_buf if dst_buf is not None else torch.empty((FMT_BYTES[FMT_Q3_G64],), dtype=torch.uint8)
            self.lib.em_transcode_mxfp4_to_q3_g64_st(
                ctypes.c_void_p(int(raw_mxfp4_buf.data_ptr())),
                ctypes.c_void_p(int(dst.data_ptr())),
            )
            return dst
        if target_fmt == FMT_MXFP4_EXACT_T:
            self.lib.em_repack_mxfp4_raw_to_exact_t_st(ctypes.c_void_p(int(raw_mxfp4_buf.data_ptr())))
            return raw_mxfp4_buf
        if target_fmt == FMT_MXFP4_RAW:
            return raw_mxfp4_buf
        self.lib.em_repack_mxfp4_dn_t_inplace_st(ctypes.c_void_p(int(raw_mxfp4_buf.data_ptr())))
        return raw_mxfp4_buf

    def repack_mxfp4_raw_to_exact_t_st(self, buf: torch.Tensor) -> torch.Tensor:
        self.lib.em_repack_mxfp4_raw_to_exact_t_st(ctypes.c_void_p(int(buf.data_ptr())))
        return buf

    def repack_mxfp4_exact_t_to_raw_st(self, buf: torch.Tensor) -> torch.Tensor:
        self.lib.em_repack_mxfp4_exact_t_to_raw_st(ctypes.c_void_p(int(buf.data_ptr())))
        return buf

    def repack_mxfp4_exact_t_batch_mt(self, ptrs: Sequence[int], to_exact_t: bool = True) -> None:
        n = len(ptrs)
        if n <= 0:
            return
        c_arr = (ctypes.c_uint64 * n)(*(int(p) for p in ptrs))
        self.lib.em_repack_mxfp4_exact_t_batch_mt(c_arr, int(n), 1 if to_exact_t else 0)

    def transcode_mxfp4_batch_mt(
        self,
        raw_ptrs: Sequence[int],
        dst_ptrs: Sequence[int],
        target_fmts: Sequence[int],
    ) -> None:
        n = min(len(raw_ptrs), len(dst_ptrs), len(target_fmts))
        if n <= 0:
            return
        c_raw = (ctypes.c_uint64 * n)(*(int(p) for p in raw_ptrs[:n]))
        c_dst = (ctypes.c_uint64 * n)(*(int(p) for p in dst_ptrs[:n]))
        c_fmt = (ctypes.c_uint8 * n)(*(int(f) for f in target_fmts[:n]))
        self.lib.em_transcode_mxfp4_batch_mt(c_raw, c_dst, c_fmt, int(n))

    def transcode_expert_mt(
        self,
        raw_mxfp4_buf: torch.Tensor,
        target_fmt: int,
        dst_buf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fmt = int(target_fmt)
        if fmt not in (FMT_Q2_G64, FMT_Q3_G64):
            return self.transcode_expert(raw_mxfp4_buf, fmt)
        dst = dst_buf if dst_buf is not None else torch.empty((FMT_BYTES[fmt],), dtype=torch.uint8)
        self.transcode_mxfp4_batch_mt([int(raw_mxfp4_buf.data_ptr())], [int(dst.data_ptr())], [fmt])
        return dst

    def unpack_q3_to_soa(self, q3_buf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hdr = torch.empty((3, D_INTER, N_GRP64, 2), dtype=torch.float16)
        pq2 = torch.empty((3, D_INTER, N_GRP64, 16), dtype=torch.uint8)
        qh = torch.empty((3, D_INTER, N_GRP64, 4), dtype=torch.uint16)
        self.lib.em_unpack_q3_to_soa_st(
            ctypes.c_void_p(int(q3_buf.data_ptr())),
            ctypes.cast(int(hdr.data_ptr()), ctypes.POINTER(ctypes.c_uint16)),
            ctypes.cast(int(pq2.data_ptr()), ctypes.POINTER(ctypes.c_uint8)),
            ctypes.cast(int(qh.data_ptr()), ctypes.POINTER(ctypes.c_uint16)),
        )
        return hdr, pq2, qh

    def set_segment_type(self, seg_idx: int, seg_type: int) -> None:
        self.lib.em_set_segment_type(int(seg_idx), int(seg_type))

    def set_hash_hints(self, h0: Sequence[int] = (), h1: Sequence[int] = (), h2: Sequence[int] = ()) -> None:
        k0, k1, k2 = min(len(h0), 8), min(len(h1), 8), min(len(h2), 8)
        for i in range(k0):
            self._c_h0[i] = int(h0[i])
        for i in range(k1):
            self._c_h1[i] = int(h1[i])
        for i in range(k2):
            self._c_h2[i] = int(h2[i])
        self.lib.em_set_hash_hints(self._c_h0, k0, self._c_h1, k1, self._c_h2, k2)

    def update_all_segment_betas(self, br1_list: Sequence[float], br2_list: Sequence[float]) -> None:
        n = min(len(br1_list), len(br2_list), 64)
        for i in range(n):
            self._c_br1[i] = float(br1_list[i])
            self._c_br2[i] = float(br2_list[i])
        self.lib.em_update_all_segment_betas(n, self._c_br1, self._c_br2)

    def run_s1_direct(
        self,
        layer_idx: int,
        x_cpu: torch.Tensor,
        idx_i32_cpu: torch.Tensor,
        sc_f32_cpu: torch.Tensor,
        out_cpu: torch.Tensor,
        k_use: int,
        r_scale: float = 1.5,
        is_hash: bool = False,
        swiglu_limit: float = 10.0,
        beta_r_s1: float = 0.0,
        beta_r_s2: float = 0.0,
        record_stats: bool = False,
    ) -> Tuple[int, Optional[Tuple[int, int, int]]]:
        k_raw = int(idx_i32_cpu.numel())
        st_ptr = self._c_stats if record_stats else self._null_stats
        rc = int(self.lib.em_sparse_s1_direct(
            int(layer_idx),
            ctypes.c_void_p(int(x_cpu.data_ptr())),
            1 if x_cpu.dtype == torch.bfloat16 else 0,
            ctypes.c_void_p(int(idx_i32_cpu.data_ptr())),
            ctypes.c_void_p(int(sc_f32_cpu.data_ptr())),
            k_raw,
            int(k_use),
            1 if is_hash else 0,
            float(r_scale),
            float(swiglu_limit),
            float(beta_r_s1),
            float(beta_r_s2),
            ctypes.c_void_p(int(out_cpu.data_ptr())),
            1 if out_cpu.dtype == torch.bfloat16 else 0,
            st_ptr,
        ))
        if record_stats:
            return rc, (int(self._c_stats[0]), int(self._c_stats[1]), int(self._c_stats[2]))
        return rc, None

    def run_csr_sync(
        self,
        x_cpu: torch.Tensor,
        out_cpu: torch.Tensor,
        hit_list: Sequence[int],
        bundles: Dict[int, Tuple[torch.Tensor, int]],
        by_eid: Dict[int, List[Tuple[int, float]]],
        swiglu_limit: float = 10.0,
        beta_r_s1: float = 0.0,
        beta_r_s2: float = 0.0,
        record_stats: bool = False,
    ) -> Optional[Tuple[int, int, int]]:
        S = int(x_cpu.shape[0])
        U = len(hit_list)
        if U > 0:
            cur = 0
            self._c_offs[0] = 0
            for u, eid in enumerate(hit_list):
                buf, fmt = bundles[eid]
                self._c_ptrs[u] = int(buf.data_ptr())
                self._c_fmts[u] = int(fmt)
                for tk, w in by_eid[eid]:
                    self._c_tids[cur] = int(tk)
                    self._c_wts[cur] = float(w)
                    cur += 1
                self._c_offs[u + 1] = cur
        st_ptr = self._c_stats if record_stats else self._null_stats
        self.lib.em_sparse_csr_sync(
            ctypes.c_void_p(int(x_cpu.data_ptr())),
            1 if x_cpu.dtype == torch.bfloat16 else 0,
            S, U,
            self._c_ptrs, self._c_fmts, self._c_offs, self._c_tids, self._c_wts,
            float(swiglu_limit), float(beta_r_s1), float(beta_r_s2),
            ctypes.c_void_p(int(out_cpu.data_ptr())),
            1 if out_cpu.dtype == torch.bfloat16 else 0,
            st_ptr,
        )
        if record_stats:
            return int(self._c_stats[0]), int(self._c_stats[1]), int(self._c_stats[2])
        return None

    @staticmethod
    def _out_mode_code(out_cpu: torch.Tensor, io_headroom: int = 0) -> int:
        if out_cpu.dtype == torch.bfloat16:
            return 1
        if out_cpu.dtype == torch.float64:
            if int(io_headroom) >= 3:
                return 4
            if int(io_headroom) > 0:
                return 3
            return 2
        return 0

    def run_prefill_layer_direct(
        self,
        layer_idx: int,
        x_cpu: torch.Tensor,
        idx_i32_cpu: torch.Tensor,
        sc_f32_cpu: torch.Tensor,
        out_cpu: torch.Tensor,
        k_use: int,
        is_hash: bool = False,
        r_scale: float = 1.5,
        swiglu_limit: float = 10.0,
        beta_r_s1: float = 0.0,
        beta_r_s2: float = 0.0,
        io_headroom: int = 0,
    ) -> Tuple[int, List[int]]:
        S = int(x_cpu.shape[0])
        k_raw = int(idx_i32_cpu.shape[1])
        rc = int(self.lib.em_q2q3_prefill_batch_vnni(
            int(layer_idx),
            ctypes.c_void_p(int(x_cpu.data_ptr())),
            1 if x_cpu.dtype == torch.bfloat16 else 0,
            S,
            ctypes.cast(int(idx_i32_cpu.data_ptr()), ctypes.POINTER(ctypes.c_int32)),
            ctypes.cast(int(sc_f32_cpu.data_ptr()), ctypes.POINTER(ctypes.c_float)),
            k_raw, int(k_use), 1 if is_hash else 0,
            float(r_scale), float(swiglu_limit), float(beta_r_s1), float(beta_r_s2),
            ctypes.c_void_p(int(out_cpu.data_ptr())),
            self._out_mode_code(out_cpu, io_headroom),
            self._c_missing, NUM_EXPERTS,
        ))
        if rc == 0:
            return 0, []
        if rc < 0 and rc > -9000:
            return rc, [int(self._c_missing[i]) for i in range(min(-rc, NUM_EXPERTS))]
        raise RuntimeError(f"em_q2q3_prefill_batch_vnni failed rc={rc} (layer={layer_idx}, S={S})")

    def set_fused_batch_enabled(self, enabled: bool) -> None:
        self.lib.em_set_fused_batch_enabled(1 if enabled else 0)

    def get_fused_batch_enabled(self) -> bool:
        return int(self.lib.em_get_fused_batch_enabled()) != 0

    def run_batch_fused(
        self,
        layer_idx: int,
        x_cpu: torch.Tensor,
        idx_i32_cpu: torch.Tensor,
        sc_f32_cpu: torch.Tensor,
        out_cpu: torch.Tensor,
        k_use: int,
        is_hash: bool = False,
        r_scale: float = 1.5,
        swiglu_limit: float = 10.0,
        beta_r_s1: float = 0.0,
        beta_r_s2: float = 0.0,
        io_headroom: int = 0,
    ) -> Tuple[int, List[int]]:
        S = int(x_cpu.shape[0])
        k_raw = int(idx_i32_cpu.shape[1])
        rc = int(self.lib.em_run_batch_fused_v41(
            int(layer_idx),
            ctypes.c_void_p(int(x_cpu.data_ptr())),
            1 if x_cpu.dtype == torch.bfloat16 else 0,
            S,
            ctypes.cast(int(idx_i32_cpu.data_ptr()), ctypes.POINTER(ctypes.c_int32)),
            ctypes.cast(int(sc_f32_cpu.data_ptr()), ctypes.POINTER(ctypes.c_float)),
            k_raw, int(k_use), 1 if is_hash else 0,
            float(r_scale), float(swiglu_limit), float(beta_r_s1), float(beta_r_s2),
            ctypes.c_void_p(int(out_cpu.data_ptr())),
            self._out_mode_code(out_cpu, io_headroom),
            self._c_missing, NUM_EXPERTS,
        ))
        if rc == 0:
            return 0, []
        if rc < 0 and rc > -9000:
            return rc, [int(self._c_missing[i]) for i in range(min(-rc, NUM_EXPERTS))]
        raise RuntimeError(f"em_run_batch_fused_v41 failed rc={rc} (layer={layer_idx}, S={S})")

    def set_elastic_routing(
        self,
        enabled: bool,
        min_k: int = 2,
        max_k: int = 4,
        edge_top_n: int = 2,
        mid_top_n: int = 1,
        edge_layers: Sequence[int] = DEFAULT_EDGE_EXACT2_LAYERS,
        num_layers: int = NUM_LAYERS,
        mass_floor: Optional[float] = None,
    ) -> None:
        """Configure live elastic routing (`min_k` in [0, 6], `edge_top_n` / `mid_top_n` in [0, max_k])."""
        edge_set = {int(x) for x in edge_layers}
        for li in range(min(64, num_layers)):
            self._c_exact_n[li] = int(edge_top_n if li in edge_set else mid_top_n)
        self.lib.em_set_elastic_routing(
            1 if enabled else 0, int(min_k), int(max_k), self._c_exact_n, int(num_layers)
        )
        if mass_floor is not None:
            self.set_elastic_mass_floor(mass_floor)

    def set_elastic_mass_floor(self, mass_floor: float) -> None:
        """Set optional layer routing-weight-mass floor in [0.0, 1.0] (default 0.0 = disabled)."""
        self.lib.em_set_elastic_mass_floor(float(mass_floor))

    def get_elastic_mass_floor(self) -> float:
        return float(self.lib.em_get_elastic_mass_floor())

    def get_elastic_enabled(self) -> bool:
        return int(self.lib.em_get_elastic_enabled()) != 0

    def get_last_routing(self, num_layers: int = NUM_LAYERS) -> List[List[Any]]:
        nl = min(64, int(num_layers))
        self.lib.em_get_last_routing(self._c_rt_idx, self._c_rt_sc, self._c_rt_k, nl)
        out: List[List[Any]] = []
        for li in range(0, nl):
            k = int(self._c_rt_k[li])
            if k <= 0:
                continue
            base = li * 6
            ws = 1e-8
            for j in range(k):
                ws += abs(float(self._c_rt_sc[base + j]))
            for j in range(k):
                ei = int(self._c_rt_idx[base + j])
                if 0 <= ei < NUM_EXPERTS:
                    out.append([li, ei, round(abs(float(self._c_rt_sc[base + j])) / ws, 4)])
        return out

    def get_last_corridor_health(self, num_layers: int = NUM_LAYERS) -> Tuple[List[float], List[int]]:
        """Return per-layer `(ram_mass_ratio, n_selected)` from the most recent S=1 C++ pass."""
        nl = min(64, int(num_layers))
        self.lib.em_get_last_corridor_health(self._c_corr_mass, self._c_corr_nsel, nl)
        return (
            [float(self._c_corr_mass[li]) for li in range(nl)],
            [int(self._c_corr_nsel[li]) for li in range(nl)],
        )

    def get_last_skipped_routing(self, num_layers: int = NUM_LAYERS) -> List[Tuple[int, int, float]]:
        """Return skipped Top-K `(layer_idx, expert_id, weight_share)` from the most recent S=1 elastic pass."""
        if not hasattr(self.lib, "em_get_last_skipped_routing"):
            return []
        nl = min(64, int(num_layers))
        self.lib.em_get_last_skipped_routing(self._c_rt_idx, self._c_rt_sc, self._c_rt_k, nl)
        out: List[Tuple[int, int, float]] = []
        for li in range(0, nl):
            k = int(self._c_rt_k[li])
            if k <= 0:
                continue
            base = li * 6
            for j in range(k):
                ei = int(self._c_rt_idx[base + j])
                if 0 <= ei < NUM_EXPERTS:
                    out.append((li, ei, float(self._c_rt_sc[base + j])))
        return out

    def init_lookahead_store(
        self,
        cache_dir: Union[Path, str],
        layer_fmt: Dict[int, int],
        layer_stride: Dict[int, int],
        bitmap: Union[bytes, bytearray],
        n_q2_slots: int = 32,
        n_q3_slots: int = 6,
        n_io_threads: int = 3,
    ) -> int:
        c_fmts = (ctypes.c_uint8 * NUM_LAYERS)()
        c_strides = (ctypes.c_uint64 * NUM_LAYERS)()
        for li in range(NUM_LAYERS):
            c_fmts[li] = int(layer_fmt.get(li, FMT_Q2_G64))
            c_strides[li] = int(layer_stride.get(li, FMT_BYTES[FMT_Q2_G64]))
        bm_len = NUM_LAYERS * NUM_EXPERTS
        c_bm = (ctypes.c_uint8 * bm_len).from_buffer_copy(bytes(bitmap[:bm_len]))
        return int(
            self.lib.em_init_lookahead_store(
                str(cache_dir).encode("utf-8"),
                c_fmts,
                c_strides,
                c_bm,
                int(n_q2_slots),
                int(n_q3_slots),
                int(n_io_threads),
            )
        )

    @staticmethod
    def _build_raw_shard_tables(shard_index: Any) -> Tuple[List[bytes], array.array, array.array]:
        meta: Dict[str, Any] = shard_index.meta
        shard_paths: Dict[str, Path] = getattr(shard_index, "shard_paths", {}) or {}
        resolve_fn = getattr(shard_index, "resolve_shard_path", None)
        model_dir = getattr(shard_index, "model_dir", None)

        slice_specs = (
            ("w1.weight", 5898240),
            ("w3.weight", 5898240),
            ("w1.scale",  368640),
            ("w3.scale",  368640),
            ("w2.weight", 5898240),
            ("w2.scale",  368640),
        )

        shard_name_to_idx: Dict[str, int] = {}
        shard_path_bytes: List[bytes] = []

        def _get_shard_id(fn: str) -> int:
            sid = shard_name_to_idx.get(fn)
            if sid is not None:
                return sid
            p = shard_paths.get(fn)
            if p is None and resolve_fn is not None:
                p = resolve_fn(fn)
            if p is None and model_dir is not None:
                p = Path(model_dir) / fn
            if p is None:
                raise FileNotFoundError(f"Cannot resolve shard path for {fn!r}")
            sid = len(shard_path_bytes)
            if sid >= 128:
                raise ValueError(f"Shard count exceeds LA_MAX_SHARDS=128 (at {fn!r})")
            shard_name_to_idx[fn] = sid
            shard_path_bytes.append(str(p).encode("utf-8"))
            return sid

        total_entries = NUM_LAYERS * NUM_EXPERTS * 6
        idx_arr = array.array("h", [-1]) * total_entries
        off_arr = array.array("Q", [0]) * total_entries
        if idx_arr.itemsize != 2 or off_arr.itemsize != 8:
            raise RuntimeError(f"Unexpected array itemsize: h={idx_arr.itemsize}, Q={off_arr.itemsize}")

        for li in range(NUM_LAYERS):
            layer_prefix = f"layers.{li}.ffn.experts."
            layer_base = li * NUM_EXPERTS * 6
            for ei in range(NUM_EXPERTS):
                exp_prefix = f"{layer_prefix}{ei}."
                exp_base = layer_base + ei * 6
                for sl, (suffix, exp_bytes) in enumerate(slice_specs):
                    info = meta.get(exp_prefix + suffix)
                    if info is None:
                        continue
                    fn, abs_off, nbytes = info[0], int(info[1]), int(info[2])
                    if nbytes != exp_bytes:
                        raise ValueError(
                            f"Unexpected MXFP4 slice size for {exp_prefix}{suffix}: "
                            f"got {nbytes}, expected {exp_bytes}"
                        )
                    idx_arr[exp_base + sl] = _get_shard_id(str(fn))
                    off_arr[exp_base + sl] = abs_off
        return shard_path_bytes, idx_arr, off_arr

    def init_lookahead_mxfp4_raw(
        self,
        shard_index: Any,
        n_raw_slots: int = 32,
        n_io_threads: int = 4,
    ) -> int:
        """Initialize 100% lossless direct-safetensors `FMT_MXFP4_RAW` async NVMe prefetcher."""
        shard_path_bytes, idx_arr, off_arr = self._build_raw_shard_tables(shard_index)
        n_shards = len(shard_path_bytes)
        if n_shards <= 0:
            return -4

        c_paths = (ctypes.c_char_p * n_shards)(*shard_path_bytes)
        idx_ptr = ctypes.cast(idx_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
        off_ptr = ctypes.cast(off_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))
        rc = int(
            self.lib.em_init_lookahead_mxfp4_raw(
                c_paths,
                int(n_shards),
                idx_ptr,
                off_ptr,
                int(n_raw_slots),
                int(n_io_threads),
            )
        )
        self._lookahead_raw_ready = bool(rc > 0)
        return rc

    def init_lookahead_q2q3_hybrid(
        self,
        layer_fmt: Dict[int, int],
        layer_stride: Dict[int, int],
        shard_index: Optional[Any] = None,
        cache_dir: Optional[Union[Path, str]] = None,
        qbin_bitmap: Optional[Union[bytes, bytearray]] = None,
        n_q2_slots: int = 32,
        n_q3_slots: int = 12,
        n_io_threads: int = 4,
    ) -> int:
        """Initialize unified Q2_G64/Q3_G64 async NVMe Lookahead + ILQ engine.

        Reads pre-folded `.qbin` directly on layers with matching cached entries (when `cache_dir`
        is supplied) and falls back seamlessly to zero-disk direct-safetensors + SIMD transcode
        on all remaining layers (including 100% zero-disk mode when `cache_dir` is None).
        """
        c_fmts = (ctypes.c_uint8 * NUM_LAYERS)(*(int(layer_fmt.get(i, 0)) for i in range(NUM_LAYERS)))
        c_strides = (ctypes.c_uint64 * NUM_LAYERS)(*(int(layer_stride.get(i, 0)) for i in range(NUM_LAYERS)))
        c_dir = str(cache_dir).encode("utf-8") if cache_dir else None
        if qbin_bitmap is not None and len(qbin_bitmap) == NUM_LAYERS * NUM_EXPERTS:
            c_bm = (ctypes.c_uint8 * len(qbin_bitmap)).from_buffer_copy(qbin_bitmap)
        else:
            c_bm = None

        c_paths = None
        n_shards = 0
        idx_ptr = None
        off_ptr = None
        if shard_index is not None:
            shard_path_bytes, idx_arr, off_arr = self._build_raw_shard_tables(shard_index)
            n_shards = len(shard_path_bytes)
            if n_shards > 0:
                c_paths = (ctypes.c_char_p * n_shards)(*shard_path_bytes)
                idx_ptr = ctypes.cast(idx_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
                off_ptr = ctypes.cast(off_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))

        rc = int(
            self.lib.em_init_lookahead_q2q3_hybrid(
                c_dir,
                c_fmts,
                c_strides,
                c_bm,
                c_paths,
                int(n_shards),
                idx_ptr,
                off_ptr,
                int(n_q2_slots),
                int(n_q3_slots),
                int(n_io_threads),
            )
        )
        self._lookahead_raw_ready = bool(rc > 0 and n_shards > 0)
        return rc

    def read_mxfp4_raw_sync(
        self,
        layer_idx: int,
        eid: int,
        dst_u8_tensor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Stateless thread-safe synchronous C++ 6-slice OVERLAPPED read of one 18,800,640 B MXFP4 expert."""
        exp_bytes = FMT_BYTES[FMT_MXFP4_RAW]
        if dst_u8_tensor is None:
            dst = torch.empty((exp_bytes,), dtype=torch.uint8)
        else:
            if dst_u8_tensor.device.type != "cpu" or not dst_u8_tensor.is_contiguous():
                raise ValueError("dst_u8_tensor must be a contiguous CPU tensor")
            if int(dst_u8_tensor.numel() * dst_u8_tensor.element_size()) < exp_bytes:
                raise ValueError(
                    f"dst_u8_tensor too small: {dst_u8_tensor.numel() * dst_u8_tensor.element_size()} < {exp_bytes}"
                )
            dst = dst_u8_tensor
        rc = int(
            self.lib.em_read_mxfp4_raw_sync(
                int(layer_idx),
                int(eid),
                ctypes.c_void_p(int(dst.data_ptr())),
            )
        )
        if rc != 0:
            raise RuntimeError(f"em_read_mxfp4_raw_sync(L{layer_idx}, E{eid}) failed rc={rc}")
        return dst

    @torch.no_grad()
    def set_lookahead_gate(
        self,
        layer_idx: int,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> int:
        """Quantize a single layer's `[384, 5120]` router weight + optional `[384]` bias to per-row INT8."""
        w = weight.detach().float().cpu()
        if tuple(w.shape) != (NUM_EXPERTS, D_HIDDEN):
            raise ValueError(f"Expected gate weight shape ({NUM_EXPERTS}, {D_HIDDEN}), got {tuple(w.shape)}")
        if bias is not None:
            b = bias.detach().float().cpu().contiguous()
            if int(b.numel()) != NUM_EXPERTS:
                raise ValueError(f"Expected gate bias length {NUM_EXPERTS}, got {b.numel()}")
        else:
            b = torch.zeros((NUM_EXPERTS,), dtype=torch.float32)
        row_max = w.abs().amax(dim=1).clamp(min=1e-8)
        row_sc = (row_max / 127.0).contiguous()
        w_q = torch.clamp(torch.round(w / row_sc.unsqueeze(1)), -127, 127).to(torch.int8).contiguous()
        return int(
            self.lib.em_set_lookahead_gate(
                int(layer_idx),
                ctypes.c_void_p(int(w_q.data_ptr())),
                ctypes.c_void_p(int(row_sc.data_ptr())),
                ctypes.c_void_p(int(b.data_ptr())),
            )
        )

    @torch.no_grad()
    def upload_lookahead_gates_from_runner(self, runner: Any) -> int:
        """Quantize official read-only V4.1 router weights (`gate.weight` + `e_score_correction_bias`)
        to per-row symmetric INT8 in RAM (~79 MB total) for fast C++ sqrt(softplus) lookahead scoring."""
        loaded = 0
        layers = getattr(runner, "inners", None)
        if layers is None:
            layers = getattr(runner, "layers", None)
        if layers is None:
            raise AttributeError("Runner does not expose `inners` or `layers` sequence")
        for li in range(min(NUM_LAYERS, len(layers))):
            layer = layers[li]
            moe = getattr(layer, "ffn", None)
            if moe is None:
                moe = getattr(layer, "mlp", None)
            g = getattr(moe, "gate", None)
            if g is None:
                continue
            w = g.weight.detach().float().cpu()  # [384, 5120]
            b_attr = getattr(g, "e_score_correction_bias", None)
            if b_attr is None:
                b_attr = getattr(g, "bias", None)
            b = (
                b_attr.detach().float().cpu().contiguous()
                if b_attr is not None
                else torch.zeros((NUM_EXPERTS,), dtype=torch.float32)
            )
            row_max = w.abs().amax(dim=1).clamp(min=1e-8)
            row_sc = (row_max / 127.0).contiguous()
            w_q = torch.clamp(torch.round(w / row_sc.unsqueeze(1)), -127, 127).to(torch.int8).contiguous()
            rc = int(
                self.lib.em_set_lookahead_gate(
                    int(li),
                    ctypes.c_void_p(int(w_q.data_ptr())),
                    ctypes.c_void_p(int(row_sc.data_ptr())),
                    ctypes.c_void_p(int(b.data_ptr())),
                )
            )
            if rc == 0:
                loaded += 1
        return loaded

    def set_lookahead_config(
        self,
        enabled: bool = True,
        lead_d1: int = 2,
        lead_d2: int = 3,
        lead_d3: int = 1,
        pred_k1: int = 6,
        pred_k2: int = 4,
        pred_k3: int = 2,
        max_enq_per_layer: int = 2,
    ) -> None:
        self.lib.em_set_lookahead_config(
            1 if enabled else 0,
            int(lead_d1),
            int(lead_d2),
            int(lead_d3),
            int(pred_k1),
            int(pred_k2),
            int(pred_k3),
            int(max_enq_per_layer),
        )

    def set_lookahead_config_v2(
        self,
        enabled: bool = True,
        lead_d: Sequence[int] = (4, 6, 3, 5, 2, 7),
        pred_k: Sequence[int] = (6, 6, 6, 6, 6, 6),
        max_enq_per_layer: int = 6,
    ) -> None:
        """Configure up to 6 lookahead horizons (e.g. `d=(4, 6, 3, 5, 2, 7)` for deep raw MXFP4 prefetch)."""
        nd = min(len(lead_d), 6)
        nk = len(pred_k)
        for i in range(6):
            d_val = int(lead_d[i]) if i < nd else 0
            if i < nk:
                k_val = int(pred_k[i])
            elif d_val > 0 and nk > 0:
                k_val = int(pred_k[-1])
            else:
                k_val = 0
            self._c_la_lead_d[i] = d_val
            self._c_la_pred_k[i] = k_val
        self.lib.em_set_lookahead_config_v2(
            1 if enabled else 0,
            self._c_la_lead_d,
            self._c_la_pred_k,
            int(max_enq_per_layer),
        )

    def set_lookahead_prompt_prior(
        self,
        prior_40x384: Optional[Any],
        alpha: float = 0.0,
    ) -> None:
        """Upload per-prompt `[40, 384]` float32 corridor prior blended on far horizons (`d >= 3`)."""
        if prior_40x384 is None or float(alpha) <= 0.0:
            self.lib.em_set_lookahead_prompt_prior(ctypes.POINTER(ctypes.c_float)(), ctypes.c_float(0.0))
            return
        t = (
            prior_40x384.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if isinstance(prior_40x384, torch.Tensor)
            else torch.as_tensor(prior_40x384, dtype=torch.float32, device="cpu").contiguous()
        )
        if int(t.numel()) != NUM_LAYERS * NUM_EXPERTS:
            raise ValueError(
                f"Expected prior_40x384 with {NUM_LAYERS * NUM_EXPERTS} elements, got shape {tuple(t.shape)}"
            )
        self.lib.em_set_lookahead_prompt_prior(
            ctypes.cast(int(t.data_ptr()), ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(float(alpha)),
        )

    def submit_lookahead_layer_x(
        self,
        tok_id: int,
        src_layer: int,
        x_bf16: torch.Tensor,
    ) -> None:
        """Submit current layer hidden state `[5120]` BF16 to trigger async multi-horizon lookahead prefetch."""
        x_c = x_bf16.detach()
        if x_c.device.type != "cpu" or x_c.dtype != torch.bfloat16 or not x_c.is_contiguous():
            x_c = x_c.to(device="cpu", dtype=torch.bfloat16).contiguous()
        if int(x_c.numel()) < D_HIDDEN:
            raise ValueError(f"Expected x_bf16 with at least {D_HIDDEN} elements, got {x_c.numel()}")
        self.lib.em_lookahead_submit_layer_x(
            int(tok_id),
            int(src_layer),
            ctypes.c_void_p(int(x_c.data_ptr())),
        )

    def try_resolve_lookahead(
        self,
        layer_idx: int,
        eid: int,
        wait_if_loading: bool = True,
    ) -> Optional[Tuple[int, int, int]]:
        """Resolve a staged lookahead slot (pinning it until `unpin_lookahead_slot`). Returns `(ptr, fmt, slot_id)` or `None`."""
        c_ptr = ctypes.c_uint64(0)
        c_fmt = ctypes.c_uint8(0)
        c_sid = ctypes.c_int32(-1)
        rc = int(
            self.lib.em_lookahead_try_resolve(
                int(layer_idx),
                int(eid),
                1 if wait_if_loading else 0,
                ctypes.byref(c_ptr),
                ctypes.byref(c_fmt),
                ctypes.byref(c_sid),
            )
        )
        if rc == 0:
            return None
        return int(c_ptr.value), int(c_fmt.value), int(c_sid.value)

    def unpin_lookahead_slot(self, slot_id: int) -> None:
        """Release pin acquired by `try_resolve_lookahead`."""
        self.lib.em_lookahead_unpin_slot(int(slot_id))

    def clear_lookahead_staging(self) -> None:
        self.lib.em_clear_lookahead_staging()

    def reset_lookahead_stats(self) -> None:
        self.lib.em_reset_lookahead_stats()

    def get_lookahead_stats(self) -> Dict[str, int]:
        self.lib.em_get_lookahead_stats(self._c_la_stats)
        return {
            "enqueued": int(self._c_la_stats[0]),
            "completed": int(self._c_la_stats[1]),
            "stale_dropped": int(self._c_la_stats[2]),
            "hits_ready": int(self._c_la_stats[3]),
            "hits_waited": int(self._c_la_stats[4]),
            "evictions": int(self._c_la_stats[5]),
            "io_errors": int(self._c_la_stats[6]),
        }

    def drain_lookahead_hits(self) -> List[Tuple[int, int]]:
        n = int(self.lib.em_drain_lookahead_hits(self._c_la_hit_li, self._c_la_hit_eid, 128))
        if n <= 0:
            return []
        return [(int(self._c_la_hit_li[i]), int(self._c_la_hit_eid[i])) for i in range(n)]

    def copy_lookahead_slot(self, layer_idx: int, eid: int, dst_ptr: int, dst_bytes: int) -> bool:
        return int(
            self.lib.em_copy_lookahead_slot(int(layer_idx), int(eid), ctypes.c_void_p(int(dst_ptr)), int(dst_bytes))
        ) != 0

    def copy_lookahead_slot_bytes(self, layer_idx: int, eid: int, dst_u8_tensor: torch.Tensor) -> bool:
        """Copy READY lookahead slot payload (including 18,800,640 B `FMT_MXFP4_RAW`) into `dst_u8_tensor` and release slot."""
        if dst_u8_tensor.device.type != "cpu" or not dst_u8_tensor.is_contiguous():
            raise ValueError("dst_u8_tensor must be a contiguous CPU tensor")
        nbytes = int(dst_u8_tensor.numel() * dst_u8_tensor.element_size())
        return self.copy_lookahead_slot(layer_idx, eid, int(dst_u8_tensor.data_ptr()), nbytes)

    def set_ablation_mask(self, pairs: Sequence[Tuple[int, int]]) -> None:
        n = len(pairs)
        if n <= 0:
            self.lib.em_clear_ablation_mask()
            return
        c_li = (ctypes.c_int32 * n)()
        c_ei = (ctypes.c_int32 * n)()
        for i, (li, ei) in enumerate(pairs):
            c_li[i] = int(li)
            c_ei[i] = int(ei)
        self.lib.em_set_ablation_mask(c_li, c_ei, int(n))

    def clear_ablation_mask(self) -> None:
        self.lib.em_clear_ablation_mask()

    def set_gpu_hub_mask(self, layer_idx: int, hub_ids: Optional[Sequence[int]] = None) -> None:
        li = int(layer_idx)
        if li < 0:
            self.lib.em_clear_gpu_hub_mask()
            return
        if not hub_ids:
            self.lib.em_set_gpu_hub_mask(li, None, 0)
            return
        n = len(hub_ids)
        c_hubs = (ctypes.c_int32 * n)()
        for i, eid in enumerate(hub_ids):
            c_hubs[i] = int(eid)
        self.lib.em_set_gpu_hub_mask(li, c_hubs, int(n))

    def clear_gpu_hub_mask(self) -> None:
        self.lib.em_clear_gpu_hub_mask()

    def shutdown_lookahead_store(self) -> None:
        self._lookahead_raw_ready = False
        self.lib.em_shutdown_lookahead_store()

    def set_intra_layer_queue(self, enabled: bool) -> None:
        """Enable or disable 100% lossless Intra-Layer RAM-First + Async-SSD Concurrent Queueing."""
        self.lib.em_set_intra_layer_queue(1 if enabled else 0)

    def get_intra_layer_queue(self) -> bool:
        return int(self.lib.em_get_intra_layer_queue()) != 0

    def set_ilq_promote_min_hits(self, ilq_min: int = 1, la_min: int = 1) -> None:
        """Set zero-disk ILQ / lookahead hit-count gate before promoting cold misses into Main RAM."""
        self.lib.em_set_ilq_promote_min_hits(int(ilq_min), int(la_min))

    def reset_ilq_miss_seen(self) -> None:
        """Clear the per-expert ILQ/lookahead miss-count admission table on fresh conversations."""
        self.lib.em_reset_ilq_miss_seen()

    def decay_ilq_miss_seen(self) -> None:
        """Halve ILQ/lookahead miss counts (>>= 1) periodically so the 2-hit gate never saturates on long runs."""
        self.lib.em_decay_ilq_miss_seen()

    def is_lookahead_initialized(self) -> bool:
        return int(self.lib.em_is_lookahead_initialized()) != 0

    def reset_ilq_stats(self) -> None:
        self.lib.em_reset_ilq_stats()

    def get_ilq_stats(self) -> Dict[str, int]:
        self.lib.em_get_ilq_stats(self._c_ilq_stats)
        return {
            "layers_overlapped": int(self._c_ilq_stats[0]),
            "ram_experts": int(self._c_ilq_stats[1]),
            "ssd_experts": int(self._c_ilq_stats[2]),
            "la_waited_experts": int(self._c_ilq_stats[3]),
            "zc_promoted": int(self._c_ilq_stats[4]),
            "io_errors": int(self._c_ilq_stats[5]),
        }

    def ilq_push_free_slot(self, fmt: int, ptr: int) -> bool:
        return int(self.lib.em_ilq_push_free_slot(int(fmt), int(ptr))) != 0

    def ilq_free_slot_count(self, fmt: int) -> int:
        return int(self.lib.em_ilq_free_slot_count(int(fmt)))

    def drain_ilq_promoted(self) -> List[Tuple[int, int, int, int]]:
        n = int(
            self.lib.em_ilq_drain_promoted(
                self._c_ilq_p_li,
                self._c_ilq_p_eid,
                self._c_ilq_p_fmt,
                self._c_ilq_p_ptr,
                256,
            )
        )
        if n <= 0:
            return []
        return [
            (
                int(self._c_ilq_p_li[i]),
                int(self._c_ilq_p_eid[i]),
                int(self._c_ilq_p_fmt[i]),
                int(self._c_ilq_p_ptr[i]),
            )
            for i in range(n)
        ]

    def reclaim_ilq_free_slots(self) -> List[Tuple[int, int]]:
        n = int(self.lib.em_ilq_reclaim_free_slots(self._c_ilq_r_fmt, self._c_ilq_r_ptr, 256))
        if n <= 0:
            return []
        return [(int(self._c_ilq_r_fmt[i]), int(self._c_ilq_r_ptr[i])) for i in range(n)]

    # ========================================================================
    # ZERO-RAM ASYNC WINDOWS IOCP ENGRAM FETCHER WRAPPERS (L1 & L14)
    # ========================================================================

    def engram_init(
        self,
        path_l1: Optional[Union[Path, str]],
        w_off1: int,
        s_off1: int,
        nrows1: int,
        path_l14: Optional[Union[Path, str]],
        w_off14: int,
        s_off14: int,
        nrows14: int,
        cache_mb: int = 0,
        use_direct_io: bool = True,
    ) -> int:
        p1 = str(path_l1).encode("utf-8") if path_l1 is not None else None
        p14 = str(path_l14).encode("utf-8") if path_l14 is not None else None
        rc = int(self.lib.em_engram_init(
            p1, int(w_off1), int(s_off1), int(nrows1),
            p14, int(w_off14), int(s_off14), int(nrows14),
            int(cache_mb), 1 if use_direct_io else 0,
        ))
        if rc != 0:
            raise RuntimeError(f"em_engram_init failed rc={rc}")
        return rc

    def engram_prefetch_s1(
        self,
        tok_seq: int,
        ids_l1: Optional[Union[torch.Tensor, int]],
        dst_bf16_l1: Optional[Union[torch.Tensor, int]],
        ids_l14: Optional[Union[torch.Tensor, int]] = None,
        dst_bf16_l14: Optional[Union[torch.Tensor, int]] = None,
    ) -> int:
        return int(self.lib.em_engram_prefetch_s1(
            int(tok_seq),
            _as_i64_ptr(ids_l1),
            _as_void_ptr(dst_bf16_l1),
            _as_i64_ptr(ids_l14),
            _as_void_ptr(dst_bf16_l14),
        ))

    def engram_wait_s1(self, slot: int, tok_seq: int) -> int:
        return int(self.lib.em_engram_wait_s1(int(slot), int(tok_seq)))

    def engram_fetch_batch(
        self,
        slot: int,
        ids_sx24: torch.Tensor,
        dst_bf16_sx6144: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if ids_sx24.ndim == 1:
            if ids_sx24.numel() % ENGRAM_ROWS_PER_TOK != 0:
                raise ValueError(f"1D Engram ids length must be a multiple of {ENGRAM_ROWS_PER_TOK}")
            S = int(ids_sx24.numel() // ENGRAM_ROWS_PER_TOK)
        else:
            S = int(ids_sx24.shape[0])
            if int(ids_sx24.numel()) != S * ENGRAM_ROWS_PER_TOK:
                raise ValueError(f"Expected shape [S, {ENGRAM_ROWS_PER_TOK}], got {tuple(ids_sx24.shape)}")
        ids_c = ids_sx24.contiguous()
        if ids_c.dtype != torch.int64 or ids_c.device.type != "cpu":
            ids_c = ids_c.to(device="cpu", dtype=torch.int64).contiguous()
        if dst_bf16_sx6144 is None:
            out = torch.empty((S, ENGRAM_OUT_DIM), dtype=torch.bfloat16)
        else:
            if dst_bf16_sx6144.dtype != torch.bfloat16 or not dst_bf16_sx6144.is_contiguous() or dst_bf16_sx6144.device.type != "cpu":
                raise ValueError("dst_bf16_sx6144 must be a contiguous CPU bfloat16 tensor")
            if int(dst_bf16_sx6144.numel()) < S * ENGRAM_OUT_DIM:
                raise ValueError(f"dst_bf16_sx6144 too small: {dst_bf16_sx6144.numel()} < {S * ENGRAM_OUT_DIM}")
            out = dst_bf16_sx6144
        rc = int(self.lib.em_engram_fetch_batch(
            int(slot),
            ctypes.cast(int(ids_c.data_ptr()), ctypes.POINTER(ctypes.c_int64)),
            S,
            ctypes.c_void_p(int(out.data_ptr())),
        ))
        if rc != 0:
            raise RuntimeError(f"em_engram_fetch_batch(slot={slot}, S={S}) failed rc={rc}")
        return out

    def engram_get_stats(self) -> Dict[str, int]:
        self.lib.em_engram_get_stats(self._c_engram_stats)
        return {
            "rows_requested": int(self._c_engram_stats[0]),
            "cache_hits": int(self._c_engram_stats[1]),
            "nvme_reads": int(self._c_engram_stats[2]),
            "nvme_bytes": int(self._c_engram_stats[3]),
            "wait_us_total": int(self._c_engram_stats[4]),
            "io_errors": int(self._c_engram_stats[5]),
        }

    def engram_shutdown(self) -> None:
        self.lib.em_engram_shutdown()


def get_elastic_cpu_engine(
    isa: str = "auto",
    num_threads: int = 12,
    q2_kernel_mode: int = 3,
    init_cudart: bool = True,
) -> ElasticNativeCpuEngine:
    req = detect_host_isa() if isa.lower().strip() == "auto" else isa.lower().strip()
    eng = _ENGINES.get(req)
    if eng is None:
        eng = ElasticNativeCpuEngine(
            isa=req,
            num_threads=num_threads,
            q2_kernel_mode=q2_kernel_mode,
            init_cudart=init_cudart,
        )
        _ENGINES[req] = eng
    else:
        eng.set_num_threads(num_threads)
        eng.set_q2_kernel_mode(q2_kernel_mode)
    return eng


def shutdown_all_native() -> None:
    for eng in list(_ENGINES.values()):
        try:
            eng.shutdown()
        except Exception:
            pass
    _ENGINES.clear()


atexit.register(shutdown_all_native)
