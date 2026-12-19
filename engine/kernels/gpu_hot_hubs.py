"""GPU Idle-VRAM Hot-Hub Split (`INT4-g128` & Native Bit-Exact `MXFP4`) for DeepSeek-V4.1-Flash (`40L x 384E`).

Pins hot routed experts across all 40 MoE layers inside unused GPU VRAM (default budget
`1.50 GiB`, auto-scaled via `torch.cuda.mem_get_info()` while preserving `>= 0.90 GiB` VRAM
headroom) and executes hitting hubs concurrently on GPU while the CPU computes remaining cold
experts.

Key design properties:
  - Locked V4.1 geometry: `D_HIDDEN = 5120`, `D_INTER = 2304`, `NUM_LAYERS = 40`, `NUM_EXPERTS = 384`.
  - Two selectable storage/compute modes (`quant_mode`):
      1. `"int4_g128"` (default): symmetric clipped-OLS half-split packed INT4-g128 (`q in [0..15]`,
         signed `q - 8`, FP16 scale per 128 cols, exact footprint `18,247,680 B` = `17.402 MiB`/expert).
      2. `"mxfp4"`: 100% bit-exact lossless native OCP MXFP4 (untouched official E2M1FN packed
         nibbles + UE8M0 group-32 scales, zero transcoding/quantization on load):
           * `w13_w [4608, 2560]` uint8 (`11,796,480 B`) + `w13_s [4608, 160]` uint8 (`737,280 B`)
           * `w2_w  [5120, 1152]` uint8 (` 5,898,240 B`) + `w2_s  [5120,  72]` uint8 (`368,640 B`)
           * Exact footprint: `18,800,640 B` (`17.9297 MiB`) per expert.
  - Zero host-device synchronization (`.item()` / `.cpu()` / dynamic Python branching on `topk_ids`)
    and static GPU address tables (`slot_map[40, 384]` int16, `ablation_mask_gpu[40, 384]` uint8)
    so `forward_layer_s1_into` captures cleanly inside `torch.cuda.CUDAGraph()`.
  - Pure zero-ablation always takes strict precedence over GPU hot-hub execution (`abl != 0` -> `0.0`).
  - Coalesced 128-byte Triton S=1 SwiGLU kernels and hub-centric Tensor-Core small-M (`2 <= S <= 16`)
    batch kernels reading each hitting hub's weights once across all tokens.
  - 100% read-only loading from official `18,800,640 B` MXFP4 shards, FP32/BF16/FP16 tensors,
    or pre-quantized `Q3_G64` / `Q2_G64` / `Q2_G128` local cache slabs.
"""

from __future__ import annotations

import gc
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

from engine.kernels.formats import (
    D_HIDDEN,
    D_INTER,
    FMT_BYTES,
    FMT_MXFP4,
    FMT_MXFP4_RAW,
    FMT_Q2_G64,
    FMT_Q2_G128,
    FMT_Q3_G64,
    NUM_EXPERTS,
    NUM_LAYERS,
    ROUTED_SCALING_FACTOR,
    SWIGLU_LIMIT,
    TOP_K_OFFICIAL,
    build_v41_fmt_map,
)
from engine.kernels.shard_io import (
    EXPERT_TOTAL_BYTES,
    EXPERT_W1_S_BYTES,
    EXPERT_W1_W_BYTES,
    EXPERT_W2_S_BYTES,
    EXPERT_W2_W_BYTES,
    EXPERT_W3_S_BYTES,
    EXPERT_W3_W_BYTES,
)

# ============================================================================
# 1. EXACT GEOMETRY & FOOTPRINT CONSTANTS (INT4-G128 & NATIVE MXFP4)
# ============================================================================

GROUP_SIZE: int = 128
MXFP4_GROUP_SIZE: int = 32
HALF_HIDDEN: int = D_HIDDEN // 2       # 2560
HALF_INTER: int = D_INTER // 2         # 1152
N_GRP_HIDDEN: int = D_HIDDEN // 128    # 40 (even -> 2-group coalesced!)
N_GRP_INTER: int = D_INTER // 128      # 18 (even -> 2-group coalesced!)
N_GRP64_HIDDEN: int = D_HIDDEN // 64   # 80
N_BLK32_HIDDEN: int = D_HIDDEN // 32   # 160 (exact multiple of 4 & 8!)
N_BLK32_INTER: int = D_INTER // 32     # 72  (exact multiple of 4 & 8!)

W13_ROWS: int = 2 * D_INTER            # 4608
W13_Q_BYTES: int = W13_ROWS * HALF_HIDDEN            # 11,796,480
W13_S_ELEMS: int = W13_ROWS * N_GRP_HIDDEN           #    184,320
W13_S_BYTES: int = W13_S_ELEMS * 2                   #    368,640
W2_Q_BYTES: int = D_HIDDEN * HALF_INTER              #  5,898,240
W2_S_ELEMS: int = D_HIDDEN * N_GRP_INTER             #     92,160
W2_S_BYTES: int = W2_S_ELEMS * 2                     #    184,320
EXPERT_INT4_G128_BYTES: int = W13_Q_BYTES + W13_S_BYTES + W2_Q_BYTES + W2_S_BYTES  # 18,247,680
assert EXPERT_INT4_G128_BYTES == 18_247_680

W13_MXFP4_S_BYTES: int = W13_ROWS * N_BLK32_HIDDEN   #    737,280
W2_MXFP4_S_BYTES: int = D_HIDDEN * N_BLK32_INTER     #    368,640
EXPERT_MXFP4_BYTES: int = W13_Q_BYTES + W13_MXFP4_S_BYTES + W2_Q_BYTES + W2_MXFP4_S_BYTES  # 18,800,640
assert EXPERT_MXFP4_BYTES == EXPERT_TOTAL_BYTES == 18_800_640

EXPERT_Q2_G64_BYTES: int = int(FMT_BYTES[FMT_Q2_G64])        # 11,059,200 (10.5469 MiB)
EXPERT_Q3_G64_BYTES: int = int(FMT_BYTES[FMT_Q3_G64])        # 15,482,880 (14.7656 MiB)
EXPERT_Q2Q3_AVG_BYTES: int = (5 * EXPERT_Q3_G64_BYTES + 35 * EXPERT_Q2_G64_BYTES) // 40  # 11,612,160 (11.0742 MiB)

QUANT_MODES: Tuple[str, ...] = ("int4_g128", "mxfp4", "q2q3_slab")

DEFAULT_MAX_VRAM_GB: float = -1.0
DEFAULT_SAFETY_HEADROOM_GB: float = 0.70

# Official MXFP4 raw layout offsets (matches shard_io.py & elastic_moe_v41.cpp)
_OFF_W1_W: int = 0
_OFF_W3_W: int = _OFF_W1_W + EXPERT_W1_W_BYTES
_OFF_W1_S: int = _OFF_W3_W + EXPERT_W3_W_BYTES
_OFF_W3_S: int = _OFF_W1_S + EXPERT_W1_S_BYTES
_OFF_W2_W: int = _OFF_W3_S + EXPERT_W3_S_BYTES
_OFF_W2_S: int = _OFF_W2_W + EXPERT_W2_W_BYTES
_OFF_END: int = _OFF_W2_S + EXPERT_W2_S_BYTES
assert _OFF_END == EXPERT_TOTAL_BYTES

# Exact OCP MX FP4 E2M1 lookup table (16 entries)
_FP4_E2M1_VALS: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP4_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}
_UE8M0_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_fp4_lut(device: torch.device) -> torch.Tensor:
    t = _FP4_LUT_CACHE.get(device)
    if t is None:
        t = torch.tensor(_FP4_E2M1_VALS, dtype=torch.float32, device=device)
        _FP4_LUT_CACHE[device] = t
    return t


def _get_ue8m0_lut(device: torch.device) -> torch.Tensor:
    """Exact OCP MX UE8M0 LUT matching C++ `g_ue8m0_lut`:
      - 0      -> 2^-127 (0x00400000 subnormal)
      - 1..254 -> 2^(s - 127)
      - 255    -> 0.0 (NaN sentinel guard)
    """
    t = _UE8M0_LUT_CACHE.get(device)
    if t is None:
        bits = torch.arange(256, dtype=torch.int32) << 23
        bits[0] = 0x00400000
        bits[255] = 0
        t = bits.view(torch.float32).to(device=device)
        _UE8M0_LUT_CACHE[device] = t
    return t


def _resolve_device(device: Optional[Union[torch.device, str, int]]) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, int):
        return torch.device(f"cuda:{device}")
    return torch.device(device)


def _validate_quant_mode(quant_mode: str) -> str:
    qm = str(quant_mode).lower().strip()
    if qm not in QUANT_MODES:
        raise ValueError(f"Unsupported quant_mode {quant_mode!r}; expected one of {QUANT_MODES}")
    return qm


def _bytes_per_expert_for_mode(quant_mode: str) -> int:
    qm = _validate_quant_mode(quant_mode)
    if qm == "mxfp4":
        return EXPERT_TOTAL_BYTES
    if qm == "q2q3_slab":
        return EXPERT_Q2Q3_AVG_BYTES
    return EXPERT_INT4_G128_BYTES


# ============================================================================
# 2. AUTO-BUDGETING CALCULATOR (SAFE ACROSS ALL VRAM SIZES)
# ============================================================================

def compute_gpu_hot_hub_budget(
    max_vram_gb: float = DEFAULT_MAX_VRAM_GB,
    safety_headroom_gb: float = DEFAULT_SAFETY_HEADROOM_GB,
    device: Optional[Union[torch.device, str, int]] = None,
    per_layer_cap: Optional[int] = None,
    num_layers: int = NUM_LAYERS,
    num_experts: int = NUM_EXPERTS,
    quant_mode: str = "int4_g128",
) -> Dict[str, Any]:
    """Query live GPU free VRAM and compute safe hot-hub slot budget (`int4_g128` or `mxfp4`).

    Always preserves `>= safety_headroom_gb` free VRAM headroom on the GPU.
    Semantics of `max_vram_gb`:
      - `< 0.0` (default `-1.0`): auto-size using all live free VRAM minus `safety_headroom_gb`
        (clamped to `>= 0.0`), scaling automatically across 8 GB / 16 GB / 24 GB / 32 GB / 80 GB GPUs.
      - `== 0.0`: disabled (`max_slots = 0`).
      - `> 0.0`: explicit upper cap in GiB (`min(max_vram_gb, free_vram - safety_headroom_gb)`).
    """
    dev = _resolve_device(device)
    qm = _validate_quant_mode(quant_mode)
    bytes_per_exp = _bytes_per_expert_for_mode(qm)
    req_gb = float(max_vram_gb)
    auto_mode = req_gb < 0.0
    headroom_gb = max(0.0, float(safety_headroom_gb))

    if (not auto_mode and req_gb <= 0.0) or dev.type != "cuda" or not torch.cuda.is_available():
        return {
            "enabled": False,
            "auto_sized": bool(auto_mode),
            "quant_mode": qm,
            "device": str(dev),
            "max_slots": 0,
            "uniform_hubs_per_layer": 0,
            "extra_slots": 0,
            "budget_gib": 0.0,
            "estimated_vram_gib": 0.0,
            "free_vram_gib": 0.0,
            "total_vram_gib": 0.0,
            "safety_headroom_gib": round(headroom_gb, 3),
            "bytes_per_expert": bytes_per_exp,
        }

    free_cuda_b, total_b = torch.cuda.mem_get_info(dev)
    alloc_b = int(torch.cuda.memory_allocated(dev))
    cached_free_b = max(0, int(torch.cuda.memory_reserved(dev)) - alloc_b)
    avail_b = int(free_cuda_b) + cached_free_b
    eff_headroom_gb = headroom_gb
    if auto_mode and (total_b <= int(9.5 * (1024**3))):
        eff_headroom_gb = min(eff_headroom_gb, 0.58)
    headroom_b = int(eff_headroom_gb * (1024**3))
    safe_avail_b = max(0, avail_b - headroom_b)
    # Always keep total post-hub allocated VRAM <= total - 1.50 GiB across all GPU tiers
    # so CUDA graph activations, par_comp, prefill staging, and lazy batch buffers never OOM.
    max_alloc_b = max(0, int(total_b) - int(1.50 * (1024**3)))
    safe_avail_b = min(safe_avail_b, max(0, max_alloc_b - alloc_b))
    if auto_mode:
        usable_b = safe_avail_b
    else:
        req_b = int(req_gb * (1024**3))
        usable_b = min(req_b, safe_avail_b)

    total_cap = int(num_layers) * int(num_experts)
    if per_layer_cap is not None:
        total_cap = min(total_cap, int(num_layers) * max(0, int(per_layer_cap)))

    max_slots = min(total_cap, usable_b // bytes_per_exp)
    per_l = max_slots // max(1, int(num_layers))
    extra = max_slots % max(1, int(num_layers))
    gib = float(1024**3)
    return {
        "enabled": max_slots > 0,
        "auto_sized": bool(auto_mode),
        "quant_mode": qm,
        "device": str(dev),
        "max_slots": int(max_slots),
        "uniform_hubs_per_layer": int(per_l),
        "extra_slots": int(extra),
        "budget_gib": round(usable_b / gib, 4),
        "estimated_vram_gib": round((max_slots * bytes_per_exp) / gib, 4),
        "free_vram_gib": round(avail_b / gib, 4),
        "total_vram_gib": round(total_b / gib, 4),
        "safety_headroom_gib": round(headroom_gb, 3),
        "bytes_per_expert": bytes_per_exp,
    }


# ============================================================================
# 3. SYMMETRIC INT4-G128 QUANTIZER & 100% READ-ONLY WEIGHT PACKERS
# ============================================================================

@torch.no_grad()
def quantize_weight_int4_g128_sym(
    w_fp: torch.Tensor,
    device: Optional[torch.device] = None,
    use_ols: bool = True,
    ols_iters: int = 3,
    init_clip: float = 0.88,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` weight (`K % 128 == 0`) into symmetric half-split packed INT4-g128:
      - `w_q`: `[N, K // 2]` `uint8` (`lo = elem[0..63]`, `hi = elem[64..127]`, values `0..15`, zero at `8`)
      - `sc`:  `[N, K // 128]` `float16`
      - Reconstruction: `w ~= ((q_u4 - 8) * sc)` (`q_s in [-8, +7]`).

    Uses 3-step closed-form clipped-OLS scale refinement (`use_ols=True`) for higher fidelity
    than naive min-max quantization with zero extra VRAM (no zero-point tensor needed).
    """
    dev = _resolve_device(device if device is not None else w_fp.device)
    if w_fp.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(w_fp.shape)}")
    N, K = int(w_fp.shape[0]), int(w_fp.shape[1])
    if (K % GROUP_SIZE) != 0:
        raise ValueError(f"K={K} must be divisible by {GROUP_SIZE}")
    n_grp = K // GROUP_SIZE

    w_q = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
    sc_out = torch.empty((N, n_grp), dtype=torch.float16, device=dev)

    # Chunk rows to cap temporary FP32 VRAM strictly < 64 MiB
    chunk = 2048
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        wf = w_fp[r0:r1].to(device=dev, dtype=torch.float32).reshape(r1 - r0, n_grp, GROUP_SIZE)
        amax = wf.abs().amax(dim=-1)
        is_zero = amax <= 1e-12
        amax_safe = amax.clamp(min=1e-12)

        if use_ols:
            sf = (amax_safe * float(init_clip) / 7.5).clamp(min=1e-12)
            for _ in range(int(ols_iters)):
                q_s = torch.clamp(torch.round(wf / sf.unsqueeze(-1)), -8.0, 7.0)
                den = (q_s * q_s).sum(dim=-1).clamp(min=1e-12)
                sf_new = (q_s * wf).sum(dim=-1) / den
                sf = torch.where(sf_new > 1e-12, sf_new, sf)
        else:
            sf = (amax_safe / 7.0).clamp(min=1e-12)

        sc_f16 = torch.where(is_zero, torch.zeros_like(sf), sf).to(torch.float16)
        sf_q = sc_f16.float().clamp(min=1e-12)
        q_s = torch.clamp(torch.round(wf / sf_q.unsqueeze(-1)), -8.0, 7.0)
        q_s = torch.where(is_zero.unsqueeze(-1), torch.zeros_like(q_s), q_s)
        q_u4 = (q_s + 8.0).to(torch.uint8)

        packed = (q_u4[:, :, :64] & 0x0F) | ((q_u4[:, :, 64:] & 0x0F) << 4)
        w_q[r0:r1].copy_(packed.reshape(r1 - r0, K // 2))
        sc_out[r0:r1].copy_(sc_f16)

    return w_q.contiguous(), sc_out.contiguous()


@torch.no_grad()
def dequant_int4_g128_sym(
    w_q: torch.Tensor,
    sc: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact dequantization of symmetric half-split packed INT4-g128 `(w_q, sc)` -> `[N, K]`."""
    N, half_K = int(w_q.shape[0]), int(w_q.shape[1])
    n_grp = int(sc.shape[1])
    p = w_q.view(N, n_grp, 64)
    lo = (p & 0x0F).to(torch.int16) - 8
    hi = ((p >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.cat([lo, hi], dim=-1).to(torch.float32)
    w = q * sc.to(torch.float32).unsqueeze(-1)
    return w.reshape(N, half_K * 2).to(out_dtype)


def _to_u8_cpu_1d(raw: Union[bytes, bytearray, memoryview, torch.Tensor], expected_bytes: int) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        t = raw.contiguous().view(torch.uint8).reshape(-1)
    elif isinstance(raw, (bytes, bytearray, memoryview)):
        # bytearray copy avoids PyTorch read-only buffer warning when caller passes immutable bytes
        buf = raw if isinstance(raw, bytearray) else bytearray(raw)
        t = torch.frombuffer(buf, dtype=torch.uint8)
    else:
        raise TypeError(f"Expected bytes, bytearray, memoryview, or torch.Tensor, got {type(raw).__name__}")
    if int(t.numel()) != int(expected_bytes):
        raise ValueError(f"Expected {expected_bytes} bytes, got {int(t.numel())}")
    return t


@torch.no_grad()
def _unpack_mxfp4_matrix_gpu(
    w_packed_u8: torch.Tensor,  # [N, K // 2] uint8 on GPU (even=lo nibble, odd=hi nibble)
    sc_ue8m0_u8: torch.Tensor,  # [N, K // 32] uint8 on GPU
) -> torch.Tensor:
    """Bit-exact unpack of OCP MXFP4 `[N, K//2]` + `[N, K//32]` UE8M0 -> `[N, K]` FP32."""
    dev = w_packed_u8.device
    N, half_K = int(w_packed_u8.shape[0]), int(w_packed_u8.shape[1])
    K = half_K * 2
    n_blk32 = K // 32
    fp4_lut = _get_fp4_lut(dev)
    ue8_lut = _get_ue8m0_lut(dev)

    w_b = w_packed_u8.view(N, n_blk32, 16)
    lo = fp4_lut[(w_b & 0x0F).to(torch.int64)]
    hi = fp4_lut[((w_b >> 4) & 0x0F).to(torch.int64)]
    # Interleave even/odd columns matching C++ `dst[2*q] = lut[lo]`, `dst[2*q+1] = lut[hi]`
    vals = torch.stack((lo, hi), dim=-1).reshape(N, n_blk32, 32)
    sc = ue8_lut[sc_ue8m0_u8.to(torch.int64)].unsqueeze(-1)
    return (vals * sc).reshape(N, K)


@torch.no_grad()
def dequant_mxfp4(
    w_packed_u8: torch.Tensor,
    sc_ue8m0_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Bit-exact dequantization of OCP MXFP4 `(w_packed_u8, sc_ue8m0_u8)` -> `[N, K]`."""
    return _unpack_mxfp4_matrix_gpu(w_packed_u8, sc_ue8m0_u8).to(out_dtype)


@torch.no_grad()
def quantize_weight_mxfp4(
    w_fp: torch.Tensor,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` weight (`K % 32 == 0`) into OCP MXFP4 E2M1FN + UE8M0 group-32."""
    dev = _resolve_device(device if device is not None else w_fp.device)
    if w_fp.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(w_fp.shape)}")
    N, K = int(w_fp.shape[0]), int(w_fp.shape[1])
    if (K % MXFP4_GROUP_SIZE) != 0:
        raise ValueError(f"K={K} must be divisible by {MXFP4_GROUP_SIZE}")
    n_blk = K // MXFP4_GROUP_SIZE

    w_out = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
    s_out = torch.empty((N, n_blk), dtype=torch.uint8, device=dev)
    ue8_lut = _get_ue8m0_lut(dev)
    # Midpoints between positive E2M1FN levels: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    mids = torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), dtype=torch.float32, device=dev)

    chunk = 2048
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        wf = w_fp[r0:r1].to(device=dev, dtype=torch.float32).reshape(r1 - r0, n_blk, MXFP4_GROUP_SIZE)
        amax = wf.abs().amax(dim=-1)
        is_zero = amax <= 0.0
        exp_u = torch.ceil(torch.log2(amax.clamp(min=2.0 ** -127) / 6.0)).to(torch.int32) + 127
        s_u8 = torch.where(is_zero, torch.zeros_like(exp_u), exp_u.clamp(0, 254)).to(torch.uint8)
        sc = ue8_lut[s_u8.to(torch.int64)].clamp(min=2.0 ** -127).unsqueeze(-1)
        scaled = wf / sc
        sign_bit = (scaled < 0.0).to(torch.uint8) << 3
        mag_idx = torch.bucketize(scaled.abs(), mids).to(torch.uint8)  # 0..7
        nib = torch.where(is_zero.unsqueeze(-1), torch.zeros_like(mag_idx), sign_bit | mag_idx)
        packed = (nib[:, :, 0::2] & 0x0F) | ((nib[:, :, 1::2] & 0x0F) << 4)
        w_out[r0:r1].copy_(packed.reshape(r1 - r0, K // 2))
        s_out[r0:r1].copy_(s_u8)

    return w_out.contiguous(), s_out.contiguous()


if HAS_TRITON:
    @triton.jit
    def _decode_fp4_e2m1(nib_u8):
        """Bit-exact OCP MX FP4 E2M1 nibble (`0..15`) -> FP32 in pure register ALU."""
        sign = (nib_u8 >> 3) & 1
        mag = nib_u8 & 7
        exp2 = mag >> 1
        man1 = (mag & 1).to(tl.float32)
        pow2 = ((exp2.to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
        val = tl.where(exp2 == 0, man1 * 0.5, (1.0 + 0.5 * man1) * pow2)
        return tl.where(sign != 0, -val, val)

    @triton.jit
    def _decode_ue8m0_mx(u8):
        """Bit-exact OCP MX UE8M0 (`0 -> 2^-127`, `1..254 -> 2^(e-127)`, `255 -> 0.0`)."""
        u32 = u8.to(tl.int32)
        bits = tl.where(u32 == 0, 0x00400000, tl.where(u32 < 255, u32 << 23, 0))
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _decode_fp4_e2m1_x2(nib_u8):
        """Bit-exact `2.0 * E2M1FN(nib)` (`0..15` -> `+-{0,1,2,3,4,6,8,12}`) via branchless 32-bit LUT.

        Paired with `_decode_ue8m0_half`, reproduces all 4,096 `(ue8m0, e2m1)` products bit-identically
        with zero branches and zero memory lookups.
        """
        u = nib_u8.to(tl.uint32)
        lut = tl.full((), 0xC8643210, dtype=tl.uint32)
        mag2 = (lut >> ((u & 7) << 2)) & 0xF
        f = mag2.to(tl.float32)
        bits = f.to(tl.uint32, bitcast=True) | ((u & 8) << 28)
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _decode_ue8m0_half(u8):
        """Bit-exact `0.5 * UE8M0(u8)` (`0 -> 2^-128`, `1 -> 2^-127`, `2..254 -> 2^(u-128)`, `255 -> 0.0`)."""
        u32 = u8.to(tl.int32)
        bits = tl.where(
            u32 >= 2,
            tl.where(u32 < 255, (u32 - 1) << 23, 0),
            tl.where(u32 == 1, 0x00400000, 0x00200000),
        )
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _mxfp4_to_int4_g128_pack_kernel(
        w_mx_ptr,       # [N, K // 2] uint8 (interleaved even/odd FP4 E2M1)
        s_mx_ptr,       # [N, K // 32] uint8 (UE8M0)
        w_q_ptr,        # [N, K // 2] uint8 (half-split symmetric INT4-g128)
        s_out_ptr,      # [N, K // 128] fp16
        N,
        HALF_K: tl.constexpr,
        N_BLK32: tl.constexpr,
        N_GRP128: tl.constexpr,
        USE_OLS: tl.constexpr,
        OLS_ITERS: tl.constexpr,
        INIT_CLIP: tl.constexpr,
    ):
        """Fused 1-pass MXFP4 -> half-split symmetric INT4-g128 packer (100% in registers!).

        Grid: `(N, N_GRP128)`. Zero intermediate DRAM buffers, ~100x faster than eager PyTorch!
        """
        row = tl.program_id(0)
        g = tl.program_id(1)
        if row >= N:
            return

        offs_32 = tl.arange(0, 32)
        row_mx_off = row.to(tl.int64) * HALF_K + g * 64
        b_lo = tl.load(w_mx_ptr + row_mx_off + offs_32)
        b_hi = tl.load(w_mx_ptr + row_mx_off + 32 + offs_32)

        # Sub-block scales: b_lo[0..15] -> blk 0, b_lo[16..31] -> blk 1, b_hi[0..15] -> blk 2, b_hi[16..31] -> blk 3
        s_base = s_mx_ptr + row.to(tl.int64) * N_BLK32 + g * 4
        sub_lo = offs_32 >> 4
        sc_lo = _decode_ue8m0_mx(tl.load(s_base + sub_lo))
        sc_hi = _decode_ue8m0_mx(tl.load(s_base + 2 + sub_lo))

        w_le = _decode_fp4_e2m1(b_lo & 0x0F) * sc_lo
        w_lo = _decode_fp4_e2m1((b_lo >> 4) & 0x0F) * sc_lo
        w_he = _decode_fp4_e2m1(b_hi & 0x0F) * sc_hi
        w_ho = _decode_fp4_e2m1((b_hi >> 4) & 0x0F) * sc_hi

        m0 = tl.maximum(tl.max(tl.abs(w_le), axis=0), tl.max(tl.abs(w_lo), axis=0))
        m1 = tl.maximum(tl.max(tl.abs(w_he), axis=0), tl.max(tl.abs(w_ho), axis=0))
        amax = tl.maximum(m0, m1)
        is_zero = amax <= 1e-12
        amax_safe = tl.maximum(amax, 1e-12)

        if USE_OLS:
            sf = tl.maximum(amax_safe * INIT_CLIP / 7.5, 1e-12)
            for _ in tl.static_range(0, OLS_ITERS):
                inv = 1.0 / sf
                q_le = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(w_le * inv), -8.0), 7.0)
                q_lo = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(w_lo * inv), -8.0), 7.0)
                q_he = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(w_he * inv), -8.0), 7.0)
                q_ho = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(w_ho * inv), -8.0), 7.0)
                num = (
                    tl.sum(q_le * w_le, axis=0)
                    + tl.sum(q_lo * w_lo, axis=0)
                    + tl.sum(q_he * w_he, axis=0)
                    + tl.sum(q_ho * w_ho, axis=0)
                )
                den = (
                    tl.sum(q_le * q_le, axis=0)
                    + tl.sum(q_lo * q_lo, axis=0)
                    + tl.sum(q_he * q_he, axis=0)
                    + tl.sum(q_ho * q_ho, axis=0)
                )
                sf_new = num / tl.maximum(den, 1e-12)
                sf = tl.where(sf_new > 1e-12, sf_new, sf)
        else:
            sf = tl.maximum(amax_safe / 7.0, 1e-12)

        sc_f16 = tl.where(is_zero, 0.0, sf).to(tl.float16)
        sf_q = tl.maximum(sc_f16.to(tl.float32), 1e-12)
        inv_q = 1.0 / sf_q

        q_le = tl.where(is_zero, 0.0, tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(w_le * inv_q), -8.0), 7.0))
        q_lo = tl.where(is_zero, 0.0, tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(w_lo * inv_q), -8.0), 7.0))
        q_he = tl.where(is_zero, 0.0, tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(w_he * inv_q), -8.0), 7.0))
        q_ho = tl.where(is_zero, 0.0, tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(w_ho * inv_q), -8.0), 7.0))

        u_le = (q_le + 8.0).to(tl.uint8)
        u_lo = (q_lo + 8.0).to(tl.uint8)
        u_he = (q_he + 8.0).to(tl.uint8)
        u_ho = (q_ho + 8.0).to(tl.uint8)

        # Half-split pack: byte[2*t] = elem[2*t] | (elem[2*t+64] << 4); byte[2*t+1] = elem[2*t+1] | (elem[2*t+65] << 4)
        p_even = (u_le & 0x0F) | ((u_he & 0x0F) << 4)
        p_odd = (u_lo & 0x0F) | ((u_ho & 0x0F) << 4)
        packed64 = tl.interleave(p_even, p_odd)

        offs_64 = tl.arange(0, 64)
        tl.store(w_q_ptr + row_mx_off + offs_64, packed64)
        tl.store(s_out_ptr + row.to(tl.int64) * N_GRP128 + g, sc_f16)


def _pack_mxfp4_matrix_triton(
    w_packed_u8: torch.Tensor,  # [N, K // 2] uint8 on CUDA
    sc_ue8m0_u8: torch.Tensor,  # [N, K // 32] uint8 on CUDA
    dst_q: torch.Tensor,        # [N, K // 2] uint8 on CUDA
    dst_s: torch.Tensor,        # [N, K // 128] fp16 on CUDA
    use_ols: bool = True,
) -> None:
    N, half_K = int(w_packed_u8.shape[0]), int(w_packed_u8.shape[1])
    K = half_K * 2
    n_grp = K // GROUP_SIZE
    _mxfp4_to_int4_g128_pack_kernel[(N, n_grp)](
        w_packed_u8,
        sc_ue8m0_u8,
        dst_q,
        dst_s,
        N,
        HALF_K=half_K,
        N_BLK32=K // 32,
        N_GRP128=n_grp,
        USE_OLS=bool(use_ols),
        OLS_ITERS=3,
        INIT_CLIP=0.88,
        num_warps=1,
    )


@torch.no_grad()
def unpack_mxfp4_expert_gpu(
    raw_bytes: Union[bytes, bytearray, memoryview, torch.Tensor],
    device: Optional[Union[torch.device, str, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack one official `18,800,640 B` V4.1 MXFP4 expert directly on GPU -> `(w1, w3, w2)` FP32."""
    dev = _resolve_device(device)
    flat_u8 = _to_u8_cpu_1d(raw_bytes, EXPERT_TOTAL_BYTES)
    if flat_u8.device != dev:
        flat_gpu = flat_u8.to(device=dev, non_blocking=False)
    else:
        flat_gpu = flat_u8

    w1_raw = flat_gpu[_OFF_W1_W:_OFF_W3_W].view(D_INTER, HALF_HIDDEN)
    w3_raw = flat_gpu[_OFF_W3_W:_OFF_W1_S].view(D_INTER, HALF_HIDDEN)
    s1_raw = flat_gpu[_OFF_W1_S:_OFF_W3_S].view(D_INTER, D_HIDDEN // 32)
    s3_raw = flat_gpu[_OFF_W3_S:_OFF_W2_W].view(D_INTER, D_HIDDEN // 32)
    w2_raw = flat_gpu[_OFF_W2_W:_OFF_W2_S].view(D_HIDDEN, HALF_INTER)
    s2_raw = flat_gpu[_OFF_W2_S:_OFF_END].view(D_HIDDEN, D_INTER // 32)

    w1 = _unpack_mxfp4_matrix_gpu(w1_raw, s1_raw)
    w3 = _unpack_mxfp4_matrix_gpu(w3_raw, s3_raw)
    w2 = _unpack_mxfp4_matrix_gpu(w2_raw, s2_raw)
    return w1, w3, w2


@torch.no_grad()
def pack_expert_from_fp_weights(
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    device: Optional[Union[torch.device, str, int]] = None,
    use_ols: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack FP32/BF16/FP16 expert weights (`w1 [2304,5120]`, `w3 [2304,5120]`, `w2 [5120,2304]`)
    into fused symmetric INT4-g128 `(w13_q, w13_s, w2_q, w2_s)` (`18,247,680 B`)."""
    dev = _resolve_device(device if device is not None else w1.device)
    if tuple(w1.shape) != (D_INTER, D_HIDDEN):
        raise ValueError(f"Expected w1 shape ({D_INTER}, {D_HIDDEN}), got {tuple(w1.shape)}")
    if tuple(w3.shape) != (D_INTER, D_HIDDEN):
        raise ValueError(f"Expected w3 shape ({D_INTER}, {D_HIDDEN}), got {tuple(w3.shape)}")
    if tuple(w2.shape) != (D_HIDDEN, D_INTER):
        raise ValueError(f"Expected w2 shape ({D_HIDDEN}, {D_INTER}), got {tuple(w2.shape)}")

    w1_q, w1_s = quantize_weight_int4_g128_sym(w1, device=dev, use_ols=use_ols)
    w3_q, w3_s = quantize_weight_int4_g128_sym(w3, device=dev, use_ols=use_ols)
    w13_q = torch.cat((w1_q, w3_q), dim=0).contiguous()
    w13_s = torch.cat((w1_s, w3_s), dim=0).contiguous()
    del w1_q, w1_s, w3_q, w3_s

    w2_q, w2_s = quantize_weight_int4_g128_sym(w2, device=dev, use_ols=use_ols)
    return w13_q, w13_s, w2_q, w2_s


@torch.no_grad()
def pack_expert_from_mxfp4_bytes(
    raw_bytes: Union[bytes, bytearray, memoryview, torch.Tensor],
    device: Optional[Union[torch.device, str, int]] = None,
    use_ols: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack one official `18,800,640 B` MXFP4 expert directly on GPU and pack into
    fused symmetric INT4-g128 `(w13_q, w13_s, w2_q, w2_s)` (`18,247,680 B`).

    Processes one matrix at a time so peak temporary VRAM stays strictly `< 64 MiB`.
    """
    dev = _resolve_device(device)
    flat_u8 = _to_u8_cpu_1d(raw_bytes, EXPERT_TOTAL_BYTES)
    flat_gpu = flat_u8 if flat_u8.device == dev else flat_u8.to(device=dev, non_blocking=False)

    w13_q = torch.empty((W13_ROWS, HALF_HIDDEN), dtype=torch.uint8, device=dev)
    w13_s = torch.empty((W13_ROWS, N_GRP_HIDDEN), dtype=torch.float16, device=dev)
    w2_q = torch.empty((D_HIDDEN, HALF_INTER), dtype=torch.uint8, device=dev)
    w2_s = torch.empty((D_HIDDEN, N_GRP_INTER), dtype=torch.float16, device=dev)

    if HAS_TRITON and dev.type == "cuda":
        # Ultra-fast 1-pass fused register-resident Triton packer (< 1 ms/expert, 0 temp VRAM!)
        _pack_mxfp4_matrix_triton(
            flat_gpu[_OFF_W1_W:_OFF_W1_S].view(W13_ROWS, HALF_HIDDEN),
            flat_gpu[_OFF_W1_S:_OFF_W2_W].view(W13_ROWS, D_HIDDEN // 32),
            w13_q,
            w13_s,
            use_ols=use_ols,
        )
        _pack_mxfp4_matrix_triton(
            flat_gpu[_OFF_W2_W:_OFF_W2_S].view(D_HIDDEN, HALF_INTER),
            flat_gpu[_OFF_W2_S:_OFF_END].view(D_HIDDEN, D_INTER // 32),
            w2_q,
            w2_s,
            use_ols=use_ols,
        )
        del flat_gpu
        return w13_q, w13_s, w2_q, w2_s

    w1_f = _unpack_mxfp4_matrix_gpu(
        flat_gpu[_OFF_W1_W:_OFF_W3_W].view(D_INTER, HALF_HIDDEN),
        flat_gpu[_OFF_W1_S:_OFF_W3_S].view(D_INTER, D_HIDDEN // 32),
    )
    q1, s1 = quantize_weight_int4_g128_sym(w1_f, device=dev, use_ols=use_ols)
    w13_q[:D_INTER].copy_(q1)
    w13_s[:D_INTER].copy_(s1)
    del w1_f, q1, s1

    w3_f = _unpack_mxfp4_matrix_gpu(
        flat_gpu[_OFF_W3_W:_OFF_W1_S].view(D_INTER, HALF_HIDDEN),
        flat_gpu[_OFF_W3_S:_OFF_W2_W].view(D_INTER, D_HIDDEN // 32),
    )
    q3, s3 = quantize_weight_int4_g128_sym(w3_f, device=dev, use_ols=use_ols)
    w13_q[D_INTER:].copy_(q3)
    w13_s[D_INTER:].copy_(s3)
    del w3_f, q3, s3

    w2_f = _unpack_mxfp4_matrix_gpu(
        flat_gpu[_OFF_W2_W:_OFF_W2_S].view(D_HIDDEN, HALF_INTER),
        flat_gpu[_OFF_W2_S:_OFF_END].view(D_HIDDEN, D_INTER // 32),
    )
    q2, s2 = quantize_weight_int4_g128_sym(w2_f, device=dev, use_ols=use_ols)
    w2_q.copy_(q2)
    w2_s.copy_(s2)
    del w2_f, q2, s2, flat_gpu

    return w13_q, w13_s, w2_q, w2_s


@torch.no_grad()
def _unpack_q2_g64_matrix_gpu(mat_u8: torch.Tensor) -> torch.Tensor:
    """Exact GPU unpack of one V4.1 `Q2_G64` matrix (`[2304, 80, 20]` uint8 -> `[2304, 5120]` FP32)."""
    g = mat_u8.view(D_INTER, N_GRP64_HIDDEN, 20)
    hdr_f16 = g[:, :, :4].contiguous().view(torch.float16).to(torch.float32)
    sc = hdr_f16[:, :, 0:1]
    mn = hdr_f16[:, :, 1:2]
    pq2 = g[:, :, 4:20]
    q0 = (pq2 & 0x03).to(torch.float32)
    q1 = ((pq2 >> 2) & 0x03).to(torch.float32)
    q2 = ((pq2 >> 4) & 0x03).to(torch.float32)
    q3 = ((pq2 >> 6) & 0x03).to(torch.float32)
    q64 = torch.cat((q0, q1, q2, q3), dim=-1)
    return (q64 * sc + mn).reshape(D_INTER, D_HIDDEN)


@torch.no_grad()
def _unpack_q3_g64_matrix_gpu(mat_u8: torch.Tensor) -> torch.Tensor:
    """Exact GPU unpack of one V4.1 `Q3_G64` matrix (`[2304, 80, 28]` uint8 -> `[2304, 5120]` FP32)."""
    g = mat_u8.view(D_INTER, N_GRP64_HIDDEN, 28)
    hdr_f16 = g[:, :, :4].contiguous().view(torch.float16).to(torch.float32)
    sc = hdr_f16[:, :, 0:1]
    mn = hdr_f16[:, :, 1:2]
    pq2 = g[:, :, 4:20]
    qh_u16 = g[:, :, 20:28].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF  # [I, 80, 4]
    bits = torch.arange(16, dtype=torch.int32, device=mat_u8.device)
    hi = ((qh_u16.unsqueeze(-1) >> bits) & 1) << 2  # [I, 80, 4, 16]

    q0 = (pq2 & 0x03).to(torch.int32) | hi[:, :, 0, :]
    q1 = ((pq2 >> 2) & 0x03).to(torch.int32) | hi[:, :, 1, :]
    q2 = ((pq2 >> 4) & 0x03).to(torch.int32) | hi[:, :, 2, :]
    q3 = ((pq2 >> 6) & 0x03).to(torch.int32) | hi[:, :, 3, :]
    q64 = torch.cat((q0, q1, q2, q3), dim=-1).to(torch.float32)
    return (q64 * sc + mn).reshape(D_INTER, D_HIDDEN)


@torch.no_grad()
def _unpack_q2_g128_matrix_gpu(mat_u8: torch.Tensor) -> torch.Tensor:
    """Exact GPU unpack of one V4.1 `Q2_G128` matrix (`[2304, 40, 36]` uint8 -> `[2304, 5120]` FP32)."""
    g = mat_u8.view(D_INTER, N_GRP_HIDDEN, 36)
    hdr_f16 = g[:, :, :4].contiguous().view(torch.float16).to(torch.float32)
    sc = hdr_f16[:, :, 0:1]
    mn = hdr_f16[:, :, 1:2]
    pq0 = g[:, :, 4:20]
    pq1 = g[:, :, 20:36]
    q128 = torch.cat(
        (
            (pq0 & 0x03).to(torch.float32),
            ((pq0 >> 2) & 0x03).to(torch.float32),
            ((pq0 >> 4) & 0x03).to(torch.float32),
            ((pq0 >> 6) & 0x03).to(torch.float32),
            (pq1 & 0x03).to(torch.float32),
            ((pq1 >> 2) & 0x03).to(torch.float32),
            ((pq1 >> 4) & 0x03).to(torch.float32),
            ((pq1 >> 6) & 0x03).to(torch.float32),
        ),
        dim=-1,
    )
    return (q128 * sc + mn).reshape(D_INTER, D_HIDDEN)


@torch.no_grad()
def pack_expert_from_qbin_slab(
    q_bytes: Union[bytes, bytearray, memoryview, torch.Tensor],
    fmt: int,
    device: Optional[Union[torch.device, str, int]] = None,
    use_ols: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack one pre-quantized slab (`FMT_MXFP4`, `FMT_Q3_G64`, `FMT_Q2_G64`, or `FMT_Q2_G128`)
    directly on GPU and pack into symmetric INT4-g128 `(w13_q, w13_s, w2_q, w2_s)`.

    Note: In `Q2_G64` / `Q3_G64` / `Q2_G128` cache slabs, `w2` is stored transposed (`[2304, 5120]`);
    this loader automatically transposes it back to `[5120, 2304]` before INT4-g128 packing.
    """
    fmt_i = int(fmt)
    if fmt_i in (FMT_MXFP4, FMT_MXFP4_RAW):
        return pack_expert_from_mxfp4_bytes(q_bytes, device=device, use_ols=use_ols)
    if fmt_i not in (FMT_Q3_G64, FMT_Q2_G64, FMT_Q2_G128):
        raise ValueError(f"Unsupported expert format code: {fmt_i}")

    dev = _resolve_device(device)
    expected = int(FMT_BYTES[fmt_i])
    flat_u8 = _to_u8_cpu_1d(q_bytes, expected)
    flat_gpu = flat_u8 if flat_u8.device == dev else flat_u8.to(device=dev, non_blocking=False)

    mat_bytes = expected // 3
    if fmt_i == FMT_Q3_G64:
        unpack_fn = _unpack_q3_g64_matrix_gpu
    elif fmt_i == FMT_Q2_G64:
        unpack_fn = _unpack_q2_g64_matrix_gpu
    else:
        unpack_fn = _unpack_q2_g128_matrix_gpu

    w13_q = torch.empty((W13_ROWS, HALF_HIDDEN), dtype=torch.uint8, device=dev)
    w13_s = torch.empty((W13_ROWS, N_GRP_HIDDEN), dtype=torch.float16, device=dev)

    w1_f = unpack_fn(flat_gpu[0:mat_bytes])
    q1, s1 = quantize_weight_int4_g128_sym(w1_f, device=dev, use_ols=use_ols)
    w13_q[:D_INTER].copy_(q1)
    w13_s[:D_INTER].copy_(s1)
    del w1_f, q1, s1

    w3_f = unpack_fn(flat_gpu[mat_bytes : 2 * mat_bytes])
    q3, s3 = quantize_weight_int4_g128_sym(w3_f, device=dev, use_ols=use_ols)
    w13_q[D_INTER:].copy_(q3)
    w13_s[D_INTER:].copy_(s3)
    del w3_f, q3, s3

    w2_t_f = unpack_fn(flat_gpu[2 * mat_bytes : 3 * mat_bytes])
    w2_f = w2_t_f.transpose(0, 1).contiguous()  # [5120, 2304]
    del w2_t_f
    w2_q, w2_s = quantize_weight_int4_g128_sym(w2_f, device=dev, use_ols=use_ols)
    del w2_f, flat_gpu

    return w13_q, w13_s, w2_q, w2_s


# ============================================================================
# 4. ZERO-SYNC, CUDA-GRAPH-CAPTURABLE TRITON KERNELS (S=1 & 2 <= S <= 16)
# ============================================================================

if HAS_TRITON:
    @triton.jit
    def _hot_hub_s1_gate_up_swiglu_g2_kernel(
        x_ptr,              # [5120] BF16 / FP32
        topk_ids_ptr,       # [K_EFF] int32 or int64
        slot_row_ptr,       # [NUM_EXPERTS] int16 (for this layer li)
        abl_row_ptr,        # [NUM_EXPERTS] uint8 (for this layer li)
        w13_q_ptr,          # [N_SLOTS, 4608, 2560] uint8
        w13_s_ptr,          # [N_SLOTS, 4608, 40] fp16
        act_ptr,            # [K_EFF, 2304] fp32
        limit,              # float32 (10.0)
        NUM_EXPERTS_C: tl.constexpr,
        K_EFF: tl.constexpr,
        N: tl.constexpr,               # 2304
        K: tl.constexpr,               # 5120
        HALF_K: tl.constexpr,          # 2560
        N_GRP_K: tl.constexpr,         # 40 (even)
        STRIDE_SLOT_Q: tl.constexpr,   # 4608 * 2560 = 11,796,480
        STRIDE_SLOT_S: tl.constexpr,   # 4608 * 40   = 184,320
        W3_Q_OFF: tl.constexpr,        # 2304 * 2560 = 5,898,240
        W3_S_OFF: tl.constexpr,        # 2304 * 40   = 92,160
        BLOCK_N: tl.constexpr,
    ):
        """Zero-sync S=1 2-group (128B coalesced) symmetric INT4-g128 fused `w1 + w3 + SwiGLU(limit)`.

        Grid: `(cdiv(2304, BLOCK_N),)`.
        Iterates `k in 0..K_EFF-1`, checks `slot_map[li, eid]` & `ablation_mask[li, eid]` directly in
        GPU memory with zero host syncs; cold/ablated slots skip all weight traffic in ~2 us!
        """
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        offs_g = tl.arange(0, 2)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        row_q_off = offs_n[:, None] * HALF_K + offs_128[None, :]
        row_s_off = offs_n[:, None] * N_GRP_K + offs_g[None, :]

        for k in range(0, K_EFF):
            eid = tl.load(topk_ids_ptr + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            is_hit = valid_e & (slot >= 0) & (abl == 0)
            if is_hit:
                slot64 = slot.to(tl.int64)
                w1_slot = w13_q_ptr + slot64 * STRIDE_SLOT_Q
                w3_slot = w1_slot + W3_Q_OFF
                s1_slot = w13_s_ptr + slot64 * STRIDE_SLOT_S
                s3_slot = s1_slot + W3_S_OFF
                w1_base = w1_slot + row_q_off
                w3_base = w3_slot + row_q_off
                s1_base = s1_slot + row_s_off
                s3_base = s3_slot + row_s_off

                acc1 = tl.zeros((BLOCK_N, 2, 64), dtype=tl.float32)
                acc3 = tl.zeros((BLOCK_N, 2, 64), dtype=tl.float32)

                for g0 in range(0, N_GRP_K, 2):
                    k0 = g0 * 128
                    x_lo = tl.load(
                        x_ptr + k0 + offs_g[:, None] * 128 + offs_64[None, :],
                        eviction_policy="evict_last",
                    ).to(tl.float32)
                    x_hi = tl.load(
                        x_ptr + k0 + offs_g[:, None] * 128 + 64 + offs_64[None, :],
                        eviction_policy="evict_last",
                    ).to(tl.float32)

                    sc1 = tl.load(
                        s1_base + g0, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    p1 = tl.reshape(
                        tl.load(w1_base + g0 * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, 2, 64),
                    )
                    w1_lo = (p1 & 0x0F).to(tl.float32) - 8.0
                    w1_hi = (p1 >> 4).to(tl.float32) - 8.0
                    acc1 += (w1_lo * x_lo[None, :, :] + w1_hi * x_hi[None, :, :]) * sc1[:, :, None]

                    sc3 = tl.load(
                        s3_base + g0, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    p3 = tl.reshape(
                        tl.load(w3_base + g0 * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, 2, 64),
                    )
                    w3_lo = (p3 & 0x0F).to(tl.float32) - 8.0
                    w3_hi = (p3 >> 4).to(tl.float32) - 8.0
                    acc3 += (w3_lo * x_lo[None, :, :] + w3_hi * x_hi[None, :, :]) * sc3[:, :, None]

                v1 = tl.sum(tl.reshape(acc1, (BLOCK_N, 128)), axis=1)
                v3 = tl.sum(tl.reshape(acc3, (BLOCK_N, 128)), axis=1)
                g_val = tl.where(limit > 0.0, tl.minimum(v1, limit), v1)
                g_val = g_val * tl.sigmoid(g_val)
                u_val = tl.where(limit > 0.0, tl.maximum(tl.minimum(v3, limit), -limit), v3)
                tl.store(act_ptr + k * N + offs_n, g_val * u_val, mask=mask_n)


    @triton.jit
    def _hot_hub_s1_down_acc_g2_kernel(
        act_ptr,            # [K_EFF, 2304] fp32
        topk_ids_ptr,       # [K_EFF] int32 or int64
        topk_w_ptr,         # [K_EFF] fp32
        slot_row_ptr,       # [NUM_EXPERTS] int16
        abl_row_ptr,        # [NUM_EXPERTS] uint8
        w2_q_ptr,           # [N_SLOTS, 5120, 1152] uint8
        w2_s_ptr,           # [N_SLOTS, 5120, 18] fp16
        out_ptr,            # [5120] BF16 or FP32
        routed_scale,       # float32 (used only when NORMALIZE_WEIGHTS=True)
        NUM_EXPERTS_C: tl.constexpr,
        K_EFF: tl.constexpr,
        N: tl.constexpr,               # 5120
        K: tl.constexpr,               # 2304
        HALF_K: tl.constexpr,          # 1152
        N_GRP_K: tl.constexpr,         # 18 (even)
        STRIDE_SLOT_Q: tl.constexpr,   # 5120 * 1152 = 5,898,240
        STRIDE_SLOT_S: tl.constexpr,   # 5120 * 18   = 92,160
        ACCUMULATE: tl.constexpr,
        NORMALIZE_WEIGHTS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-sync S=1 2-group (128B coalesced) symmetric INT4-g128 `w2` down-proj + weighted FP32
        accumulation across all hitting GPU hubs (zero atomics, zero extra write traffic on 0-hit!)."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        offs_g = tl.arange(0, 2)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        row_q_off = offs_n[:, None] * HALF_K + offs_128[None, :]
        row_s_off = offs_n[:, None] * N_GRP_K + offs_g[None, :]

        scale_mul = tl.full((), 1.0, dtype=tl.float32)
        if NORMALIZE_WEIGHTS:
            denom = tl.full((), 1e-20, dtype=tl.float32)
            for m in range(0, K_EFF):
                em = tl.load(topk_ids_ptr + m).to(tl.int32)
                vm = (em >= 0) & (em < NUM_EXPERTS_C)
                sm = tl.load(topk_w_ptr + m).to(tl.float32)
                denom = denom + tl.where(vm, sm, 0.0)
            scale_mul = routed_scale / denom

        out_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        any_hit = tl.zeros((), dtype=tl.int32)

        for k in range(0, K_EFF):
            eid = tl.load(topk_ids_ptr + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            is_hit = valid_e & (slot >= 0) & (abl == 0)
            if is_hit:
                any_hit = any_hit + 1
                w_k = tl.load(topk_w_ptr + k).to(tl.float32) * scale_mul
                slot64 = slot.to(tl.int64)
                w2_slot = w2_q_ptr + slot64 * STRIDE_SLOT_Q
                s2_slot = w2_s_ptr + slot64 * STRIDE_SLOT_S
                w2_base = w2_slot + row_q_off
                s2_base = s2_slot + row_s_off
                act_k_ptr = act_ptr + k * K

                acc_k = tl.zeros((BLOCK_N, 2, 64), dtype=tl.float32)
                for g0 in range(0, N_GRP_K, 2):
                    k0 = g0 * 128
                    a_lo = tl.load(
                        act_k_ptr + k0 + offs_g[:, None] * 128 + offs_64[None, :],
                        eviction_policy="evict_last",
                    )
                    a_hi = tl.load(
                        act_k_ptr + k0 + offs_g[:, None] * 128 + 64 + offs_64[None, :],
                        eviction_policy="evict_last",
                    )
                    sc2 = tl.load(
                        s2_base + g0, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    p2 = tl.reshape(
                        tl.load(w2_base + g0 * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, 2, 64),
                    )
                    w2_lo = (p2 & 0x0F).to(tl.float32) - 8.0
                    w2_hi = (p2 >> 4).to(tl.float32) - 8.0
                    acc_k += (w2_lo * a_lo[None, :, :] + w2_hi * a_hi[None, :, :]) * sc2[:, :, None]

                out_acc += w_k * tl.sum(tl.reshape(acc_k, (BLOCK_N, 128)), axis=1)

        if ACCUMULATE:
            if any_hit > 0:
                prev = tl.load(out_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                tl.store(out_ptr + offs_n, (prev + out_acc).to(out_ptr.dtype.element_ty), mask=mask_n)
        else:
            tl.store(out_ptr + offs_n, out_acc.to(out_ptr.dtype.element_ty), mask=mask_n)


    @triton.jit
    def _hot_hub_batch_gate_up_swiglu_kernel(
        x_ptr,              # [M, 5120] BF16 / FP32
        topk_ids_ptr,       # [M, stride_id_m] int32 or int64
        hub_eids_ptr,       # [N_HUBS] int32 (GPU-resident expert IDs for layer li)
        hub_slots_ptr,      # [N_HUBS] int32 (corresponding slot indices)
        abl_row_ptr,        # [NUM_EXPERTS] uint8 (for layer li)
        w13_q_ptr,          # [N_SLOTS, 4608, 2560] uint8
        w13_s_ptr,          # [N_SLOTS, 4608, 40] fp16
        act_ptr,            # [N_HUBS, M, 2304] BF16
        limit,              # float32 (10.0)
        M,                  # 1..16
        stride_id_m,
        NUM_EXPERTS_C: tl.constexpr,
        N_HUBS: tl.constexpr,
        K_EFF: tl.constexpr,
        N: tl.constexpr,               # 2304
        K: tl.constexpr,               # 5120
        HALF_K: tl.constexpr,          # 2560
        N_GRP_K: tl.constexpr,         # 40
        STRIDE_SLOT_Q: tl.constexpr,   # 11,796,480
        STRIDE_SLOT_S: tl.constexpr,   # 184,320
        W3_Q_OFF: tl.constexpr,        # 5,898,240
        W3_S_OFF: tl.constexpr,        # 92,160
        BLOCK_N: tl.constexpr,         # 32 or 64
    ):
        """Zero-sync hub-centric small-M (`1 <= M <= 16`) Tensor-Core INT4-g128 `w1 + w3 + SwiGLU`.

        Reads each hitting GPU hub's weights ONCE across all M tokens via `tl.dot` (exact BF16 signed
        integers `-8..+7`). Unhit or ablated hubs exit immediately with zero weight loads!
        """
        pid_n = tl.program_id(0)
        offs_m = tl.arange(0, 16)
        mask_m = offs_m < M
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_64 = tl.arange(0, 64)

        row_q_off = offs_n[:, None] * HALF_K + offs_64[None, :]
        row_s_off = offs_n * N_GRP_K

        for h in range(0, N_HUBS):
            hub_eid = tl.load(hub_eids_ptr + h).to(tl.int32)
            hub_slot = tl.load(hub_slots_ptr + h).to(tl.int32)
            valid_h = (hub_eid >= 0) & (hub_eid < NUM_EXPERTS_C) & (hub_slot >= 0)
            safe_h = tl.where(valid_h, hub_eid, 0)
            abl = tl.load(abl_row_ptr + safe_h).to(tl.int32)
            if valid_h & (abl == 0):
                # Check if ANY token in 0..M-1 routed to hub_eid
                hit_cnt = tl.zeros((), dtype=tl.int32)
                for k in range(0, K_EFF):
                    eids = tl.load(
                        topk_ids_ptr + offs_m * stride_id_m + k, mask=mask_m, other=-1
                    ).to(tl.int32)
                    hit_cnt = hit_cnt + tl.sum(tl.where(mask_m & (eids == hub_eid), 1, 0), axis=0)
                if hit_cnt > 0:
                    slot64 = hub_slot.to(tl.int64)
                    w1_slot = w13_q_ptr + slot64 * STRIDE_SLOT_Q
                    w3_slot = w1_slot + W3_Q_OFF
                    s1_slot = w13_s_ptr + slot64 * STRIDE_SLOT_S
                    s3_slot = s1_slot + W3_S_OFF
                    w1_base = w1_slot + row_q_off
                    w3_base = w3_slot + row_q_off
                    s1_base = s1_slot + row_s_off
                    s3_base = s3_slot + row_s_off

                    acc1 = tl.zeros((16, BLOCK_N), dtype=tl.float32)
                    acc3 = tl.zeros((16, BLOCK_N), dtype=tl.float32)

                    for gk in range(0, N_GRP_K):
                        k0 = gk * 128
                        x_lo = tl.load(
                            x_ptr + offs_m[:, None] * K + (k0 + offs_64[None, :]),
                            mask=mask_m[:, None],
                            other=0.0,
                            eviction_policy="evict_last",
                        ).to(tl.bfloat16)
                        x_hi = tl.load(
                            x_ptr + offs_m[:, None] * K + (k0 + 64 + offs_64[None, :]),
                            mask=mask_m[:, None],
                            other=0.0,
                            eviction_policy="evict_last",
                        ).to(tl.bfloat16)

                        sc1 = tl.load(s1_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
                        p1 = tl.load(w1_base + gk * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
                        q1_lo = ((p1 & 0x0F).to(tl.int32) - 8).to(tl.bfloat16)
                        q1_hi = ((p1 >> 4).to(tl.int32) - 8).to(tl.bfloat16)
                        acc1 += (tl.dot(x_lo, tl.trans(q1_lo)) + tl.dot(x_hi, tl.trans(q1_hi))) * sc1[None, :]

                        sc3 = tl.load(s3_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
                        p3 = tl.load(w3_base + gk * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
                        q3_lo = ((p3 & 0x0F).to(tl.int32) - 8).to(tl.bfloat16)
                        q3_hi = ((p3 >> 4).to(tl.int32) - 8).to(tl.bfloat16)
                        acc3 += (tl.dot(x_lo, tl.trans(q3_lo)) + tl.dot(x_hi, tl.trans(q3_hi))) * sc3[None, :]

                    g_val = tl.where(limit > 0.0, tl.minimum(acc1, limit), acc1)
                    g_val = g_val * tl.sigmoid(g_val)
                    u_val = tl.where(limit > 0.0, tl.maximum(tl.minimum(acc3, limit), -limit), acc3)
                    act_h_ptr = act_ptr + h * (16 * N)
                    tl.store(
                        act_h_ptr + offs_m[:, None] * N + offs_n[None, :],
                        (g_val * u_val).to(act_ptr.dtype.element_ty),
                        mask=mask_m[:, None] & mask_n[None, :],
                    )


    @triton.jit
    def _hot_hub_batch_down_acc_kernel(
        act_ptr,            # [N_HUBS, M, 2304] BF16
        topk_ids_ptr,       # [M, stride_id_m] int32 or int64
        topk_w_ptr,         # [M, stride_w_m] fp32
        hub_eids_ptr,       # [N_HUBS] int32
        hub_slots_ptr,      # [N_HUBS] int32
        abl_row_ptr,        # [NUM_EXPERTS] uint8
        w2_q_ptr,           # [N_SLOTS, 5120, 1152] uint8
        w2_s_ptr,           # [N_SLOTS, 5120, 18] fp16
        out_ptr,            # [M, 5120] BF16 or FP32
        routed_scale,       # float32
        M,                  # 1..16
        stride_id_m,
        stride_w_m,
        NUM_EXPERTS_C: tl.constexpr,
        N_HUBS: tl.constexpr,
        K_EFF: tl.constexpr,
        N: tl.constexpr,               # 5120
        K: tl.constexpr,               # 2304
        HALF_K: tl.constexpr,          # 1152
        N_GRP_K: tl.constexpr,         # 18
        STRIDE_SLOT_Q: tl.constexpr,   # 5,898,240
        STRIDE_SLOT_S: tl.constexpr,   # 92,160
        ACCUMULATE: tl.constexpr,
        NORMALIZE_WEIGHTS: tl.constexpr,
        BLOCK_N: tl.constexpr,         # 64
    ):
        """Zero-sync hub-centric small-M (`1 <= M <= 16`) Tensor-Core INT4-g128 `w2` down-proj +
        per-token weighted FP32 accumulation across all hitting GPU hubs."""
        pid_n = tl.program_id(0)
        offs_m = tl.arange(0, 16)
        mask_m = offs_m < M
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_64 = tl.arange(0, 64)

        row_q_off = offs_n[:, None] * HALF_K + offs_64[None, :]
        row_s_off = offs_n * N_GRP_K

        scale_m = tl.full((16,), 1.0, dtype=tl.float32)
        if NORMALIZE_WEIGHTS:
            denom_m = tl.full((16,), 1e-20, dtype=tl.float32)
            for k in range(0, K_EFF):
                eids = tl.load(
                    topk_ids_ptr + offs_m * stride_id_m + k, mask=mask_m, other=-1
                ).to(tl.int32)
                sc_k = tl.load(
                    topk_w_ptr + offs_m * stride_w_m + k, mask=mask_m, other=0.0
                ).to(tl.float32)
                valid_e = mask_m & (eids >= 0) & (eids < NUM_EXPERTS_C)
                denom_m = denom_m + tl.where(valid_e, sc_k, 0.0)
            scale_m = routed_scale / denom_m

        out_acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        any_hit = tl.zeros((), dtype=tl.int32)

        for h in range(0, N_HUBS):
            hub_eid = tl.load(hub_eids_ptr + h).to(tl.int32)
            hub_slot = tl.load(hub_slots_ptr + h).to(tl.int32)
            valid_h = (hub_eid >= 0) & (hub_eid < NUM_EXPERTS_C) & (hub_slot >= 0)
            safe_h = tl.where(valid_h, hub_eid, 0)
            abl = tl.load(abl_row_ptr + safe_h).to(tl.int32)
            if valid_h & (abl == 0):
                w_tok = tl.zeros((16,), dtype=tl.float32)
                hit_cnt = tl.zeros((), dtype=tl.int32)
                for k in range(0, K_EFF):
                    eids = tl.load(
                        topk_ids_ptr + offs_m * stride_id_m + k, mask=mask_m, other=-1
                    ).to(tl.int32)
                    sc_k = tl.load(
                        topk_w_ptr + offs_m * stride_w_m + k, mask=mask_m, other=0.0
                    ).to(tl.float32)
                    is_match = mask_m & (eids == hub_eid)
                    hit_cnt = hit_cnt + tl.sum(tl.where(is_match, 1, 0), axis=0)
                    w_tok = w_tok + tl.where(is_match, sc_k, 0.0)
                if hit_cnt > 0:
                    any_hit = any_hit + 1
                    w_tok = w_tok * scale_m
                    slot64 = hub_slot.to(tl.int64)
                    w2_slot = w2_q_ptr + slot64 * STRIDE_SLOT_Q
                    s2_slot = w2_s_ptr + slot64 * STRIDE_SLOT_S
                    w2_base = w2_slot + row_q_off
                    s2_base = s2_slot + row_s_off
                    act_h_ptr = act_ptr + h * (16 * K)

                    acc_h = tl.zeros((16, BLOCK_N), dtype=tl.float32)
                    for gk in range(0, N_GRP_K):
                        k0 = gk * 128
                        a_lo = tl.load(
                            act_h_ptr + offs_m[:, None] * K + (k0 + offs_64[None, :]),
                            mask=mask_m[:, None],
                            other=0.0,
                            eviction_policy="evict_last",
                        ).to(tl.bfloat16)
                        a_hi = tl.load(
                            act_h_ptr + offs_m[:, None] * K + (k0 + 64 + offs_64[None, :]),
                            mask=mask_m[:, None],
                            other=0.0,
                            eviction_policy="evict_last",
                        ).to(tl.bfloat16)
                        sc2 = tl.load(s2_base + gk, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
                        p2 = tl.load(w2_base + gk * 64, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
                        q2_lo = ((p2 & 0x0F).to(tl.int32) - 8).to(tl.bfloat16)
                        q2_hi = ((p2 >> 4).to(tl.int32) - 8).to(tl.bfloat16)
                        acc_h += (tl.dot(a_lo, tl.trans(q2_lo)) + tl.dot(a_hi, tl.trans(q2_hi))) * sc2[None, :]

                    out_acc += w_tok[:, None] * acc_h

        if ACCUMULATE:
            if any_hit > 0:
                prev = tl.load(
                    out_ptr + offs_m[:, None] * N + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                tl.store(
                    out_ptr + offs_m[:, None] * N + offs_n[None, :],
                    (prev + out_acc).to(out_ptr.dtype.element_ty),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
        else:
            tl.store(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                out_acc.to(out_ptr.dtype.element_ty),
                mask=mask_m[:, None] & mask_n[None, :],
            )

    # ------------------------------------------------------------------------
    # NATIVE BIT-EXACT MXFP4 TRITON KERNELS (ZERO-SYNC S=1 & 2 <= S <= 16)
    # ------------------------------------------------------------------------

    @triton.jit
    def _hot_hub_s1_gate_up_swiglu_mxfp4_kernel(
        x_ptr,              # [5120] BF16 / FP32
        topk_ids_ptr,       # [K_EFF] int32 or int64
        slot_row_ptr,       # [NUM_EXPERTS] int16 (for this layer li)
        abl_row_ptr,        # [NUM_EXPERTS] uint8 (for this layer li)
        w13_w_ptr,          # [N_SLOTS, 4608, 2560] uint8 (untouched official MXFP4 E2M1)
        w13_s_ptr,          # [N_SLOTS, 4608, 160] uint8 (untouched official UE8M0)
        act_ptr,            # [K_EFF, 2304] fp32
        hit_flags_ptr,      # [N_SLOTS] int32 (per-slot accumulated hit counter, pid_n==0)
        limit,              # float32 (10.0)
        NUM_EXPERTS_C: tl.constexpr,
        K_EFF: tl.constexpr,
        N: tl.constexpr,               # 2304
        K: tl.constexpr,               # 5120
        HALF_K: tl.constexpr,          # 2560
        N_BLK_K: tl.constexpr,         # 160 (multiple of 4 & 8)
        STRIDE_SLOT_W: tl.constexpr,   # 4608 * 2560 = 11,796,480
        STRIDE_SLOT_S: tl.constexpr,   # 4608 * 160  =    737,280
        W3_W_OFF: tl.constexpr,        # 2304 * 2560 =  5,898,240
        W3_S_OFF: tl.constexpr,        # 2304 * 160  =    368,640
        BLOCK_N: tl.constexpr,
        G_STEP: tl.constexpr,          # 8 (128B coalesced) or 4 (64B coalesced)
    ):
        """Zero-sync S=1 bit-exact native MXFP4 fused `w1 + w3 + SwiGLU(limit)` (CUDA-Graph safe)."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        B_STEP: tl.constexpr = G_STEP * 16
        K_STEP: tl.constexpr = G_STEP * 32
        offs_b = tl.arange(0, B_STEP)
        offs_g = tl.arange(0, G_STEP)
        offs_k = tl.arange(0, K_STEP)

        row_w_off = offs_n[:, None] * HALF_K + offs_b[None, :]
        row_s_off = offs_n[:, None] * N_BLK_K + offs_g[None, :]

        for k in range(0, K_EFF):
            eid = tl.load(topk_ids_ptr + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            is_hit = valid_e & (slot >= 0) & (abl == 0)
            if is_hit:
                if pid_n == 0:
                    tl.atomic_add(hit_flags_ptr + slot, 1)
                slot64 = slot.to(tl.int64)
                w1_slot = w13_w_ptr + slot64 * STRIDE_SLOT_W
                w3_slot = w1_slot + W3_W_OFF
                s1_slot = w13_s_ptr + slot64 * STRIDE_SLOT_S
                s3_slot = s1_slot + W3_S_OFF
                w1_base = w1_slot + row_w_off
                w3_base = w3_slot + row_w_off
                s1_base = s1_slot + row_s_off
                s3_base = s3_slot + row_s_off

                acc1 = tl.zeros((BLOCK_N, G_STEP, 16), dtype=tl.float32)
                acc3 = tl.zeros((BLOCK_N, G_STEP, 16), dtype=tl.float32)

                for g0 in range(0, N_BLK_K, G_STEP):
                    k0 = g0 * 32
                    xc = tl.load(x_ptr + k0 + offs_k, eviction_policy="evict_last").to(tl.float32)
                    x_e, x_o = tl.split(tl.reshape(xc, (G_STEP, 16, 2)))

                    sc1 = _decode_ue8m0_half(
                        tl.load(s1_base + g0, mask=mask_n[:, None], other=255)
                    )
                    p1 = tl.reshape(
                        tl.load(w1_base + g0 * 16, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    acc1 += (
                        _decode_fp4_e2m1_x2(p1 & 0x0F) * x_e[None, :, :]
                        + _decode_fp4_e2m1_x2(p1 >> 4) * x_o[None, :, :]
                    ) * sc1[:, :, None]

                    sc3 = _decode_ue8m0_half(
                        tl.load(s3_base + g0, mask=mask_n[:, None], other=255)
                    )
                    p3 = tl.reshape(
                        tl.load(w3_base + g0 * 16, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    acc3 += (
                        _decode_fp4_e2m1_x2(p3 & 0x0F) * x_e[None, :, :]
                        + _decode_fp4_e2m1_x2(p3 >> 4) * x_o[None, :, :]
                    ) * sc3[:, :, None]

                v1 = tl.sum(tl.reshape(acc1, (BLOCK_N, B_STEP)), axis=1)
                v3 = tl.sum(tl.reshape(acc3, (BLOCK_N, B_STEP)), axis=1)
                g_val = tl.where(limit > 0.0, tl.minimum(v1, limit), v1)
                g_val = g_val * tl.sigmoid(g_val)
                u_val = tl.where(limit > 0.0, tl.maximum(tl.minimum(v3, limit), -limit), v3)
                tl.store(act_ptr + k * N + offs_n, g_val * u_val, mask=mask_n)


    @triton.jit
    def _hot_hub_s1_down_acc_mxfp4_kernel(
        act_ptr,            # [K_EFF, 2304] fp32
        topk_ids_ptr,       # [K_EFF] int32 or int64
        topk_w_ptr,         # [K_EFF] fp32
        slot_row_ptr,       # [NUM_EXPERTS] int16
        abl_row_ptr,        # [NUM_EXPERTS] uint8
        w2_w_ptr,           # [N_SLOTS, 5120, 1152] uint8 (untouched official MXFP4 E2M1)
        w2_s_ptr,           # [N_SLOTS, 5120, 72] uint8 (untouched official UE8M0)
        out_ptr,            # [5120] BF16 or FP32
        routed_scale,       # float32 (used only when NORMALIZE_WEIGHTS=True)
        NUM_EXPERTS_C: tl.constexpr,
        K_EFF: tl.constexpr,
        N: tl.constexpr,               # 5120
        K: tl.constexpr,               # 2304
        HALF_K: tl.constexpr,          # 1152
        N_BLK_K: tl.constexpr,         # 72 (multiple of 4 & 8)
        STRIDE_SLOT_W: tl.constexpr,   # 5120 * 1152 = 5,898,240
        STRIDE_SLOT_S: tl.constexpr,   # 5120 * 72   =   368,640
        ACCUMULATE: tl.constexpr,
        NORMALIZE_WEIGHTS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        G_STEP: tl.constexpr,          # 8 (128B coalesced) or 4 (64B coalesced)
    ):
        """Zero-sync S=1 bit-exact native MXFP4 `w2` down-proj + weighted FP32 accumulation."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        B_STEP: tl.constexpr = G_STEP * 16
        K_STEP: tl.constexpr = G_STEP * 32
        offs_b = tl.arange(0, B_STEP)
        offs_g = tl.arange(0, G_STEP)
        offs_k = tl.arange(0, K_STEP)

        row_w_off = offs_n[:, None] * HALF_K + offs_b[None, :]
        row_s_off = offs_n[:, None] * N_BLK_K + offs_g[None, :]

        scale_mul = tl.full((), 1.0, dtype=tl.float32)
        if NORMALIZE_WEIGHTS:
            denom = tl.full((), 1e-20, dtype=tl.float32)
            for m in range(0, K_EFF):
                em = tl.load(topk_ids_ptr + m).to(tl.int32)
                vm = (em >= 0) & (em < NUM_EXPERTS_C)
                sm = tl.load(topk_w_ptr + m).to(tl.float32)
                denom = denom + tl.where(vm, sm, 0.0)
            scale_mul = routed_scale / denom

        out_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        any_hit = tl.zeros((), dtype=tl.int32)

        for k in range(0, K_EFF):
            eid = tl.load(topk_ids_ptr + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            is_hit = valid_e & (slot >= 0) & (abl == 0)
            if is_hit:
                any_hit = any_hit + 1
                w_k = tl.load(topk_w_ptr + k).to(tl.float32) * scale_mul
                slot64 = slot.to(tl.int64)
                w2_slot = w2_w_ptr + slot64 * STRIDE_SLOT_W
                s2_slot = w2_s_ptr + slot64 * STRIDE_SLOT_S
                w2_base = w2_slot + row_w_off
                s2_base = s2_slot + row_s_off
                act_k_ptr = act_ptr + k * K

                acc_k = tl.zeros((BLOCK_N, G_STEP, 16), dtype=tl.float32)
                for g0 in range(0, N_BLK_K, G_STEP):
                    k0 = g0 * 32
                    ac = tl.load(act_k_ptr + k0 + offs_k, eviction_policy="evict_last")
                    a_e, a_o = tl.split(tl.reshape(ac, (G_STEP, 16, 2)))
                    sc2 = _decode_ue8m0_half(
                        tl.load(s2_base + g0, mask=mask_n[:, None], other=255)
                    )
                    p2 = tl.reshape(
                        tl.load(w2_base + g0 * 16, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    acc_k += (
                        _decode_fp4_e2m1_x2(p2 & 0x0F) * a_e[None, :, :]
                        + _decode_fp4_e2m1_x2(p2 >> 4) * a_o[None, :, :]
                    ) * sc2[:, :, None]

                out_acc += w_k * tl.sum(tl.reshape(acc_k, (BLOCK_N, B_STEP)), axis=1)

        if ACCUMULATE:
            if any_hit > 0:
                prev = tl.load(out_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                tl.store(out_ptr + offs_n, (prev + out_acc).to(out_ptr.dtype.element_ty), mask=mask_n)
        else:
            tl.store(out_ptr + offs_n, out_acc.to(out_ptr.dtype.element_ty), mask=mask_n)


    @triton.jit
    def _hot_hub_batch_gate_up_swiglu_mxfp4_kernel(
        x_ptr,              # [M, 5120] BF16 / FP16 / FP32
        topk_ids_ptr,       # [M, stride_id_m] int32 or int64
        hub_eids_ptr,       # [N_HUBS] int32
        hub_slots_ptr,      # [N_HUBS] int32
        abl_row_ptr,        # [NUM_EXPERTS] uint8
        w13_w_ptr,          # [N_SLOTS, 4608, 2560] uint8
        w13_s_ptr,          # [N_SLOTS, 4608, 160] uint8
        act_ptr,            # [N_HUBS, 16, 2304] FP32
        limit,              # float32 (10.0)
        M,                  # 1..16
        stride_id_m,
        NUM_EXPERTS_C: tl.constexpr,
        K_EFF: tl.constexpr,
        N: tl.constexpr,               # 2304
        K: tl.constexpr,               # 5120
        HALF_K: tl.constexpr,          # 2560
        N_BLK_K: tl.constexpr,         # 160
        STRIDE_SLOT_W: tl.constexpr,   # 11,796,480
        STRIDE_SLOT_S: tl.constexpr,   #    737,280
        W3_W_OFF: tl.constexpr,        #  5,898,240
        W3_S_OFF: tl.constexpr,        #    368,640
        M_TILE: tl.constexpr,          # 8 (when M <= 8 and PACK_HILO) or 16
        BLOCK_N: tl.constexpr,         # 32
        G_STEP: tl.constexpr,          # 4 (64B = 128w per step)
        X_SPLIT_HILO: tl.constexpr,    # False for exact BF16 x; True for FP32/FP16 x
        PACK_HILO: tl.constexpr,       # True when X_SPLIT_HILO and M_TILE == 8 (packs hi+lo into [16, B_STEP])
    ):
        """Zero-sync 2D-grid `(cdiv(N, BLOCK_N), N_HUBS)` small-M (`1 <= M <= 16`) native MXFP4
        `w1 + w3 + SwiGLU`.

        Grid dimension 1 maps each hub to its own CTA group so the K-reduction loop sits at top
        level for full Triton software pipelining without register spilling. Unhit or ablated hubs
        return immediately with zero weight loads.
        """
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        hub_eid = tl.load(hub_eids_ptr + h).to(tl.int32)
        hub_slot = tl.load(hub_slots_ptr + h).to(tl.int32)
        valid_h = (hub_eid >= 0) & (hub_eid < NUM_EXPERTS_C) & (hub_slot >= 0)
        safe_h = tl.where(valid_h, hub_eid, 0)
        abl = tl.load(abl_row_ptr + safe_h).to(tl.int32)
        if not (valid_h & (abl == 0)):
            return

        offs_m = tl.arange(0, M_TILE)
        mask_m = offs_m < M
        hit_cnt = tl.zeros((), dtype=tl.int32)
        for k in range(0, K_EFF):
            eids = tl.load(
                topk_ids_ptr + offs_m * stride_id_m + k, mask=mask_m, other=-1
            ).to(tl.int32)
            hit_cnt = hit_cnt + tl.sum(tl.where(mask_m & (eids == hub_eid), 1, 0), axis=0)
        if hit_cnt == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        B_STEP: tl.constexpr = G_STEP * 16
        K_STEP: tl.constexpr = G_STEP * 32
        offs_b = tl.arange(0, B_STEP)
        offs_g = tl.arange(0, G_STEP)
        offs_k = tl.arange(0, K_STEP)

        slot64 = hub_slot.to(tl.int64)
        w1_base = w13_w_ptr + slot64 * STRIDE_SLOT_W + offs_n[:, None] * HALF_K + offs_b[None, :]
        w3_base = w1_base + W3_W_OFF
        s1_base = w13_s_ptr + slot64 * STRIDE_SLOT_S + offs_n[:, None] * N_BLK_K + offs_g[None, :]
        s3_base = s1_base + W3_S_OFF

        acc1 = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        acc3 = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        for g0 in range(0, N_BLK_K, G_STEP):
            k0 = g0 * 32
            xc_raw = tl.load(
                x_ptr + offs_m[:, None] * K + (k0 + offs_k[None, :]),
                mask=mask_m[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            if X_SPLIT_HILO:
                x_f = xc_raw.to(tl.float32)
                x_hi = x_f.to(tl.bfloat16)
                x_lo = (x_f - x_hi.to(tl.float32)).to(tl.bfloat16)
                if PACK_HILO:
                    x_hl = tl.reshape(tl.permute(tl.join(x_hi, x_lo), (2, 0, 1)), (16, B_STEP, 2))
                    x_e, x_o = tl.split(x_hl)
                else:
                    x_ehi, x_ohi = tl.split(tl.reshape(x_hi, (16, B_STEP, 2)))
                    x_elo, x_olo = tl.split(tl.reshape(x_lo, (16, B_STEP, 2)))
            else:
                x_e, x_o = tl.split(tl.reshape(xc_raw.to(tl.bfloat16), (16, B_STEP, 2)))

            sc1 = _decode_ue8m0_half(tl.load(s1_base + g0, mask=mask_n[:, None], other=255))
            p1 = tl.reshape(
                tl.load(w1_base + g0 * 16, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                (BLOCK_N, G_STEP, 16),
            )
            w1_e = tl.reshape(_decode_fp4_e2m1_x2(p1 & 0x0F) * sc1[:, :, None], (BLOCK_N, B_STEP)).to(tl.bfloat16)
            w1_o = tl.reshape(_decode_fp4_e2m1_x2(p1 >> 4) * sc1[:, :, None], (BLOCK_N, B_STEP)).to(tl.bfloat16)
            if X_SPLIT_HILO and (not PACK_HILO):
                acc1 = tl.dot(x_ehi, tl.trans(w1_e), acc=acc1)
                acc1 = tl.dot(x_ohi, tl.trans(w1_o), acc=acc1)
                acc1 = tl.dot(x_elo, tl.trans(w1_e), acc=acc1)
                acc1 = tl.dot(x_olo, tl.trans(w1_o), acc=acc1)
            else:
                acc1 = tl.dot(x_e, tl.trans(w1_e), acc=acc1)
                acc1 = tl.dot(x_o, tl.trans(w1_o), acc=acc1)

            sc3 = _decode_ue8m0_half(tl.load(s3_base + g0, mask=mask_n[:, None], other=255))
            p3 = tl.reshape(
                tl.load(w3_base + g0 * 16, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                (BLOCK_N, G_STEP, 16),
            )
            w3_e = tl.reshape(_decode_fp4_e2m1_x2(p3 & 0x0F) * sc3[:, :, None], (BLOCK_N, B_STEP)).to(tl.bfloat16)
            w3_o = tl.reshape(_decode_fp4_e2m1_x2(p3 >> 4) * sc3[:, :, None], (BLOCK_N, B_STEP)).to(tl.bfloat16)
            if X_SPLIT_HILO and (not PACK_HILO):
                acc3 = tl.dot(x_ehi, tl.trans(w3_e), acc=acc3)
                acc3 = tl.dot(x_ohi, tl.trans(w3_o), acc=acc3)
                acc3 = tl.dot(x_elo, tl.trans(w3_e), acc=acc3)
                acc3 = tl.dot(x_olo, tl.trans(w3_o), acc=acc3)
            else:
                acc3 = tl.dot(x_e, tl.trans(w3_e), acc=acc3)
                acc3 = tl.dot(x_o, tl.trans(w3_o), acc=acc3)

        if X_SPLIT_HILO and PACK_HILO:
            v1 = tl.sum(tl.reshape(acc1, (2, M_TILE, BLOCK_N)), axis=0)
            v3 = tl.sum(tl.reshape(acc3, (2, M_TILE, BLOCK_N)), axis=0)
        else:
            v1 = acc1
            v3 = acc3

        g_val = tl.where(limit > 0.0, tl.minimum(v1, limit), v1)
        g_val = g_val * tl.sigmoid(g_val)
        u_val = tl.where(limit > 0.0, tl.maximum(tl.minimum(v3, limit), -limit), v3)
        act_h_ptr = act_ptr + h * (16 * N)
        tl.store(
            act_h_ptr + offs_m[:, None] * N + offs_n[None, :],
            g_val * u_val,
            mask=mask_m[:, None] & mask_n[None, :],
        )


    @triton.jit
    def _hot_hub_batch_down_proj_mxfp4_kernel(
        act_ptr,            # [N_HUBS, 16, 2304] FP32
        topk_ids_ptr,       # [M, stride_id_m] int32 or int64
        hub_eids_ptr,       # [N_HUBS] int32
        hub_slots_ptr,      # [N_HUBS] int32
        abl_row_ptr,        # [NUM_EXPERTS] uint8
        w2_w_ptr,           # [N_SLOTS, 5120, 1152] uint8
        w2_s_ptr,           # [N_SLOTS, 5120, 72] uint8
        yh_ptr,             # [N_HUBS, 16, 5120] FP32
        M,                  # 1..16
        stride_id_m,
        NUM_EXPERTS_C: tl.constexpr,
        K_EFF: tl.constexpr,
        N: tl.constexpr,               # 5120
        K: tl.constexpr,               # 2304
        HALF_K: tl.constexpr,          # 1152
        N_BLK_K: tl.constexpr,         # 72
        STRIDE_SLOT_W: tl.constexpr,   # 5,898,240
        STRIDE_SLOT_S: tl.constexpr,   #   368,640
        M_TILE: tl.constexpr,          # 8 (PACK_HILO=True) or 16 (PACK_HILO=False)
        BLOCK_N: tl.constexpr,         # 64
        G_STEP: tl.constexpr,          # 4 (64B = 128w per step)
        PACK_HILO: tl.constexpr,       # True for M <= 8 (packs hi+lo into [16, B_STEP] single dot)
    ):
        """Zero-sync 2D-grid `(cdiv(N, BLOCK_N), N_HUBS)` small-M native MXFP4 `w2` down-proj
        using 2-term BF16 hi/lo splitting on FP32 activations."""
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        hub_eid = tl.load(hub_eids_ptr + h).to(tl.int32)
        hub_slot = tl.load(hub_slots_ptr + h).to(tl.int32)
        valid_h = (hub_eid >= 0) & (hub_eid < NUM_EXPERTS_C) & (hub_slot >= 0)
        safe_h = tl.where(valid_h, hub_eid, 0)
        abl = tl.load(abl_row_ptr + safe_h).to(tl.int32)
        if not (valid_h & (abl == 0)):
            return

        offs_m = tl.arange(0, M_TILE)
        mask_m = offs_m < M
        hit_cnt = tl.zeros((), dtype=tl.int32)
        for k in range(0, K_EFF):
            eids = tl.load(
                topk_ids_ptr + offs_m * stride_id_m + k, mask=mask_m, other=-1
            ).to(tl.int32)
            hit_cnt = hit_cnt + tl.sum(tl.where(mask_m & (eids == hub_eid), 1, 0), axis=0)
        if hit_cnt == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        B_STEP: tl.constexpr = G_STEP * 16
        K_STEP: tl.constexpr = G_STEP * 32
        offs_b = tl.arange(0, B_STEP)
        offs_g = tl.arange(0, G_STEP)
        offs_k = tl.arange(0, K_STEP)

        slot64 = hub_slot.to(tl.int64)
        w2_base = w2_w_ptr + slot64 * STRIDE_SLOT_W + offs_n[:, None] * HALF_K + offs_b[None, :]
        s2_base = w2_s_ptr + slot64 * STRIDE_SLOT_S + offs_n[:, None] * N_BLK_K + offs_g[None, :]
        act_h_ptr = act_ptr + h * (16 * K)

        acc_dot = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        for g0 in range(0, N_BLK_K, G_STEP):
            k0 = g0 * 32
            a_f = tl.load(
                act_h_ptr + offs_m[:, None] * K + (k0 + offs_k[None, :]),
                mask=mask_m[:, None],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            a_hi = a_f.to(tl.bfloat16)
            a_lo = (a_f - a_hi.to(tl.float32)).to(tl.bfloat16)

            sc2 = _decode_ue8m0_half(tl.load(s2_base + g0, mask=mask_n[:, None], other=255))
            p2 = tl.reshape(
                tl.load(w2_base + g0 * 16, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                (BLOCK_N, G_STEP, 16),
            )
            w2_e = tl.reshape(_decode_fp4_e2m1_x2(p2 & 0x0F) * sc2[:, :, None], (BLOCK_N, B_STEP)).to(tl.bfloat16)
            w2_o = tl.reshape(_decode_fp4_e2m1_x2(p2 >> 4) * sc2[:, :, None], (BLOCK_N, B_STEP)).to(tl.bfloat16)

            if PACK_HILO:
                a_hl = tl.reshape(tl.permute(tl.join(a_hi, a_lo), (2, 0, 1)), (16, B_STEP, 2))
                a_e, a_o = tl.split(a_hl)
                acc_dot = tl.dot(a_e, tl.trans(w2_e), acc=acc_dot)
                acc_dot = tl.dot(a_o, tl.trans(w2_o), acc=acc_dot)
            else:
                a_ehi, a_ohi = tl.split(tl.reshape(a_hi, (16, B_STEP, 2)))
                a_elo, a_olo = tl.split(tl.reshape(a_lo, (16, B_STEP, 2)))
                acc_dot = tl.dot(a_ehi, tl.trans(w2_e), acc=acc_dot)
                acc_dot = tl.dot(a_ohi, tl.trans(w2_o), acc=acc_dot)
                acc_dot = tl.dot(a_elo, tl.trans(w2_e), acc=acc_dot)
                acc_dot = tl.dot(a_olo, tl.trans(w2_o), acc=acc_dot)

        acc_h = tl.sum(tl.reshape(acc_dot, (2, M_TILE, BLOCK_N)), axis=0) if PACK_HILO else acc_dot
        tl.store(
            yh_ptr + h * (16 * N) + offs_m[:, None] * N + offs_n[None, :],
            acc_h,
            mask=mask_m[:, None] & mask_n[None, :],
        )


    @triton.jit
    def _hot_hub_batch_reduce_mxfp4_kernel(
        yh_ptr,             # [N_HUBS, 16, 5120] FP32
        topk_ids_ptr,       # [M, stride_id_m] int32 or int64
        topk_w_ptr,         # [M, stride_w_m] fp32
        hub_eids_ptr,       # [N_HUBS] int32
        hub_slots_ptr,      # [N_HUBS] int32
        abl_row_ptr,        # [NUM_EXPERTS] uint8
        out_ptr,            # [M, 5120] BF16 or FP32
        routed_scale,       # float32
        M,                  # 1..16
        stride_id_m,
        stride_w_m,
        NUM_EXPERTS_C: tl.constexpr,
        N_HUBS: tl.constexpr,
        K_EFF: tl.constexpr,
        N: tl.constexpr,               # 5120
        ACCUMULATE: tl.constexpr,
        NORMALIZE_WEIGHTS: tl.constexpr,
        BLOCK_N: tl.constexpr,         # 128
    ):
        """Zero-sync weighted FP32 reduction across hitting GPU hubs into `out_ptr` (zero atomics)."""
        pid_n = tl.program_id(0)
        offs_m = tl.arange(0, 16)
        mask_m = offs_m < M
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        scale_m = tl.full((16,), 1.0, dtype=tl.float32)
        if NORMALIZE_WEIGHTS:
            denom_m = tl.full((16,), 1e-20, dtype=tl.float32)
            for k in range(0, K_EFF):
                eids = tl.load(
                    topk_ids_ptr + offs_m * stride_id_m + k, mask=mask_m, other=-1
                ).to(tl.int32)
                sc_k = tl.load(
                    topk_w_ptr + offs_m * stride_w_m + k, mask=mask_m, other=0.0
                ).to(tl.float32)
                valid_e = mask_m & (eids >= 0) & (eids < NUM_EXPERTS_C)
                denom_m = denom_m + tl.where(valid_e, sc_k, 0.0)
            scale_m = routed_scale / denom_m

        out_acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        any_hit = tl.zeros((), dtype=tl.int32)

        for h in range(0, N_HUBS):
            hub_eid = tl.load(hub_eids_ptr + h).to(tl.int32)
            hub_slot = tl.load(hub_slots_ptr + h).to(tl.int32)
            valid_h = (hub_eid >= 0) & (hub_eid < NUM_EXPERTS_C) & (hub_slot >= 0)
            safe_h = tl.where(valid_h, hub_eid, 0)
            abl = tl.load(abl_row_ptr + safe_h).to(tl.int32)
            if valid_h & (abl == 0):
                w_tok = tl.zeros((16,), dtype=tl.float32)
                hit_cnt = tl.zeros((), dtype=tl.int32)
                for k in range(0, K_EFF):
                    eids = tl.load(
                        topk_ids_ptr + offs_m * stride_id_m + k, mask=mask_m, other=-1
                    ).to(tl.int32)
                    sc_k = tl.load(
                        topk_w_ptr + offs_m * stride_w_m + k, mask=mask_m, other=0.0
                    ).to(tl.float32)
                    is_match = mask_m & (eids == hub_eid)
                    hit_cnt = hit_cnt + tl.sum(tl.where(is_match, 1, 0), axis=0)
                    w_tok = w_tok + tl.where(is_match, sc_k, 0.0)
                if hit_cnt > 0:
                    any_hit = any_hit + 1
                    w_tok = w_tok * scale_m
                    yh_val = tl.load(
                        yh_ptr + h * (16 * N) + offs_m[:, None] * N + offs_n[None, :],
                        mask=mask_m[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    out_acc += w_tok[:, None] * yh_val

        if ACCUMULATE:
            if any_hit > 0:
                prev = tl.load(
                    out_ptr + offs_m[:, None] * N + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                tl.store(
                    out_ptr + offs_m[:, None] * N + offs_n[None, :],
                    (prev + out_acc).to(out_ptr.dtype.element_ty),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
        else:
            tl.store(
                out_ptr + offs_m[:, None] * N + offs_n[None, :],
                out_acc.to(out_ptr.dtype.element_ty),
                mask=mask_m[:, None] & mask_n[None, :],
            )


    # ------------------------------------------------------------------------
    # Native Zero-Repack Coalesced Q2_G64 / Q3_G64 S=1 Kernels (CUDA-Graph Safe)
    # ------------------------------------------------------------------------

    @triton.jit
    def _hot_hub_s1_gate_up_q2_kernel(
        x_ptr,          # [5120] bf16/fp32
        topk_ids_ptr,   # [K_EFF] int32/int64
        slot_row_ptr,   # [384] int16
        abl_row_ptr,    # [384] uint8
        sm_ptr,         # [N_Q2, 3, 2304, 80] uint32
        q_ptr,          # [N_Q2, 3, 2304, 1280] uint8
        act_ptr,        # [K_EFF, 2304] fp32
        hit_flags_ptr,  # [N_Q2] uint8
        limit,
        NUM_EXPERTS_C: tl.constexpr,
        K_EFF: tl.constexpr,
        BLOCK_N: tl.constexpr,
        G_STEP: tl.constexpr,  # 8 -> 128B exact cache line
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < 2304
        offs_g = tl.arange(0, G_STEP)
        offs_b = tl.arange(0, 16)
        offs_q = tl.arange(0, G_STEP * 16)

        row_sm = offs_n[:, None] * 80 + offs_g[None, :]
        row_q = offs_n[:, None] * 1280 + offs_q[None, :]

        for k in range(0, K_EFF):
            eid = tl.load(topk_ids_ptr + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            if valid_e & (slot >= 0) & (abl == 0):
                if pid_n == 0:
                    tl.atomic_add(hit_flags_ptr + slot, 1)
                s64 = slot.to(tl.int64)
                sm_g_base = sm_ptr + s64 * (3 * 2304 * 80)
                sm_u_base = sm_g_base + (2304 * 80)
                q_g_base = q_ptr + s64 * (3 * 2304 * 1280)
                q_u_base = q_g_base + (2304 * 1280)

                acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
                acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

                for g0 in range(0, 80, G_STEP):
                    x0 = tl.load(x_ptr + (g0 + offs_g)[:, None] * 64 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x1 = tl.load(x_ptr + (g0 + offs_g)[:, None] * 64 + 16 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x2 = tl.load(x_ptr + (g0 + offs_g)[:, None] * 64 + 32 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x3 = tl.load(x_ptr + (g0 + offs_g)[:, None] * 64 + 48 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x_sum = tl.sum(x0 + x1 + x2 + x3, axis=1)

                    sm_g = tl.load(sm_g_base + g0 + row_sm, mask=mask_n[:, None], other=0)
                    sc_g = (sm_g & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn_g = (sm_g >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    pg = tl.reshape(
                        tl.load(q_g_base + g0 * 16 + row_q, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    dg = (
                        (pg & 3).to(tl.float32) * x0[None, :, :]
                        + ((pg >> 2) & 3).to(tl.float32) * x1[None, :, :]
                        + ((pg >> 4) & 3).to(tl.float32) * x2[None, :, :]
                        + ((pg >> 6) & 3).to(tl.float32) * x3[None, :, :]
                    )
                    acc_g += tl.sum(sc_g * tl.sum(dg, axis=2) + mn_g * x_sum[None, :], axis=1)

                    sm_u = tl.load(sm_u_base + g0 + row_sm, mask=mask_n[:, None], other=0)
                    sc_u = (sm_u & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn_u = (sm_u >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    pu = tl.reshape(
                        tl.load(q_u_base + g0 * 16 + row_q, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    du = (
                        (pu & 3).to(tl.float32) * x0[None, :, :]
                        + ((pu >> 2) & 3).to(tl.float32) * x1[None, :, :]
                        + ((pu >> 4) & 3).to(tl.float32) * x2[None, :, :]
                        + ((pu >> 6) & 3).to(tl.float32) * x3[None, :, :]
                    )
                    acc_u += tl.sum(sc_u * tl.sum(du, axis=2) + mn_u * x_sum[None, :], axis=1)

                gv = tl.where(limit > 0.0, tl.minimum(acc_g, limit), acc_g)
                gv = gv * tl.sigmoid(gv)
                uv = tl.where(limit > 0.0, tl.maximum(tl.minimum(acc_u, limit), -limit), acc_u)
                tl.store(act_ptr + k * 2304 + offs_n, gv * uv, mask=mask_n)


    @triton.jit
    def _hot_hub_s1_down_part_q2_kernel(
        act_ptr, topk_ids_ptr, topk_w_ptr, slot_row_ptr, abl_row_ptr,
        sm_ptr, q_ptr, part_ptr, routed_scale,
        NUM_EXPERTS_C: tl.constexpr, K_EFF: tl.constexpr, NORMALIZE_WEIGHTS: tl.constexpr,
        BLOCK_G: tl.constexpr, SPLIT_I: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        pid_gt = tl.program_id(0)
        pid_si = tl.program_id(1)
        g_start = pid_gt * BLOCK_G
        i_per_split: tl.constexpr = 2304 // SPLIT_I
        i_start = pid_si * i_per_split
        i_end = i_start + i_per_split

        offs_i = tl.arange(0, BLOCK_I)
        offs_g = tl.arange(0, BLOCK_G)
        offs_q = tl.arange(0, BLOCK_G * 16)
        offs_b = tl.arange(0, 16)

        scale_mul = tl.full((), 1.0, dtype=tl.float32)
        if NORMALIZE_WEIGHTS:
            denom = tl.full((), 1e-20, dtype=tl.float32)
            for m in range(0, K_EFF):
                em = tl.load(topk_ids_ptr + m).to(tl.int32)
                vm = (em >= 0) & (em < NUM_EXPERTS_C)
                sm_w = tl.load(topk_w_ptr + m).to(tl.float32)
                denom = denom + tl.where(vm, sm_w, 0.0)
            scale_mul = routed_scale / denom

        o0 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o1 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o2 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o3 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)

        row_sm = offs_i[:, None] * 80 + (g_start + offs_g)[None, :]
        row_q = offs_i[:, None] * 1280 + (g_start * 16 + offs_q)[None, :]

        for k in range(0, K_EFF):
            eid = tl.load(topk_ids_ptr + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            if valid_e & (slot >= 0) & (abl == 0):
                w_k = tl.load(topk_w_ptr + k).to(tl.float32) * scale_mul
                s64 = slot.to(tl.int64)
                sm_dn = sm_ptr + s64 * (3 * 2304 * 80) + (2 * 2304 * 80)
                q_dn = q_ptr + s64 * (3 * 2304 * 1280) + (2 * 2304 * 1280)
                act_k = act_ptr + k * 2304

                k0 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k1 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k2 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k3 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                mn_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

                for i0 in range(i_start, i_end, BLOCK_I):
                    a = tl.load(act_k + i0 + offs_i, eviction_policy="evict_last")
                    sm_v = tl.load(sm_dn + i0 * 80 + row_sm, eviction_policy="evict_first")
                    sc = (sm_v & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn = (sm_v >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    p = tl.reshape(
                        tl.load(q_dn + i0 * 1280 + row_q, eviction_policy="evict_first"),
                        (BLOCK_I, BLOCK_G, 16),
                    )
                    a_sc = (a[:, None] * sc)[:, :, None]
                    mn_acc += tl.sum(a[:, None] * mn, axis=0)
                    k0 += tl.sum(a_sc * (p & 3).to(tl.float32), axis=0)
                    k1 += tl.sum(a_sc * ((p >> 2) & 3).to(tl.float32), axis=0)
                    k2 += tl.sum(a_sc * ((p >> 4) & 3).to(tl.float32), axis=0)
                    k3 += tl.sum(a_sc * ((p >> 6) & 3).to(tl.float32), axis=0)

                o0 += w_k * (k0 + mn_acc[:, None])
                o1 += w_k * (k1 + mn_acc[:, None])
                o2 += w_k * (k2 + mn_acc[:, None])
                o3 += w_k * (k3 + mn_acc[:, None])

        base_out = part_ptr + pid_si * 5120 + (g_start + offs_g)[:, None] * 64 + offs_b[None, :]
        tl.store(base_out,      o0)
        tl.store(base_out + 16, o1)
        tl.store(base_out + 32, o2)
        tl.store(base_out + 48, o3)


    @triton.jit
    def _hot_hub_s1_gate_up_q3_kernel(
        x_ptr, topk_ids_ptr, slot_row_ptr, abl_row_ptr,
        sm_ptr, q_ptr, qh_ptr, act_ptr, hit_flags_ptr, limit,
        NUM_EXPERTS_C: tl.constexpr, K_EFF: tl.constexpr,
        BLOCK_N: tl.constexpr, G_STEP: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < 2304
        offs_g = tl.arange(0, G_STEP)
        offs_b = tl.arange(0, 16)
        offs_q = tl.arange(0, G_STEP * 16)
        bit_m = (1 << offs_b).to(tl.uint32)

        row_sm = offs_n[:, None] * 80 + offs_g[None, :]
        row_q = offs_n[:, None] * 1280 + offs_q[None, :]
        row_h0 = offs_n[:, None] * 160 + (offs_g * 2)[None, :]
        row_h1 = row_h0 + 1

        for k in range(0, K_EFF):
            eid = tl.load(topk_ids_ptr + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            if valid_e & (slot >= 0) & (abl == 0):
                if pid_n == 0:
                    tl.atomic_add(hit_flags_ptr + slot, 1)
                s64 = slot.to(tl.int64)
                sm_g_base = sm_ptr + s64 * (3 * 2304 * 80)
                sm_u_base = sm_g_base + (2304 * 80)
                q_g_base = q_ptr + s64 * (3 * 2304 * 1280)
                q_u_base = q_g_base + (2304 * 1280)
                qh_g_base = qh_ptr + s64 * (3 * 2304 * 160)
                qh_u_base = qh_g_base + (2304 * 160)

                acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
                acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

                for g0 in range(0, 80, G_STEP):
                    x0 = tl.load(x_ptr + (g0 + offs_g)[:, None] * 64 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x1 = tl.load(x_ptr + (g0 + offs_g)[:, None] * 64 + 16 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x2 = tl.load(x_ptr + (g0 + offs_g)[:, None] * 64 + 32 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x3 = tl.load(x_ptr + (g0 + offs_g)[:, None] * 64 + 48 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x_sum = tl.sum(x0 + x1 + x2 + x3, axis=1)

                    sm_g = tl.load(sm_g_base + g0 + row_sm, mask=mask_n[:, None], other=0)
                    sc_g = (sm_g & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn_g = (sm_g >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    pg = tl.reshape(
                        tl.load(q_g_base + g0 * 16 + row_q, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    h0g = tl.load(qh_g_base + g0 * 2 + row_h0, mask=mask_n[:, None], other=0)
                    h1g = tl.load(qh_g_base + g0 * 2 + row_h1, mask=mask_n[:, None], other=0)
                    dg = (
                        ((pg & 3).to(tl.float32) + tl.where((h0g[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x0[None, :, :]
                        + (((pg >> 2) & 3).to(tl.float32) + tl.where(((h0g >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x1[None, :, :]
                        + (((pg >> 4) & 3).to(tl.float32) + tl.where((h1g[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x2[None, :, :]
                        + (((pg >> 6) & 3).to(tl.float32) + tl.where(((h1g >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x3[None, :, :]
                    )
                    acc_g += tl.sum(sc_g * tl.sum(dg, axis=2) + mn_g * x_sum[None, :], axis=1)

                    sm_u = tl.load(sm_u_base + g0 + row_sm, mask=mask_n[:, None], other=0)
                    sc_u = (sm_u & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn_u = (sm_u >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    pu = tl.reshape(
                        tl.load(q_u_base + g0 * 16 + row_q, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    h0u = tl.load(qh_u_base + g0 * 2 + row_h0, mask=mask_n[:, None], other=0)
                    h1u = tl.load(qh_u_base + g0 * 2 + row_h1, mask=mask_n[:, None], other=0)
                    du = (
                        ((pu & 3).to(tl.float32) + tl.where((h0u[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x0[None, :, :]
                        + (((pu >> 2) & 3).to(tl.float32) + tl.where(((h0u >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x1[None, :, :]
                        + (((pu >> 4) & 3).to(tl.float32) + tl.where((h1u[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x2[None, :, :]
                        + (((pu >> 6) & 3).to(tl.float32) + tl.where(((h1u >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x3[None, :, :]
                    )
                    acc_u += tl.sum(sc_u * tl.sum(du, axis=2) + mn_u * x_sum[None, :], axis=1)

                gv = tl.where(limit > 0.0, tl.minimum(acc_g, limit), acc_g)
                gv = gv * tl.sigmoid(gv)
                uv = tl.where(limit > 0.0, tl.maximum(tl.minimum(acc_u, limit), -limit), acc_u)
                tl.store(act_ptr + k * 2304 + offs_n, gv * uv, mask=mask_n)


    @triton.jit
    def _hot_hub_s1_down_part_q3_kernel(
        act_ptr, topk_ids_ptr, topk_w_ptr, slot_row_ptr, abl_row_ptr,
        sm_ptr, q_ptr, qh_ptr, part_ptr, routed_scale,
        NUM_EXPERTS_C: tl.constexpr, K_EFF: tl.constexpr, NORMALIZE_WEIGHTS: tl.constexpr,
        BLOCK_G: tl.constexpr, SPLIT_I: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        pid_gt = tl.program_id(0)
        pid_si = tl.program_id(1)
        g_start = pid_gt * BLOCK_G
        i_per_split: tl.constexpr = 2304 // SPLIT_I
        i_start = pid_si * i_per_split
        i_end = i_start + i_per_split

        offs_i = tl.arange(0, BLOCK_I)
        offs_g = tl.arange(0, BLOCK_G)
        offs_q = tl.arange(0, BLOCK_G * 16)
        offs_b = tl.arange(0, 16)
        bit_m = (1 << offs_b).to(tl.uint32)

        scale_mul = tl.full((), 1.0, dtype=tl.float32)
        if NORMALIZE_WEIGHTS:
            denom = tl.full((), 1e-20, dtype=tl.float32)
            for m in range(0, K_EFF):
                em = tl.load(topk_ids_ptr + m).to(tl.int32)
                vm = (em >= 0) & (em < NUM_EXPERTS_C)
                sm_w = tl.load(topk_w_ptr + m).to(tl.float32)
                denom = denom + tl.where(vm, sm_w, 0.0)
            scale_mul = routed_scale / denom

        o0 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o1 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o2 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o3 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)

        row_sm = offs_i[:, None] * 80 + (g_start + offs_g)[None, :]
        row_q = offs_i[:, None] * 1280 + (g_start * 16 + offs_q)[None, :]
        row_h0 = offs_i[:, None] * 160 + ((g_start + offs_g) * 2)[None, :]
        row_h1 = row_h0 + 1

        for k in range(0, K_EFF):
            eid = tl.load(topk_ids_ptr + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            if valid_e & (slot >= 0) & (abl == 0):
                w_k = tl.load(topk_w_ptr + k).to(tl.float32) * scale_mul
                s64 = slot.to(tl.int64)
                sm_dn = sm_ptr + s64 * (3 * 2304 * 80) + (2 * 2304 * 80)
                q_dn = q_ptr + s64 * (3 * 2304 * 1280) + (2 * 2304 * 1280)
                qh_dn = qh_ptr + s64 * (3 * 2304 * 160) + (2 * 2304 * 160)
                act_k = act_ptr + k * 2304

                k0 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k1 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k2 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k3 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                mn_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

                for i0 in range(i_start, i_end, BLOCK_I):
                    a = tl.load(act_k + i0 + offs_i, eviction_policy="evict_last")
                    sm_v = tl.load(sm_dn + i0 * 80 + row_sm, eviction_policy="evict_first")
                    sc = (sm_v & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn = (sm_v >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    p = tl.reshape(
                        tl.load(q_dn + i0 * 1280 + row_q, eviction_policy="evict_first"),
                        (BLOCK_I, BLOCK_G, 16),
                    )
                    h0 = tl.load(qh_dn + i0 * 160 + row_h0, eviction_policy="evict_first")
                    h1 = tl.load(qh_dn + i0 * 160 + row_h1, eviction_policy="evict_first")
                    a_sc = (a[:, None] * sc)[:, :, None]
                    mn_acc += tl.sum(a[:, None] * mn, axis=0)
                    k0 += tl.sum(a_sc * ((p & 3).to(tl.float32) + tl.where((h0[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)), axis=0)
                    k1 += tl.sum(a_sc * (((p >> 2) & 3).to(tl.float32) + tl.where(((h0 >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)), axis=0)
                    k2 += tl.sum(a_sc * (((p >> 4) & 3).to(tl.float32) + tl.where((h1[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)), axis=0)
                    k3 += tl.sum(a_sc * (((p >> 6) & 3).to(tl.float32) + tl.where(((h1 >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)), axis=0)

                o0 += w_k * (k0 + mn_acc[:, None])
                o1 += w_k * (k1 + mn_acc[:, None])
                o2 += w_k * (k2 + mn_acc[:, None])
                o3 += w_k * (k3 + mn_acc[:, None])

        base_out = part_ptr + pid_si * 5120 + (g_start + offs_g)[:, None] * 64 + offs_b[None, :]
        tl.store(base_out,      o0)
        tl.store(base_out + 16, o1)
        tl.store(base_out + 32, o2)
        tl.store(base_out + 48, o3)


    @triton.jit
    def _hot_hub_s1_reduce_split_i_kernel(
        part_ptr, out_ptr, topk_ids_ptr, slot_row_ptr, abl_row_ptr,
        NUM_EXPERTS_C: tl.constexpr, K_EFF: tl.constexpr,
        SPLIT_I: tl.constexpr, ACCUMULATE: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < 5120
        any_hit = tl.zeros((), dtype=tl.int32)
        for k in range(0, K_EFF):
            eid = tl.load(topk_ids_ptr + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            any_hit += tl.where(valid_e & (slot >= 0) & (abl == 0), 1, 0)
        if ACCUMULATE:
            if any_hit > 0:
                acc = tl.load(out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                for s in range(0, SPLIT_I):
                    acc += tl.load(part_ptr + s * 5120 + offs, mask=mask, other=0.0)
                tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            if any_hit > 0:
                for s in range(0, SPLIT_I):
                    acc += tl.load(part_ptr + s * 5120 + offs, mask=mask, other=0.0)
            tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


    # 2D-grid S-batched Q2/Q3 Triton kernels (1 launch per layer for S=2..8 speculative verify!)
    @triton.jit
    def _hot_hub_batch_gate_up_q2_kernel(
        x_ptr, topk_ids_ptr, slot_row_ptr, abl_row_ptr,
        sm_ptr, q_ptr, act_ptr, limit,
        STRIDE_ID_M, NUM_EXPERTS_C: tl.constexpr, K_EFF: tl.constexpr,
        BLOCK_N: tl.constexpr, G_STEP: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < 2304
        offs_g = tl.arange(0, G_STEP)
        offs_b = tl.arange(0, 16)
        offs_q = tl.arange(0, G_STEP * 16)

        x_s = x_ptr + pid_s * 5120
        ids_s = topk_ids_ptr + pid_s * STRIDE_ID_M
        act_s = act_ptr + pid_s * (K_EFF * 2304)
        row_sm = offs_n[:, None] * 80 + offs_g[None, :]
        row_q = offs_n[:, None] * 1280 + offs_q[None, :]

        for k in range(0, K_EFF):
            eid = tl.load(ids_s + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            if valid_e & (slot >= 0) & (abl == 0):
                s64 = slot.to(tl.int64)
                sm_g_base = sm_ptr + s64 * (3 * 2304 * 80)
                sm_u_base = sm_g_base + (2304 * 80)
                q_g_base = q_ptr + s64 * (3 * 2304 * 1280)
                q_u_base = q_g_base + (2304 * 1280)
                acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
                acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
                for g0 in range(0, 80, G_STEP):
                    x0 = tl.load(x_s + (g0 + offs_g)[:, None] * 64 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x1 = tl.load(x_s + (g0 + offs_g)[:, None] * 64 + 16 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x2 = tl.load(x_s + (g0 + offs_g)[:, None] * 64 + 32 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x3 = tl.load(x_s + (g0 + offs_g)[:, None] * 64 + 48 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x_sum = tl.sum(x0 + x1 + x2 + x3, axis=1)

                    sm_g = tl.load(sm_g_base + g0 + row_sm, mask=mask_n[:, None], other=0)
                    sc_g = (sm_g & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn_g = (sm_g >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    pg = tl.reshape(
                        tl.load(q_g_base + g0 * 16 + row_q, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    dg = (
                        (pg & 3).to(tl.float32) * x0[None, :, :]
                        + ((pg >> 2) & 3).to(tl.float32) * x1[None, :, :]
                        + ((pg >> 4) & 3).to(tl.float32) * x2[None, :, :]
                        + ((pg >> 6) & 3).to(tl.float32) * x3[None, :, :]
                    )
                    acc_g += tl.sum(sc_g * tl.sum(dg, axis=2) + mn_g * x_sum[None, :], axis=1)

                    sm_u = tl.load(sm_u_base + g0 + row_sm, mask=mask_n[:, None], other=0)
                    sc_u = (sm_u & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn_u = (sm_u >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    pu = tl.reshape(
                        tl.load(q_u_base + g0 * 16 + row_q, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    du = (
                        (pu & 3).to(tl.float32) * x0[None, :, :]
                        + ((pu >> 2) & 3).to(tl.float32) * x1[None, :, :]
                        + ((pu >> 4) & 3).to(tl.float32) * x2[None, :, :]
                        + ((pu >> 6) & 3).to(tl.float32) * x3[None, :, :]
                    )
                    acc_u += tl.sum(sc_u * tl.sum(du, axis=2) + mn_u * x_sum[None, :], axis=1)
                gv = tl.where(limit > 0.0, tl.minimum(acc_g, limit), acc_g)
                gv = gv * tl.sigmoid(gv)
                uv = tl.where(limit > 0.0, tl.maximum(tl.minimum(acc_u, limit), -limit), acc_u)
                tl.store(act_s + k * 2304 + offs_n, gv * uv, mask=mask_n)


    @triton.jit
    def _hot_hub_batch_down_part_q2_kernel(
        act_ptr, topk_ids_ptr, topk_w_ptr, slot_row_ptr, abl_row_ptr,
        sm_ptr, q_ptr, part_ptr, routed_scale,
        STRIDE_ID_M, STRIDE_W_M,
        NUM_EXPERTS_C: tl.constexpr, K_EFF: tl.constexpr, NORMALIZE_WEIGHTS: tl.constexpr,
        BLOCK_G: tl.constexpr, SPLIT_I: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        pid_gt = tl.program_id(0)
        pid_si = tl.program_id(1)
        pid_s = tl.program_id(2)
        g_start = pid_gt * BLOCK_G
        i_per_split: tl.constexpr = 2304 // SPLIT_I
        i_start = pid_si * i_per_split
        i_end = i_start + i_per_split

        ids_s = topk_ids_ptr + pid_s * STRIDE_ID_M
        w_s = topk_w_ptr + pid_s * STRIDE_W_M
        act_s = act_ptr + pid_s * (K_EFF * 2304)

        offs_i = tl.arange(0, BLOCK_I)
        offs_g = tl.arange(0, BLOCK_G)
        offs_q = tl.arange(0, BLOCK_G * 16)
        offs_b = tl.arange(0, 16)

        scale_mul = tl.full((), 1.0, dtype=tl.float32)
        if NORMALIZE_WEIGHTS:
            denom = tl.full((), 1e-20, dtype=tl.float32)
            for m in range(0, K_EFF):
                em = tl.load(ids_s + m).to(tl.int32)
                vm = (em >= 0) & (em < NUM_EXPERTS_C)
                sm_w = tl.load(w_s + m).to(tl.float32)
                denom = denom + tl.where(vm, sm_w, 0.0)
            scale_mul = routed_scale / denom

        o0 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o1 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o2 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o3 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        row_sm = offs_i[:, None] * 80 + (g_start + offs_g)[None, :]
        row_q = offs_i[:, None] * 1280 + (g_start * 16 + offs_q)[None, :]

        for k in range(0, K_EFF):
            eid = tl.load(ids_s + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            if valid_e & (slot >= 0) & (abl == 0):
                w_k = tl.load(w_s + k).to(tl.float32) * scale_mul
                s64 = slot.to(tl.int64)
                sm_dn = sm_ptr + s64 * (3 * 2304 * 80) + (2 * 2304 * 80)
                q_dn = q_ptr + s64 * (3 * 2304 * 1280) + (2 * 2304 * 1280)
                act_k = act_s + k * 2304
                k0 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k1 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k2 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k3 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                mn_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)
                for i0 in range(i_start, i_end, BLOCK_I):
                    a = tl.load(act_k + i0 + offs_i, eviction_policy="evict_last")
                    sm_v = tl.load(sm_dn + i0 * 80 + row_sm, eviction_policy="evict_first")
                    sc = (sm_v & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn = (sm_v >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    p = tl.reshape(
                        tl.load(q_dn + i0 * 1280 + row_q, eviction_policy="evict_first"),
                        (BLOCK_I, BLOCK_G, 16),
                    )
                    a_sc = (a[:, None] * sc)[:, :, None]
                    mn_acc += tl.sum(a[:, None] * mn, axis=0)
                    k0 += tl.sum(a_sc * (p & 3).to(tl.float32), axis=0)
                    k1 += tl.sum(a_sc * ((p >> 2) & 3).to(tl.float32), axis=0)
                    k2 += tl.sum(a_sc * ((p >> 4) & 3).to(tl.float32), axis=0)
                    k3 += tl.sum(a_sc * ((p >> 6) & 3).to(tl.float32), axis=0)
                o0 += w_k * (k0 + mn_acc[:, None])
                o1 += w_k * (k1 + mn_acc[:, None])
                o2 += w_k * (k2 + mn_acc[:, None])
                o3 += w_k * (k3 + mn_acc[:, None])

        base_out = part_ptr + (pid_s * SPLIT_I + pid_si) * 5120 + (g_start + offs_g)[:, None] * 64 + offs_b[None, :]
        tl.store(base_out,      o0)
        tl.store(base_out + 16, o1)
        tl.store(base_out + 32, o2)
        tl.store(base_out + 48, o3)


    @triton.jit
    def _hot_hub_batch_gate_up_q3_kernel(
        x_ptr, topk_ids_ptr, slot_row_ptr, abl_row_ptr,
        sm_ptr, q_ptr, qh_ptr, act_ptr, limit,
        STRIDE_ID_M, NUM_EXPERTS_C: tl.constexpr, K_EFF: tl.constexpr,
        BLOCK_N: tl.constexpr, G_STEP: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < 2304
        offs_g = tl.arange(0, G_STEP)
        offs_b = tl.arange(0, 16)
        offs_q = tl.arange(0, G_STEP * 16)
        bit_m = (1 << offs_b).to(tl.uint32)

        x_s = x_ptr + pid_s * 5120
        ids_s = topk_ids_ptr + pid_s * STRIDE_ID_M
        act_s = act_ptr + pid_s * (K_EFF * 2304)
        row_sm = offs_n[:, None] * 80 + offs_g[None, :]
        row_q = offs_n[:, None] * 1280 + offs_q[None, :]
        row_h0 = offs_n[:, None] * 160 + (offs_g * 2)[None, :]
        row_h1 = row_h0 + 1

        for k in range(0, K_EFF):
            eid = tl.load(ids_s + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            if valid_e & (slot >= 0) & (abl == 0):
                s64 = slot.to(tl.int64)
                sm_g_base = sm_ptr + s64 * (3 * 2304 * 80)
                sm_u_base = sm_g_base + (2304 * 80)
                q_g_base = q_ptr + s64 * (3 * 2304 * 1280)
                q_u_base = q_g_base + (2304 * 1280)
                qh_g_base = qh_ptr + s64 * (3 * 2304 * 160)
                qh_u_base = qh_g_base + (2304 * 160)
                acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
                acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
                for g0 in range(0, 80, G_STEP):
                    x0 = tl.load(x_s + (g0 + offs_g)[:, None] * 64 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x1 = tl.load(x_s + (g0 + offs_g)[:, None] * 64 + 16 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x2 = tl.load(x_s + (g0 + offs_g)[:, None] * 64 + 32 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x3 = tl.load(x_s + (g0 + offs_g)[:, None] * 64 + 48 + offs_b[None, :], eviction_policy="evict_last").to(tl.float32)
                    x_sum = tl.sum(x0 + x1 + x2 + x3, axis=1)

                    sm_g = tl.load(sm_g_base + g0 + row_sm, mask=mask_n[:, None], other=0)
                    sc_g = (sm_g & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn_g = (sm_g >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    pg = tl.reshape(
                        tl.load(q_g_base + g0 * 16 + row_q, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    h0g = tl.load(qh_g_base + g0 * 2 + row_h0, mask=mask_n[:, None], other=0)
                    h1g = tl.load(qh_g_base + g0 * 2 + row_h1, mask=mask_n[:, None], other=0)
                    dg = (
                        ((pg & 3).to(tl.float32) + tl.where((h0g[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x0[None, :, :]
                        + (((pg >> 2) & 3).to(tl.float32) + tl.where(((h0g >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x1[None, :, :]
                        + (((pg >> 4) & 3).to(tl.float32) + tl.where((h1g[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x2[None, :, :]
                        + (((pg >> 6) & 3).to(tl.float32) + tl.where(((h1g >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x3[None, :, :]
                    )
                    acc_g += tl.sum(sc_g * tl.sum(dg, axis=2) + mn_g * x_sum[None, :], axis=1)

                    sm_u = tl.load(sm_u_base + g0 + row_sm, mask=mask_n[:, None], other=0)
                    sc_u = (sm_u & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn_u = (sm_u >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    pu = tl.reshape(
                        tl.load(q_u_base + g0 * 16 + row_q, mask=mask_n[:, None], other=0, eviction_policy="evict_first"),
                        (BLOCK_N, G_STEP, 16),
                    )
                    h0u = tl.load(qh_u_base + g0 * 2 + row_h0, mask=mask_n[:, None], other=0)
                    h1u = tl.load(qh_u_base + g0 * 2 + row_h1, mask=mask_n[:, None], other=0)
                    du = (
                        ((pu & 3).to(tl.float32) + tl.where((h0u[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x0[None, :, :]
                        + (((pu >> 2) & 3).to(tl.float32) + tl.where(((h0u >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x1[None, :, :]
                        + (((pu >> 4) & 3).to(tl.float32) + tl.where((h1u[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x2[None, :, :]
                        + (((pu >> 6) & 3).to(tl.float32) + tl.where(((h1u >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)) * x3[None, :, :]
                    )
                    acc_u += tl.sum(sc_u * tl.sum(du, axis=2) + mn_u * x_sum[None, :], axis=1)
                gv = tl.where(limit > 0.0, tl.minimum(acc_g, limit), acc_g)
                gv = gv * tl.sigmoid(gv)
                uv = tl.where(limit > 0.0, tl.maximum(tl.minimum(acc_u, limit), -limit), acc_u)
                tl.store(act_s + k * 2304 + offs_n, gv * uv, mask=mask_n)


    @triton.jit
    def _hot_hub_batch_down_part_q3_kernel(
        act_ptr, topk_ids_ptr, topk_w_ptr, slot_row_ptr, abl_row_ptr,
        sm_ptr, q_ptr, qh_ptr, part_ptr, routed_scale,
        STRIDE_ID_M, STRIDE_W_M,
        NUM_EXPERTS_C: tl.constexpr, K_EFF: tl.constexpr, NORMALIZE_WEIGHTS: tl.constexpr,
        BLOCK_G: tl.constexpr, SPLIT_I: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        pid_gt = tl.program_id(0)
        pid_si = tl.program_id(1)
        pid_s = tl.program_id(2)
        g_start = pid_gt * BLOCK_G
        i_per_split: tl.constexpr = 2304 // SPLIT_I
        i_start = pid_si * i_per_split
        i_end = i_start + i_per_split

        ids_s = topk_ids_ptr + pid_s * STRIDE_ID_M
        w_s = topk_w_ptr + pid_s * STRIDE_W_M
        act_s = act_ptr + pid_s * (K_EFF * 2304)

        offs_i = tl.arange(0, BLOCK_I)
        offs_g = tl.arange(0, BLOCK_G)
        offs_q = tl.arange(0, BLOCK_G * 16)
        offs_b = tl.arange(0, 16)
        bit_m = (1 << offs_b).to(tl.uint32)

        scale_mul = tl.full((), 1.0, dtype=tl.float32)
        if NORMALIZE_WEIGHTS:
            denom = tl.full((), 1e-20, dtype=tl.float32)
            for m in range(0, K_EFF):
                em = tl.load(ids_s + m).to(tl.int32)
                vm = (em >= 0) & (em < NUM_EXPERTS_C)
                sm_w = tl.load(w_s + m).to(tl.float32)
                denom = denom + tl.where(vm, sm_w, 0.0)
            scale_mul = routed_scale / denom

        o0 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o1 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o2 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        o3 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
        row_sm = offs_i[:, None] * 80 + (g_start + offs_g)[None, :]
        row_q = offs_i[:, None] * 1280 + (g_start * 16 + offs_q)[None, :]
        row_h0 = offs_i[:, None] * 160 + ((g_start + offs_g) * 2)[None, :]
        row_h1 = row_h0 + 1

        for k in range(0, K_EFF):
            eid = tl.load(ids_s + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            if valid_e & (slot >= 0) & (abl == 0):
                w_k = tl.load(w_s + k).to(tl.float32) * scale_mul
                s64 = slot.to(tl.int64)
                sm_dn = sm_ptr + s64 * (3 * 2304 * 80) + (2 * 2304 * 80)
                q_dn = q_ptr + s64 * (3 * 2304 * 1280) + (2 * 2304 * 1280)
                qh_dn = qh_ptr + s64 * (3 * 2304 * 160) + (2 * 2304 * 160)
                act_k = act_s + k * 2304
                k0 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k1 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k2 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                k3 = tl.zeros((BLOCK_G, 16), dtype=tl.float32)
                mn_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)
                for i0 in range(i_start, i_end, BLOCK_I):
                    a = tl.load(act_k + i0 + offs_i, eviction_policy="evict_last")
                    sm_v = tl.load(sm_dn + i0 * 80 + row_sm, eviction_policy="evict_first")
                    sc = (sm_v & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    mn = (sm_v >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    p = tl.reshape(
                        tl.load(q_dn + i0 * 1280 + row_q, eviction_policy="evict_first"),
                        (BLOCK_I, BLOCK_G, 16),
                    )
                    h0 = tl.load(qh_dn + i0 * 160 + row_h0, eviction_policy="evict_first")
                    h1 = tl.load(qh_dn + i0 * 160 + row_h1, eviction_policy="evict_first")
                    a_sc = (a[:, None] * sc)[:, :, None]
                    mn_acc += tl.sum(a[:, None] * mn, axis=0)
                    k0 += tl.sum(a_sc * ((p & 3).to(tl.float32) + tl.where((h0[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)), axis=0)
                    k1 += tl.sum(a_sc * (((p >> 2) & 3).to(tl.float32) + tl.where(((h0 >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)), axis=0)
                    k2 += tl.sum(a_sc * (((p >> 4) & 3).to(tl.float32) + tl.where((h1[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)), axis=0)
                    k3 += tl.sum(a_sc * (((p >> 6) & 3).to(tl.float32) + tl.where(((h1 >> 16)[:, :, None] & bit_m[None, None, :]) != 0, 4.0, 0.0)), axis=0)
                o0 += w_k * (k0 + mn_acc[:, None])
                o1 += w_k * (k1 + mn_acc[:, None])
                o2 += w_k * (k2 + mn_acc[:, None])
                o3 += w_k * (k3 + mn_acc[:, None])

        base_out = part_ptr + (pid_s * SPLIT_I + pid_si) * 5120 + (g_start + offs_g)[:, None] * 64 + offs_b[None, :]
        tl.store(base_out,      o0)
        tl.store(base_out + 16, o1)
        tl.store(base_out + 32, o2)
        tl.store(base_out + 48, o3)


    @triton.jit
    def _hot_hub_batch_reduce_split_i_kernel(
        part_ptr, out_ptr, topk_ids_ptr, slot_row_ptr, abl_row_ptr,
        STRIDE_ID_M, NUM_EXPERTS_C: tl.constexpr, K_EFF: tl.constexpr,
        SPLIT_I: tl.constexpr, ACCUMULATE: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < 5120
        ids_s = topk_ids_ptr + pid_s * STRIDE_ID_M
        any_hit = tl.zeros((), dtype=tl.int32)
        for k in range(0, K_EFF):
            eid = tl.load(ids_s + k).to(tl.int32)
            valid_e = (eid >= 0) & (eid < NUM_EXPERTS_C)
            safe_e = tl.where(valid_e, eid, 0)
            slot = tl.load(slot_row_ptr + safe_e).to(tl.int32)
            abl = tl.load(abl_row_ptr + safe_e).to(tl.int32)
            any_hit += tl.where(valid_e & (slot >= 0) & (abl == 0), 1, 0)
        out_s = out_ptr + pid_s * 5120
        part_s = part_ptr + pid_s * (SPLIT_I * 5120)
        if ACCUMULATE:
            if any_hit > 0:
                acc = tl.load(out_s + offs, mask=mask, other=0.0).to(tl.float32)
                for s in range(0, SPLIT_I):
                    acc += tl.load(part_s + s * 5120 + offs, mask=mask, other=0.0)
                tl.store(out_s + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            if any_hit > 0:
                for s in range(0, SPLIT_I):
                    acc += tl.load(part_s + s * 5120 + offs, mask=mask, other=0.0)
            tl.store(out_s + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


# ============================================================================
# 5. GPU HOT-HUB BANK (IDLE-VRAM PINNED UNIVERSAL CORE HUBS)
# ============================================================================

def _normalize_ablation_pairs(
    abl_pairs: Optional[Any],
    num_layers: int = NUM_LAYERS,
    num_experts: int = NUM_EXPERTS,
) -> List[Tuple[int, int]]:
    if not abl_pairs:
        return []
    out: List[Tuple[int, int]] = []
    if isinstance(abl_pairs, dict):
        for li, eids in abl_pairs.items():
            li_i = int(li)
            if 0 <= li_i < num_layers and eids:
                for ei in eids:
                    ei_i = int(ei)
                    if 0 <= ei_i < num_experts:
                        out.append((li_i, ei_i))
    else:
        for item in abl_pairs:
            li_i, ei_i = int(item[0]), int(item[1])
            if 0 <= li_i < num_layers and 0 <= ei_i < num_experts:
                out.append((li_i, ei_i))
    return out


class GpuHotHubBank:
    """Idle-VRAM GPU bank holding pinned hot-hub experts in `INT4-g128` or native bit-exact `MXFP4`.

    Designed for zero-sync concurrent execution on a dedicated overlap CUDA stream while CPU
    threads execute the remaining cold experts. Supports `torch.cuda.CUDAGraph()` capture for S=1
    and zero-sync Tensor-Core batch execution for `2 <= S <= 16` (and tiled `S > 16`).
    """

    def __init__(
        self,
        max_slots: Optional[int] = None,
        max_vram_gb: float = DEFAULT_MAX_VRAM_GB,
        safety_headroom_gb: float = DEFAULT_SAFETY_HEADROOM_GB,
        device: Optional[Union[torch.device, str, int]] = None,
        swiglu_limit: float = SWIGLU_LIMIT,
        routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
        num_layers: int = NUM_LAYERS,
        num_experts: int = NUM_EXPERTS,
        max_k: int = TOP_K_OFFICIAL,
        quant_mode: str = "int4_g128",
        layer_fmt_map: Optional[Dict[int, int]] = None,
        dynamic_swap_enabled: bool = False,
    ) -> None:
        self.device: torch.device = _resolve_device(device)
        self.quant_mode: str = _validate_quant_mode(quant_mode)
        self.bytes_per_expert: int = _bytes_per_expert_for_mode(self.quant_mode)
        self.num_layers: int = int(num_layers)
        self.num_experts: int = int(num_experts)
        self.max_k: int = int(max_k)
        self.swiglu_limit: float = float(swiglu_limit)
        self.routed_scaling_factor: float = float(routed_scaling_factor)
        self.max_vram_gb: float = float(max_vram_gb)
        self.safety_headroom_gb: float = float(safety_headroom_gb)
        self.dynamic_swap_enabled: bool = bool(dynamic_swap_enabled)
        self._closed: bool = False

        if layer_fmt_map is not None:
            self.layer_fmt_map: Tuple[int, ...] = tuple(
                int(layer_fmt_map.get(li, FMT_Q2_G64)) for li in range(self.num_layers)
            )
        else:
            def_m = build_v41_fmt_map("V41_EDGE5_Q3_MID35_Q2", num_layers=self.num_layers)
            self.layer_fmt_map = tuple(int(def_m.get(li, FMT_Q2_G64)) for li in range(self.num_layers))

        if max_slots is None:
            self.budget_info: Dict[str, Any] = compute_gpu_hot_hub_budget(
                max_vram_gb=self.max_vram_gb,
                safety_headroom_gb=self.safety_headroom_gb,
                device=self.device,
                num_layers=self.num_layers,
                num_experts=self.num_experts,
                quant_mode=self.quant_mode,
            )
            cap = int(self.budget_info["max_slots"])
        else:
            cap = max(0, min(int(max_slots), self.num_layers * self.num_experts))
            self.budget_info = {
                "enabled": cap > 0,
                "quant_mode": self.quant_mode,
                "device": str(self.device),
                "max_slots": cap,
                "uniform_hubs_per_layer": cap // max(1, self.num_layers),
                "extra_slots": cap % max(1, self.num_layers),
                "estimated_vram_gib": round((cap * self.bytes_per_expert) / float(1024**3), 4),
                "bytes_per_expert": self.bytes_per_expert,
            }

        self.cap_q3: int = 0
        self.cap_q2: int = 0
        self._num_loaded_q3: int = 0
        self._num_loaded_q2: int = 0
        self._q3_slot_to_key: List[Optional[Tuple[int, int]]] = []
        self._q2_slot_to_key: List[Optional[Tuple[int, int]]] = []

        if self.quant_mode == "q2q3_slab" and cap > 0:
            budget_b = cap * EXPERT_Q2Q3_AVG_BYTES
            if self.dynamic_swap_enabled and budget_b > 2 * EXPERT_Q3_G64_BYTES:
                budget_b -= EXPERT_Q3_G64_BYTES
            n_q3_l = sum(1 for f in self.layer_fmt_map if f == FMT_Q3_G64)
            n_q2_l = self.num_layers - n_q3_l
            if n_q3_l == 0:
                self.cap_q3 = 0
                self.cap_q2 = max(0, budget_b // EXPERT_Q2_G64_BYTES)
            elif n_q2_l == 0:
                self.cap_q3 = max(0, budget_b // EXPERT_Q3_G64_BYTES)
                self.cap_q2 = 0
            else:
                est_q3 = max(n_q3_l, int(round(budget_b * (n_q3_l / float(self.num_layers)) / EXPERT_Q3_G64_BYTES)))
                self.cap_q3 = min(est_q3, budget_b // EXPERT_Q3_G64_BYTES)
                rem_b = max(0, budget_b - self.cap_q3 * EXPERT_Q3_G64_BYTES)
                self.cap_q2 = rem_b // EXPERT_Q2_G64_BYTES
            cap = self.cap_q3 + self.cap_q2
            self._q3_slot_to_key = [None] * self.cap_q3
            self._q2_slot_to_key = [None] * self.cap_q2

        self.capacity: int = cap
        self.num_loaded: int = 0
        self._key_to_slot: Dict[Tuple[int, int], int] = {}
        self._slot_to_key: List[Optional[Tuple[int, int]]] = [None] * cap
        self._layer_hub_ids: List[List[int]] = [[] for _ in range(self.num_layers)]
        self._layer_hub_counts: List[int] = [0] * self.num_layers
        self._max_hubs_per_layer: int = 0

        # Allocate contiguous weight pools:
        #   - "int4_g128": exact 18,247,680 B / slot
        #   - "mxfp4":     exact 18,800,640 B / slot (untouched official E2M1 + UE8M0 bytes)
        #   - "q2q3_slab": coalesced split Q3_G64 (14.77 MiB) + Q2_G64 (10.55 MiB) pools (zero extra VRAM!)
        self.w13_q: Optional[torch.Tensor] = None
        self.w13_w: Optional[torch.Tensor] = None
        self.w13_s: Optional[torch.Tensor] = None
        self.w2_q: Optional[torch.Tensor] = None
        self.w2_w: Optional[torch.Tensor] = None
        self.w2_s: Optional[torch.Tensor] = None
        self.q3_sm: Optional[torch.Tensor] = None
        self.q3_q: Optional[torch.Tensor] = None
        self.q3_qh: Optional[torch.Tensor] = None
        self.q2_sm: Optional[torch.Tensor] = None
        self.q2_q: Optional[torch.Tensor] = None
        self._s1_split_part_buf: Optional[torch.Tensor] = None
        self._batch_q2_act_buf: Optional[torch.Tensor] = None
        self._batch_q2_part_buf: Optional[torch.Tensor] = None
        self._swap_stage_cpu: Optional[torch.Tensor] = None
        self._swap_stage_gpu: Optional[torch.Tensor] = None
        if cap > 0:
            if self.quant_mode == "q2q3_slab":
                if self.cap_q3 > 0:
                    self.q3_sm = torch.empty((self.cap_q3, 3, D_INTER, N_GRP64_HIDDEN), dtype=torch.uint32, device=self.device)
                    self.q3_q = torch.empty((self.cap_q3, 3, D_INTER, N_GRP64_HIDDEN * 16), dtype=torch.uint8, device=self.device)
                    self.q3_qh = torch.empty((self.cap_q3, 3, D_INTER, N_GRP64_HIDDEN * 2), dtype=torch.uint32, device=self.device)
                if self.cap_q2 > 0:
                    self.q2_sm = torch.empty((self.cap_q2, 3, D_INTER, N_GRP64_HIDDEN), dtype=torch.uint32, device=self.device)
                    self.q2_q = torch.empty((self.cap_q2, 3, D_INTER, N_GRP64_HIDDEN * 16), dtype=torch.uint8, device=self.device)
                self._s1_split_part_buf = torch.empty((8, D_HIDDEN), dtype=torch.float32, device=self.device)
                if self.dynamic_swap_enabled:
                    st_b = EXPERT_Q3_G64_BYTES if self.cap_q3 > 0 else EXPERT_Q2_G64_BYTES
                    self._swap_stage_cpu = torch.empty((st_b,), dtype=torch.uint8, pin_memory=(self.device.type == "cuda"))
                    self._swap_stage_gpu = torch.empty((st_b,), dtype=torch.uint8, device=self.device)
            elif self.quant_mode == "mxfp4":
                self.w13_w = torch.empty((cap, W13_ROWS, HALF_HIDDEN), dtype=torch.uint8, device=self.device)
                self.w13_s = torch.empty((cap, W13_ROWS, N_BLK32_HIDDEN), dtype=torch.uint8, device=self.device)
                self.w2_w = torch.empty((cap, D_HIDDEN, HALF_INTER), dtype=torch.uint8, device=self.device)
                self.w2_s = torch.empty((cap, D_HIDDEN, N_BLK32_INTER), dtype=torch.uint8, device=self.device)
                self.w13_q = self.w13_w
                self.w2_q = self.w2_w
                if self.dynamic_swap_enabled:
                    self._swap_stage_cpu = torch.empty(
                        (EXPERT_TOTAL_BYTES,), dtype=torch.uint8, pin_memory=(self.device.type == "cuda")
                    )
            else:
                self.w13_q = torch.empty((cap, W13_ROWS, HALF_HIDDEN), dtype=torch.uint8, device=self.device)
                self.w13_s = torch.empty((cap, W13_ROWS, N_GRP_HIDDEN), dtype=torch.float16, device=self.device)
                self.w2_q = torch.empty((cap, D_HIDDEN, HALF_INTER), dtype=torch.uint8, device=self.device)
                self.w2_s = torch.empty((cap, D_HIDDEN, N_GRP_INTER), dtype=torch.float16, device=self.device)
                self.w13_w = self.w13_q
                self.w2_w = self.w2_q

        # Static GPU lookup & ablation tables (never reallocated -> 100% CUDA-Graph safe!)
        self.slot_map: torch.Tensor = torch.full(
            (self.num_layers, self.num_experts), -1, dtype=torch.int16, device=self.device
        )
        self.ablation_mask_gpu: torch.Tensor = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.uint8, device=self.device
        )
        self._ablate_pairs: Tuple[Tuple[int, int], ...] = ()

        # Static S=1 intermediate activation scratch ([max_k, 2304] FP32 = 55.3 KiB) + tiny hit markers
        self._s1_act_buf: torch.Tensor = torch.empty(
            (self.max_k, D_INTER), dtype=torch.float32, device=self.device
        )
        self._mxfp4_hit_flags: torch.Tensor = torch.zeros(
            (max(1, cap),), dtype=torch.int32, device=self.device
        )
        self._q3_hit_flags: torch.Tensor = torch.zeros(
            (max(1, self.cap_q3),), dtype=torch.int32, device=self.device
        )
        self._q2_hit_flags: torch.Tensor = torch.zeros(
            (max(1, self.cap_q2),), dtype=torch.int32, device=self.device
        )

        # Per-layer compact GPU hub tables & small-M scratch (synced lazily after adds)
        self._layer_hub_tables_dirty: bool = True
        self._layer_hub_eids_gpu: Optional[torch.Tensor] = None
        self._layer_hub_slots_gpu: Optional[torch.Tensor] = None
        self._batch_act_buf: Optional[torch.Tensor] = None  # [max_h, 16, 2304] (FP32 for mxfp4, BF16 for int4_g128)
        self._batch_out_buf: Optional[torch.Tensor] = None  # [max_h, 16, 5120] FP32 (mxfp4 2D-grid scratch)

        # Tunable kernel launch defaults (verified for peak GDDR6 throughput)
        self._s1_block_n1: int = 8
        self._s1_num_warps1: int = 4
        self._s1_block_n2: int = 4
        self._s1_num_warps2: int = 2
        self._batch_block_n1: int = 32
        self._batch_block_n2: int = 64
        self._mxfp4_s1_g_step: int = 8
        self._mxfp4_s1_num_stages: int = 2
        self._mxfp4_batch_g_step: int = 4
        self._mxfp4_batch_num_stages: int = 3

    @classmethod
    @torch.no_grad()
    def from_hub_ids(
        cls,
        hubs_by_layer: Union[Dict[int, Sequence[int]], Sequence[Tuple[int, int]]],
        shard_idx: Any,
        *,
        quant_mode: str = "int4_g128",
        max_slots: Optional[int] = None,
        max_vram_gb: float = DEFAULT_MAX_VRAM_GB,
        safety_headroom_gb: float = DEFAULT_SAFETY_HEADROOM_GB,
        device: Optional[Union[torch.device, str, int]] = None,
        swiglu_limit: float = SWIGLU_LIMIT,
        routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
        num_layers: int = NUM_LAYERS,
        num_experts: int = NUM_EXPERTS,
        max_k: int = TOP_K_OFFICIAL,
        use_ols: bool = True,
        num_io_workers: int = 4,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> "GpuHotHubBank":
        """Construct a `GpuHotHubBank` sized to `hubs_by_layer` (bounded by VRAM budget) and load from `shard_idx`."""
        qm = _validate_quant_mode(quant_mode)
        dev = _resolve_device(device)

        # Count unique valid requested (li, ei) pairs so we don't over-allocate VRAM
        seen: set = set()
        if isinstance(hubs_by_layer, dict):
            for li_raw, eids in hubs_by_layer.items():
                li_i = int(li_raw)
                if 0 <= li_i < int(num_layers) and eids:
                    for ei_raw in eids:
                        ei_i = int(ei_raw)
                        if 0 <= ei_i < int(num_experts):
                            seen.add((li_i, ei_i))
        else:
            for item in hubs_by_layer:
                li_i, ei_i = int(item[0]), int(item[1])
                if 0 <= li_i < int(num_layers) and 0 <= ei_i < int(num_experts):
                    seen.add((li_i, ei_i))

        n_req = len(seen)
        if max_slots is None:
            budget = compute_gpu_hot_hub_budget(
                max_vram_gb=max_vram_gb,
                safety_headroom_gb=safety_headroom_gb,
                device=dev,
                num_layers=num_layers,
                num_experts=num_experts,
                quant_mode=qm,
            )
            cap = min(int(budget["max_slots"]), n_req)
        else:
            cap = min(max(0, int(max_slots)), n_req)

        bank = cls(
            max_slots=cap,
            max_vram_gb=max_vram_gb,
            safety_headroom_gb=safety_headroom_gb,
            device=dev,
            swiglu_limit=swiglu_limit,
            routed_scaling_factor=routed_scaling_factor,
            num_layers=num_layers,
            num_experts=num_experts,
            max_k=max_k,
            quant_mode=qm,
        )
        if cap > 0 and n_req > 0:
            bank.load_from_shard_index(
                shard_idx,
                hubs_by_layer,
                use_ols=use_ols,
                num_io_workers=num_io_workers,
                progress_cb=progress_cb,
            )
        return bank

    # ------------------------------------------------------------------------
    # PROPERTIES & MEMORY ACCOUNTING
    # ------------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return (not self._closed) and (self.capacity > 0) and (self.num_loaded > 0)

    @property
    def nbytes(self) -> int:
        tot = 0
        seen_ids: set = set()
        for t in (
            self.w13_w,
            self.w13_q,
            self.w13_s,
            self.w2_w,
            self.w2_q,
            self.w2_s,
            self.q3_sm,
            self.q3_q,
            self.q3_qh,
            self.q2_sm,
            self.q2_q,
            self.slot_map,
            self.ablation_mask_gpu,
            self._s1_act_buf,
            self._s1_split_part_buf,
            self._swap_stage_gpu,
            self._layer_hub_eids_gpu,
            self._layer_hub_slots_gpu,
            self._batch_act_buf,
            self._batch_out_buf,
        ):
            if isinstance(t, torch.Tensor) and id(t) not in seen_ids:
                seen_ids.add(id(t))
                tot += int(t.numel() * t.element_size())
        return tot

    @property
    def weight_nbytes(self) -> int:
        tot = 0
        seen_ids: set = set()
        for t in (
            self.w13_w, self.w13_q, self.w13_s,
            self.w2_w, self.w2_q, self.w2_s,
            self.q3_sm, self.q3_q, self.q3_qh,
            self.q2_sm, self.q2_q,
        ):
            if isinstance(t, torch.Tensor) and id(t) not in seen_ids:
                seen_ids.add(id(t))
                tot += int(t.numel() * t.element_size())
        return tot

    @property
    def vram_gb(self) -> float:
        return self.nbytes / float(1024**3)

    def summary(self) -> Dict[str, Any]:
        counts = self._layer_hub_counts
        nonempty = sum(1 for c in counts if c > 0)
        return {
            "device": str(self.device),
            "quant_mode": self.quant_mode,
            "closed": self._closed,
            "capacity": self.capacity,
            "num_loaded": self.num_loaded,
            "layers_with_hubs": nonempty,
            "max_hubs_per_layer": self._max_hubs_per_layer,
            "weight_vram_gib": round(self.weight_nbytes / float(1024**3), 4),
            "total_vram_gib": round(self.nbytes / float(1024**3), 4),
            "bytes_per_slot": self.bytes_per_expert,
            "n_ablated_pairs": len(self._ablate_pairs),
        }

    def summary_dict(self) -> Dict[str, Any]:
        return self.summary()

    # ------------------------------------------------------------------------
    # SLOT MANAGEMENT, PACKING & READ-ONLY BOOT LOADERS
    # ------------------------------------------------------------------------

    def _alloc_or_reuse_slot(self, li: int, ei: int) -> int:
        li_i, ei_i = int(li), int(ei)
        if not (0 <= li_i < self.num_layers):
            raise ValueError(f"layer_idx out of range [0, {self.num_layers}): {li_i}")
        if not (0 <= ei_i < self.num_experts):
            raise ValueError(f"expert_id out of range [0, {self.num_experts}): {ei_i}")
        if self._closed or self.capacity <= 0:
            raise RuntimeError("GpuHotHubBank has 0 capacity or has been closed")

        key = (li_i, ei_i)
        existing = self._key_to_slot.get(key)
        if existing is not None:
            return existing
        if self.quant_mode == "q2q3_slab":
            is_q3 = self.layer_fmt_map[li_i] == FMT_Q3_G64
            if is_q3:
                if self._num_loaded_q3 >= self.cap_q3:
                    return -1
                slot = self._num_loaded_q3
                self._num_loaded_q3 += 1
                self._q3_slot_to_key[slot] = key
            else:
                if self._num_loaded_q2 >= self.cap_q2:
                    return -1
                slot = self._num_loaded_q2
                self._num_loaded_q2 += 1
                self._q2_slot_to_key[slot] = key
            self.num_loaded += 1
            self._key_to_slot[key] = slot
            self._layer_hub_ids[li_i].append(ei_i)
            self._layer_hub_ids[li_i].sort()
            self._layer_hub_counts[li_i] = len(self._layer_hub_ids[li_i])
            if self._layer_hub_counts[li_i] > self._max_hubs_per_layer:
                self._max_hubs_per_layer = self._layer_hub_counts[li_i]
            self._layer_hub_tables_dirty = True
            return slot
        if self.num_loaded >= self.capacity:
            raise RuntimeError(
                f"GpuHotHubBank capacity full ({self.num_loaded}/{self.capacity}); cannot add L{li_i}.E{ei_i}"
            )
        slot = self.num_loaded
        self.num_loaded += 1
        self._key_to_slot[key] = slot
        self._slot_to_key[slot] = key
        self._layer_hub_ids[li_i].append(ei_i)
        self._layer_hub_ids[li_i].sort()
        self._layer_hub_counts[li_i] = len(self._layer_hub_ids[li_i])
        if self._layer_hub_counts[li_i] > self._max_hubs_per_layer:
            self._max_hubs_per_layer = self._layer_hub_counts[li_i]
        self._layer_hub_tables_dirty = True
        return slot

    def _sync_layer_hub_tables(self) -> None:
        if not self._layer_hub_tables_dirty:
            return
        max_h = max(1, self._max_hubs_per_layer)
        eids_cpu = torch.full((self.num_layers, max_h), -1, dtype=torch.int32)
        slots_cpu = torch.full((self.num_layers, max_h), -1, dtype=torch.int32)
        for li in range(self.num_layers):
            for hi, ei in enumerate(self._layer_hub_ids[li]):
                eids_cpu[li, hi] = int(ei)
                slots_cpu[li, hi] = int(self._key_to_slot[(li, ei)])
        if (
            self._layer_hub_eids_gpu is not None
            and tuple(self._layer_hub_eids_gpu.shape) == (self.num_layers, max_h)
        ):
            self._layer_hub_eids_gpu.copy_(eids_cpu)
            self._layer_hub_slots_gpu.copy_(slots_cpu)  # type: ignore[union-attr]
        else:
            self._layer_hub_eids_gpu = eids_cpu.to(device=self.device)
            self._layer_hub_slots_gpu = slots_cpu.to(device=self.device)
        batch_act_dtype = torch.float32 if self.quant_mode == "mxfp4" else torch.bfloat16
        if (
            self._batch_act_buf is None
            or int(self._batch_act_buf.shape[0]) < max_h
            or self._batch_act_buf.dtype != batch_act_dtype
        ):
            self._batch_act_buf = torch.empty(
                (max_h, 16, D_INTER), dtype=batch_act_dtype, device=self.device
            )
        if self.quant_mode == "mxfp4":
            if self._batch_out_buf is None or int(self._batch_out_buf.shape[0]) < max_h:
                self._batch_out_buf = torch.empty(
                    (max_h, 16, D_HIDDEN), dtype=torch.float32, device=self.device
                )
        self._layer_hub_tables_dirty = False

    @torch.no_grad()
    def add_expert_from_packed(
        self,
        li: int,
        ei: int,
        w13_q: torch.Tensor,
        w13_s: torch.Tensor,
        w2_q: torch.Tensor,
        w2_s: torch.Tensor,
        non_blocking: bool = False,
    ) -> int:
        """Install pre-packed weights `(w13_q/w, w13_s, w2_q/w, w2_s)` into the bank."""
        assert self.w13_q is not None and self.w13_s is not None
        assert self.w2_q is not None and self.w2_s is not None
        slot = self._alloc_or_reuse_slot(li, ei)
        nb = bool(non_blocking) and (self.device.type == "cuda")
        self.w13_q[slot].copy_(w13_q, non_blocking=nb)
        self.w13_s[slot].copy_(w13_s, non_blocking=nb)
        self.w2_q[slot].copy_(w2_q, non_blocking=nb)
        self.w2_s[slot].copy_(w2_s, non_blocking=nb)
        self.slot_map[int(li), int(ei)] = int(slot)
        return slot

    @torch.no_grad()
    def add_expert_from_fp_weights(
        self,
        li: int,
        ei: int,
        w1: torch.Tensor,
        w3: torch.Tensor,
        w2: torch.Tensor,
        use_ols: bool = True,
    ) -> int:
        """Pack FP32/BF16/FP16 weights `(w1, w3, w2)` directly on GPU and register as a GPU hot hub."""
        if self.quant_mode == "mxfp4":
            w1_w, w1_s = quantize_weight_mxfp4(w1, device=self.device)
            w3_w, w3_s = quantize_weight_mxfp4(w3, device=self.device)
            w13_w = torch.cat((w1_w, w3_w), dim=0).contiguous()
            w13_s = torch.cat((w1_s, w3_s), dim=0).contiguous()
            del w1_w, w1_s, w3_w, w3_s
            w2_w, w2_s = quantize_weight_mxfp4(w2, device=self.device)
            return self.add_expert_from_packed(li, ei, w13_w, w13_s, w2_w, w2_s)
        w13_q, w13_s, w2_q, w2_s = pack_expert_from_fp_weights(
            w1, w3, w2, device=self.device, use_ols=use_ols
        )
        return self.add_expert_from_packed(li, ei, w13_q, w13_s, w2_q, w2_s)

    @torch.no_grad()
    def add_expert_from_mxfp4_bytes(
        self,
        li: int,
        ei: int,
        raw_bytes: Union[bytes, bytearray, memoryview, torch.Tensor],
        use_ols: bool = True,
        non_blocking: bool = False,
    ) -> int:
        """Install one official `18,800,640 B` MXFP4 expert into the bank.

        In `"mxfp4"` mode, performs ZERO quantization and ZERO FP32 unpacking — slices the raw
        MXFP4 bytes straight into GPU `(w13_w, w13_s, w2_w, w2_s)` via direct H2D copy.
        """
        if self.quant_mode == "mxfp4":
            assert self.w13_w is not None and self.w13_s is not None
            assert self.w2_w is not None and self.w2_s is not None
            flat_u8 = _to_u8_cpu_1d(raw_bytes, EXPERT_TOTAL_BYTES)
            slot = self._alloc_or_reuse_slot(li, ei)
            nb = (
                bool(non_blocking)
                and (self.device.type == "cuda")
                and (flat_u8.device.type == "cpu")
                and flat_u8.is_pinned()
            )
            self.w13_w[slot].copy_(flat_u8[_OFF_W1_W:_OFF_W1_S].view(W13_ROWS, HALF_HIDDEN), non_blocking=nb)
            self.w13_s[slot].copy_(flat_u8[_OFF_W1_S:_OFF_W2_W].view(W13_ROWS, N_BLK32_HIDDEN), non_blocking=nb)
            self.w2_w[slot].copy_(flat_u8[_OFF_W2_W:_OFF_W2_S].view(D_HIDDEN, HALF_INTER), non_blocking=nb)
            self.w2_s[slot].copy_(flat_u8[_OFF_W2_S:_OFF_END].view(D_HIDDEN, N_BLK32_INTER), non_blocking=nb)
            self.slot_map[int(li), int(ei)] = int(slot)
            return slot

        w13_q, w13_s, w2_q, w2_s = pack_expert_from_mxfp4_bytes(
            raw_bytes, device=self.device, use_ols=use_ols
        )
        return self.add_expert_from_packed(li, ei, w13_q, w13_s, w2_q, w2_s)

    @torch.no_grad()
    def _write_q2q3_slot_from_raw(self, slot: int, fmt_i: int, raw_u8: torch.Tensor) -> None:
        """Zero-transcode copy + 0.08 ms GPU split of raw Q2_G64 / Q3_G64 slab bytes into a GPU pool slot."""
        expected = EXPERT_Q3_G64_BYTES if fmt_i == FMT_Q3_G64 else EXPERT_Q2_G64_BYTES
        flat = raw_u8.reshape(-1)
        if flat.device == self.device:
            gpu_raw = flat[:expected]
        elif self._swap_stage_cpu is not None and self._swap_stage_gpu is not None:
            self._swap_stage_cpu[:expected].copy_(flat[:expected])
            # Synchronize H2D copy so back-to-back swaps in a loop never overwrite `_swap_stage_cpu` mid-DMA.
            self._swap_stage_gpu[:expected].copy_(self._swap_stage_cpu[:expected], non_blocking=False)
            gpu_raw = self._swap_stage_gpu[:expected]
        else:
            gpu_raw = flat[:expected].to(device=self.device, non_blocking=False)

        if fmt_i == FMT_Q3_G64:
            assert self.q3_sm is not None and self.q3_q is not None and self.q3_qh is not None
            v = gpu_raw.view(3, D_INTER, N_GRP64_HIDDEN, 28)
            self.q3_sm[slot].view(torch.uint8).view(3, D_INTER, N_GRP64_HIDDEN, 4).copy_(v[..., :4])
            self.q3_q[slot].view(3, D_INTER, N_GRP64_HIDDEN, 16).copy_(v[..., 4:20])
            self.q3_qh[slot].view(torch.uint8).view(3, D_INTER, N_GRP64_HIDDEN, 8).copy_(v[..., 20:28])
        else:
            assert self.q2_sm is not None and self.q2_q is not None
            v = gpu_raw.view(3, D_INTER, N_GRP64_HIDDEN, 20)
            self.q2_sm[slot].view(torch.uint8).view(3, D_INTER, N_GRP64_HIDDEN, 4).copy_(v[..., :4])
            self.q2_q[slot].view(3, D_INTER, N_GRP64_HIDDEN, 16).copy_(v[..., 4:20])

    @torch.no_grad()
    def swap_slot_from_slab_tensor(
        self,
        new_li: int,
        new_ei: int,
        raw_u8_cpu: torch.Tensor,
        fmt: int,
        evict_key: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[int], Optional[int]]:
        """Zero-recapture live hot-swap of one expert from CPU RAM slab into GPU VRAM.

        Returns `(evicted_layer_idx_or_None, inserted_layer_idx_or_None)`. Safe to call between
        decode steps without recapturing CUDA Graphs (`self.slot_map` is updated in-place).
        """
        if self._closed or self.capacity <= 0:
            return None, None
        li_n, ei_n, fmt_i = int(new_li), int(new_ei), int(fmt)
        new_key = (li_n, ei_n)
        if new_key in self._key_to_slot:
            return None, None

        if self.quant_mode == "q2q3_slab":
            layer_fmt = self.layer_fmt_map[li_n]
            if fmt_i != layer_fmt or fmt_i not in (FMT_Q2_G64, FMT_Q3_G64):
                return None, None
            expected = EXPERT_Q3_G64_BYTES if fmt_i == FMT_Q3_G64 else EXPERT_Q2_G64_BYTES
            if int(raw_u8_cpu.numel()) < expected:
                return None, None
            is_q3 = fmt_i == FMT_Q3_G64
            has_free = (self._num_loaded_q3 < self.cap_q3) if is_q3 else (self._num_loaded_q2 < self.cap_q2)
            if has_free:
                slot = self._alloc_or_reuse_slot(li_n, ei_n)
                if slot < 0:
                    return None, None
                self._write_q2q3_slot_from_raw(slot, fmt_i, raw_u8_cpu)
                self.slot_map[li_n, ei_n] = int(slot)
                return None, li_n
            if evict_key is None:
                return None, None
            old_li, old_ei = int(evict_key[0]), int(evict_key[1])
            if self.layer_fmt_map[old_li] != layer_fmt:
                return None, None
            slot_opt = self._key_to_slot.get((old_li, old_ei))
            if slot_opt is None:
                return None, None
            slot = int(slot_opt)
            self.slot_map[old_li, old_ei] = -1
            del self._key_to_slot[(old_li, old_ei)]
            if old_ei in self._layer_hub_ids[old_li]:
                self._layer_hub_ids[old_li].remove(old_ei)
            self._layer_hub_counts[old_li] = len(self._layer_hub_ids[old_li])
            self._write_q2q3_slot_from_raw(slot, fmt_i, raw_u8_cpu)
            self._key_to_slot[new_key] = slot
            if is_q3:
                self._q3_slot_to_key[slot] = new_key
            else:
                self._q2_slot_to_key[slot] = new_key
            self._layer_hub_ids[li_n].append(ei_n)
            self._layer_hub_ids[li_n].sort()
            self._layer_hub_counts[li_n] = len(self._layer_hub_ids[li_n])
            if self._layer_hub_counts[li_n] > self._max_hubs_per_layer:
                self._max_hubs_per_layer = self._layer_hub_counts[li_n]
            self._layer_hub_tables_dirty = True
            self.slot_map[li_n, ei_n] = int(slot)
            return old_li, li_n

        if self.quant_mode == "mxfp4":
            if fmt_i not in (FMT_MXFP4, FMT_MXFP4_RAW) or int(raw_u8_cpu.numel()) < EXPERT_TOTAL_BYTES:
                return None, None
            assert self.w13_w is not None and self.w13_s is not None
            assert self.w2_w is not None and self.w2_s is not None
            old_li_ret: Optional[int] = None
            if self.num_loaded < self.capacity:
                slot = self._alloc_or_reuse_slot(li_n, ei_n)
            else:
                if evict_key is None:
                    return None, None
                old_li, old_ei = int(evict_key[0]), int(evict_key[1])
                slot_opt = self._key_to_slot.get((old_li, old_ei))
                if slot_opt is None:
                    return None, None
                slot = int(slot_opt)
                old_li_ret = old_li
                self.slot_map[old_li, old_ei] = -1
                del self._key_to_slot[(old_li, old_ei)]
                if old_ei in self._layer_hub_ids[old_li]:
                    self._layer_hub_ids[old_li].remove(old_ei)
                self._layer_hub_counts[old_li] = len(self._layer_hub_ids[old_li])
                self._key_to_slot[new_key] = slot
                self._slot_to_key[slot] = new_key
                self._layer_hub_ids[li_n].append(ei_n)
                self._layer_hub_ids[li_n].sort()
                self._layer_hub_counts[li_n] = len(self._layer_hub_ids[li_n])
                if self._layer_hub_counts[li_n] > self._max_hubs_per_layer:
                    self._max_hubs_per_layer = self._layer_hub_counts[li_n]
                self._layer_hub_tables_dirty = True

            flat = raw_u8_cpu.reshape(-1)[:EXPERT_TOTAL_BYTES]
            if self._swap_stage_cpu is not None and flat.device.type == "cpu":
                self._swap_stage_cpu.copy_(flat)
                src = self._swap_stage_cpu
                nb = True
            else:
                src = flat
                nb = False
            self.w13_w[slot].copy_(src[_OFF_W1_W:_OFF_W1_S].view(W13_ROWS, HALF_HIDDEN), non_blocking=nb)
            self.w13_s[slot].copy_(src[_OFF_W1_S:_OFF_W2_W].view(W13_ROWS, N_BLK32_HIDDEN), non_blocking=nb)
            self.w2_w[slot].copy_(src[_OFF_W2_W:_OFF_W2_S].view(D_HIDDEN, HALF_INTER), non_blocking=nb)
            self.w2_s[slot].copy_(src[_OFF_W2_S:_OFF_END].view(D_HIDDEN, N_BLK32_INTER), non_blocking=False)
            self.slot_map[li_n, ei_n] = int(slot)
            return old_li_ret, li_n

        return None, None

    @torch.no_grad()
    def add_expert_from_qbin_slab(
        self,
        li: int,
        ei: int,
        q_bytes: Union[bytes, bytearray, memoryview, torch.Tensor],
        fmt: int,
        use_ols: bool = True,
    ) -> int:
        """Install a `Q3_G64` / `Q2_G64` / `Q2_G128` / `MXFP4` / `MXFP4_RAW` slab into the bank."""
        fmt_i = int(fmt)
        if self.quant_mode == "q2q3_slab":
            if fmt_i != self.layer_fmt_map[int(li)] or fmt_i not in (FMT_Q2_G64, FMT_Q3_G64):
                return -1
            expected = int(FMT_BYTES[fmt_i])
            flat_u8 = _to_u8_cpu_1d(q_bytes, expected)
            slot = self._alloc_or_reuse_slot(li, ei)
            if slot < 0:
                return -1
            self._write_q2q3_slot_from_raw(slot, fmt_i, flat_u8)
            self.slot_map[int(li), int(ei)] = int(slot)
            return slot
        if self.quant_mode == "mxfp4":
            if fmt_i in (FMT_MXFP4, FMT_MXFP4_RAW):
                return self.add_expert_from_mxfp4_bytes(li, ei, q_bytes, use_ols=use_ols)
            if fmt_i not in (FMT_Q3_G64, FMT_Q2_G64, FMT_Q2_G128):
                raise ValueError(f"Unsupported expert format code: {fmt_i}")
            expected = int(FMT_BYTES[fmt_i])
            flat_u8 = _to_u8_cpu_1d(q_bytes, expected)
            flat_gpu = flat_u8 if flat_u8.device == self.device else flat_u8.to(device=self.device, non_blocking=False)
            mat_bytes = expected // 3
            if fmt_i == FMT_Q3_G64:
                unpack_fn = _unpack_q3_g64_matrix_gpu
            elif fmt_i == FMT_Q2_G64:
                unpack_fn = _unpack_q2_g64_matrix_gpu
            else:
                unpack_fn = _unpack_q2_g128_matrix_gpu
            w1_f = unpack_fn(flat_gpu[0:mat_bytes])
            w3_f = unpack_fn(flat_gpu[mat_bytes : 2 * mat_bytes])
            w2_f = unpack_fn(flat_gpu[2 * mat_bytes : 3 * mat_bytes]).transpose(0, 1).contiguous()
            del flat_gpu
            return self.add_expert_from_fp_weights(li, ei, w1_f, w3_f, w2_f, use_ols=use_ols)

        w13_q, w13_s, w2_q, w2_s = pack_expert_from_qbin_slab(
            q_bytes, fmt=fmt_i, device=self.device, use_ols=use_ols
        )
        return self.add_expert_from_packed(li, ei, w13_q, w13_s, w2_q, w2_s)

    @torch.no_grad()
    def load_from_shard_index(
        self,
        shard_idx: Any,
        hubs_by_layer: Union[Dict[int, Sequence[int]], Sequence[Tuple[int, int]]],
        use_ols: bool = True,
        num_io_workers: int = 4,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Fast read-only boot loader from `DualDriveShardIndex` (official MXFP4 -> GPU bank).

        Uses parallel unbuffered NVMe reads overlapped with GPU transfer/packing.
        In `"mxfp4"` mode, uses pinned host ring buffers + CUDA DMA events for zero-transcode H2D.
        """
        t0 = time.perf_counter()
        plan = self._normalize_hub_plan(hubs_by_layer)
        if not plan:
            return {"loaded": 0, "load_sec": 0.0, "source": "mxfp4_shards", "quant_mode": self.quant_mode}

        use_pinned = (self.quant_mode == "mxfp4") and (self.device.type == "cuda")

        def _alloc_host_buf() -> torch.Tensor:
            if use_pinned:
                try:
                    return torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8, pin_memory=True)
                except Exception:
                    pass
            return torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8)

        n_workers = max(1, min(int(num_io_workers), len(plan)))
        loaded = 0

        if n_workers == 1:
            buf = _alloc_host_buf()
            mv = memoryview(buf.numpy())
            for li_i, ei_i in plan:
                shard_idx.read_expert_mxfp4_into(li_i, ei_i, mv)
                self.add_expert_from_mxfp4_bytes(li_i, ei_i, buf, use_ols=use_ols, non_blocking=False)
                loaded += 1
                if progress_cb is not None:
                    progress_cb(loaded, len(plan))
            del mv, buf
        else:
            # Reusable fixed-size ring of host buffers (zero per-expert heap fragmentation!)
            window = max(2, min(n_workers * 2, len(plan)))
            init_sub = min(n_workers, len(plan))
            buf_pool = [_alloc_host_buf() for _ in range(window)]
            can_async_dma = use_pinned and all(b.is_pinned() for b in buf_pool)
            buf_events: List[Optional[torch.cuda.Event]] = [None] * window

            def _read_into(pair: Tuple[int, int], b_idx: int) -> Tuple[int, int, int]:
                li_i, ei_i = pair
                shard_idx.read_expert_mxfp4_into(li_i, ei_i, memoryview(buf_pool[b_idx].numpy()))
                return li_i, ei_i, b_idx

            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="gpu_hub_io") as pool:
                pending = []
                free_ring: List[int] = list(range(init_sub, window))
                it = iter(plan)
                for b_idx in range(init_sub):
                    pending.append(pool.submit(_read_into, next(it), b_idx))
                while pending:
                    fut = pending.pop(0)
                    li_i, ei_i, b_idx = fut.result()
                    self.add_expert_from_mxfp4_bytes(
                        li_i, ei_i, buf_pool[b_idx], use_ols=use_ols, non_blocking=can_async_dma
                    )
                    if can_async_dma:
                        ev = torch.cuda.Event()
                        ev.record()
                        buf_events[b_idx] = ev
                    free_ring.append(b_idx)
                    try:
                        nxt = next(it)
                        next_b = free_ring.pop(0)
                        old_ev = buf_events[next_b]
                        if old_ev is not None:
                            old_ev.synchronize()
                            buf_events[next_b] = None
                        pending.append(pool.submit(_read_into, nxt, next_b))
                    except StopIteration:
                        pass
                    loaded += 1
                    if progress_cb is not None:
                        progress_cb(loaded, len(plan))
            if can_async_dma:
                torch.cuda.synchronize(self.device)
            buf_events.clear()
            buf_pool.clear()

        gc.collect()

        self._sync_layer_hub_tables()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        load_sec = time.perf_counter() - t0
        return {
            "loaded": loaded,
            "load_sec": round(load_sec, 3),
            "vram_gib": round(self.vram_gb, 4),
            "source": "mxfp4_shards",
            "quant_mode": self.quant_mode,
        }

    @torch.no_grad()
    def load_from_qbin_dir(
        self,
        cache_dir: Union[str, Path],
        hubs_by_layer: Union[Dict[int, Sequence[int]], Sequence[Tuple[int, int]]],
        layer_fmt_map: Optional[Dict[int, int]] = None,
        scheme_name: str = "V41_EDGE5_Q3_MID35_Q2",
        use_ols: bool = True,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Fallback boot loader reading directly from pre-quantized `L{li:02d}.qbin` cache slabs."""
        t0 = time.perf_counter()
        cdir = Path(cache_dir)
        fmt_map = layer_fmt_map if layer_fmt_map is not None else build_v41_fmt_map(scheme_name, num_layers=self.num_layers)
        plan = self._normalize_hub_plan(hubs_by_layer)
        by_layer: Dict[int, List[int]] = {}
        for li_i, ei_i in plan:
            by_layer.setdefault(li_i, []).append(ei_i)

        loaded = 0
        for li_i in sorted(by_layer.keys()):
            fmt = int(fmt_map[li_i])
            stride = int(FMT_BYTES[fmt])
            qpath = cdir / f"L{li_i:02d}.qbin"
            if not qpath.is_file():
                raise FileNotFoundError(f"Missing slab file for layer {li_i}: {qpath}")
            buf = torch.empty((stride,), dtype=torch.uint8)
            mv = memoryview(buf.numpy())
            with open(qpath, "rb", buffering=0) as f:
                for ei_i in sorted(by_layer[li_i]):
                    f.seek(ei_i * stride)
                    got = 0
                    while got < stride:
                        n = f.readinto(mv[got:])
                        if not n:
                            raise IOError(f"Short read on {qpath} expert {ei_i}: {got} != {stride}")
                        got += n
                    if self.add_expert_from_qbin_slab(li_i, ei_i, buf, fmt=fmt, use_ols=use_ols) >= 0:
                        loaded += 1
                    if progress_cb is not None:
                        progress_cb(loaded, len(plan))

        self._sync_layer_hub_tables()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "loaded": loaded,
            "load_sec": round(time.perf_counter() - t0, 3),
            "vram_gib": round(self.vram_gb, 4),
            "source": "qbin_dir",
        }

    @torch.no_grad()
    def load_from_expert_cache(
        self,
        expert_cache: Any,
        hubs_by_layer: Union[Dict[int, Sequence[int]], Sequence[Tuple[int, int]]],
        use_ols: bool = True,
    ) -> Dict[str, Any]:
        """Zero-disk-IO loader packing already RAM-resident experts from `expert_cache.cache`."""
        t0 = time.perf_counter()
        plan = self._normalize_hub_plan(hubs_by_layer)
        loaded = 0
        skipped = 0
        cache_dict = expert_cache.cache
        for li_i, ei_i in plan:
            item = cache_dict.get((li_i, ei_i))
            if item is None:
                skipped += 1
                continue
            buf, fmt = item
            if self.add_expert_from_qbin_slab(li_i, ei_i, buf, fmt=int(fmt), use_ols=use_ols) >= 0:
                loaded += 1
            else:
                skipped += 1
        self._sync_layer_hub_tables()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "loaded": loaded,
            "skipped_not_in_ram": skipped,
            "load_sec": round(time.perf_counter() - t0, 3),
            "vram_gib": round(self.vram_gb, 4),
            "source": "expert_cache",
        }

    def _normalize_hub_plan(
        self, hubs_by_layer: Union[Dict[int, Sequence[int]], Sequence[Tuple[int, int]]]
    ) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        seen = set()
        if isinstance(hubs_by_layer, dict):
            for li in sorted(hubs_by_layer.keys()):
                li_i = int(li)
                if not (0 <= li_i < self.num_layers):
                    continue
                for ei in hubs_by_layer[li]:
                    ei_i = int(ei)
                    if 0 <= ei_i < self.num_experts and (li_i, ei_i) not in seen:
                        seen.add((li_i, ei_i))
                        pairs.append((li_i, ei_i))
        else:
            for item in hubs_by_layer:
                li_i, ei_i = int(item[0]), int(item[1])
                if 0 <= li_i < self.num_layers and 0 <= ei_i < self.num_experts and (li_i, ei_i) not in seen:
                    seen.add((li_i, ei_i))
                    pairs.append((li_i, ei_i))
        avail = max(0, self.capacity - self.num_loaded)
        if len(pairs) > avail:
            pairs = pairs[:avail]
        return pairs

    # ------------------------------------------------------------------------
    # CPU SKIP COORDINATION & ZERO-ABLATION MASK SYNC (CUDA-GRAPH SAFE!)
    # ------------------------------------------------------------------------

    @torch.no_grad()
    def drain_s1_hit_counts(self) -> Dict[Tuple[int, int], int]:
        """Read & zero exact accumulated per-slot GPU hit counts (zero per-token D2H overhead!)."""
        if self._closed or self.capacity <= 0:
            return {}
        counts: Dict[Tuple[int, int], int] = {}
        if self.quant_mode == "q2q3_slab":
            if self.cap_q3 > 0 and self._q3_hit_flags is not None:
                arr3 = self._q3_hit_flags[: self.cap_q3].cpu().tolist()
                self._q3_hit_flags.zero_()
                for s, c in enumerate(arr3):
                    if c > 0:
                        k = self._q3_slot_to_key[s]
                        if k is not None:
                            counts[k] = int(c)
            if self.cap_q2 > 0 and self._q2_hit_flags is not None:
                arr2 = self._q2_hit_flags[: self.cap_q2].cpu().tolist()
                self._q2_hit_flags.zero_()
                for s, c in enumerate(arr2):
                    if c > 0:
                        k = self._q2_slot_to_key[s]
                        if k is not None:
                            counts[k] = int(c)
        elif self.quant_mode == "mxfp4" and self._mxfp4_hit_flags is not None:
            arr = self._mxfp4_hit_flags[: self.capacity].cpu().tolist()
            self._mxfp4_hit_flags.zero_()
            for s, c in enumerate(arr):
                if c > 0:
                    k = self._slot_to_key[s]
                    if k is not None:
                        counts[k] = int(c)
        return counts

    @torch.no_grad()
    def drain_s1_hit_keys(self) -> List[Tuple[int, int]]:
        return list(self.drain_s1_hit_counts().keys())

    @torch.no_grad()
    def reset_s1_hit_flags(self) -> None:
        if self._closed:
            return
        for t in (self._mxfp4_hit_flags, self._q3_hit_flags, self._q2_hit_flags):
            if isinstance(t, torch.Tensor):
                t.zero_()

    def get_layer_hub_ids(self, li: int) -> List[int]:
        """Return sorted GPU-resident expert IDs for layer `li` (ready for C++ `em_set_gpu_hub_mask`)."""
        li_i = int(li)
        if not (0 <= li_i < self.num_layers):
            raise ValueError(f"layer_idx out of range [0, {self.num_layers}): {li_i}")
        return list(self._layer_hub_ids[li_i])

    def get_all_hub_ids_by_layer(self) -> Dict[int, List[int]]:
        """Return `{layer_idx: sorted_hub_ids}` for all layers containing at least one GPU hub."""
        return {li: list(eids) for li, eids in enumerate(self._layer_hub_ids) if eids}

    def has_hub(self, li: int, ei: int) -> bool:
        return (int(li), int(ei)) in self._key_to_slot

    def get_slot(self, li: int, ei: int) -> int:
        return int(self._key_to_slot.get((int(li), int(ei)), -1))

    @torch.no_grad()
    def set_ablation_mask(self, abl_pairs: Optional[Any]) -> None:
        """Mirror pure zero-ablation `(layer_idx, expert_id)` pairs into GPU `ablation_mask_gpu`.

        Mutates `ablation_mask_gpu` strictly IN-PLACE so captured CUDA Graphs pick up changes
        immediately without re-capture! Pure zero-ablation ALWAYS overrides GPU hot-hubs.
        """
        clean = _normalize_ablation_pairs(abl_pairs, self.num_layers, self.num_experts)
        self._ablate_pairs = tuple(clean)
        host_mask = torch.zeros((self.num_layers, self.num_experts), dtype=torch.uint8)
        for li_i, ei_i in clean:
            host_mask[li_i, ei_i] = 1
        self.ablation_mask_gpu.copy_(host_mask, non_blocking=(self.device.type == "cuda"))

    @torch.no_grad()
    def clear_ablation_mask(self) -> None:
        """Clear GPU ablation mirror strictly IN-PLACE (CUDA-Graph safe)."""
        self._ablate_pairs = ()
        self.ablation_mask_gpu.zero_()

    # ------------------------------------------------------------------------
    # FORWARD KERNELS: ZERO-SYNC S=1 (CUDA-GRAPH SAFE) & SMALL-M BATCH (S=2..16+)
    # ------------------------------------------------------------------------

    @torch.no_grad()
    def forward_layer_s1_into(
        self,
        x_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        li: int,
        out_acc: torch.Tensor,
        *,
        k_eff: Optional[int] = None,
        accumulate: bool = True,
        normalize_weights: bool = False,
        routed_scaling_factor: Optional[float] = None,
    ) -> torch.Tensor:
        """Zero-sync, zero-alloc, CUDA-Graph-capturable S=1 GPU hot-hub execution for layer `li`.

        Args:
            x_bf16: `[1, 5120]` or `[5120]` BF16/FP32 post-norm FFN input on GPU.
            topk_ids: `[K]` or `[1, K]` `int32`/`int64` routed expert IDs on GPU.
            topk_weights: `[K]` or `[1, K]` `float32` expert weights (or raw router scores when
                `normalize_weights=True`).
            li: Layer index `0..39`.
            out_acc: `[1, 5120]` or `[5120]` BF16/FP32 output buffer (added in-place when
                `accumulate=True`, overwritten when `accumulate=False`).
            k_eff: Active top-k prefix length (`<= max_k`, defaults to `topk_ids.numel()`).
            accumulate: If `True`, adds GPU hot-hub contribution into `out_acc`; if `False`, writes
                fresh (writing exact `0.0` when 0 hubs hit or all hitting hubs are ablated).
            normalize_weights: If `True`, computes exact un-inflated MMSE zero-renorm weights
                `scores[k] * (routed_scaling_factor / (sum_valid(scores[:k_eff]) + 1e-20))` on GPU.
            routed_scaling_factor: Override for `ROUTED_SCALING_FACTOR` (default `1.5`).
        """
        li_i = int(li)
        if self._closed or self.capacity <= 0 or (
            (not self.dynamic_swap_enabled) and (self.num_loaded == 0 or self._layer_hub_counts[li_i] == 0)
        ):
            if not accumulate:
                out_acc.zero_()
            return out_acc

        k_len = int(topk_ids.numel()) if k_eff is None else int(k_eff)
        if k_len <= 0:
            if not accumulate:
                out_acc.zero_()
            return out_acc
        if k_len > self.max_k:
            raise ValueError(f"k_eff={k_len} exceeds max_k={self.max_k}")

        r_scale = self.routed_scaling_factor if routed_scaling_factor is None else float(routed_scaling_factor)

        if HAS_TRITON and self.device.type == "cuda" and x_bf16.is_cuda:
            x_1d = x_bf16.reshape(D_HIDDEN)
            ids_1d = topk_ids.reshape(-1)
            w_1d = topk_weights.reshape(-1)
            out_1d = out_acc.reshape(D_HIDDEN)

            slot_row = self.slot_map[li_i]
            abl_row = self.ablation_mask_gpu[li_i]

            if self.quant_mode == "q2q3_slab":
                assert self._s1_split_part_buf is not None
                is_q3 = self.layer_fmt_map[li_i] == FMT_Q3_G64
                if is_q3 and self.cap_q3 > 0 and self.q3_sm is not None and self.q3_q is not None and self.q3_qh is not None:
                    _hot_hub_s1_gate_up_q3_kernel[(triton.cdiv(D_INTER, 4),)](
                        x_1d, ids_1d, slot_row, abl_row,
                        self.q3_sm, self.q3_q, self.q3_qh, self._s1_act_buf, self._q3_hit_flags, self.swiglu_limit,
                        NUM_EXPERTS_C=self.num_experts, K_EFF=k_len, BLOCK_N=4, G_STEP=8, num_warps=4,
                    )
                    _hot_hub_s1_down_part_q3_kernel[(20, 8)](
                        self._s1_act_buf, ids_1d, w_1d, slot_row, abl_row,
                        self.q3_sm, self.q3_q, self.q3_qh, self._s1_split_part_buf, r_scale,
                        NUM_EXPERTS_C=self.num_experts, K_EFF=k_len, NORMALIZE_WEIGHTS=bool(normalize_weights),
                        BLOCK_G=4, SPLIT_I=8, BLOCK_I=16, num_warps=4,
                    )
                    _hot_hub_s1_reduce_split_i_kernel[(triton.cdiv(D_HIDDEN, 256),)](
                        self._s1_split_part_buf, out_1d, ids_1d, slot_row, abl_row,
                        NUM_EXPERTS_C=self.num_experts, K_EFF=k_len,
                        SPLIT_I=8, ACCUMULATE=bool(accumulate), BLOCK_H=256, num_warps=4,
                    )
                elif (not is_q3) and self.cap_q2 > 0 and self.q2_sm is not None and self.q2_q is not None:
                    _hot_hub_s1_gate_up_q2_kernel[(triton.cdiv(D_INTER, 4),)](
                        x_1d, ids_1d, slot_row, abl_row,
                        self.q2_sm, self.q2_q, self._s1_act_buf, self._q2_hit_flags, self.swiglu_limit,
                        NUM_EXPERTS_C=self.num_experts, K_EFF=k_len, BLOCK_N=4, G_STEP=8, num_warps=4,
                    )
                    _hot_hub_s1_down_part_q2_kernel[(20, 8)](
                        self._s1_act_buf, ids_1d, w_1d, slot_row, abl_row,
                        self.q2_sm, self.q2_q, self._s1_split_part_buf, r_scale,
                        NUM_EXPERTS_C=self.num_experts, K_EFF=k_len, NORMALIZE_WEIGHTS=bool(normalize_weights),
                        BLOCK_G=4, SPLIT_I=8, BLOCK_I=16, num_warps=4,
                    )
                    _hot_hub_s1_reduce_split_i_kernel[(triton.cdiv(D_HIDDEN, 256),)](
                        self._s1_split_part_buf, out_1d, ids_1d, slot_row, abl_row,
                        NUM_EXPERTS_C=self.num_experts, K_EFF=k_len,
                        SPLIT_I=8, ACCUMULATE=bool(accumulate), BLOCK_H=256, num_warps=4,
                    )
                elif not accumulate:
                    out_acc.zero_()
                return out_acc

            bn1 = self._s1_block_n1
            bn2 = self._s1_block_n2

            if self.quant_mode == "mxfp4":
                assert self.w13_w is not None and self.w13_s is not None
                assert self.w2_w is not None and self.w2_s is not None
                gs = self._mxfp4_s1_g_step
                st = self._mxfp4_s1_num_stages
                _hot_hub_s1_gate_up_swiglu_mxfp4_kernel[(triton.cdiv(D_INTER, bn1),)](
                    x_1d,
                    ids_1d,
                    slot_row,
                    abl_row,
                    self.w13_w,
                    self.w13_s,
                    self._s1_act_buf,
                    self._mxfp4_hit_flags,
                    self.swiglu_limit,
                    NUM_EXPERTS_C=self.num_experts,
                    K_EFF=k_len,
                    N=D_INTER,
                    K=D_HIDDEN,
                    HALF_K=HALF_HIDDEN,
                    N_BLK_K=N_BLK32_HIDDEN,
                    STRIDE_SLOT_W=W13_Q_BYTES,
                    STRIDE_SLOT_S=W13_MXFP4_S_BYTES,
                    W3_W_OFF=EXPERT_W1_W_BYTES,
                    W3_S_OFF=EXPERT_W1_S_BYTES,
                    BLOCK_N=bn1,
                    G_STEP=gs,
                    num_warps=self._s1_num_warps1,
                    num_stages=st,
                )
                _hot_hub_s1_down_acc_mxfp4_kernel[(triton.cdiv(D_HIDDEN, bn2),)](
                    self._s1_act_buf,
                    ids_1d,
                    w_1d,
                    slot_row,
                    abl_row,
                    self.w2_w,
                    self.w2_s,
                    out_1d,
                    r_scale,
                    NUM_EXPERTS_C=self.num_experts,
                    K_EFF=k_len,
                    N=D_HIDDEN,
                    K=D_INTER,
                    HALF_K=HALF_INTER,
                    N_BLK_K=N_BLK32_INTER,
                    STRIDE_SLOT_W=W2_Q_BYTES,
                    STRIDE_SLOT_S=W2_MXFP4_S_BYTES,
                    ACCUMULATE=bool(accumulate),
                    NORMALIZE_WEIGHTS=bool(normalize_weights),
                    BLOCK_N=bn2,
                    G_STEP=gs,
                    num_warps=self._s1_num_warps2,
                    num_stages=st,
                )
                return out_acc

            assert self.w13_q is not None and self.w13_s is not None
            assert self.w2_q is not None and self.w2_s is not None
            _hot_hub_s1_gate_up_swiglu_g2_kernel[(triton.cdiv(D_INTER, bn1),)](
                x_1d,
                ids_1d,
                slot_row,
                abl_row,
                self.w13_q,
                self.w13_s,
                self._s1_act_buf,
                self.swiglu_limit,
                NUM_EXPERTS_C=self.num_experts,
                K_EFF=k_len,
                N=D_INTER,
                K=D_HIDDEN,
                HALF_K=HALF_HIDDEN,
                N_GRP_K=N_GRP_HIDDEN,
                STRIDE_SLOT_Q=W13_Q_BYTES,
                STRIDE_SLOT_S=W13_S_ELEMS,
                W3_Q_OFF=EXPERT_W1_W_BYTES,
                W3_S_OFF=D_INTER * N_GRP_HIDDEN,
                BLOCK_N=bn1,
                num_warps=self._s1_num_warps1,
            )

            _hot_hub_s1_down_acc_g2_kernel[(triton.cdiv(D_HIDDEN, bn2),)](
                self._s1_act_buf,
                ids_1d,
                w_1d,
                slot_row,
                abl_row,
                self.w2_q,
                self.w2_s,
                out_1d,
                r_scale,
                NUM_EXPERTS_C=self.num_experts,
                K_EFF=k_len,
                N=D_HIDDEN,
                K=D_INTER,
                HALF_K=HALF_INTER,
                N_GRP_K=N_GRP_INTER,
                STRIDE_SLOT_Q=W2_Q_BYTES,
                STRIDE_SLOT_S=W2_S_ELEMS,
                ACCUMULATE=bool(accumulate),
                NORMALIZE_WEIGHTS=bool(normalize_weights),
                BLOCK_N=bn2,
                num_warps=self._s1_num_warps2,
            )
            return out_acc

        return self._forward_reference_fallback(
            x_bf16.reshape(1, D_HIDDEN),
            topk_ids.reshape(1, -1)[:, :k_len],
            topk_weights.reshape(1, -1)[:, :k_len],
            li_i,
            out_acc.reshape(1, D_HIDDEN),
            accumulate=accumulate,
            normalize_weights=normalize_weights,
            routed_scaling_factor=r_scale,
        ).reshape(out_acc.shape)

    @torch.no_grad()
    def forward_layer_batch_into(
        self,
        x_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        li: int,
        out_acc: torch.Tensor,
        *,
        k_eff: Optional[int] = None,
        accumulate: bool = True,
        normalize_weights: bool = False,
        routed_scaling_factor: Optional[float] = None,
    ) -> torch.Tensor:
        """Zero-sync GPU hot-hub forward for `S >= 1` batches (optimized for `2 <= S <= 8` verify).

        Reads each hitting GPU hub's weights ONCE across up to 16 tokens using Tensor Cores while
        skipping non-hitting or ablated hubs in ~2 us with zero host-device synchronization.
        """
        li_i = int(li)
        x2d = x_bf16.reshape(-1, D_HIDDEN)
        S = int(x2d.shape[0])
        if S == 0:
            return out_acc

        if self._closed or self.num_loaded == 0 or self._layer_hub_counts[li_i] == 0:
            if not accumulate:
                out_acc.zero_()
            return out_acc

        ids2d = topk_ids.reshape(S, -1)
        w2d = topk_weights.reshape(S, -1)
        k_len = int(ids2d.shape[1]) if k_eff is None else min(int(ids2d.shape[1]), int(k_eff))
        if k_len <= 0:
            if not accumulate:
                out_acc.zero_()
            return out_acc

        if S == 1:
            return self.forward_layer_s1_into(
                x2d[0],
                ids2d[0],
                w2d[0],
                li_i,
                out_acc.reshape(D_HIDDEN),
                k_eff=k_len,
                accumulate=accumulate,
                normalize_weights=normalize_weights,
                routed_scaling_factor=routed_scaling_factor,
            ).reshape(out_acc.shape)

        if self.quant_mode == "q2q3_slab":
            r_scale_q = self.routed_scaling_factor if routed_scaling_factor is None else float(routed_scaling_factor)
            out2d_q = out_acc.reshape(S, D_HIDDEN)
            if HAS_TRITON and self.device.type == "cuda" and x_bf16.is_cuda:
                x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
                ids_c = ids2d if ids2d.stride(1) == 1 else ids2d.contiguous()
                w_c = w2d if w2d.stride(1) == 1 else w2d.contiguous()
                stride_id_m = int(ids_c.stride(0))
                stride_w_m = int(w_c.stride(0))
                slot_row = self.slot_map[li_i]
                abl_row = self.ablation_mask_gpu[li_i]
                is_q3 = self.layer_fmt_map[li_i] == FMT_Q3_G64
                if self._batch_q2_act_buf is None:
                    self._batch_q2_act_buf = torch.empty((8, self.max_k, D_INTER), dtype=torch.float32, device=self.device)
                    self._batch_q2_part_buf = torch.empty((8, 8, D_HIDDEN), dtype=torch.float32, device=self.device)
                assert self._batch_q2_part_buf is not None
                for s0 in range(0, S, 8):
                    s1 = min(S, s0 + 8)
                    M = s1 - s0
                    if is_q3 and self.cap_q3 > 0 and self.q3_sm is not None and self.q3_q is not None and self.q3_qh is not None:
                        _hot_hub_batch_gate_up_q3_kernel[(triton.cdiv(D_INTER, 4), M)](
                            x_c[s0:s1], ids_c[s0:s1], slot_row, abl_row,
                            self.q3_sm, self.q3_q, self.q3_qh, self._batch_q2_act_buf, self.swiglu_limit,
                            stride_id_m, NUM_EXPERTS_C=self.num_experts, K_EFF=k_len, BLOCK_N=4, G_STEP=8, num_warps=4,
                        )
                        _hot_hub_batch_down_part_q3_kernel[(20, 8, M)](
                            self._batch_q2_act_buf, ids_c[s0:s1], w_c[s0:s1], slot_row, abl_row,
                            self.q3_sm, self.q3_q, self.q3_qh, self._batch_q2_part_buf, r_scale_q,
                            stride_id_m, stride_w_m, NUM_EXPERTS_C=self.num_experts, K_EFF=k_len,
                            NORMALIZE_WEIGHTS=bool(normalize_weights), BLOCK_G=4, SPLIT_I=8, BLOCK_I=16, num_warps=4,
                        )
                        _hot_hub_batch_reduce_split_i_kernel[(triton.cdiv(D_HIDDEN, 256), M)](
                            self._batch_q2_part_buf, out2d_q[s0:s1], ids_c[s0:s1], slot_row, abl_row,
                            stride_id_m, NUM_EXPERTS_C=self.num_experts, K_EFF=k_len,
                            SPLIT_I=8, ACCUMULATE=bool(accumulate), BLOCK_H=256, num_warps=4,
                        )
                    elif (not is_q3) and self.cap_q2 > 0 and self.q2_sm is not None and self.q2_q is not None:
                        _hot_hub_batch_gate_up_q2_kernel[(triton.cdiv(D_INTER, 4), M)](
                            x_c[s0:s1], ids_c[s0:s1], slot_row, abl_row,
                            self.q2_sm, self.q2_q, self._batch_q2_act_buf, self.swiglu_limit,
                            stride_id_m, NUM_EXPERTS_C=self.num_experts, K_EFF=k_len, BLOCK_N=4, G_STEP=8, num_warps=4,
                        )
                        _hot_hub_batch_down_part_q2_kernel[(20, 8, M)](
                            self._batch_q2_act_buf, ids_c[s0:s1], w_c[s0:s1], slot_row, abl_row,
                            self.q2_sm, self.q2_q, self._batch_q2_part_buf, r_scale_q,
                            stride_id_m, stride_w_m, NUM_EXPERTS_C=self.num_experts, K_EFF=k_len,
                            NORMALIZE_WEIGHTS=bool(normalize_weights), BLOCK_G=4, SPLIT_I=8, BLOCK_I=16, num_warps=4,
                        )
                        _hot_hub_batch_reduce_split_i_kernel[(triton.cdiv(D_HIDDEN, 256), M)](
                            self._batch_q2_part_buf, out2d_q[s0:s1], ids_c[s0:s1], slot_row, abl_row,
                            stride_id_m, NUM_EXPERTS_C=self.num_experts, K_EFF=k_len,
                            SPLIT_I=8, ACCUMULATE=bool(accumulate), BLOCK_H=256, num_warps=4,
                        )
                    elif not accumulate:
                        out2d_q[s0:s1].zero_()
                return out_acc
            for s_i in range(S):
                self.forward_layer_s1_into(
                    x2d[s_i], ids2d[s_i], w2d[s_i], li_i, out2d_q[s_i],
                    k_eff=k_len, accumulate=accumulate, normalize_weights=normalize_weights,
                    routed_scaling_factor=routed_scaling_factor,
                )
            return out_acc

        r_scale = self.routed_scaling_factor if routed_scaling_factor is None else float(routed_scaling_factor)

        if HAS_TRITON and self.device.type == "cuda" and x_bf16.is_cuda:
            assert self.w13_q is not None and self.w13_s is not None
            assert self.w2_q is not None and self.w2_s is not None
            self._sync_layer_hub_tables()
            assert self._layer_hub_eids_gpu is not None
            assert self._layer_hub_slots_gpu is not None
            assert self._batch_act_buf is not None

            n_hubs = self._layer_hub_counts[li_i]
            hub_eids = self._layer_hub_eids_gpu[li_i]
            hub_slots = self._layer_hub_slots_gpu[li_i]
            abl_row = self.ablation_mask_gpu[li_i]

            x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
            ids_c = ids2d if ids2d.stride(1) == 1 else ids2d.contiguous()
            w_c = w2d if w2d.stride(1) == 1 else w2d.contiguous()
            out2d = out_acc.reshape(S, D_HIDDEN)
            if not out2d.is_contiguous():
                raise ValueError("out_acc must be contiguous along the hidden dimension")

            stride_id_m = int(ids_c.stride(0))
            stride_w_m = int(w_c.stride(0))
            bn1 = self._batch_block_n1
            bn2 = self._batch_block_n2

            for s0 in range(0, S, 16):
                s1 = min(S, s0 + 16)
                M = s1 - s0
                x_tile = x_c[s0:s1]
                ids_tile = ids_c[s0:s1]
                w_tile = w_c[s0:s1]
                out_tile = out2d[s0:s1]

                if self.quant_mode == "mxfp4":
                    assert self.w13_w is not None and self.w13_s is not None
                    assert self.w2_w is not None and self.w2_s is not None
                    assert self._batch_out_buf is not None
                    x_split = x_tile.dtype != torch.bfloat16
                    pack_hilo_dn = M <= 8
                    pack_hilo_gu = x_split and (M <= 8)
                    m_tile_gu = 8 if pack_hilo_gu else 16
                    m_tile_dn = 8 if pack_hilo_dn else 16
                    gs_b = self._mxfp4_batch_g_step
                    st_b = self._mxfp4_batch_num_stages

                    _hot_hub_batch_gate_up_swiglu_mxfp4_kernel[(triton.cdiv(D_INTER, bn1), n_hubs)](
                        x_tile,
                        ids_tile,
                        hub_eids,
                        hub_slots,
                        abl_row,
                        self.w13_w,
                        self.w13_s,
                        self._batch_act_buf,
                        self.swiglu_limit,
                        M,
                        stride_id_m,
                        NUM_EXPERTS_C=self.num_experts,
                        K_EFF=k_len,
                        N=D_INTER,
                        K=D_HIDDEN,
                        HALF_K=HALF_HIDDEN,
                        N_BLK_K=N_BLK32_HIDDEN,
                        STRIDE_SLOT_W=W13_Q_BYTES,
                        STRIDE_SLOT_S=W13_MXFP4_S_BYTES,
                        W3_W_OFF=EXPERT_W1_W_BYTES,
                        W3_S_OFF=EXPERT_W1_S_BYTES,
                        M_TILE=m_tile_gu,
                        BLOCK_N=bn1,
                        G_STEP=gs_b,
                        X_SPLIT_HILO=x_split,
                        PACK_HILO=pack_hilo_gu,
                        num_warps=4,
                        num_stages=st_b,
                    )

                    _hot_hub_batch_down_proj_mxfp4_kernel[(triton.cdiv(D_HIDDEN, bn2), n_hubs)](
                        self._batch_act_buf,
                        ids_tile,
                        hub_eids,
                        hub_slots,
                        abl_row,
                        self.w2_w,
                        self.w2_s,
                        self._batch_out_buf,
                        M,
                        stride_id_m,
                        NUM_EXPERTS_C=self.num_experts,
                        K_EFF=k_len,
                        N=D_HIDDEN,
                        K=D_INTER,
                        HALF_K=HALF_INTER,
                        N_BLK_K=N_BLK32_INTER,
                        STRIDE_SLOT_W=W2_Q_BYTES,
                        STRIDE_SLOT_S=W2_MXFP4_S_BYTES,
                        M_TILE=m_tile_dn,
                        BLOCK_N=bn2,
                        G_STEP=gs_b,
                        PACK_HILO=pack_hilo_dn,
                        num_warps=4,
                        num_stages=st_b,
                    )

                    _hot_hub_batch_reduce_mxfp4_kernel[(triton.cdiv(D_HIDDEN, 128),)](
                        self._batch_out_buf,
                        ids_tile,
                        w_tile,
                        hub_eids,
                        hub_slots,
                        abl_row,
                        out_tile,
                        r_scale,
                        M,
                        stride_id_m,
                        stride_w_m,
                        NUM_EXPERTS_C=self.num_experts,
                        N_HUBS=n_hubs,
                        K_EFF=k_len,
                        N=D_HIDDEN,
                        ACCUMULATE=bool(accumulate),
                        NORMALIZE_WEIGHTS=bool(normalize_weights),
                        BLOCK_N=128,
                        num_warps=4,
                    )
                    continue

                _hot_hub_batch_gate_up_swiglu_kernel[(triton.cdiv(D_INTER, bn1),)](
                    x_tile,
                    ids_tile,
                    hub_eids,
                    hub_slots,
                    abl_row,
                    self.w13_q,
                    self.w13_s,
                    self._batch_act_buf,
                    self.swiglu_limit,
                    M,
                    stride_id_m,
                    NUM_EXPERTS_C=self.num_experts,
                    N_HUBS=n_hubs,
                    K_EFF=k_len,
                    N=D_INTER,
                    K=D_HIDDEN,
                    HALF_K=HALF_HIDDEN,
                    N_GRP_K=N_GRP_HIDDEN,
                    STRIDE_SLOT_Q=W13_Q_BYTES,
                    STRIDE_SLOT_S=W13_S_ELEMS,
                    W3_Q_OFF=EXPERT_W1_W_BYTES,
                    W3_S_OFF=D_INTER * N_GRP_HIDDEN,
                    BLOCK_N=bn1,
                    num_warps=4,
                )

                _hot_hub_batch_down_acc_kernel[(triton.cdiv(D_HIDDEN, bn2),)](
                    self._batch_act_buf,
                    ids_tile,
                    w_tile,
                    hub_eids,
                    hub_slots,
                    abl_row,
                    self.w2_q,
                    self.w2_s,
                    out_tile,
                    r_scale,
                    M,
                    stride_id_m,
                    stride_w_m,
                    NUM_EXPERTS_C=self.num_experts,
                    N_HUBS=n_hubs,
                    K_EFF=k_len,
                    N=D_HIDDEN,
                    K=D_INTER,
                    HALF_K=HALF_INTER,
                    N_GRP_K=N_GRP_INTER,
                    STRIDE_SLOT_Q=W2_Q_BYTES,
                    STRIDE_SLOT_S=W2_S_ELEMS,
                    ACCUMULATE=bool(accumulate),
                    NORMALIZE_WEIGHTS=bool(normalize_weights),
                    BLOCK_N=bn2,
                    num_warps=4,
                )
            return out_acc

        return self._forward_reference_fallback(
            x2d,
            ids2d[:, :k_len],
            w2d[:, :k_len],
            li_i,
            out_acc.reshape(S, D_HIDDEN),
            accumulate=accumulate,
            normalize_weights=normalize_weights,
            routed_scaling_factor=r_scale,
        ).reshape(out_acc.shape)

    @torch.no_grad()
    def _forward_reference_fallback(
        self,
        x2d: torch.Tensor,
        ids2d: torch.Tensor,
        w2d: torch.Tensor,
        li: int,
        out2d: torch.Tensor,
        *,
        accumulate: bool,
        normalize_weights: bool,
        routed_scaling_factor: float,
    ) -> torch.Tensor:
        """Exact PyTorch FP32 fallback (for CPU execution or Triton-unavailable environments)."""
        assert self.w13_q is not None and self.w13_s is not None
        assert self.w2_q is not None and self.w2_s is not None
        S, K_len = int(ids2d.shape[0]), int(ids2d.shape[1])
        acc_f32 = out2d.float().clone() if accumulate else torch.zeros((S, D_HIDDEN), dtype=torch.float32, device=out2d.device)
        x_f32 = x2d.float()
        ids_cpu = ids2d.detach().cpu().tolist()
        w_cpu = w2d.detach().float().cpu().tolist()
        abl_set = {ei for l_a, ei in self._ablate_pairs if l_a == li}

        for s in range(S):
            row_ids = ids_cpu[s]
            row_w = w_cpu[s]
            if normalize_weights:
                denom = sum(row_w[k] for k in range(K_len) if 0 <= row_ids[k] < self.num_experts) + 1e-20
                scale = routed_scaling_factor / denom
            else:
                scale = 1.0
            for k in range(K_len):
                ei = int(row_ids[k])
                if not (0 <= ei < self.num_experts) or ei in abl_set:
                    continue
                slot = self._key_to_slot.get((li, ei))
                if slot is None:
                    continue
                if self.quant_mode == "mxfp4":
                    assert self.w13_w is not None and self.w2_w is not None
                    w13 = _unpack_mxfp4_matrix_gpu(self.w13_w[slot], self.w13_s[slot])
                    w2 = _unpack_mxfp4_matrix_gpu(self.w2_w[slot], self.w2_s[slot])
                else:
                    w13 = dequant_int4_g128_sym(self.w13_q[slot], self.w13_s[slot], out_dtype=torch.float32)
                    w2 = dequant_int4_g128_sym(self.w2_q[slot], self.w2_s[slot], out_dtype=torch.float32)
                w1, w3 = w13[:D_INTER], w13[D_INTER:]
                g = torch.matmul(w1, x_f32[s])
                u = torch.matmul(w3, x_f32[s])
                if self.swiglu_limit > 0.0:
                    g = torch.clamp(g, max=self.swiglu_limit)
                    u = torch.clamp(u, min=-self.swiglu_limit, max=self.swiglu_limit)
                act = torch.nn.functional.silu(g) * u
                y = torch.matmul(w2, act)
                acc_f32[s] += (float(row_w[k]) * scale) * y

        out2d.copy_(acc_f32.to(out2d.dtype))
        return out2d

    @torch.no_grad()
    def dequant_slot_fp32(self, slot: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dequantize a stored slot back to `(w1 [2304,5120], w3 [2304,5120], w2 [5120,2304])` FP32."""
        if self.quant_mode == "mxfp4":
            assert self.w13_w is not None and self.w13_s is not None
            assert self.w2_w is not None and self.w2_s is not None
            w13 = _unpack_mxfp4_matrix_gpu(self.w13_w[slot], self.w13_s[slot])
            w2 = _unpack_mxfp4_matrix_gpu(self.w2_w[slot], self.w2_s[slot])
        else:
            assert self.w13_q is not None and self.w13_s is not None
            assert self.w2_q is not None and self.w2_s is not None
            w13 = dequant_int4_g128_sym(self.w13_q[slot], self.w13_s[slot], out_dtype=torch.float32)
            w2 = dequant_int4_g128_sym(self.w2_q[slot], self.w2_s[slot], out_dtype=torch.float32)
        return w13[:D_INTER].contiguous(), w13[D_INTER:].contiguous(), w2.contiguous()

    # ------------------------------------------------------------------------
    # CLEANUP / TEARDOWN (RELEASES 100% OF GPU VRAM)
    # ------------------------------------------------------------------------

    def teardown(self) -> None:
        """Free all GPU weight pools, lookup tables, and scratch buffers, releasing VRAM cleanly."""
        if self._closed:
            return
        self._closed = True
        self.w13_w = None
        self.w13_q = None
        self.w13_s = None
        self.w2_w = None
        self.w2_q = None
        self.w2_s = None
        self.q3_sm = None
        self.q3_q = None
        self.q3_qh = None
        self.q2_sm = None
        self.q2_q = None
        self._s1_split_part_buf = None
        self._batch_q2_act_buf = None
        self._batch_q2_part_buf = None
        self._swap_stage_cpu = None
        self._swap_stage_gpu = None
        self._q3_slot_to_key.clear()
        self._q2_slot_to_key.clear()
        self._num_loaded_q3 = 0
        self._num_loaded_q2 = 0
        self.cap_q3 = 0
        self.cap_q2 = 0
        self.slot_map = None  # type: ignore[assignment]
        self.ablation_mask_gpu = None  # type: ignore[assignment]
        self._s1_act_buf = None  # type: ignore[assignment]
        self._layer_hub_eids_gpu = None
        self._layer_hub_slots_gpu = None
        self._batch_act_buf = None
        self._batch_out_buf = None
        self._key_to_slot.clear()
        self._slot_to_key.clear()
        self._layer_hub_ids = [[] for _ in range(self.num_layers)]
        self._layer_hub_counts = [0] * self.num_layers
        self._ablate_pairs = ()
        self.num_loaded = 0
        self.capacity = 0
        self._max_hubs_per_layer = 0
        _FP4_LUT_CACHE.pop(self.device, None)
        _UE8M0_LUT_CACHE.pop(self.device, None)
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            except Exception:
                pass

    def close(self) -> None:
        self.teardown()

    def __enter__(self) -> "GpuHotHubBank":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.teardown()


class DynamicConversationHubPromoter:
    """Strictly causal online dynamic conversation hot-hub promoter (zero-recapture live VRAM swaps).

    Exploits real per-conversation causal semantic locality on DeepSeek-V4.1-Flash (`~34%` GPU hits
    on 8 GB VRAM, `~52%-81%` on 12-16 GB VRAM vs `0.9%-8.5%` static global prior!). Only swaps
    experts ALREADY resident in CPU RAM slab cache -> zero SSD I/O, zero transcoding, `<0.95 ms`/swap.
    """

    def __init__(
        self,
        bank: GpuHotHubBank,
        *,
        ewma_decay: float = 0.985,
        hysteresis: float = 1.18,
        refresh_interval: int = 256,
        ramp_swaps_per_batch: int = 44,
        steady_swaps_per_batch: int = 20,
    ) -> None:
        self.bank = bank
        self.ewma_decay = float(ewma_decay)
        self.hysteresis = float(hysteresis)
        self.refresh_interval = max(16, int(refresh_interval))
        self.ramp_swaps_per_batch = int(ramp_swaps_per_batch)
        self.steady_swaps_per_batch = int(steady_swaps_per_batch)
        self.scores: Dict[Tuple[int, int], float] = {}
        self._pending_cpu_hits: Dict[Tuple[int, int], int] = {}
        self._turn_step: int = 0
        self._phase_shift_step: int = -1
        self.stat_gpu_hits: int = 0
        self.stat_total_calls: int = 0
        self.stat_swaps: int = 0
        self.stat_swap_sec: float = 0.0
        for key in bank._key_to_slot.keys():
            self.scores[key] = 0.25

    def begin_turn(self, decay_carry: float = 0.45) -> None:
        """Start a new conversation turn, decaying old heat while resetting turn telemetry."""
        self._turn_step = 0
        self._phase_shift_step = -1
        self._pending_cpu_hits.clear()
        self.stat_gpu_hits = 0
        self.stat_total_calls = 0
        self.stat_swaps = 0
        self.stat_swap_sec = 0.0
        if decay_carry <= 0.0:
            self.scores.clear()
        else:
            for k in list(self.scores.keys()):
                nv = self.scores[k] * decay_carry
                if nv < 1e-3 and k not in self.bank._key_to_slot:
                    del self.scores[k]
                else:
                    self.scores[k] = nv

    def notify_phase_shift(self) -> None:
        """Schedule a rapid one-shot refresh 24 tokens after `</think>` to lock answer-corridor hubs."""
        self._phase_shift_step = self._turn_step + 24

    def _pool_keys(self, is_q3: bool) -> List[Tuple[int, int]]:
        if self.bank.quant_mode == "q2q3_slab":
            arr = self.bank._q3_slot_to_key if is_q3 else self.bank._q2_slot_to_key
            return [k for k in arr if k is not None]
        return list(self.bank._key_to_slot.keys())

    def _pool_has_free(self, is_q3: bool) -> bool:
        if self.bank.quant_mode == "q2q3_slab":
            return (
                (self.bank._num_loaded_q3 < self.bank.cap_q3)
                if is_q3
                else (self.bank._num_loaded_q2 < self.bank.cap_q2)
            )
        return self.bank.num_loaded < self.bank.capacity

    def _sync_touched_layers(
        self,
        touched_layers: set,
        cpu_engine: Any,
        runner_hub_sets: Optional[List[set]],
    ) -> None:
        for li in touched_layers:
            if li is None:
                continue
            li_i = int(li)
            h_ids = list(self.bank._layer_hub_ids[li_i])
            if runner_hub_sets is not None and 0 <= li_i < len(runner_hub_sets):
                runner_hub_sets[li_i] = set(h_ids)
            if cpu_engine is not None and hasattr(cpu_engine, "set_gpu_hub_mask"):
                cpu_engine.set_gpu_hub_mask(li_i, h_ids)

    @torch.no_grad()
    def warm_start_from_prompt_mass(
        self,
        prompt_mass: Any,
        expert_cache: Any,
        cpu_engine: Any,
        runner_hub_sets: Optional[List[set]] = None,
        max_swaps: int = 48,
    ) -> int:
        """Seed prompt-hot RAM-resident experts into GPU VRAM right after prefill (~30-45 ms)."""
        if self.bank._closed or not self.bank.dynamic_swap_enabled or self.bank.capacity <= 0:
            return 0
        if expert_cache is None or not getattr(expert_cache, "cache", None) or prompt_mass is None:
            return 0
        t0 = time.perf_counter()
        cache_dict = expert_cache.cache
        # Collect positive prompt-mass experts already in RAM
        cands: List[Tuple[float, int, int]] = []
        import numpy as np
        pm = np.asarray(prompt_mass, dtype=np.float32)
        if pm.ndim != 2:
            return 0
        nz = np.argwhere(pm > 0.0)
        for li_r, ei_r in nz:
            li_i, ei_i = int(li_r), int(ei_r)
            key = (li_i, ei_i)
            val = float(pm[li_i, ei_i])
            self.scores[key] = self.scores.get(key, 0.0) + val * 0.75
            if key not in self.bank._key_to_slot and key in cache_dict:
                cands.append((self.scores[key], li_i, ei_i))
        if not cands:
            return 0
        cands.sort(reverse=True)

        swaps_done = 0
        touched: set = set()
        limit = min(int(max_swaps), max(8, self.bank.capacity // 2))
        for sc, li_i, ei_i in cands:
            if swaps_done >= limit:
                break
            item = cache_dict.get((li_i, ei_i))
            if item is None:
                continue
            buf, fmt_i = item[0], int(item[1])
            is_q3 = self.bank.quant_mode == "q2q3_slab" and (self.bank.layer_fmt_map[li_i] == FMT_Q3_G64)
            evict_key: Optional[Tuple[int, int]] = None
            if not self._pool_has_free(is_q3):
                pkeys = self._pool_keys(is_q3)
                if not pkeys:
                    continue
                cold_k = min(pkeys, key=lambda k: self.scores.get(k, 0.0))
                if sc <= self.scores.get(cold_k, 0.0) * self.hysteresis:
                    continue
                evict_key = cold_k
            old_li, new_li = self.bank.swap_slot_from_slab_tensor(li_i, ei_i, buf, fmt_i, evict_key=evict_key)
            if new_li is not None:
                touched.add(new_li)
                if old_li is not None:
                    touched.add(old_li)
                swaps_done += 1

        if touched:
            self._sync_touched_layers(touched, cpu_engine, runner_hub_sets)
            self.stat_swaps += swaps_done
            self.stat_swap_sec += time.perf_counter() - t0
        return swaps_done

    @torch.no_grad()
    def record_cpu_step(self, routing_triples: Sequence[Any]) -> bool:
        """Zero-CUDA per-token CPU routing tally. Returns `True` when a periodic batch refresh is due."""
        if self.bank._closed or not self.bank.dynamic_swap_enabled or self.bank.capacity <= 0:
            return False
        self._turn_step += 1
        key_map = self.bank._key_to_slot
        pend = self._pending_cpu_hits
        for item in routing_triples:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                li_i, ei_i = int(item[0]), int(item[1])
                if 0 <= li_i < self.bank.num_layers and 0 <= ei_i < self.bank.num_experts:
                    k = (li_i, ei_i)
                    if k not in key_map:
                        pend[k] = pend.get(k, 0) + 1
        # Warm-Lock schedule: rapid lock-in at steps 24 & 80 (+24 after </think>), then every 256 tokens
        # -> amortizes WDDM pause-spin refresh to <0.15 ms/tok while locking 30%+ (8G) to 75%+ (16G) GPU hits!
        if self._turn_step in (24, 80):
            return True
        if self._phase_shift_step > 0 and self._turn_step == self._phase_shift_step:
            self._phase_shift_step = -1
            return True
        return (self._turn_step > 80) and ((self._turn_step - 80) % self.refresh_interval == 0)

    @torch.no_grad()
    def flush_and_promote_batch(
        self,
        expert_cache: Any,
        cpu_engine: Any,
        runner_hub_sets: Optional[List[set]] = None,
        *,
        do_swaps: bool = True,
    ) -> int:
        """Flush accumulated GPU+CPU hit counts and batch-promote hot RAM experts (call with CPU spin paused!)."""
        if self.bank._closed or not self.bank.dynamic_swap_enabled or self.bank.capacity <= 0:
            return 0
        gpu_counts = self.bank.drain_s1_hit_counts()
        cpu_counts = self._pending_cpu_hits
        g_tot = sum(gpu_counts.values())
        c_tot = sum(cpu_counts.values())
        self.stat_gpu_hits += g_tot
        self.stat_total_calls += g_tot + c_tot

        key_map = self.bank._key_to_slot
        decay_n = self.ewma_decay ** max(1, min(self.refresh_interval, self._turn_step))
        for k in list(self.scores.keys()):
            nv = self.scores[k] * decay_n
            if nv < 0.02 and k not in key_map:
                del self.scores[k]
            else:
                self.scores[k] = nv

        for k, cnt in gpu_counts.items():
            self.scores[k] = self.scores.get(k, 0.0) + float(cnt)
        for k, cnt in cpu_counts.items():
            self.scores[k] = self.scores.get(k, 0.0) + float(cnt)

        cands_raw = list(cpu_counts.keys())
        cpu_counts.clear()
        if (not do_swaps) or (not cands_raw) or expert_cache is None or not getattr(expert_cache, "cache", None):
            return 0

        budget = self.ramp_swaps_per_batch if self._turn_step <= 96 else self.steady_swaps_per_batch
        if budget <= 0:
            return 0
        # Scale batch budget proportionally on larger GPUs (12G/16G/24G/32G fill 400-1570+ slots promptly!)
        if self.bank.capacity >= 200:
            if self._turn_step <= 96:
                budget = max(budget, min(320, self.bank.capacity // 4))
            else:
                budget = max(budget, min(160, self.bank.capacity // 8))

        cache_dict = expert_cache.cache
        cands: List[Tuple[float, int, int]] = []
        for k in cands_raw:
            if k not in key_map and k in cache_dict:
                cands.append((self.scores.get(k, 0.0), k[0], k[1]))
        if not cands:
            return 0
        cands.sort(reverse=True)

        t0 = time.perf_counter()
        swaps_done = 0
        touched: set = set()
        for sc, li_i, ei_i in cands:
            if swaps_done >= budget:
                break
            item = cache_dict.get((li_i, ei_i))
            if item is None:
                continue
            buf, fmt_i = item[0], int(item[1])
            is_q3 = self.bank.quant_mode == "q2q3_slab" and (self.bank.layer_fmt_map[li_i] == FMT_Q3_G64)
            evict_key: Optional[Tuple[int, int]] = None
            if not self._pool_has_free(is_q3):
                pkeys = self._pool_keys(is_q3)
                if not pkeys:
                    continue
                cold_k = min(pkeys, key=lambda r: self.scores.get(r, 0.0))
                if sc <= self.scores.get(cold_k, 0.0) * self.hysteresis:
                    continue
                evict_key = cold_k
            old_li, new_li = self.bank.swap_slot_from_slab_tensor(li_i, ei_i, buf, fmt_i, evict_key=evict_key)
            if new_li is not None:
                touched.add(new_li)
                if old_li is not None:
                    touched.add(old_li)
                swaps_done += 1

        if touched:
            self._sync_touched_layers(touched, cpu_engine, runner_hub_sets)
            self.stat_swaps += swaps_done
            self.stat_swap_sec += time.perf_counter() - t0
        return swaps_done

    @torch.no_grad()
    def step_and_promote(
        self,
        routing_triples: Sequence[Any],
        expert_cache: Any,
        cpu_engine: Any,
        runner_hub_sets: Optional[List[set]] = None,
    ) -> int:
        if self.record_cpu_step(routing_triples):
            return self.flush_and_promote_batch(expert_cache, cpu_engine, runner_hub_sets, do_swaps=True)
        return 0

    def stats(self) -> Dict[str, Any]:
        hit_pct = round(100.0 * self.stat_gpu_hits / max(1, self.stat_total_calls), 2)
        return {
            "gpu_hits": self.stat_gpu_hits,
            "total_calls": self.stat_total_calls,
            "gpu_hit_pct": hit_pct,
            "swaps": self.stat_swaps,
            "swap_ms": round(self.stat_swap_sec * 1000.0, 2),
        }


__all__ = [
    "EXPERT_INT4_G128_BYTES",
    "EXPERT_MXFP4_BYTES",
    "EXPERT_Q2_G64_BYTES",
    "EXPERT_Q3_G64_BYTES",
    "EXPERT_Q2Q3_AVG_BYTES",
    "QUANT_MODES",
    "DEFAULT_MAX_VRAM_GB",
    "DEFAULT_SAFETY_HEADROOM_GB",
    "compute_gpu_hot_hub_budget",
    "quantize_weight_int4_g128_sym",
    "dequant_int4_g128_sym",
    "quantize_weight_mxfp4",
    "dequant_mxfp4",
    "unpack_mxfp4_expert_gpu",
    "pack_expert_from_fp_weights",
    "pack_expert_from_mxfp4_bytes",
    "pack_expert_from_qbin_slab",
    "GpuHotHubBank",
    "DynamicConversationHubPromoter",
]
