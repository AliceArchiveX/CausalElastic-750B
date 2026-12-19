"""Locked DeepSeek-V4.1-Flash geometry constants, quantization formats, and runtime profiles.

Target architecture (strictly read-only official checkpoint):
  - 40 MoE layers (L0..L39), 0 hash layers, 384 routed MXFP4 experts/layer = 15,360 total
  - H = 5120, I = 2304, Q-LoRA = 1280, O-LoRA = 1024, O-groups = 8, head_dim = 512, rope_dim = 64
  - Shared-KV sources: L2, L8, L14 (ratio=2), L20 (ratio=1)
  - Indexer sources: L2, L8, L14, L20 (2-level candidate source: 2048x8 blocks), L24, L28, L32, L36
  - Engram memory tables (188.83 GiB NVMe-direct): L1 and L14
  - Dense FP8 block size: [32, 32] UE8M0; RMSNorm eps: 1e-20; Router: sqrt(softplus(x))
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

# ============================================================================
# 1. LOCKED DEEPSEEK-V4.1-FLASH GEOMETRY CONSTANTS
# ============================================================================
NUM_LAYERS: int = 40
NUM_EXPERTS: int = 384
TOTAL_EXPERTS: int = NUM_LAYERS * NUM_EXPERTS  # 15,360
D_HIDDEN: int = 5120
D_INTER: int = 2304
D_FLAT_HC: int = 4 * D_HIDDEN  # 20,480
HC_MULT: int = 4
HC_SINKHORN_ITERS: int = 20
HC_EPS: float = 1e-6
RMS_NORM_EPS: float = 1e-20
VOCAB_SIZE: int = 129280

N_HEADS: int = 64
HEAD_DIM: int = 512
QK_ROPE_DIM: int = 64
Q_LORA_RANK: int = 1280
O_LORA_RANK: int = 1024
O_GROUPS: int = 8
SLIDING_WINDOW: int = 128
TOP_K_OFFICIAL: int = 6
ROUTED_SCALING_FACTOR: float = 1.5
SWIGLU_LIMIT: float = 10.0

KV_SOURCE_LAYERS: Tuple[int, ...] = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS: Tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
CANDIDATE_SOURCE_LAYER: int = 20
CANDIDATE_TOPK_BLOCKS: int = 2048
CANDIDATE_BLOCK_SIZE: int = 8
INDEX_N_HEADS: int = 32
INDEX_HEAD_DIM: int = 128
INDEX_TOPK: int = 512
ENGRAM_LAYERS: Tuple[int, ...] = (1, 14)

COMPRESS_RATIOS_40: Tuple[int, ...] = (
    0, 0,
    2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
)
assert len(COMPRESS_RATIOS_40) == NUM_LAYERS

# Maps every backbone layer L0..L39 to its owning (kv_source_layer, index_source_layer) or None
LAYER_KV_SOURCE: Dict[int, Optional[int]] = {}
LAYER_INDEX_SOURCE: Dict[int, Optional[int]] = {}
_cur_kv: Optional[int] = None
_cur_idx: Optional[int] = None
for _li in range(NUM_LAYERS):
    if _li in KV_SOURCE_LAYERS:
        _cur_kv = _li
    if _li in INDEX_SOURCE_LAYERS:
        _cur_idx = _li
    LAYER_KV_SOURCE[_li] = _cur_kv if COMPRESS_RATIOS_40[_li] > 0 else None
    LAYER_INDEX_SOURCE[_li] = _cur_idx if COMPRESS_RATIOS_40[_li] > 0 else None

# ============================================================================
# 2. EXPERT QUANTIZATION FORMATS & EXACT V4.1 BYTE SIZES
#    H = 5120 (80 x 64), I = 2304 (36 x 64)
#    Both Q2_G64 (2700 x 4KB) and Q3_G64 (3780 x 4KB) are exact 4KB multiples!
# ============================================================================
FMT_MXFP4 = 0
FMT_Q3_G64 = 1
FMT_Q2_G64 = 2
FMT_Q2_G128 = 3
FMT_MXFP4_RAW = 4
FMT_MXFP4_EXACT_T = 5
FMT_Q3_K256 = 6

FMT_BYTES: Dict[int, int] = {
    FMT_MXFP4: 18800640,          # 17.9297 MiB (reblocked w2_T MXFP4)
    FMT_Q3_G64: 15482880,         # 14.765625 MiB (3780 x 4KB)
    FMT_Q2_G64: 11059200,         # 10.546875 MiB (2700 x 4KB)
    FMT_Q2_G128: 9953280,         # 9.4922 MiB (unused)
    FMT_MXFP4_RAW: 18800640,      # 17.9297 MiB (100% bit-exact untouched official w1+w3+w2 MXFP4!)
    FMT_MXFP4_EXACT_T: 18800640,  # 17.9297 MiB (100% bit-exact lossless w2_T + s2_T, 0% weight quant!)
    FMT_Q3_K256: 1720320,         # 1.640625 MiB (420 x 4KB = exact 1/9 of Q3_G64, Top-256 neurons!)
}
FMT_NAMES: Dict[int, str] = {
    FMT_MXFP4: "MXFP4",
    FMT_Q3_G64: "Q3_G64",
    FMT_Q2_G64: "Q2_G64",
    FMT_Q2_G128: "Q2_G128",
    FMT_MXFP4_RAW: "MXFP4_RAW",
    FMT_MXFP4_EXACT_T: "MXFP4_EXACT_T",
    FMT_Q3_K256: "Q3_K256",
}

SEG_NORMAL = 0
SEG_PARALLEL = 1

# Causal-protected layers:
#   - EDGE_Q3_LAYERS (5L): L0..L2 entry + L38..L39 final decision head (legacy disk cache)
#   - EDGE10_Q3_LAYERS (10L): L0..L4 entry + L35..L39 decision tail (Q3_G64 edge + Q2_G64 mid L5..L34)
#   - EDGE12_Q3_LAYERS (12L): L0..L4 + L14, L15 spine + L35..L39 tail
#   - CORE_FP8_LAYERS (8L): entry L0..L2 + Engram L1/L14 + KV/Candidate source L20 + DSpark targets L37..L39
EDGE_Q3_LAYERS: Tuple[int, ...] = (0, 1, 2, 38, 39)
EDGE10_Q3_LAYERS: Tuple[int, ...] = (0, 1, 2, 3, 4, 35, 36, 37, 38, 39)
EDGE12_Q3_LAYERS: Tuple[int, ...] = (0, 1, 2, 3, 4, 14, 15, 35, 36, 37, 38, 39)
CORE_FP8_LAYERS = frozenset({0, 1, 2, 14, 20, 37, 38, 39})
QUIET_MID_Q2_LAYERS: Tuple[int, ...] = tuple(li for li in range(3, 38) if li not in CORE_FP8_LAYERS)
DEFAULT_PARALLEL_LAYERS: Tuple[int, ...] = ()

# Critical spine layers (0% SwiGLU skip & full protection from 40L sensitivity profile)
CRITICAL_SPINE_LAYERS = frozenset({0, 1, 2, 3, 6, 14, 15, 16, 18, 39})
QUIET_MID_SPARSE_LAYERS = frozenset(range(20, 38))  # L20..L37 (lowest ||routed||/||sa||)
QUIET_T3_MID_LAYERS = frozenset(range(20, 35))      # L20..L34 (safe for stronger SwiGLU double-skip)
TAIL_GENTLE_LAYERS = frozenset({35, 36, 37, 38})    # L35..L38 (strictly gentle SwiGLU, never aggressive T3)

V41_ALLOWED_QUANT_SCHEMES: Tuple[str, ...] = (
    "MXFP4_RAW",
    "MXFP4_EXACT_T",
    "V41_EDGE5_Q3_MID35_Q2",
    "V41_EDGE10_Q3_MID30_Q2",
    "V41_EDGE12_Q3_MID28_Q2",
    "ALL_Q2_G64",
    "ALL_Q3_G64",
    "MXFP4_REF",
)

DEFAULT_FP8_CFGS: Dict[str, Tuple[int, int]] = {
    "q_a_proj": (16, 4),
    "kv_proj":  (8, 4),
    "q_b_proj": (32, 4),
    "o_a_proj": (8, 2),
    "o_b_proj": (16, 4),
    "engram_wkv": (32, 4),
    "indexer_qb": (16, 4),
}

DEFAULT_INT4_CFGS: Dict[str, Tuple[int, int]] = {
    "q_b_proj": (32, 4),
    "o_a_proj": (16, 4),
    "o_b_proj": (16, 4),
    "engram_wkv": (32, 4),
}

ATTN_SCHEME_MAPS: Dict[str, Dict[str, str]] = {
    # Recommended Diet-Balanced+CoreOA: ~5.15 GiB peak VRAM @ 32K, ~5.23 GiB @ 128K!
    "diet_balanced": {"q_b": "int4", "o_a": "core_fp8", "o_b": "int4", "engram_wkv": "fp8"},
    # Max VRAM headroom (~4.79 GiB @ 32K)
    "diet_tight":    {"q_b": "int4", "o_a": "int4",     "o_b": "int4", "engram_wkv": "int4"},
    # Keep wo_b FP8 too (scheme 2: ~5.7 GiB @ 32K)
    "keep_ob_fp8":   {"q_b": "int4", "o_a": "int4",     "o_b": "fp8",  "engram_wkv": "fp8"},
    # 16 GB GPU Gradient Tier: core_fp8 o_a + full FP8 o_b (~5.35 GiB -> leaves ~8.7 GiB for ~490 GPU Hot-Hubs!)
    "diet_plus_ob_fp8": {"q_b": "int4", "o_a": "core_fp8", "o_b": "fp8", "engram_wkv": "fp8"},
    # Pure FP8 reference (only fits >= 12 GB GPUs)
    "all_fp8":       {"q_b": "fp8",  "o_a": "fp8",      "o_b": "fp8",  "engram_wkv": "fp8"},
}

# Approximate steady-state GPU VRAM footprint (GiB) per attention diet preset (model + KV@16K + CUDA graphs + Engram)
ATTN_DIET_BASE_VRAM_GIB: Dict[str, float] = {
    "diet_tight":       4.55,
    "diet_balanced":    5.08,
    "keep_ob_fp8":      5.55,
    "diet_plus_ob_fp8": 5.68,
    "all_fp8":          8.65,
}


def resolve_gradient_hardware_plan(
    total_vram_gib: float,
    total_ram_gib: float,
    turbo_lossy: bool = False,
    diet_preset: str = "auto",
    fast_quant_scheme: str = "auto",
    store_scheme: Optional[str] = None,
    safety_headroom_gib: float = 0.85,
) -> Dict[str, Any]:
    """Deterministic Monotonic Gradient Hardware Scaling (`VRAM` + `RAM`) for DeepSeek-V4.1-Flash.

    Design invariant:
      - In **Fast Mode (`turbo_lossy=True`)**, upgrading hardware (`8G -> 12G -> 16G -> 24G -> 32G -> 80G` VRAM;
        `32G -> 64G -> 128G -> 256G` RAM) MUST increase speed monotonically at EVERY step:
        * `8 GB`  VRAM: `diet_balanced` (~5.08 GiB) -> ~67 GPU Hot-Hubs.
        * `12 GB` VRAM: stays `diet_balanced` so 100% of the +4 GiB extra VRAM flows into GPU Hot-Hubs (~340 hubs, +5x!).
        * `16 GB` VRAM: steps up to `diet_plus_ob_fp8` (+0.60 GiB = ~15% extra VRAM -> FP8 `wo_b`), sending ~85% to GPU Hot-Hubs (~530 hubs!).
        * `24 GB+` VRAM: steps up to `all_fp8` (~8.65 GiB -> full FP8 Attention & Shared Experts) while STILL expanding GPU Hot-Hubs
          monotonically (`24G: ~805`, `32G: ~1,260`, `48G: ~2,175`, `80G: ~4,000+` hubs!).
      - In **Default Lossless Mode (`turbo_lossy=False`)**, `< 11.5 GiB` uses `diet_balanced` and `>= 11.5 GiB` uses `all_fp8`,
        with untouched `MXFP4_RAW` (`0%` MoE quant) and spare VRAM auto-filling lossless `mxfp4` GPU Hot-Hubs.
    """
    vram = max(0.0, float(total_vram_gib))
    ram = max(0.0, float(total_ram_gib))
    dp_in = str(diet_preset or "auto").lower().strip()
    if dp_in != "auto" and dp_in in ATTN_SCHEME_MAPS:
        resolved_diet = dp_in
    elif turbo_lossy:
        if vram < 14.5:
            resolved_diet = "diet_balanced"
        elif vram < 22.5:
            resolved_diet = "diet_plus_ob_fp8"
        else:
            resolved_diet = "all_fp8"
    else:
        resolved_diet = "all_fp8" if vram >= 11.5 else "diet_balanced"

    fq_in = str(fast_quant_scheme or "auto").upper().strip()
    st_in = str(store_scheme or "").upper().strip()
    if not turbo_lossy:
        resolved_scheme = "MXFP4_RAW"
    elif fq_in != "AUTO" and fq_in in V41_ALLOWED_QUANT_SCHEMES:
        resolved_scheme = fq_in
    elif st_in in ("ALL_Q3_G64", "MXFP4_RAW"):
        resolved_scheme = st_in
    else:
        # Monotonic RAM-Gradient Precision Scaling (zero extra disk cache needed!):
        #   - 32..256 GB RAM (< 384 GB): ALL 40L OLS Q3_G64 (3.50 bpw = 28 B/64w, uniform precision across all 40 layers)
        #                                + RAM-matched Q3_G64 GPU Hot-Hubs
        #   - >= 384 GB RAM:             0%-compression untouched MXFP4_RAW across all 15,360 experts
        if ram < 384.0:
            resolved_scheme = "ALL_Q3_G64"
        else:
            resolved_scheme = "MXFP4_RAW"

    base_vram = float(ATTN_DIET_BASE_VRAM_GIB.get(resolved_diet, 5.08))
    # Reserve realistic OS/WDDM + CUDA context overhead (~0.80 GiB on <=10 GB, ~0.95 GiB on >=12 GB)
    os_vram_rsv = 0.85 if vram <= 10.0 else 0.95
    free_for_hubs = max(0.0, vram - base_vram - os_vram_rsv - max(0.0, float(safety_headroom_gib) - 0.15))
    if (not turbo_lossy) or resolved_scheme in ("MXFP4_RAW", "MXFP4_EXACT_T"):
        hub_unit_b = float(FMT_BYTES[FMT_MXFP4_RAW])
    elif resolved_scheme == "ALL_Q3_G64":
        hub_unit_b = float(FMT_BYTES[FMT_Q3_G64])
    elif resolved_scheme == "V41_EDGE12_Q3_MID28_Q2":
        hub_unit_b = (12.0 * float(FMT_BYTES[FMT_Q3_G64]) + 28.0 * float(FMT_BYTES[FMT_Q2_G64])) / 40.0
    else:
        hub_unit_b = (5.0 * float(FMT_BYTES[FMT_Q3_G64]) + 35.0 * float(FMT_BYTES[FMT_Q2_G64])) / 40.0
    hub_unit_gib = hub_unit_b / float(1024**3)
    est_gpu_hubs = min(TOTAL_EXPERTS, int(free_for_hubs // hub_unit_gib)) if vram > 0.0 else 0

    if vram < 10.0:
        vram_tier = "8GB_ENTRY"
    elif vram < 14.5:
        vram_tier = "12GB_SPEED_BOOST"
    elif vram < 22.5:
        vram_tier = "16GB_GRADIENT_OB_FP8"
    elif vram < 29.0:
        vram_tier = "24GB_FULL_FP8_TURBO"
    elif vram < 44.0:
        vram_tier = "32GB_FLAGSHIP_TURBO"
    else:
        vram_tier = "48GB_PLUS_WORKSTATION"

    if ram <= 36.0:
        ram_tier = "32GB_COMPACT"
    elif ram < 96.0:
        ram_tier = "64GB_WIDE_CORRIDOR"
    elif ram < 192.0:
        ram_tier = "128GB_EDGE10_CORRIDOR"
    else:
        ram_tier = "256GB_FULL_RESIDENT"

    return {
        "turbo_lossy": bool(turbo_lossy),
        "vram_gib": round(vram, 2),
        "ram_gib": round(ram, 1),
        "diet_preset": resolved_diet,
        "quant_scheme": resolved_scheme,
        "vram_tier": vram_tier,
        "ram_tier": ram_tier,
        "est_base_vram_gib": round(base_vram, 2),
        "est_hub_vram_gib": round(est_gpu_hubs * hub_unit_gib, 2),
        "est_gpu_hubs": int(est_gpu_hubs),
    }


class SparseScheduleV7:
    """Layerwise RMS thresholding schedule `(beta_r_s1, beta_s_s1, beta_r_s2, beta_s_s2)` for 40 MoE layers."""

    PRESETS: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {
        "dense": {
            "early": (0.00, 0.00, 0.00, 0.00),
            "mid":   (0.00, 0.00, 0.00, 0.00),
            "late":  (0.00, 0.00, 0.00, 0.00),
        },
        "sparse_safe": {
            "early": (0.00, 0.00, 0.00, 0.00),
            "mid":   (0.40, 0.20, 0.15, 0.00),
            "late":  (0.15, 0.00, 0.00, 0.00),
        },
        "sparse_balanced": {
            # 40L-profile-guided: protects critical spine (L0..L3, L6, L14, L15, L16, L18, L39) at 0.0,
            # gentle on L4..L13/L17/L19/L38 (0.30/0.15), balanced double-skip on quiet L20..L37 (0.48/0.22)!
            "spine":  (0.00, 0.00, 0.00, 0.00),
            "gentle": (0.30, 0.00, 0.15, 0.00),
            "quiet":  (0.48, 0.00, 0.22, 0.00),
            "early":  (0.00, 0.00, 0.00, 0.00),
            "mid":    (0.48, 0.00, 0.22, 0.00),
            "late":   (0.30, 0.00, 0.15, 0.00),
        },
        "t3_mid": {
            # Causal Corridor SwiGLU: protects critical spine (L0..L3, L6, L14, L15, L16, L18, L39) at 0.0,
            # keeps tail L35..L38 strictly gentle (0.30/0.15), stronger double-skip ONLY on quiet L20..L34 (0.62/0.40)!
            "spine":  (0.00, 0.00, 0.00, 0.00),
            "gentle": (0.30, 0.00, 0.15, 0.00),
            "quiet":  (0.62, 0.00, 0.40, 0.00),
            "tail":   (0.30, 0.00, 0.15, 0.00),
            "early":  (0.00, 0.00, 0.00, 0.00),
            "mid":    (0.62, 0.00, 0.40, 0.00),
            "late":   (0.30, 0.00, 0.15, 0.00),
        },
        "t3_plus": {
            # Fast Mode Gold Standard SwiGLU: 0% skip on critical spine, strictly gentle tail L35..L38 (0.30/0.15),
            # balanced early (0.40/0.18), strong double-skip ONLY on quiet mid L20..L34 (0.72/0.42)!
            "spine":  (0.00, 0.00, 0.00, 0.00),
            "gentle": (0.40, 0.00, 0.18, 0.00),
            "quiet":  (0.72, 0.00, 0.42, 0.00),
            "tail":   (0.30, 0.00, 0.15, 0.00),
            "early":  (0.00, 0.00, 0.00, 0.00),
            "mid":    (0.72, 0.00, 0.42, 0.00),
            "late":   (0.30, 0.00, 0.15, 0.00),
        },
        "t3_turbo": {
            # High-throughput SwiGLU double-skip with strict tail safety:
            # spine=0.0, tail L35..L38 strictly gentle (0.35/0.18), early gentle (0.48/0.22), quiet L20..34 strong (0.75/0.42)
            "spine":  (0.00, 0.00, 0.00, 0.00),
            "gentle": (0.48, 0.00, 0.22, 0.00),
            "quiet":  (0.75, 0.00, 0.42, 0.00),
            "tail":   (0.35, 0.00, 0.18, 0.00),
            "early":  (0.00, 0.00, 0.00, 0.00),
            "mid":    (0.75, 0.00, 0.42, 0.00),
            "late":   (0.35, 0.00, 0.18, 0.00),
        },
        "sparse_turbo": {
            "spine":  (0.00, 0.00, 0.00, 0.00),
            "gentle": (0.55, 0.00, 0.25, 0.00),
            "quiet":  (0.75, 0.00, 0.38, 0.00),
            "early":  (0.00, 0.00, 0.00, 0.00),
            "mid":    (0.75, 0.00, 0.38, 0.00),
            "late":   (0.55, 0.00, 0.25, 0.00),
        },
    }

    def __init__(self, preset: str = "dense", num_layers: int = NUM_LAYERS) -> None:
        self.num_layers = int(num_layers)
        self.preset: str = ""
        self.per_layer: List[Tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0)] * self.num_layers
        self.set_preset(preset)

    def set_preset(self, preset: str) -> None:
        if preset not in self.PRESETS:
            raise ValueError(f"Unknown V4.1 sparse preset: {preset}. Choices: {list(self.PRESETS.keys())}")
        self.set_custom(preset, self.PRESETS[preset])

    def set_custom(self, name: str, bands: Dict[str, Tuple[float, float, float, float]]) -> None:
        self.preset = name
        out: List[Tuple[float, float, float, float]] = []
        has_spine = ("spine" in bands and "gentle" in bands and "quiet" in bands)
        for li in range(self.num_layers):
            if has_spine:
                if li in CRITICAL_SPINE_LAYERS:
                    out.append(bands["spine"])
                elif "tail" in bands and li in TAIL_GENTLE_LAYERS:
                    out.append(bands["tail"])
                elif ("tail" in bands and li in QUIET_T3_MID_LAYERS) or ("tail" not in bands and li in QUIET_MID_SPARSE_LAYERS):
                    out.append(bands["quiet"])
                else:
                    out.append(bands["gentle"])
            else:
                if li <= 2 or li == self.num_layers - 1:
                    out.append(bands["early"])
                elif li <= 34:
                    out.append(bands["mid"])
                else:
                    out.append(bands["late"])
        self.per_layer = out

    def get(self, li: int) -> Tuple[float, float, float, float]:
        return self.per_layer[li]


@dataclasses.dataclass
class V12Profile:
    name: str
    layer_modes: List[str]                 # len 40: "NORMAL" | "ROUTED_SKIP" | "FULL_SKIP"
    k_max: List[int]                       # len 40: max experts per layer
    k_min: List[int]                       # len 40: min experts per layer
    hc_sinkhorn_iters: int = HC_SINKHORN_ITERS
    use_fused_hc_s1: bool = True
    use_fused_router_s1: bool = True
    lm_head_in_tail: bool = True
    adapt_tau: float = 1.0
    adapt_r_min: float = 0.0
    sparse_preset: str = "dense"
    quant_scheme_name: str = "V41_EDGE5_Q3_MID35_Q2"
    core_q3_layers: Tuple[int, ...] = ()

    def summary_dict(self) -> Dict[str, Any]:
        routed_skip = [i for i, m in enumerate(self.layer_modes) if m == "ROUTED_SKIP"]
        full_skip = [i for i, m in enumerate(self.layer_modes) if m == "FULL_SKIP"]
        normal_moe = [i for i, m in enumerate(self.layer_modes) if m == "NORMAL"]
        return {
            "name": self.name,
            "num_layers": len(self.layer_modes),
            "hc_sinkhorn_iters": self.hc_sinkhorn_iters,
            "use_fused_hc_s1": self.use_fused_hc_s1,
            "use_fused_router_s1": self.use_fused_router_s1,
            "lm_head_in_tail": self.lm_head_in_tail,
            "n_normal_total": len(normal_moe),
            "n_routed_skip": len(routed_skip),
            "n_full_skip": len(full_skip),
            "k_max_moe_mean": round(sum(self.k_max) / max(1, len(self.k_max)), 2),
            "k_min_moe_mean": round(sum(self.k_min) / max(1, len(self.k_min)), 2),
            "adapt_tau": self.adapt_tau,
            "adapt_r_min": self.adapt_r_min,
            "sparse_preset": self.sparse_preset,
            "quant_scheme_name": self.quant_scheme_name,
            "core_q3_layers": list(self.core_q3_layers),
        }


def make_uniform_profile(
    name: str = "V41_DEFAULT",
    k_moe: int = 4,
    hc_sinkhorn_iters: int = HC_SINKHORN_ITERS,
    use_fused_hc_s1: bool = True,
    use_fused_router_s1: bool = True,
    lm_head_in_tail: bool = True,
    sparse_preset: str = "dense",
    quant_scheme_name: str = "V41_EDGE5_Q3_MID35_Q2",
    core_q3_layers: Tuple[int, ...] = (),
) -> V12Profile:
    modes = ["NORMAL"] * NUM_LAYERS
    k_max = [int(k_moe)] * NUM_LAYERS
    k_min = [int(k_moe)] * NUM_LAYERS
    return V12Profile(
        name=name,
        layer_modes=modes,
        k_max=k_max,
        k_min=k_min,
        hc_sinkhorn_iters=hc_sinkhorn_iters,
        use_fused_hc_s1=use_fused_hc_s1,
        use_fused_router_s1=use_fused_router_s1,
        lm_head_in_tail=lm_head_in_tail,
        sparse_preset=sparse_preset,
        quant_scheme_name=quant_scheme_name,
        core_q3_layers=core_q3_layers,
    )


def build_v41_fmt_map(
    scheme_name: str = "MXFP4_RAW",
    core_q3_layers: Sequence[int] = (),
    num_layers: int = NUM_LAYERS,
) -> Dict[int, int]:
    """Per-layer format map for 40-layer DeepSeek-V4.1-Flash."""
    name = scheme_name.upper().strip()
    m: Dict[int, int] = {}
    if name == "MXFP4_RAW":
        for li in range(num_layers):
            m[li] = FMT_MXFP4_RAW
    elif name == "MXFP4_EXACT_T":
        for li in range(num_layers):
            m[li] = FMT_MXFP4_EXACT_T
    elif name == "MXFP4_REF":
        for li in range(num_layers):
            m[li] = FMT_MXFP4
    elif name == "ALL_Q2_G64":
        for li in range(num_layers):
            m[li] = FMT_Q2_G64
    elif name == "ALL_Q3_G64":
        for li in range(num_layers):
            m[li] = FMT_Q3_G64
    elif name == "V41_EDGE5_Q3_MID35_Q2":
        q3_set = set(EDGE_Q3_LAYERS)
        for li in range(num_layers):
            m[li] = FMT_Q3_G64 if li in q3_set else FMT_Q2_G64
    elif name == "V41_EDGE10_Q3_MID30_Q2":
        q3_set = set(EDGE10_Q3_LAYERS)
        for li in range(num_layers):
            m[li] = FMT_Q3_G64 if li in q3_set else FMT_Q2_G64
    elif name == "V41_EDGE12_Q3_MID28_Q2":
        q3_set = set(EDGE12_Q3_LAYERS)
        for li in range(num_layers):
            m[li] = FMT_Q3_G64 if li in q3_set else FMT_Q2_G64
    else:
        raise ValueError(f"Unknown V4.1 quant scheme: {scheme_name}")
    for li in core_q3_layers:
        if 0 <= int(li) < num_layers:
            m[int(li)] = FMT_Q3_G64
    return m


# Aliases for smooth cross-module imports
build_v17_fmt_map = build_v41_fmt_map


def make_default_v41_profile(k_moe: int = TOP_K_OFFICIAL) -> V12Profile:
    """Default V4.1 lossless profile: 100% untouched official MXFP4_RAW + official Top-6 + dense SwiGLU."""
    return make_uniform_profile(
        name="V41_LOSSLESS_MXFP4_RAW",
        k_moe=int(k_moe),
        hc_sinkhorn_iters=HC_SINKHORN_ITERS,
        sparse_preset="dense",
        quant_scheme_name="MXFP4_RAW",
    )


def make_turbo_lossy_v41_profile(
    k_moe: int = TOP_K_OFFICIAL,
    use_q2_cache: bool = True,
    scheme_name: str = "V41_EDGE10_Q3_MID30_Q2",
    sparse_preset: str = "sparse_balanced",
) -> V12Profile:
    """Explicit opt-in Fast Mode profile: Q3_G64 edge + Q2_G64 mid + SwiGLU double-skip + Elastic Top-1..4."""
    q_scheme = str(scheme_name).upper().strip() if use_q2_cache else "MXFP4_RAW"
    return make_uniform_profile(
        name="V41_TURBO_Q3Q2" if use_q2_cache else "V41_TURBO_MXFP4",
        k_moe=int(k_moe),
        hc_sinkhorn_iters=HC_SINKHORN_ITERS,
        sparse_preset=str(sparse_preset),
        quant_scheme_name=q_scheme,
    )


class V14ChainedSegment:
    """One CPU-routed segment in the chained CUDA Graph orchestrator."""

    def __init__(self, layer_idx: int, mid_layers: Sequence[int], seg_type: int = SEG_NORMAL) -> None:
        self.layer_idx = int(layer_idx)
        self.mid_layers = tuple(int(m) for m in mid_layers)
        self.seg_type = int(seg_type)
        self.g_chain: Optional[torch.cuda.CUDAGraph] = None
        self.g_shared: Optional[torch.cuda.CUDAGraph] = None
        self.out_h_mid: Optional[torch.Tensor] = None
        self.out_post_f: Optional[torch.Tensor] = None
        self.out_comb_f: Optional[torch.Tensor] = None
        self.out_normed_f: Optional[torch.Tensor] = None


class V14NativeProfiler:
    def __init__(self) -> None:
        self.enabled: bool = False
        self.reset()

    def reset(self) -> None:
        self.n_calls: int = 0
        self.total_ms: float = 0.0
        self.orch_total_ms: float = 0.0
        self.gpu_wait_ms: float = 0.0
        self.cpu_routed_ms: float = 0.0
        self.h2d_post_ms: float = 0.0
        self.tail_wait_ms: float = 0.0
        self.shared_exposed_ms: float = 0.0
        self.disk_fetch_ms: float = 0.0
        self.engram_wait_ms: float = 0.0
        self.eff_k_active_sum: int = 0
        self.eff_k_active_cnt: int = 0
        self.eff_k_all40_sum: int = 0

    def set_enabled(self, on: bool) -> None:
        self.enabled = bool(on)

    def summarize_ms_per_call(self) -> Dict[str, Any]:
        n = max(1, self.n_calls)
        tot = self.total_ms / n
        return {
            "n_calls": self.n_calls,
            "gpu_wait_ms": round(self.gpu_wait_ms / n, 2),
            "cpu_routed_ms": round(self.cpu_routed_ms / n, 2),
            "h2d_post_ms": round(self.h2d_post_ms / n, 2),
            "tail_wait_ms": round(self.tail_wait_ms / n, 2),
            "disk_fetch_ms": round(self.disk_fetch_ms / n, 3),
            "engram_wait_ms": round(self.engram_wait_ms / n, 3),
            "total_ms": round(tot, 2),
            "tok_per_s": round(1000.0 / max(1e-3, tot), 2),
            "avg_eff_k_all40": round(self.eff_k_all40_sum / (NUM_LAYERS * n), 2),
        }
