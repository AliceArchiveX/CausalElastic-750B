"""DeepSeek-V4.1-Flash Native 3-Layer DSpark 5-Token Block Drafter (`mtp.0..2`).

Strictly read-only on official DeepSeek-V4.1-Flash checkpoints (`model-00044..00046-of-00048.safetensors`,
zero bytes modified, zero OS pagefile mmap commit) and mathematically faithful to the official
`DSparkAttention`, `DSparkBlock`, `DSparkMarkovHead`, and `DSparkConfidenceHead` specification:

Architecture (verified directly against checkpoint shard headers):
  - 3 DSpark stages (`mtp.0`, `mtp.1`, `mtp.2`), `block_size = 5`, `noise_token_id = 128799`
  - Target backbone hidden tap: `cat([h_L37.mean(2), h_L38.mean(2), h_L39.mean(2)], dim=-1)` (`[1, S, 15360]`)
    projected via `mtp.0.main_proj` (`[5120, 15360]` FP8 `[32, 32]`) + `mtp.0.main_norm` (`RMSNorm eps=1e-20`)
  - Pure sliding-window attention (`window_size = 128`, `compress_ratio = 0`, non-YaRN local RoPE `theta = 10000.0`):
      * Bidirectional attention over `[valid_window_kv_cache (<= 128), 5 draft tokens]` (`<= 133` KV vectors)
      * Exact FP32 `attn_sink [64]` in softmax denominator ONLY + mandatory inverse interleaved RoPE on `o[..., -64:]`
      * Exact `1x32` UE8M0 FP8 activation quant-dequant round-trip on window KV, draft KV, and pre-`wo_a` output
  - Pipelined 4-stream Hyper-Connections (`hc_mult = 4`, 20-iter Sinkhorn, `comb^T @ residual`, initial `pre_mix = [1,0,0,0]`)
  - Per-stage MoE: `128` routed MXFP4 experts (`H = 5120, I = 2304`, `18,800,640 B` each; `K = 3`, `sqrt(softplus)` + `bias`,
    L1-renormalized `* 1.5`) kept in CPU RAM LRU cache (`Q3_G64` / `Q2_G64` / `MXFP4`) and executed via C++ AVX-512/AVX2
    `cpu_engine.run_csr_sync` (with pure-PyTorch MXFP4 fallback) + GPU-resident `shared_experts` (`swiglu_limit = 10.0`)
  - Final head (`mtp.2`): un-normed `x = hc_pre(h, pre_mix)` retained for `confidence_head`, `mtp.2.norm(x)` -> shared
    backbone `lm_head` -> sequential `markov_head` (`rank = 256`; `embed` on CPU RAM `63.1 MiB`, `head` GPU INT8 g128
    `32.1 MiB` or CPU BF16) + `confidence_head` (`[1, 5376]` FP32, `sigmoid(conf_logit)`)

GPU VRAM Footprint (strictly `<= 0.55 GiB`, leaving generous headroom on entry-level consumer GPUs):
  - `diet_balanced` (default): `~0.419 GiB` (`429.23 MiB`: `main_proj` & `shared_experts` & `wq_a/wkv` FP8;
                               `wq_b/wo_a/wo_b` INT4 g128; `markov_head.head` GPU INT8 g128; `markov_head.embed` CPU)
  - `diet_hq`:                 `~0.463 GiB` (`474.33 MiB`: `diet_balanced` + `wo_a` FP8)
  - `diet_tight`:              `~0.338 GiB` (`346.44 MiB`: `main_proj` & `shared_experts` also INT4 g128)
  - `diet_cpu_markov`:         `~0.307 GiB` (`314.39 MiB`: `diet_tight` + `markov_head.head` CPU BF16)
  - `fp8_ref`:                 `~0.604 GiB` (`618.13 MiB`: full native FP8/BF16 reference for parity tests)
"""

from __future__ import annotations

import gc
import json
import math
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.disk_slab_cache import ZeroBloatSlabAllocator
from engine.kernels.attn_ops import (
    make_identity_pre_mix,
    router_v41_topk_batch,
    triton_hc_collapse_v41,
    triton_hc_post_v41,
    triton_hc_pre_and_norm_v41,
    triton_rmsnorm,
    triton_router_v41_linear_topk6_batch,
)
from engine.kernels.formats import (
    D_HIDDEN,
    D_INTER,
    DEFAULT_FP8_CFGS,
    DEFAULT_INT4_CFGS,
    FMT_BYTES,
    FMT_MXFP4,
    FMT_MXFP4_RAW,
    FMT_NAMES,
    FMT_Q2_G64,
    FMT_Q3_G64,
    HC_EPS,
    HC_MULT,
    HC_SINKHORN_ITERS,
    HEAD_DIM,
    N_HEADS,
    O_GROUPS,
    O_LORA_RANK,
    Q_LORA_RANK,
    QK_ROPE_DIM,
    RMS_NORM_EPS,
    ROUTED_SCALING_FACTOR,
    SLIDING_WINDOW,
    SWIGLU_LIMIT,
    VOCAB_SIZE,
)
from engine.kernels.fused_attn import (
    triton_apply_interleaved_rope,
    triton_fp8_act_quant_dequant_1x32,
)
from engine.kernels.linear_shared import (
    FastFP8LinearV8,
    FastINT4G128LinearV8,
    GpuSharedExpertV8,
    dequant_int8_g128_to_fp32,
    quantize_weight_int8_g128,
    run_int8_g128_gemv_s1,
    triton_hc_writeback_sum2,
    ue8m0_to_fp32,
)
from engine.kernels.shard_io import (
    EXPERT_TOTAL_BYTES,
    EXPERT_W1_S_BYTES,
    EXPERT_W1_W_BYTES,
    EXPERT_W2_S_BYTES,
    EXPERT_W2_W_BYTES,
    EXPERT_W3_S_BYTES,
    EXPERT_W3_W_BYTES,
    _OFF_W1_S,
    _OFF_W1_W,
    _OFF_W2_S,
    _OFF_W2_W,
    _OFF_W3_S,
    _OFF_W3_W,
    CPUShadowEmbedding,
    DualDriveShardIndex,
    _read_exact,
)

# ============================================================================
# 1. LOCKED DSPARK GEOMETRY & DIET PRESETS
# ============================================================================
DSPARK_NUM_STAGES: int = 3
DSPARK_BLOCK_SIZE: int = 5
DSPARK_NOISE_TOKEN_ID: int = 128799
DSPARK_TARGET_LAYER_IDS: Tuple[int, int, int] = (37, 38, 39)
DSPARK_MAIN_IN_DIM: int = len(DSPARK_TARGET_LAYER_IDS) * D_HIDDEN  # 15,360
DSPARK_MARKOV_RANK: int = 256
DSPARK_CONF_IN_DIM: int = D_HIDDEN + DSPARK_MARKOV_RANK            # 5,376
DSPARK_NUM_ROUTED_EXPERTS: int = 128
DSPARK_TOP_K: int = 3
DSPARK_SLIDING_WINDOW: int = SLIDING_WINDOW                        # 128 (compress_ratio == 0)
DSPARK_SW_MASK: int = DSPARK_SLIDING_WINDOW - 1                    # 127
DSPARK_ROPE_THETA: float = 10000.0                                 # Pure sliding-window: NO YaRN!
DSPARK_SOFTMAX_SCALE: float = HEAD_DIM ** -0.5                     # 512 ** -0.5
DSPARK_ROUTED_SCALING_FACTOR: float = ROUTED_SCALING_FACTOR        # 1.5
DSPARK_SWIGLU_LIMIT: float = SWIGLU_LIMIT                          # 10.0

DSPARK_EXPERT_FMT_MAP: Dict[str, int] = {
    "mxfp4_raw": FMT_MXFP4_RAW,
    "mxfp4": FMT_MXFP4,
    "q3_g64": FMT_Q3_G64,
    "q2_g64": FMT_Q2_G64,
}

DSPARK_DIET_PRESETS: Dict[str, Dict[str, str]] = {
    # ~0.419 GiB GPU VRAM (default): preserves exact FP8 on main_proj, wq_a, wkv, and all 3 shared_experts
    "diet_balanced": {
        "main_proj": "fp8",
        "wq_b": "int4",
        "wo_a": "int4",
        "wo_b": "int4",
        "shared": "fp8",
        "markov_head": "gpu_int8",
    },
    # ~0.463 GiB GPU VRAM: additionally keeps grouped wo_a in native FP8
    "diet_hq": {
        "main_proj": "fp8",
        "wq_b": "int4",
        "wo_a": "fp8",
        "wo_b": "int4",
        "shared": "fp8",
        "markov_head": "gpu_int8",
    },
    # ~0.338 GiB GPU VRAM: INT4 g128 on main_proj, wq_b, wo_a, wo_b, and shared_experts
    "diet_tight": {
        "main_proj": "int4",
        "wq_b": "int4",
        "wo_a": "int4",
        "wo_b": "int4",
        "shared": "int4",
        "markov_head": "gpu_int8",
    },
    # ~0.307 GiB GPU VRAM: diet_tight + CPU BF16 markov_head.head
    "diet_cpu_markov": {
        "main_proj": "int4",
        "wq_b": "int4",
        "wo_a": "int4",
        "wo_b": "int4",
        "shared": "int4",
        "markov_head": "cpu_bf16",
    },
    # ~0.603 GiB GPU VRAM: exact native FP8/BF16 reference (parity tests & >=12 GB GPUs)
    "fp8_ref": {
        "main_proj": "fp8",
        "wq_b": "fp8",
        "wo_a": "fp8",
        "wo_b": "fp8",
        "shared": "fp8",
        "markov_head": "gpu_bf16",
    },
}

_FP4_E2M1_LUT_CPU = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


# ============================================================================
# 2. RESULT DATACLASS & SAMPLING / SPECULATIVE VERIFICATION HELPERS
# ============================================================================

@dataclass
class DSparkDraftResult:
    """Rich return payload when `draft_block(..., return_details=True)` is requested."""

    draft_tokens: List[int]
    confidences: List[float]
    all_tokens: List[int]
    all_confidences: List[float]
    conf_logits: torch.Tensor
    draft_logits: torch.Tensor
    elapsed_ms: float


class AdaptiveDSparkController:
    """Online adaptive alpha bypass controller switching seamlessly between DSpark S=5 and S=1 CUDA-Graph.

    Tracks an exponential moving average (`ema_alpha`) of accepted tokens per DSpark verify block:
      - Starts in `"dspark"` mode with `ema_alpha = init_alpha` (default `3.5`).
      - When `ema_alpha < bypass_threshold` (default `2.6`, e.g., open-ended prose where S=1 CUDA-Graph
        beats S=5 verification), switches to `"cooldown"` mode for `probe_interval` (default `16`) S=1 tokens.
      - After `probe_interval` S=1 tokens, enters `"probe"` mode for 1 DSpark verify block:
          * If the probe accepts `>= probe_resume_tokens` (default `3`, e.g., code/math/structured output),
            immediately resumes full `"dspark"` mode with `ema_alpha = max(ema_alpha, accepted_tokens)`.
          * Otherwise returns to `"cooldown"` for another `probe_interval` S=1 tokens.
    """

    def __init__(
        self,
        enabled: bool = True,
        init_alpha: float = 3.5,
        smoothing: float = 0.3,
        bypass_threshold: float = 2.6,
        probe_interval: int = 16,
        probe_resume_tokens: int = 3,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.init_alpha: float = float(init_alpha)
        self.smoothing: float = max(0.01, min(1.0, float(smoothing)))
        self.bypass_threshold: float = float(bypass_threshold)
        self.probe_interval: int = max(1, int(probe_interval))
        self.probe_resume_tokens: int = max(1, int(probe_resume_tokens))
        self.reset()

    def reset(self) -> None:
        self.ema_alpha: float = float(self.init_alpha)
        self._mode: str = "dspark"
        self._cooldown_remaining: int = 0
        self.dspark_blocks: int = 0
        self.dspark_accepted_tokens: int = 0
        self.s1_bypass_tokens: int = 0
        self.bypass_transitions: int = 0
        self.probe_attempts: int = 0
        self.probe_resumes: int = 0

    @property
    def mode(self) -> str:
        return self._mode if self.enabled else "dspark"

    @property
    def cooldown_remaining(self) -> int:
        return self._cooldown_remaining if self.enabled else 0

    @property
    def is_bypassed(self) -> bool:
        return self.enabled and self._mode == "cooldown"

    @property
    def is_probing(self) -> bool:
        return self.enabled and self._mode == "probe"

    def should_use_dspark(self) -> bool:
        """Return True when the next decode step should run DSpark (`dspark` or `probe`), False for S=1."""
        return (not self.enabled) or (self._mode != "cooldown")

    def record_dspark_step(self, accepted_tokens: int) -> str:
        """Record total emitted/accepted tokens (`1..5`) from one DSpark verify block and update state."""
        acc = max(1, int(accepted_tokens))
        self.dspark_blocks += 1
        self.dspark_accepted_tokens += acc
        new_ema = (1.0 - self.smoothing) * self.ema_alpha + self.smoothing * float(acc)

        if not self.enabled:
            self.ema_alpha = new_ema
            self._mode = "dspark"
            self._cooldown_remaining = 0
            return self._mode

        if self._mode == "probe":
            self.probe_attempts += 1
            if acc >= self.probe_resume_tokens:
                self.ema_alpha = max(new_ema, float(acc))
                self._mode = "dspark"
                self._cooldown_remaining = 0
                self.probe_resumes += 1
            else:
                self.ema_alpha = new_ema
                self._mode = "cooldown"
                self._cooldown_remaining = self.probe_interval
            return self._mode

        self.ema_alpha = new_ema
        if self.ema_alpha < self.bypass_threshold:
            self._mode = "cooldown"
            self._cooldown_remaining = self.probe_interval
            self.bypass_transitions += 1
        return self._mode

    def record_s1_step(self, n_tokens: int = 1) -> str:
        """Record `n_tokens` decoded via S=1 CUDA-Graph bypass and advance cooldown toward probe."""
        n = max(1, int(n_tokens))
        self.s1_bypass_tokens += n
        if self.enabled and self._mode == "cooldown":
            self._cooldown_remaining = max(0, self._cooldown_remaining - n)
            if self._cooldown_remaining == 0:
                self._mode = "probe"
        return self.mode

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "ema_alpha": round(self.ema_alpha, 3),
            "bypass_threshold": self.bypass_threshold,
            "probe_interval": self.probe_interval,
            "probe_resume_tokens": self.probe_resume_tokens,
            "cooldown_remaining": self.cooldown_remaining,
            "dspark_blocks": self.dspark_blocks,
            "dspark_accepted_tokens": self.dspark_accepted_tokens,
            "s1_bypass_tokens": self.s1_bypass_tokens,
            "bypass_transitions": self.bypass_transitions,
            "probe_attempts": self.probe_attempts,
            "probe_resumes": self.probe_resumes,
        }


def _logits_to_probs_f32(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> torch.Tensor:
    """Convert `[..., V]` logits to exact FP32 probability distributions with temperature/top-k/top-p."""
    scaled = logits.float() / max(float(temperature), 1e-5)
    orig_shape = scaled.shape
    V = int(orig_shape[-1])
    flat = scaled.reshape(-1, V)

    k_i = int(top_k)
    p_f = float(top_p)

    # Fast path when top_k is active: sort only `k_i` candidates instead of all 129,280 vocab entries!
    if 0 < k_i < V:
        top_v, top_i = torch.topk(flat, k_i, dim=-1, sorted=True)
        if 0.0 < p_f < 1.0:
            top_p_probs = torch.softmax(top_v, dim=-1)
            cum_probs = torch.cumsum(top_p_probs, dim=-1)
            remove = cum_probs > p_f
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            top_v = top_v.masked_fill(remove, -float("inf"))
        top_probs = torch.softmax(top_v, dim=-1)
        probs = torch.zeros_like(flat)
        probs.scatter_(-1, top_i, top_probs)
        return probs.reshape(orig_shape)

    if 0.0 < p_f < 1.0:
        sorted_logits, sorted_idx = torch.sort(flat, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > p_f
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
        flat = torch.empty_like(sorted_logits).scatter_(-1, sorted_idx, sorted_logits)

    probs = torch.softmax(flat, dim=-1)
    return probs.reshape(orig_shape)


def _sample_from_logits(
    logits_1d: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Exact greedy or categorical sampling from `[V]` FP32 logits."""
    if float(temperature) <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    probs = _logits_to_probs_f32(logits_1d, temperature=temperature, top_p=top_p, top_k=top_k)
    return _sample_from_probs(probs, generator=generator)


def _sample_from_probs(
    probs_1d: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Numerically safe categorical draw from a 1D non-negative FP32 probability vector."""
    p = probs_1d.float().clamp(min=0.0)
    total = float(p.sum().item())
    if not math.isfinite(total) or total <= 0.0:
        return int(probs_1d.argmax(dim=-1).item())
    p = p / total
    if generator is not None and generator.device != p.device:
        # Honor CPU generator cleanly when sampling from GPU probs
        u = float(torch.rand((), generator=generator, device=generator.device).item())
        cdf = torch.cumsum(p, dim=-1)
        idx = int(torch.searchsorted(cdf, torch.tensor(u, device=p.device, dtype=p.dtype)).item())
        return min(idx, int(p.numel()) - 1)
    return int(torch.multinomial(p, num_samples=1, generator=generator).item())


def verify_and_accept(
    target_logits_KxV: torch.Tensor,
    draft_tokens: Sequence[int],
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    draft_logits_MxV: Optional[torch.Tensor] = None,
    draft_probs_MxV: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[int], int, Optional[int]]:
    """Exact lossless speculative decoding verification (greedy & rejection sampling).

    Mathematically guaranteed to produce the exact same token distribution as running the target
    model autoregressively without speculation (Leviathan et al. 2023 / Chen et al. 2023).

    Args:
        target_logits_KxV: Target model logits of shape `[K, V]` or `[1, K, V]` from a single
            batched forward pass over `[prev_accepted_tok, d_0, ..., d_{M-1}]`, where `K = M + 1`
            (or `K >= M`). `target_logits[i]` predicts draft token `d_i` for `0 <= i < M`, and
            `target_logits[M]` predicts the bonus token when all `M` draft tokens are accepted.
        draft_tokens: Proposed draft token IDs `[d_0, ..., d_{M-1}]` (`M >= 0`).
        temperature: Sampling temperature (`<= 0.0` uses exact greedy verification).
        top_p: Nucleus sampling cutoff (applied identically to target and draft when `temperature > 0`).
        top_k: Top-k sampling cutoff (applied identically to target and draft when `temperature > 0`).
        draft_logits_MxV: Draft logits `[M, V]` (or `[>= M, V]`), required when `temperature > 0`
            unless `draft_probs_MxV` is provided.
        draft_probs_MxV: Precomputed draft probability distributions `[M, V]` for `temperature > 0`.
        generator: Optional `torch.Generator` for deterministic stochastic rejection sampling.

    Returns:
        `(accepted_tokens, n_accepted, bonus_token)`:
          - `accepted_tokens`: Prefix of `draft_tokens` accepted (`len == n_accepted`, `0 <= n_accepted <= M`).
          - `n_accepted`: Number of accepted draft tokens (`0..M`).
          - `bonus_token`: The guaranteed target correction/bonus token (`int`, or `None` only if
            `K == M` and all `M` tokens were accepted). The full tokens produced by this verify step
            are `accepted_tokens + [bonus_token]` (`n_accepted + 1` tokens), and the caller must keep
            & commit the first `n_accepted + 1` states of the target verify forward pass.
    """
    t_logits = target_logits_KxV
    if t_logits.ndim == 3:
        if int(t_logits.shape[0]) != 1:
            raise ValueError(f"verify_and_accept expects batch=1, got shape {tuple(t_logits.shape)}")
        t_logits = t_logits[0]
    if t_logits.ndim != 2:
        raise ValueError(f"Expected target_logits [K, V] or [1, K, V], got shape {tuple(target_logits_KxV.shape)}")

    K, V = int(t_logits.shape[0]), int(t_logits.shape[1])
    draft_list = [int(t) for t in draft_tokens]
    M = len(draft_list)
    if K < M or (M == 0 and K < 1):
        raise ValueError(f"target_logits rows K={K} insufficient for M={M} draft tokens")

    # Fast exact greedy verification (`temperature <= 0.0`)
    if float(temperature) <= 0.0:
        target_ids = t_logits.argmax(dim=-1).tolist()
        accepted: List[int] = []
        for i in range(M):
            t_id = int(target_ids[i])
            if t_id == draft_list[i]:
                accepted.append(t_id)
            else:
                return accepted, len(accepted), t_id
        bonus: Optional[int] = int(target_ids[M]) if K > M else None
        return accepted, M, bonus

    # Exact lossless rejection sampling (`temperature > 0.0`)
    if M == 0:
        bonus_0 = _sample_from_logits(
            t_logits[0], temperature=temperature, top_p=top_p, top_k=top_k, generator=generator
        )
        return [], 0, bonus_0

    if draft_probs_MxV is not None:
        q_probs = draft_probs_MxV[0] if draft_probs_MxV.ndim == 3 else draft_probs_MxV
        if int(q_probs.shape[0]) < M or int(q_probs.shape[1]) != V:
            raise ValueError(
                f"draft_probs_MxV shape {tuple(q_probs.shape)} incompatible with M={M}, V={V}"
            )
        q_probs = q_probs[:M].to(device=t_logits.device, dtype=torch.float32)
    elif draft_logits_MxV is not None:
        d_lg = draft_logits_MxV[0] if draft_logits_MxV.ndim == 3 else draft_logits_MxV
        if int(d_lg.shape[0]) < M or int(d_lg.shape[1]) != V:
            raise ValueError(
                f"draft_logits_MxV shape {tuple(d_lg.shape)} incompatible with M={M}, V={V}"
            )
        q_probs = _logits_to_probs_f32(
            d_lg[:M].to(device=t_logits.device), temperature=temperature, top_p=top_p, top_k=top_k
        )
    else:
        raise ValueError(
            "Lossless verification with temperature > 0 requires `draft_logits_MxV` or `draft_probs_MxV`"
        )

    p_probs = _logits_to_probs_f32(t_logits, temperature=temperature, top_p=top_p, top_k=top_k)

    accepted = []
    rand_dev = generator.device if generator is not None else torch.device("cpu")
    u_draws = torch.rand((M,), generator=generator, device=rand_dev, dtype=torch.float32).tolist()

    for i in range(M):
        tok_i = draft_list[i]
        p_i = p_probs[i]
        q_i = q_probs[i]
        p_x = float(p_i[tok_i].item())
        q_x = float(q_i[tok_i].item())
        u = float(u_draws[i])

        # Accept with probability min(1, p(x) / q(x)) without 0/0 instability
        if p_x > 0.0 and (q_x <= 0.0 or (u * q_x) <= p_x):
            accepted.append(tok_i)
            continue

        # Reject: draw replacement token from normalized residual max(0, p - q)
        residual = (p_i - q_i).clamp(min=0.0)
        res_sum = float(residual.sum().item())
        if res_sum > 1e-12:
            bonus_tok = _sample_from_probs(residual / res_sum, generator=generator)
        else:
            bonus_tok = _sample_from_probs(p_i, generator=generator)
        return accepted, len(accepted), bonus_tok

    bonus_all: Optional[int] = (
        _sample_from_probs(p_probs[M], generator=generator) if K > M else None
    )
    return accepted, M, bonus_all


# ============================================================================
# 3. ZERO-MMAP MTP ROUTED EXPERT CPU CACHE (`mtp.{0,1,2}.ffn.experts.{0..127}`)
# ============================================================================

def _dequant_mxfp4_mat_cpu(w_i8: torch.Tensor, sc_e8m0: torch.Tensor) -> torch.Tensor:
    """Exact pure-PyTorch MXFP4 (`[N, K//2]` packed E2M1FN + `[N, K//32]` UE8M0) -> FP32 `[N, K]`."""
    N, half_K = int(w_i8.shape[0]), int(w_i8.shape[1])
    K = half_K * 2
    u8 = w_i8.view(torch.uint8)
    lo = (u8 & 0x0F).long()
    hi = ((u8 >> 4) & 0x0F).long()
    vals = torch.stack((_FP4_E2M1_LUT_CPU[lo], _FP4_E2M1_LUT_CPU[hi]), dim=-1)  # [N, K//2, 2]
    vals = vals.reshape(N, K // 32, 32)
    sc_f32 = ue8m0_to_fp32(sc_e8m0).unsqueeze(-1)
    return (vals * sc_f32).reshape(N, K)


def _eval_raw_mxfp4_expert_cpu(
    raw_flat: torch.Tensor,
    x_f32: torch.Tensor,
    weights_f32: torch.Tensor,
    swiglu_limit: float = DSPARK_SWIGLU_LIMIT,
) -> torch.Tensor:
    """Exact pure-PyTorch CPU evaluation of one raw 18,800,640 B MXFP4 expert for `m` tokens.

    Used strictly as a fallback when `cpu_engine` (C++ AVX-512/AVX2 DLL) is not attached.
    """
    w1_w = raw_flat[_OFF_W1_W : _OFF_W1_W + EXPERT_W1_W_BYTES].view(torch.int8).view(D_INTER, D_HIDDEN // 2)
    w3_w = raw_flat[_OFF_W3_W : _OFF_W3_W + EXPERT_W3_W_BYTES].view(torch.int8).view(D_INTER, D_HIDDEN // 2)
    w1_s = raw_flat[_OFF_W1_S : _OFF_W1_S + EXPERT_W1_S_BYTES].view(torch.uint8).view(D_INTER, D_HIDDEN // 32)
    w3_s = raw_flat[_OFF_W3_S : _OFF_W3_S + EXPERT_W3_S_BYTES].view(torch.uint8).view(D_INTER, D_HIDDEN // 32)
    w2_w = raw_flat[_OFF_W2_W : _OFF_W2_W + EXPERT_W2_W_BYTES].view(torch.int8).view(D_HIDDEN, D_INTER // 2)
    w2_s = raw_flat[_OFF_W2_S : _OFF_W2_S + EXPERT_W2_S_BYTES].view(torch.uint8).view(D_HIDDEN, D_INTER // 32)

    w1_f = _dequant_mxfp4_mat_cpu(w1_w, w1_s)
    w3_f = _dequant_mxfp4_mat_cpu(w3_w, w3_s)
    gate = F.linear(x_f32, w1_f)
    up = F.linear(x_f32, w3_f)
    del w1_f, w3_f

    if swiglu_limit > 0.0:
        gate = torch.clamp(gate, max=float(swiglu_limit))
        up = torch.clamp(up, min=-float(swiglu_limit), max=float(swiglu_limit))
    act = (F.silu(gate) * up * weights_f32.unsqueeze(-1)).to(torch.bfloat16).float()

    w2_f = _dequant_mxfp4_mat_cpu(w2_w, w2_s)
    return F.linear(act, w2_f)


class DSparkExpertCache:
    """Strictly read-only zero-mmap CPU LRU cache for the `3 x 128 = 384` DSpark routed experts.

    Reads exact `18,800,640 B` MXFP4 expert payloads directly from `model-00044..00046-of-00048.safetensors`
    in 2 seeks per expert (ascending on-disk offset order), transcodes on-load to `Q3_G64` (`14.77 MiB`),
    `Q2_G64` (`10.55 MiB`), or repacked `MXFP4` (`17.93 MiB`) via the reentrant C++ SIMD transcoder,
    and executes multi-token (`S=5`) MoE batches with zero interference to the 40-layer backbone registry.
    """

    def __init__(
        self,
        shard_idx: DualDriveShardIndex,
        cpu_engine: Optional[Any] = None,
        expert_fmt: str = "q3_g64",
        max_cached_experts: int = 192,
        num_io_workers: int = 4,
        disk_cache_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        fmt_key = str(expert_fmt).lower().strip()
        if fmt_key not in DSPARK_EXPERT_FMT_MAP:
            raise ValueError(
                f"Unsupported DSpark expert_fmt={expert_fmt!r}; choices: {list(DSPARK_EXPERT_FMT_MAP.keys())}"
            )
        self.shard_idx = shard_idx
        self.cpu_engine = cpu_engine
        self.fmt_name: str = fmt_key if cpu_engine is not None else "mxfp4"
        self.target_fmt: int = DSPARK_EXPERT_FMT_MAP[self.fmt_name]
        self.max_cached_experts: int = max(16, int(max_cached_experts))
        self.num_io_workers: int = max(1, int(num_io_workers))
        self.disk_cache_dir: Optional[Path] = Path(disk_cache_dir) if disk_cache_dir else None
        if self.disk_cache_dir is not None:
            try:
                self.disk_cache_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                self.disk_cache_dir = None

        self._cache: OrderedDict[Tuple[int, int], Tuple[torch.Tensor, int]] = OrderedDict()
        self._slab_alloc = ZeroBloatSlabAllocator(chunk_slots=16, max_slab_slots=32)
        self._recycle_pool: List[torch.Tensor] = []
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._fh_lock = threading.Lock()
        self._all_fhs: List[Any] = []
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self.num_io_workers, thread_name_prefix="dspark_io")
            if self.num_io_workers > 1
            else None
        )
        self._closed: bool = False

        # Telemetry
        self.stat_requests: int = 0
        self.stat_hits: int = 0
        self.stat_misses: int = 0
        self.stat_disk_cache_hits: int = 0
        self.stat_live_transcodes: int = 0
        self.stat_disk_sec: float = 0.0

    def _get_fh(self, shard_name: str) -> Any:
        fhs = getattr(self._tls, "fhs", None)
        if fhs is None:
            fhs = {}
            self._tls.fhs = fhs
        fh = fhs.get(shard_name)
        if fh is None or fh.closed:
            path = self.shard_idx.resolve_shard_path(shard_name)
            fh = open(path, "rb", buffering=0)
            fhs[shard_name] = fh
            with self._fh_lock:
                self._all_fhs.append(fh)
        return fh

    def read_mtp_expert_mxfp4_into(self, stage_id: int, expert_id: int, dst_mv: memoryview) -> None:
        """Zero-mmap read of ONE `mtp.{stage_id}.ffn.experts.{expert_id}` (`18,800,640 B`) into `dst_mv`."""
        si = int(stage_id)
        ei = int(expert_id)
        if not (0 <= si < DSPARK_NUM_STAGES):
            raise ValueError(f"stage_id out of range [0, {DSPARK_NUM_STAGES}): {si}")
        if not (0 <= ei < DSPARK_NUM_ROUTED_EXPERTS):
            raise ValueError(f"expert_id out of range [0, {DSPARK_NUM_ROUTED_EXPERTS}): {ei}")
        if len(dst_mv) != EXPERT_TOTAL_BYTES:
            raise ValueError(f"dst_mv length {len(dst_mv)} != expected {EXPERT_TOTAL_BYTES}")

        prefix = f"mtp.{si}.ffn.experts.{ei}."
        m_w1 = self.shard_idx.meta[prefix + "w1.weight"]
        m_w2 = self.shard_idx.meta[prefix + "w2.weight"]
        m_w3 = self.shard_idx.meta[prefix + "w3.weight"]
        m_s1 = self.shard_idx.meta[prefix + "w1.scale"]
        m_s2 = self.shard_idx.meta[prefix + "w2.scale"]
        m_s3 = self.shard_idx.meta[prefix + "w3.scale"]

        if (
            m_w1[2] != EXPERT_W1_W_BYTES
            or m_w3[2] != EXPERT_W3_W_BYTES
            or m_s1[2] != EXPERT_W1_S_BYTES
            or m_s3[2] != EXPERT_W3_S_BYTES
            or m_w2[2] != EXPERT_W2_W_BYTES
            or m_s2[2] != EXPERT_W2_S_BYTES
        ):
            raise ValueError(
                f"Unexpected MXFP4 byte sizes for mtp.{si}.E{ei}: "
                f"w1={m_w1[2]}, w3={m_w3[2]}, s1={m_s1[2]}, s3={m_s3[2]}, w2={m_w2[2]}, s2={m_s2[2]}"
            )

        # Sort by (shard_name, file_offset) -> collapses contiguous scale/weight triples into 2 seeks!
        plan = sorted(
            (
                (m_s1, _OFF_W1_S, _OFF_W1_S + EXPERT_W1_S_BYTES, "w1.scale"),
                (m_s2, _OFF_W2_S, _OFF_W2_S + EXPERT_W2_S_BYTES, "w2.scale"),
                (m_s3, _OFF_W3_S, _OFF_W3_S + EXPERT_W3_S_BYTES, "w3.scale"),
                (m_w1, _OFF_W1_W, _OFF_W1_W + EXPERT_W1_W_BYTES, "w1.weight"),
                (m_w2, _OFF_W2_W, _OFF_W2_W + EXPERT_W2_W_BYTES, "w2.weight"),
                (m_w3, _OFF_W3_W, _OFF_W3_W + EXPERT_W3_W_BYTES, "w3.weight"),
            ),
            key=lambda item: (item[0][0], item[0][1]),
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

    def _disk_cache_path(self, stage_id: int, expert_id: int) -> Optional[Path]:
        if self.disk_cache_dir is None:
            return None
        return self.disk_cache_dir / f"mtp{int(stage_id)}_e{int(expert_id):03d}_{self.fmt_name}.bin"

    def _acquire_slot_locked(self, pinned_keys: Set[Tuple[int, int]]) -> torch.Tensor:
        if self._recycle_pool:
            return self._recycle_pool.pop()
        if len(self._cache) >= self.max_cached_experts and len(self._cache) > 0:
            victim = None
            for k in self._cache.keys():
                if k not in pinned_keys:
                    victim = k
                    break
            if victim is not None:
                vbuf, _ = self._cache.pop(victim)
                return vbuf
        return self._slab_alloc.alloc_slot(self.target_fmt)

    def _load_one(self, stage_id: int, expert_id: int, dst_buf: Optional[torch.Tensor] = None) -> Tuple[int, torch.Tensor, int]:
        expected_bytes = int(FMT_BYTES[self.target_fmt]) if self.cpu_engine is not None else EXPERT_TOTAL_BYTES
        if self.target_fmt == FMT_MXFP4_RAW:
            buf = dst_buf if (dst_buf is not None and int(dst_buf.numel()) == EXPERT_TOTAL_BYTES) else torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8)
            self.read_mtp_expert_mxfp4_into(stage_id, expert_id, memoryview(buf.numpy()))
            self.stat_disk_cache_hits += 1
            return int(expert_id), buf, FMT_MXFP4_RAW

        cpath = self._disk_cache_path(stage_id, expert_id)
        if cpath is not None and cpath.is_file():
            try:
                if cpath.stat().st_size == expected_bytes:
                    buf = dst_buf if (dst_buf is not None and int(dst_buf.numel()) == expected_bytes) else torch.empty((expected_bytes,), dtype=torch.uint8)
                    with open(cpath, "rb", buffering=0) as cfh:
                        _read_exact(cfh, memoryview(buf.numpy()), label=cpath.name)
                    self.stat_disk_cache_hits += 1
                    return int(expert_id), buf, self.target_fmt
            except Exception:
                pass

        raw = torch.empty((EXPERT_TOTAL_BYTES,), dtype=torch.uint8)
        self.read_mtp_expert_mxfp4_into(stage_id, expert_id, memoryview(raw.numpy()))
        if self.cpu_engine is not None:
            tmp_buf = self.cpu_engine.transcode_expert(raw, self.target_fmt)
            del raw
            if dst_buf is not None and int(dst_buf.numel()) == int(tmp_buf.numel()):
                dst_buf.copy_(tmp_buf)
                buf = dst_buf
                del tmp_buf
            else:
                buf = tmp_buf
            self.stat_live_transcodes += 1
            if cpath is not None and int(buf.numel()) == expected_bytes:
                try:
                    tmp = cpath.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
                    with open(tmp, "wb", buffering=0) as wfh:
                        wfh.write(memoryview(buf.numpy()))
                    os.replace(tmp, cpath)
                except Exception:
                    pass
            return int(expert_id), buf, self.target_fmt
        self.stat_live_transcodes += 1
        if dst_buf is not None and int(dst_buf.numel()) == int(raw.numel()):
            dst_buf.copy_(raw)
            del raw
            return int(expert_id), dst_buf, FMT_MXFP4
        return int(expert_id), raw, FMT_MXFP4

    def get_batch(self, stage_id: int, expert_ids: Sequence[int]) -> Dict[int, Tuple[torch.Tensor, int]]:
        """Fetch all `expert_ids` for `stage_id` into VirtualAlloc-backed CPU RAM LRU cache."""
        si = int(stage_id)
        uniq_eids = sorted({int(e) for e in expert_ids})
        pinned_keys: Set[Tuple[int, int]] = {(si, eid) for eid in uniq_eids}
        bundles: Dict[int, Tuple[torch.Tensor, int]] = {}
        missing: List[int] = []
        dst_bufs: List[torch.Tensor] = []

        with self._lock:
            for eid in uniq_eids:
                self.stat_requests += 1
                key = (si, eid)
                entry = self._cache.get(key)
                if entry is not None:
                    self._cache.move_to_end(key)
                    bundles[eid] = entry
                    self.stat_hits += 1
                else:
                    missing.append(eid)
                    self.stat_misses += 1
            for _ in missing:
                dst_bufs.append(self._acquire_slot_locked(pinned_keys))

        if missing:
            t0 = time.perf_counter()
            if self._pool is not None and len(missing) > 1:
                futs = [self._pool.submit(self._load_one, si, eid, db) for eid, db in zip(missing, dst_bufs)]
                loaded = [f.result() for f in futs]
            else:
                loaded = [self._load_one(si, eid, db) for eid, db in zip(missing, dst_bufs)]
            self.stat_disk_sec += time.perf_counter() - t0

            with self._lock:
                for eid, buf, fmt in loaded:
                    key = (si, eid)
                    while len(self._cache) >= self.max_cached_experts and len(self._cache) > 0:
                        victim = None
                        for k in self._cache.keys():
                            if k not in pinned_keys:
                                victim = k
                                break
                        if victim is None:
                            break
                        vbuf, _ = self._cache.pop(victim)
                        self._recycle_pool.append(vbuf)
                    self._cache[key] = (buf, fmt)
                    bundles[eid] = (buf, fmt)

        return bundles

    def preload_stage(self, stage_id: int) -> int:
        """Warm-preload up to `min(128, max_cached_experts)` routed experts for one DSpark stage."""
        n = min(DSPARK_NUM_ROUTED_EXPERTS, self.max_cached_experts)
        self.get_batch(int(stage_id), list(range(n)))
        return n

    def preload_all(self) -> int:
        """Warm-preload routed experts across all 3 stages up to `max_cached_experts`."""
        loaded = 0
        for si in range(DSPARK_NUM_STAGES):
            rem = self.max_cached_experts - len(self._cache)
            if rem <= 0:
                break
            n = min(DSPARK_NUM_ROUTED_EXPERTS, rem)
            self.get_batch(si, list(range(n)))
            loaded += n
        return loaded

    def run_routed_moe(
        self,
        stage_id: int,
        x_cpu_bf16: torch.Tensor,              # [S, 5120] BF16 contiguous CPU
        indices_cpu: torch.Tensor,             # [S, 3] int32/int64 CPU
        weights_cpu: torch.Tensor,             # [S, 3] float32 CPU
        out_cpu_bf16: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run routed MoE for `stage_id` on `S` tokens (`K = 3`, `128` experts, `swiglu_limit = 10.0`)."""
        S = int(x_cpu_bf16.shape[0])
        if out_cpu_bf16 is None:
            out_cpu_bf16 = torch.empty((S, D_HIDDEN), dtype=torch.bfloat16)

        idx_2d = indices_cpu.tolist()
        w_2d = weights_cpu.tolist()
        by_eid: Dict[int, List[Tuple[int, float]]] = {}
        for tok_i in range(S):
            row_e = idx_2d[tok_i]
            row_w = w_2d[tok_i]
            for k in range(len(row_e)):
                eid = int(row_e[k])
                if 0 <= eid < DSPARK_NUM_ROUTED_EXPERTS:
                    by_eid.setdefault(eid, []).append((tok_i, float(row_w[k])))

        hit_list = sorted(by_eid.keys())
        if not hit_list:
            out_cpu_bf16.zero_()
            return out_cpu_bf16

        bundles = self.get_batch(stage_id, hit_list)
        if self.cpu_engine is not None:
            saved_q2_m: Optional[int] = None
            if hasattr(self.cpu_engine, "get_q2_kernel_mode") and int(self.cpu_engine.get_q2_kernel_mode()) != 1:
                saved_q2_m = int(self.cpu_engine.get_q2_kernel_mode())
                self.cpu_engine.set_q2_kernel_mode(1)
            try:
                self.cpu_engine.run_csr_sync(
                    x_cpu_bf16.contiguous(),
                    out_cpu_bf16,
                    hit_list,
                    bundles,
                    by_eid,
                    swiglu_limit=DSPARK_SWIGLU_LIMIT,
                    beta_r_s1=0.0,
                    beta_r_s2=0.0,
                    record_stats=False,
                )
            finally:
                if saved_q2_m is not None:
                    self.cpu_engine.set_q2_kernel_mode(saved_q2_m)
            return out_cpu_bf16

        # Exact pure-PyTorch MXFP4 CPU fallback (used when no native DLL is attached)
        x_f32 = x_cpu_bf16.float()
        acc = torch.zeros((S, D_HIDDEN), dtype=torch.float32)
        for eid in hit_list:
            raw_flat, _ = bundles[eid]
            pairs = by_eid[eid]
            tids = torch.tensor([p[0] for p in pairs], dtype=torch.long)
            wts = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
            y_e = _eval_raw_mxfp4_expert_cpu(raw_flat, x_f32.index_select(0, tids), wts)
            acc.index_add_(0, tids, y_e)
        out_cpu_bf16.copy_(acc.to(torch.bfloat16))
        return out_cpu_bf16

    def cpu_nbytes(self) -> int:
        with self._lock:
            return sum(buf.numel() * buf.element_size() for buf, _ in self._cache.values())

    @property
    def num_cached(self) -> int:
        return len(self._cache)

    def reset_stats(self) -> None:
        self.stat_requests = 0
        self.stat_hits = 0
        self.stat_misses = 0
        self.stat_disk_cache_hits = 0
        self.stat_live_transcodes = 0
        self.stat_disk_sec = 0.0

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._recycle_pool.clear()
        gc.collect()
        self._slab_alloc.release_all()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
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
        self.clear()


# ============================================================================
# 4. DSPARK STAGE, MARKOV HEAD & CONFIDENCE HEAD MODULES
# ============================================================================

class DSparkStageModule:
    """One DSpark transformer stage (`mtp.{0,1,2}`) with its 128-slot sliding-window ring KV cache."""

    __slots__ = (
        "stage_id",
        "attn_norm_w",
        "ffn_norm_w",
        "q_norm_w",
        "kv_norm_w",
        "attn_sink",
        "hc_attn_fn",
        "hc_attn_base",
        "hc_attn_scale",
        "hc_ffn_fn",
        "hc_ffn_base",
        "hc_ffn_scale",
        "wq_a",
        "wkv",
        "wq_b",
        "wo_a",
        "wo_b",
        "shared_expert",
        "gate_weight",
        "gate_bias",
        "window_kv_cache",
    )

    def __init__(
        self,
        stage_id: int,
        attn_norm_w: torch.Tensor,
        ffn_norm_w: torch.Tensor,
        q_norm_w: torch.Tensor,
        kv_norm_w: torch.Tensor,
        attn_sink: torch.Tensor,
        hc_attn_fn: torch.Tensor,
        hc_attn_base: torch.Tensor,
        hc_attn_scale: torch.Tensor,
        hc_ffn_fn: torch.Tensor,
        hc_ffn_base: torch.Tensor,
        hc_ffn_scale: torch.Tensor,
        wq_a: FastFP8LinearV8,
        wkv: FastFP8LinearV8,
        wq_b: Union[FastFP8LinearV8, FastINT4G128LinearV8],
        wo_a: Union[FastFP8LinearV8, FastINT4G128LinearV8],
        wo_b: Union[FastFP8LinearV8, FastINT4G128LinearV8],
        shared_expert: GpuSharedExpertV8,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        device: torch.device,
    ) -> None:
        self.stage_id: int = int(stage_id)
        self.attn_norm_w = attn_norm_w
        self.ffn_norm_w = ffn_norm_w
        self.q_norm_w = q_norm_w
        self.kv_norm_w = kv_norm_w
        self.attn_sink = attn_sink
        self.hc_attn_fn = hc_attn_fn
        self.hc_attn_base = hc_attn_base
        self.hc_attn_scale = hc_attn_scale
        self.hc_ffn_fn = hc_ffn_fn
        self.hc_ffn_base = hc_ffn_base
        self.hc_ffn_scale = hc_ffn_scale
        self.wq_a = wq_a
        self.wkv = wkv
        self.wq_b = wq_b
        self.wo_a = wo_a
        self.wo_b = wo_b
        self.shared_expert = shared_expert
        self.gate_weight = gate_weight
        self.gate_bias = gate_bias
        # 128-slot BF16 sliding-window ring buffer (`[1, 128, 512]` = 128 KiB)
        self.window_kv_cache = torch.zeros(
            (1, DSPARK_SLIDING_WINDOW, HEAD_DIM), dtype=torch.bfloat16, device=device
        )

    def reset_cache(self) -> None:
        self.window_kv_cache.zero_()

    def write_main_kv(
        self,
        main_x: torch.Tensor,         # [1, S_keep, 5120] BF16 (already trimmed to <= 128 tail tokens)
        start_pos: int,               # global sequence position of main_x[:, 0]
        cos_slice: torch.Tensor,      # [S_keep, 32] FP32
        sin_slice: torch.Tensor,      # [S_keep, 32] FP32
    ) -> None:
        """Project `main_x` -> `kv_norm(wkv(main_x))` -> local RoPE -> FP8 1x32 round-trip -> ring write.

        Matches `DSparkAttention.forward` (`model.py:1041-1054, 1067`) bit-for-bit:
        every global position `p` lands strictly in slot `p & 127` (`p % 128`).
        """
        seqlen = int(main_x.shape[1])
        if seqlen <= 0:
            return
        kv = triton_rmsnorm(self.wkv(main_x), self.kv_norm_w, eps=RMS_NORM_EPS)
        triton_apply_interleaved_rope(kv, cos_slice, sin_slice, inverse=False, inplace=True)
        triton_fp8_act_quant_dequant_1x32(kv, inplace=True)

        win = DSPARK_SLIDING_WINDOW
        if seqlen > win:
            trim = seqlen - win
            kv = kv[:, trim:]
            start_pos = int(start_pos) + trim
            seqlen = win

        s0 = int(start_pos) & DSPARK_SW_MASK
        s1 = s0 + seqlen
        if s1 <= win:
            self.window_kv_cache[:, s0:s1].copy_(kv)
        else:
            first = win - s0
            self.window_kv_cache[:, s0:win].copy_(kv[:, :first])
            self.window_kv_cache[:, 0 : (seqlen - first)].copy_(kv[:, first:])

    def attn_forward_draft(
        self,
        x: torch.Tensor,              # [1, 5, 5120] BF16 (post attn_norm)
        cur_pos: int,                 # global position of last committed main_x (valid window = min(128, cur_pos+1))
        cos_blk: torch.Tensor,        # [5, 32] FP32 for positions cur_pos+1 .. cur_pos+5
        sin_blk: torch.Tensor,        # [5, 32] FP32
    ) -> torch.Tensor:
        """Exact `DSparkAttention` 5-token bidirectional block attention (`model.py:1056-1077`)."""
        bsz, blk_len, _ = x.shape

        # 1) Query projection + q_norm + local RoPE
        qr = triton_rmsnorm(self.wq_a(x), self.q_norm_w, eps=RMS_NORM_EPS)
        q = self.wq_b(qr).view(bsz, blk_len, N_HEADS, HEAD_DIM)
        triton_apply_interleaved_rope(q, cos_blk, sin_blk, inverse=False, inplace=True)

        # 2) Draft-block KV projection + kv_norm + local RoPE + FP8 1x32 round-trip
        kv_draft = triton_rmsnorm(self.wkv(x), self.kv_norm_w, eps=RMS_NORM_EPS)
        triton_apply_interleaved_rope(kv_draft, cos_blk, sin_blk, inverse=False, inplace=True)
        triton_fp8_act_quant_dequant_1x32(kv_draft, inplace=True)

        # 3) Concatenate valid sliding-window cache slots + 5 draft KV tokens (<= 133 total)
        n_valid = min(DSPARK_SLIDING_WINDOW, max(0, int(cur_pos) + 1))
        if n_valid > 0:
            kv_all = torch.cat([self.window_kv_cache[:, :n_valid], kv_draft], dim=1)  # [1, n_valid+5, 512]
        else:
            kv_all = kv_draft

        # 4) Exact FP32 bidirectional attention with FP32 `attn_sink` in denominator ONLY
        q_f = q.float()
        kv_f = kv_all.float()
        scores = torch.einsum("bshd,bkd->bshk", q_f, kv_f) * DSPARK_SOFTMAX_SCALE  # [1, 5, 64, K_tot]
        sink_v = self.attn_sink.float().view(1, 1, N_HEADS, 1)
        m_scores = scores.amax(dim=-1, keepdim=True)
        m_fin = torch.maximum(m_scores, sink_v)
        probs = torch.exp(scores - m_fin)
        denom = probs.sum(dim=-1, keepdim=True) + torch.exp(sink_v - m_fin)
        o = torch.einsum("bshk,bkd->bshd", probs / denom, kv_f).to(x.dtype)

        # 5) Mandatory inverse interleaved RoPE on `o[..., -64:]`
        triton_apply_interleaved_rope(o, cos_blk, sin_blk, inverse=True, inplace=True)

        # 6) Exact pre-`wo_a` FP8 1x32 activation round-trip + grouped `wo_a` + `wo_b`
        o = o.view(bsz, blk_len, O_GROUPS, -1)  # [1, 5, 8, 4096]
        triton_fp8_act_quant_dequant_1x32(o, inplace=True)
        o_a = self.wo_a(o)                      # [1, 5, 8192]
        return self.wo_b(o_a)                   # [1, 5, 5120]

    def gpu_nbytes(self) -> int:
        tot = 0
        for mod in (self.wq_a, self.wkv, self.wq_b, self.wo_a, self.wo_b, self.shared_expert):
            if _module_is_cuda(mod):
                tot += mod.nbytes
        for t in (
            self.attn_norm_w,
            self.ffn_norm_w,
            self.q_norm_w,
            self.kv_norm_w,
            self.attn_sink,
            self.hc_attn_fn,
            self.hc_attn_base,
            self.hc_attn_scale,
            self.hc_ffn_fn,
            self.hc_ffn_base,
            self.hc_ffn_scale,
            self.gate_weight,
            self.gate_bias,
            self.window_kv_cache,
        ):
            if isinstance(t, torch.Tensor) and t.is_cuda:
                tot += t.numel() * t.element_size()
        return tot

    def cpu_nbytes(self) -> int:
        tot = 0
        for mod in (self.wq_a, self.wkv, self.wq_b, self.wo_a, self.wo_b, self.shared_expert):
            if not _module_is_cuda(mod):
                tot += mod.nbytes
        for t in (
            self.attn_norm_w,
            self.ffn_norm_w,
            self.q_norm_w,
            self.kv_norm_w,
            self.attn_sink,
            self.hc_attn_fn,
            self.hc_attn_base,
            self.hc_attn_scale,
            self.hc_ffn_fn,
            self.hc_ffn_base,
            self.hc_ffn_scale,
            self.gate_weight,
            self.gate_bias,
            self.window_kv_cache,
        ):
            if isinstance(t, torch.Tensor) and not t.is_cuda:
                tot += t.numel() * t.element_size()
        return tot


class DSparkMarkovHeadModule:
    """Memory-budgeted `mtp.2.markov_head` (`vocab=129280, rank=256`).

    - `embed.weight` (`[129280, 256]` BF16 = `63.125 MiB`) stays in CPU RAM (0 MiB GPU VRAM;
      only 512 bytes fetched per sequential step!).
    - `head.weight` (`[129280, 256]`):
        * `"gpu_int8"` (default on CUDA): INT8 g128 on GPU (`32.05 MiB` VRAM, direct FP32 Triton GEMV!)
        * `"cpu_bf16"`: BF16 in CPU RAM (`0 MiB` GPU VRAM, `63.125 MiB` CPU RAM)
        * `"gpu_bf16"`: BF16 on GPU (`63.125 MiB` GPU VRAM, exact reference)
    """

    def __init__(
        self,
        embed_cpu: torch.Tensor,         # [129280, 256] BF16 CPU
        head_w_cpu: torch.Tensor,        # [129280, 256] BF16 CPU
        device: torch.device,
        head_mode: str = "gpu_int8",
    ) -> None:
        self.device = torch.device(device)
        mode = str(head_mode).lower().strip()
        if mode not in ("gpu_int8", "cpu_bf16", "gpu_bf16"):
            raise ValueError(f"Unsupported markov_head mode={head_mode!r}; expected gpu_int8|cpu_bf16|gpu_bf16")
        if self.device.type != "cuda" and mode == "gpu_bf16":
            mode = "cpu_bf16"
        self.head_mode: str = mode
        self.vocab_size: int = int(embed_cpu.shape[0])
        self.rank: int = int(embed_cpu.shape[1])

        self.embed_cpu: torch.Tensor = embed_cpu.detach().cpu().to(torch.bfloat16).contiguous()
        self.head_wq: Optional[torch.Tensor] = None
        self.head_sc: Optional[torch.Tensor] = None
        self.head_bf16_gpu: Optional[torch.Tensor] = None
        self.head_bf16_cpu: Optional[torch.Tensor] = None

        if mode == "gpu_int8":
            wq, sc = quantize_weight_int8_g128(head_w_cpu, device=self.device)
            self.head_wq = wq
            self.head_sc = sc
        elif mode == "gpu_bf16":
            self.head_bf16_gpu = head_w_cpu.to(device=self.device, dtype=torch.bfloat16).contiguous()
        else:
            self.head_bf16_cpu = head_w_cpu.detach().cpu().to(torch.bfloat16).contiguous()

    def lookup_embed(self, token_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lookup `(embed_cpu [256] BF16, embed_dev [256] BF16)` with zero GPU table overhead."""
        emb_cpu = self.embed_cpu[int(token_id)]
        emb_dev = emb_cpu.to(self.device, non_blocking=(self.device.type == "cuda"))
        return emb_cpu, emb_dev

    def project_logits(
        self,
        emb_cpu: torch.Tensor,
        emb_dev: torch.Tensor,
        out_logits_f32: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project `[256]` Markov embedding -> `[V]` FP32 logit bias."""
        if out_logits_f32 is None:
            out_logits_f32 = torch.empty((self.vocab_size,), dtype=torch.float32, device=self.device)

        if self.head_mode == "gpu_int8":
            assert self.head_wq is not None and self.head_sc is not None
            if self.device.type == "cuda":
                run_int8_g128_gemv_s1(
                    emb_dev.contiguous(),
                    self.head_wq,
                    self.head_sc,
                    block_n=16,
                    num_warps=4,
                    out=out_logits_f32,
                )
            else:
                chunk = 8192
                emb_f = emb_cpu.float().unsqueeze(0)
                for r0 in range(0, self.vocab_size, chunk):
                    r1 = min(self.vocab_size, r0 + chunk)
                    w_f = dequant_int8_g128_to_fp32(self.head_wq[r0:r1], self.head_sc[r0:r1])
                    out_logits_f32[r0:r1].copy_(F.linear(emb_f, w_f).squeeze(0))
        elif self.head_mode == "gpu_bf16":
            assert self.head_bf16_gpu is not None
            chunk = 16384
            emb_f = emb_dev.float().unsqueeze(0)
            for r0 in range(0, self.vocab_size, chunk):
                r1 = min(self.vocab_size, r0 + chunk)
                out_logits_f32[r0:r1].copy_(F.linear(emb_f, self.head_bf16_gpu[r0:r1].float()).squeeze(0))
        else:
            assert self.head_bf16_cpu is not None
            chunk = 8192
            emb_f = emb_cpu.float().unsqueeze(0)
            tmp_cpu = torch.empty((self.vocab_size,), dtype=torch.float32)
            for r0 in range(0, self.vocab_size, chunk):
                r1 = min(self.vocab_size, r0 + chunk)
                tmp_cpu[r0:r1].copy_(F.linear(emb_f, self.head_bf16_cpu[r0:r1].float()).squeeze(0))
            out_logits_f32.copy_(tmp_cpu, non_blocking=(self.device.type == "cuda"))

        return out_logits_f32

    def forward_token(
        self,
        token_id: int,
        out_logits_f32: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(logits_bias_f32 [V], markov_embed_bf16 [256])` on `self.device`."""
        emb_cpu, emb_dev = self.lookup_embed(token_id)
        out = self.project_logits(emb_cpu, emb_dev, out_logits_f32=out_logits_f32)
        return out, emb_dev

    def gpu_nbytes(self) -> int:
        tot = 0
        for t in (self.head_wq, self.head_sc, self.head_bf16_gpu):
            if isinstance(t, torch.Tensor) and t.is_cuda:
                tot += t.numel() * t.element_size()
        return tot

    def cpu_nbytes(self) -> int:
        tot = self.embed_cpu.numel() * self.embed_cpu.element_size()
        for t in (self.head_wq, self.head_sc, self.head_bf16_cpu):
            if isinstance(t, torch.Tensor) and not t.is_cuda:
                tot += t.numel() * t.element_size()
        return tot


class DSparkConfidenceHeadModule:
    """Exact FP32 `mtp.2.confidence_head` (`[1, 5376]` = `5120 + 256`, `model.py:1092-1100`)."""

    def __init__(self, proj_weight: torch.Tensor, device: torch.device) -> None:
        # Checkpoint stores BF16 [1, 5376]; promoted to FP32 to match `model.py:1095-1096`.
        w_f32 = proj_weight.to(device=device, dtype=torch.float32).contiguous()
        if tuple(w_f32.shape) != (1, DSPARK_CONF_IN_DIM):
            raise ValueError(
                f"Expected confidence_head.proj.weight shape (1, {DSPARK_CONF_IN_DIM}), got {tuple(w_f32.shape)}"
            )
        self.proj_w: torch.Tensor = w_f32
        self._w_hidden: torch.Tensor = w_f32[0, :D_HIDDEN].contiguous()
        self._w_markov: torch.Tensor = w_f32[0, D_HIDDEN:].contiguous()

    def forward_step(self, hidden_1d: torch.Tensor, markov_embed_1d: torch.Tensor) -> torch.Tensor:
        """Compute exact FP32 scalar confidence logit for one position from pre-norm `x` and `markov_embed`."""
        return torch.dot(hidden_1d.float(), self._w_hidden) + torch.dot(markov_embed_1d.float(), self._w_markov)

    def forward_batch(self, hidden: torch.Tensor, markov_embeds: torch.Tensor) -> torch.Tensor:
        """Compute exact FP32 `[..., S]` confidence logits from `cat([hidden, markov_embeds], -1)`."""
        cat = torch.cat([hidden.float(), markov_embeds.float()], dim=-1)
        return F.linear(cat, self.proj_w).squeeze(-1)

    def gpu_nbytes(self) -> int:
        return self.proj_w.numel() * self.proj_w.element_size() if self.proj_w.is_cuda else 0

    def cpu_nbytes(self) -> int:
        return self.proj_w.numel() * self.proj_w.element_size() if not self.proj_w.is_cuda else 0


# ============================================================================
# 5. INTERNAL HELPERS (SHAPE NORMALIZATION, LINEAR BUILDERS, ROPE SLICES)
# ============================================================================

def _module_is_cuda(mod: Any) -> bool:
    for buf in mod.buffers():
        return bool(buf.is_cuda)
    for par in mod.parameters():
        return bool(par.is_cuda)
    return False


def _normalize_main_hidden(
    main_h37_38_39: Union[torch.Tensor, Sequence[torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    """Normalize L37/38/39 tapped hidden states into `[1, S, 15360]` BF16 on `device`.

    Accepts:
      - Pre-concatenated `[1, S, 15360]`, `[S, 15360]`, or `[15360]` tensor
      - 3-element tuple/list `[h37, h38, h39]` where each item is `[1, S, 5120]`, `[S, 5120]`,
        `[5120]`, or raw 4-stream HC `[1, S, 4, 5120]` (automatically `.mean(dim=2)` averaged!).
    """
    if isinstance(main_h37_38_39, (tuple, list)):
        if len(main_h37_38_39) != len(DSPARK_TARGET_LAYER_IDS):
            raise ValueError(
                f"Expected {len(DSPARK_TARGET_LAYER_IDS)} tapped layers (L37, L38, L39), got {len(main_h37_38_39)}"
            )
        parts: List[torch.Tensor] = []
        for idx, t in enumerate(main_h37_38_39):
            if t.ndim == 4 and int(t.shape[2]) == HC_MULT and int(t.shape[3]) == D_HIDDEN:
                t = t.mean(dim=2)
            elif t.ndim == 3 and int(t.shape[1]) == HC_MULT and int(t.shape[2]) == D_HIDDEN:
                t = t.mean(dim=1).unsqueeze(0)
            elif t.ndim == 2 and int(t.shape[1]) == D_HIDDEN:
                t = t.unsqueeze(0)
            elif t.ndim == 1 and int(t.shape[0]) == D_HIDDEN:
                t = t.view(1, 1, D_HIDDEN)
            elif not (t.ndim == 3 and int(t.shape[0]) == 1 and int(t.shape[2]) == D_HIDDEN):
                raise ValueError(f"Unsupported tapped hidden[{idx}] shape {tuple(t.shape)}")
            parts.append(t.to(device=device, dtype=torch.bfloat16))
        return torch.cat(parts, dim=-1).contiguous()

    t = main_h37_38_39
    if t.ndim == 1 and int(t.shape[0]) == DSPARK_MAIN_IN_DIM:
        t = t.view(1, 1, DSPARK_MAIN_IN_DIM)
    elif t.ndim == 2 and int(t.shape[1]) == DSPARK_MAIN_IN_DIM:
        t = t.unsqueeze(0)
    elif not (t.ndim == 3 and int(t.shape[0]) == 1 and int(t.shape[2]) == DSPARK_MAIN_IN_DIM):
        raise ValueError(
            f"Expected main_h37_38_39 shape [1, S, {DSPARK_MAIN_IN_DIM}], [S, {DSPARK_MAIN_IN_DIM}], "
            f"or [{DSPARK_MAIN_IN_DIM}], got {tuple(t.shape)}"
        )
    return t.to(device=device, dtype=torch.bfloat16).contiguous()


def _load_fp8_or_int4_linear(
    shard_idx: DualDriveShardIndex,
    w_key: str,
    s_key: str,
    mode: str,
    device: torch.device,
    n_groups: int = 1,
    cfg_key: Optional[str] = None,
) -> Union[FastFP8LinearV8, FastINT4G128LinearV8]:
    w = shard_idx.read_tensor(w_key)
    s = shard_idx.read_tensor(s_key)
    if mode == "fp8":
        bn, nw = DEFAULT_FP8_CFGS.get(cfg_key or "", (16, 4))
        mod: Union[FastFP8LinearV8, FastINT4G128LinearV8] = FastFP8LinearV8(
            w.to(device), s.to(device), n_groups=n_groups, block_n=bn, num_warps=nw
        )
    elif mode == "int4":
        bn, nw = DEFAULT_INT4_CFGS.get(cfg_key or "", (16, 4))
        mod = FastINT4G128LinearV8.from_fp8(
            w, s, n_groups=n_groups, symmetric=False, device=device, block_n=bn, num_warps=nw
        )
    else:
        raise ValueError(f"Unsupported linear quantization mode {mode!r}; expected 'fp8' or 'int4'")
    del w, s
    return mod


# ============================================================================
# 6. PRODUCTION V4.1 DSPARK 5-TOKEN BLOCK DRAFTER (`V41DSparkDrafter`)
# ============================================================================

class V41DSparkDrafter:
    """Production 3-layer DeepSeek-V4.1-Flash DSpark 5-token block drafter (`mtp.0..2`).

    Designed for drop-in speculative decoding integration with `ElasticV41MoERunner`:
      - `seed_prefill(main_h37_38_39, start_pos=0)`: seeds all 3 stages' 128-slot sliding-window
        KV ring caches from backbone `L37/38/39` `h.mean(2)` states (`O(1)` tail-128 compute!).
      - `commit_accepted(main_h37_38_39_accepted, start_pos)`: commits all `k in 1..5` accepted
        target states from a multi-token verify pass into all 3 stages' ring caches cleanly.
      - `draft_block(accepted_tok_id, last_main_h37_38_39, cur_pos, conf_threshold=0.5, max_draft=4)`:
        1-pass 5-token block draft -> `(draft_tokens, confidences)` with exact bidirectional window
        attention, pipelined 4-stream HC, CPU routed MoE (`128E, K=3`), GPU shared experts,
        shared backbone `lm_head`, sequential `markov_head`, and FP32 `confidence_head`.
      - `verify_and_accept(target_logits_KxV, draft_tokens, temperature=0.0, ...)`:
        100% lossless greedy & rejection-sampling verification -> `(accepted_tokens, n_accepted, bonus_token)`.
    """

    def __init__(
        self,
        shard_idx: DualDriveShardIndex,
        embed: Union[CPUShadowEmbedding, Callable[[torch.Tensor], torch.Tensor]],
        lm_head: Union[nn.Module, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]],
        main_proj: Union[FastFP8LinearV8, FastINT4G128LinearV8],
        main_norm_w: torch.Tensor,
        stages: List[DSparkStageModule],
        mtp2_norm_w: torch.Tensor,
        markov_head: DSparkMarkovHeadModule,
        confidence_head: DSparkConfidenceHeadModule,
        expert_cache: DSparkExpertCache,
        device: torch.device,
        diet_preset: str = "diet_balanced",
        rope_local: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        if len(stages) != DSPARK_NUM_STAGES:
            raise ValueError(f"Expected {DSPARK_NUM_STAGES} DSpark stages, got {len(stages)}")
        self.shard_idx = shard_idx
        self.embed = embed
        self.lm_head = lm_head
        self.main_proj = main_proj
        self.main_norm_w = main_norm_w
        self.stages: List[DSparkStageModule] = list(stages)
        self.mtp2_norm_w = mtp2_norm_w
        self.markov_head = markov_head
        self.confidence_head = confidence_head
        self.expert_cache = expert_cache
        self.device = torch.device(device)
        self.diet_preset: str = str(diet_preset)

        self.block_size: int = DSPARK_BLOCK_SIZE
        self.noise_token_id: int = DSPARK_NOISE_TOKEN_ID
        self.target_layer_ids: Tuple[int, int, int] = DSPARK_TARGET_LAYER_IDS
        self.sliding_window: int = DSPARK_SLIDING_WINDOW

        # Zero-VRAM local RoPE base frequencies (`theta = 10000.0`, NO YaRN -> 128 B!)
        # Optionally borrows runner's precomputed `("local")` `(cos, sin)` when within bounds.
        self._borrowed_rope_local: Optional[Tuple[torch.Tensor, torch.Tensor]] = rope_local
        self._rope_inv_freq = (
            1.0
            / (
                DSPARK_ROPE_THETA
                ** (torch.arange(0, QK_ROPE_DIM, 2, dtype=torch.float32, device=self.device) / float(QK_ROPE_DIM))
            )
        ).contiguous()

        # Reusable small scratch buffers (zero runtime heap churn during drafting)
        pin_cpu = self.device.type == "cuda"
        self._draft_ids_cpu = torch.full((1, DSPARK_BLOCK_SIZE), DSPARK_NOISE_TOKEN_ID, dtype=torch.long)
        self._routed_x_cpu = torch.empty((DSPARK_BLOCK_SIZE, D_HIDDEN), dtype=torch.bfloat16, pin_memory=pin_cpu)
        self._routed_out_cpu = torch.empty((DSPARK_BLOCK_SIZE, D_HIDDEN), dtype=torch.bfloat16, pin_memory=pin_cpu)
        self._markov_bias_f32 = torch.empty((VOCAB_SIZE,), dtype=torch.float32, device=self.device)

        # Runtime sequence & telemetry state
        self.cache_len: int = 0
        self.last_draft_logits: Optional[torch.Tensor] = None
        self.stat_draft_calls: int = 0
        self.stat_tokens_drafted: int = 0
        self.stat_draft_sec: float = 0.0
        self.stat_commit_calls: int = 0
        self.stat_commit_tokens: int = 0
        self._closed: bool = False

    # ------------------------------------------------------------------------
    # CONSTRUCTORS
    # ------------------------------------------------------------------------

    @classmethod
    def from_shard_index(
        cls,
        shard_idx: DualDriveShardIndex,
        embed: Union[CPUShadowEmbedding, Callable[[torch.Tensor], torch.Tensor]],
        lm_head: Union[nn.Module, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]],
        cpu_engine: Optional[Any] = None,
        device: Optional[Union[torch.device, str]] = None,
        diet_preset: str = "diet_balanced",
        expert_fmt: str = "q3_g64",
        max_cached_experts: int = 192,
        num_io_workers: int = 4,
        rope_local: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        disk_cache_dir: Optional[Union[str, Path]] = None,
    ) -> "V41DSparkDrafter":
        """Strictly read-only zero-mmap loader for `mtp.0`, `mtp.1`, `mtp.2` from `DualDriveShardIndex`."""
        preset = str(diet_preset).lower().strip()
        if preset not in DSPARK_DIET_PRESETS:
            raise ValueError(
                f"Unknown DSpark diet_preset={diet_preset!r}; choices: {list(DSPARK_DIET_PRESETS.keys())}"
            )
        plan = DSPARK_DIET_PRESETS[preset]

        if device is None:
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)

        # Validate presence of MTP tensors before allocating
        for required_key in (
            "mtp.0.main_proj.weight",
            "mtp.0.main_norm.weight",
            "mtp.2.norm.weight",
            "mtp.2.markov_head.embed.weight",
            "mtp.2.markov_head.head.weight",
            "mtp.2.confidence_head.proj.weight",
        ):
            if not shard_idx.has_tensor(required_key):
                raise KeyError(
                    f"Checkpoint shard index is missing required DSpark tensor {required_key!r}"
                )

        # 1) Stage-0 main hidden fusion (`[5120, 15360]` FP8 or INT4 + RMSNorm `[5120]`)
        main_proj = _load_fp8_or_int4_linear(
            shard_idx,
            "mtp.0.main_proj.weight",
            "mtp.0.main_proj.scale",
            mode=plan["main_proj"],
            device=dev,
            n_groups=1,
            cfg_key="o_b_proj",
        )
        main_norm_w = (
            shard_idx.read_tensor("mtp.0.main_norm.weight").to(device=dev, dtype=torch.bfloat16).contiguous()
        )

        # 2) Sequential loading of `mtp.0`, `mtp.1`, `mtp.2` (frees host temps per stage)
        stages: List[DSparkStageModule] = []
        for si in range(DSPARK_NUM_STAGES):
            pfx = f"mtp.{si}."
            attn_norm_w = shard_idx.read_tensor(pfx + "attn_norm.weight").to(device=dev, dtype=torch.bfloat16).contiguous()
            ffn_norm_w = shard_idx.read_tensor(pfx + "ffn_norm.weight").to(device=dev, dtype=torch.bfloat16).contiguous()
            q_norm_w = shard_idx.read_tensor(pfx + "attn.q_norm.weight").to(device=dev, dtype=torch.bfloat16).contiguous()
            kv_norm_w = shard_idx.read_tensor(pfx + "attn.kv_norm.weight").to(device=dev, dtype=torch.bfloat16).contiguous()
            attn_sink = shard_idx.read_tensor(pfx + "attn.attn_sink").to(device=dev, dtype=torch.float32).contiguous()

            hc_attn_fn = shard_idx.read_tensor(pfx + "hc_attn_fn").to(device=dev, dtype=torch.float32).contiguous()
            hc_attn_base = shard_idx.read_tensor(pfx + "hc_attn_base").to(device=dev, dtype=torch.float32).contiguous()
            hc_attn_scale = shard_idx.read_tensor(pfx + "hc_attn_scale").to(device=dev, dtype=torch.float32).contiguous()
            hc_ffn_fn = shard_idx.read_tensor(pfx + "hc_ffn_fn").to(device=dev, dtype=torch.float32).contiguous()
            hc_ffn_base = shard_idx.read_tensor(pfx + "hc_ffn_base").to(device=dev, dtype=torch.float32).contiguous()
            hc_ffn_scale = shard_idx.read_tensor(pfx + "hc_ffn_scale").to(device=dev, dtype=torch.float32).contiguous()

            # Keep `wq_a` and `wkv` separate native FP8 (exact same 8.76 MiB as fused, 3.5x less work on main_x!)
            wq_a = _load_fp8_or_int4_linear(
                shard_idx, pfx + "attn.wq_a.weight", pfx + "attn.wq_a.scale",
                mode="fp8", device=dev, n_groups=1, cfg_key="q_a_proj",
            )
            wkv = _load_fp8_or_int4_linear(
                shard_idx, pfx + "attn.wkv.weight", pfx + "attn.wkv.scale",
                mode="fp8", device=dev, n_groups=1, cfg_key="kv_proj",
            )
            assert isinstance(wq_a, FastFP8LinearV8) and isinstance(wkv, FastFP8LinearV8)

            wq_b = _load_fp8_or_int4_linear(
                shard_idx, pfx + "attn.wq_b.weight", pfx + "attn.wq_b.scale",
                mode=plan["wq_b"], device=dev, n_groups=1, cfg_key="q_b_proj",
            )
            wo_a = _load_fp8_or_int4_linear(
                shard_idx, pfx + "attn.wo_a.weight", pfx + "attn.wo_a.scale",
                mode=plan["wo_a"], device=dev, n_groups=O_GROUPS, cfg_key="o_a_proj",
            )
            wo_b = _load_fp8_or_int4_linear(
                shard_idx, pfx + "attn.wo_b.weight", pfx + "attn.wo_b.scale",
                mode=plan["wo_b"], device=dev, n_groups=1, cfg_key="o_b_proj",
            )

            sw1_w = shard_idx.read_tensor(pfx + "ffn.shared_experts.w1.weight")
            sw1_s = shard_idx.read_tensor(pfx + "ffn.shared_experts.w1.scale")
            sw3_w = shard_idx.read_tensor(pfx + "ffn.shared_experts.w3.weight")
            sw3_s = shard_idx.read_tensor(pfx + "ffn.shared_experts.w3.scale")
            sw2_w = shard_idx.read_tensor(pfx + "ffn.shared_experts.w2.weight")
            sw2_s = shard_idx.read_tensor(pfx + "ffn.shared_experts.w2.scale")
            shared_expert = GpuSharedExpertV8(
                w1_w=sw1_w, w1_s=sw1_s,
                w3_w=sw3_w, w3_s=sw3_s,
                w2_w=sw2_w, w2_s=sw2_s,
                device=dev,
                mode=plan["shared"],
                swiglu_limit=DSPARK_SWIGLU_LIMIT,
            )
            del sw1_w, sw1_s, sw3_w, sw3_s, sw2_w, sw2_s

            gate_w = shard_idx.read_tensor(pfx + "ffn.gate.weight").to(device=dev, dtype=torch.bfloat16).contiguous()
            gate_b = shard_idx.read_tensor(pfx + "ffn.gate.bias").to(device=dev, dtype=torch.float32).contiguous()

            stages.append(
                DSparkStageModule(
                    stage_id=si,
                    attn_norm_w=attn_norm_w,
                    ffn_norm_w=ffn_norm_w,
                    q_norm_w=q_norm_w,
                    kv_norm_w=kv_norm_w,
                    attn_sink=attn_sink,
                    hc_attn_fn=hc_attn_fn,
                    hc_attn_base=hc_attn_base,
                    hc_attn_scale=hc_attn_scale,
                    hc_ffn_fn=hc_ffn_fn,
                    hc_ffn_base=hc_ffn_base,
                    hc_ffn_scale=hc_ffn_scale,
                    wq_a=wq_a,
                    wkv=wkv,
                    wq_b=wq_b,
                    wo_a=wo_a,
                    wo_b=wo_b,
                    shared_expert=shared_expert,
                    gate_weight=gate_w,
                    gate_bias=gate_b,
                    device=dev,
                )
            )
            gc.collect()

        # 3) Stage-2 output heads (`norm`, `markov_head`, `confidence_head`)
        mtp2_norm_w = shard_idx.read_tensor("mtp.2.norm.weight").to(device=dev, dtype=torch.bfloat16).contiguous()
        mk_emb_cpu = shard_idx.read_tensor("mtp.2.markov_head.embed.weight")
        mk_head_cpu = shard_idx.read_tensor("mtp.2.markov_head.head.weight")
        markov_head = DSparkMarkovHeadModule(
            embed_cpu=mk_emb_cpu,
            head_w_cpu=mk_head_cpu,
            device=dev,
            head_mode=plan["markov_head"],
        )
        del mk_emb_cpu, mk_head_cpu

        conf_w = shard_idx.read_tensor("mtp.2.confidence_head.proj.weight")
        confidence_head = DSparkConfidenceHeadModule(conf_w, device=dev)
        del conf_w

        # 4) Lazy CPU LRU cache for `3 x 128` MXFP4 routed experts (with optional zero-transcode disk cache)
        expert_cache = DSparkExpertCache(
            shard_idx=shard_idx,
            cpu_engine=cpu_engine,
            expert_fmt=expert_fmt,
            max_cached_experts=max_cached_experts,
            num_io_workers=num_io_workers,
            disk_cache_dir=disk_cache_dir,
        )

        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        return cls(
            shard_idx=shard_idx,
            embed=embed,
            lm_head=lm_head,
            main_proj=main_proj,
            main_norm_w=main_norm_w,
            stages=stages,
            mtp2_norm_w=mtp2_norm_w,
            markov_head=markov_head,
            confidence_head=confidence_head,
            expert_cache=expert_cache,
            device=dev,
            diet_preset=preset,
            rope_local=rope_local,
        )

    @classmethod
    def from_runner(
        cls,
        runner: Any,
        diet_preset: str = "diet_balanced",
        expert_fmt: str = "q3_g64",
        max_cached_experts: int = 192,
        num_io_workers: int = 4,
        disk_cache_dir: Optional[Union[str, Path]] = None,
    ) -> "V41DSparkDrafter":
        """One-line integration constructor sharing `shard_idx`, `embed`, `lm_head`, `cpu_engine`,
        local non-YaRN RoPE tables, and zero-transcode cache_dir directly from an `ElasticV41MoERunner`."""
        lm_head = getattr(runner, "lm_head_mixed", None)
        if lm_head is None:
            lm_head = getattr(runner, "lm_head_bf16_cpu", None)
        if lm_head is None:
            raise ValueError("Runner exposes neither `lm_head_mixed` nor `lm_head_bf16_cpu`")

        rope_local: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        rc = getattr(runner, "rope_cos", None)
        rs = getattr(runner, "rope_sin", None)
        if isinstance(rc, dict) and isinstance(rs, dict) and "local" in rc and "local" in rs:
            rope_local = (rc["local"], rs["local"])

        eff_disk_cache = disk_cache_dir
        if eff_disk_cache is None:
            ec = getattr(runner, "expert_cache", None)
            ds = getattr(ec, "disk_store", None) if ec is not None else None
            cdir = getattr(ds, "cache_dir", None) if ds is not None else None
            if cdir:
                eff_disk_cache = Path(cdir) / "dspark_cache"

        return cls.from_shard_index(
            shard_idx=runner.shard_idx,
            embed=runner.embed,
            lm_head=lm_head,
            cpu_engine=getattr(runner, "cpu_engine", None),
            device=runner.gpu,
            diet_preset=diet_preset,
            expert_fmt=expert_fmt,
            max_cached_experts=max_cached_experts,
            num_io_workers=num_io_workers,
            rope_local=rope_local,
            disk_cache_dir=eff_disk_cache,
        )

    # ------------------------------------------------------------------------
    # INTERNAL COMPUTE HELPERS
    # ------------------------------------------------------------------------

    def _get_local_rope_slice(self, start_pos: int, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact non-YaRN local interleaved RoPE `(cos, sin)` (`[length, 32]` FP32, `theta=10000.0`)."""
        p0 = int(start_pos)
        p1 = p0 + int(length)
        if self._borrowed_rope_local is not None:
            cos_tbl, sin_tbl = self._borrowed_rope_local
            if p0 >= 0 and p1 <= int(cos_tbl.shape[0]) and cos_tbl.device == self.device:
                return cos_tbl[p0:p1], sin_tbl[p0:p1]
        pos = torch.arange(p0, p1, dtype=torch.float32, device=self.device)
        angles = torch.outer(pos, self._rope_inv_freq)
        return torch.cos(angles).contiguous(), torch.sin(angles).contiguous()

    def _project_main_x(self, main_hidden: torch.Tensor) -> torch.Tensor:
        """Compute `main_x = main_norm(main_proj(main_hidden))` (`[1, S, 15360] -> [1, S, 5120]` BF16)."""
        proj = self.main_proj(main_hidden)
        return triton_rmsnorm(proj, self.main_norm_w, eps=RMS_NORM_EPS)

    def _commit_states_internal(
        self,
        main_h37_38_39: Union[torch.Tensor, Sequence[torch.Tensor]],
        start_pos: int,
    ) -> int:
        """Project and write main-model hidden states into all 3 stages' 128-slot ring KV caches.

        Because DSpark has `compress_ratio == 0` (pure 128-token sliding window), any tokens older
        than `end_pos - 128` are immediately overwritten and never read — slicing to the trailing
        `min(S, 128)` tokens yields bit-identical KV states in `O(1)` time even on 1M-token prompts!
        """
        mh = _normalize_main_hidden(main_h37_38_39, self.device)
        seqlen = int(mh.shape[1])
        if seqlen <= 0:
            return self.cache_len

        end_pos = int(start_pos) + seqlen
        win = DSPARK_SLIDING_WINDOW
        if seqlen > win:
            trim = seqlen - win
            mh = mh[:, trim:].contiguous()
            eff_start = int(start_pos) + trim
            eff_len = win
        else:
            eff_start = int(start_pos)
            eff_len = seqlen

        main_x = self._project_main_x(mh)
        cos_s, sin_s = self._get_local_rope_slice(eff_start, eff_len)
        for st in self.stages:
            st.write_main_kv(main_x, eff_start, cos_s, sin_s)

        self.cache_len = max(self.cache_len, end_pos) if int(start_pos) > 0 else end_pos
        self.stat_commit_calls += 1
        self.stat_commit_tokens += seqlen
        return self.cache_len

    def _run_lm_head(self, x_normed: torch.Tensor) -> torch.Tensor:
        """Run shared backbone `lm_head` on `[1, S, 5120]` BF16 -> `[1, S, 129280]` FP32 logits."""
        if isinstance(self.lm_head, torch.Tensor):
            w = self.lm_head
            x2d = x_normed.reshape(-1, D_HIDDEN).to(device=w.device, dtype=torch.float32)
            S = int(x2d.shape[0])
            V = int(w.shape[0])
            out = torch.empty((S, V), dtype=torch.float32, device=w.device)
            chunk = 8192
            for r0 in range(0, V, chunk):
                r1 = min(V, r0 + chunk)
                out[:, r0:r1] = F.linear(x2d, w[r0:r1].float())
            return out.view(*x_normed.shape[:-1], V).to(device=self.device, dtype=torch.float32)

        logits = self.lm_head(x_normed)
        return logits.to(device=self.device, dtype=torch.float32)

    # ------------------------------------------------------------------------
    # PUBLIC SPECULATIVE DECODING API
    # ------------------------------------------------------------------------

    @torch.no_grad()
    def seed_prefill(
        self,
        main_h37_38_39: Union[torch.Tensor, Sequence[torch.Tensor]],
        start_pos: int = 0,
    ) -> int:
        """Seed all 3 DSpark stages' 128-slot sliding-window KV caches from backbone prefill states.

        Supports both full-prompt prefill (`start_pos=0`) and chunked prefill (`start_pos=0, 128, ...`).
        When `start_pos == 0`, clears existing ring caches before writing.

        Args:
            main_h37_38_39: Concatenated `[1, S, 15360]` (or `[S, 15360]`) tensor of
                `cat([h_L37.mean(2), h_L38.mean(2), h_L39.mean(2)], -1)`, OR a 3-tuple `(h37, h38, h39)`.
            start_pos: Global token position of `main_h37_38_39[:, 0]` (default `0`).

        Returns:
            Updated committed cache length (`start_pos + S`).
        """
        if int(start_pos) == 0:
            self.reset()
        return self._commit_states_internal(main_h37_38_39, start_pos=int(start_pos))

    @torch.no_grad()
    def commit_accepted(
        self,
        main_h37_38_39_accepted: Union[torch.Tensor, Sequence[torch.Tensor]],
        start_pos: int,
    ) -> int:
        """Commit ALL `k in 1..5` accepted target states from a verify step into `mtp.{0,1,2}` ring caches.

        Call this immediately after `verify_and_accept(...)` accepts `n_accepted` draft tokens:
        pass `target_main_h[:, :n_accepted + 1]` with `start_pos = prev_cur_pos + 1` so all `k`
        valid states (`prev_tok` + `n_accepted` accepted draft tokens) stay strictly synchronized
        with the target model's KV cache.

        Args:
            main_h37_38_39_accepted: Accepted target hidden states `[1, k, 15360]` (or `[k, 15360]`
                or 3-tuple of `[..., 5120]`).
            start_pos: Global token position of the first accepted state (`prev_cur_pos + 1`).

        Returns:
            Updated committed cache length (`start_pos + k`).
        """
        return self._commit_states_internal(main_h37_38_39_accepted, start_pos=int(start_pos))

    @torch.no_grad()
    def draft_block(
        self,
        accepted_tok_id: int,
        last_main_h37_38_39: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]],
        cur_pos: int,
        conf_threshold: float = 0.5,
        max_draft: int = 4,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        generator: Optional[torch.Generator] = None,
        return_details: bool = False,
    ) -> Union[Tuple[List[int], List[float]], DSparkDraftResult]:
        """Execute ONE 3-layer DSpark 5-token block draft pass (`mtp.0 -> mtp.1 -> mtp.2`).

        Exact position & KV semantics (matching `model.py:1034-1160, 1278-1285`):
          - `cur_pos` is the global sequence position of the most recent committed main-model hidden
            state (`main_x` at `cur_pos`). `accepted_tok_id` is the token predicted FOR position
            `cur_pos + 1` (not yet run through the target model).
          - If `last_main_h37_38_39` is provided (1 token or `k` tokens ending at `cur_pos`), it is
            projected and written to `mtp.{0,1,2}`'s ring buffers at positions `cur_pos - S_m + 1 .. cur_pos`
            first (idempotent if already committed via `commit_accepted`). If `None`, uses the
            already-committed ring buffers directly.
          - Draft block input `[accepted_tok_id, 128799, 128799, 128799, 128799]` runs at exact
            non-YaRN RoPE positions `cur_pos + 1 .. cur_pos + 5` with bidirectional attention over
            `[valid_window_kv_cache (<= 128), 5 draft tokens]`.
          - Sequential `markov_head` + FP32 `confidence_head` (`sigmoid(conf_logit)`) emits up to
            `max_draft` (`<= 5`) draft tokens truncated at the first position with `conf < conf_threshold`.

        Returns:
            By default (`return_details=False`): `(draft_tokens: List[int], confidences: List[float])`.
            When `return_details=True`: `DSparkDraftResult` containing full 5-token logits & confidences.
            Always stores computed step logits on `self.last_draft_logits` for lossless `verify_and_accept`.
        """
        t0 = time.perf_counter()
        cur_pos_i = int(cur_pos)
        if cur_pos_i < 0:
            raise ValueError(f"cur_pos must be >= 0 (at least 1 prefilled main state required), got {cur_pos_i}")

        max_d = max(0, min(int(max_draft), self.block_size))
        thresh = float(conf_threshold)

        # 1) Optionally commit `last_main_h37_38_39` ending at `cur_pos`
        if last_main_h37_38_39 is not None:
            mh = _normalize_main_hidden(last_main_h37_38_39, self.device)
            s_m = int(mh.shape[1])
            start_m = cur_pos_i - s_m + 1
            if start_m < 0:
                raise ValueError(
                    f"last_main_h37_38_39 length S={s_m} exceeds cur_pos + 1 = {cur_pos_i + 1}"
                )
            self._commit_states_internal(mh, start_pos=start_m)

        if max_d == 0 and not return_details:
            self.last_draft_logits = None
            return [], []

        # 2) Build `[accepted_tok_id, 128799, 128799, 128799, 128799]` -> shared embed -> 4 HC streams
        self._draft_ids_cpu[0, 0] = int(accepted_tok_id)
        self._draft_ids_cpu[0, 1:] = self.noise_token_id
        emb = self.embed(self._draft_ids_cpu)
        if emb.device != self.device or emb.dtype != torch.bfloat16:
            emb = emb.to(device=self.device, dtype=torch.bfloat16, non_blocking=(self.device.type == "cuda"))

        h = emb.unsqueeze(2).repeat(1, 1, HC_MULT, 1).contiguous()  # [1, 5, 4, 5120] BF16
        pre_mix = make_identity_pre_mix(h, HC_MULT)                 # [1, 5, 4] FP32 (`[1, 0, 0, 0]`)

        # Exact non-YaRN RoPE for the 5 draft block positions: `cur_pos + 1 .. cur_pos + 5`
        cos_blk, sin_blk = self._get_local_rope_slice(cur_pos_i + 1, self.block_size)

        # 3) Forward 3-stage DSpark stack (`mtp.0 -> mtp.1 -> mtp.2`)
        for st in self.stages:
            # 3a) Attention sub-block (pipelined HC pre + RMSNorm -> bidirectional window attn -> HC post)
            attn_pre, attn_post, attn_comb, normed_a = triton_hc_pre_and_norm_v41(
                h,
                pre_mix,
                st.hc_attn_fn,
                st.hc_attn_base,
                st.hc_attn_scale,
                st.attn_norm_w,
                hc_eps=HC_EPS,
                rms_eps=RMS_NORM_EPS,
                hc_sinkhorn_iters=HC_SINKHORN_ITERS,
            )
            attn_out = st.attn_forward_draft(normed_a, cur_pos_i, cos_blk, sin_blk)
            h = triton_hc_post_v41(h, attn_out, attn_post, attn_comb)

            # 3b) FFN (MoE) sub-block (pipelined HC pre + RMSNorm -> 128E Top-3 router + shared/routed -> HC post)
            ffn_pre, ffn_post, ffn_comb, normed_f = triton_hc_pre_and_norm_v41(
                h,
                attn_pre,
                st.hc_ffn_fn,
                st.hc_ffn_base,
                st.hc_ffn_scale,
                st.ffn_norm_w,
                hc_eps=HC_EPS,
                rms_eps=RMS_NORM_EPS,
                hc_sinkhorn_iters=HC_SINKHORN_ITERS,
            )

            # Exact V4.1 DSpark router: fused Triton small-M BF16->FP32 GEMM + `sqrt(softplus)` + Top-3 of 128
            x_flat = normed_f.reshape(self.block_size, D_HIDDEN)
            top_idx_dev, top_w_dev = triton_router_v41_linear_topk6_batch(
                x_flat,
                st.gate_weight,
                st.gate_bias,
                mask=None,
                top_k=DSPARK_TOP_K,
                gate_temp=1.0,
                normalize=True,
                route_scale=DSPARK_ROUTED_SCALING_FACTOR,
            )

            # Stage D2H copy first (single sync), launch GPU shared_expert asynchronously to overlap with CPU routed MoE!
            if self.device.type == "cuda":
                self._routed_x_cpu.copy_(x_flat, non_blocking=True)
                idx_cpu = top_idx_dev.to("cpu", non_blocking=True)
                wt_cpu = top_w_dev.to("cpu", non_blocking=False)
                shared_out = st.shared_expert(normed_f)  # runs async on GPU while CPU executes routed experts!
                routed_cpu = self.expert_cache.run_routed_moe(
                    st.stage_id, self._routed_x_cpu, idx_cpu, wt_cpu, out_cpu_bf16=self._routed_out_cpu
                )
                routed_dev = routed_cpu.to(self.device, non_blocking=True).unsqueeze(0)
                h = triton_hc_writeback_sum2(h, routed_dev, shared_out, ffn_post, ffn_comb)
            else:
                shared_out = st.shared_expert(normed_f)
                routed_cpu = self.expert_cache.run_routed_moe(
                    st.stage_id, x_flat.contiguous(), top_idx_dev, top_w_dev, out_cpu_bf16=self._routed_out_cpu
                )
                sub_sum = (routed_cpu.unsqueeze(0).float() + shared_out.float()).to(h.dtype)
                h = triton_hc_post_v41(h, sub_sum, ffn_post, ffn_comb)

            pre_mix = ffn_pre

        # 4) Final collapse (`hc_pre`), `mtp.2.norm`, and shared backbone `lm_head` (`model.py:1147-1159`)
        # CRITICAL: `confidence_head` takes UN-NORMED `x_collapsed` (before `mtp.2.norm`)!
        x_collapsed = triton_hc_collapse_v41(h, pre_mix)  # [1, 5, 5120] BF16
        n_steps = self.block_size if return_details else max_d
        x_normed = triton_rmsnorm(x_collapsed[:, :n_steps], self.mtp2_norm_w, eps=RMS_NORM_EPS)
        logits = self._run_lm_head(x_normed)  # [1, n_steps, V] FP32

        # 5) Sequential `markov_head` + FP32 `confidence_head` (`sigmoid(conf_logit)`)
        all_tokens: List[int] = []
        all_confs: List[float] = []
        conf_logits_list: List[float] = []
        draft_tokens: List[int] = []
        draft_confs: List[float] = []
        stopped = False
        prev_tok = int(accepted_tok_id)

        for i in range(n_steps):
            emb_cpu, m_emb = self.markov_head.lookup_embed(prev_tok)

            conf_logit_t = self.confidence_head.forward_step(x_collapsed[0, i], m_emb)
            conf_logit_val = float(conf_logit_t.item())
            conf_prob = float(torch.sigmoid(conf_logit_t).item())
            conf_logits_list.append(conf_logit_val)

            # Skip the 129,280-row Markov vocab GEMV immediately when early-stopping on low confidence!
            if (not return_details) and (thresh > 0.0) and (conf_prob < thresh):
                stopped = True
                break

            logits_bias = self.markov_head.project_logits(emb_cpu, m_emb, out_logits_f32=self._markov_bias_f32)
            logits[0, i].add_(logits_bias)

            next_tok = _sample_from_logits(
                logits[0, i],
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                generator=generator,
            )
            all_tokens.append(next_tok)
            all_confs.append(conf_prob)

            if (not stopped) and (len(draft_tokens) < max_d):
                if (thresh > 0.0) and (conf_prob < thresh):
                    stopped = True
                else:
                    draft_tokens.append(next_tok)
                    draft_confs.append(conf_prob)

            prev_tok = next_tok

        # Save computed logits for lossless stochastic `verify_and_accept`
        n_keep_lg = len(draft_tokens) if not return_details else n_steps
        self.last_draft_logits = logits[0, :n_keep_lg].detach().clone() if n_keep_lg > 0 else None

        wall_sec = time.perf_counter() - t0
        self.stat_draft_calls += 1
        self.stat_tokens_drafted += len(draft_tokens)
        self.stat_draft_sec += wall_sec

        if return_details:
            return DSparkDraftResult(
                draft_tokens=draft_tokens,
                confidences=draft_confs,
                all_tokens=all_tokens,
                all_confidences=all_confs,
                conf_logits=torch.tensor(conf_logits_list, dtype=torch.float32),
                draft_logits=logits[0].detach().clone(),
                elapsed_ms=round(wall_sec * 1000.0, 3),
            )
        return draft_tokens, draft_confs

    def verify_and_accept(
        self,
        target_logits_KxV: torch.Tensor,
        draft_tokens: Sequence[int],
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        draft_logits_MxV: Optional[torch.Tensor] = None,
        draft_probs_MxV: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[List[int], int, Optional[int]]:
        """Exact lossless greedy / rejection-sampling verification (auto-uses `self.last_draft_logits`)."""
        if float(temperature) > 0.0 and draft_logits_MxV is None and draft_probs_MxV is None:
            draft_logits_MxV = self.last_draft_logits
        return verify_and_accept(
            target_logits_KxV=target_logits_KxV,
            draft_tokens=draft_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            draft_logits_MxV=draft_logits_MxV,
            draft_probs_MxV=draft_probs_MxV,
            generator=generator,
        )

    # ------------------------------------------------------------------------
    # LIFECYCLE, MEMORY ACCOUNTING & TELEMETRY
    # ------------------------------------------------------------------------

    def reset(self) -> None:
        """Reset all 3 stages' 128-slot sliding-window ring KV caches and sequence position."""
        for st in self.stages:
            st.reset_cache()
        self.cache_len = 0
        self.last_draft_logits = None

    def reset_stats(self) -> None:
        self.stat_draft_calls = 0
        self.stat_tokens_drafted = 0
        self.stat_draft_sec = 0.0
        self.stat_commit_calls = 0
        self.stat_commit_tokens = 0
        self.expert_cache.reset_stats()

    def gpu_nbytes(self) -> int:
        """Exact GPU VRAM bytes owned by this drafter (excludes shared backbone `embed`/`lm_head`)."""
        tot = 0
        if _module_is_cuda(self.main_proj):
            tot += self.main_proj.nbytes
        for t in (self.main_norm_w, self.mtp2_norm_w, self._rope_inv_freq, self._markov_bias_f32):
            if isinstance(t, torch.Tensor) and t.is_cuda:
                tot += t.numel() * t.element_size()
        for st in self.stages:
            tot += st.gpu_nbytes()
        tot += self.markov_head.gpu_nbytes()
        tot += self.confidence_head.gpu_nbytes()
        return tot

    def cpu_nbytes(self) -> int:
        """Exact CPU RAM bytes owned by this drafter (Markov embed, cached MTP routed experts, staging)."""
        tot = 0
        if not _module_is_cuda(self.main_proj):
            tot += self.main_proj.nbytes
        for t in (
            self.main_norm_w,
            self.mtp2_norm_w,
            self._rope_inv_freq,
            self._markov_bias_f32,
            self._draft_ids_cpu,
            self._routed_x_cpu,
            self._routed_out_cpu,
        ):
            if isinstance(t, torch.Tensor) and not t.is_cuda:
                tot += t.numel() * t.element_size()
        for st in self.stages:
            tot += st.cpu_nbytes()
        tot += self.markov_head.cpu_nbytes()
        tot += self.confidence_head.cpu_nbytes()
        tot += self.expert_cache.cpu_nbytes()
        return tot

    def memory_breakdown(self) -> Dict[str, Any]:
        """Structured GPU VRAM & CPU RAM breakdown in MiB/GiB."""
        mib = float(1024 ** 2)
        gib = float(1024 ** 3)
        gpu_b = self.gpu_nbytes()
        cpu_b = self.cpu_nbytes()
        return {
            "diet_preset": self.diet_preset,
            "device": str(self.device),
            "expert_fmt": self.expert_cache.fmt_name,
            "cached_routed_experts": self.expert_cache.num_cached,
            "max_cached_experts": self.expert_cache.max_cached_experts,
            "main_proj_mib": round(self.main_proj.nbytes / mib, 2),
            "stages_gpu_mib": round(sum(st.gpu_nbytes() for st in self.stages) / mib, 2),
            "markov_gpu_mib": round(self.markov_head.gpu_nbytes() / mib, 2),
            "markov_cpu_mib": round(self.markov_head.cpu_nbytes() / mib, 2),
            "routed_experts_cpu_mib": round(self.expert_cache.cpu_nbytes() / mib, 2),
            "total_gpu_mib": round(gpu_b / mib, 2),
            "total_gpu_gib": round(gpu_b / gib, 4),
            "total_cpu_mib": round(cpu_b / mib, 2),
            "total_cpu_gib": round(cpu_b / gib, 4),
        }

    def stats(self) -> Dict[str, Any]:
        n_calls = max(1, self.stat_draft_calls)
        e_req = max(1, self.expert_cache.stat_requests)
        return {
            "draft_calls": self.stat_draft_calls,
            "tokens_drafted": self.stat_tokens_drafted,
            "avg_draft_tokens_per_call": round(self.stat_tokens_drafted / n_calls, 2) if self.stat_draft_calls else 0.0,
            "avg_draft_ms": round(1000.0 * self.stat_draft_sec / n_calls, 2) if self.stat_draft_calls else 0.0,
            "commit_calls": self.stat_commit_calls,
            "commit_tokens": self.stat_commit_tokens,
            "cache_len": self.cache_len,
            "expert_requests": self.expert_cache.stat_requests,
            "expert_hits": self.expert_cache.stat_hits,
            "expert_misses": self.expert_cache.stat_misses,
            "expert_hit_rate_pct": round(100.0 * self.expert_cache.stat_hits / e_req, 1)
            if self.expert_cache.stat_requests
            else 0.0,
            "expert_disk_sec": round(self.expert_cache.stat_disk_sec, 4),
            "gpu_gib": round(self.gpu_nbytes() / (1024 ** 3), 4),
            "cpu_gib": round(self.cpu_nbytes() / (1024 ** 3), 4),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.last_draft_logits = None
        try:
            self.expert_cache.close()
        except Exception:
            pass
        self.stages.clear()
        self.main_proj = None          # type: ignore[assignment]
        self.main_norm_w = None        # type: ignore[assignment]
        self.mtp2_norm_w = None        # type: ignore[assignment]
        self.markov_head = None        # type: ignore[assignment]
        self.confidence_head = None    # type: ignore[assignment]
        self._borrowed_rope_local = None
        gc.collect()
        if self.device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def __enter__(self) -> "V41DSparkDrafter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ============================================================================
# 7. PURE-CPU READ-ONLY CHECKPOINT HEADER & BUDGET AUDITOR
# ============================================================================

def _int4_g128_nbytes(out_features: int, in_features: int) -> int:
    return out_features * (in_features // 2) + 2 * out_features * (in_features // 128) * 2


def _int8_g128_nbytes(out_features: int, in_features: int) -> int:
    return out_features * in_features + out_features * (in_features // 128) * 2


def audit_mtp_checkpoint_headers(model_dir: Union[Path, str]) -> Dict[str, Any]:
    """Strictly read-only, pure-CPU safetensors header audit for `mtp.0`, `mtp.1`, `mtp.2`.

    Reads only the 8-byte header lengths + JSON headers from MTP shards (zero tensor payload I/O,
    zero CUDA calls) and computes exact per-preset GPU VRAM & CPU RAM footprints.
    """
    m_dir = Path(model_dir)
    idx_path = m_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    mtp_map = {k: v for k, v in idx["weight_map"].items() if k.startswith("mtp.")}
    shards = sorted(set(mtp_map.values()))

    tensors: Dict[str, Dict[str, Any]] = {}
    stage_non_exp: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    stage_exp: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    expert_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0}

    for sh in shards:
        with open(m_dir / sh, "rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hlen).decode("utf-8"))
        for k, info in hdr.items():
            if k == "__metadata__" or not k.startswith("mtp."):
                continue
            off0, off1 = info["data_offsets"]
            nb = int(off1 - off0)
            parts = k.split(".")
            si = int(parts[1])
            if "experts" in parts:
                stage_exp[si] += nb
                if parts[-2:] == ["w1", "weight"]:
                    expert_counts[si] += 1
            else:
                stage_non_exp[si] += nb
            tensors[k] = {"dtype": info["dtype"], "shape": list(info["shape"]), "nbytes": nb, "shard": sh}

    # Exact per-preset projected GPU VRAM & CPU RAM (excluding dynamic routed expert cache)
    preset_budgets: Dict[str, Dict[str, float]] = {}
    kv_ring_all3 = DSPARK_NUM_STAGES * DSPARK_SLIDING_WINDOW * HEAD_DIM * 2  # 384 KiB
    markov_scratch = VOCAB_SIZE * 4                                          # 505 KiB
    conf_fp32 = DSPARK_CONF_IN_DIM * 4                                       # 21 KiB

    for pname, plan in DSPARK_DIET_PRESETS.items():
        gpu_b = kv_ring_all3 + markov_scratch + conf_fp32
        cpu_b = tensors["mtp.2.markov_head.embed.weight"]["nbytes"]  # 63.125 MiB always on CPU

        # main_proj + main_norm + mtp.2.norm
        mp_shape = tensors["mtp.0.main_proj.weight"]["shape"]
        if plan["main_proj"] == "fp8":
            gpu_b += tensors["mtp.0.main_proj.weight"]["nbytes"] + tensors["mtp.0.main_proj.scale"]["nbytes"]
        else:
            gpu_b += _int4_g128_nbytes(mp_shape[0], mp_shape[1])
        gpu_b += tensors["mtp.0.main_norm.weight"]["nbytes"] + tensors["mtp.2.norm.weight"]["nbytes"]

        # 3 stages
        for si in range(DSPARK_NUM_STAGES):
            pfx = f"mtp.{si}."
            for w_sub in ("attn.wq_a", "attn.wkv"):
                gpu_b += tensors[pfx + w_sub + ".weight"]["nbytes"] + tensors[pfx + w_sub + ".scale"]["nbytes"]
            for w_sub, pk in (("attn.wq_b", "wq_b"), ("attn.wo_a", "wo_a"), ("attn.wo_b", "wo_b")):
                shp = tensors[pfx + w_sub + ".weight"]["shape"]
                if plan[pk] == "fp8":
                    gpu_b += tensors[pfx + w_sub + ".weight"]["nbytes"] + tensors[pfx + w_sub + ".scale"]["nbytes"]
                else:
                    gpu_b += _int4_g128_nbytes(shp[0], shp[1])
            for s_sub in ("ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3"):
                shp = tensors[pfx + s_sub + ".weight"]["shape"]
                if plan["shared"] == "fp8":
                    gpu_b += tensors[pfx + s_sub + ".weight"]["nbytes"] + tensors[pfx + s_sub + ".scale"]["nbytes"]
                else:
                    gpu_b += _int4_g128_nbytes(shp[0], shp[1])
            for exact_k in (
                "attn.attn_sink", "attn.q_norm.weight", "attn.kv_norm.weight",
                "attn_norm.weight", "ffn_norm.weight",
                "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
                "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
                "ffn.gate.weight", "ffn.gate.bias",
            ):
                gpu_b += tensors[pfx + exact_k]["nbytes"]

        # markov_head.head
        mk_shape = tensors["mtp.2.markov_head.head.weight"]["shape"]
        if plan["markov_head"] == "gpu_int8":
            gpu_b += _int8_g128_nbytes(mk_shape[0], mk_shape[1])
        elif plan["markov_head"] == "gpu_bf16":
            gpu_b += tensors["mtp.2.markov_head.head.weight"]["nbytes"]
        else:
            cpu_b += tensors["mtp.2.markov_head.head.weight"]["nbytes"]

        preset_budgets[pname] = {
            "gpu_mib": round(gpu_b / (1024 ** 2), 2),
            "gpu_gib": round(gpu_b / (1024 ** 3), 4),
            "static_cpu_mib": round(cpu_b / (1024 ** 2), 2),
        }

    total_experts = sum(expert_counts.values())
    routed_ram_budgets = {
        fmt_name: {
            "per_expert_mib": round(FMT_BYTES[fmt_id] / (1024 ** 2), 3),
            "all_384_gib": round((total_experts * FMT_BYTES[fmt_id]) / (1024 ** 3), 3),
            "lru_192_gib": round((192 * FMT_BYTES[fmt_id]) / (1024 ** 3), 3),
        }
        for fmt_name, fmt_id in DSPARK_EXPERT_FMT_MAP.items()
    }

    return {
        "shards": shards,
        "total_mtp_keys": len(tensors),
        "expert_counts_per_stage": expert_counts,
        "sample_expert_shapes": {
            "w1.weight": tensors["mtp.0.ffn.experts.0.w1.weight"]["shape"],
            "w1.scale": tensors["mtp.0.ffn.experts.0.w1.scale"]["shape"],
            "w2.weight": tensors["mtp.0.ffn.experts.0.w2.weight"]["shape"],
            "w2.scale": tensors["mtp.0.ffn.experts.0.w2.scale"]["shape"],
            "w3.weight": tensors["mtp.0.ffn.experts.0.w3.weight"]["shape"],
            "w3.scale": tensors["mtp.0.ffn.experts.0.w3.scale"]["shape"],
        },
        "stage_non_expert_mib": {k: round(v / (1024 ** 2), 2) for k, v in stage_non_exp.items()},
        "stage_experts_mib": {k: round(v / (1024 ** 2), 2) for k, v in stage_exp.items()},
        "preset_gpu_budgets": preset_budgets,
        "routed_expert_cpu_budgets": routed_ram_budgets,
    }


__all__ = [
    "DSPARK_NUM_STAGES",
    "DSPARK_BLOCK_SIZE",
    "DSPARK_NOISE_TOKEN_ID",
    "DSPARK_TARGET_LAYER_IDS",
    "DSPARK_MAIN_IN_DIM",
    "DSPARK_MARKOV_RANK",
    "DSPARK_CONF_IN_DIM",
    "DSPARK_NUM_ROUTED_EXPERTS",
    "DSPARK_TOP_K",
    "DSPARK_SLIDING_WINDOW",
    "DSPARK_ROPE_THETA",
    "DSPARK_SOFTMAX_SCALE",
    "DSPARK_ROUTED_SCALING_FACTOR",
    "DSPARK_SWIGLU_LIMIT",
    "DSPARK_EXPERT_FMT_MAP",
    "DSPARK_DIET_PRESETS",
    "DSparkDraftResult",
    "AdaptiveDSparkController",
    "DSparkExpertCache",
    "DSparkStageModule",
    "DSparkMarkovHeadModule",
    "DSparkConfidenceHeadModule",
    "V41DSparkDrafter",
    "verify_and_accept",
    "audit_mtp_checkpoint_headers",
]
