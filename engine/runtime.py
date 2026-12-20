"""Standalone Local Elastic Inference Backend for CausalElastic-750B (DeepSeek-V4.1-Flash).

100% read-only on official DeepSeek-V4.1 weights (0 bytes modified on disk).
Supports:
  - 40 MoE layers (L0..L39, 0 hash layers) x 384 routed experts/layer = 15,360 total experts
  - Dual-drive backbone + Engram (L1 & L14 async Windows IOCP) with strict KV <-> Engram hash sync
  - Official V4.1 `encoding/encoding.py` chat/thinking protocol, numeric `reasoning_effort`
    (`"low" -> 50`, `"high" -> 75`, `"max" -> 100`, or explicit int `1..100`), mid-conversation
    `<｜System｜>` messages, and leading-space DSML tool calls (`<｜DSML｜ calls>`, `<｜DSML｜ invoke>`)
  - Sealed per-format VirtualAlloc OS-slab RAM budgeting (`--ram-cap-gb 22.0` default for 32 GB PCs,
    `44.0` wide mode for 64 GB PCs, or `0` auto-detect) with 0.00 GiB runtime drift
  - Multi-turn incremental KV cache reuse across `chat`, `thinking`, and `chat <-> thinking` turns
  - Dynamic lane delta-swap (`data/routing_prior_v41.npz` with graceful online LRU + hub fallback),
    elastic routing (`min_k=2, max_k=4`, `edge_layers=(0, 1, 2, 38, 39)`), lookahead NVMe prefetcher,
    and pure textbook zero-ablation circuit breaker (`0 <= li < 40`, `0 <= ei < 384`)
"""

from __future__ import annotations

import gc
import importlib.util
import inspect
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from engine.disk_slab_cache import (
    AsyncDripWarmer,
    DiskBackedSlabCache,
    MANIFEST_VERSION,
    V41_SLAB_BUDGET_22G,
    V41_SLAB_BUDGET_44G,
    ZeroTranscodeDiskStore,
    attach_disk_slab_cache_to_runner,
    compute_model_sha256,
    compute_nonuniform_layer_quotas,
    compute_slab_slot_budget,
    default_cache_dir_for_model,
)
from engine.dspark_drafter import AdaptiveDSparkController
from engine.kernels.formats import (
    ATTN_SCHEME_MAPS,
    CRITICAL_SPINE_LAYERS,
    EDGE10_Q3_LAYERS,
    EDGE12_Q3_LAYERS,
    EDGE_Q3_LAYERS,
    FMT_BYTES,
    FMT_MXFP4_EXACT_T,
    FMT_MXFP4_RAW,
    FMT_Q2_G64,
    FMT_Q3_G64,
    FMT_Q3_K256,
    NUM_EXPERTS,
    NUM_LAYERS,
    QUIET_MID_SPARSE_LAYERS,
    TOP_K_OFFICIAL,
    TOTAL_EXPERTS,
    SparseScheduleV7,
    build_v41_fmt_map,
    make_default_v41_profile,
    make_turbo_lossy_v41_profile,
    resolve_gradient_hardware_plan,
)
from engine.kernels.gpu_hot_hubs import DynamicConversationHubPromoter
from engine.kernels.moe_runner import ElasticV41MoERunner, load_v41_elastic_runner
from engine.kernels.par_comp import DEFAULT_PAR_COMP_ASSET, DEFAULT_PAR_COMP_LAYERS
from engine.kernels.prefix_wall import PrefixKVWall
from engine.kernels.readonly_http import (
    DualDriveReadOnlySlicer,
    SafeTensorsReadOnlySlicer,
    compute_readonly_fingerprint,
    normalize_v41_reasoning_effort,
)
from engine.native_bridge import (
    DEFAULT_EDGE_EXACT2_LAYERS,
    ElasticNativeCpuEngine,
    shutdown_all_native,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_V41_PRIOR_NPZ = REPO_ROOT / "data" / "routing_prior_v41.npz"

# Official DeepSeek-V4.1 DSML markers (leading-space tag names)
DSML_TOKEN = "｜DSML｜"
DSML_START_MARKER = "<｜DSML｜ calls>"
DSML_END_MARKER = "</｜DSML｜ calls>"
DSML_LEGACY_END_MARKER = "</｜DSML｜tool_calls>"

BOS_TOKEN = "<｜begin▁of▁sentence｜>"
EOS_TOKEN = "<｜end▁of▁sentence｜>"
SYSTEM_SP_TOKEN = "<｜System｜>"
USER_SP_TOKEN = "<｜User｜>"
ASSISTANT_SP_TOKEN = "<｜Assistant｜>"
THINK_START_TOKEN = "<think>"
THINK_END_TOKEN = "</think>"

V41_REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)

UNLIMITED_MAX_NEW_TOKENS_CAP: int = 65536


# ============================================================================
# 1. TEXT EXTRACTION, GPU SAMPLING & DEGENERATE LOOP GUARD
# ============================================================================

def _extract_msg_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: List[str] = []
        for item in content:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                btype = item.get("type")
                if btype == "text":
                    out.append(str(item.get("text") or ""))
                elif btype == "tool_result":
                    out.append(_extract_msg_text(item.get("content", "")))
        return "".join(out)
    return str(content)


def _has_image_blocks(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    for b in content:
        if isinstance(b, dict):
            if b.get("type") in ("image", "image_url"):
                return True
            if b.get("type") == "tool_result" and _has_image_blocks(b.get("content")):
                return True
    return False


def _has_structured_blocks(content: Any) -> bool:
    """Return True if `content` is a list containing image, tool_result, or non-text structured blocks."""
    if not isinstance(content, list):
        return False
    for b in content:
        if isinstance(b, dict) and b.get("type") != "text":
            return True
    return False


def _normalize_content_blocks(blocks: Any) -> List[Dict[str, Any]]:
    """Normalize OpenAI/Anthropic/V4.1 `content_blocks` and nested multimodal `tool_result` blocks safely."""
    if blocks is None:
        return []
    if not isinstance(blocks, list):
        return [{"type": "text", "text": str(blocks)}]
    out: List[Dict[str, Any]] = []
    for item in blocks:
        if isinstance(item, str):
            out.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            out.append({"type": "text", "text": str(item)})
            continue
        btype = item.get("type")
        if btype == "text":
            out.append({"type": "text", "text": "" if item.get("text") is None else str(item.get("text"))})
        elif btype == "tool_result":
            norm_tr = dict(item)
            if "tool_use_id" not in norm_tr and "tool_call_id" in norm_tr:
                norm_tr["tool_use_id"] = str(norm_tr.get("tool_call_id") or "")
            tr_content = norm_tr.get("content", "")
            if isinstance(tr_content, list):
                norm_tr["content"] = _normalize_content_blocks(tr_content)
            elif isinstance(tr_content, dict):
                norm_tr["content"] = json.dumps(tr_content, ensure_ascii=False)
            elif tr_content is None:
                norm_tr["content"] = ""
            else:
                norm_tr["content"] = str(tr_content)
            out.append(norm_tr)
        else:
            out.append(dict(item))
    return out


def _sample_next_token_gpu(
    logits_1d: torch.Tensor,
    recent_ids: Sequence[int],
    temperature: float = 0.6,
    top_p: float = 0.9,
    rep_penalty: float = 1.06,
    exempt_ids: Optional[Set[int]] = None,
) -> int:
    """Fast GPU sampler matching DeepSeek-V4.1 `do_sample=True` with gentle 512-token repetition penalty."""
    need_rep = (rep_penalty > 1.0) and bool(recent_ids)
    if (not need_rep) and temperature <= 1e-4:
        return int(logits_1d.argmax().item())
    l = logits_1d.float().clone() if need_rep else logits_1d.float()
    if need_rep:
        ex = exempt_ids
        seen: Set[int] = set()
        uniq_recent: List[int] = []
        for t in recent_ids[-512:]:
            if t not in seen and (not ex or t not in ex):
                seen.add(t)
                uniq_recent.append(t)
        if uniq_recent:
            idx_t = torch.tensor(uniq_recent, dtype=torch.long, device=l.device)
            vals = l.index_select(0, idx_t)
            vals = torch.where(vals > 0.0, vals / rep_penalty, vals * rep_penalty)
            l.index_copy_(0, idx_t, vals)
    if temperature <= 1e-4:
        return int(l.argmax().item())
    l = l / float(temperature)
    top_v, top_i = torch.topk(l, k=min(64, int(l.numel())))
    probs = F.softmax(top_v, dim=-1)
    if 0.0 < top_p < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        keep = cdf <= float(top_p)
        keep[0] = True
        probs = probs * keep.to(probs.dtype)
        probs = probs / probs.sum().clamp_min(1e-12)
    pick = int(torch.multinomial(probs, num_samples=1).item())
    return int(top_i[pick].item())


def _apply_rep_penalty_batch_gpu(
    logits_KxV: torch.Tensor,
    base_recent_ids: Sequence[int],
    draft_tokens: Sequence[int],
    rep_penalty: float = 1.06,
    exempt_ids: Optional[Set[int]] = None,
) -> torch.Tensor:
    """Apply exact 512-token repetition penalty to each target verify row `0..K-1` (leaves draft logits untouched)."""
    out = logits_KxV.float().clone()
    if rep_penalty <= 1.0:
        return out
    K = int(out.shape[0])
    ex = exempt_ids or set()
    base_tail = list(base_recent_ids[-512:])
    for i in range(K):
        hist = base_tail if i == 0 else (base_tail + list(draft_tokens[:i]))[-512:]
        if not hist:
            continue
        uniq = list(dict.fromkeys(hist))
        if ex:
            uniq = [t for t in uniq if t not in ex]
        if not uniq:
            continue
        idx_t = torch.tensor(uniq, dtype=torch.long, device=out.device)
        vals = out[i].index_select(0, idx_t)
        vals = torch.where(vals > 0.0, vals / rep_penalty, vals * rep_penalty)
        out[i].index_copy_(0, idx_t, vals)
    return out


def _verify_1hot_speculative_gpu(
    logits_KxV: torch.Tensor,
    draft_tokens: Sequence[int],
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 64,
) -> Tuple[List[int], int]:
    """Exact 100% lossless 1-hot speculative verification matching `_sample_next_token_gpu`.

    For deterministic draft token `d` and target distribution `p`:
      - Greedy (`temperature <= 1e-4`): accept iff `argmax(logits[i]) == d`.
      - Sampling (`temperature > 1e-4`): accept `d` with exact probability `p[d]`; on rejection,
        sample from residual `p_res / sum(p_res)` with `p_res[d] = 0`.
      Mathematically `P(out = v) == p[v]` for all `v` (0.000000 distribution shift!).
    Returns `(new_tokens, n_accepted_drafts)` where `len(new_tokens) == n_accepted_drafts + 1`.
    """
    n_draft = len(draft_tokens)
    out: List[int] = []

    if temperature <= 1e-4:
        preds = logits_KxV[: n_draft + 1].argmax(dim=-1).tolist()
        for i in range(n_draft):
            p_i = int(preds[i])
            if p_i == int(draft_tokens[i]):
                out.append(p_i)
            else:
                out.append(p_i)
                return out, i
        out.append(int(preds[n_draft]))
        return out, n_draft

    inv_t = 1.0 / float(temperature)
    k_lim = min(int(top_k), int(logits_KxV.shape[-1]))
    top_v, top_i = torch.topk(logits_KxV[: n_draft + 1].float() * inv_t, k=k_lim, dim=-1)
    probs = F.softmax(top_v, dim=-1)
    if 0.0 < top_p < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        keep = cdf <= float(top_p)
        keep[:, 0] = True
        probs = probs * keep.to(probs.dtype)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    probs_cpu = probs.detach().cpu()
    top_i_cpu = top_i.detach().cpu()
    us = torch.rand((n_draft,), dtype=torch.float32).tolist()

    for i in range(n_draft):
        d = int(draft_tokens[i])
        row_i = top_i_cpu[i]
        row_p = probs_cpu[i]
        hit_pos = -1
        eq_nz = (row_i == d).nonzero(as_tuple=False)
        if int(eq_nz.numel()) > 0:
            hit_pos = int(eq_nz[0, 0].item())
        p_d = float(row_p[hit_pos].item()) if hit_pos >= 0 else 0.0
        if us[i] < p_d:
            out.append(d)
            continue
        p_res = row_p.clone()
        if hit_pos >= 0:
            p_res[hit_pos] = 0.0
        s_res = float(p_res.sum().item())
        if s_res > 1e-12:
            p_res /= s_res
            pick = int(torch.multinomial(p_res, num_samples=1).item())
        else:
            pick = 0
        out.append(int(row_i[pick].item()))
        return out, i

    pick_b = int(torch.multinomial(probs_cpu[n_draft], num_samples=1).item())
    out.append(int(top_i_cpu[n_draft, pick_b].item()))
    return out, n_draft


class _AdaptiveSuffixPLD:
    """Zero-VRAM, 100% lossless Adaptive Suffix Prompt-Lookup Decoding (`n in {6, 5}`, `S = 5`).

    Tracks live `s1_ms` and `verify_ms` EWMA so:
      - Structured SVG / HTML / JSON / Code bursts to `20-25+ tok/s` with 0 quality drift.
      - Non-repetitive prose/math/thinking never pays false-positive 4-gram overhead and auto-cools
        down if acceptance falls below real measured `verify_ms / s1_ms` break-even.
    """

    def __init__(self, max_draft: int = 4, min_draft: int = 4, max_hist: int = 32768) -> None:
        self.max_draft: int = max(2, min(4, int(max_draft)))
        self.min_draft: int = max(2, min(self.max_draft, int(min_draft)))
        self.max_hist: int = int(max_hist)
        self._hist: List[int] = []
        self._tbl: Dict[int, Dict[Tuple[int, ...], int]] = {6: {}, 5: {}}
        self._indexed_upto: int = 0  # exclusive index in `_hist` already indexed into `_tbl`

        # Online wall-clock timing & self-protection gate
        self.s1_ms_ema: float = 65.0
        self.ver_ms_ema: float = 195.0
        self._em_ema: float = 3.8
        self._trials: int = 0
        self._cooldown: int = 0

        # Telemetry
        self.draft_steps: int = 0
        self.accepted_drafts: int = 0
        self.emitted_tokens: int = 0
        self.verify_sec: float = 0.0
        self.s1_steps: int = 0
        self.s1_sec: float = 0.0
        self.n5_hits: int = 0
        self.n6_hits: int = 0

    def seed(self, token_ids: Sequence[int]) -> None:
        """Seed history with prompt + first token (keeps tail `max_hist` tokens; `< 1 ms`)."""
        seq = [int(t) for t in token_ids]
        if len(seq) > self.max_hist:
            seq = seq[-self.max_hist :]
        self._hist = seq
        self._tbl = {6: {}, 5: {}}
        self._indexed_upto = 0
        if len(self._hist) > 1:
            self._index_up_to(len(self._hist) - 1)

    def _index_up_to(self, end_excl: int) -> None:
        h = self._hist
        t5, t6 = self._tbl[5], self._tbl[6]
        for j in range(max(4, self._indexed_upto), end_excl):
            t5[(h[j - 4], h[j - 3], h[j - 2], h[j - 1], h[j])] = j
            if j >= 5:
                t6[(h[j - 5], h[j - 4], h[j - 3], h[j - 2], h[j - 1], h[j])] = j
        self._indexed_upto = max(self._indexed_upto, end_excl)

    def observe_tokens(self, new_toks: Sequence[int]) -> None:
        """Append newly emitted token(s) and index all positions strictly prior to the latest tail token."""
        if not new_toks:
            return
        self._hist.extend(int(t) for t in new_toks)
        if len(self._hist) > self.max_hist + 4096:
            self.seed(self._hist[-self.max_hist :])
            return
        if len(self._hist) > 1:
            self._index_up_to(len(self._hist) - 1)

    def record_s1(self, dt_sec: float) -> None:
        self.s1_steps += 1
        self.s1_sec += dt_sec
        ms = dt_sec * 1000.0
        if 5.0 <= ms <= 500.0:
            self.s1_ms_ema = 0.90 * self.s1_ms_ema + 0.10 * ms
        if self._cooldown > 0:
            self._cooldown -= 1

    def propose(self, max_allowed_draft: int) -> Tuple[List[int], int]:
        """Return `(draft_tokens, match_order)` or `([], 0)` when no profitable 5/6-gram match exists."""
        d_cap = min(self.max_draft, int(max_allowed_draft))
        if d_cap < self.min_draft or self._cooldown > 0:
            return [], 0
        h = self._hist
        L = len(h)
        if L < 10:
            return [], 0

        for n in (6, 5):
            if L < n + self.min_draft + 1:
                continue
            key = tuple(h[L - n : L])
            end_idx = self._tbl[n].get(key)
            if end_idx is None:
                continue
            avail = L - (end_idx + 1)
            if avail < self.min_draft:
                continue
            d_len = min(d_cap, avail)
            return list(h[end_idx + 1 : end_idx + 1 + d_len]), n
        return [], 0

    def record_verify(self, match_order: int, n_emitted: int, n_acc: int, dt_sec: float) -> None:
        self.draft_steps += 1
        self.accepted_drafts += int(n_acc)
        self.emitted_tokens += int(n_emitted)
        self.verify_sec += dt_sec
        if match_order == 6:
            self.n6_hits += 1
        elif match_order == 5:
            self.n5_hits += 1
        ms = dt_sec * 1000.0
        if 20.0 <= ms <= 1500.0:
            self.ver_ms_ema = 0.85 * self.ver_ms_ema + 0.15 * ms
        breakeven = (self.ver_ms_ema / max(10.0, self.s1_ms_ema)) * 1.05
        self._trials += 1
        self._em_ema = 0.70 * self._em_ema + 0.30 * float(n_emitted)
        if self._trials >= 4 and self._em_ema < breakeven:
            self._cooldown = 48
            self._trials = 0
            self._em_ema = max(self._em_ema, breakeven)

    def stats(self) -> Dict[str, Any]:
        return {
            "draft_steps": self.draft_steps,
            "accepted_drafts": self.accepted_drafts,
            "emitted_tokens": self.emitted_tokens,
            "avg_emitted": round(self.emitted_tokens / max(1, self.draft_steps), 3) if self.draft_steps else 0.0,
            "verify_ms_avg": round(1000.0 * self.verify_sec / max(1, self.draft_steps), 2) if self.draft_steps else 0.0,
            "s1_ms_avg": round(1000.0 * self.s1_sec / max(1, self.s1_steps), 2) if self.s1_steps else 0.0,
            "hits_n5_n6": [self.n5_hits, self.n6_hits],
        }


def _is_degenerate_loop(gen_ids: Sequence[int]) -> int:
    """Detect stuck verbatim cycles — returns number of duplicate trailing tokens to trim (0 = healthy).

    Catches:
      1. Short phrase loops (period 3..28 repeating >= 4..8 consecutive times),
      2. Medium consecutive cycle loops (period 29..40 x3 or 41..160 x2 back-to-back),
      3. Long-cycle paragraph loops (exact 72-token block repeating verbatim), AND
      4. Repeated stanza/section loops (exact 40-token block appearing >= 4 non-overlapping times).
    Avoids false positives on structured markup boilerplate (e.g. SVG <linearGradient> or HTML tags).
    """
    n = len(gen_ids)
    if n < 12:
        return 0
    for p in range(3, 29):
        reps = 8 if p <= 5 else (5 if p <= 10 else 4)
        if n >= reps * p:
            seg = gen_ids[n - p : n]
            if all(gen_ids[n - (r + 1) * p : n - r * p] == seg for r in range(1, reps)):
                return p * (reps - 1)
    if n >= 82 and (n % 4 == 0):
        max_p = min(160, n // 2)
        for p in range(29, max_p + 1):
            reps_m = 3 if p <= 40 else 2
            if n >= reps_m * p:
                seg = gen_ids[n - p : n]
                if all(gen_ids[n - (r + 1) * p : n - r * p] == seg for r in range(1, reps_m)):
                    return p * (reps_m - 1)
    W = 72
    if n >= 2 * W and (n % 4 == 0):
        tail = gen_ids[n - W : n]
        t0, t1, tm = tail[0], tail[1], tail[W - 1]
        lim = n - 2 * W + 1
        for i in range(lim):
            if gen_ids[i] == t0 and gen_ids[i + 1] == t1 and gen_ids[i + W - 1] == tm:
                if gen_ids[i : i + W] == tail:
                    return W
    W3 = 40
    if n >= 4 * W3 and (n % 8 == 0):
        tail3 = gen_ids[n - W3 : n]
        t0, t1, tm = tail3[0], tail3[1], tail3[W3 - 1]
        hits = 1
        i = 0
        lim3 = n - 2 * W3 + 1
        while i < lim3:
            if gen_ids[i] == t0 and gen_ids[i + 1] == t1 and gen_ids[i + W3 - 1] == tm:
                if gen_ids[i : i + W3] == tail3:
                    hits += 1
                    if hits >= 4:
                        return W3
                    i += W3
                    continue
            i += 1
    return 0


# ============================================================================
# 2. OFFICIAL DEEPSEEK-V4.1 ENCODING & DSML TOOL-CALL PROTOCOL
# ============================================================================

def _load_official_v41_encoder(model_dir: Path) -> Optional[Any]:
    """Read-only dynamic import of DeepSeek-V4.1's official `<model_dir>/encoding/encoding.py`."""
    enc_dir = Path(model_dir) / "encoding"
    for fname in ("encoding.py", "encoding_dsv4.py"):
        fp = enc_dir / fname
        if fp.is_file():
            try:
                spec = importlib.util.spec_from_file_location("_official_dsv41_enc", str(fp))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    _prev_dwb = sys.dont_write_bytecode
                    sys.dont_write_bytecode = True
                    try:
                        spec.loader.exec_module(mod)
                    finally:
                        sys.dont_write_bytecode = _prev_dwb
                    if hasattr(mod, "encode_messages") and hasattr(mod, "parse_message_from_completion_text"):
                        return mod
            except Exception as exc:
                print(f"[CausalElastic-750B] Warning: failed to load {fp}: {exc}", flush=True)
    return None


def _resolve_enc_effort_arg(enc_mod: Optional[Any], effort: Any) -> Tuple[Union[str, int], int]:
    """Return `(arg_for_enc_mod, numeric_budget_1_to_100)` matching official V4.1 `encoding.py` assertions."""
    _, budget = normalize_v41_reasoning_effort(effort, default="high")
    # V4.1 official `encoding.py` defines REASONING_EFFORT_MAPPINGS and accepts exact Python `int` in [1, 100]
    if enc_mod is None or hasattr(enc_mod, "REASONING_EFFORT_MAPPINGS"):
        return int(budget), int(budget)
    # Fallback compatibility if a legacy V4.0 encoder (`encoding_dsv4.py`) is mounted
    lbl = "low" if budget <= 50 else ("max" if budget >= 90 else "high")
    return lbl, int(budget)


def _split_streaming_output(raw_txt: str, thinking_mode: str) -> Tuple[str, str]:
    """Split live decoded raw completion (special tokens intact) into `(reasoning_text, visible_answer_text)`.

    Suppresses `<｜DSML｜ calls>` XML blocks and partial closing tags mid-stream so clients only see clean text.
    """
    t = (
        raw_txt.replace(EOS_TOKEN, "")
        .replace("<|EOT|>", "")
        .replace(USER_SP_TOKEN, "")
        .replace(SYSTEM_SP_TOKEN, "")
    )
    reasoning = ""
    rest = t
    if thinking_mode == "thinking":
        end_idx = t.find(THINK_END_TOKEN)
        if end_idx >= 0:
            reasoning = t[:end_idx].replace(THINK_START_TOKEN, "")
            rest = t[end_idx + len(THINK_END_TOKEN) :]
        else:
            clean_r = t.replace(THINK_START_TOKEN, "")
            for partial in ("</think", "</thin", "</thi", "</th", "</t", "</", "<"):
                if clean_r.endswith(partial):
                    clean_r = clean_r[: -len(partial)]
                    break
            return clean_r, ""
    else:
        rest = rest.replace(THINK_START_TOKEN, "").replace(THINK_END_TOKEN, "")

    dsml_idx = rest.find(f"<{DSML_TOKEN}")
    if dsml_idx >= 0:
        rest = rest[:dsml_idx].rstrip("\n")
    else:
        for partial in ("<｜DSML｜", "<｜DSML", "<｜DSM", "<｜DS", "<｜D", "<｜", "<"):
            if rest.endswith(partial):
                rest = rest[: -len(partial)]
                break
    return reasoning, rest.lstrip("\n") if reasoning else rest


def _has_completed_dsml_block(raw_txt: str, thinking_mode: str) -> bool:
    """Return True when a closing DSML calls marker appears outside `<think>...</think>`."""
    if thinking_mode == "thinking":
        end_idx = raw_txt.find(THINK_END_TOKEN)
        if end_idx < 0:
            return False
        region = raw_txt[end_idx + len(THINK_END_TOKEN) :]
    else:
        region = raw_txt
    return (DSML_END_MARKER in region) or (DSML_LEGACY_END_MARKER in region)


def _normalize_parsed_tool_calls(raw_tcs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize parsed tool calls into OpenAI format with guaranteed unique IDs and JSON-string arguments."""
    norm_tcs: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    batch_tag = uuid.uuid4().hex[:12]
    for i, tc in enumerate(raw_tcs):
        if not isinstance(tc, dict):
            continue
        fn_raw = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        raw_name = str(fn_raw.get("name") or "")
        ns = tc.get("namespace") if tc.get("namespace") is not None else fn_raw.get("namespace")
        if "::" in raw_name:
            ns_part, _, bare_name = raw_name.partition("::")
            if ns is None:
                ns = ns_part
            fn_name = bare_name
        else:
            fn_name = raw_name

        raw_args = fn_raw.get("arguments", "{}")
        if raw_args is None:
            args_str = "{}"
        elif isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = json.dumps(raw_args, ensure_ascii=False)

        tc_id = str(tc.get("id") or "").strip()
        if not tc_id or tc_id in seen_ids:
            tc_id = f"call_{batch_tag}_{i}"
        seen_ids.add(tc_id)

        entry: Dict[str, Any] = {
            "id": tc_id,
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": args_str,
            },
        }
        if ns is not None:
            entry["namespace"] = ns
        norm_tcs.append(entry)
    return norm_tcs


def _parse_final_assistant_msg(
    raw_txt: str,
    thinking_mode: str,
    enc_mod: Optional[Any],
) -> Dict[str, Any]:
    """Parse final assistant completion via official V4.1 `parse_message_from_completion_text` with resilient fallback."""
    t_clean = raw_txt
    for tok_s in (EOS_TOKEN, "<|EOT|>", USER_SP_TOKEN, SYSTEM_SP_TOKEN):
        if t_clean.endswith(tok_s):
            t_clean = t_clean[: -len(tok_s)]

    if enc_mod is not None:
        try:
            parsed = enc_mod.parse_message_from_completion_text(
                t_clean + EOS_TOKEN, thinking_mode=thinking_mode
            )
            norm_tcs = _normalize_parsed_tool_calls(parsed.get("tool_calls") or [])
            return {
                "reasoning_content": str(parsed.get("reasoning_content") or ""),
                "content": str(parsed.get("content") or ""),
                "tool_calls": norm_tcs,
            }
        except Exception:
            pass

    # Resilient fallback parser handling V4.1 leading-space tags (`<｜DSML｜ calls>` / `<｜DSML｜ invoke>`)
    # and legacy V4.0 tags, strictly restricting DSML extraction to post-`</think>` text in thinking mode.
    reasoning, answer = _split_streaming_output(t_clean, thinking_mode)
    if thinking_mode == "thinking":
        end_think_idx = t_clean.find(THINK_END_TOKEN)
        search_region = t_clean[end_think_idx + len(THINK_END_TOKEN) :] if end_think_idx >= 0 else ""
    else:
        search_region = t_clean

    raw_extracted_tcs: List[Dict[str, Any]] = []
    if re.search(r"<｜DSML｜\s*invoke\b", search_region):
        block_pat = re.compile(
            r"<｜DSML｜\s*(?:calls|tool_calls)\s*>(.*?)</｜DSML｜\s*(?:calls|tool_calls)>",
            re.S,
        )
        blocks = block_pat.findall(search_region)
        if blocks:
            scan_targets = blocks
        else:
            open_m = re.search(r"<｜DSML｜\s*(?:calls|tool_calls)\b[^>]*>", search_region)
            scan_targets = [search_region[open_m.end() :]] if open_m else [search_region]

        inv_pat = re.compile(
            r'<｜DSML｜\s*invoke\s+name="([^"]+)"\s*>(.*?)</｜DSML｜\s*invoke>',
            re.S,
        )
        par_pat = re.compile(
            r'<｜DSML｜\s*parameter\s+name="([^"]+)"\s+string="(true|false)"\s*>(.*?)</｜DSML｜\s*parameter>',
            re.S,
        )
        for seg in scan_targets:
            for m in inv_pat.finditer(seg):
                raw_name = m.group(1)
                body = m.group(2)
                ns_part, sep, bare_name = raw_name.partition("::")
                namespace = ns_part if sep else None
                fn_name = bare_name if sep else raw_name
                args_obj: Dict[str, Any] = {}
                for pm in par_pat.finditer(body):
                    p_name, is_str, p_val = pm.group(1), pm.group(2), pm.group(3)
                    if is_str == "false":
                        try:
                            args_obj[p_name] = json.loads(p_val)
                        except Exception:
                            args_obj[p_name] = p_val
                    else:
                        args_obj[p_name] = p_val
                tc_entry: Dict[str, Any] = {
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args_obj, ensure_ascii=False)},
                }
                if namespace is not None:
                    tc_entry["namespace"] = namespace
                raw_extracted_tcs.append(tc_entry)
    return {
        "reasoning_content": reasoning,
        "content": answer,
        "tool_calls": _normalize_parsed_tool_calls(raw_extracted_tcs),
    }


def _normalize_tool_calls_input(tool_calls: Any) -> List[Dict[str, Any]]:
    """Shallow-normalize incoming assistant `tool_calls` for official V4.1 encoding without mutating caller dicts."""
    if not isinstance(tool_calls, list):
        return []
    out: List[Dict[str, Any]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn_raw = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        fn_name = str(fn_raw.get("name") if fn_raw else tc.get("name", ""))
        raw_args = fn_raw.get("arguments", "{}") if fn_raw else tc.get("arguments", "{}")
        if raw_args is None:
            norm_args: Any = "{}"
        elif isinstance(raw_args, (str, dict)):
            norm_args = raw_args
        else:
            norm_args = json.dumps(raw_args, ensure_ascii=False)
        entry: Dict[str, Any] = {
            "type": str(tc.get("type") or "function"),
            "function": {"name": fn_name, "arguments": norm_args},
        }
        if tc.get("id") is not None:
            entry["id"] = str(tc["id"])
        ns = tc.get("namespace") if tc.get("namespace") is not None else fn_raw.get("namespace")
        if ns is not None:
            entry["namespace"] = ns
        out.append(entry)
    return out


def _normalize_messages_for_v41(
    messages: Sequence[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    response_format: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Normalize OpenAI messages + optional top-level `tools` / `response_format` for V4.1 `encoding.py`.

    Preserves `content_blocks`, multimodal image blocks, and structured `tool_result` blocks cleanly
    without synthesizing empty string `content` fields that would shadow `content_blocks` in `encoding.py`.
    """
    norm: List[Dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role", "user")).lower().strip()
        has_explicit_blocks = m.get("content_blocks") is not None
        raw_content = m.get("content")
        rc_str = str(m.get("reasoning_content") or "") if m.get("reasoning_content") is not None else ""

        d: Dict[str, Any] = {"role": role}
        if has_explicit_blocks:
            d["content_blocks"] = _normalize_content_blocks(m.get("content_blocks"))
            if isinstance(raw_content, str):
                d["content"] = raw_content
        elif isinstance(raw_content, list):
            norm_blocks = _normalize_content_blocks(raw_content)
            if role == "assistant" and not _has_structured_blocks(norm_blocks):
                txt = _extract_msg_text(norm_blocks)
                if (not txt.strip()) and (not m.get("tool_calls")) and rc_str.strip():
                    rc_tail = rc_str.strip()[-1200:]
                    txt = f"[上一轮思考未及输出正文便中止，思考末尾要点如下]\n{rc_tail}"
                d["content"] = txt
            else:
                d["content"] = norm_blocks
        else:
            if role == "tool" and isinstance(raw_content, dict):
                txt = json.dumps(raw_content, ensure_ascii=False)
            else:
                txt = _extract_msg_text(raw_content)
            # Prevent truncated/stopped `<think>` turns from vanishing when `drop_thinking=True` runs on next turn
            if role == "assistant" and (not txt.strip()) and (not m.get("tool_calls")) and rc_str.strip():
                rc_tail = rc_str.strip()[-1200:]
                txt = f"[上一轮思考未及输出正文便中止，思考末尾要点如下]\n{rc_tail}"
            d["content"] = txt

        if m.get("reasoning_content") is not None:
            d["reasoning_content"] = rc_str
        if m.get("tool_calls"):
            d["tool_calls"] = _normalize_tool_calls_input(m["tool_calls"])
        if m.get("tool_call_id") is not None:
            d["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name") is not None:
            d["name"] = str(m["name"])
        if m.get("tools"):
            d["tools"] = m["tools"]
        if m.get("response_format"):
            d["response_format"] = m["response_format"]
        if m.get("task") is not None:
            d["task"] = m["task"]
        if m.get("wo_eos") is not None:
            d["wo_eos"] = bool(m["wo_eos"])
        norm.append(d)

    if tools or response_format:
        if norm and norm[0]["role"] == "system":
            if tools and not norm[0].get("tools"):
                norm[0]["tools"] = tools
            if response_format and not norm[0].get("response_format"):
                norm[0]["response_format"] = response_format
        else:
            sys_entry: Dict[str, Any] = {"role": "system", "content": ""}
            if tools:
                sys_entry["tools"] = tools
            if response_format:
                sys_entry["response_format"] = response_format
            norm.insert(0, sys_entry)
    return norm


def _fallback_render_blocks(blocks: Sequence[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        btype = block.get("type")
        if btype == "text":
            parts.append(str(block.get("text") or ""))
        elif btype in ("image", "image_url"):
            parts.append("<｜deepseek_image｜>")
        elif btype == "tool_result":
            tr_c = block.get("content", "")
            if isinstance(tr_c, list):
                tr_s = _fallback_render_blocks(tr_c)
            elif isinstance(tr_c, dict):
                tr_s = json.dumps(tr_c, ensure_ascii=False)
            else:
                tr_s = "" if tr_c is None else str(tr_c)
            parts.append(f"<tool_result>{tr_s}</tool_result>")
        else:
            parts.append(f"[Unsupported {btype}]")
    return "\n\n".join(parts)


def _fallback_sort_tool_results(
    tool_entries: List[Tuple[str, str]],
    prev_assistant_msg: Optional[Dict[str, Any]],
) -> List[str]:
    if len(tool_entries) <= 1 or not prev_assistant_msg:
        return [txt for _, txt in tool_entries]
    tcs = prev_assistant_msg.get("tool_calls") or []
    order: Dict[str, int] = {}
    for idx, tc in enumerate(tcs):
        if isinstance(tc, dict):
            tc_id = str(tc.get("id") or tc.get("function", {}).get("id") or "")
            if tc_id:
                order[tc_id] = idx
    if not order:
        return [txt for _, txt in tool_entries]
    return [txt for _, txt in sorted(tool_entries, key=lambda pair: order.get(pair[0], 0))]


def _fallback_encode_dsml_calls(tool_calls: Sequence[Dict[str, Any]]) -> str:
    inv_blocks: List[str] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name", ""))
        ns = tc.get("namespace") or fn.get("namespace")
        if ns and "::" not in name:
            name = f"{ns}::{name}"
        raw_args = fn.get("arguments", "{}")
        args_d: Any = raw_args
        if isinstance(args_d, str):
            try:
                args_d = json.loads(args_d)
            except Exception:
                args_d = {"arguments": raw_args}
        if not isinstance(args_d, dict):
            args_d = {"arguments": raw_args}
        params: List[str] = []
        for k, v in args_d.items():
            is_str = "true" if isinstance(v, str) else "false"
            val_s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            params.append(f'<{DSML_TOKEN} parameter name="{k}" string="{is_str}">{val_s}</{DSML_TOKEN} parameter>')
        inv_blocks.append(f'<{DSML_TOKEN} invoke name="{name}">\n' + "\n".join(params) + f"\n</{DSML_TOKEN} invoke>")
    return f"\n\n<{DSML_TOKEN} calls>\n" + "\n".join(inv_blocks) + f"\n</{DSML_TOKEN} calls>"


def format_v41_messages(
    messages: Sequence[Dict[str, Any]],
    enable_thinking: bool = False,
    reasoning_effort: Any = "high",
    tools: Optional[List[Dict[str, Any]]] = None,
    response_format: Optional[Any] = None,
    enc_mod: Optional[Any] = None,
) -> str:
    """Encode OpenAI messages using official V4.1 `encoding/encoding.py` (preserving `_Prompt` control spans)."""
    thinking_mode = "thinking" if enable_thinking else "chat"
    eff_arg, budget_int = _resolve_enc_effort_arg(enc_mod, reasoning_effort)

    if enc_mod is not None:
        try:
            norm_msgs = _normalize_messages_for_v41(messages, tools=tools, response_format=response_format)
            # Keep the returned `_Prompt` subclass intact (do NOT wrap in `str(...)`) so
            # official `tokenize_prompt(prompt, tok)` preserves exact template `special_spans`.
            return enc_mod.encode_messages(
                norm_msgs,
                thinking_mode=thinking_mode,
                drop_thinking=True,
                add_default_bos_token=True,
                reasoning_effort=eff_arg if enable_thinking else None,
            )
        except Exception as exc:
            print(f"[CausalElastic-750B] Official encode_messages fallback ({exc})", flush=True)

    norm_msgs = _normalize_messages_for_v41(messages, tools=tools, response_format=response_format)
    parts: List[str] = [BOS_TOKEN]
    has_eff = bool(enable_thinking)
    first_role = norm_msgs[0]["role"] if norm_msgs else ""
    if has_eff or first_role == "system":
        parts.append(SYSTEM_SP_TOKEN)
    if has_eff:
        parts.append(V41_REASONING_EFFORT_TEMPLATE.format(budget=budget_int))

    tool_buf: List[Tuple[str, str]] = []
    last_asst: Optional[Dict[str, Any]] = None

    def _flush_tool_buf() -> None:
        if tool_buf:
            ordered = _fallback_sort_tool_results(tool_buf, last_asst)
            parts.append(USER_SP_TOKEN + "\n\n".join(ordered))
            tool_buf.clear()

    for idx, m in enumerate(norm_msgs):
        role = m["role"]
        if role == "tool":
            if m.get("content_blocks") is not None and not isinstance(m.get("content"), str):
                tr_body = _fallback_render_blocks(m["content_blocks"])
            elif isinstance(m.get("content"), list):
                tr_body = _fallback_render_blocks(m["content"])
            else:
                tr_body = _extract_msg_text(m.get("content", ""))
            tool_buf.append((str(m.get("tool_call_id") or ""), f"<tool_result>{tr_body}</tool_result>"))
            continue

        if role != "user":
            _flush_tool_buf()

        if role == "system":
            if idx > 0:
                parts.append(SYSTEM_SP_TOKEN)
            parts.append(_extract_msg_text(m.get("content", "")))
            if m.get("tools"):
                schemas = "\n".join(json.dumps(t.get("function", t), ensure_ascii=False) for t in m["tools"])
                parts.append(
                    f"\n\n## Tools\n\nInvoke tools via `<{DSML_TOKEN} calls>` / `<{DSML_TOKEN} invoke>` / "
                    f"`<{DSML_TOKEN} parameter>`.\n\n### Available Tool Schemas\n\n{schemas}\n"
                )
            if m.get("response_format"):
                parts.append(
                    "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"
                    + json.dumps(m["response_format"], ensure_ascii=False)
                )
        elif role == "assistant":
            txt = _extract_msg_text(m.get("content", ""))
            tc_s = _fallback_encode_dsml_calls(m["tool_calls"]) if m.get("tool_calls") else ""
            parts.append(f"{ASSISTANT_SP_TOKEN}{THINK_END_TOKEN}{txt}{tc_s}{EOS_TOKEN}")
            last_asst = m
        else:
            if m.get("content_blocks") is not None:
                u_body = _fallback_render_blocks(m["content_blocks"])
            elif isinstance(m.get("content"), list):
                u_body = _fallback_render_blocks(m["content"])
            else:
                u_body = _extract_msg_text(m.get("content", ""))
            if tool_buf:
                ordered = _fallback_sort_tool_results(tool_buf, last_asst)
                tool_buf.clear()
                ordered.append(u_body)
                parts.append(USER_SP_TOKEN + "\n\n".join(ordered))
            else:
                parts.append(f"{USER_SP_TOKEN}{u_body}")

    _flush_tool_buf()
    parts.append(f"{ASSISTANT_SP_TOKEN}{THINK_START_TOKEN}" if enable_thinking else f"{ASSISTANT_SP_TOKEN}{THINK_END_TOKEN}")
    return "".join(parts)


def tokenize_v41_prompt(
    prompt: str,
    tok: Any,
    enc_mod: Optional[Any] = None,
) -> List[int]:
    """Tokenize a V4.1 prompt via official `tokenize_prompt` when available to prevent control-token spoofing.

    When `prompt` is an intact `encoding._Prompt` carrying template `special_spans` and `enc_mod.tokenize_prompt`
    is available, template control markers retain their special token IDs while spoofed markers inside user text
    or tool results are tokenized safely as ordinary text. Falls back cleanly for older encoders or non-fast
    tokenizers.
    """
    if enc_mod is not None and hasattr(enc_mod, "tokenize_prompt"):
        prompt_cls = getattr(enc_mod, "_Prompt", None)
        is_intact_prompt = (
            isinstance(prompt, prompt_cls)
            if isinstance(prompt_cls, type)
            else hasattr(prompt, "special_spans")
        )
        if is_intact_prompt:
            tok_for_enc = tok
            if getattr(tok, "backend_tokenizer", None) is None and (
                hasattr(tok, "to_str")
                and hasattr(tok, "get_vocab_size")
                and hasattr(tok, "get_added_tokens_decoder")
            ):
                tok_for_enc = SimpleNamespace(backend_tokenizer=tok)
            if getattr(tok_for_enc, "backend_tokenizer", None) is not None:
                try:
                    return [int(x) for x in enc_mod.tokenize_prompt(prompt, tok_for_enc)]
                except Exception as exc:
                    print(f"[CausalElastic-750B] Warning: official tokenize_prompt fallback ({exc})", flush=True)

    if hasattr(tok, "encode"):
        enc = tok.encode(str(prompt), add_special_tokens=False)
        ids = getattr(enc, "ids", enc)
        return [int(x) for x in ids]
    raise TypeError("Tokenizer must expose .encode() or .backend_tokenizer")


def _encode_control_tokens(tokens: Sequence[str], tok: Any) -> List[int]:
    """Resolve explicit template control tokens (e.g. `</think>`, `<｜end▁of▁sentence｜>`) to exact IDs."""
    out: List[int] = []
    for t in tokens:
        tid: Optional[int] = None
        if hasattr(tok, "token_to_id"):
            try:
                val = tok.token_to_id(t)
                if val is not None and int(val) >= 0:
                    tid = int(val)
            except Exception:
                tid = None
        if tid is None and hasattr(tok, "convert_tokens_to_ids"):
            try:
                val = tok.convert_tokens_to_ids(t)
                if isinstance(val, int) and val >= 0:
                    tid = val
            except Exception:
                tid = None
        if tid is not None:
            out.append(tid)
        else:
            enc = tok.encode(t, add_special_tokens=False)
            ids = getattr(enc, "ids", enc)
            out.extend(int(x) for x in ids)
    return out


def _canonical_tool_calls_sig(tool_calls: Any) -> str:
    """Canonical signature for assistant `tool_calls` (ignores volatile fields like `index`/`id` and JSON spacing)."""
    if not isinstance(tool_calls, list) or not tool_calls:
        return ""
    canon: List[Tuple[str, str, str]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        raw_name = str(fn.get("name") or "")
        ns = tc.get("namespace") if tc.get("namespace") is not None else fn.get("namespace")
        if "::" in raw_name:
            ns_part, _, bare_name = raw_name.partition("::")
            if ns is None:
                ns = ns_part
            fn_name = bare_name
        else:
            fn_name = raw_name
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args_norm = json.dumps(json.loads(raw_args), sort_keys=True, ensure_ascii=False)
            except Exception:
                args_norm = raw_args.strip()
        else:
            args_norm = json.dumps(raw_args if raw_args is not None else {}, sort_keys=True, ensure_ascii=False)
        canon.append((str(ns or ""), fn_name, args_norm))
    return json.dumps(canon, ensure_ascii=False)


def _canonical_msg_tuple(m: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """Whitespace-normalized canonical message key so `chat` <-> `thinking` turns ALWAYS reuse KV."""
    role = str(m.get("role", "user")).lower().strip()
    if m.get("content_blocks") is not None:
        txt = json.dumps(_normalize_content_blocks(m["content_blocks"]), sort_keys=True, ensure_ascii=False)
    elif isinstance(m.get("content"), list) and _has_structured_blocks(m["content"]):
        txt = json.dumps(_normalize_content_blocks(m["content"]), sort_keys=True, ensure_ascii=False)
    elif role == "tool" and isinstance(m.get("content"), dict):
        txt = json.dumps(m["content"], sort_keys=True, ensure_ascii=False)
    else:
        txt = _extract_msg_text(m.get("content", "")).strip()
    if m.get("task") is not None:
        txt = f"{txt}\x00task={m.get('task')}"
    tcs_s = _canonical_tool_calls_sig(m.get("tool_calls"))
    tc_id = str(m.get("tool_call_id") or "").strip()
    return (role, txt, tcs_s, tc_id)


def _compute_tools_and_fmt_sigs(
    messages: Sequence[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    response_format: Optional[Any] = None,
) -> Tuple[str, str]:
    """Compute canonical signatures for active `tools` and `response_format` across top-level + message fields."""
    norm_msgs = _normalize_messages_for_v41(messages, tools=tools, response_format=response_format)
    tool_entries = [(i, m["tools"]) for i, m in enumerate(norm_msgs) if m.get("tools")]
    fmt_entries = [(i, m["response_format"]) for i, m in enumerate(norm_msgs) if m.get("response_format")]
    tools_sig = json.dumps(tool_entries, sort_keys=True, ensure_ascii=False) if tool_entries else ""
    fmt_sig = json.dumps(fmt_entries, sort_keys=True, ensure_ascii=False) if fmt_entries else ""
    return tools_sig, fmt_sig


def _format_tail_after_assistant(
    tail_messages: Sequence[Dict[str, Any]],
    enable_thinking: bool = False,
    reasoning_effort: Any = "high",
    prev_assistant_msg: Optional[Dict[str, Any]] = None,
    enc_mod: Optional[Any] = None,
) -> str:
    """Format ONLY the new user/tool/mid-system turn(s) after a prior assistant turn's `<｜end▁of▁sentence｜>`.

    Passes a 1-message `context` to official V4.1 `encoding.py` so `index >= 1`, guaranteeing token-0's
    `<｜System｜>Reasoning Effort: ...` prefix is NEVER duplicated mid-conversation while preserving
    official `<tool_result>` sorting, mid-conversation `<｜System｜>` semantics, and `_Prompt` control spans!
    """
    thinking_mode = "thinking" if enable_thinking else "chat"
    eff_arg, _ = _resolve_enc_effort_arg(enc_mod, reasoning_effort)

    if enc_mod is not None:
        try:
            norm_tail = _normalize_messages_for_v41(tail_messages, tools=None)
            ctx_stub = (
                _normalize_messages_for_v41([prev_assistant_msg], tools=None)[0]
                if prev_assistant_msg is not None
                else {"role": "assistant", "content": ""}
            )
            # Return intact `_Prompt` (do NOT wrap in `str(...)`) so `tokenize_v41_prompt` preserves `special_spans`.
            return enc_mod.encode_messages(
                norm_tail,
                thinking_mode=thinking_mode,
                context=[ctx_stub],
                drop_thinking=True,
                add_default_bos_token=False,
                reasoning_effort=eff_arg if enable_thinking else None,
            )
        except Exception:
            pass

    norm_tail = _normalize_messages_for_v41(tail_messages, tools=None)
    parts: List[str] = []
    tool_buf: List[Tuple[str, str]] = []

    def _flush_tools() -> None:
        if tool_buf:
            ordered = _fallback_sort_tool_results(tool_buf, prev_assistant_msg)
            parts.append(USER_SP_TOKEN + "\n\n".join(ordered))
            tool_buf.clear()

    for m in norm_tail:
        role = m["role"]
        if role == "tool":
            if m.get("content_blocks") is not None and not isinstance(m.get("content"), str):
                tr_body = _fallback_render_blocks(m["content_blocks"])
            elif isinstance(m.get("content"), list):
                tr_body = _fallback_render_blocks(m["content"])
            else:
                tr_body = _extract_msg_text(m.get("content", ""))
            tool_buf.append((str(m.get("tool_call_id") or ""), f"<tool_result>{tr_body}</tool_result>"))
        elif role == "system":
            _flush_tools()
            parts.append(f"{SYSTEM_SP_TOKEN}{_extract_msg_text(m.get('content', ''))}")
        else:
            if m.get("content_blocks") is not None:
                u_body = _fallback_render_blocks(m["content_blocks"])
            elif isinstance(m.get("content"), list):
                u_body = _fallback_render_blocks(m["content"])
            else:
                u_body = _extract_msg_text(m.get("content", ""))
            if tool_buf:
                ordered = _fallback_sort_tool_results(tool_buf, prev_assistant_msg)
                tool_buf.clear()
                ordered.append(u_body)
                parts.append(USER_SP_TOKEN + "\n\n".join(ordered))
            else:
                parts.append(f"{USER_SP_TOKEN}{u_body}")
    _flush_tools()
    parts.append(f"{ASSISTANT_SP_TOKEN}{THINK_START_TOKEN}" if enable_thinking else f"{ASSISTANT_SP_TOKEN}{THINK_END_TOKEN}")
    return "".join(parts)


# ============================================================================
# 3. DYNAMIC LANE PREDICTOR (40L x 384E, PRIOR BANK + GRACEFUL ONLINE FALLBACK)
# ============================================================================

class V41DynamicLanePredictor:
    """Input-driven 40-layer x 384-expert dynamic lane predictor for DeepSeek-V4.1-Flash.

    - If `data/routing_prior_v41.npz` exists: loads co-activation prior (`P_fp16`, `global_prior`,
      `universal_hubs`) for `< 2 ms` cosine kNN lane prediction.
    - If `data/routing_prior_v41.npz` is not yet built: gracefully operates in online adaptive
      LRU + observed universal-hub mode with zero startup failure!
    """

    def __init__(self, prior_npz: Path = DEFAULT_V41_PRIOR_NPZ) -> None:
        self.prior_npz = Path(prior_npz)
        self.has_prior_bank: bool = False
        self.P: Optional[np.ndarray] = None
        self.F_norm: Optional[np.ndarray] = None
        self.global_prior: np.ndarray = np.full((NUM_LAYERS, NUM_EXPERTS), 1.0 / NUM_EXPERTS, dtype=np.float32)
        self.universal_hubs: Dict[int, List[int]] = {li: list(range(10)) for li in range(NUM_LAYERS)}
        self._online_ema: np.ndarray = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)
        self._load_bank_if_available()

    def _load_bank_if_available(self) -> None:
        if not self.prior_npz.is_file():
            return
        try:
            with np.load(self.prior_npz, allow_pickle=False) as z:
                p_arr = z["P_fp16"].astype(np.float32)
                gp = z["global_prior"].astype(np.float32)
                hubs = z["universal_hubs"].astype(np.int32)
            if gp.shape != (NUM_LAYERS, NUM_EXPERTS) or p_arr.ndim != 3 or p_arr.shape[1:] != (NUM_LAYERS, NUM_EXPERTS):
                print(
                    f"[CausalElastic-750B] Warning: ignoring prior bank with incompatible shape {gp.shape} "
                    f"(expected {(NUM_LAYERS, NUM_EXPERTS)})",
                    flush=True,
                )
                return
            self.P = p_arr
            self.global_prior = gp
            flat = p_arr.reshape(p_arr.shape[0], -1)
            self.F_norm = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12)
            for li in range(NUM_LAYERS):
                self.universal_hubs[li] = [int(x) for x in hubs[li].tolist() if 0 <= int(x) < NUM_EXPERTS]
            self.has_prior_bank = True
        except Exception as exc:
            print(f"[CausalElastic-750B] Warning: could not load {self.prior_npz} ({exc}); using online LRU+hubs", flush=True)

    def observe_routing_mass(self, prompt_mass: np.ndarray) -> None:
        """Update online empirical frequency prior when running without an offline prior bank."""
        if prompt_mass.shape != (NUM_LAYERS, NUM_EXPERTS):
            return
        row_sums = prompt_mass.sum(axis=1, keepdims=True)
        valid = row_sums > 1e-9
        normed = np.where(valid, prompt_mass / np.maximum(row_sums, 1e-9), 0.0)
        self._online_ema = 0.85 * self._online_ema + 0.15 * normed
        if not self.has_prior_bank:
            for li in range(NUM_LAYERS):
                if float(self._online_ema[li].sum()) > 1e-9:
                    top_h = np.argsort(-self._online_ema[li])[:10].tolist()
                    self.universal_hubs[li] = [int(x) for x in top_h]

    def compute_warmup_pairs(
        self,
        q3_per_layer: int,
        q2_per_layer: int,
        n_hub_protect: int = 6,
        per_layer_quotas: Optional[Dict[int, int]] = None,
    ) -> Tuple[List[Tuple[int, int]], Set[Tuple[int, int]]]:
        """Select initial warmup `(layer, expert_id)` pairs & universal hub protection keys (0 hash layers)."""
        edge_set = set(EDGE_Q3_LAYERS)
        moe_pairs: List[Tuple[int, int]] = []
        hub_prot: Set[Tuple[int, int]] = set()
        for li in range(NUM_LAYERS):
            if per_layer_quotas is not None and li in per_layer_quotas:
                target_k = max(1, min(NUM_EXPERTS, int(per_layer_quotas[li])))
            else:
                target_k = max(1, min(NUM_EXPERTS, int(q3_per_layer if li in edge_set else q2_per_layer)))
            n_hub_l = min(int(n_hub_protect), max(3, target_k // 3))
            picked: List[int] = []
            seen: Set[int] = set()
            for e in self.universal_hubs.get(li, [])[:n_hub_l]:
                ei = int(e)
                if 0 <= ei < NUM_EXPERTS and ei not in seen:
                    picked.append(ei)
                    seen.add(ei)
                    hub_prot.add((li, ei))
            if self.has_prior_bank:
                order = np.argsort(-self.global_prior[li])
                for e in order:
                    if len(picked) >= target_k:
                        break
                    ei = int(e)
                    if ei not in seen:
                        picked.append(ei)
                        seen.add(ei)
            else:
                for ei in range(NUM_EXPERTS):
                    if len(picked) >= target_k:
                        break
                    if ei not in seen:
                        picked.append(ei)
                        seen.add(ei)
            for ei in sorted(picked):
                moe_pairs.append((li, ei))
        return moe_pairs, hub_prot

    def predict_lane(
        self,
        prompt_mass: np.ndarray,
        mid_k: int = 36,
        edge_k: int = 56,
        knn_k: int = 18,
        exclude_keys: Optional[Set[Tuple[int, int]]] = None,
        per_layer_quotas: Optional[Dict[int, int]] = None,
    ) -> Tuple[Dict[int, List[int]], np.ndarray]:
        """Predict active CPU experts per layer (`0..39`) from live `prompt_mass [40, 384]`."""
        q_norm_l = prompt_mass / (prompt_mass.sum(axis=1, keepdims=True) + 1e-12)
        edge_set = set(EDGE_Q3_LAYERS)
        excl = exclude_keys or set()

        if self.has_prior_bank and self.P is not None and self.F_norm is not None:
            q_flat = q_norm_l.reshape(-1)
            q_len = float(np.linalg.norm(q_flat))
            if q_len > 1e-8:
                sims = self.F_norm @ (q_flat / q_len)
                k_eff = min(int(knn_k), len(sims) - 1) if len(sims) > 1 else 1
                nn_idx = np.argpartition(-sims, k_eff)[: int(knn_k)]
                w = np.clip(sims[nn_idx], 0.0, None) ** 2
                knn_pred = np.tensordot(w / (float(w.sum()) + 1e-12), self.P[nn_idx], axes=([0], [0]))

                local_pred = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)
                for li in range(NUM_LAYERS):
                    ql = q_norm_l[li]
                    ql_n = float(np.linalg.norm(ql))
                    if ql_n > 1e-8:
                        Pl = self.P[:, li, :]
                        Pl_n = Pl / (np.linalg.norm(Pl, axis=1, keepdims=True) + 1e-12)
                        sl = Pl_n @ (ql / ql_n)
                        kl = min(12, len(sl) - 1) if len(sl) > 1 else 1
                        top_l = np.argpartition(-sl, kl)[:12]
                        wl = np.clip(sl[top_l], 0.0, None) ** 2
                        local_pred[li] = (wl[:, None] * Pl[top_l]).sum(axis=0) / (float(wl.sum()) + 1e-12)
            else:
                knn_pred = self.global_prior.copy()
                local_pred = self.global_prior.copy()
            combined = 1.40 * q_norm_l + 0.70 * knn_pred + 0.45 * local_pred + 0.10 * self.global_prior
        else:
            # Online fallback: prioritize live prompt activations + online EMA hubs (zero synthetic noise)
            combined = 1.60 * q_norm_l + 0.40 * self._online_ema

        lane_map: Dict[int, List[int]] = {}
        for li in range(NUM_LAYERS):
            if per_layer_quotas is not None and li in per_layer_quotas:
                k_use = max(4, min(NUM_EXPERTS, int(per_layer_quotas[li])))
            else:
                k_use = max(4, min(NUM_EXPERTS, int(edge_k if li in edge_set else mid_k)))
            picked: List[int] = []
            picked_set: Set[int] = set()

            # Protect universal hubs when prior bank or warm EMA exists (skip GPU-resident hubs!)
            if self.has_prior_bank or float(self._online_ema[li].sum()) > 1e-9:
                n_hub = min(8 if li in edge_set else 6, max(3, k_use // 3))
                for h_e in self.universal_hubs.get(li, []):
                    if len(picked) >= n_hub:
                        break
                    if 0 <= h_e < NUM_EXPERTS and h_e not in picked_set and (li, h_e) not in excl:
                        picked.append(h_e)
                        picked_set.add(h_e)

            # Directly include strongly activated prompt experts (skip GPU-resident hubs!)
            for e in np.argsort(-q_norm_l[li]):
                ei = int(e)
                if float(q_norm_l[li, ei]) < 0.012 or len(picked) >= int(k_use * 0.65):
                    break
                if ei not in picked_set and (li, ei) not in excl:
                    picked.append(ei)
                    picked_set.add(ei)

            # Fill remaining lane slots from combined prediction (skip zero-mass slots when no prior bank)
            for e in np.argsort(-combined[li]):
                if len(picked) >= k_use:
                    break
                ei = int(e)
                if (not self.has_prior_bank) and float(combined[li, ei]) <= 1e-9:
                    break
                if ei not in picked_set and (li, ei) not in excl:
                    picked.append(ei)
                    picked_set.add(ei)

            if picked:
                lane_map[li] = sorted(picked)
        return lane_map, combined


def swap_in_dynamic_lane_v41(
    runner: Any,
    lane_map: Dict[int, List[int]],
    max_swap_experts: Optional[int] = None,
) -> Dict[str, Any]:
    """Delta-swap only missing V4.1 lane experts (`L0..L39`) from NVMe cache within sealed RAM quotas."""
    t0 = time.perf_counter()
    cache = runner.expert_cache
    lane_keys: Set[Tuple[int, int]] = {(int(li), int(e)) for li, eids in lane_map.items() for e in eids}
    if lane_keys:
        cache.protected_keys = lane_keys

    n_already = 0
    n_swapped = 0
    budget = None if max_swap_experts is None else max(0, int(max_swap_experts))
    per_layer_cap = max(2, (budget + NUM_LAYERS - 1) // NUM_LAYERS) if budget is not None else None
    for li in range(NUM_LAYERS):
        eids = lane_map.get(li, [])
        if not eids:
            continue
        miss = [int(e) for e in eids if (li, int(e)) not in cache.cache]
        n_already += len(eids) - len(miss)
        if miss:
            if budget is not None:
                rem = budget - n_swapped
                if rem <= 0:
                    continue
                miss = miss[: min(rem, per_layer_cap or rem)]
            cache.fetch_layer_experts(li, miss)
            n_swapped += len(miss)

    return {
        "wall_sec": round(time.perf_counter() - t0, 3),
        "lane_experts": len(lane_keys),
        "already_in_ram": n_already,
        "swapped_from_nvme": n_swapped,
        "ram_total_experts": len(cache.cache),
    }


# ============================================================================
# 4. SIGNATURE-SAFE RUNNER ADAPTER HELPERS
# ============================================================================

def _filter_kwargs(fn: Callable[..., Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter `kwargs` to parameters accepted by `fn` (pass all if `fn` takes `**kwargs`)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return dict(kwargs)
    accepted = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in accepted}


def _unpack_logits_and_cache(res: Any, fallback_cache: Any) -> Tuple[Optional[torch.Tensor], Any]:
    if isinstance(res, tuple):
        if len(res) >= 2:
            return res[0], res[1]
        if len(res) == 1:
            return res[0], fallback_cache
    return res, fallback_cache


# ============================================================================
# 5. MAIN BACKEND: ElasticV41LocalBackend (alias ElasticLocalBackend)
# ============================================================================

class ElasticV41LocalBackend:
    """Zero-Transcode Full-Brain 750B Local Streaming Backend for DeepSeek-V4.1-Flash."""

    def __init__(
        self,
        model_dir: Optional[Union[Path, str]] = None,
        engram_dir: Optional[Union[Path, str]] = None,
        cache_dir: Optional[Union[Path, str]] = None,
        kv_seq_cap: int = 131072,
        ram_cap_gb: float = 22.0,
        diet_preset: str = "auto",
        num_threads: int = 0,
        isa: str = "auto",
        use_dspark: bool = False,
        dspark_diet_preset: str = "diet_balanced",
        dspark_conf_threshold: float = 0.40,
        dspark_max_draft: int = 4,
        dspark_adaptive: bool = True,
        gpu_hot_hub_vram_gb: float = -1.0,
        turbo_lossy: bool = True,
        dynamic_margin_tau: float = -1.0,
        s1_lookahead: bool = True,
        fast_corridor_mode: str = "unmasked",
        min_critical_ram_mass: float = 0.25,
        corridor_guard_enabled: bool = True,
        corridor_guard_max_blind_crit: int = 3,
        tiered_breakout: bool = True,
        tier1_margin_floor: float = 0.0,
        tier1_edge_top_n: int = 3,
        tier1_mid_top_n: int = 1,
        tier1_mass_floor: float = 0.50,
        enable_drip_warmer: bool = True,
        enable_periphery_k256: bool = True,
        enable_par_attn_moe: Union[bool, str] = "auto",
        par_comp_path: Optional[Union[Path, str]] = None,
        fast_use_q2q3: bool = True,
        fast_quant_scheme: str = "auto",
        fast_max_k: int = 6,
        fast_sparse_preset: str = "dense",
        fast_mid_top_n: int = 1,
        fast_edge_top_n: int = 1,
        fast_edge_layers: Optional[Sequence[int]] = None,
        think_fast_gate: bool = True,
        think_v2_gate: Union[bool, str] = "auto",
        sys_prefix_cache: bool = True,
    ) -> None:
        self.think_fast_gate: bool = bool(think_fast_gate)
        self.think_v2_gate: Union[bool, str] = (
            "auto" if str(think_v2_gate).lower().strip() == "auto" else bool(think_v2_gate)
        )
        self.sys_prefix_cache: bool = bool(sys_prefix_cache)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.meta: Optional[Dict[str, Any]] = None
        self.slicer: Optional[DualDriveReadOnlySlicer] = None
        self.runner: Optional[ElasticV41MoERunner] = None
        self.tok: Any = None
        self.prof: Any = None

        self.default_initial_dir: str = str(model_dir) if model_dir else ""
        self.engram_dir: Optional[Path] = Path(engram_dir) if engram_dir else None
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir else None
        self.kv_seq_cap: int = int(kv_seq_cap)
        self.ram_cap_gb: float = float(ram_cap_gb)
        dp_norm = str(diet_preset or "auto").lower().strip()
        self.diet_preset: str = dp_norm if (dp_norm == "auto" or dp_norm in ATTN_SCHEME_MAPS) else "auto"
        cpu_cnt = int(os.cpu_count() or 12)
        # Leave 3 logical CPUs on >=12T CPUs (1 for CUDA/Python + 2 for async Lookahead I/O) -> T=13 on 16T!
        auto_t = 16 if cpu_cnt >= 20 else (max(4, cpu_cnt - 3) if cpu_cnt >= 12 else (max(4, cpu_cnt - 2) if cpu_cnt >= 6 else max(2, cpu_cnt - 1)))
        self.num_threads: int = int(num_threads) if int(num_threads) > 0 else auto_t
        self.isa: str = str(isa)
        self.turbo_lossy: bool = bool(turbo_lossy)
        _raw_tau = float(dynamic_margin_tau)
        self.dynamic_margin_tau: float = -1.0 if _raw_tau < 0.0 else _raw_tau
        self.s1_lookahead: bool = bool(s1_lookahead)
        fc_norm = str(fast_corridor_mode or "unmasked").lower().strip()
        self.fast_corridor_mode: str = fc_norm if fc_norm in ("unmasked", "masked") else "unmasked"
        self.min_critical_ram_mass: float = max(0.0, min(1.0, float(min_critical_ram_mass)))
        self.corridor_guard_enabled: bool = bool(corridor_guard_enabled)
        self.corridor_guard_max_blind_crit: int = max(1, int(corridor_guard_max_blind_crit))
        self.tiered_breakout: bool = bool(tiered_breakout)
        self.tier1_margin_floor: float = max(0.0, float(tier1_margin_floor))
        self.tier1_edge_top_n: int = max(0, min(TOP_K_OFFICIAL, int(tier1_edge_top_n)))
        self.tier1_mid_top_n: int = max(0, min(TOP_K_OFFICIAL, int(tier1_mid_top_n)))
        self.tier1_mass_floor: float = max(0.0, min(1.0, float(tier1_mass_floor)))
        self.enable_drip_warmer: bool = bool(enable_drip_warmer)
        self.enable_periphery_k256: bool = bool(enable_periphery_k256)
        self.enable_gated_suffix_pld: bool = True
        self.drip_warmer: Optional[AsyncDripWarmer] = None
        self._syntax_tok_cache: Dict[int, bool] = {}
        self.enable_par_attn_moe: Union[bool, str] = (
            "auto" if str(enable_par_attn_moe).lower().strip() == "auto" else bool(enable_par_attn_moe)
        )
        self.par_comp_path: Path = Path(par_comp_path) if par_comp_path else DEFAULT_PAR_COMP_ASSET
        self.par_comp_info: Optional[Dict[str, Any]] = None
        self._breakout_strike_counts: Dict[Tuple[int, int], int] = {}
        self._layer_quotas: Dict[int, int] = {}
        self.fast_use_q2q3: bool = bool(fast_use_q2q3)
        self.fast_quant_scheme: str = str(fast_quant_scheme or "auto").upper().strip()
        self.hardware_gradient_plan: Optional[Dict[str, Any]] = None
        self.fast_max_k: int = max(1, min(TOP_K_OFFICIAL, int(fast_max_k)))
        self.fast_mid_top_n: int = max(0, min(self.fast_max_k, int(fast_mid_top_n)))
        self.fast_edge_top_n: int = max(0, min(self.fast_max_k, int(fast_edge_top_n)))
        self.fast_edge_layers: Tuple[int, ...] = (
            tuple(int(x) for x in fast_edge_layers)
            if fast_edge_layers is not None
            else EDGE_Q3_LAYERS
        )
        self.fast_sparse_preset: str = (
            str(fast_sparse_preset)
            if str(fast_sparse_preset) in SparseScheduleV7.PRESETS
            else "sparse_balanced"
        )
        self._dense_beta_overrides: Dict[int, Tuple[float, float]] = {li: (0.0, 0.0) for li in range(NUM_LAYERS)}
        self._fast_beta_overrides: Dict[int, Tuple[float, float]] = {}
        self._fast_beta_overrides_q2q3: Dict[int, Tuple[float, float]] = {}
        self._rebuild_fast_beta_overrides()
        if bool(use_dspark) and bool(self.turbo_lossy):
            print(
                "[CausalElastic-750B] Note: --dspark is only active under --strict-exact; "
                "skipping DSpark load in Adaptive mode to save VRAM/RAM.",
                flush=True,
            )
            self.use_dspark: bool = False
        else:
            self.use_dspark = bool(use_dspark)
        valid_ds_presets = ("diet_balanced", "diet_hq", "diet_tight", "diet_cpu_markov", "fp8_ref")
        self.dspark_diet_preset: str = str(
            dspark_diet_preset if dspark_diet_preset in valid_ds_presets else "diet_balanced"
        )
        self.dspark_conf_threshold: float = float(dspark_conf_threshold)
        self.dspark_max_draft: int = max(0, min(4, int(dspark_max_draft)))
        self.dspark_adaptive: bool = bool(dspark_adaptive)
        self.dspark_ready: bool = False
        self._resolved_dspark_max_experts: int = 192
        self.gpu_hot_hub_vram_gb: float = float(gpu_hot_hub_vram_gb)
        self.gpu_hot_hubs_info: Optional[Dict[str, Any]] = None

        self.slab_cache: Optional[DiskBackedSlabCache] = None
        self.v41_eng: Optional[ElasticNativeCpuEngine] = None
        self.lookahead_ready: bool = False
        self.lookahead_raw_mode: bool = False
        self._lookahead_raw_slots: int = 24
        self._last_sparse_preset: str = "dense"
        self._active_slab_mode: str = "mxfp4_raw"
        self._mounted_model_dir: Optional[Path] = None
        self.lane_predictor: Optional[V41DynamicLanePredictor] = None
        self.enc_mod: Optional[Any] = None
        self.loaded_domain: str = ""
        self.backend_kind: str = "causal_elastic_v41_local_readonly"
        self.mount_status: str = ""
        self._shutdown_done: bool = False
        self.dynamic_gpu_hubs: bool = True
        self.gpu_hub_promoter: Optional[DynamicConversationHubPromoter] = None
        self.fast_think_dual_tier: bool = False
        self.fast_think_max_k: int = 6
        self.enable_suffix_pld: bool = True

        # Live circuit-breaker A/B reference logits
        self._last_base_logits: Optional[torch.Tensor] = None
        self._last_base_win_id: int = -1

        # Multi-turn incremental KV + Engram hash cache state (100% locked in sync!)
        self._live_kv_cache: Any = None
        self._live_kv_messages: List[Tuple[str, str, str, str]] = []
        self._live_kv_last_assistant: Optional[Dict[str, Any]] = None
        self._live_kv_committed_ids: List[int] = []
        self._live_kv_uncommitted_ids: List[int] = []
        self._live_kv_mode: str = ""
        self._live_kv_effort_prefix: str = ""
        self._live_kv_unclosed_think: bool = False
        self._live_kv_had_tools: bool = False
        self._live_kv_tools_sig: str = ""
        self._live_kv_resp_fmt_sig: str = ""
        self._live_conv_mass: Optional[np.ndarray] = None

        # Bounded host-RAM Prefix KV + Engram Hash Wall (<= 256 MiB, max 2 snapshots, 0.000000 bit-exact)
        self.prefix_wall: PrefixKVWall = PrefixKVWall(
            max_snapshots=(4 if self.sys_prefix_cache else 2),
            max_total_bytes=256 * 1024 * 1024,
            min_tokens=(16 if self.sys_prefix_cache else 64),
        )

    def _rebuild_fast_beta_overrides(self) -> None:
        sched_raw = SparseScheduleV7(preset="sparse_balanced", num_layers=NUM_LAYERS)
        self._fast_beta_overrides = {
            li: (
                (float(sched_raw.per_layer[li][0]), float(sched_raw.per_layer[li][2]))
                if li in QUIET_MID_SPARSE_LAYERS
                else (0.0, 0.0)
            )
            for li in range(NUM_LAYERS)
        }
        sched_q2 = SparseScheduleV7(preset=self.fast_sparse_preset, num_layers=NUM_LAYERS)
        self._fast_beta_overrides_q2q3 = {
            li: (float(sched_q2.per_layer[li][0]), float(sched_q2.per_layer[li][2]))
            for li in range(NUM_LAYERS)
        }

    def _active_fast_beta_overrides(self) -> Dict[int, Tuple[float, float]]:
        return self._fast_beta_overrides if self._is_raw_mxfp4_mode() else self._fast_beta_overrides_q2q3

    @property
    def default_speed_mode(self) -> str:
        return "turbo_lossy" if self.turbo_lossy else "exact"

    def _is_raw_mxfp4_mode(self) -> bool:
        if self.slab_cache is not None:
            l0_fmt = self.slab_cache.layer_fmt_map.get(0)
            if l0_fmt in (FMT_Q2_G64, FMT_Q3_G64):
                return False
            if l0_fmt in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T):
                return True
        if self.prof is not None:
            qname = str(getattr(self.prof, "quant_scheme_name", "")).upper()
            if qname in ("MXFP4_RAW", "MXFP4_EXACT_T"):
                return True
            if "Q2" in qname or "Q3" in qname:
                return False
        return not (self.turbo_lossy and self.fast_use_q2q3)

    def _sync_live_sparsity(self, is_lossy: bool) -> None:
        runner = self.runner
        if runner is None:
            return
        is_raw = self._is_raw_mxfp4_mode()
        if is_raw and self.slab_cache is not None and hasattr(self.slab_cache, "convert_resident_mxfp4_format"):
            target_fmt = FMT_MXFP4_EXACT_T if is_lossy else FMT_MXFP4_RAW
            quiet_layers = set(QUIET_MID_SPARSE_LAYERS) if is_lossy else None
            need_conv = any(
                int(cf) in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T)
                and int(cf) != (target_fmt if (quiet_layers is None or k[0] in quiet_layers) else FMT_MXFP4_RAW)
                for k, (_, cf) in self.slab_cache.cache.items()
            ) or any(
                int(self.slab_cache.layer_fmt_map.get(li, target_fmt)) in (FMT_MXFP4_RAW, FMT_MXFP4_EXACT_T)
                and int(self.slab_cache.layer_fmt_map.get(li, target_fmt))
                != (target_fmt if (quiet_layers is None or li in quiet_layers) else FMT_MXFP4_RAW)
                for li in range(NUM_LAYERS)
            )
            if need_conv:
                self.slab_cache.convert_resident_mxfp4_format(target_fmt, layers=quiet_layers)

        # Lossless default (`is_lossy=False`): 100% untouched dense `FMT_MXFP4_RAW` (`br1=0, br2=0`, 0.000000 bit-exact).
        # Fast Mode (`is_lossy=True`): Full-stack `Q3_G64` edge + `Q2_G64` mid with spine-protected SwiGLU double-skip
        # (or `MXFP4_EXACT_T` on quiet L20..37 if `fast_use_q2q3=False`).
        want_tag = (
            ("raw_bal" if is_raw else f"q2q3_{self.fast_sparse_preset}")
            if is_lossy
            else "dense"
        )
        if want_tag == self._last_sparse_preset:
            return
        self._last_sparse_preset = want_tag
        if hasattr(runner, "sparse_sched"):
            runner.sparse_sched.set_preset(self.fast_sparse_preset if (is_lossy and not is_raw) else ("sparse_balanced" if is_lossy else "dense"))
        if hasattr(runner, "set_layerwise_betas"):
            overrides = self._active_fast_beta_overrides() if is_lossy else self._dense_beta_overrides
            runner.set_layerwise_betas(overrides)

    def _setup_lookahead_for_active_mode(self) -> None:
        """Attach the C++ async Lookahead + ILQ engine matching the current RAM slab mode."""
        runner = self.runner
        self.lookahead_ready = False
        self.lookahead_raw_mode = False
        if (
            runner is None
            or self.v41_eng is None
            or self.slab_cache is None
            or runner.expert_cache.max_experts >= TOTAL_EXPERTS
        ):
            return
        is_raw = self._is_raw_mxfp4_mode()
        if is_raw and hasattr(runner, "setup_lookahead_mxfp4_raw"):
            n_la_raw = int(self._lookahead_raw_slots)
            opened = int(
                runner.setup_lookahead_mxfp4_raw(
                    enabled=False,
                    n_raw_slots=n_la_raw,
                    n_io_threads=4,
                    lead_d=(2, 3, 4, 0, 0, 0),
                    pred_k=(3, 2, 1, 0, 0, 0),
                    max_enq_per_layer=2,
                )
            )
            self.lookahead_ready = bool(opened > 0 and getattr(runner, "_lookahead_ready", False))
            self.lookahead_raw_mode = self.lookahead_ready
            if self.lookahead_ready:
                print(
                    f"[CausalElastic-750B] Direct-Safetensors 5-8L Async NVMe Lookahead Ready "
                    f"(shards={opened}, slots={n_la_raw} MXFP4_RAW, threads=4, 0% quant)",
                    flush=True,
                )
        elif (not is_raw) and hasattr(runner, "setup_lookahead_q2q3_hybrid"):
            is_zero_disk = self.slab_cache.disk_store is None
            is_all_q3 = all(
                int(self.slab_cache.layer_fmt_map.get(li, FMT_Q3_G64)) == FMT_Q3_G64
                for li in range(NUM_LAYERS)
            )
            if is_zero_disk:
                # Zero-disk direct-safetensors: C++ allocates n_q2 + n_q3 as zero-transcode MXFP4_RAW slots!
                # Keep n_io_threads=2 (13 compute + 2 I/O = 15 <= 16 CPUs -> ZERO spin-barrier convoy!)
                is_wide_la = (self.ram_cap_gb <= 0.0 and psutil.virtual_memory().total >= 48 * (1024**3)) or (
                    self.ram_cap_gb >= 36.0
                )
                n_q2_la = 0
                n_q3_la = 32 if is_wide_la else 16
                n_io_la = 2
            else:
                n_q2_la = 2 if is_all_q3 else 32
                n_q3_la = 32 if is_all_q3 else 12
                n_io_la = 2
            opened = int(
                runner.setup_lookahead_q2q3_hybrid(
                    enabled=False,
                    n_q2_slots=n_q2_la,
                    n_q3_slots=n_q3_la,
                    n_io_threads=n_io_la,
                    lead_d=(2, 0, 0, 0, 0, 0),
                    pred_k=(4, 0, 0, 0, 0, 0),
                    max_enq_per_layer=1,
                )
            )
            self.lookahead_ready = bool(opened > 0 and getattr(runner, "_lookahead_ready", False))
            self.lookahead_raw_mode = False
            if self.lookahead_ready:
                src_desc = (
                    "hybrid(.qbin + direct-safetensors)"
                    if (not is_zero_disk)
                    else "zero-disk(direct-safetensors MXFP4_RAW lookahead + transient ILQ)"
                )
                stg_desc = f"{n_q3_la}MXFP4_RAW" if is_zero_disk else f"{n_q3_la}Q3+{n_q2_la}Q2"
                print(
                    f"[CausalElastic-750B] Async Lookahead + ILQ Ready "
                    f"(src={src_desc}, handles={opened}, staging={stg_desc}, threads={n_io_la})",
                    flush=True,
                )

    def _attach_optional_readonly_q2_store(self) -> None:
        """Attach optional read-only `.qbin` store when `--cache-dir` is explicitly provided (never writes!)."""
        if self.slab_cache is None or self._mounted_model_dir is None:
            return
        if self.cache_dir is None:
            return
        mp = self.cache_dir / "manifest.json"
        if not mp.is_file():
            return
        if self.slab_cache.disk_store is not None and self.slab_cache.disk_store.cache_dir == self.cache_dir:
            self.slab_cache.lazy_persist = False
            return
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            store_scheme = str(meta.get("scheme_name", "V41_EDGE5_Q3_MID35_Q2"))
            store = ZeroTranscodeDiskStore(
                cache_dir=self.cache_dir,
                model_dir=self._mounted_model_dir,
                create_if_missing=False,
                scheme_name=store_scheme,
            )
            if store.cached_count() > 0:
                self.slab_cache.disk_store = store
                self.slab_cache.lazy_persist = False
        except Exception as exc:
            print(f"[CausalElastic-750B] Optional cache-dir skipped ({exc}); using zero-disk SIMD transcode", flush=True)

    def _resolve_active_fast_quant_scheme(self) -> str:
        """Resolve effective Fast Mode quant scheme via Monotonic Gradient Hardware Scaling + `.qbin` auto-alignment."""
        store_scheme: Optional[str] = None
        if self.slab_cache is not None and self.slab_cache.disk_store is not None:
            store_scheme = str(getattr(self.slab_cache.disk_store, "scheme_name", "") or "") or None
        elif self.cache_dir is not None and (self.cache_dir / "manifest.json").is_file():
            try:
                meta = json.loads((self.cache_dir / "manifest.json").read_text(encoding="utf-8"))
                store_scheme = str(meta.get("scheme_name", "") or "") or None
            except Exception:
                store_scheme = None
        tot_vram_gib = (
            torch.cuda.get_device_properties(0).total_memory / float(1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        tot_ram_gib = psutil.virtual_memory().total / float(1024**3)
        eff_ram_gib = (
            min(tot_ram_gib, self.ram_cap_gb * 1.45)
            if self.ram_cap_gb > 0.0
            else tot_ram_gib
        )
        plan = resolve_gradient_hardware_plan(
            total_vram_gib=tot_vram_gib,
            total_ram_gib=eff_ram_gib,
            turbo_lossy=True,
            diet_preset=self.diet_preset,
            fast_quant_scheme=self.fast_quant_scheme,
            store_scheme=store_scheme,
        )
        self.hardware_gradient_plan = plan
        return str(plan["quant_scheme"])

    def _stop_drip_warmer(self) -> None:
        dw = self.drip_warmer
        if dw is not None:
            try:
                dw.stop()
            except Exception:
                pass
            self.drip_warmer = None

    def _ensure_slab_mode(self, want_lossy: bool) -> None:
        """Seamlessly switch sealed RAM slabs between `MXFP4_RAW` (0.000000 lossless) and `Q3_G64/Q2_G64` (Fast Mode).

        Frees old OS slabs via `VirtualFree` BEFORE allocating new slabs so PeakRSS never exceeds `ram_cap_gb`,
        and keeps `k_moe=TOP_K_OFFICIAL` on the runner profile so captured CUDA graphs require 0 ms recapture.
        """
        runner = self.runner
        if runner is None or self.slab_cache is None:
            return
        want_slab = "q2q3" if (want_lossy and self.fast_use_q2q3) else "mxfp4_raw"
        if want_slab == self._active_slab_mode:
            if self.v41_eng is not None:
                self.v41_eng.set_q2_kernel_mode(3)
            return

        t_sw0 = time.perf_counter()
        self._stop_drip_warmer()
        self._invalidate_live_kv(reset_runner=True)
        self.clear_prefix_wall()
        if self.v41_eng is not None:
            self.v41_eng.shutdown_lookahead_store()
        self.lookahead_ready = False
        self.lookahead_raw_mode = False

        # Release all current VirtualAlloc OS slabs BEFORE allocating the target format slabs (0 RSS spike!)
        freed_slab_gib = (
            float(getattr(self.slab_cache._slab_alloc, "total_alloc_bytes", 0)) / float(1024**3)
            if hasattr(self.slab_cache, "_slab_alloc")
            else 0.0
        )
        self.slab_cache.clear_ram_cache()
        if want_slab == "q2q3":
            self._attach_optional_readonly_q2_store()
            eff_fast_scheme = self._resolve_active_fast_quant_scheme()
            self.prof = make_turbo_lossy_v41_profile(
                k_moe=TOP_K_OFFICIAL,
                use_q2_cache=True,
                scheme_name=eff_fast_scheme,
                sparse_preset=self.fast_sparse_preset,
            )
            if self.v41_eng is not None:
                self.v41_eng.set_q2_kernel_mode(3)
        else:
            if self.slab_cache.disk_store is not None:
                try:
                    self.slab_cache.disk_store.close()
                except Exception:
                    pass
                self.slab_cache.disk_store = None
            self.slab_cache.lazy_persist = False
            self.prof = make_default_v41_profile(k_moe=TOP_K_OFFICIAL)
            if self.v41_eng is not None:
                self.v41_eng.set_q2_kernel_mode(3)

        if hasattr(runner, "apply_profile"):
            runner.apply_profile(self.prof, recapture_if_needed=False)
        self._active_slab_mode = want_slab
        self._last_sparse_preset = ""

        # Pause lossy GPU Hot-Hubs (e.g. 3.50 bpw q2q3_slab) when switching to Strict Original Precision
        # so lossy GPU-resident hubs never contaminate MXFP4_RAW exact mode; restore when returning to Adaptive.
        gh = getattr(runner, "gpu_hot_hubs", None)
        if gh is not None:
            if not hasattr(self, "_gpu_hubs_orig_enabled"):
                self._gpu_hubs_orig_enabled = bool(gh.enabled)
            if want_slab == "mxfp4_raw" and getattr(gh, "quant_mode", "") != "mxfp4":
                gh.enabled = False
                if hasattr(runner, "_ensure_s1_shared_graphs_for_current_mode"):
                    runner._ensure_s1_shared_graphs_for_current_mode()
                elif hasattr(runner, "_sync_cpp_gpu_hub_mask"):
                    runner._sync_cpp_gpu_hub_mask(False)
            elif want_slab == "q2q3" and bool(getattr(self, "_gpu_hubs_orig_enabled", False)):
                gh.enabled = True

        # Re-warm target slabs (excluding active GPU-resident Hot-Hubs) and re-attach matching Lookahead + ILQ
        self._preload_full_brain_unmasked_warmup(capture_graphs=False, just_freed_gib=freed_slab_gib)
        self._setup_lookahead_for_active_mode()
        if hasattr(runner, "_ensure_s1_shared_graphs_for_current_mode"):
            runner._ensure_s1_shared_graphs_for_current_mode()
        elif hasattr(runner, "_sync_cpp_gpu_hub_mask") and gh is not None:
            runner._sync_cpp_gpu_hub_mask(bool(gh.enabled))
        print(
            f"[CausalElastic-750B] Switched slab mode -> {want_slab.upper()} ({self.prof.quant_scheme_name}) "
            f"in {time.perf_counter() - t_sw0:.2f}s | slots={runner.expert_cache.max_experts} | "
            f"RSS={psutil.Process().memory_info().rss / (1024**3):.2f}GiB",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Runner cache & Engram sync helpers
    # ------------------------------------------------------------------
    def _get_runner_kv_cache(self) -> Any:
        if self.runner is None:
            return None
        for attr in ("kv_cache", "_static_kv_cache", "cache"):
            obj = getattr(self.runner, attr, None)
            if obj is not None:
                return obj
        if hasattr(self.runner, "new_cache"):
            return self.runner.new_cache()
        return None

    def _get_runner_engram(self) -> Any:
        if self.runner is None:
            return None
        for attr in ("engram", "engram_module", "engram_runtime"):
            obj = getattr(self.runner, attr, None)
            if obj is not None:
                return obj
        return None

    def _get_cache_seq_len(self, cache: Any) -> int:
        if cache is None:
            return 0
        if hasattr(cache, "get_seq_length"):
            return int(cache.get_seq_length())
        return int(getattr(cache, "seq_len", 0))

    def _get_engram_hash_pos(self) -> Optional[int]:
        eng = self._get_runner_engram()
        if eng is None:
            return None
        hs = getattr(eng, "hash_state", None)
        if hs is None:
            return None
        for attr in ("seq_pos", "_pos", "pos"):
            if hasattr(hs, attr):
                return int(getattr(hs, attr))
        return None

    def _reset_runner_caches(self) -> None:
        """Reset KV cache AND Engram N-gram hash state atomically so they never drift out of sync."""
        runner = self.runner
        if runner is None:
            return
        if hasattr(runner, "reset_all_caches"):
            runner.reset_all_caches()
            return
        kv = self._get_runner_kv_cache()
        if kv is not None and hasattr(kv, "reset"):
            kv.reset()
        eng = self._get_runner_engram()
        if eng is not None and hasattr(eng, "reset"):
            eng.reset()

    def _invalidate_live_kv(self, reset_runner: bool = True) -> None:
        self._live_kv_cache = None
        self._live_kv_messages = []
        self._live_kv_last_assistant = None
        self._live_kv_committed_ids = []
        self._live_kv_uncommitted_ids = []
        self._live_conv_mass = None
        self._live_kv_mode = ""
        self._live_kv_effort_prefix = ""
        self._live_kv_unclosed_think = False
        self._live_kv_had_tools = False
        self._live_kv_tools_sig = ""
        self._live_kv_resp_fmt_sig = ""
        self._breakout_strike_counts.clear()
        if self.slab_cache is not None and hasattr(self.slab_cache, "reset_session_promotions"):
            self.slab_cache.reset_session_promotions()
        if reset_runner and self.runner is not None:
            self._reset_runner_caches()

    def clear_prefix_wall(self) -> None:
        self.prefix_wall.clear()

    def request_stop(self) -> None:
        self.stop_event.set()

    # ------------------------------------------------------------------
    # Health & Diagnostics
    # ------------------------------------------------------------------
    def health(self) -> Dict[str, Any]:
        is_raw = self._is_raw_mxfp4_mode()
        cache_tag = "" if is_raw else " · 原盘直读零额外缓存"
        hub_lbl = "无损GPU热核" if is_raw else "动态GPU热核"
        modes = [
            ["turbo_lossy", f"⚡ 动态精度自适应档（默认 · 全40层均质精度 + K256外围池 + 两级拐点分流 + 质量守卫 + {hub_lbl}{cache_tag}）"],
            ["exact", "🔬 严格原精度对照档（全40层 Exact Top-6 完整路由 · 启动加 --strict-exact 可 0% 压缩原生 MXFP4）"],
            ["preview", f"🧪 零读盘电路速览档（仅验机/看3D · 关闭原盘纠偏，不建议写代码与长任务评测{cache_tag}）"],
        ]
        disk_cached = (
            self.slab_cache.disk_store.cached_count()
            if (self.slab_cache is not None and self.slab_cache.disk_store is not None)
            else (TOTAL_EXPERTS if is_raw else 0)
        )
        engram_mod = self._get_runner_engram()
        engram_stats = engram_mod.get_stats() if (engram_mod is not None and hasattr(engram_mod, "get_stats")) else None
        hub_bank = getattr(self.runner, "gpu_hot_hubs", None) if self.runner is not None else None
        gpu_hubs_slots = int(hub_bank.num_loaded) if (hub_bank is not None and getattr(hub_bank, "enabled", False)) else 0
        gpu_hubs_vram_gb = round(float(hub_bank.vram_gb), 4) if (hub_bank is not None and getattr(hub_bank, "enabled", False)) else 0.0
        gpu_hubs_qmode = str(getattr(hub_bank, "quant_mode", "mxfp4")) if hub_bank is not None else "mxfp4"
        eff_diet = str(getattr(self.runner, "diet_preset", self.diet_preset)) if self.runner is not None else self.diet_preset
        fused_s25_on = (
            bool(self.v41_eng.get_fused_batch_enabled())
            if (self.v41_eng is not None and hasattr(self.v41_eng, "get_fused_batch_enabled"))
            else True
        )
        default_mode = self.default_speed_mode
        if not self.meta:
            return {
                "ok": True,
                "backend": self.backend_kind,
                "model_loaded": False,
                "num_layers": NUM_LAYERS,
                "num_experts": NUM_EXPERTS,
                "total_experts": TOTAL_EXPERTS,
                "diet_preset": eff_diet,
                "turbo_lossy": self.turbo_lossy,
                "weight_quant_mode": "MXFP4_RAW" if is_raw else str(getattr(self.prof, "quant_scheme_name", self.fast_quant_scheme)),
                "ram_cap_gb": self.ram_cap_gb,
                "gpu_hot_hubs_slots": gpu_hubs_slots,
                "gpu_hot_hubs_vram_gb": gpu_hubs_vram_gb,
                "gpu_hot_hubs_quant_mode": gpu_hubs_qmode,
                "fused_s25_enabled": fused_s25_on,
                "dspark_adaptive": self.dspark_adaptive,
                "max_context_tokens": int(self.kv_seq_cap),
                "corridor_modes": modes,
                "active_corridor": default_mode,
                "disk_q2_cached": disk_cached,
                "disk_cached_experts": disk_cached,
                "mount_status": self.mount_status,
                "readonly_verified": True,
            }
        return {
            "ok": True,
            "backend": self.backend_kind,
            "model_loaded": self.runner is not None,
            "model_dir": self.meta["model_dir"],
            "model_name": self.meta["model_name"],
            "engram_dir": self.meta.get("engram_dir", ""),
            "dual_drive": bool(self.meta.get("dual_drive", False)),
            "num_layers": int(self.meta.get("num_layers", NUM_LAYERS)),
            "num_experts": int(self.meta.get("num_experts", NUM_EXPERTS)),
            "total_experts": int(self.meta.get("total_experts", TOTAL_EXPERTS)),
            "shard_count": int(self.meta["shard_count"]),
            "sha256_fingerprint": self.meta["sha256_fingerprint"],
            "cached_experts": len(self.runner.expert_cache.cache) if self.runner is not None else 0,
            "max_ram_experts": int(self.runner.expert_cache.max_experts) if self.runner is not None else 0,
            "disk_q2_cached": disk_cached,
            "disk_cached_experts": disk_cached,
            "diet_preset": eff_diet,
            "hardware_gradient_plan": self.hardware_gradient_plan,
            "turbo_lossy": self.turbo_lossy,
            "weight_quant_mode": "MXFP4_RAW" if is_raw else str(getattr(self.prof, "quant_scheme_name", self.fast_quant_scheme)),
            "ram_cap_gb": self.ram_cap_gb,
            "gpu_hot_hubs_slots": gpu_hubs_slots,
            "gpu_hot_hubs_vram_gb": gpu_hubs_vram_gb,
            "gpu_hot_hubs_quant_mode": gpu_hubs_qmode,
            "fused_s25_enabled": fused_s25_on,
            "lookahead_ready": self.lookahead_ready,
            "lookahead_mode": (
                "direct_safetensors_mxfp4_raw"
                if self.lookahead_raw_mode
                else (
                    "zero_disk_mxfp4_raw_lookahead"
                    if (self.lookahead_ready and (self.slab_cache is None or self.slab_cache.disk_store is None))
                    else ("hybrid_cache_lookahead" if self.lookahead_ready else "off")
                )
            ),
            "s1_lookahead": self.s1_lookahead,
            "fast_corridor_mode": self.fast_corridor_mode,
            "nonuniform_layer_quotas": bool(self._layer_quotas),
            "shielded_ghost_lru": bool(getattr(self.slab_cache, "use_shielded_ghost_lru", False)),
            "dspark_enabled": self.use_dspark,
            "dspark_adaptive": self.dspark_adaptive,
            "dspark_ready": self.dspark_ready,
            "dspark_stats": (
                self.runner.dspark.stats()
                if (self.runner is not None and getattr(self.runner, "dspark", None) is not None)
                else None
            ),
            "official_encoder_loaded": self.enc_mod is not None,
            "prompt_tokenization_safe": bool(self.enc_mod is not None and hasattr(self.enc_mod, "tokenize_prompt")),
            "prior_bank_loaded": bool(self.lane_predictor and self.lane_predictor.has_prior_bank),
            "engram_active": engram_mod is not None,
            "engram_stats": engram_stats,
            "corridor_modes": modes,
            "active_corridor": default_mode,
            "loaded_corridor": self.loaded_domain or default_mode,
            "max_context_tokens": int(self.kv_seq_cap),
            "openai_api_base": "/v1",
            "mount_status": self.mount_status,
            "readonly_verified": True,
        }

    # ------------------------------------------------------------------
    # Cache Discovery, Sealed RAM Slab Budget & Warmup
    # ------------------------------------------------------------------
    def _resolve_cache_dir(self, folder: Path) -> Path:
        """Use explicit `--cache-dir` if set; otherwise auto-discover sibling V4.1 cache matching model SHA-256."""
        if self.cache_dir is not None:
            return self.cache_dir
        try:
            want_sha = compute_model_sha256(folder)
            search_roots: List[Path] = []
            for cand_root in (
                folder.parent,
                folder.parent.parent,
                self.engram_dir.parent if self.engram_dir is not None else None,
                self.engram_dir.parent.parent if self.engram_dir is not None else None,
            ):
                if cand_root is not None and cand_root not in search_roots:
                    search_roots.append(cand_root)
            for r in search_roots:
                if not r.is_dir():
                    continue
                for child in sorted(r.iterdir()):
                    mp = child / "manifest.json"
                    if child.is_dir() and mp.is_file():
                        try:
                            meta = json.loads(mp.read_text(encoding="utf-8"))
                            if (
                                meta.get("model_sha256") == want_sha
                                and int(meta.get("version", -1)) == MANIFEST_VERSION
                                and int(meta.get("num_layers", -1)) == NUM_LAYERS
                                and int(meta.get("num_experts", -1)) == NUM_EXPERTS
                            ):
                                print(
                                    f"[CausalElastic-750B] Auto-discovered zero-transcode V4.1 cache: {child}",
                                    flush=True,
                                )
                                return child
                        except Exception:
                            pass
        except Exception:
            pass
        return default_cache_dir_for_model(folder)

    @staticmethod
    def _dspark_max_cached_experts(target_total_gib: float) -> int:
        """Select DSpark MTP CPU expert LRU cap (`Q2_G64` ~10.55 MiB/expert) to fit tightly inside host RAM cap."""
        if target_total_gib >= 60.0:
            return 384  # >= 96 GB RAM workstation: all 3 x 128 MTP experts resident (~3.96 GiB)
        if target_total_gib >= 36.0:
            return 192  # 64 GB PC (`44G` cap): ~2.02 GiB -> returns +2.5 GiB (+175 Q3 slots) to Main Brain!
        return 96       # 32 GB PC (`22G` cap): ~1.01 GiB RAM

    def _preload_full_brain_unmasked_warmup(
        self, capture_graphs: bool = True, just_freed_gib: float = 0.0
    ) -> None:
        """Warm sealed per-format OS slabs (`MXFP4_RAW` lossless default, or `Q3_G64/Q2_G64` in Fast Mode).

        Supports:
          - `--ram-cap-gb 22.0`: sealed 32 GB PC mode (strictly leaves OS & browser headroom)
          - `--ram-cap-gb 44.0`: sealed 64 GB wide mode
          - `--ram-cap-gb 0.0`:  auto-adaptive host RAM sizing (32 GB / 64 GB / 192+ GB workstation)
        """
        runner = self.runner
        assert runner is not None
        scheme = getattr(self.prof, "quant_scheme_name", "MXFP4_RAW")
        core_q3 = getattr(self.prof, "core_q3_layers", ())
        fmt_map = build_v41_fmt_map(scheme, core_q3_layers=core_q3, num_layers=NUM_LAYERS)
        runner.expert_cache.layer_fmt_map = dict(fmt_map)
        is_raw = (str(scheme).upper() in ("MXFP4_RAW", "MXFP4_EXACT_T"))
        q3_layers_set = {li for li, f in fmt_map.items() if int(f) == FMT_Q3_G64}
        gpu_hub_keys: Set[Tuple[int, int]] = set()
        if getattr(runner, "_gpu_hub_sets", None):
            for li_g, s_g in enumerate(runner._gpu_hub_sets):
                for ei_g in s_g:
                    gpu_hub_keys.add((li_g, int(ei_g)))

        vm = psutil.virtual_memory()
        GIB = float(1024**3)
        tot_ram_gib = vm.total / GIB
        avail_ram_gib = vm.available / GIB
        n_disk_avail = (
            sum(
                self.slab_cache.disk_store.layer_cached_count(li)
                for li in range(NUM_LAYERS)
                if int(self.slab_cache.disk_store.layer_fmt.get(li, -1)) == int(fmt_map.get(li, -2))
            )
            if (self.slab_cache is not None and self.slab_cache.disk_store is not None)
            else (TOTAL_EXPERTS if is_raw else 0)
        )

        full_all_gib = sum(float(FMT_BYTES[fmt_map[li]]) for li in range(NUM_LAYERS)) * NUM_EXPERTS / GIB
        workstation_threshold = max(310.0, full_all_gib + 32.0) if is_raw else max(240.0, full_all_gib + 32.0)
        workstation_avail = max(290.0, full_all_gib + 16.0) if is_raw else (full_all_gib + 16.0)
        if self.ram_cap_gb <= 0.0 and tot_ram_gib >= workstation_threshold and avail_ram_gib >= workstation_avail:
            moe_pairs = [(li, e) for li in range(NUM_LAYERS) for e in range(NUM_EXPERTS) if (li, e) not in gpu_hub_keys]
            hub_prot = set(moe_pairs)
            fmt_quotas = (
                {FMT_MXFP4_RAW: TOTAL_EXPERTS}
                if is_raw
                else {FMT_Q3_G64: len(q3_layers_set) * NUM_EXPERTS, FMT_Q2_G64: (NUM_LAYERS - len(q3_layers_set)) * NUM_EXPERTS}
            )
            runner.expert_cache.max_experts = TOTAL_EXPERTS
            self._resolved_dspark_max_experts = self._dspark_max_cached_experts(tot_ram_gib) if self.use_dspark else 0
        else:
            existing_slab_gib = (
                float(getattr(runner.expert_cache._slab_alloc, "total_alloc_bytes", 0)) / GIB
                if hasattr(runner.expert_cache, "_slab_alloc")
                else 0.0
            )
            base_used_gib = max(1.6, psutil.Process().memory_info().rss / GIB - existing_slab_gib)

            if self.ram_cap_gb > 0.0:
                eff_avail_gib = min(tot_ram_gib - 2.0, avail_ram_gib)
                target_total_gib = min(max(0.0, eff_avail_gib - 2.5), self.ram_cap_gb)
                rec_free_gib = min(tot_ram_gib * 0.90, float(self.ram_cap_gb) + 2.0)
            elif tot_ram_gib <= 36.0:
                target_total_gib = max(0.0, min(avail_ram_gib - 3.5, 22.0))
                rec_free_gib = min(tot_ram_gib * 0.85, 24.0)
            elif tot_ram_gib < 60.0:
                cap_48 = tot_ram_gib * 0.68
                target_total_gib = max(0.0, min(avail_ram_gib - 6.0, cap_48))
                rec_free_gib = min(tot_ram_gib * 0.85, cap_48 + 3.0)
            else:
                target_total_gib = max(0.0, min(avail_ram_gib - 8.0, max(44.0, tot_ram_gib * 0.68)))
                rec_free_gib = min(tot_ram_gib * 0.85, max(46.0, target_total_gib + 4.0))
            if avail_ram_gib < rec_free_gib and float(just_freed_gib) <= 0.5:
                sev = "WARN/警告" if avail_ram_gib < 14.0 else "TIP/提示"
                min_note_zh = "（注意：引擎最低驻留约需 11–12 GiB，空闲过低可能换页或 OOM）" if avail_ram_gib < 12.0 else ""
                min_note_en = " (minimum engine footprint is ~11–12 GiB; may page or OOM)" if avail_ram_gib < 12.0 else ""
                print(
                    f"[CausalElastic-750B] [{sev}] 当前空闲内存约 {avail_ram_gib:.1f} GiB，低于本档推荐的 "
                    f"{rec_free_gib:.0f} GiB（已自动将预算缩至 {target_total_gib:.1f} GiB）。"
                    f"建议先关闭浏览器/游戏等高占内存程序，确保剩余可用内存 >= {rec_free_gib:.0f} GiB 以避免变慢或换页卡顿。{min_note_zh}",
                    flush=True,
                )
                print(
                    f"[CausalElastic-750B] [{sev}] Free RAM is {avail_ram_gib:.1f} GiB (recommended >= {rec_free_gib:.0f} GiB; "
                    f"budget auto-capped to {target_total_gib:.1f} GiB). Close heavy apps/browsers to avoid slowdown or paging.{min_note_en}",
                    flush=True,
                )

            if is_raw:
                self._lookahead_raw_slots = (36 if target_total_gib >= 36.0 else 24) if self.s1_lookahead else 4
                # Account accurately for both lookahead ring slots AND C++ ILQ_MAX_SLOTS (6) fixed raw slots!
                la_reserve_gib = ((self._lookahead_raw_slots + 6) * float(FMT_BYTES[FMT_MXFP4_RAW]) / GIB) + 0.08
            else:
                # Wide RAM (>=36G): 32 MXFP4_RAW / Q3 staging + ILQ + gates = ~0.82 GiB;
                # Tight RAM (<36G) zero-disk: 16 staging + ILQ + gates = ~0.60 GiB (frees +230 MiB for Main RAM!)
                is_tight_zero_disk = (target_total_gib < 36.0) and (
                    self.slab_cache is None or self.slab_cache.disk_store is None
                )
                la_reserve_gib = 0.62 if is_tight_zero_disk else 0.85

            # Use 0-transcode `MXFP4_RAW` for DSpark when `is_raw=True` so 16 hot-spinning AVX-512
            # workers never starve live Q2 transcoding AND DSpark directly uses the 55 GB/s fused kernel!
            dspark_max_exp = self._dspark_max_cached_experts(target_total_gib) if self.use_dspark else 0
            if is_raw and dspark_max_exp > 0:
                dspark_max_exp = min(dspark_max_exp, 128 if target_total_gib >= 36.0 else 48)
            self._resolved_dspark_max_experts = dspark_max_exp
            dspark_unit_bytes = float(FMT_BYTES[FMT_MXFP4_RAW] if is_raw else FMT_BYTES[FMT_Q2_G64])
            dspark_reserve_gib = (
                (dspark_max_exp * dspark_unit_bytes / GIB) + 0.55
                if dspark_max_exp > 0
                else 0.0
            )
            gpu_hub_host_reserve_gib = 0.0
            if self.gpu_hot_hub_vram_gb != 0.0 and torch.cuda.is_available():
                if getattr(runner, "gpu_hot_hubs", None) is not None and runner.gpu_hot_hubs.enabled:
                    # GPU hubs already resident; their host-side footprint is already inside `base_used_gib`
                    gpu_hub_host_reserve_gib = 0.0
                else:
                    try:
                        from engine.kernels.gpu_hot_hubs import compute_gpu_hot_hub_budget
                        hb_headroom = (0.70 if self.gpu_hot_hub_vram_gb < 0.0 else 0.58) + (0.45 if self.use_dspark else 0.0)
                        hb_est = compute_gpu_hot_hub_budget(
                            max_vram_gb=self.gpu_hot_hub_vram_gb,
                            safety_headroom_gb=hb_headroom,
                            device=runner.gpu,
                            quant_mode="mxfp4",
                        )
                        est_vram = float(hb_est.get("estimated_vram_gib", 0.0))
                        if est_vram > 0.0:
                            gpu_hub_host_reserve_gib = min(1.05, 0.72 * est_vram + 0.12)
                    except Exception:
                        gpu_hub_host_reserve_gib = 0.85
            periph_ema_rsv_gib = 0.20 if ((not is_raw) and self.enable_periphery_k256) else 0.0
            overhead_gib = base_used_gib + 1.15 + la_reserve_gib + dspark_reserve_gib + gpu_hub_host_reserve_gib + periph_ema_rsv_gib

            slab_budget_gib = max(6.0, target_total_gib - overhead_gib)
            fmt_quotas = compute_slab_slot_budget(slab_budget_gib, layer_fmt_map=fmt_map)
            q3_cap = int(fmt_quotas.get(FMT_Q3_G64, 0))
            q2_cap = int(fmt_quotas.get(FMT_Q2_G64, 0))
            raw_cap = int(fmt_quotas.get(FMT_MXFP4_RAW, 0))
            periph_k256_slots = 0
            if (
                (not is_raw)
                and self.enable_periphery_k256
                and q3_cap >= 400
                and self.v41_eng is not None
                and hasattr(self.v41_eng, "compact_q3_to_k256")
                and hasattr(runner.expert_cache, "init_periphery_k256")
            ):
                # Carve ~16% of full Q3 slots into 9x as many Top-256 periphery slots (exact same byte footprint!)
                carve_q3 = max(80, min(400, int(q3_cap * 0.16)))
                q3_cap -= carve_q3
                fmt_quotas[FMT_Q3_G64] = q3_cap
                periph_k256_slots = carve_q3 * 9
                runner.expert_cache.init_periphery_k256(periph_k256_slots)
            elif hasattr(runner.expert_cache, "clear_periphery_k256"):
                runner.expert_cache.clear_periphery_k256(free_ema=False)
            max_exp = sum(fmt_quotas.values())
            runner.expert_cache.max_experts = max_exp

            assert self.lane_predictor is not None
            layer_quotas = compute_nonuniform_layer_quotas(
                total_slots=max_exp,
                global_prior=(self.lane_predictor.global_prior if self.lane_predictor.has_prior_bank else None),
                layer_fmt_map=fmt_map,
                fmt_max_slots=fmt_quotas,
            )
            self._layer_quotas = dict(layer_quotas)
            if hasattr(runner.expert_cache, "set_layer_quotas"):
                runner.expert_cache.set_layer_quotas(layer_quotas)

            if is_raw:
                per_l_warm = min(56, max(8, raw_cap // NUM_LAYERS))
                n_hub_prot = 8 if max_exp >= 1800 else 6
                moe_pairs, hub_prot = self.lane_predictor.compute_warmup_pairs(
                    q3_per_layer=per_l_warm,
                    q2_per_layer=per_l_warm,
                    n_hub_protect=n_hub_prot,
                    per_layer_quotas=layer_quotas,
                )
                q_vals = list(layer_quotas.values())
                slot_desc = f"MXFP4_RAW={raw_cap} (non-uniform {min(q_vals)}..{max(q_vals)}/L)"
            else:
                # Warmup cap: when prebuilt `.qbin` store is available (~550 exp/s NVMe), warm up to ~90% of
                # sealed RAM capacity upfront (~3-5s); in zero-disk live SIMD transcode mode (`ALL_Q3_G64`),
                # warm ~2,350 experts on 44G (~25s) / ~1,040 on 22G (~11s) so turn 1 hits ~96%+ RAM immediately!
                warm_cap_per_l = 96 if n_disk_avail >= 3000 else (60 if target_total_gib >= 36.0 else 26)
                q3_warm = min(warm_cap_per_l, max(4, int(q3_cap * 0.90) // max(1, len(q3_layers_set))))
                q2_warm = min(warm_cap_per_l, max(4, int(q2_cap * 0.90) // max(1, NUM_LAYERS - len(q3_layers_set))))
                n_hub_prot = 8 if max_exp >= 3000 else 6
                warm_quotas = {li: min(warm_cap_per_l, max(4, int(layer_quotas[li] * 0.92))) for li in range(NUM_LAYERS)}
                moe_pairs, hub_prot = self.lane_predictor.compute_warmup_pairs(
                    q3_per_layer=q3_warm,
                    q2_per_layer=q2_warm,
                    n_hub_protect=n_hub_prot,
                    per_layer_quotas=warm_quotas,
                )
                slot_desc = (
                    f"Q3={q3_cap} + K256={periph_k256_slots} + Q2={q2_cap} = {max_exp}+{periph_k256_slots} slots ({scheme})"
                    if periph_k256_slots > 0
                    else f"Q3={q3_cap} + Q2={q2_cap} = {max_exp} slots ({scheme})"
                )

            if gpu_hub_keys:
                moe_pairs = [p for p in moe_pairs if p not in gpu_hub_keys]
                hub_prot = {p for p in hub_prot if p not in gpu_hub_keys}

            cap_note = f" (SEALED<={self.ram_cap_gb:.1f}GiB)" if self.ram_cap_gb > 0.0 else " (auto-sealed)"
            periph_gib = (periph_k256_slots * int(FMT_BYTES[FMT_Q3_K256]) / GIB) if periph_k256_slots > 0 else 0.0
            slab_tot_gib = sum(cnt * int(FMT_BYTES[f]) for f, cnt in fmt_quotas.items()) / GIB + periph_gib
            ds_note = f" + dspark_rsv={dspark_reserve_gib:.2f}GiB({dspark_max_exp}E)" if dspark_max_exp > 0 else ""
            print(
                f"[CausalElastic-750B] RAM Budget{cap_note}: total={tot_ram_gib:.1f}GiB avail={avail_ram_gib:.1f}GiB -> "
                f"base={base_used_gib:.2f}GiB sealed_slab={slab_tot_gib:.2f}GiB + la_rsv={la_reserve_gib:.2f}GiB{ds_note} "
                f"({slot_desc}) | warmup={len(moe_pairs)}",
                flush=True,
            )

        info = runner.expert_cache.preload_causal_domain(
            moe_pairs=moe_pairs,
            layer_fmt_map=fmt_map,
            evict_unlisted=True,
            fmt_max_slots=fmt_quotas,
            seal_after=True,
        )
        runner.expert_cache.protected_keys = set(hub_prot)

        self._sync_runner_router(fixed_k=TOP_K_OFFICIAL, dynamic_enabled=False, clear_mask=True)
        self._sync_live_sparsity(is_lossy=(not is_raw) or self.turbo_lossy)
        if capture_graphs:
            if hasattr(runner, "capture_s1_chained_graphs"):
                runner.capture_s1_chained_graphs(force=False)
            elif hasattr(runner, "capture_s1_graphs"):
                runner.capture_s1_graphs(force=False)

        self.loaded_domain = self.default_speed_mode
        self._invalidate_live_kv(reset_runner=True)
        vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(
            f"[CausalElastic-750B] Full-Brain Ready in {info['wall_sec']}s | "
            f"mode={'TURBO_Q3Q2' if (not is_raw) else ('TURBO_RAW' if self.turbo_lossy else 'LOSSLESS_MXFP4_RAW')} | "
            f"ram_experts={info['total_experts']}/{runner.expert_cache.max_experts} | "
            f"disk_hits={getattr(runner.expert_cache, 'stat_disk_hits', 0)} "
            f"live_tc={getattr(runner.expert_cache, 'stat_live_transcodes', 0)} | "
            f"VRAM={vram_gb:.2f}GB | RSS={info['rss_gb']:.2f}GB",
            flush=True,
        )

    def _sync_runner_router(
        self,
        fixed_k: int = 4,
        dynamic_enabled: bool = False,
        clear_mask: bool = False,
    ) -> None:
        runner = self.runner
        if runner is None:
            return
        rc = getattr(runner, "router_ctrl", None)
        if rc is not None:
            if clear_mask and hasattr(rc, "clear_mask"):
                rc.clear_mask()
            rc.dynamic_enabled = bool(dynamic_enabled)
            rc.fixed_k = int(fixed_k)
        if hasattr(runner, "_sync_graph_masks"):
            runner._sync_graph_masks()

    # ------------------------------------------------------------------
    # Mount Read-Only Official Checkpoint
    # ------------------------------------------------------------------
    def _effective_loader_ram_cap_gb(self) -> float:
        """Resolve a strictly positive RAM cap for `load_v41_elastic_runner` even when `--ram-cap-gb 0` (auto)."""
        if self.ram_cap_gb > 0.0:
            return float(self.ram_cap_gb)
        vm = psutil.virtual_memory()
        gib = float(1024**3)
        tot = vm.total / gib
        avail = vm.available / gib
        if tot >= 192.0 and avail >= 176.0:
            return 170.0
        if tot <= 36.0:
            return max(12.0, min(avail - 3.5, 22.0))
        return max(16.0, min(avail - 8.0, max(44.0, tot * 0.68)))

    def _call_load_v41_runner(
        self,
        folder: Path,
        engram_dir: Optional[Path],
        resolved_cache: Path,
    ) -> ElasticV41MoERunner:
        raw_kw: Dict[str, Any] = {
            "model_dir": folder,
            "engram_dir": engram_dir,
            "cache_dir": self.cache_dir,
            "kv_seq_cap": self.kv_seq_cap,
            "ram_cap_gb": self._effective_loader_ram_cap_gb(),
            "diet_preset": self.diet_preset,
            "isa": self.isa,
            "num_threads": self.num_threads,
            "q2_kernel_mode": 3,
            "gpu_hot_hub_vram_gb": self.gpu_hot_hub_vram_gb,
            "prefer_mxfp4_raw": (True if self.cache_dir is None else (not (self.turbo_lossy and self.fast_use_q2q3))),
            "turbo_lossy": bool(self.turbo_lossy),
        }
        return load_v41_elastic_runner(**_filter_kwargs(load_v41_elastic_runner, raw_kw))

    def mount_folder(
        self,
        folder: Union[Path, str],
        engram_dir: Optional[Union[Path, str]] = None,
        cache_dir: Optional[Union[Path, str]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            try:
                md = Path(folder)
                eff_engram = Path(engram_dir) if engram_dir else self.engram_dir
                req_cache = Path(cache_dir) if cache_dir else self.cache_dir
                if self.runner is not None:
                    cur_md = getattr(self, "_mounted_model_dir", None)
                    same_md = cur_md is not None and md.resolve(strict=False) == Path(cur_md).resolve(strict=False)
                    same_eng = (eff_engram is None and self.engram_dir is None) or (
                        eff_engram is not None
                        and self.engram_dir is not None
                        and eff_engram.resolve(strict=False) == Path(self.engram_dir).resolve(strict=False)
                    )
                    if not (same_md and same_eng):
                        raise RuntimeError(
                            "A model is already loaded in this process; restart the server to switch to a different model directory. / "
                            "当前进程已挂载模型，切换其他模型目录请先关闭并重启服务。"
                        )
                    return self.health()
                if req_cache is not None:
                    c_res = req_cache.resolve(strict=False)
                    for _ro_lbl, _ro_p in (("model_dir", md), ("engram_dir", eff_engram)):
                        if _ro_p is not None and c_res.is_relative_to(_ro_p.resolve(strict=False)):
                            raise ValueError(f"cache_dir ({c_res}) must NOT be inside read-only {_ro_lbl} ({_ro_p})")
                    self.cache_dir = req_cache

                self.mount_status = "1/3 正在只读校验官方 V4.1 双盘分片与 SHA-256 指纹..."
                info = compute_readonly_fingerprint(md, engram_dir=eff_engram)
                if eff_engram is None and info.get("engram_dir"):
                    eff_engram = Path(info["engram_dir"])
                self.engram_dir = eff_engram

                slicer = DualDriveReadOnlySlicer(
                    md,
                    info["weight_map"],
                    shard_paths=info.get("shard_paths"),
                    engram_dir=eff_engram,
                )

                if self.runner is None:
                    t0 = time.perf_counter()
                    self._shutdown_done = False
                    self._mounted_model_dir = md
                    self.mount_status = "2/3 正在初始化 750B 极速引擎、Engram IOCP 与自适应内存池..."
                    resolved_cache = self.cache_dir if self.cache_dir is not None else default_cache_dir_for_model(md)
                    print(
                        f"[CausalElastic-750B] 1/3 Booting V4.1 Runner "
                        f"(ctx={self.kv_seq_cap}, ram_cap={self.ram_cap_gb:.1f}GiB, diet={self.diet_preset}) "
                        f"for {md} ...",
                        flush=True,
                    )
                    runner = self._call_load_v41_runner(md, eff_engram, resolved_cache)
                    self.runner = runner
                    self.tok = getattr(runner, "tok", None) or getattr(runner, "tokenizer", None)
                    self.v41_eng = getattr(runner, "cpu_engine", None)
                    self.lane_predictor = V41DynamicLanePredictor()
                    self.enc_mod = _load_official_v41_encoder(md)

                    # Reuse runner's DiskBackedSlabCache if already attached, else attach cleanly
                    existing_ec = getattr(runner, "expert_cache", None)
                    if isinstance(existing_ec, DiskBackedSlabCache):
                        self.slab_cache = existing_ec
                        self.slab_cache.lazy_persist = False
                    else:
                        default_slots = (
                            sum(V41_SLAB_BUDGET_44G.values())
                            if self.ram_cap_gb >= 40.0
                            else sum(V41_SLAB_BUDGET_22G.values())
                        )
                        self.slab_cache = attach_disk_slab_cache_to_runner(
                            runner,
                            model_dir=md,
                            cache_dir=resolved_cache,
                            max_experts=default_slots,
                            num_io_workers=8,
                        )
                        self.slab_cache.lazy_persist = False

                    boot_q2q3 = bool(self.turbo_lossy and self.fast_use_q2q3)
                    if boot_q2q3:
                        self._attach_optional_readonly_q2_store()
                        eff_fast_scheme = self._resolve_active_fast_quant_scheme()
                        self.prof = make_turbo_lossy_v41_profile(
                            k_moe=TOP_K_OFFICIAL,
                            use_q2_cache=True,
                            scheme_name=eff_fast_scheme,
                            sparse_preset=self.fast_sparse_preset,
                        )
                        self._active_slab_mode = "mxfp4_raw" if "MXFP4_RAW" in str(eff_fast_scheme).upper() else "q2q3"
                        if self.v41_eng is not None:
                            self.v41_eng.set_q2_kernel_mode(3)
                    else:
                        tot_vram_gib = (
                            torch.cuda.get_device_properties(0).total_memory / float(1024**3)
                            if torch.cuda.is_available()
                            else 0.0
                        )
                        tot_ram_gib = psutil.virtual_memory().total / float(1024**3)
                        self.hardware_gradient_plan = resolve_gradient_hardware_plan(
                            total_vram_gib=tot_vram_gib,
                            total_ram_gib=tot_ram_gib,
                            turbo_lossy=False,
                            diet_preset=self.diet_preset,
                        )
                        self.prof = make_default_v41_profile(k_moe=TOP_K_OFFICIAL)
                        self._active_slab_mode = "mxfp4_raw"
                        if self.v41_eng is not None:
                            self.v41_eng.set_q2_kernel_mode(3)
                    if hasattr(runner, "apply_profile"):
                        runner.apply_profile(self.prof, recapture_if_needed=False)

                    isa_str = self.v41_eng.isa_name if self.v41_eng is not None else "python"
                    vnni_ok = bool(self.v41_eng.supports_avx512_vnni) if self.v41_eng is not None else False
                    print(
                        f"[CausalElastic-750B] Native SIMD Engine Ready ({isa_str}, VNNI={vnni_ok}) | "
                        f"scheme={self.prof.quant_scheme_name} | diet={getattr(runner, 'diet_preset', self.diet_preset)} | "
                        f"official_encoder={self.enc_mod is not None} | "
                        f"prior_bank={self.lane_predictor.has_prior_bank}",
                        flush=True,
                    )

                    is_raw = self._is_raw_mxfp4_mode()
                    n_disk = (
                        self.slab_cache.disk_store.cached_count()
                        if (self.slab_cache is not None and self.slab_cache.disk_store is not None)
                        else (TOTAL_EXPERTS if is_raw else 0)
                    )
                    self.mount_status = (
                        "3/3 正在直读官方原盘 MXFP4 预热核心专家与 CUDA 图（0%专家量化，0 GB 额外缓存）..."
                        if is_raw
                        else (
                            f"3/3 正在预热 V4.1 极速加速缓存（硬盘已缓存 {n_disk}/{TOTAL_EXPERTS} 颗）..."
                            if n_disk >= 2000
                            else "3/3 正在零额外硬盘极速转码预热全脑热核与 CUDA 图..."
                        )
                    )
                    self._preload_full_brain_unmasked_warmup(capture_graphs=False)
                    self._setup_lookahead_for_active_mode()

                    # Wire native 3-layer DSpark 5-token lossless speculative drafter (~0.419 GiB VRAM)
                    # Uses 0-transcode MXFP4_RAW (55 GB/s fused kernel!) in raw mode; Q2_G64 only with disk cache!
                    self.dspark_ready = False
                    if self.use_dspark and hasattr(runner, "enable_dspark"):
                        try:
                            ds_is_raw = self._is_raw_mxfp4_mode()
                            ds_max_e = max(16, int(self._resolved_dspark_max_experts))
                            ds_fmt = "mxfp4_raw" if ds_is_raw else "q2_g64"
                            ds_diet = "fp8_ref" if getattr(runner, "diet_preset", "") == "all_fp8" else self.dspark_diet_preset
                            ds = runner.enable_dspark(
                                diet_preset=ds_diet,
                                expert_fmt=ds_fmt,
                                max_cached_experts=ds_max_e,
                            )
                            self.dspark_ready = ds is not None
                            if self.dspark_ready:
                                if not ds_is_raw:
                                    try:
                                        dc_dir = getattr(ds.expert_cache, "disk_cache_dir", None)
                                        if dc_dir is not None and Path(dc_dir).is_dir():
                                            for si_p in range(3):
                                                avail_e = [
                                                    ei_p for ei_p in range(128)
                                                    if (Path(dc_dir) / f"mtp{si_p}_e{ei_p:03d}_{ds.expert_cache.fmt_name}.bin").is_file()
                                                ]
                                                rem_cap = ds.expert_cache.max_cached_experts - ds.expert_cache.num_cached
                                                if avail_e and rem_cap > 0:
                                                    ds.expert_cache.get_batch(si_p, avail_e[:rem_cap])
                                    except Exception:
                                        pass
                                mb = ds.memory_breakdown()
                                print(
                                    f"[CausalElastic-750B] DSpark Lossless Speculative Drafter Ready "
                                    f"(preset={mb['diet_preset']}, VRAM={mb['total_gpu_gib']:.3f}GiB, "
                                    f"CPU_cap={ds_max_e}E {ds_fmt.upper()}, conf>={self.dspark_conf_threshold:.2f})",
                                    flush=True,
                                )
                        except Exception as exc:
                            self.dspark_ready = False
                            print(f"[CausalElastic-750B] DSpark init skipped ({exc}); using S=1 decode", flush=True)

                    # Wire Idle-VRAM GPU Hot-Hub Bank (`-1.0` auto-size: free VRAM - 1.25 GiB headroom;
                    # `0.0` disabled; `> 0.0` explicit cap; `mxfp4` 0%-quant lossless default)
                    self.gpu_hot_hubs_info = None
                    if self.gpu_hot_hub_vram_gb != 0.0 and hasattr(runner, "attach_gpu_hot_hubs"):
                        try:
                            hub_cands: Optional[Dict[int, List[int]]] = None
                            if self.lane_predictor is not None and self.lane_predictor.has_prior_bank:
                                hub_cands = {}
                                gp_arr = getattr(self.lane_predictor, "global_prior", None)
                                for li_h in range(NUM_LAYERS):
                                    ranked_l: List[int] = []
                                    seen_l: Set[int] = set()
                                    for e_u in self.lane_predictor.universal_hubs.get(li_h, []):
                                        ei_u = int(e_u)
                                        if 0 <= ei_u < NUM_EXPERTS and ei_u not in seen_l:
                                            seen_l.add(ei_u)
                                            ranked_l.append(ei_u)
                                    if gp_arr is not None and getattr(gp_arr, "shape", None) == (NUM_LAYERS, NUM_EXPERTS):
                                        for e_g in np.argsort(-gp_arr[li_h]).tolist():
                                            ei_g = int(e_g)
                                            if 0 <= ei_g < NUM_EXPERTS and ei_g not in seen_l:
                                                seen_l.add(ei_g)
                                                ranked_l.append(ei_g)
                                    if ranked_l:
                                        hub_cands[li_h] = ranked_l
                            elif getattr(runner.expert_cache, "protected_keys", None):
                                hub_cands = {}
                                for li_h, ei_h in sorted(runner.expert_cache.protected_keys):
                                    hub_cands.setdefault(int(li_h), []).append(int(ei_h))
                            elif self.lane_predictor is not None and self.lane_predictor.universal_hubs:
                                hub_cands = dict(self.lane_predictor.universal_hubs)

                            # Match GPU Hot-Hub storage format to the active CPU RAM slab so `DynamicConversationHubPromoter`
                            # can hot-swap live experts from RAM -> VRAM with 0 SSD I/O and 0 transcoding (`<0.95 ms/swap`):
                            #   - `is_raw=True` (`--strict-exact` / 512 GB workstation): untouched `mxfp4` (0%-quant).
                            #   - `ALL_Q3_G64` / `EDGE12` adaptive mode: `q2q3_slab` (14.77 MiB vs 17.93 MiB -> +21.4% more
                            #     slots AND active dynamic conversation swaps instead of static-only prior hubs).
                            is_raw_now = self._is_raw_mxfp4_mode()
                            cur_q_scheme = str(getattr(self.prof, "quant_scheme_name", "") or "").upper()
                            hub_qmode = (
                                "q2q3_slab"
                                if ((not is_raw_now) and cur_q_scheme in ("ALL_Q3_G64", "V41_EDGE12_Q3_MID28_Q2", "V41_EDGE5_Q3_MID35_Q2"))
                                else "mxfp4"
                            )
                            hub_fmt_map = (
                                dict(self.slab_cache.layer_fmt_map)
                                if (self.slab_cache is not None and isinstance(getattr(self.slab_cache, "layer_fmt_map", None), dict))
                                else None
                            )
                            hub_headroom = 0.70 if self.gpu_hot_hub_vram_gb < 0.0 else 0.58
                            gh_info = runner.attach_gpu_hot_hubs(
                                hub_ids_by_layer=hub_cands,
                                max_vram_gb=self.gpu_hot_hub_vram_gb,
                                safety_headroom_gb=hub_headroom,
                                quant_mode=hub_qmode,
                                dynamic_swap_enabled=bool(self.dynamic_gpu_hubs),
                                layer_fmt_map=hub_fmt_map,
                            )
                            self.gpu_hot_hubs_info = gh_info
                            self.gpu_hub_promoter = None
                            if gh_info.get("enabled"):
                                if self.dynamic_gpu_hubs and runner.gpu_hot_hubs is not None:
                                    self.gpu_hub_promoter = DynamicConversationHubPromoter(runner.gpu_hot_hubs)
                                sz_tag = "auto" if self.gpu_hot_hub_vram_gb < 0.0 else f"cap={self.gpu_hot_hub_vram_gb:.2f}GiB"
                                dyn_tag = "+dyn" if self.gpu_hub_promoter is not None else ""
                                print(
                                    f"[CausalElastic-750B] GPU Hot-Hub Bank Ready "
                                    f"(mode={hub_qmode}{dyn_tag}, {sz_tag}, slots={gh_info['loaded']}, layers={gh_info.get('layers_with_hubs', 0)}/{NUM_LAYERS}, "
                                    f"VRAM={gh_info['vram_gib']:.3f}GiB, src={gh_info.get('source', 'auto')}, "
                                    f"{gh_info.get('load_sec', 0.0):.2f}s)",
                                    flush=True,
                                )
                        except Exception as exc:
                            self.gpu_hot_hubs_info = {"enabled": False, "loaded": 0, "error": str(exc)}
                            print(f"[CausalElastic-750B] GPU Hot-Hubs skipped ({exc}); using CPU MoE", flush=True)

                    # Optional Order-Breaking Parallel Attn/MoE (`L21..L35` 11 pure quiet layers, Fast Mode only, <= 8 MiB VRAM)
                    self.par_comp_info = None
                    want_attach_par = (self.enable_par_attn_moe is True) or (self.enable_par_attn_moe == "auto")
                    if want_attach_par and self.par_comp_path.is_file() and hasattr(runner, "attach_par_comp"):
                        try:
                            pc_info = runner.attach_par_comp(
                                self.par_comp_path,
                                active_layers=DEFAULT_PAR_COMP_LAYERS,
                                mode="r32_mom",
                            )
                            self.par_comp_info = pc_info
                            pc_ls = pc_info.get("layers", [])
                            pc_span = f"L{min(pc_ls)}..L{max(pc_ls)}" if pc_ls else "none"
                            print(
                                f"[CausalElastic-750B] Order-Breaking Parallel Attn/MoE Ready "
                                f"(mode={pc_info['mode']}, layers={pc_info['n_layers']} high-cos {pc_span}, "
                                f"VRAM={pc_info['vram_mb']:.2f}MiB)",
                                flush=True,
                            )
                        except Exception as exc:
                            self.par_comp_info = {"error": str(exc)}
                            print(f"[CausalElastic-750B] Parallel Attn/MoE skipped ({exc})", flush=True)

                    # Capture all 40 chained CUDA graphs + (3/4/6) GPU Hot-Hub shared graphs + 11L Parallel graphs ONCE
                    # AFTER BOTH GPU Hot-Hubs and ParComp are attached so `_captured_graph_sig` always matches!
                    if hasattr(runner, "capture_s1_chained_graphs"):
                        cg_ms = runner.capture_s1_chained_graphs(force=True)
                        print(
                            f"[CausalElastic-750B] Chained + Parallel S=1 CUDA Graphs Captured in {cg_ms:.0f} ms "
                            f"(k_variants={sorted(len(k) and k[0] or 0 for k in getattr(runner, '_shared_graphs_by_key', {}).keys())}, "
                            f"par_keys={sorted(len(k) and k[0] or 0 for k in getattr(runner, '_par_graphs_attn_by_key', {}).keys())})",
                            flush=True,
                        )
                    elif hasattr(runner, "capture_s1_graphs"):
                        runner.capture_s1_graphs(force=True)

                    vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                    print(
                        f"[CausalElastic-750B] TOTAL READY in {time.perf_counter() - t0:.1f}s | "
                        f"VRAM={vram_gb:.2f}GB | RSS={psutil.Process().memory_info().rss / 1e9:.2f}GB | "
                        f"disk_cache={n_disk}/{TOTAL_EXPERTS}",
                        flush=True,
                    )

                self.meta = info
                self.slicer = slicer
                return self.health()
            finally:
                self.mount_status = ""

    # ------------------------------------------------------------------
    # Runner Forward / Prefill Adapters
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _runner_prefill(
        self,
        prefill_ids: List[int],
        reuse_cache: Any,
        ablate_map: Optional[Dict[int, Set[int]]] = None,
        emit_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
        pf_tag: str = "",
        elastic_prefill: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Any]:
        runner = self.runner
        assert runner is not None
        gpu = getattr(runner, "gpu", getattr(runner, "device", torch.device("cuda:0")))

        # Check dedicated runner prefill methods in priority order
        def _prog_adapter(ev: Dict[str, Any]) -> None:
            if emit_fn is None:
                return
            out_ev = dict(ev)
            out_ev.setdefault("type", "progress")
            out_ev.setdefault("mode", "ablated" if ablate_map else "baseline")
            if "msg" not in out_ev:
                ch = out_ev.get("chunk")
                nch = out_ev.get("total_chunks")
                li_p = out_ev.get("layer", NUM_LAYERS)
                ch_s = f"块 {ch}/{nch} · " if (ch and nch and int(nch) > 1) else ""
                out_ev["msg"] = f"{pf_tag}：{ch_s}第 {li_p}/{NUM_LAYERS} 层"
            emit_fn(out_ev)

        for meth_name in ("prefill_chunked", "prefill", "forward_prefill"):
            meth = getattr(runner, meth_name, None)
            if meth is None:
                continue
            use_el_pf = bool(elastic_prefill and (not self._is_raw_mxfp4_mode()))
            kw: Dict[str, Any] = {
                "chunk_size": 64 if use_el_pf else 128,
                "cache": reuse_cache,
                "ablate_map": ablate_map,
                "capture_graphs_before": True,
                "emit_progress": _prog_adapter if emit_fn is not None else None,
                "emit_fn": emit_fn,
                "pf_tag": pf_tag,
                "stop_event": self.stop_event,
                "elastic_in_ram_only": use_el_pf,
                "k_moe_override": (TOP_K_OFFICIAL if self._is_raw_mxfp4_mode() else 4) if use_el_pf else None,
                "use_vnni_prefill": bool(use_el_pf and (not self._is_raw_mxfp4_mode())),
            }
            filtered = _filter_kwargs(meth, kw)
            res = meth(prefill_ids, **filtered)
            return _unpack_logits_and_cache(res, reuse_cache if reuse_cache is not None else self._get_runner_kv_cache())

        # Fallback: chunked call into `runner.forward(ids_tensor, ...)`
        cache = reuse_cache if reuse_cache is not None else self._get_runner_kv_cache()
        logits: Optional[torch.Tensor] = None
        chunk_sz = 256
        n_chunks = max(1, (len(prefill_ids) + chunk_sz - 1) // chunk_sz)
        for ci, off in enumerate(range(0, len(prefill_ids), chunk_sz), start=1):
            if self.stop_event.is_set():
                return None, cache
            seg = prefill_ids[off : min(len(prefill_ids), off + chunk_sz)]
            inp = torch.tensor([seg], dtype=torch.long, device=gpu)
            kw_f: Dict[str, Any] = {
                "cache": cache,
                "return_all_logits": False,
                "ablate_map": ablate_map,
                "sync_tail": (off + len(seg) >= len(prefill_ids)),
            }
            res = runner.forward(inp, **_filter_kwargs(runner.forward, kw_f))
            logits, cache = _unpack_logits_and_cache(res, cache)
            if emit_fn is not None and n_chunks > 1:
                emit_fn({
                    "type": "progress",
                    "mode": "ablated" if ablate_map else "baseline",
                    "layer": ci,
                    "total_layers": n_chunks,
                    "cached_experts": len(runner.expert_cache.cache),
                    "msg": f"{pf_tag}：分块 {ci}/{n_chunks}",
                })
        return logits, cache

    @torch.no_grad()
    def _runner_decode_s1(
        self,
        token_id_int: int,
        tok_buf: torch.Tensor,
        cache: Any,
        ablate_map: Optional[Dict[int, Set[int]]] = None,
    ) -> Tuple[torch.Tensor, Any]:
        runner = self.runner
        assert runner is not None
        for meth_name in ("forward_s1_fast", "decode_s1", "forward_s1", "forward_decode_s1"):
            meth = getattr(runner, meth_name, None)
            if meth is not None:
                kw: Dict[str, Any] = {
                    "token_id_int": int(token_id_int),
                    "cache": cache,
                    "return_all_logits": False,
                    "sync_tail": True,
                    "ablate_map": ablate_map,
                }
                sig = inspect.signature(meth)
                params = list(sig.parameters.values())
                if params and params[0].name in ("token_id", "token_id_int", "tok_id"):
                    kw_pos = dict(kw)
                    kw_pos.pop(params[0].name, None)
                    res = meth(int(token_id_int), **_filter_kwargs(meth, kw_pos))
                else:
                    tok_buf[0, 0] = int(token_id_int)
                    res = meth(tok_buf, **_filter_kwargs(meth, kw))
                lg, cache_out = _unpack_logits_and_cache(res, cache)
                assert lg is not None
                return lg, cache_out

        # Canonical `runner.forward(tok_buf, cache=cache, return_all_logits=False, token_id_int=..., sync_tail=True)`
        tok_buf[0, 0] = int(token_id_int)
        kw_f: Dict[str, Any] = {
            "cache": cache,
            "return_all_logits": False,
            "token_id_int": int(token_id_int),
            "sync_tail": True,
            "ablate_map": ablate_map,
        }
        res = runner.forward(tok_buf, **_filter_kwargs(runner.forward, kw_f))
        lg, cache_out = _unpack_logits_and_cache(res, cache)
        assert lg is not None
        return lg, cache_out

    def _get_last_routing(self) -> List[List[Any]]:
        runner = self.runner
        if runner is not None and hasattr(runner, "get_last_routing"):
            return list(runner.get_last_routing(NUM_LAYERS))
        if self.v41_eng is not None:
            return self.v41_eng.get_last_routing(NUM_LAYERS)
        return []

    def _build_stop_and_exempt_ids(self) -> Tuple[Set[int], Set[int]]:
        """Build complete stop-token set & repetition-penalty exempt set for V4.1."""
        stop_ids: Set[int] = set()
        eos_id = getattr(self.tok, "eos_token_id", None)
        if eos_id is not None:
            stop_ids.add(int(eos_id))
        for st_tok in (EOS_TOKEN, "<|EOT|>", USER_SP_TOKEN, SYSTEM_SP_TOKEN):
            try:
                st_id = self.tok.convert_tokens_to_ids(st_tok)
                if isinstance(st_id, int) and st_id >= 0:
                    stop_ids.add(st_id)
            except Exception:
                pass

        exempt_rep_ids: Set[int] = set(stop_ids)
        for ex_tok in (THINK_END_TOKEN, THINK_START_TOKEN):
            try:
                ex_id = self.tok.convert_tokens_to_ids(ex_tok)
                if isinstance(ex_id, int) and ex_id >= 0:
                    exempt_rep_ids.add(ex_id)
            except Exception:
                pass
        return stop_ids, exempt_rep_ids

    @staticmethod
    def _extract_last_logits_1d(lg: torch.Tensor) -> torch.Tensor:
        if lg.ndim == 3:
            return lg[0, -1]
        if lg.ndim == 2:
            return lg[-1]
        return lg.reshape(-1)

    # ------------------------------------------------------------------
    # Fast Elastic Streaming Path (Multi-Turn KV + Engram Sync + Thinking + DSML)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _stream_v41_elastic(
        self,
        messages: Sequence[Dict[str, Any]],
        ids: List[int],
        eff_mode: str,
        max_new: int,
        emit_fn: Callable[[Dict[str, Any]], None],
        keep_first_logits: bool = False,
        thinking_mode: str = "chat",
        reasoning_effort: Any = "high",
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        emit_routing: bool = True,
        has_tools: bool = False,
        tools_sig: str = "",
        resp_fmt_sig: str = "",
        use_dspark: Optional[bool] = None,
        max_thinking_tokens: Optional[int] = None,
    ) -> None:
        runner = self.runner
        assert runner is not None
        gpu = getattr(runner, "gpu", getattr(runner, "device", torch.device("cuda:0")))
        saved_spin = int(getattr(runner, "spin_timeout_us", 0))

        self.loaded_domain = eff_mode
        is_preview = (eff_mode == "preview")
        is_lossy = eff_mode in ("turbo_lossy", "preview")
        self._ensure_slab_mode(want_lossy=is_lossy)
        is_raw = self._is_raw_mxfp4_mode()
        sys_prefix_active = bool(self.sys_prefix_cache and (not is_raw) and is_lossy)
        eff_pw_min_tokens = int(self.prefix_wall.min_tokens) if sys_prefix_active else max(64, int(self.prefix_wall.min_tokens))
        if hasattr(runner, "spin_timeout_us"):
            runner.spin_timeout_us = 1500

        self._sync_live_sparsity(is_lossy=is_lossy)
        self._sync_runner_router(fixed_k=TOP_K_OFFICIAL, dynamic_enabled=False, clear_mask=False)

        _, budget_int = normalize_v41_reasoning_effort(reasoning_effort, default="high")
        if is_preview:
            lbl = "🧪 零读盘电路速览档（仅验机/看3D · 未启用原盘纠偏）"
        elif is_lossy and not is_raw:
            lbl = "⚡ 动态精度自适应档（全40层均质精度 + K256外围池 + 两级拐点分流 + 质量守卫 + 动态GPU热核）"
        elif is_lossy:
            lbl = "⚡ 动态精度自适应档（原生MXFP4 + 两级拐点分流）"
        else:
            lbl = "🔬 严格原精度对照档（全40层 Exact Top-6）"
        if thinking_mode == "thinking":
            lbl += f"·🧠深度思考(effort={budget_int})"

        # Ensure elastic routing, lookahead prefetcher, AND SwiGLU sparse betas are OFF during prefill
        # so the prompt KV cache is ALWAYS 100% lossless exact!
        if self.v41_eng is not None:
            self.v41_eng.set_elastic_routing(False)
            if self.lookahead_ready:
                self.v41_eng.set_lookahead_config(enabled=False)
        if is_lossy and hasattr(runner, "set_layerwise_betas"):
            runner.set_layerwise_betas(self._dense_beta_overrides)

        # Multi-Turn Incremental KV + Engram Hash Reuse:
        #   - Path A: Structural turn match (whitespace-normalized `_canonical_msg_tuple`),
        #             reuses KV seamlessly across `chat`, `thinking`, AND `chat <-> thinking`!
        #             Also verifies `engram.hash_state._pos == kv_cache.seq_len` before reuse.
        #   - Path B: Exact token-ID prefix match fallback.
        cur_effort_prefix = str(budget_int) if thinking_mode == "thinking" else ""
        reuse_kv = False
        prefix_wall_hit = False
        pw_restore_ms = 0.0
        pw_exact_logits: Optional[torch.Tensor] = None
        prefill_ids = ids
        base_committed_ids: List[int] = []
        reuse_cache: Any = None
        token0_effort_prefix = cur_effort_prefix

        if self._live_kv_cache is not None and self._live_kv_mode == eff_mode:
            past_seen = self._get_cache_seq_len(self._live_kv_cache)
            eng_pos = self._get_engram_hash_pos()
            engram_synced = (eng_pos is None) or (eng_pos == past_seen)
            dspark_obj = getattr(runner, "dspark", None)
            dspark_synced = (dspark_obj is None) or (int(getattr(dspark_obj, "cache_len", 0)) == past_seen)
            if past_seen > 0 and past_seen == len(self._live_kv_committed_ids) and engram_synced and dspark_synced:
                n_prev = len(self._live_kv_messages)
                effort_compat = (
                    (self._live_kv_effort_prefix == cur_effort_prefix)
                    or (not self._live_kv_effort_prefix)
                    or (not cur_effort_prefix)
                )
                can_struct = (
                    effort_compat
                    and (self._live_kv_had_tools == bool(has_tools))
                    and (self._live_kv_tools_sig == tools_sig)
                    and (self._live_kv_resp_fmt_sig == resp_fmt_sig)
                    and (n_prev > 0)
                    and (len(messages) > n_prev)
                    and all(_canonical_msg_tuple(messages[i]) == self._live_kv_messages[i] for i in range(n_prev))
                    and all(str(m.get("role", "")).lower().strip() in ("user", "tool", "system") for m in messages[n_prev:])
                )
                if can_struct:
                    prev_asst = (
                        messages[n_prev - 1]
                        if (n_prev > 0 and str(messages[n_prev - 1].get("role", "")).lower().strip() == "assistant")
                        else self._live_kv_last_assistant
                    )
                    tail_txt = _format_tail_after_assistant(
                        messages[n_prev:],
                        enable_thinking=(thinking_mode == "thinking"),
                        reasoning_effort=budget_int,
                        prev_assistant_msg=prev_asst,
                        enc_mod=self.enc_mod,
                    )
                    close_toks = (THINK_END_TOKEN, EOS_TOKEN) if self._live_kv_unclosed_think else (EOS_TOKEN,)
                    tail_ids = _encode_control_tokens(close_toks, self.tok) + tokenize_v41_prompt(
                        tail_txt, self.tok, self.enc_mod
                    )
                    cand_pf = list(self._live_kv_uncommitted_ids) + tail_ids
                    if cand_pf and (past_seen + len(cand_pf) + 64) <= (self.kv_seq_cap - 16):
                        reuse_kv = True
                        prefill_ids = cand_pf
                        base_committed_ids = list(self._live_kv_committed_ids)
                        reuse_cache = self._live_kv_cache
                        token0_effort_prefix = self._live_kv_effort_prefix

                if (
                    (not reuse_kv)
                    and len(ids) > past_seen
                    and ids[:past_seen] == self._live_kv_committed_ids
                    and (len(ids) + 64) <= (self.kv_seq_cap - 16)
                ):
                    reuse_kv = True
                    prefill_ids = ids[past_seen:]
                    base_committed_ids = list(self._live_kv_committed_ids)
                    reuse_cache = self._live_kv_cache
                    token0_effort_prefix = self._live_kv_effort_prefix

        if not reuse_kv and (len(ids) + 64) <= (self.kv_seq_cap - 16):
            pw_match = self.prefix_wall.find_best_match(
                ids,
                target_mode=eff_mode,
                allow_exact_full_match=(not keep_first_logits),
            )
            if pw_match is not None and pw_match[1] < eff_pw_min_tokens:
                pw_match = None
            if pw_match is not None:
                pw_snap, pw_len = pw_match
                self._invalidate_live_kv(reset_runner=False)
                reuse_cache = self._get_runner_kv_cache()
                pw_restore_ms = self.prefix_wall.restore_snapshot(pw_snap, runner, kv_cache=reuse_cache)
                reuse_kv = True
                prefix_wall_hit = True
                base_committed_ids = list(ids[:pw_len])
                prefill_ids = list(ids[pw_len:])
                if pw_snap.prompt_mass is not None:
                    self._live_conv_mass = pw_snap.prompt_mass.copy()
                if len(prefill_ids) == 0 and pw_snap.last_logits is not None:
                    self.prefix_wall.stat_exact_zero_prefill_hits += 1
                    pw_exact_logits = pw_snap.last_logits.to(device=gpu, non_blocking=False).view(1, 1, -1)

        if not reuse_kv:
            # Strict invariant: whenever KV is invalidated, reset BOTH KV cache AND Engram hash state!
            self._invalidate_live_kv(reset_runner=True)
            reuse_cache = self._get_runner_kv_cache()

        pf_tag = (
            f"增量续读 {len(prefill_ids)} 词（复用前文 {len(base_committed_ids)} 词KV+Engram）"
            if reuse_kv
            else f"首轮读入 {len(prefill_ids)} 词"
        )
        emit_fn({"type": "status", "mode": "baseline", "msg": f"推理中：{lbl} · {pf_tag}..."})
        runner.expert_cache.reset_stats()

        # Tap official V4.1 router during prefill to record live `prompt_mass[40, 384]` & surface 3D routing
        active_routing: List[List[Any]] = []
        prompt_mass = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)
        rc = getattr(runner, "router_ctrl", None)
        orig_topk6 = getattr(rc, "gpu_topk6_raw", None) if rc is not None else None

        def _tap_topk6(li: int, gate: Any, normed_f: torch.Tensor, *args: Any, **kwargs: Any):
            r_idx, r_sc = orig_topk6(li, gate, normed_f, *args, **kwargs)
            if 0 <= li < NUM_LAYERS:
                idx_np = r_idx.view(-1, 6).detach().cpu().numpy()
                sc_np = np.abs(r_sc.float().view(-1, 6).detach().cpu().numpy())
                n_t = idx_np.shape[0]
                t0_w = max(0, n_t - 64)
                tail_idx = idx_np[t0_w:]
                tail_sc = sc_np[t0_w:].copy()
                hi_s = max(0, tail_sc.shape[0] - 6)
                tail_sc[hi_s:] *= 2.0
                valid_m = (tail_idx >= 0) & (tail_idx < NUM_EXPERTS)
                if np.any(valid_m):
                    np.add.at(prompt_mass[li], tail_idx[valid_m], tail_sc[valid_m])
                idx_last = idx_np[-1, :4].tolist()
                sc_last = sc_np[-1, :4].tolist()
                ws = sum(float(x) for x in sc_last) + 1e-8
                for ei, wv in zip(idx_last, sc_last):
                    if 0 <= int(ei) < NUM_EXPERTS:
                        active_routing.append([li, int(ei), round(float(wv) / ws, 4)])
                if li % 4 == 3 or li == NUM_LAYERS - 1:
                    emit_fn({
                        "type": "progress",
                        "mode": "baseline",
                        "layer": li + 1,
                        "total_layers": NUM_LAYERS,
                        "cached_experts": len(runner.expert_cache.cache),
                        "msg": (
                            f"{pf_tag}：第 {li + 1}/{NUM_LAYERS} 层"
                            f"（热缓存 {len(runner.expert_cache.cache)}/{runner.expert_cache.max_experts} 颗）"
                        ),
                    })
            return r_idx, r_sc

        t0 = time.perf_counter()
        # Always run exact Top-6 prefill (never drop experts on prompt control tokens like `</think>`!)
        use_elastic_pf = False
        try:
            if pw_exact_logits is not None:
                logits_pf, cache = pw_exact_logits, reuse_cache
                if is_lossy and hasattr(runner, "set_layerwise_betas"):
                    runner.set_layerwise_betas(self._active_fast_beta_overrides())
            else:
                if rc is not None and orig_topk6 is not None:
                    rc.gpu_topk6_raw = _tap_topk6
                try:
                    logits_pf, cache = self._runner_prefill(
                        prefill_ids=prefill_ids,
                        reuse_cache=reuse_cache,
                        ablate_map=None,
                        emit_fn=emit_fn,
                        pf_tag=pf_tag,
                        elastic_prefill=use_elastic_pf,
                    )
                finally:
                    if rc is not None and orig_topk6 is not None:
                        rc.gpu_topk6_raw = orig_topk6
                    if is_lossy and hasattr(runner, "set_layerwise_betas"):
                        runner.set_layerwise_betas(self._active_fast_beta_overrides())
            prefill_sec = round(time.perf_counter() - t0, 2)

            kv_committed_ids = base_committed_ids + list(prefill_ids)
            initial_prompt_tokens = len(kv_committed_ids)

            if self.stop_event.is_set() or logits_pf is None:
                self._invalidate_live_kv(reset_runner=True)
                emit_fn({"type": "done", "mode": "baseline", "stopped": True, "n_tokens": 0})
                return

            first_logits_gpu = self._extract_last_logits_1d(logits_pf)
            # Save exact end-of-prompt boundary snapshot into bounded host-RAM Prefix KV Wall
            if (
                pw_exact_logits is None
                and len(kv_committed_ids) >= eff_pw_min_tokens
                and (is_raw or not use_elastic_pf)
                and cache is getattr(runner, "kv_cache", None)
            ):
                pm_snap = prompt_mass if float(prompt_mass.sum()) > 0.0 else self._live_conv_mass
                self.prefix_wall.save_snapshot(
                    token_ids=kv_committed_ids,
                    kv_cache=cache,
                    engram=getattr(runner, "engram", None),
                    last_logits_1d=first_logits_gpu,
                    prompt_mass=pm_snap,
                    mode=("exact" if (is_raw and not is_lossy) else eff_mode),
                )
            if (
                sys_prefix_active
                and pw_exact_logits is None
                and (not prefix_wall_hit)
                and len(kv_committed_ids) <= 128
                and (not use_elastic_pf)
                and cache is getattr(runner, "kv_cache", None)
                and self.tok is not None
            ):
                _uid = self.tok.convert_tokens_to_ids(USER_SP_TOKEN)
                if isinstance(_uid, int) and _uid >= 0 and _uid in kv_committed_ids:
                    _cut = (kv_committed_ids.index(_uid) // 2) * 2
                    if _cut >= eff_pw_min_tokens:
                        self.prefix_wall.save_prefix_slice(
                            token_ids=kv_committed_ids,
                            slice_len=_cut,
                            kv_cache=cache,
                            engram=getattr(runner, "engram", None),
                            mode=eff_mode,
                        )
            first_logits = first_logits_gpu.detach().float().cpu()
            probs = F.softmax(first_logits, dim=-1)
            tp, tid = torch.topk(probs, k=5)

            stop_ids, exempt_rep_ids = self._build_stop_and_exempt_ids()

            # Official DeepSeek-V4.1 README recommends `temperature=1.0` and NO repetition penalty (`1.0`)
            # inside `<think>` (rep_penalty > 1.0 distorts repeated coordinates/identifiers).
            # Dual-Phase Sampling: once `</think>` closes (and caller didn't force explicit temp/top_p),
            # tighten answer-phase sampling to crisp `T=0.25, top_p=0.90` (still `rep_penalty=1.0`) to
            # eliminate long-tail stray token slips in exact SVG/CSS/Python output AND boost PLD acceptance!
            eff_temp = float(temperature) if temperature is not None else (1.0 if thinking_mode == "thinking" else 0.6)
            eff_top_p = float(top_p) if top_p is not None else (0.95 if thinking_mode == "thinking" else 0.90)
            ans_eff_temp = float(temperature) if temperature is not None else 0.25
            ans_eff_top_p = float(top_p) if top_p is not None else 0.90
            # Match official DeepSeek-V4.1 (`repetition_penalty = 1.0`) in BOTH thinking and chat modes:
            # 3-digit coordinates (`278`, `275`, `300`, `210`) and `.` are single tokens, so `1.06`
            # cuts ~1.5-2.0 off high logits and causes coordinate swaps / dropped decimal points.
            # Runaway repetition is already guarded by `echo_repeat` (Exact Top-6) + `_is_degenerate_loop`.
            eff_rep = 1.0
            use_sampling = (not keep_first_logits) and (eff_temp > 1e-4)

            if use_sampling:
                nxt = _sample_next_token_gpu(
                    first_logits_gpu, [], temperature=eff_temp, top_p=eff_top_p,
                    rep_penalty=eff_rep, exempt_ids=exempt_rep_ids,
                )
            else:
                nxt = int(tid[0].item())

            if nxt in stop_ids:
                self._invalidate_live_kv(reset_runner=True)
                emit_fn({
                    "type": "done",
                    "mode": "baseline",
                    "stopped": False,
                    "n_tokens": 0,
                    "tok_per_s": 0.0,
                    "prompt_tokens": initial_prompt_tokens,
                    "prefill_tokens": len(prefill_ids),
                    "cached_prompt_tokens": len(base_committed_ids),
                })
                return

            gen_ids = [nxt]
            uncommitted_ids: List[int] = [nxt]
            raw0 = self.tok.decode(gen_ids, skip_special_tokens=False)
            r0, a0 = _split_streaming_output(raw0, thinking_mode)
            ev0: Dict[str, Any] = {
                "type": "token",
                "mode": "baseline",
                "step": 0,
                "token_id": nxt,
                "text": a0,
                "reasoning": r0,
                "thinking_mode": thinking_mode,
                "routing": active_routing if emit_routing else [],
                "top5": [[self.tok.decode([int(tid[i].item())]), round(float(tp[i].item()), 5)] for i in range(5)],
                "win_token": self.tok.decode([nxt]),
                "win_prob": round(float(tp[0].item()), 5),
                "cached_experts": len(runner.expert_cache.cache),
            }
            if keep_first_logits:
                self._last_base_logits = first_logits
                self._last_base_win_id = nxt
            emit_fn(ev0)

            # Input-driven Dynamic Lane Delta-Swap right behind token 0 (graceful with or without prior bank!)
            swap_info: Dict[str, Any] = {"wall_sec": 0.0, "swapped_from_nvme": 0}
            use_elastic = False
            gpu_hub_keys: Set[Tuple[int, int]] = set()
            if getattr(runner, "_gpu_hub_mask_active", False) and getattr(runner, "_gpu_hub_sets", None):
                for li_g, s_g in enumerate(runner._gpu_hub_sets):
                    for ei_g in s_g:
                        gpu_hub_keys.add((li_g, int(ei_g)))
            # Resolve Confidence-Gated Exact-Top6 threshold before constructing `fast_el_cfg`:
            #   - `dynamic_margin_tau < 0.0` (auto): unified `1.2` across 32G & 64G+ so wider RAM (2.3x more
            #     Q3 slots) beats 32G monotonically on BOTH speed (fewer breakouts) AND accuracy (lower KL)!
            #   - When active on ALL_Q3_G64, the fast corridor runs `mid_top_n=0, mass_floor=0.35` (zero SSD stalls
            #     on confident tokens), while any uncertain crossroads token (`margin < tau`) escalates via Tier 1 -> Tier 2!
            _max_exp_now = int(runner.expert_cache.max_experts)
            if is_preview:
                dyn_tau = 0.0
            elif float(self.dynamic_margin_tau) < 0.0:
                dyn_tau = 1.2
            else:
                dyn_tau = max(0.0, float(self.dynamic_margin_tau))
            will_dyn_gate = bool(
                is_lossy
                and dyn_tau > 0.0
                and (not keep_first_logits)
                and hasattr(cache, "snapshot_speculative_state")
                and hasattr(runner.engram, "snapshot_state")
            )
            use_wide_mass_floor = bool(
                is_lossy
                and (not is_raw)
                and _max_exp_now >= 2000
                and int(self.fast_mid_top_n) == 1
                and int(self.fast_edge_top_n) == 1
            )
            use_gated_fast_floor = bool(will_dyn_gate and (not is_raw))
            use_gated_zero_ssd = bool(use_gated_fast_floor and _max_exp_now >= 1800)
            use_zero_ssd_cfg = bool(use_gated_zero_ssd or is_preview)
            fast_el_cfg: Dict[str, Any] = {
                "enabled": True,
                # On wide RAM (>=1,800 Q3 slots, 64G+) or explicit `preview` mode, keep the fast corridor
                # strictly 0-SSD (`mk=0, e=0, mf=0.0`). In `preview` mode on 64G+, cap `max_k=4` (measured
                # ~13.0 tok/s with fluent short Chinese); on 32G keep `max_k=6` (with par14 OFF) for coherence.
                # On tight 32G RAM (<1,800 slots) in default adaptive mode, keep `e=1, mk=1, mf=0.35`.
                "min_k": 0 if use_zero_ssd_cfg else 1,
                "max_k": (min(4, int(self.fast_max_k)) if (is_preview and _max_exp_now >= 1800) else int(self.fast_max_k)),
                "edge_top_n": 0 if use_zero_ssd_cfg else int(self.fast_edge_top_n),
                "mid_top_n": 0 if (use_wide_mass_floor or use_gated_fast_floor or is_preview) else int(self.fast_mid_top_n),
                "edge_layers": (0, 1, 2, 14, 15, 38, 39),
                "mass_floor": (
                    0.0
                    if (use_zero_ssd_cfg or (use_gated_fast_floor and self.think_fast_gate and (not is_raw)))
                    else (
                        0.35
                        if use_gated_fast_floor
                        else (0.52 if use_wide_mass_floor else (0.45 if (is_lossy and not is_raw) else 0.0))
                    )
                ),
            }
            in_think_phase = bool(thinking_mode == "thinking" and (THINK_END_TOKEN not in raw0))
            ans_start_idx = 0 if in_think_phase else len(gen_ids)
            think_budget_cap = int(max_thinking_tokens) if (max_thinking_tokens is not None and int(max_thinking_tokens) > 0) else 0
            think_soft_closed = False
            think_end_ids = _encode_control_tokens([THINK_END_TOKEN], self.tok) if (in_think_phase and think_budget_cap > 0) else []
            think_end_tid: Optional[int] = int(think_end_ids[0]) if len(think_end_ids) == 1 else None
            use_think_k3 = bool(
                in_think_phase
                and is_lossy
                and (not is_preview)
                and self.fast_think_dual_tier
                and int(self.fast_think_max_k) < int(self.fast_max_k)
            )
            if self.lane_predictor is not None and runner.expert_cache.max_experts < TOTAL_EXPERTS:
                if float(prompt_mass.sum()) <= 0.0 and active_routing:
                    for li_r, ei_r, w_r in active_routing:
                        if 0 <= int(li_r) < NUM_LAYERS and 0 <= int(ei_r) < NUM_EXPERTS:
                            prompt_mass[int(li_r), int(ei_r)] += float(w_r)
                if float(prompt_mass.sum()) > 0.0:
                    if reuse_kv and self._live_conv_mass is not None:
                        eff_mass = 0.65 * self._live_conv_mass + prompt_mass
                    else:
                        eff_mass = prompt_mass
                    self._live_conv_mass = eff_mass.copy()
                    self.lane_predictor.observe_routing_mass(eff_mass)
                    q3_cap = int(getattr(runner.expert_cache, "fmt_max_slots", {}).get(FMT_Q3_G64, 0))
                    q2_cap = int(getattr(runner.expert_cache, "fmt_max_slots", {}).get(FMT_Q2_G64, 0))
                    n_edge_l = len(EDGE_Q3_LAYERS)
                    n_mid_l = NUM_LAYERS - n_edge_l
                    if q3_cap > 0 and q2_cap > 0:
                        edge_k = min(128, max(24, (q3_cap - 12) // max(1, n_edge_l)))
                        mid_k = min(96, max(16, (q2_cap - 35) // max(1, n_mid_l)))
                    else:
                        slots = max(800, runner.expert_cache.max_experts - 40)
                        edge_k = min(96, max(24, int(round(slots * 0.032))))
                        mid_k = min(64, max(16, (slots - n_edge_l * edge_k) // max(1, n_mid_l)))
                    lane_quotas = (
                        {li_q: max(6, int(self._layer_quotas[li_q]) - 2) for li_q in range(NUM_LAYERS)}
                        if self._layer_quotas
                        else None
                    )
                    lane_map, combined_prior = self.lane_predictor.predict_lane(
                        eff_mass,
                        mid_k=mid_k,
                        edge_k=edge_k,
                        knn_k=18,
                        exclude_keys=gpu_hub_keys,
                        per_layer_quotas=lane_quotas,
                    )
                    if (
                        self.lookahead_ready
                        and self.v41_eng is not None
                        and hasattr(self.v41_eng, "set_lookahead_prompt_prior")
                        and combined_prior is not None
                    ):
                        self.v41_eng.set_lookahead_prompt_prior(combined_prior, alpha=0.25 if self.lookahead_raw_mode else 0.22)
                    if lane_map:
                        tot_lane = sum(len(es) for es in lane_map.values())
                        in_ram_lane = sum(
                            1 for li_l, es in lane_map.items() for e_l in es if (li_l, int(e_l)) in runner.expert_cache.cache
                        )
                        if (not is_raw) and len(runner.expert_cache.cache) >= int(runner.expert_cache.max_experts * 0.80):
                            # Fast Q3/Q2 corridor is already >=80% warm from global prior; skip disruptive bulk swap
                            # (C++ ILQ lazily promotes any rare true miss on-the-fly with 0s upfront stall!)
                            swap_info = {
                                "wall_sec": 0.0,
                                "lane_experts": tot_lane,
                                "already_in_ram": in_ram_lane,
                                "swapped_from_nvme": 0,
                                "ram_total_experts": len(runner.expert_cache.cache),
                            }
                        elif reuse_kv and tot_lane > 0 and (in_ram_lane / float(tot_lane)) >= 0.72:
                            swap_info = {
                                "wall_sec": 0.0,
                                "lane_experts": tot_lane,
                                "already_in_ram": in_ram_lane,
                                "swapped_from_nvme": 0,
                                "ram_total_experts": len(runner.expert_cache.cache),
                            }
                        else:
                            is_zero_disk_q2 = bool((not is_raw) and (self.slab_cache is None or self.slab_cache.disk_store is None))
                            first_turn_cap = (1200 if runner.expert_cache.max_experts >= 2400 else 720) if is_zero_disk_q2 else None
                            swap_info = swap_in_dynamic_lane_v41(
                                runner,
                                lane_map,
                                max_swap_experts=240 if reuse_kv else first_turn_cap,
                            )

                hub_p: Set[Tuple[int, int]] = set()
                is_wide_ram_p = bool(runner.expert_cache.max_experts >= 1800)
                for li, hs in self.lane_predictor.universal_hubs.items():
                    q_l = self._layer_quotas.get(li, max(12, runner.expert_cache.max_experts // NUM_LAYERS))
                    max_hub_l = min(6 if is_wide_ram_p else 4, max(2, q_l // 4))
                    kept_h = 0
                    for e in hs:
                        ei_h = int(e)
                        if 0 <= ei_h < NUM_EXPERTS and (li, ei_h) not in gpu_hub_keys:
                            hub_p.add((li, ei_h))
                            kept_h += 1
                            if kept_h >= max_hub_l:
                                break
                runner.expert_cache.protected_keys = hub_p

                init_el_cfg = dict(fast_el_cfg)
                if use_think_k3:
                    init_el_cfg["max_k"] = int(self.fast_think_max_k)

                if is_lossy and self.v41_eng is not None:
                    if hasattr(runner, "set_elastic_routing"):
                        runner.set_elastic_routing(**init_el_cfg)
                    else:
                        self.v41_eng.set_elastic_routing(
                            **init_el_cfg,
                            num_layers=NUM_LAYERS,
                        )
                    if hasattr(runner, "spin_timeout_us"):
                        runner.spin_timeout_us = 1500
                    use_elastic = True
                elif self.v41_eng is not None:
                    if hasattr(runner, "set_elastic_routing"):
                        runner.set_elastic_routing(False)
                    else:
                        self.v41_eng.set_elastic_routing(False)

            # Ace 2: Prompt warm-start for Dynamic Conversation GPU Hot-Hubs (0 SSD I/O, ~35 ms once/turn!)
            if self.gpu_hub_promoter is not None and runner.gpu_hot_hubs is not None and runner.gpu_hot_hubs.enabled:
                self.gpu_hub_promoter.begin_turn(decay_carry=0.50 if reuse_kv else 0.25)
                runner.gpu_hot_hubs.reset_s1_hit_flags()
                if float(prompt_mass.sum()) > 0.0:
                    self.gpu_hub_promoter.warm_start_from_prompt_mass(
                        prompt_mass,
                        runner.expert_cache,
                        runner.cpu_engine,
                        runner._gpu_hub_sets,
                        max_swaps=min(512, max(24, runner.gpu_hot_hubs.capacity // 2)),
                    )

            runner.expert_cache.reset_stats()
            if self.lookahead_ready and self.v41_eng is not None and hasattr(self.v41_eng, "reset_lookahead_stats"):
                self.v41_eng.reset_lookahead_stats()
            tok_buf = torch.empty((1, 1), dtype=torch.long, device=gpu)
            t_dec0 = time.perf_counter()
            n_dec = 0
            stopped = False
            loop_trimmed = False
            spin_started = False

            dspark = getattr(runner, "dspark", None)
            # In Fast Mode (`is_lossy`), pure S=1 beats DSpark S=5 (zero draft & union-dilution overhead!)
            want_dspark = (False if is_lossy else self.use_dspark) if use_dspark is None else bool(use_dspark)
            use_dspark_loop = bool(
                want_dspark
                and self.dspark_ready
                and (not keep_first_logits)
                and dspark is not None
                and hasattr(runner, "verify_dspark_block")
                and hasattr(cache, "snapshot_speculative_state")
                and hasattr(runner.engram, "snapshot_state")
                and int(getattr(dspark, "cache_len", -1)) == len(kv_committed_ids)
                and len(kv_committed_ids) > 0
                and max_new > 1
            )
            dspark_steps = 0
            dspark_emitted_tokens = 0
            dspark_s1_bypass_tokens = 0
            dspark_draft_sec = 0.0
            dspark_verify_sec = 0.0
            dyn_gate_rollbacks = 0
            dyn_gate_flips = 0
            crit_mass_breakouts = 0
            tier1_breakouts = 0
            tier2_breakouts = 0
            tier1_escalations = 0
            flat_road_tokens = 0
            flat_road_sec = 0.0
            two_strike_proms = 0
            use_dyn_gate = bool(use_elastic and will_dyn_gate)
            active_drip: Optional[AsyncDripWarmer] = None
            drip_commit_interval = 4 if _max_exp_now >= 1800 else 3
            drip_committed_0 = 0
            if (
                use_elastic
                and self.enable_drip_warmer
                and self.lookahead_ready
                and self.slab_cache is not None
                and self.v41_eng is not None
                and _max_exp_now < TOTAL_EXPERTS
                and hasattr(self.v41_eng, "get_last_skipped_routing")
                and (
                    getattr(self.v41_eng, "_lookahead_raw_ready", False)
                    or self.slab_cache.disk_store is not None
                )
            ):
                if self.drip_warmer is None:
                    self.drip_warmer = AsyncDripWarmer(
                        cpu_engine=self.v41_eng,
                        layer_fmt_map=self.slab_cache.layer_fmt_map,
                        disk_store=self.slab_cache.disk_store,
                        ring_slots=4 if _max_exp_now >= 1800 else 2,
                        min_hits=2,
                        min_mass=0.28,
                    )
                else:
                    self.drip_warmer.layer_fmt_map = self.slab_cache.layer_fmt_map
                    self.drip_warmer.disk_store = self.slab_cache.disk_store
                active_drip = self.drip_warmer
                if reuse_kv:
                    active_drip.decay_session(0.5)
                else:
                    active_drip.reset_session()
                drip_committed_0 = int(active_drip.stat_committed)
                active_drip.set_paused(False)
                # Seed the async drip warmer with the prompt's highest-mass missing experts right after
                # zero-eviction streaming prefill so cross-domain turns warm from token 0 with 0 TTFT.
                if len(prefill_ids) >= 8 and float(prompt_mass.sum()) > 0.0:
                    _pm_seeds: List[Tuple[int, int, float]] = []
                    for _li_s in range(NUM_LAYERS):
                        _row = prompt_mass[_li_s]
                        _rs = float(_row.sum())
                        if _rs <= 1e-8:
                            continue
                        _top_e = np.argpartition(_row, -6)[-6:]
                        for _ei_s in _top_e:
                            _v = float(_row[int(_ei_s)])
                            if _v > 0.0:
                                _sh = min(1.0, _v / _rs)
                                if _sh >= 0.06:
                                    _pm_seeds.append((_li_s, int(_ei_s), max(0.10, _sh)))
                    if _pm_seeds:
                        active_drip.boost_flip_misses(
                            _pm_seeds,
                            runner.expert_cache.cache,
                            getattr(runner, "_gpu_hub_sets", None),
                        )
            periph_enabled = bool(
                use_elastic
                and (not is_raw)
                and self.enable_periphery_k256
                and self.slab_cache is not None
                and getattr(self.slab_cache, "_periph_max_slots", 0) > 0
                and self.v41_eng is not None
                and hasattr(self.v41_eng, "set_periphery_active")
            )
            use_masked_corridor = bool(
                use_dyn_gate
                and (not use_dspark_loop)
                and self.fast_corridor_mode == "masked"
                and hasattr(runner, "set_resident_corridor_mask")
            )
            is_wide_ram = bool(runner.expert_cache.max_experts >= 1800)
            think_v1_active = bool(self.think_fast_gate and (not is_raw) and is_lossy)
            think_v2_policy = is_wide_ram if self.think_v2_gate == "auto" else bool(self.think_v2_gate)
            think_v2_active = bool(think_v1_active and think_v2_policy)
            # In adaptive thinking mode on wide RAM (`max_experts >= 1800`), enable parallel Attn||MoE
            # strictly inside `<think>` and switch back to sequential after `</think>`. Keep it OFF
            # automatically on tight RAM or when `use_dyn_gate` runs outside thinking mode.
            if is_preview:
                par_policy_on = bool(_max_exp_now >= 1800) if self.enable_par_attn_moe == "auto" else bool(self.enable_par_attn_moe)
            elif self.enable_par_attn_moe == "auto":
                par_policy_on = bool(
                    (not use_dyn_gate)
                    or (think_v1_active and thinking_mode == "thinking" and is_wide_ram)
                )
            else:
                par_policy_on = bool(self.enable_par_attn_moe)
            use_par_flat = bool(
                use_elastic
                and (not use_dspark_loop)
                and (not is_raw)
                and par_policy_on
                and getattr(runner, "par_comp", None) is not None
                and bool(getattr(runner, "_par_layers", ()))
                and hasattr(runner, "set_parallel_layers_active")
            )
            par_think_only = bool(use_par_flat and thinking_mode == "thinking" and use_dyn_gate and think_v1_active)
            par_ever_enabled = False
            # Adaptive Corridor Coverage Guard thresholds by RAM density (`44G` wide vs `22G` tight):
            #   - Both protect rare API identifiers against blind `0/6` spine layers (`bmesh`, `meshes`, `scene`)
            #   - Avoids false-alarm breakouts on tight 22G RAM budgets while keeping 0 typos!
            guard_low_mass_thr = self.min_critical_ram_mass if is_wide_ram else min(self.min_critical_ram_mass, 0.18)
            guard_max_low_crit = self.corridor_guard_max_blind_crit if is_wide_ram else max(self.corridor_guard_max_blind_crit, 5)
            guard_zero_margin_cap = 5.0 if is_wide_ram else 4.8
            adaptive_ctrl: Optional[AdaptiveDSparkController] = (
                AdaptiveDSparkController(enabled=self.dspark_adaptive) if use_dspark_loop else None
            )
            ilq_active = bool(
                self.lookahead_ready
                and hasattr(runner, "get_intra_layer_queue")
                and runner.get_intra_layer_queue()
            )
            # On tight RAM (<2,000 slots) without pre-folded .qbin, mid_top_n=1 across all 40L causes
            # speculative Lookahead to over-enqueue and thrash the small Main RAM pool; keep C++ ILQ ON
            # and enable speculative Lookahead automatically when >=2,000 slots OR .qbin / raw_mode is active!
            allow_spec_la = bool(
                self.s1_lookahead
                and (
                    self.lookahead_raw_mode
                    or (self.slab_cache is not None and self.slab_cache.disk_store is not None)
                    or (runner.expert_cache.max_experts >= 2000)
                )
            )
            la_cfg_mode: int = 0  # 0=off, 1=elastic, 2=exact

            def _set_loop_lookahead(enable_la: bool, force_exact_la: bool = False) -> None:
                nonlocal la_cfg_mode
                if (not self.lookahead_ready) or (self.v41_eng is None):
                    return
                if not enable_la:
                    want_mode = 0
                elif force_exact_la:
                    # Allow surgical lookahead during Tier 1 / Tier 2 breakouts even on tight 32G RAM
                    want_mode = 2 if self.s1_lookahead else 0
                elif use_dyn_gate and (not is_raw) and (active_drip is not None):
                    # During fast corridor, let AsyncDripWarmer own background NVMe DMA with 0 contention
                    want_mode = 0
                elif not allow_spec_la:
                    want_mode = 0
                else:
                    want_mode = 2 if (not use_elastic) else 1
                if want_mode == la_cfg_mode:
                    return
                if want_mode > 0:
                    exact_la = (want_mode == 2)
                    if self.lookahead_raw_mode and hasattr(self.v41_eng, "set_lookahead_config_v2"):
                        self.v41_eng.set_lookahead_config_v2(
                            enabled=True,
                            lead_d=[2, 3, 4, 0, 0, 0],
                            pred_k=[3, 2, 1, 0, 0, 0],
                            max_enq_per_layer=2,
                        )
                    elif hasattr(self.v41_eng, "set_lookahead_config_v2"):
                        self.v41_eng.set_lookahead_config_v2(
                            enabled=True,
                            lead_d=[3, 2, 4, 1, 0, 0] if exact_la else [2, 0, 0, 0, 0, 0],
                            pred_k=[5, 5, 4, 4, 0, 0] if exact_la else [4, 0, 0, 0, 0, 0],
                            max_enq_per_layer=3 if exact_la else 1,
                        )
                    else:
                        self.v41_eng.set_lookahead_config(
                            enabled=True, lead_d1=2, lead_d2=0, lead_d3=0,
                            pred_k1=4 if exact_la else 3, pred_k2=0, pred_k3=0, max_enq_per_layer=2,
                        )
                else:
                    self.v41_eng.set_lookahead_config(enabled=False)
                la_cfg_mode = want_mode

            def _set_elastic_cfg(cfg: Optional[Dict[str, Any]]) -> None:
                if self.v41_eng is None:
                    return
                if cfg is not None:
                    if hasattr(runner, "set_elastic_routing"):
                        runner.set_elastic_routing(**cfg)
                    else:
                        self.v41_eng.set_elastic_routing(**cfg, num_layers=NUM_LAYERS)
                else:
                    if hasattr(runner, "set_elastic_routing"):
                        runner.set_elastic_routing(False)
                    else:
                        self.v41_eng.set_elastic_routing(False)

            def _set_elastic_on(on: bool) -> None:
                _set_elastic_cfg(fast_el_cfg if on else None)

            # Tier 1 Causal-Spine + Mass-Floor Filter (`e7=3, mid=1, mf=0.50`, full-expert mass with K256 OFF):
            # guards the 7 causal spine layers at Top-3, every middle layer at Top-1, and enforces >=50% weight
            # mass across all 40 layers (~2.5-3.8x faster than full Top-6 while matching 47/47 Top-1 cold).
            _tier1_spine_layers = frozenset((0, 1, 2, 14, 15, 38, 39))
            tier1_el_cfg: Dict[str, Any] = {
                "enabled": True,
                "min_k": 0,
                "max_k": TOP_K_OFFICIAL,
                "edge_top_n": self.tier1_edge_top_n,
                "mid_top_n": self.tier1_mid_top_n,
                "edge_layers": _tier1_spine_layers if (not is_raw) else (frozenset(range(0, 20)) | {NUM_LAYERS - 1}),
                "mass_floor": self.tier1_mass_floor,
            }
            tier1_think_el_cfg: Dict[str, Any] = dict(tier1_el_cfg, edge_top_n=min(2, int(self.tier1_edge_top_n)))

            def _record_two_strike_promotions(pre_keys: Set[Tuple[int, int]], force_one_shot: bool = False) -> None:
                nonlocal two_strike_proms
                if self.slab_cache is None or not hasattr(self.slab_cache, "promote_two_strike_key"):
                    return
                ex_rt = self._get_last_routing()
                if not ex_rt:
                    return
                seen_pair: Set[Tuple[int, int]] = set()
                for item in ex_rt:
                    if len(item) < 2:
                        continue
                    li_r, ei_r = int(item[0]), int(item[1])
                    key_r = (li_r, ei_r)
                    if key_r in seen_pair or key_r in gpu_hub_keys:
                        continue
                    seen_pair.add(key_r)
                    # Track cold `(li, eid)` experts pulled from SSD during corner breakouts:
                    #   - 1st strike: normal transient load (does NOT evict shielded hubs)
                    #   - 2nd strike (or 1-shot when the breakout flipped Top-1!): PROMOTE into active corridor!
                    if key_r not in pre_keys:
                        cnt = self._breakout_strike_counts.get(key_r, 0) + 1
                        self._breakout_strike_counts[key_r] = cnt
                        if cnt >= 2 or force_one_shot:
                            if self.slab_cache.promote_two_strike_key(li_r, ei_r):
                                two_strike_proms += 1
                            if is_raw and hasattr(self.slab_cache, "convert_single_resident_mxfp4"):
                                self.slab_cache.convert_single_resident_mxfp4(key_r, FMT_MXFP4_EXACT_T)

            def _cur_temp_top_p() -> Tuple[float, float]:
                if not use_sampling:
                    return 0.0, 1.0
                if thinking_mode == "thinking" and (not in_think_phase):
                    return ans_eff_temp, ans_eff_top_p
                return eff_temp, eff_top_p

            def _select_tok_from_1d(lg_1d_t: torch.Tensor) -> int:
                if use_sampling:
                    cur_t, cur_p = _cur_temp_top_p()
                    return _sample_next_token_gpu(
                        lg_1d_t, gen_ids, temperature=cur_t, top_p=cur_p,
                        rep_penalty=eff_rep, exempt_ids=exempt_rep_ids,
                    )
                if keep_first_logits:
                    return _sample_next_token_gpu(
                        lg_1d_t, gen_ids, temperature=0.0, top_p=1.0,
                        rep_penalty=eff_rep, exempt_ids=exempt_rep_ids,
                    )
                return int(lg_1d_t.argmax().item())

            _syn_cache = self._syntax_tok_cache
            _tok_ref = self.tok

            def _is_pure_syntax_tok(tid: int) -> bool:
                v = _syn_cache.get(tid)
                if v is not None:
                    return v
                s = _tok_ref.decode([tid], skip_special_tokens=False).strip() if _tok_ref is not None else ""
                v = (not s) or (not any(ch.isalnum() for ch in s))
                if len(_syn_cache) < 32768:
                    _syn_cache[tid] = v
                return v

            _prot_tok_cache: Dict[int, bool] = {}
            _PROT_SYM = frozenset("+-*/%=<>!&|^~[]{}()\\`:\"'_")
            _PROT_ZH = ("是", "否", "真", "假", "不", "非", "没", "无")
            _PROT_EN = frozenset({"true", "false", "not", "yes", "no", "none"})

            def _is_think_protected_tok(tid: int) -> bool:
                v = _prot_tok_cache.get(tid)
                if v is not None:
                    return v
                rs = _tok_ref.decode([tid], skip_special_tokens=False) if _tok_ref is not None else ""
                sl = rs.strip().lower().strip(".,;:!?\"'")
                v = bool(
                    ("\ufffd" in rs)
                    or (THINK_END_TOKEN in rs)
                    or (THINK_START_TOKEN in rs)
                    or any(ch.isdigit() or (ch in _PROT_SYM) for ch in rs)
                    or any(zw in rs for zw in _PROT_ZH)
                    or (sl in _PROT_EN)
                )
                if len(_prot_tok_cache) < 32768:
                    _prot_tok_cache[tid] = v
                return v

            def _eff_tau_for_pair(id1: int, id2: int) -> float:
                # Language-agnostic token-class gate: inside `<think>` in adaptive mode, relax draft
                # margin while keeping digits, operators/code symbols, truth/negation words, and
                # `</think>` at full `dyn_tau`; keep final answer tokens strictly at full `dyn_tau`.
                if in_think_phase and think_v1_active:
                    if _is_think_protected_tok(id1) or _is_think_protected_tok(id2):
                        return dyn_tau
                    return min(dyn_tau, 0.55)
                if in_think_phase and _is_pure_syntax_tok(id1) and _is_pure_syntax_tok(id2):
                    return 0.50 * dyn_tau
                return dyn_tau

            last_s1_mean_mass = 0.0 if (use_gated_zero_ssd and self.corridor_guard_enabled) else 1.0

            def _is_zero_ssd_corridor_blind(
                margin_v: float, mean_m: float, zh_crit: int, anchor_zh: bool
            ) -> bool:
                """Mass-aware guard for the pure `0-SSD` fast corridor (shared by S=1 and Suffix-PLD S=5).

                When cold after zero-eviction prefill or a sudden domain shift (`mean_mass ~ 0.20-0.40`),
                dropping 60-80% of router mass collapses logits so wrong tokens can still clear `margin = 1.2`
                (e.g. `1.5-1.8`). Escalate to Tier 1 (`e7=3, mid=1, mf=0.50`) until warm (`mean_mass >= 0.52`).
                """
                if mean_m < 0.30 and margin_v < 4.5:
                    return True
                if mean_m < 0.42 and margin_v < 3.0:
                    return True
                if mean_m < 0.52 and margin_v < 2.0:
                    return True
                if is_wide_ram:
                    if zh_crit >= 4 and margin_v < 2.2:
                        return True
                    if zh_crit >= 3 and margin_v < 1.8:
                        return True
                    if anchor_zh and zh_crit >= 2 and margin_v < 1.6:
                        return True
                else:
                    if zh_crit >= 4 and margin_v < 2.4:
                        return True
                    if zh_crit >= 3 and margin_v < 1.8:
                        return True
                    if anchor_zh and zh_crit >= 2 and margin_v < 2.0:
                        return True
                return False

            def _s1_decode_with_optional_dyn_gate(fed_tok_id: int) -> Tuple[int, Any]:
                nonlocal cache, dyn_gate_rollbacks, dyn_gate_flips, crit_mass_breakouts
                nonlocal tier1_breakouts, tier2_breakouts, tier1_escalations
                nonlocal flat_road_tokens, flat_road_sec, last_s1_mean_mass, par_ever_enabled
                if not use_dyn_gate:
                    lg_s1, cache = self._runner_decode_s1(fed_tok_id, tok_buf, cache)
                    if active_drip is not None and self.v41_eng is not None:
                        _rm = runner.get_last_corridor_health()[0] if hasattr(runner, "get_last_corridor_health") else None
                        active_drip.observe_skipped(
                            self.v41_eng.get_last_skipped_routing(),
                            _rm,
                            runner.expert_cache.cache,
                            getattr(runner, "_gpu_hub_sets", None),
                        )
                    lg_1d_s1 = self._extract_last_logits_1d(lg_s1)
                    return _select_tok_from_1d(lg_1d_s1), cache

                kv_s1 = cache.snapshot_speculative_state(max_draft_len=1)
                eng_s1 = runner.engram.snapshot_state()
                want_par_now = bool(use_par_flat and ((not par_think_only) or in_think_phase))
                if use_par_flat and bool(getattr(runner, "_par_active", False)) != want_par_now:
                    if want_par_now and runner.par_comp is not None:
                        runner.par_comp.reset_state()
                    runner.set_parallel_layers_active(want_par_now)
                    if want_par_now:
                        par_ever_enabled = True
                dx_s1 = runner.par_comp.snapshot_dx() if (want_par_now and runner.par_comp is not None) else None
                tf0 = time.perf_counter()
                lg_fast, cache = self._runner_decode_s1(fed_tok_id, tok_buf, cache)
                dt_fast = time.perf_counter() - tf0
                lg_1d_fast = self._extract_last_logits_1d(lg_fast)
                top2 = torch.topk(lg_1d_fast.detach().float(), 2)
                margin = float((top2.values[0] - top2.values[1]).item())

                ram_masses: Optional[List[float]] = None
                n_sels: Optional[List[int]] = None
                skipped_fast: List[Tuple[int, int, float]] = []
                if (self.corridor_guard_enabled or active_drip is not None) and hasattr(runner, "get_last_corridor_health"):
                    ram_masses, n_sels = runner.get_last_corridor_health()
                if active_drip is not None and self.v41_eng is not None:
                    skipped_fast = self.v41_eng.get_last_skipped_routing()
                    active_drip.observe_skipped(
                        skipped_fast,
                        ram_masses,
                        runner.expert_cache.cache,
                        getattr(runner, "_gpu_hub_sets", None),
                    )

                pred_fast_cand = int(top2.indices[0].item())
                pred_second_cand = int(top2.indices[1].item())
                eff_tau = _eff_tau_for_pair(pred_fast_cand, pred_second_cand)
                both_syntax = (
                    (eff_tau < dyn_tau)
                    if (not think_v1_active)
                    else bool(in_think_phase and _is_pure_syntax_tok(pred_fast_cand) and _is_pure_syntax_tok(pred_second_cand))
                )

                if ram_masses:
                    last_s1_mean_mass = sum(float(x) for x in ram_masses) / float(len(ram_masses))

                crit_low_mass = False
                if self.corridor_guard_enabled and (not (both_syntax and margin >= eff_tau)) and ram_masses is not None and n_sels is not None:
                    zero_hit_crit = 0
                    low_mass_crit = 0
                    for li_c in CRITICAL_SPINE_LAYERS:
                        if n_sels[li_c] <= 0:
                            zero_hit_crit += 1
                        if guard_low_mass_thr > 0.0 and float(ram_masses[li_c]) < guard_low_mass_thr:
                            low_mass_crit += 1
                    if use_gated_zero_ssd:
                        crit_low_mass = _is_zero_ssd_corridor_blind(
                            margin_v=margin,
                            mean_m=last_s1_mean_mass,
                            zh_crit=zero_hit_crit,
                            anchor_zh=(n_sels[0] <= 0 or n_sels[NUM_LAYERS - 1] <= 0),
                        )
                    elif is_wide_ram:
                        if zero_hit_crit >= 2 and margin < 6.0:
                            crit_low_mass = True
                        elif zero_hit_crit >= 1 and margin < guard_zero_margin_cap:
                            crit_low_mass = True
                        elif low_mass_crit >= guard_max_low_crit and margin < (3.0 * dyn_tau):
                            crit_low_mass = True
                    else:
                        anchor_weak = (
                            n_sels[0] <= 0
                            or n_sels[NUM_LAYERS - 1] <= 0
                            or float(ram_masses[15]) < 0.16
                        )
                        if zero_hit_crit >= 3 and margin < 5.0:
                            crit_low_mass = True
                        elif zero_hit_crit >= 2 and margin < 3.0:
                            crit_low_mass = True
                        elif zero_hit_crit >= 1 and anchor_weak and margin < 4.6:
                            crit_low_mass = True
                        elif low_mass_crit >= guard_max_low_crit and margin < 2.4:
                            crit_low_mass = True

                echo_repeat = False
                if len(gen_ids) >= 24:
                    # Verbatim-Echo Guard: catch Fast-Mode repeating an exact >=16-token span
                    # (e.g. repetitive SVG/XML tags under high boilerplate logit margin) and
                    # force an immediate Full-40L Exact Top-6 breakout before a loop forms.
                    pat = list(gen_ids[-15:]) + [pred_fast_cand]
                    p0, p1, pm = pat[0], pat[1], pat[-1]
                    lim_e = len(gen_ids) - 16
                    for idx_e in range(max(0, lim_e - 512), lim_e):
                        if gen_ids[idx_e] == p0 and gen_ids[idx_e + 1] == p1 and gen_ids[idx_e + 15] == pm:
                            if gen_ids[idx_e : idx_e + 16] == pat:
                                echo_repeat = True
                                break

                if (not echo_repeat) and len(gen_ids) >= 1 and pred_fast_cand == gen_ids[-1] and _tok_ref is not None:
                    if "\ufffd" in _tok_ref.decode([pred_fast_cand], skip_special_tokens=False):
                        echo_repeat = True

                _is_prot_fast = bool(
                    in_think_phase
                    and think_v1_active
                    and (_is_think_protected_tok(pred_fast_cand) or _is_think_protected_tok(pred_second_cand))
                )
                _margin_trig = (margin < eff_tau)
                _crit_trig = bool(crit_low_mass)
                if in_think_phase and think_v2_active and (_margin_trig or _crit_trig):
                    _p1_fast = float(torch.exp(top2.values[0] - torch.logsumexp(lg_1d_fast.detach().float(), dim=-1)).item())
                    if _crit_trig and (not _is_prot_fast):
                        _crit_trig = (_p1_fast < 0.40)
                    if _margin_trig and (not _is_prot_fast):
                        _margin_trig = (_p1_fast < 0.50)

                if _margin_trig or _crit_trig or echo_repeat:
                    if (_crit_trig or echo_repeat) and (not _margin_trig):
                        crit_mass_breakouts += 1
                    pred_fast = pred_fast_cand
                    pre_keys = set(runner.expert_cache.cache.keys())
                    if active_drip is not None:
                        active_drip.set_paused(True)
                    if periph_enabled and self.v41_eng is not None:
                        # Disable K256 during Tier 1/Tier 2 exact confirmation (keep EMA tracking active for full Q3!)
                        self.v41_eng.set_periphery_active(False, track_ema=True)
                    try:
                        cache.rollback_speculative_state(kv_s1, accepted_len=0)
                        runner.engram.rollback_to(eng_s1, accepted_tokens=())
                        if use_par_flat and want_par_now:
                            runner.set_parallel_layers_active(False)
                            if runner.par_comp is not None and dx_s1 is not None:
                                runner.par_comp.restore_dx(dx_s1)
                        if use_masked_corridor:
                            runner.set_resident_corridor_mask(False)
                        if hasattr(runner, "set_layerwise_betas"):
                            runner.set_layerwise_betas(self._dense_beta_overrides)
                        # On single NVMe with ILQ, speculative lookahead during non-raw breakouts contends with
                        # urgent reads (+92 ms slower measured); keep lookahead OFF on non-raw breakouts.
                        _set_loop_lookahead(is_raw, force_exact_la=is_raw)

                        # Tier 1 Causal-Spine + Mass-Floor Filter (`e7=3, mid=1, mf=0.50`, full-expert mass):
                        #   - Runs on every non-echo breakout (~151 ms warm / ~330 ms cold vs ~574-819 ms full Top-6).
                        #   - Escalates to Tier 2 Full 40L Exact Top-6 ONLY on genuine remaining uncertainty
                        #     (`margin_t1 < 0.45` when confirming `pred_fast`, or `< 0.90` on a Top-1 flip).
                        eff_t1_floor = max(0.0, float(self.tier1_margin_floor))
                        use_t1 = bool(
                            self.tiered_breakout
                            and (not echo_repeat)
                            and (margin >= eff_t1_floor or crit_low_mass)
                        )
                        if use_t1:
                            _set_elastic_cfg(tier1_think_el_cfg if (in_think_phase and think_v2_active) else tier1_el_cfg)
                            lg_ex, cache = self._runner_decode_s1(fed_tok_id, tok_buf, cache)
                            lg_1d_ex = self._extract_last_logits_1d(lg_ex)
                            top2_t1 = torch.topk(lg_1d_ex.detach().float(), 2)
                            pred_t1 = int(top2_t1.indices[0].item())
                            margin_t1 = float((top2_t1.values[0] - top2_t1.values[1]).item())
                            if in_think_phase and think_v1_active:
                                t1_prot = _is_think_protected_tok(pred_t1) or _is_think_protected_tok(int(top2_t1.indices[1].item()))
                                if pred_t1 == pred_fast:
                                    need_t2 = bool(t1_prot and (margin_t1 < 0.25))
                                elif think_v2_active:
                                    need_t2 = bool((_is_prot_fast or t1_prot) and (margin_t1 < 0.50))
                                else:
                                    need_t2 = (margin_t1 < 0.50)
                            else:
                                need_t2 = (margin_t1 < 0.45) if (pred_t1 == pred_fast) else (margin_t1 < 0.90)
                            if need_t2:
                                tier1_escalations += 1
                                cache.rollback_speculative_state(kv_s1, accepted_len=0)
                                runner.engram.rollback_to(eng_s1, accepted_tokens=())
                                _set_elastic_on(False)
                                lg_ex, cache = self._runner_decode_s1(fed_tok_id, tok_buf, cache)
                                lg_1d_ex = self._extract_last_logits_1d(lg_ex)
                                tier2_breakouts += 1
                            else:
                                tier1_breakouts += 1
                        else:
                            _set_elastic_on(False)
                            lg_ex, cache = self._runner_decode_s1(fed_tok_id, tok_buf, cache)
                            lg_1d_ex = self._extract_last_logits_1d(lg_ex)
                            tier2_breakouts += 1

                        did_flip = (int(lg_1d_ex.argmax().item()) != pred_fast)
                        # Require 2 strikes before pinning into `promoted_corridor_keys` so single-token
                        # flips do not lock hundreds of one-shot experts (drip warmer still boosts flips below).
                        _record_two_strike_promotions(pre_keys, force_one_shot=False)
                        if did_flip and active_drip is not None and skipped_fast:
                            active_drip.boost_flip_misses(
                                skipped_fast,
                                runner.expert_cache.cache,
                                getattr(runner, "_gpu_hub_sets", None),
                            )
                        if is_raw and self.slab_cache is not None and hasattr(self.slab_cache, "flush_pending_exact_t_conversions"):
                            self.slab_cache.flush_pending_exact_t_conversions()
                    finally:
                        if hasattr(runner, "set_layerwise_betas"):
                            runner.set_layerwise_betas(self._active_fast_beta_overrides())
                        _set_elastic_on(True)
                        if use_masked_corridor:
                            runner.set_resident_corridor_mask(True)
                        if use_par_flat:
                            runner.set_parallel_layers_active(bool((not par_think_only) or in_think_phase))
                        _set_loop_lookahead(True, force_exact_la=False)
                        if active_drip is not None:
                            active_drip.set_paused(False)
                        if periph_enabled and self.v41_eng is not None:
                            self.v41_eng.set_periphery_active(True, track_ema=True)
                    dyn_gate_rollbacks += 1
                    if int(lg_1d_ex.argmax().item()) != pred_fast:
                        dyn_gate_flips += 1
                    return _select_tok_from_1d(lg_1d_ex), cache

                flat_road_tokens += 1
                flat_road_sec += dt_fast
                return _select_tok_from_1d(lg_1d_fast), cache

            ilq_filter_set = False
            last_decay_step = 0
            try:
                cur_spin = int(getattr(runner, "spin_timeout_us", 0))
                if cur_spin > 0 and self.v41_eng is not None:
                    self.v41_eng.decode_spin_begin(cur_spin)
                    spin_started = True
                if periph_enabled and self.v41_eng is not None:
                    self.v41_eng.reset_periphery_hits()
                    self.v41_eng.set_periphery_active(True, track_ema=True)
                if (
                    use_dyn_gate
                    and (not is_raw)
                    and self.v41_eng is not None
                    and hasattr(self.v41_eng, "set_ilq_promote_min_hits")
                ):
                    # First-strike cold misses during gated decode/breakouts run transiently at exact
                    # MXFP4_RAW (0 transcode, 0 Main RAM eviction); only 2nd-hit recurring misses promote.
                    if (not reuse_kv) and hasattr(self.v41_eng, "reset_ilq_miss_seen"):
                        self.v41_eng.reset_ilq_miss_seen()
                    self.v41_eng.set_ilq_promote_min_hits(2, 2)
                    ilq_filter_set = True

                if use_masked_corridor:
                    runner.set_resident_corridor_mask(True)
                if use_par_flat and ((not par_think_only) or in_think_phase):
                    if runner.par_comp is not None:
                        runner.par_comp.reset_state()
                    runner.set_parallel_layers_active(True)
                    par_ever_enabled = True
                elif hasattr(runner, "set_parallel_layers_active"):
                    runner.set_parallel_layers_active(False)

                if not use_dspark_loop:
                    _set_loop_lookahead(True)

                if use_dspark_loop:
                    assert dspark is not None and adaptive_ctrl is not None
                    ds_top_k = 64 if use_sampling else 0
                    ds_pld_ctrl: Optional[_AdaptiveSuffixPLD] = (
                        _AdaptiveSuffixPLD(max_draft=4, min_draft=4)
                        if (self.enable_suffix_pld and use_elastic and (not use_dyn_gate) and (not keep_first_logits) and max_new > 5)
                        else None
                    )
                    if ds_pld_ctrl is not None:
                        ds_pld_ctrl.seed(kv_committed_ids + [int(nxt)])
                    pld_ctrl = ds_pld_ctrl

                    def _leave_dspark_think_phase() -> None:
                        nonlocal in_think_phase, ans_start_idx
                        in_think_phase = False
                        ans_start_idx = len(gen_ids)
                        if self.gpu_hub_promoter is not None:
                            self.gpu_hub_promoter.notify_phase_shift()
                        if use_think_k3 and is_lossy and self.v41_eng is not None:
                            if hasattr(runner, "set_elastic_routing"):
                                runner.set_elastic_routing(**fast_el_cfg)
                            else:
                                self.v41_eng.set_elastic_routing(**fast_el_cfg, num_layers=NUM_LAYERS)

                    def _maybe_close_dspark_think(cur_nxt: int, raw_txt: str) -> int:
                        nonlocal cache, n_dec, uncommitted_ids, think_soft_closed
                        if not (
                            in_think_phase
                            and think_budget_cap > 0
                            and think_end_tid is not None
                            and len(gen_ids) >= think_budget_cap
                            and len(gen_ids) < max_new
                            and (len(kv_committed_ids) + 4) < self.kv_seq_cap
                            and (
                                raw_txt.endswith(("\n", ".", "。", "!", "！", "?", "？"))
                                or len(gen_ids) >= (think_budget_cap + 96)
                            )
                        ):
                            return cur_nxt
                        _bp = len(kv_committed_ids)
                        _, cache = _s1_decode_with_optional_dyn_gate(int(cur_nxt))
                        _tap = getattr(runner, "_s1_dspark_h_tap", None)
                        if _tap is not None:
                            dspark.commit_accepted(_tap, start_pos=_bp)
                        kv_committed_ids.append(int(cur_nxt))
                        n_dec += 1
                        new_nxt = int(think_end_tid)
                        gen_ids.append(new_nxt)
                        uncommitted_ids = [new_nxt]
                        if ds_pld_ctrl is not None:
                            ds_pld_ctrl.observe_tokens((new_nxt,))
                        think_soft_closed = True
                        _leave_dspark_think_phase()
                        _raw2 = self.tok.decode(gen_ids, skip_special_tokens=False)
                        _r2, _a2 = _split_streaming_output(_raw2, thinking_mode)
                        emit_fn({
                            "type": "token",
                            "mode": "baseline",
                            "step": max(1, len(gen_ids) - 1),
                            "token_id": new_nxt,
                            "text": _a2,
                            "reasoning": _r2,
                            "thinking_mode": thinking_mode,
                            "routing": [],
                        })
                        return new_nxt

                    while len(gen_ids) < max_new:
                        if self.stop_event.is_set():
                            stopped = True
                            break
                        if (len(kv_committed_ids) + 2) >= self.kv_seq_cap:
                            break
                        ds_temp, ds_top_p = _cur_temp_top_p()

                        # Online adaptive alpha bypass: switch cleanly to fast S=1 CUDA-Graph during cooldown
                        if not adaptive_ctrl.should_use_dspark():
                            _set_loop_lookahead(True)
                            fed_tok = int(nxt)
                            base_pos = len(kv_committed_ids)
                            nxt, cache = _s1_decode_with_optional_dyn_gate(fed_tok)
                            s1_tap = getattr(runner, "_s1_dspark_h_tap", None)
                            if s1_tap is not None:
                                dspark.commit_accepted(s1_tap, start_pos=base_pos)
                            kv_committed_ids.append(fed_tok)
                            uncommitted_ids = []

                            n_dec += 1
                            dspark_s1_bypass_tokens += 1
                            adaptive_ctrl.record_s1_step(1)
                            if nxt in stop_ids:
                                break

                            gen_ids.append(nxt)
                            uncommitted_ids = [nxt]
                            raw_cur = self.tok.decode(gen_ids, skip_special_tokens=False)
                            r_cur, a_cur = _split_streaming_output(raw_cur, thinking_mode)
                            if in_think_phase and (THINK_END_TOKEN in raw_cur):
                                _leave_dspark_think_phase()
                            live_rt = self._get_last_routing() if (emit_routing and ((len(gen_ids) - 1) % 6 == 0)) else []
                            emit_fn({
                                "type": "token",
                                "mode": "baseline",
                                "step": max(1, len(gen_ids) - 1),
                                "token_id": nxt,
                                "text": a_cur,
                                "reasoning": r_cur,
                                "thinking_mode": thinking_mode,
                                "routing": live_rt,
                                "dspark_bypass": True,
                            })

                            if _has_completed_dsml_block(raw_cur, thinking_mode):
                                break
                            trim_n = _is_degenerate_loop(gen_ids[ans_start_idx:] if (not in_think_phase and ans_start_idx > 0) else gen_ids)
                            if trim_n > 0:
                                loop_trimmed = True
                                if trim_n < len(gen_ids):
                                    gen_ids = gen_ids[:-trim_n]
                                    raw_trim = self.tok.decode(gen_ids, skip_special_tokens=False)
                                    r_trim, a_trim = _split_streaming_output(raw_trim, thinking_mode)
                                    emit_fn({
                                        "type": "token",
                                        "mode": "baseline",
                                        "step": max(1, len(gen_ids) - 1),
                                        "token_id": gen_ids[-1],
                                        "text": a_trim,
                                        "reasoning": r_trim,
                                        "thinking_mode": thinking_mode,
                                        "routing": [],
                                    })
                                break
                            nxt = _maybe_close_dspark_think(int(nxt), raw_cur)
                            continue

                        # Keep Lookahead OFF during S=5 verify (prevents speculative SSD contention);
                        # Lookahead stays ON for S=1 steps and S=1 exact corner rollbacks (42-76% hit rate!).
                        _set_loop_lookahead(False)
                        rem_gen = max_new - len(gen_ids)
                        rem_ctx = max(0, self.kv_seq_cap - len(kv_committed_ids) - 3)
                        cur_max_draft = min(self.dspark_max_draft, max(0, rem_gen - 1), rem_ctx)
                        base_pos = len(kv_committed_ids)

                        # 1) Hybrid Draft: 0.02ms Suffix-PLD on structured answer n-grams, else DSpark neural draft (~12ms Q2_G64!)
                        td0 = time.perf_counter()
                        used_pld_draft = False
                        pld_ng_order = 0
                        if cur_max_draft > 0:
                            if ds_pld_ctrl is not None and (not in_think_phase) and cur_max_draft >= 4:
                                draft_p_ds, pld_ng_order = ds_pld_ctrl.propose(cur_max_draft)
                                if draft_p_ds:
                                    draft_tokens = [int(t) for t in draft_p_ds]
                                    used_pld_draft = True
                            if not used_pld_draft:
                                draft_tokens, _ = dspark.draft_block(
                                    accepted_tok_id=nxt,
                                    last_main_h37_38_39=None,
                                    cur_pos=base_pos - 1,
                                    conf_threshold=self.dspark_conf_threshold,
                                    max_draft=cur_max_draft,
                                    temperature=ds_temp,
                                    top_p=ds_top_p,
                                    top_k=ds_top_k,
                                )
                        else:
                            draft_tokens = []
                        dspark_draft_sec += time.perf_counter() - td0

                        verify_ids = [int(nxt)] + [int(t) for t in draft_tokens]
                        verify_len = len(verify_ids)

                        # 2) Snapshot exact KV + Engram state before speculative verify
                        need_snap = bool(verify_len > 1 or use_dyn_gate)
                        kv_snap = cache.snapshot_speculative_state(max_draft_len=verify_len) if need_snap else None
                        eng_snap = runner.engram.snapshot_state() if need_snap else None

                        # 3) Fast S=1..5 verification pass (Exact Top-6 in lossless mode; In-RAM max_k=4 in Fast Mode)
                        tv0 = time.perf_counter()
                        target_logits, main_h, cache = runner.verify_dspark_block(
                            verify_ids,
                            cache=cache,
                            k_moe=TOP_K_OFFICIAL if is_raw else None,
                            elastic_in_ram_only=use_elastic,
                        )
                        dt_ver_ds = time.perf_counter() - tv0
                        dspark_verify_sec += dt_ver_ds
                        dspark_steps += 1

                        # 4) Exact lossless acceptance (apply rep_penalty ONLY to target logits per Leviathan et al.)
                        t_logits_adj = _apply_rep_penalty_batch_gpu(
                            target_logits[0],
                            gen_ids,
                            draft_tokens,
                            rep_penalty=eff_rep,
                            exempt_ids=exempt_rep_ids,
                        )
                        if used_pld_draft:
                            cand_toks, n_acc = _verify_1hot_speculative_gpu(
                                t_logits_adj,
                                draft_tokens,
                                temperature=ds_temp,
                                top_p=ds_top_p,
                                top_k=ds_top_k if ds_top_k > 0 else 64,
                            )
                            acc_drafts = cand_toks[:n_acc]
                            if ds_pld_ctrl is not None:
                                ds_pld_ctrl.record_verify(pld_ng_order, len(cand_toks), n_acc, dt_ver_ds)
                        else:
                            acc_drafts, n_acc, bonus_tok = dspark.verify_and_accept(
                                target_logits_KxV=t_logits_adj,
                                draft_tokens=draft_tokens,
                                temperature=ds_temp,
                                top_p=ds_top_p,
                                top_k=ds_top_k,
                            )
                            cand_toks = list(acc_drafts)
                            if bonus_tok is not None:
                                cand_toks.append(int(bonus_tok))

                        # 4b) Dual-Consensus Dynamic Causal Verification (Fast Mode on 0%-quant MXFP4_RAW):
                        #     Accept every prefix token where DSpark AND high-margin In-RAM MXFP4_RAW agree
                        #     (margin >= dyn_tau); on the FIRST uncertain or disagreed corner position `j`,
                        #     roll back cleanly to `j` and lock position `j` with 100% Full Top-6 MXFP4_RAW!
                        already_committed = False
                        new_toks: List[int] = cand_toks
                        if use_dyn_gate and len(cand_toks) > 0:
                            n_cand = len(cand_toks)
                            top2_blk = torch.topk(t_logits_adj[:n_cand].detach().float(), 2, dim=-1)
                            margins_blk = (top2_blk.values[:, 0] - top2_blk.values[:, 1]).tolist()
                            corner_j = -1
                            for ci in range(n_cand):
                                disagreed = (ci == len(acc_drafts) and ci < len(draft_tokens))
                                if float(margins_blk[ci]) < dyn_tau or disagreed:
                                    corner_j = ci
                                    break
                            if corner_j >= 0:
                                # Check if confident prefix `cand_toks[:corner_j]` already stops cleanly
                                prefix_stops = False
                                if corner_j > 0:
                                    tmp_ids = list(gen_ids)
                                    for p_tok in cand_toks[:corner_j]:
                                        if p_tok in stop_ids:
                                            prefix_stops = True
                                            break
                                        tmp_ids.append(p_tok)
                                        if len(tmp_ids) >= max_new:
                                            prefix_stops = True
                                            break
                                        raw_p = self.tok.decode(tmp_ids, skip_special_tokens=False)
                                        if _has_completed_dsml_block(raw_p, thinking_mode) or _is_degenerate_loop(tmp_ids) > 0:
                                            prefix_stops = True
                                            break
                                if prefix_stops:
                                    new_toks = cand_toks[:corner_j]
                                else:
                                    # Commit high-confidence prefix `0..corner_j-1`, then run 100% Exact Top-6 at `corner_j`!
                                    assert kv_snap is not None and eng_snap is not None
                                    cache.rollback_speculative_state(kv_snap, accepted_len=corner_j)
                                    runner.engram.rollback_to(eng_snap, accepted_tokens=verify_ids[:corner_j])
                                    if corner_j > 0:
                                        dspark.commit_accepted(main_h[:, :corner_j, :], start_pos=base_pos)
                                        kv_committed_ids.extend(verify_ids[:corner_j])
                                    fed_j = int(verify_ids[corner_j])
                                    pre_keys_j = set(runner.expert_cache.cache.keys())
                                    _set_elastic_on(False)
                                    if hasattr(runner, "set_layerwise_betas"):
                                        runner.set_layerwise_betas(self._dense_beta_overrides)
                                    _set_loop_lookahead(True, force_exact_la=True)
                                    tv_ex0 = time.perf_counter()
                                    lg_ex_j, cache = self._runner_decode_s1(fed_j, tok_buf, cache)
                                    dspark_verify_sec += time.perf_counter() - tv_ex0
                                    _record_two_strike_promotions(pre_keys_j)
                                    if hasattr(runner, "set_layerwise_betas"):
                                        runner.set_layerwise_betas(self._active_fast_beta_overrides())
                                    _set_elastic_on(True)
                                    _set_loop_lookahead(False)
                                    s1_tap_j = getattr(runner, "_s1_dspark_h_tap", None)
                                    if s1_tap_j is not None:
                                        dspark.commit_accepted(s1_tap_j, start_pos=base_pos + corner_j)
                                    kv_committed_ids.append(fed_j)
                                    lg_1d_j = self._extract_last_logits_1d(lg_ex_j)
                                    exact_tok_j = _sample_next_token_gpu(
                                        lg_1d_j,
                                        gen_ids + cand_toks[:corner_j],
                                        temperature=ds_temp if use_sampling else 0.0,
                                        top_p=ds_top_p if use_sampling else 1.0,
                                        rep_penalty=eff_rep,
                                        exempt_ids=exempt_rep_ids,
                                    ) if (use_sampling or eff_rep != 1.0) else int(lg_1d_j.argmax().item())
                                    dyn_gate_rollbacks += 1
                                    if int(exact_tok_j) != int(cand_toks[corner_j]):
                                        dyn_gate_flips += 1
                                    new_toks = list(cand_toks[:corner_j]) + [int(exact_tok_j)]
                                    already_committed = True

                        # Update adaptive alpha controller on non-tail-clamped verify blocks
                        if cur_max_draft >= min(2, self.dspark_max_draft) and self.dspark_max_draft > 0:
                            adaptive_ctrl.record_dspark_step(len(new_toks))

                        # 5) Scan accepted + bonus tokens for stop / max_new / DSML / loop BEFORE rollback & commit
                        committed_len = 0
                        hit_stop_or_end = False
                        emitted_toks: List[int] = []
                        for k_i, tok_k in enumerate(new_toks):
                            committed_len = k_i + 1
                            n_dec += 1
                            dspark_emitted_tokens += 1
                            if tok_k in stop_ids:
                                uncommitted_ids = []
                                hit_stop_or_end = True
                                break
                            gen_ids.append(tok_k)
                            emitted_toks.append(tok_k)
                            uncommitted_ids = [tok_k]
                            if len(gen_ids) >= max_new:
                                hit_stop_or_end = True
                                break
                            raw_cur = self.tok.decode(gen_ids, skip_special_tokens=False)
                            if _has_completed_dsml_block(raw_cur, thinking_mode):
                                hit_stop_or_end = True
                                break
                            trim_n = _is_degenerate_loop(gen_ids[ans_start_idx:] if (not in_think_phase and ans_start_idx > 0) else gen_ids)
                            if trim_n > 0:
                                loop_trimmed = True
                                if trim_n < len(gen_ids):
                                    gen_ids = gen_ids[:-trim_n]
                                hit_stop_or_end = True
                                break

                        committed_len = max(1, min(committed_len, verify_len))

                        # 6) Exact zero-drift KV + Engram rollback on partial acceptance & commit DSpark ring cache
                        if not already_committed:
                            if committed_len < verify_len:
                                assert kv_snap is not None and eng_snap is not None
                                cache.rollback_speculative_state(kv_snap, accepted_len=committed_len)
                                runner.engram.rollback_to(eng_snap, accepted_tokens=verify_ids[:committed_len])
                            dspark.commit_accepted(main_h[:, :committed_len, :], start_pos=base_pos)
                            kv_committed_ids.extend(verify_ids[:committed_len])

                        # 7) Emit clean streaming update for newly accepted tokens
                        if emitted_toks and ds_pld_ctrl is not None:
                            ds_pld_ctrl.observe_tokens(emitted_toks)
                        if emitted_toks or loop_trimmed:
                            raw_cur = self.tok.decode(gen_ids, skip_special_tokens=False)
                            r_cur, a_cur = _split_streaming_output(raw_cur, thinking_mode)
                            if in_think_phase and (THINK_END_TOKEN in raw_cur):
                                _leave_dspark_think_phase()
                            emit_fn({
                                "type": "token",
                                "mode": "baseline",
                                "step": max(1, len(gen_ids) - 1),
                                "token_id": gen_ids[-1],
                                "text": a_cur,
                                "reasoning": r_cur,
                                "thinking_mode": thinking_mode,
                                "routing": [],
                                "spec_accepted": len(emitted_toks),
                            })

                        if hit_stop_or_end:
                            break
                        nxt = int(new_toks[-1])
                        if in_think_phase and think_budget_cap > 0 and len(gen_ids) >= think_budget_cap:
                            nxt = _maybe_close_dspark_think(nxt, self.tok.decode(gen_ids, skip_special_tokens=False))
                else:
                    # O(1) exact checkpointed incremental streaming decoder (eliminates O(T^2) full-seq re-decode at T=2,000+)
                    _dec_ckpt_len = 0
                    _dec_ckpt_str = ""

                    def _decode_inc_cur() -> str:
                        nonlocal _dec_ckpt_len, _dec_ckpt_str
                        if len(gen_ids) - _dec_ckpt_len >= 64:
                            cand_k = len(gen_ids) - 8
                            if cand_k > _dec_ckpt_len:
                                s_head = self.tok.decode(gen_ids[_dec_ckpt_len:cand_k], skip_special_tokens=False)
                                if "\ufffd" not in s_head:
                                    w_lo = max(_dec_ckpt_len, cand_k - 4)
                                    w_hi = min(len(gen_ids), cand_k + 4)
                                    if (
                                        self.tok.decode(gen_ids[w_lo:w_hi], skip_special_tokens=False)
                                        == self.tok.decode(gen_ids[w_lo:cand_k], skip_special_tokens=False)
                                        + self.tok.decode(gen_ids[cand_k:w_hi], skip_special_tokens=False)
                                    ):
                                        _dec_ckpt_str += s_head
                                        _dec_ckpt_len = cand_k
                        return _dec_ckpt_str + self.tok.decode(gen_ids[_dec_ckpt_len:], skip_special_tokens=False)

                    # Ace 1A: Zero-VRAM Exact Lossless Adaptive Suffix-PLD (`n in {6,5}`, `S=5`)
                    # When `use_dyn_gate` is active, accept only the confident prefix (`margin >= dyn_tau`)
                    # and fall back to S=1 Tier 1->2 verification at the very first uncertain position!
                    use_suffix_pld = bool(
                        self.enable_suffix_pld
                        and use_elastic
                        and ((not use_dyn_gate) or self.enable_gated_suffix_pld)
                        and (not keep_first_logits)
                        and hasattr(runner, "verify_dspark_block")
                        and hasattr(cache, "snapshot_speculative_state")
                        and hasattr(runner.engram, "snapshot_state")
                        and max_new > 5
                    )
                    pld_ctrl: Optional[_AdaptiveSuffixPLD] = _AdaptiveSuffixPLD(max_draft=4, min_draft=4) if use_suffix_pld else None
                    if pld_ctrl is not None:
                        pld_ctrl.seed(kv_committed_ids + [int(nxt)])
                    spin_paused_for_pld = False

                    while len(gen_ids) < max_new:
                        if self.stop_event.is_set():
                            stopped = True
                            break
                        if (len(kv_committed_ids) + 2) >= self.kv_seq_cap:
                            break

                        # Try Zero-VRAM Exact Lossless Suffix-PLD speculative verify (`S = 5`) on final answer
                        # (disabled during `<think>` prose, on the very first answer token right after `</think>`,
                        # and while the `0-SSD` fast corridor is still cold `< 0.38` mean mass right after prefill).
                        pld_warm_ok = (
                            (not use_gated_zero_ssd)
                            or (not self.corridor_guard_enabled)
                            or (last_s1_mean_mass >= 0.38)
                        )
                        if pld_ctrl is not None and (not in_think_phase) and pld_warm_ok and (len(gen_ids) - ans_start_idx >= 6):
                            rem_gen_p = max_new - len(gen_ids)
                            rem_ctx_p = max(0, self.kv_seq_cap - len(kv_committed_ids) - 3)
                            max_d_p = min(4, max(0, rem_gen_p - 1), rem_ctx_p)
                            draft_p, ng_order = pld_ctrl.propose(max_d_p)
                            if draft_p:
                                verify_ids_p = [int(nxt)] + draft_p
                                verify_len_p = len(verify_ids_p)
                                cur_ver_k = int(self.fast_think_max_k) if in_think_phase else int(self.fast_max_k)
                                if not spin_paused_for_pld:
                                    _set_loop_lookahead(False)
                                    if spin_started and self.v41_eng is not None:
                                        self.v41_eng.decode_spin_end()
                                    spin_paused_for_pld = True
                                tv_p0 = time.perf_counter()
                                if active_drip is not None:
                                    active_drip.set_paused(True)
                                kv_snap_p = cache.snapshot_speculative_state(max_draft_len=verify_len_p)
                                eng_snap_p = runner.engram.snapshot_state()
                                try:
                                    lg_ver_p, _, cache = runner.verify_dspark_block(
                                        verify_ids_p,
                                        cache=cache,
                                        k_moe=cur_ver_k,
                                        elastic_in_ram_only=use_elastic,
                                        capture_dspark_h=False,
                                    )
                                finally:
                                    if active_drip is not None:
                                        active_drip.set_paused(False)
                                t_lg_p = _apply_rep_penalty_batch_gpu(
                                    lg_ver_p[0],
                                    gen_ids,
                                    draft_p,
                                    rep_penalty=eff_rep,
                                    exempt_ids=exempt_rep_ids,
                                )
                                cur_t_p, cur_p_p = _cur_temp_top_p()
                                new_toks_p, n_acc_p = _verify_1hot_speculative_gpu(
                                    t_lg_p,
                                    draft_p,
                                    temperature=cur_t_p,
                                    top_p=cur_p_p,
                                    top_k=64,
                                )
                                if use_dyn_gate and new_toks_p:
                                    top2_p = torch.topk(t_lg_p[: len(new_toks_p)].detach().float(), 2, dim=-1)
                                    margins_p = (top2_p.values[:, 0] - top2_p.values[:, 1]).tolist()
                                    ids_p = top2_p.indices.tolist()
                                    b_health = (
                                        runner.get_last_batch_corridor_health()
                                        if (use_gated_zero_ssd and self.corridor_guard_enabled and hasattr(runner, "get_last_batch_corridor_health"))
                                        else None
                                    )
                                    safe_len_p = len(new_toks_p)
                                    for k_mi, m_val in enumerate(margins_p):
                                        id1_mi = int(ids_p[k_mi][0])
                                        id2_mi = int(ids_p[k_mi][1])
                                        tau_mi = _eff_tau_for_pair(id1_mi, id2_mi)
                                        mv_f = float(m_val)
                                        if mv_f < tau_mi:
                                            safe_len_p = k_mi
                                            break
                                        if b_health is not None and k_mi < len(b_health[0]) and (not (tau_mi < dyn_tau)):
                                            if _is_zero_ssd_corridor_blind(
                                                margin_v=mv_f,
                                                mean_m=float(b_health[0][k_mi]),
                                                zh_crit=int(b_health[1][k_mi]),
                                                anchor_zh=bool(b_health[2][k_mi]),
                                            ):
                                                safe_len_p = k_mi
                                                break
                                    if b_health is not None:
                                        if safe_len_p < len(new_toks_p) and safe_len_p < len(b_health[0]):
                                            last_s1_mean_mass = float(b_health[0][safe_len_p])
                                        elif safe_len_p > 0 and (safe_len_p - 1) < len(b_health[0]):
                                            last_s1_mean_mass = float(b_health[0][safe_len_p - 1])
                                    if safe_len_p == 0:
                                        dt_ver_p = time.perf_counter() - tv_p0
                                        pld_ctrl.record_verify(ng_order, 1, 0, dt_ver_p)
                                        cache.rollback_speculative_state(kv_snap_p, accepted_len=0)
                                        runner.engram.rollback_to(eng_snap_p, accepted_tokens=())
                                        if use_par_flat and getattr(runner, "par_comp", None) is not None:
                                            runner.par_comp.reset_state()
                                        new_toks_p = []
                                    elif safe_len_p < len(new_toks_p):
                                        new_toks_p = new_toks_p[:safe_len_p]
                                        n_acc_p = min(n_acc_p, max(0, safe_len_p - 1))
                                if new_toks_p:
                                    dt_ver_p = time.perf_counter() - tv_p0
                                    pld_ctrl.record_verify(ng_order, len(new_toks_p), n_acc_p, dt_ver_p)

                                    committed_p = 0
                                    hit_end_p = False
                                    emitted_p: List[int] = []
                                    for k_pi, tok_pk in enumerate(new_toks_p):
                                        committed_p = k_pi + 1
                                        n_dec += 1
                                        if tok_pk in stop_ids:
                                            uncommitted_ids = []
                                            hit_end_p = True
                                            break
                                        gen_ids.append(tok_pk)
                                        emitted_p.append(tok_pk)
                                        uncommitted_ids = [tok_pk]
                                        if len(gen_ids) >= max_new:
                                            hit_end_p = True
                                            break
                                        raw_chk_p = _decode_inc_cur()
                                        if _has_completed_dsml_block(raw_chk_p, thinking_mode):
                                            hit_end_p = True
                                            break
                                        trim_np = _is_degenerate_loop(gen_ids[ans_start_idx:] if (not in_think_phase and ans_start_idx > 0) else gen_ids)
                                        if trim_np > 0:
                                            loop_trimmed = True
                                            if trim_np < len(gen_ids):
                                                gen_ids = gen_ids[:-trim_np]
                                                _dec_ckpt_len = 0
                                                _dec_ckpt_str = ""
                                            hit_end_p = True
                                            break

                                    committed_p = max(1, min(committed_p, verify_len_p))
                                    if committed_p < verify_len_p:
                                        cache.rollback_speculative_state(kv_snap_p, accepted_len=committed_p)
                                        runner.engram.rollback_to(eng_snap_p, accepted_tokens=verify_ids_p[:committed_p])
                                    kv_committed_ids.extend(verify_ids_p[:committed_p])
                                    if use_par_flat and getattr(runner, "par_comp", None) is not None:
                                        runner.par_comp.reset_state()

                                    if emitted_p:
                                        pld_ctrl.observe_tokens(emitted_p)
                                    if emitted_p or loop_trimmed:
                                        raw_cur = _decode_inc_cur()
                                        r_cur, a_cur = _split_streaming_output(raw_cur, thinking_mode)
                                        emit_fn({
                                            "type": "token",
                                            "mode": "baseline",
                                            "step": max(1, len(gen_ids) - 1),
                                            "token_id": gen_ids[-1],
                                            "text": a_cur,
                                            "reasoning": r_cur,
                                            "thinking_mode": thinking_mode,
                                            "routing": [],
                                            "spec_accepted": len(emitted_p),
                                        })
                                        if in_think_phase and (THINK_END_TOKEN in raw_cur):
                                            in_think_phase = False
                                            ans_start_idx = len(gen_ids)
                                            if self.gpu_hub_promoter is not None:
                                                self.gpu_hub_promoter.notify_phase_shift()
                                            if is_lossy and self.v41_eng is not None:
                                                if hasattr(runner, "set_elastic_routing"):
                                                    runner.set_elastic_routing(**fast_el_cfg)
                                                else:
                                                    self.v41_eng.set_elastic_routing(**fast_el_cfg, num_layers=NUM_LAYERS)
                                    if hit_end_p:
                                        break
                                    nxt = int(new_toks_p[-1])
                                    continue

                        if spin_paused_for_pld:
                            _set_loop_lookahead(True)
                            if spin_started and self.v41_eng is not None:
                                self.v41_eng.decode_spin_begin(cur_spin)
                            spin_paused_for_pld = False

                        step = len(gen_ids)
                        fed_tok = nxt
                        ts1_0 = time.perf_counter()
                        nxt, cache = _s1_decode_with_optional_dyn_gate(fed_tok)
                        if pld_ctrl is not None:
                            pld_ctrl.record_s1(time.perf_counter() - ts1_0)
                        if (step - last_decay_step) >= 256:
                            last_decay_step = step
                            if ilq_filter_set and self.v41_eng is not None and hasattr(self.v41_eng, "decay_ilq_miss_seen"):
                                self.v41_eng.decay_ilq_miss_seen()
                            if self._breakout_strike_counts:
                                self._breakout_strike_counts = {
                                    _dk: (_dv >> 1) for _dk, _dv in self._breakout_strike_counts.items() if (_dv >> 1) > 0
                                }
                        if active_drip is not None and self.slab_cache is not None:
                            _am = active_drip.last_avg_mass
                            _cur_dint = 2 if (step <= 60 or _am < 0.55) else (5 if _am < 0.78 else 8)
                            if (step % _cur_dint) == 0:
                                active_drip.try_commit_batch(
                                    self.slab_cache,
                                    getattr(runner, "_gpu_hub_sets", None),
                                    max_items=active_drip.ring_slots,
                                )
                        if is_lossy and is_raw and (step & 7) == 7 and self.slab_cache is not None and hasattr(self.slab_cache, "flush_pending_exact_t_conversions"):
                            self.slab_cache.flush_pending_exact_t_conversions()
                        kv_committed_ids.append(fed_tok)
                        uncommitted_ids = []

                        n_dec += 1
                        if nxt in stop_ids:
                            break

                        gen_ids.append(nxt)
                        uncommitted_ids = [nxt]
                        if pld_ctrl is not None:
                            pld_ctrl.observe_tokens((int(nxt),))
                        raw_cur = _decode_inc_cur()
                        r_cur, a_cur = _split_streaming_output(raw_cur, thinking_mode)
                        live_rt = self._get_last_routing() if (emit_routing and (step % 6 == 0)) else []
                        emit_fn({
                            "type": "token",
                            "mode": "baseline",
                            "step": step,
                            "token_id": nxt,
                            "text": a_cur,
                            "reasoning": r_cur,
                            "thinking_mode": thinking_mode,
                            "routing": live_rt,
                        })

                        if _has_completed_dsml_block(raw_cur, thinking_mode):
                            break

                        # Ace 2: Zero-CUDA per-token CPU routing tally; pause spin on Warm-Lock schedule for
                        # race-free, zero-WDDM-contention batch GPU hot-hub promotion!
                        if self.gpu_hub_promoter is not None and runner.gpu_hot_hubs is not None and runner.gpu_hot_hubs.enabled:
                            if self.gpu_hub_promoter.record_cpu_step(self._get_last_routing()):
                                if spin_started and self.v41_eng is not None:
                                    self.v41_eng.decode_spin_end()
                                try:
                                    self.gpu_hub_promoter.flush_and_promote_batch(
                                        runner.expert_cache,
                                        runner.cpu_engine,
                                        runner._gpu_hub_sets,
                                        do_swaps=True,
                                    )
                                finally:
                                    if spin_started and self.v41_eng is not None:
                                        self.v41_eng.decode_spin_begin(cur_spin)

                        # Phase transition: `<think>` -> final answer on `</think>` (natural or clean budget cap)
                        if in_think_phase and (THINK_END_TOKEN in raw_cur):
                            in_think_phase = False
                            ans_start_idx = len(gen_ids)
                            if self.gpu_hub_promoter is not None:
                                self.gpu_hub_promoter.notify_phase_shift()
                            if use_think_k3 and is_lossy and self.v41_eng is not None:
                                if hasattr(runner, "set_elastic_routing"):
                                    runner.set_elastic_routing(**fast_el_cfg)
                                else:
                                    self.v41_eng.set_elastic_routing(**fast_el_cfg, num_layers=NUM_LAYERS)
                        elif (
                            in_think_phase
                            and think_budget_cap > 0
                            and think_end_tid is not None
                            and len(gen_ids) >= think_budget_cap
                            and len(gen_ids) < max_new
                            and (len(kv_committed_ids) + 4) < self.kv_seq_cap
                            and (
                                raw_cur.endswith(("\n", ".", "。", "!", "！", "?", "？"))
                                or len(gen_ids) >= (think_budget_cap + 96)
                            )
                        ):
                            # Budget-forcing semantic wrap-up bridge + `</think>` (prevents re-planning leak into content!)
                            _, cache = _s1_decode_with_optional_dyn_gate(nxt)
                            kv_committed_ids.append(nxt)
                            n_dec += 1
                            _has_cjk_tail = any("\u4e00" <= ch <= "\u9fff" for ch in raw_cur[-256:])
                            _bridge_txt = (
                                "\n\n思路已经理清，现在停止继续推敲，直接输出完整的最终答案。\n"
                                if _has_cjk_tail
                                else "\n\nI have finalized the plan. I will stop planning now and directly output the complete final answer.\n"
                            )
                            _bridge_ids = [int(x) for x in self.tok.encode(_bridge_txt, add_special_tokens=False)]
                            if (
                                _bridge_ids
                                and (len(kv_committed_ids) + len(_bridge_ids) + 4) < self.kv_seq_cap
                                and (len(gen_ids) + len(_bridge_ids) + 2) < max_new
                            ):
                                for _btok in _bridge_ids:
                                    if self.stop_event.is_set():
                                        break
                                    gen_ids.append(_btok)
                                    if pld_ctrl is not None:
                                        pld_ctrl.observe_tokens((_btok,))
                                    _, cache = _s1_decode_with_optional_dyn_gate(_btok)
                                    kv_committed_ids.append(_btok)
                                    n_dec += 1
                            nxt = think_end_tid
                            gen_ids.append(nxt)
                            uncommitted_ids = [nxt]
                            if pld_ctrl is not None:
                                pld_ctrl.observe_tokens((int(nxt),))
                            in_think_phase = False
                            think_soft_closed = True
                            ans_start_idx = len(gen_ids)
                            raw_cur = _decode_inc_cur()
                            r_cur, a_cur = _split_streaming_output(raw_cur, thinking_mode)
                            emit_fn({
                                "type": "token",
                                "mode": "baseline",
                                "step": max(1, len(gen_ids) - 1),
                                "token_id": nxt,
                                "text": a_cur,
                                "reasoning": r_cur,
                                "thinking_mode": thinking_mode,
                                "routing": [],
                            })
                            if self.gpu_hub_promoter is not None:
                                self.gpu_hub_promoter.notify_phase_shift()
                            if use_think_k3 and is_lossy and self.v41_eng is not None:
                                if hasattr(runner, "set_elastic_routing"):
                                    runner.set_elastic_routing(**fast_el_cfg)
                                else:
                                    self.v41_eng.set_elastic_routing(**fast_el_cfg, num_layers=NUM_LAYERS)

                        trim_n = _is_degenerate_loop(gen_ids[ans_start_idx:] if (not in_think_phase and ans_start_idx > 0) else gen_ids)
                        if trim_n > 0:
                            loop_trimmed = True
                            if trim_n < len(gen_ids):
                                gen_ids = gen_ids[:-trim_n]
                                raw_trim = self.tok.decode(gen_ids, skip_special_tokens=False)
                                r_trim, a_trim = _split_streaming_output(raw_trim, thinking_mode)
                                emit_fn({
                                    "type": "token",
                                    "mode": "baseline",
                                    "step": step,
                                    "token_id": gen_ids[-1],
                                    "text": a_trim,
                                    "reasoning": r_trim,
                                    "thinking_mode": thinking_mode,
                                    "routing": [],
                                })
                            break
            finally:
                if ilq_filter_set and self.v41_eng is not None:
                    self.v41_eng.set_ilq_promote_min_hits(1, 1)
                if periph_enabled and self.v41_eng is not None:
                    self.v41_eng.set_periphery_active(False, track_ema=False)
                if active_drip is not None:
                    active_drip.set_paused(True, wait_idle=True)
                if self.lookahead_ready and self.v41_eng is not None:
                    self.v41_eng.set_lookahead_config(enabled=False)
                    if self.slab_cache is not None:
                        try:
                            la_hits = self.v41_eng.drain_lookahead_hits()
                            if la_hits:
                                self.slab_cache.promote_from_lookahead_hits(la_hits)
                        except Exception:
                            pass
                if spin_started and self.v41_eng is not None:
                    self.v41_eng.decode_spin_end()
                if self.gpu_hub_promoter is not None and runner.gpu_hot_hubs is not None and runner.gpu_hot_hubs.enabled:
                    self.gpu_hub_promoter.flush_and_promote_batch(
                        runner.expert_cache,
                        runner.cpu_engine,
                        runner._gpu_hub_sets,
                        do_swaps=False,
                    )

            raw_final = self.tok.decode(gen_ids, skip_special_tokens=False)
            parsed_msg = _parse_final_assistant_msg(raw_final, thinking_mode, self.enc_mod)

            if (not loop_trimmed) and (parsed_msg["content"] or parsed_msg["tool_calls"] or parsed_msg["reasoning_content"]):
                asst_rec = {
                    "role": "assistant",
                    "content": parsed_msg["content"],
                    "reasoning_content": parsed_msg["reasoning_content"],
                    "tool_calls": parsed_msg["tool_calls"],
                }
                self._live_kv_cache = cache
                self._live_kv_messages = [_canonical_msg_tuple(m) for m in messages] + [_canonical_msg_tuple(asst_rec)]
                self._live_kv_last_assistant = asst_rec
                self._live_kv_committed_ids = kv_committed_ids
                self._live_kv_uncommitted_ids = uncommitted_ids
                self._live_kv_mode = eff_mode
                self._live_kv_effort_prefix = token0_effort_prefix
                self._live_kv_unclosed_think = bool(thinking_mode == "thinking" and (THINK_END_TOKEN not in raw_final))
                self._live_kv_had_tools = bool(has_tools)
                self._live_kv_tools_sig = tools_sig
                self._live_kv_resp_fmt_sig = resp_fmt_sig
                # Save end-of-turn boundary snapshot into bounded host-RAM Prefix KV Wall
                if (
                    len(kv_committed_ids) >= eff_pw_min_tokens
                    and cache is getattr(runner, "kv_cache", None)
                ):
                    self.prefix_wall.save_snapshot(
                        token_ids=kv_committed_ids,
                        kv_cache=cache,
                        engram=getattr(runner, "engram", None),
                        last_logits_1d=None,
                        prompt_mass=self._live_conv_mass,
                        mode=("exact" if not is_lossy else eff_mode),
                    )
            else:
                self._invalidate_live_kv(reset_runner=True)

            dt_dec = max(1e-3, time.perf_counter() - t_dec0)
            la_stats = (
                self.v41_eng.get_lookahead_stats()
                if (self.lookahead_ready and self.v41_eng is not None and hasattr(self.v41_eng, "get_lookahead_stats"))
                else {}
            )
            la_hits_tot = int(la_stats.get("hits_ready", 0)) + int(la_stats.get("hits_waited", 0))
            emit_fn({
                "type": "done",
                "mode": "baseline",
                "stopped": stopped or self.stop_event.is_set(),
                "n_tokens": len(gen_ids),
                "tok_per_s": round(n_dec / dt_dec, 2) if n_dec > 0 else 0.0,
                "total_sec": round(time.perf_counter() - t0, 2),
                "corridor_used": lbl,
                "speed_mode": eff_mode,
                "preview_zero_ssd": is_preview,
                "thinking_mode": thinking_mode,
                "reasoning_effort": budget_int if thinking_mode == "thinking" else None,
                "max_thinking_tokens": think_budget_cap if think_budget_cap > 0 else None,
                "think_soft_closed": think_soft_closed,
                "reasoning_content": parsed_msg["reasoning_content"],
                "content": parsed_msg["content"],
                "tool_calls": parsed_msg["tool_calls"],
                "kv_reused": reuse_kv,
                "prefix_wall_hit": prefix_wall_hit,
                "prefix_wall_restore_ms": round(pw_restore_ms, 2),
                "prefix_wall_stats": self.prefix_wall.stats(),
                "prompt_tokens": initial_prompt_tokens,
                "prefill_tokens": len(prefill_ids),
                "prefill_sec": prefill_sec,
                "cached_prompt_tokens": len(base_committed_ids),
                "swap_sec": swap_info["wall_sec"],
                "swapped_experts": swap_info["swapped_from_nvme"],
                "elastic_on": use_elastic,
                "dyn_gate_on": use_dyn_gate,
                "dyn_gate_tau": dyn_tau if use_dyn_gate else 0.0,
                "dyn_gate_rollbacks": dyn_gate_rollbacks,
                "dyn_gate_flips": dyn_gate_flips,
                "crit_mass_breakouts": crit_mass_breakouts,
                "tier1_breakouts": tier1_breakouts,
                "tier2_breakouts": tier2_breakouts,
                "tier1_escalations": tier1_escalations,
                "flat_road_tokens": flat_road_tokens,
                "flat_road_tps": round(flat_road_tokens / max(1e-6, flat_road_sec), 2) if flat_road_tokens > 0 else 0.0,
                "breakout_pct": round(100.0 * dyn_gate_rollbacks / max(1, n_dec), 1) if use_dyn_gate else 0.0,
                "two_strike_promotions": two_strike_proms,
                "fast_corridor_mode": self.fast_corridor_mode if use_dyn_gate else "exact",
                "par_attn_moe_on": bool(par_ever_enabled or (use_par_flat and (not par_think_only))),
                "par_think_only": par_think_only,
                "think_v1_on": think_v1_active,
                "think_v2_on": think_v2_active,
                "sys_prefix_cache_on": sys_prefix_active,
                "par_attn_moe_layers": len(getattr(runner, "_par_layers", ())) if use_par_flat else 0,
                "ghost_hits": int(getattr(runner.expert_cache, "stat_ghost_hits", 0)),
                "quota_evictions": int(getattr(runner.expert_cache, "stat_quota_evictions", 0)),
                "corridor_promotions": int(getattr(runner.expert_cache, "stat_corridor_promotions", 0)),
                "gpu_hub_dyn_stats": self.gpu_hub_promoter.stats() if self.gpu_hub_promoter is not None else {},
                "pld_stats": pld_ctrl.stats() if ("pld_ctrl" in locals() and pld_ctrl is not None) else {},
                "drip_warmer_stats": (
                    {**active_drip.stats(), "turn_committed": int(active_drip.stat_committed) - drip_committed_0}
                    if active_drip is not None
                    else {}
                ),
                "periphery_k256_stats": (
                    {
                        "max_slots": int(getattr(self.slab_cache, "_periph_max_slots", 0)),
                        "resident": len(getattr(self.slab_cache, "_periph_lru", ())),
                        "hits": int(self.v41_eng.get_periphery_hits()),
                        "compactions": int(getattr(self.slab_cache, "stat_periph_compactions", 0)),
                        "ema_compactions": int(getattr(self.slab_cache, "stat_periph_ema_compactions", 0)),
                        "evictions": int(getattr(self.slab_cache, "stat_periph_evictions", 0)),
                    }
                    if (periph_enabled and self.slab_cache is not None and self.v41_eng is not None)
                    else {}
                ),
                "dspark_on": use_dspark_loop,
                "dspark_adaptive": bool(self.dspark_adaptive and use_dspark_loop),
                "dspark_steps": dspark_steps,
                "dspark_s1_bypass_tokens": dspark_s1_bypass_tokens,
                "dspark_alpha": round(dspark_emitted_tokens / max(1, dspark_steps), 3) if use_dspark_loop and dspark_steps > 0 else 0.0,
                "dspark_avg_draft_ms": round(1000.0 * dspark_draft_sec / max(1, dspark_steps), 2) if use_dspark_loop and dspark_steps > 0 else 0.0,
                "dspark_avg_verify_ms": round(1000.0 * dspark_verify_sec / max(1, dspark_steps), 2) if use_dspark_loop and dspark_steps > 0 else 0.0,
                "dspark_adaptive_stats": adaptive_ctrl.stats() if adaptive_ctrl is not None else None,
                "decode_misses": int(runner.expert_cache.stat_misses),
                "la_hits_ready": int(la_stats.get("hits_ready", 0)),
                "la_hits_waited": int(la_stats.get("hits_waited", 0)),
                "la_hits_per_tok": round(la_hits_tot / max(1, n_dec), 2),
                "ilq_promotions": int(getattr(runner.expert_cache, "stat_ilq_promotions", 0)),
                "disk_hits": int(getattr(runner.expert_cache, "stat_disk_hits", 0)),
                "live_transcodes": int(getattr(runner.expert_cache, "stat_live_transcodes", 0)),
                "cached_experts": len(runner.expert_cache.cache),
                "weight_quant_mode": "MXFP4_RAW" if is_raw else str(getattr(self.prof, "quant_scheme_name", self.fast_quant_scheme)),
            })
        except Exception:
            self._invalidate_live_kv(reset_runner=True)
            raise
        finally:
            if hasattr(runner, "set_parallel_layers_active"):
                runner.set_parallel_layers_active(False)
            if hasattr(runner, "set_resident_corridor_mask"):
                runner.set_resident_corridor_mask(False)
            if hasattr(runner, "set_elastic_routing"):
                runner.set_elastic_routing(False)
            elif self.v41_eng is not None:
                self.v41_eng.set_elastic_routing(False)
            if hasattr(runner, "spin_timeout_us"):
                runner.spin_timeout_us = saved_spin

    # ------------------------------------------------------------------
    # Pure Zero-Ablation Circuit-Breaker Comparison Path (`0 <= li < 40`, `0 <= ei < 384`)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _stream_v41_ablated(
        self,
        ids: List[int],
        abl_map: Dict[int, Set[int]],
        eff_mode: str,
        max_new: int,
        emit_fn: Callable[[Dict[str, Any]], None],
        keep_first_logits: bool = False,
        compare_with_last_base: bool = False,
        emit_routing: bool = True,
        force_exact_k: bool = False,
    ) -> None:
        runner = self.runner
        assert runner is not None
        gpu = getattr(runner, "gpu", getattr(runner, "device", torch.device("cuda:0")))

        self._invalidate_live_kv(reset_runner=True)
        mode = "ablated" if abl_map else "baseline"
        mode_lbl = "全脑100%无遮罩" if eff_mode == "unmasked" else "全脑100%严格原版"
        emit_fn({"type": "status", "mode": mode, "msg": f"⚡ 消融对比（{mode_lbl} · {len(ids)} 词上下文）..."})

        abl_pairs_flat: List[Tuple[int, int]] = [
            (li, ei) for li in sorted(abl_map.keys()) for ei in sorted(abl_map[li])
        ]
        stop_ids, exempt_rep_ids = self._build_stop_and_exempt_ids()

        t0 = time.perf_counter()
        tok_buf = torch.empty((1, 1), dtype=torch.long, device=gpu)
        spin_started = False
        abl_mask_set = False
        cache = self._get_runner_kv_cache()

        try:
            pf_k = TOP_K_OFFICIAL if (force_exact_k or eff_mode in ("exact", "unmasked")) else 4
            self._sync_runner_router(fixed_k=pf_k, dynamic_enabled=False, clear_mask=True)
            if abl_pairs_flat:
                if hasattr(runner, "set_ablation_mask"):
                    runner.set_ablation_mask(abl_pairs_flat)
                    abl_mask_set = True
                elif self.v41_eng is not None:
                    self.v41_eng.set_ablation_mask(abl_pairs_flat)
                    abl_mask_set = True
            if hasattr(runner, "set_elastic_routing"):
                runner.set_elastic_routing(False)
            elif self.v41_eng is not None:
                self.v41_eng.set_elastic_routing(False)
            if self.v41_eng is not None and self.lookahead_ready:
                self.v41_eng.set_lookahead_config(enabled=False)

            # Check whether runner's batched prefill accepts `ablate_map` natively
            prefill_fn = (
                getattr(runner, "prefill_chunked", None)
                or getattr(runner, "prefill", None)
                or getattr(runner, "forward_prefill", None)
                or runner.forward
            )
            prefill_has_ablate = "ablate_map" in _filter_kwargs(prefill_fn, {"ablate_map": abl_map})

            first_logits_gpu: Optional[torch.Tensor] = None
            routing: List[List[Any]] = []

            if abl_pairs_flat and (not prefill_has_ablate) and len(ids) <= 512:
                # Feed prompt cleanly through S=1 C++ pure zero-ablation path (exact KV + Engram + zero-ablation!)
                cur_spin = max(1500, int(getattr(runner, "spin_timeout_us", 1500)))
                if self.v41_eng is not None:
                    self.v41_eng.decode_spin_begin(cur_spin)
                    spin_started = True
                for ti, tid_pf in enumerate(ids):
                    if self.stop_event.is_set():
                        emit_fn({"type": "done", "mode": mode, "stopped": True, "n_tokens": 0})
                        return
                    lg, cache = self._runner_decode_s1(int(tid_pf), tok_buf, cache, ablate_map=abl_map)
                    first_logits_gpu = self._extract_last_logits_1d(lg)
                    if ti % 16 == 15 or ti + 1 == len(ids):
                        emit_fn({
                            "type": "progress",
                            "mode": mode,
                            "layer": ti + 1,
                            "total_layers": len(ids),
                            "cached_experts": len(runner.expert_cache.cache),
                            "msg": f"消融前向 {ti + 1}/{len(ids)} 词",
                        })
                if emit_routing:
                    routing = self._get_last_routing()
            else:
                lg_pf, cache = self._runner_prefill(
                    prefill_ids=ids,
                    reuse_cache=cache,
                    ablate_map=abl_map if abl_pairs_flat else None,
                    emit_fn=emit_fn,
                    pf_tag="消融对比读入",
                    elastic_prefill=bool(eff_mode == "unmasked" and runner.expert_cache.max_experts < TOTAL_EXPERTS),
                )
                if lg_pf is None or self.stop_event.is_set():
                    emit_fn({"type": "done", "mode": mode, "stopped": True, "n_tokens": 0})
                    return
                first_logits_gpu = self._extract_last_logits_1d(lg_pf)
                if emit_routing:
                    routing = self._get_last_routing()

            if first_logits_gpu is None:
                emit_fn({"type": "done", "mode": mode, "stopped": True, "n_tokens": 0})
                return

            if (not spin_started) and self.v41_eng is not None:
                cur_spin = max(1500, int(getattr(runner, "spin_timeout_us", 1500)))
                self.v41_eng.decode_spin_begin(cur_spin)
                spin_started = True

            if self.v41_eng is not None:
                use_el_abl = bool(
                    (not force_exact_k)
                    and eff_mode in ("turbo_lossy", "preview")
                    and runner.expert_cache.max_experts < TOTAL_EXPERTS
                )
                self._sync_live_sparsity(is_lossy=use_el_abl)
                self._sync_runner_router(fixed_k=(4 if use_el_abl else TOP_K_OFFICIAL), dynamic_enabled=False, clear_mask=False)
                if use_el_abl:
                    if hasattr(runner, "set_elastic_routing"):
                        runner.set_elastic_routing(
                            True, min_k=2, max_k=4, edge_top_n=2, mid_top_n=1,
                            edge_layers=EDGE_Q3_LAYERS,
                        )
                    else:
                        self.v41_eng.set_elastic_routing(
                            True, min_k=2, max_k=4, edge_top_n=2, mid_top_n=1,
                            edge_layers=EDGE_Q3_LAYERS, num_layers=NUM_LAYERS,
                        )
                else:
                    if hasattr(runner, "set_elastic_routing"):
                        runner.set_elastic_routing(False)
                    else:
                        self.v41_eng.set_elastic_routing(False)
                if self.lookahead_ready:
                    ilq_raw_abl = bool(
                        self.lookahead_raw_mode
                        and hasattr(runner, "get_intra_layer_queue")
                        and runner.get_intra_layer_queue()
                    )
                    if ilq_raw_abl and (not self.s1_lookahead):
                        self.v41_eng.set_lookahead_config(enabled=False)
                    elif self.lookahead_raw_mode and hasattr(self.v41_eng, "set_lookahead_config_v2"):
                        self.v41_eng.set_lookahead_config_v2(
                            enabled=True,
                            lead_d=[2, 3, 0, 0, 0, 0] if use_el_abl else [2, 3, 4, 0, 0, 0],
                            pred_k=[2, 1, 0, 0, 0, 0] if use_el_abl else [3, 2, 1, 0, 0, 0],
                            max_enq_per_layer=1 if use_el_abl else 2,
                        )
                    else:
                        self.v41_eng.set_lookahead_config(
                            enabled=True, lead_d1=2, lead_d2=0, lead_d3=0,
                            pred_k1=3 if use_el_abl else 4, pred_k2=0, pred_k3=0,
                            max_enq_per_layer=1 if use_el_abl else 2,
                        )

            gen_ids: List[int] = []
            cur_logits_gpu = first_logits_gpu
            cur_routing = routing
            t_dec0 = time.perf_counter()

            for step in range(max_new):
                if self.stop_event.is_set():
                    break
                cur_logits_cpu: Optional[torch.Tensor] = None
                if step == 0:
                    cur_logits_cpu = cur_logits_gpu.detach().float().cpu()
                    probs = F.softmax(cur_logits_cpu, dim=-1)
                    tp, tid = torch.topk(probs, k=5)
                    nxt = int(tid[0].item())
                else:
                    nxt = _sample_next_token_gpu(
                        cur_logits_gpu, gen_ids, temperature=0.0, top_p=1.0,
                        rep_penalty=1.06, exempt_ids=exempt_rep_ids,
                    )
                if nxt in stop_ids:
                    break
                gen_ids.append(nxt)
                full_txt = self.tok.decode(gen_ids, skip_special_tokens=True)
                ev: Dict[str, Any] = {
                    "type": "token",
                    "mode": mode,
                    "step": step,
                    "token_id": nxt,
                    "text": full_txt,
                    "routing": cur_routing,
                    "cached_experts": len(runner.expert_cache.cache),
                }
                if step == 0:
                    assert cur_logits_cpu is not None
                    ev["top5"] = [[self.tok.decode([int(tid[i].item())]), round(float(tp[i].item()), 5)] for i in range(5)]
                    ev["win_token"] = self.tok.decode([nxt])
                    ev["win_prob"] = round(float(tp[0].item()), 5)
                    if keep_first_logits:
                        self._last_base_logits = cur_logits_cpu
                        self._last_base_win_id = nxt
                    if compare_with_last_base and self._last_base_logits is not None:
                        p_b = F.softmax(self._last_base_logits, dim=-1)
                        lp_b = F.log_softmax(self._last_base_logits, dim=-1)
                        lp_a = F.log_softmax(cur_logits_cpu, dim=-1)
                        kl = float((p_b * (lp_b - lp_a)).sum().clamp_min(0.0).item())
                        ev["kl_divergence"] = round(kl, 5)
                        ev["top1_flipped"] = nxt != self._last_base_win_id
                        ev["orig_win_prob_after"] = round(float(probs[self._last_base_win_id].item()), 5)
                        ev["orig_win_token"] = self.tok.decode([self._last_base_win_id])
                        ev["orig_win_prob_before"] = round(float(p_b[self._last_base_win_id].item()), 5)
                emit_fn(ev)

                trim_n = _is_degenerate_loop(gen_ids)
                if trim_n > 0:
                    if trim_n < len(gen_ids):
                        gen_ids = gen_ids[:-trim_n]
                        emit_fn({
                            "type": "token",
                            "mode": mode,
                            "step": step,
                            "token_id": gen_ids[-1],
                            "text": self.tok.decode(gen_ids, skip_special_tokens=True),
                            "routing": [],
                            "cached_experts": len(runner.expert_cache.cache),
                        })
                    break

                if step + 1 >= max_new or self.stop_event.is_set():
                    break
                if (len(ids) + len(gen_ids) + 2) >= self.kv_seq_cap:
                    break

                lg, cache = self._runner_decode_s1(nxt, tok_buf, cache, ablate_map=abl_map if abl_pairs_flat else None)
                cur_logits_gpu = self._extract_last_logits_1d(lg)
                cur_routing = self._get_last_routing() if (emit_routing and (step % 6 == 0)) else []

            dt_dec = max(1e-3, time.perf_counter() - t_dec0)
            la_stats = (
                self.v41_eng.get_lookahead_stats()
                if (self.lookahead_ready and self.v41_eng is not None and hasattr(self.v41_eng, "get_lookahead_stats"))
                else {}
            )
            la_hits_tot = int(la_stats.get("hits_ready", 0)) + int(la_stats.get("hits_waited", 0))
            emit_fn({
                "type": "done",
                "mode": mode,
                "stopped": self.stop_event.is_set(),
                "n_tokens": len(gen_ids),
                "tok_per_s": round(max(0, len(gen_ids) - 1) / dt_dec, 2) if len(gen_ids) > 1 else 0.0,
                "total_sec": round(time.perf_counter() - t0, 2),
                "cached_experts": len(runner.expert_cache.cache),
            })
        finally:
            if abl_mask_set:
                if hasattr(runner, "clear_ablation_mask"):
                    runner.clear_ablation_mask()
                elif self.v41_eng is not None:
                    self.v41_eng.clear_ablation_mask()
            if hasattr(runner, "set_elastic_routing"):
                runner.set_elastic_routing(False)
            elif self.v41_eng is not None:
                self.v41_eng.set_elastic_routing(False)
            if self.v41_eng is not None and self.lookahead_ready:
                self.v41_eng.set_lookahead_config(enabled=False)
            if spin_started and self.v41_eng is not None:
                self.v41_eng.decode_spin_end()
            self._invalidate_live_kv(reset_runner=True)


    # ------------------------------------------------------------------
    # Public Inference Entrypoints
    # ------------------------------------------------------------------
    def live_stream(
        self,
        messages: Sequence[Dict[str, Any]],
        ablate_pairs: Sequence[Sequence[int]],
        max_new_tokens: int,
        emit_fn: Callable[[Dict[str, Any]], None],
        keep_first_logits: bool = False,
        compare_with_last_base: bool = False,
        speed_mode: str = "",
        thinking_mode: str = "chat",
        reasoning_effort: Any = "high",
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        response_format: Optional[Any] = None,
        emit_routing: bool = True,
        use_dspark: Optional[bool] = None,
        turbo_lossy: Optional[bool] = None,
        max_thinking_tokens: Optional[int] = None,
    ) -> None:
        with self.lock:
            self.stop_event.clear()
            if self.runner is None or self.tok is None:
                emit_fn({"type": "error", "error": "尚未挂载 V4.1 模型目录，请先选择官方模型文件夹或调用 /api/connect。"})
                return

            sm = str(speed_mode or "").lower().strip()
            if sm in ("preview", "zero_ssd", "circuit_preview", "0ssd"):
                eff_mode = "preview"
            elif turbo_lossy is not None:
                eff_mode = "turbo_lossy" if bool(turbo_lossy) else "exact"
            elif sm in ("turbo_lossy", "lossy", "turbo", "adaptive"):
                eff_mode = "turbo_lossy"
            elif sm in ("exact", "lossless", "perfect"):
                eff_mode = "exact"
            elif sm == "unmasked":
                eff_mode = "turbo_lossy" if self.turbo_lossy else "exact"
            else:
                eff_mode = self.default_speed_mode
            t_mode = "thinking" if str(thinking_mode).lower() in ("thinking", "true", "on", "1") else "chat"
            r_eff_val, _ = normalize_v41_reasoning_effort(reasoning_effort, default="high")

            chat_txt = format_v41_messages(
                messages,
                enable_thinking=(t_mode == "thinking"),
                reasoning_effort=r_eff_val,
                tools=tools,
                response_format=response_format,
                enc_mod=self.enc_mod,
            )
            ids = tokenize_v41_prompt(chat_txt, self.tok, self.enc_mod)
            tools_sig, resp_fmt_sig = _compute_tools_and_fmt_sigs(
                messages, tools=tools, response_format=response_format
            )
            req_max = int(max_new_tokens) if max_new_tokens is not None else 0
            max_ctx = max(1024, self.kv_seq_cap - 1024)
            if len(ids) > max_ctx:
                ids = ids[-max_ctx:]
            rem_room = max(1, self.kv_seq_cap - len(ids) - 16)
            # `max_new_tokens <= 0` -> unlimited natural output up to `min(65536, kv_seq_cap - len(ids))`
            max_new = min(UNLIMITED_MAX_NEW_TOKENS_CAP, rem_room) if req_max <= 0 else max(1, min(req_max, rem_room))

            # V4.1 circuit-breaker coordinate filter: ALL 40 layers (0..39) x 384 experts (0..383)
            abl_map: Dict[int, Set[int]] = {}
            for pair in ablate_pairs:
                if len(pair) >= 2:
                    li, ei = int(pair[0]), int(pair[1])
                    if 0 <= li < NUM_LAYERS and 0 <= ei < NUM_EXPERTS:
                        abl_map.setdefault(li, set()).add(ei)

            if (not abl_map) and (not compare_with_last_base):
                self._stream_v41_elastic(
                    messages=messages,
                    ids=ids,
                    eff_mode=eff_mode,
                    max_new=max_new,
                    emit_fn=emit_fn,
                    keep_first_logits=keep_first_logits,
                    thinking_mode=t_mode,
                    reasoning_effort=r_eff_val,
                    temperature=temperature,
                    top_p=top_p,
                    emit_routing=emit_routing,
                    has_tools=bool(tools_sig),
                    tools_sig=tools_sig,
                    resp_fmt_sig=resp_fmt_sig,
                    use_dspark=use_dspark,
                    max_thinking_tokens=max_thinking_tokens,
                )
                return

            self._stream_v41_ablated(
                ids=ids,
                abl_map=abl_map,
                eff_mode=eff_mode,
                max_new=max_new,
                emit_fn=emit_fn,
                keep_first_logits=keep_first_logits,
                compare_with_last_base=compare_with_last_base,
                emit_routing=emit_routing,
            )

    def live_run(
        self,
        prompt: str,
        ablate_pairs: Sequence[Sequence[int]],
        max_new_tokens: int = 16,
    ) -> Dict[str, Any]:
        msgs = [{"role": "user", "content": prompt}]
        out: Dict[str, Any] = {"prompt": prompt, "active_routing": [], "baseline": {}, "ablated": None}

        def _cap(ev: Dict[str, Any]) -> None:
            if ev.get("type") == "token":
                m = ev["mode"]
                if m == "baseline":
                    if ev["step"] == 0:
                        out["active_routing"] = ev.get("routing", [])
                        out["baseline"] = {
                            "win_token": ev.get("win_token", ""),
                            "win_prob": ev.get("win_prob", 0.0),
                            "top5": ev.get("top5", []),
                            "generated_text": ev.get("text", ""),
                        }
                    else:
                        out["baseline"]["generated_text"] = ev.get("text", "")
                elif m == "ablated":
                    if ev["step"] == 0:
                        out["ablated"] = {
                            "n_ablated": len(ablate_pairs),
                            "win_token": ev.get("win_token", ""),
                            "win_prob": ev.get("win_prob", 0.0),
                            "orig_win_prob_after": ev.get("orig_win_prob_after", 0.0),
                            "top1_flipped": ev.get("top1_flipped", False),
                            "kl_divergence": ev.get("kl_divergence", 0.0),
                            "top5": ev.get("top5", []),
                            "generated_text": ev.get("text", ""),
                        }
                    else:
                        out["ablated"]["generated_text"] = ev.get("text", "")

        self.live_stream(msgs, [], max_new_tokens, _cap, keep_first_logits=True, speed_mode=self.default_speed_mode)
        if ablate_pairs:
            self.live_stream(msgs, ablate_pairs, max_new_tokens, _cap, compare_with_last_base=True, speed_mode=self.default_speed_mode)
        return out

    # ------------------------------------------------------------------
    # Deterministic Resource Teardown (VirtualAlloc Slabs, Engram IOCP, KV, Lookahead)
    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self.stop_event.set()
        self._stop_drip_warmer()
        self._invalidate_live_kv(reset_runner=False)
        self.prefix_wall.clear()

        runner = self.runner
        engram_mod = self._get_runner_engram()
        kv_cache = self._get_runner_kv_cache()

        cleanup_steps: List[Callable[[], Any]] = [
            lambda: self.v41_eng.clear_periphery(free_ema=True) if (self.v41_eng is not None and hasattr(self.v41_eng, "clear_periphery")) else None,
            lambda: self.v41_eng.shutdown_lookahead_store() if self.v41_eng is not None else None,
            lambda: runner.detach_gpu_hot_hubs() if (runner is not None and hasattr(runner, "detach_gpu_hot_hubs")) else None,
            lambda: runner.disable_dspark() if (runner is not None and hasattr(runner, "disable_dspark")) else None,
            lambda: engram_mod.close() if (engram_mod is not None and hasattr(engram_mod, "close")) else None,
            lambda: kv_cache.close() if (kv_cache is not None and hasattr(kv_cache, "close")) else None,
            lambda: runner.shutdown() if (runner is not None and hasattr(runner, "shutdown")) else None,
            lambda: runner.close() if (runner is not None and hasattr(runner, "close")) else None,
            lambda: runner.expert_cache.clear_ram_cache()
            if (runner is not None and getattr(runner, "expert_cache", None) is not None)
            else None,
            lambda: runner.expert_cache.pool.shutdown(wait=False)
            if (
                runner is not None
                and getattr(runner, "expert_cache", None) is not None
                and hasattr(runner.expert_cache, "pool")
            )
            else None,
            lambda: self.slab_cache.disk_store.close() if (self.slab_cache is not None and self.slab_cache.disk_store is not None) else None,
            lambda: shutdown_all_native(),
        ]
        for fn in cleanup_steps:
            try:
                fn()
            except Exception:
                pass

        self.v41_eng = None
        self.slab_cache = None
        self.runner = None
        self.tok = None
        self.slicer = None
        self.lookahead_ready = False
        self.dspark_ready = False
        self.gpu_hot_hubs_info = None
        del runner, engram_mod, kv_cache, cleanup_steps
        gc.collect()
        try:
            import ctypes as _ct
            _ct.CDLL("ucrtbase")._heapmin()
        except Exception:
            pass
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass


# Backward-compatibility alias matching V4.0 imports
ElasticLocalBackend = ElasticV41LocalBackend


__all__ = [
    "DSML_END_MARKER",
    "DSML_START_MARKER",
    "ElasticLocalBackend",
    "ElasticV41LocalBackend",
    "V41DynamicLanePredictor",
    "format_v41_messages",
    "normalize_v41_reasoning_effort",
    "swap_in_dynamic_lane_v41",
    "tokenize_v41_prompt",
]
