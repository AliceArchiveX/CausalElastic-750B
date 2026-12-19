"""DeepSeek-V4.1-Flash Engram N-Gram Hashing, Zero-RAM Async IOCP Fetcher & GPU Gating Runtime.

100% mathematical fidelity to the official DeepSeek-V4.1-Flash reference (`engram.py` & `model.py:296-366`):
  - `V41NgramHashState`:
      * Standalone tokenizer compression directly from `tokenizer.json` (or HF tokenizer):
        exact NFKC -> NFD -> StripAccents -> Lowercase -> whitespace collapse -> sentinel strip
        pipeline yielding `compressed_vocab_size == 99,092` and `pad_id == 2`.
      * Exact `np.random.default_rng(10007 * layer_id)` odd int64 multipliers for `L1` & `L14`.
      * Shared prime `seen` set across `L1 -> L14` starting above `16,000,000 - 1`, yielding exact
        table sizes `384,006,168` (L1) and `384,016,682` (L14) with cumulative offsets.
      * Rolling XOR hashing over `2, 3, 4`-grams x `8` heads = `24` row IDs per Engram layer,
        stopping lookback at sequence start and `DEAD` (`-1`, image spans).
      * O(1)-memory incremental `update_s1(tok_id)` plus vectorized `update_batch(ids)` & `reset()`.
  - `V41EngramModule`:
      * Zero-RAM safetensors tail loader: reads ONLY `layers.{1,14}.engram.{q_weight, k_weight,
        wkv.weight, wkv.scale}` (~150 MiB/layer); touches 0 bytes of the 188.83 GiB NVMe embedding tables.
      * Pre-multiplies `qk_weight = (q_weight.float() * k_weight.float())` `[4, 5120]` once at load time.
      * Wraps `wkv [25600, 6144]` in native FP8 `[32, 32]` UE8M0 (`FastFP8LinearV8`) or INT4-g128
        (`FastINT4G128LinearV8`).
      * Async S=1 pipeline: `prefetch_s1(tok_seq, input_id)` fires C++ Windows IOCP `OVERLAPPED`
        NVMe prefetch into pinned/mapped `[2, 6144]` BF16 host buffers BEFORE L0 starts;
        `apply_layer_s1(slot, tok_seq, h_4stream)` waits lock-free, H2D-copies 12 KiB, runs `wkv`,
        and applies exact signed-sqrt gating (`sigmoid(copysign(sqrt(clamp_min(abs(dot), 1e-6)), dot))`,
        `eps=1e-20`, `5120^-0.5`) into the 4-stream residual via a single fused Triton kernel.
      * Prefill `apply_layer_batch(slot, ids_Sx24, h_4stream)` with chunked VRAM-bounded execution.
      * Clean zero-RAM pure-Python file-read fallback when `native_bridge` is `None`.
"""

from __future__ import annotations

import atexit
import ctypes
import inspect
import json
import math
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    ENGRAM_LAYERS,
    HC_MULT,
    RMS_NORM_EPS,
)

try:
    from engine.kernels.linear_shared import (
        FastFP8LinearV8,
        FastINT4G128LinearV8,
    )
except ImportError:
    FastFP8LinearV8 = None  # type: ignore[assignment,misc]
    FastINT4G128LinearV8 = None  # type: ignore[assignment,misc]


# ============================================================================
# 1. LOCKED DEEPSEEK-V4.1-FLASH ENGRAM CONSTANTS
# ============================================================================
ENGRAM_LAYER_IDS: Tuple[int, ...] = tuple(ENGRAM_LAYERS)  # (1, 14)
ENGRAM_LAYER_TO_SLOT: Dict[int, int] = {li: idx for idx, li in enumerate(ENGRAM_LAYER_IDS)}
ENGRAM_NUM_SLOTS: int = len(ENGRAM_LAYER_IDS)             # 2
ENGRAM_NUM_EMBEDDINGS: Tuple[int, ...] = (384006168, 384016682)
ENGRAM_MAX_NGRAM_SIZE: int = 4                            # 2-gram, 3-gram, 4-gram
ENGRAM_VOCAB_SIZE: int = 16000000
ENGRAM_N_HEADS: int = 8
ENGRAM_N_HASH_COLS: int = (ENGRAM_MAX_NGRAM_SIZE - 1) * ENGRAM_N_HEADS  # 24
ENGRAM_HEAD_DIM: int = 256
ENGRAM_EMBED_FLAT_DIM: int = ENGRAM_N_HASH_COLS * ENGRAM_HEAD_DIM       # 6144
ENGRAM_BLOCK_SIZE: int = 32
ENGRAM_SCALE_COLS: int = ENGRAM_HEAD_DIM // ENGRAM_BLOCK_SIZE           # 8
ENGRAM_PAD_TOKEN_ID: int = 2
ENGRAM_COMPRESSED_VOCAB_SIZE: int = 99092
ENGRAM_CLAMP_VALUE: float = 1e-6
ENGRAM_WKV_IN: int = ENGRAM_EMBED_FLAT_DIM                              # 6144
ENGRAM_WKV_OUT: int = D_HIDDEN * (HC_MULT + 1)                          # 25600
ENGRAM_INV_SQRT_DIM: float = D_HIDDEN ** -0.5

_ENGRAM_DEFAULT_SHARD_NAMES: Tuple[str, str] = (
    "model-00047-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
)

_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)


def _ue8m0_u8_to_fp32(u8: torch.Tensor) -> torch.Tensor:
    if _E8M0_DTYPE is not None:
        return u8.view(_E8M0_DTYPE).to(torch.float32)
    out = torch.pow(2.0, u8.to(torch.float32) - 127.0)
    return out.masked_fill(u8 == 255, float("nan"))


_ST_DTYPE_MAP: Dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "I8": torch.int8,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": _E8M0_DTYPE if _E8M0_DTYPE is not None else torch.uint8,
}


# ============================================================================
# 2. EXACT PRIMES, TOKENIZER COMPRESSION & MULTIPLIERS (`engram.py` PARITY)
# ============================================================================

def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (exact for all n < 3.3e24, zero external deps)."""
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: Set[int]) -> int:
    """Exact port of `engram.py:9-14`: smallest prime above `start` not in `seen_primes`."""
    candidate = int(start) + 1
    while (not _is_prime(candidate)) or (candidate in seen_primes):
        candidate += 1
    return candidate


def _load_rust_tokenizer(tokenizer_or_path: Any) -> Any:
    """Resolve a `tokenizers.Tokenizer` backend from a path, directory, HF tokenizer, or Tokenizer instance."""
    if hasattr(tokenizer_or_path, "backend_tokenizer"):
        return tokenizer_or_path.backend_tokenizer
    if hasattr(tokenizer_or_path, "decode") and hasattr(tokenizer_or_path, "id_to_token"):
        return tokenizer_or_path
    if isinstance(tokenizer_or_path, (str, Path)):
        from tokenizers import Tokenizer

        p = Path(tokenizer_or_path)
        if p.is_dir():
            p = p / "tokenizer.json"
        if not p.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        return Tokenizer.from_file(str(p))
    raise TypeError(f"Unsupported tokenizer source: {type(tokenizer_or_path)!r}")


def build_compressed_token_map(tokenizer_or_path: Any) -> Tuple[List[int], int]:
    """Exact port of `engram.py:17-61` using raw Rust `tokenizers.Tokenizer`.

    Collapses tokens that normalize alike (NFKC -> NFD -> StripAccents -> Lowercase ->
    whitespace collapse -> single-space sentinel preserve -> Strip -> restore space).
    Returns `(lookup, compressed_vocab_size)` (`99,092` for DeepSeek-V4.1-Flash).
    """
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    backend = _load_rust_tokenizer(tokenizer_or_path)
    if hasattr(tokenizer_or_path, "__len__") and not isinstance(tokenizer_or_path, (str, Path)):
        vocab_len = len(tokenizer_or_path)
    else:
        vocab_len = int(backend.get_vocab_size(with_added_tokens=True))

    key_to_new: Dict[str, int] = {}
    lookup = [0] * vocab_len
    for token_id in range(vocab_len):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: Sequence[int] = ENGRAM_LAYER_IDS,
    max_ngram_size: int = ENGRAM_MAX_NGRAM_SIZE,
    compressed_vocab_size: int = ENGRAM_COMPRESSED_VOCAB_SIZE,
) -> np.ndarray:
    """Exact port of `engram.py:64-83`: per-layer `default_rng(10007 * layer_id)` odd int64 multipliers."""
    max_long = int(np.iinfo(np.int64).max)
    multiplier_bound = max(1, (max_long // int(compressed_vocab_size)) // 2)
    rows: List[np.ndarray] = []
    for layer_id in layer_ids:
        rng = np.random.default_rng(10007 * int(layer_id))
        values = rng.integers(
            low=0,
            high=multiplier_bound,
            size=(int(max_ngram_size),),
            dtype=np.int64,
        )
        rows.append(values * np.int64(2) + np.int64(1))
    return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.int64)


def build_engram_primes_and_offsets(
    layer_ids: Sequence[int] = ENGRAM_LAYER_IDS,
    max_ngram_size: int = ENGRAM_MAX_NGRAM_SIZE,
    n_heads: int = ENGRAM_N_HEADS,
    engram_vocab_size: int = ENGRAM_VOCAB_SIZE,
) -> Tuple[Tuple[Tuple[Tuple[int, ...], ...], ...], np.ndarray, np.ndarray, Tuple[int, ...]]:
    """Exact port of `EngramLayout.from_args` (`engram.py:103-126`) + offsets (`engram.py:148-152`).

    Returns `(primes_nested, primes_flat [L, 24], offsets [L, 24], num_embeddings)`.
    """
    primes: List[Tuple[Tuple[int, ...], ...]] = []
    seen: Set[int] = set()
    for _ in layer_ids:
        per_ngram: List[Tuple[int, ...]] = []
        for _ in range(int(max_ngram_size) - 1):
            sizes: List[int] = []
            current = int(engram_vocab_size) - 1
            for _ in range(int(n_heads)):
                current = find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(tuple(sizes))
        primes.append(tuple(per_ngram))

    flat_list = [[p for per_ngram in layer for p in per_ngram] for layer in primes]
    offsets_list = [np.cumsum([0, *sizes[:-1]], dtype=np.int64) for sizes in flat_list]
    num_embeddings = tuple(int(sum(sizes)) for sizes in flat_list)
    return (
        tuple(primes),
        np.ascontiguousarray(np.array(flat_list, dtype=np.int64)),
        np.ascontiguousarray(np.array(offsets_list, dtype=np.int64)),
        num_embeddings,
    )


@dataclass
class V41NgramHashSnapshot:
    """Bit-exact snapshot of `V41NgramHashState`'s rolling 3-token lookback buffer and position."""

    hist_batch: np.ndarray
    pos: int


class V41NgramHashState:
    """Standalone exact DeepSeek-V4.1-Flash N-Gram Hash State (100% bit-exact to `engram.py`).

    Uses O(1) rolling lookback state (`max_ngram_size - 1 = 3` tokens) so it supports 1M+ contexts
    with zero sequence-length memory growth, while matching `engram.py:NgramHashState.forward`
    bit-for-bit across both `update_batch` (prefill / chunked prefill) and `update_s1` (decode).
    """

    DEAD: int = -1

    def __init__(
        self,
        tokenizer_or_path: Any,
        layer_ids: Tuple[int, ...] = ENGRAM_LAYER_IDS,
        max_ngram_size: int = ENGRAM_MAX_NGRAM_SIZE,
        n_heads: int = ENGRAM_N_HEADS,
        head_dim: int = ENGRAM_HEAD_DIM,
        engram_vocab_size: int = ENGRAM_VOCAB_SIZE,
        engram_pad_id: int = ENGRAM_PAD_TOKEN_ID,
        expected_compressed_vocab_size: Optional[int] = ENGRAM_COMPRESSED_VOCAB_SIZE,
        expected_num_embeddings: Optional[Tuple[int, ...]] = ENGRAM_NUM_EMBEDDINGS,
    ) -> None:
        self.layer_ids: Tuple[int, ...] = tuple(int(x) for x in layer_ids)
        self.n_layers: int = len(self.layer_ids)
        self.max_ngram_size: int = int(max_ngram_size)
        self.n_heads: int = int(n_heads)
        self.head_dim: int = int(head_dim)
        self.n_hash_cols: int = (self.max_ngram_size - 1) * self.n_heads
        self.engram_vocab_size: int = int(engram_vocab_size)

        token_map_list, vocab_size = build_compressed_token_map(tokenizer_or_path)
        if expected_compressed_vocab_size is not None:
            assert vocab_size == int(expected_compressed_vocab_size), (
                f"Compressed vocab mismatch: got {vocab_size}, expected {expected_compressed_vocab_size}"
            )
        self.compressed_vocab_size: int = int(vocab_size)
        self.pad_id: int = int(token_map_list[int(engram_pad_id)])
        self.token_map: np.ndarray = np.ascontiguousarray(np.array(token_map_list, dtype=np.int64))

        primes_nested, primes_flat, offsets_np, num_embeddings = build_engram_primes_and_offsets(
            layer_ids=self.layer_ids,
            max_ngram_size=self.max_ngram_size,
            n_heads=self.n_heads,
            engram_vocab_size=self.engram_vocab_size,
        )
        if expected_num_embeddings is not None:
            assert num_embeddings == tuple(int(x) for x in expected_num_embeddings), (
                f"Engram table size mismatch: got {num_embeddings}, expected {expected_num_embeddings}"
            )

        self.primes: Tuple[Tuple[Tuple[int, ...], ...], ...] = primes_nested
        self.primes_3d: np.ndarray = np.ascontiguousarray(np.array(primes_nested, dtype=np.int64))  # [2, 3, 8]
        self.primes_flat: np.ndarray = primes_flat  # [2, 24]
        self.offsets: np.ndarray = offsets_np       # [2, 24]
        self.num_embeddings: Tuple[int, ...] = num_embeddings
        self.multipliers: np.ndarray = compute_hash_multipliers(
            layer_ids=self.layer_ids,
            max_ngram_size=self.max_ngram_size,
            compressed_vocab_size=self.compressed_vocab_size,
        )  # [2, 4]

        # Pre-built PyTorch CPU views for fast vectorized batch prefill
        self._token_map_t: torch.Tensor = torch.from_numpy(self.token_map)
        self._primes_3d_t: torch.Tensor = torch.from_numpy(self.primes_3d)
        self._offsets_t: torch.Tensor = torch.from_numpy(self.offsets)
        self._multipliers_t: torch.Tensor = torch.from_numpy(self.multipliers)

        # Rolling lookback state (`max_ngram_size - 1 = 3` most recent compressed token IDs, newest first)
        self._lookback: int = self.max_ngram_size - 1
        self._hist_batch: np.ndarray = np.full((1, self._lookback), self.DEAD, dtype=np.int64)
        self._pos: int = 0

    @property
    def seq_pos(self) -> int:
        return int(self._pos)

    def reset(self, batch_size: int = 1) -> None:
        self._hist_batch = np.full((int(batch_size), self._lookback), self.DEAD, dtype=np.int64)
        self._pos = 0

    def snapshot_state(self) -> V41NgramHashSnapshot:
        """Capture a bit-exact snapshot of rolling 4-token hash state prior to speculative verify."""
        return V41NgramHashSnapshot(
            hist_batch=self._hist_batch.copy(),
            pos=int(self._pos),
        )

    def rollback_to(
        self,
        snap: V41NgramHashSnapshot,
        accepted_tokens: Union[Sequence[int], np.ndarray, torch.Tensor] = (),
        token_mask: Optional[Union[Sequence[bool], np.ndarray, torch.Tensor]] = None,
    ) -> None:
        """Restore snapshot and replay ONLY `accepted_tokens` so rolling hash state is 100% bit-exact."""
        self._hist_batch = snap.hist_batch.copy()
        self._pos = int(snap.pos)

        if isinstance(accepted_tokens, torch.Tensor):
            tok_list = [int(x) for x in accepted_tokens.detach().reshape(-1).cpu().tolist()]
        elif isinstance(accepted_tokens, np.ndarray):
            tok_list = [int(x) for x in accepted_tokens.reshape(-1).tolist()]
        else:
            tok_list = [int(x) for x in accepted_tokens]

        if not tok_list:
            return

        if token_mask is not None:
            if isinstance(token_mask, torch.Tensor):
                mask_list = [bool(x) for x in token_mask.detach().reshape(-1).cpu().tolist()]
            elif isinstance(token_mask, np.ndarray):
                mask_list = [bool(x) for x in token_mask.reshape(-1).tolist()]
            else:
                mask_list = [bool(x) for x in token_mask]
        else:
            mask_list = None

        if self._hist_batch.shape[0] == 1:
            hist0 = self._hist_batch[0]
            lb = self._lookback
            tmap = self.token_map
            dead = self.DEAD
            for idx, tid in enumerate(tok_list):
                is_val = True if mask_list is None else mask_list[idx]
                c0 = int(tmap[tid]) if is_val else dead
                if lb > 1:
                    hist0[1:] = hist0[:-1]
                if lb >= 1:
                    hist0[0] = c0
                self._pos += 1
            return

        # General B > 1 fallback
        self.update_batch(accepted_tokens, token_mask=token_mask)

    def _hash_single_lookback(self, c0: int, hist_row: np.ndarray) -> np.ndarray:
        """Compute `[n_layers, n_hash_cols]` int64 hash IDs for one token given newest-first `hist_row`."""
        pad_id = self.pad_id
        dead = self.DEAD
        toks = np.empty((self.max_ngram_size,), dtype=np.int64)
        blocked = (c0 == dead)
        toks[0] = pad_id if blocked else c0
        for s in range(self._lookback):
            v = int(hist_row[s])
            if v == dead:
                blocked = True
            toks[s + 1] = pad_id if blocked else v

        # Rolling XOR over multiplied compressed IDs -> modulo per-(layer, n-gram, head) primes + offsets
        products = toks[None, :] * self.multipliers  # [n_layers, max_ngram_size]
        out = np.empty((self.n_layers, self.n_hash_cols), dtype=np.int64)
        rolling = products[:, 0].copy()
        h = self.n_heads
        for i in range(1, self.max_ngram_size):
            rolling = np.bitwise_xor(rolling, products[:, i])
            c_start = (i - 1) * h
            out[:, c_start : c_start + h] = rolling[:, None] % self.primes_3d[:, i - 1, :]
        out += self.offsets
        return out

    def peek_s1(self, tok_id: int, is_valid: bool = True) -> np.ndarray:
        """Compute `[2, 24]` int64 hash IDs for `tok_id` WITHOUT mutating rolling state."""
        c0 = int(self.token_map[int(tok_id)]) if is_valid else self.DEAD
        return self._hash_single_lookback(c0, self._hist_batch[0])

    def update_s1(self, tok_id: int, is_valid: bool = True) -> np.ndarray:
        """Incremental S=1 hash update (batch=1): returns contiguous `[2, 24]` int64 array."""
        c0 = int(self.token_map[int(tok_id)]) if is_valid else self.DEAD
        hist0 = self._hist_batch[0]
        out = self._hash_single_lookback(c0, hist0)
        # Shift newest-first history right by 1 and insert c0 at index 0
        if self._lookback > 1:
            hist0[1:] = hist0[:-1]
        if self._lookback >= 1:
            hist0[0] = c0
        self._pos += 1
        return out

    def update_batch(
        self,
        ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        token_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
    ) -> torch.Tensor:
        """Vectorized batch/prefill hash update supporting both `start_pos == 0` and chunked prefill.

        Accepts `[B, L]` or `[L]` token IDs (and optional bool `token_mask` where `False` = DEAD image span).
        Returns CPU `torch.int64` tensor of shape `[B, L, n_layers, n_hash_cols]` (`[B, L, 2, 24]`).
        """
        if isinstance(ids, torch.Tensor):
            ids_t = ids.detach().to(device="cpu", dtype=torch.int64)
        else:
            ids_t = torch.as_tensor(ids, dtype=torch.int64, device="cpu")
        if ids_t.ndim == 1:
            ids_t = ids_t.unsqueeze(0)
        assert ids_t.ndim == 2, f"Expected [B, L] or [L] token IDs, got {tuple(ids_t.shape)}"
        bsz, seqlen = int(ids_t.shape[0]), int(ids_t.shape[1])

        if self._hist_batch.shape[0] != bsz:
            if self._pos == 0:
                self._hist_batch = np.full((bsz, self._lookback), self.DEAD, dtype=np.int64)
            else:
                raise ValueError(f"Batch size changed mid-sequence: {self._hist_batch.shape[0]} -> {bsz}")

        compressed = self._token_map_t[ids_t]  # [B, L]
        if token_mask is not None:
            mask_t = (
                token_mask.detach().to(device="cpu", dtype=torch.bool)
                if isinstance(token_mask, torch.Tensor)
                else torch.as_tensor(token_mask, dtype=torch.bool, device="cpu")
            )
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(0)
            compressed = torch.where(mask_t, compressed, torch.tensor(self.DEAD, dtype=torch.int64))

        # Prepend chronological lookback history (`[oldest .. newest]` = reversed `_hist_batch`)
        if self._lookback > 0:
            prefix = torch.from_numpy(self._hist_batch[:, ::-1].copy())  # [B, lookback]
            ext = torch.cat([prefix, compressed], dim=1)                 # [B, lookback + L]
        else:
            ext = compressed

        # Exact cumulative blocking across shifts 0..max_ngram_size-1 (matches engram.py:170-175)
        blocked = torch.zeros((bsz, seqlen), dtype=torch.bool)
        toks_list: List[torch.Tensor] = []
        lb = self._lookback
        for shift in range(self.max_ngram_size):
            src = ext[:, lb - shift : lb - shift + seqlen]
            blocked = blocked | (src == self.DEAD)
            toks_list.append(torch.where(blocked, torch.tensor(self.pad_id, dtype=torch.int64), src))
        tokens = torch.stack(toks_list, dim=-1)  # [B, L, max_ngram_size]

        # Rolling XOR over multiplied ids -> mod primes + offsets
        products = tokens.unsqueeze(2) * self._multipliers_t  # [B, L, n_layers, max_ngram_size]
        rolling = products[..., 0]
        hashes: List[torch.Tensor] = []
        for i in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self._primes_3d_t[:, i - 1])
        out = torch.cat(hashes, dim=-1) + self._offsets_t  # [B, L, n_layers, n_hash_cols]

        # Update rolling newest-first history with the tail of `ext`
        if self._lookback > 0:
            tail = ext[:, -self._lookback :].numpy()
            self._hist_batch = np.ascontiguousarray(tail[:, ::-1])
        self._pos += seqlen
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: Optional[int] = None,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Drop-in compatible interface with `engram.py:NgramHashState.forward`."""
        if start_pos == 0:
            bsz = 1 if input_ids.ndim == 1 else int(input_ids.shape[0])
            self.reset(batch_size=bsz)
        return self.update_batch(input_ids, token_mask=token_mask)


# ============================================================================
# 3. EXACT SIGNED-SQRT ENGRAM GATING (FUSED TRITON S=1 + EXACT PYTORCH BATCH)
# ============================================================================

if HAS_TRITON:
    @triton.jit
    def _engram_gate_add_s1_kernel(
        h_in_ptr,       # [4, 5120] BF16
        kv_ptr,         # [25600] BF16 (key [4, 5120] followed by val [5120])
        qk_w_ptr,       # [4, 5120] FP32 (pre-multiplied q_weight * k_weight)
        h_out_ptr,      # [4, 5120] BF16 (may alias h_in_ptr!)
        token_valid,    # int32 (1 = apply gate, 0 = pass through untouched)
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        EPS: tl.constexpr,
        CLAMP_VAL: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
    ):
        """Fused 4-program S=1 Engram gating + residual add (`model.py:354-365`, 0.005 ms, CUDA-Graph-safe)."""
        c = tl.program_id(0)  # HC stream index 0..3
        h_row = h_in_ptr + c * D
        k_row = kv_ptr + c * D
        w_row = qk_w_ptr + c * D
        v_row = kv_ptr + 4 * D
        o_row = h_out_ptr + c * D

        h_sq_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        k_sq_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        dot_acc = tl.zeros((BLOCK,), dtype=tl.float32)

        for off in tl.static_range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            hv = tl.load(h_row + cols).to(tl.float32)
            kv = tl.load(k_row + cols).to(tl.float32)
            wv = tl.load(w_row + cols).to(tl.float32)
            h_sq_acc += hv * hv
            k_sq_acc += kv * kv
            dot_acc += hv * wv * kv

        h_var = tl.sum(h_sq_acc, axis=0) / D
        k_var = tl.sum(k_sq_acc, axis=0) / D
        rstd = (1.0 / tl.sqrt(h_var + EPS)) * (1.0 / tl.sqrt(k_var + EPS))
        dot = tl.sum(dot_acc, axis=0) * rstd * INV_SQRT_D

        mag = tl.sqrt(tl.maximum(tl.abs(dot), CLAMP_VAL))
        signed = tl.where(dot < 0.0, -mag, mag)
        gate = tl.where(token_valid != 0, tl.sigmoid(signed), 0.0)

        for off in tl.static_range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            hv = tl.load(h_row + cols).to(tl.float32)
            vv = tl.load(v_row + cols).to(tl.float32)
            tl.store(o_row + cols, (hv + gate * vv).to(tl.bfloat16))


def engram_gate_and_add_torch(
    h_4stream: torch.Tensor,            # [..., 4, 5120] BF16
    kv: torch.Tensor,                   # [..., 25600] BF16
    qk_weight: torch.Tensor,            # [4, 5120] FP32
    token_mask: Optional[torch.Tensor] = None,
    eps: float = RMS_NORM_EPS,
    clamp_value: float = ENGRAM_CLAMP_VALUE,
) -> torch.Tensor:
    """Exact PyTorch Engram gating & residual add (`model.py:354-365`)."""
    orig_dtype = h_4stream.dtype
    key, value = kv.split([HC_MULT * D_HIDDEN, D_HIDDEN], dim=-1)
    key_f = key.float().unflatten(-1, (HC_MULT, D_HIDDEN))
    h_f = h_4stream.float()
    rstd = torch.rsqrt(h_f.square().mean(dim=-1) + eps) * torch.rsqrt(key_f.square().mean(dim=-1) + eps)
    dot = (h_f * qk_weight * key_f).sum(dim=-1) * rstd * ENGRAM_INV_SQRT_DIM
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    if token_mask is not None:
        m = token_mask.to(device=gate.device, dtype=torch.bool)
        while m.ndim < gate.ndim:
            m = m.unsqueeze(-1)
        gate = gate.masked_fill(~m, 0.0)
    return (h_f + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(orig_dtype)


# ============================================================================
# 4. ZERO-MMAP SAFETENSORS HEADER / TAIL READER & FALLBACK LINEAR
# ============================================================================

def _parse_safetensors_header(path: Path) -> Tuple[int, Dict[str, Any]]:
    """Read ONLY the tiny JSON header of a safetensors shard (0 bytes of payload touched)."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + int(hdr_len), hdr


def _read_exact_into(fh: Any, mv: memoryview, label: str = "") -> None:
    total = len(mv)
    got = 0
    while got < total:
        n = fh.readinto(mv[got:])
        if not n:
            raise IOError(f"Short read{f' ({label})' if label else ''}: {got} != {total}")
        got += n


def _read_tensor_direct(path: Path, abs_offset: int, nbytes: int, shape: Tuple[int, ...], dtype_str: str) -> torch.Tensor:
    """Zero-mmap direct seek+read of one tensor from a safetensors shard."""
    if dtype_str not in _ST_DTYPE_MAP:
        raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} in {path}")
    dt = _ST_DTYPE_MAP[dtype_str]
    buf = torch.empty((nbytes,), dtype=torch.uint8)
    with open(path, "rb", buffering=0) as f:
        f.seek(abs_offset)
        _read_exact_into(f, memoryview(buf.numpy()), label=str(path.name))
    return buf.view(dt).view(shape)


class _FallbackFP8B32Linear(nn.Module):
    """Pure-PyTorch fallback for `[25600, 6144]` FP8 `[32, 32]` UE8M0 when `linear_shared` is absent."""

    def __init__(self, w_fp8: torch.Tensor, scale_e8m0: torch.Tensor) -> None:
        super().__init__()
        self.out_features, self.in_features = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        self.register_buffer("w_fp8", w_fp8.view(torch.float8_e4m3fn).contiguous(), persistent=False)
        self.register_buffer("sc_u8", scale_e8m0.view(torch.uint8).contiguous(), persistent=False)

    @property
    def nbytes(self) -> int:
        return self.w_fp8.numel() * self.w_fp8.element_size() + self.sc_u8.numel() * self.sc_u8.element_size()

    def _dequant_chunk(self, r0: int, r1: int, dtype: torch.dtype) -> torch.Tensor:
        wf = self.w_fp8[r0:r1].to(torch.float32).view((r1 - r0) // 32, 32, self.in_features // 32, 32)
        sc = _ue8m0_u8_to_fp32(self.sc_u8[r0 // 32 : r1 // 32])
        return (wf * sc[:, None, :, None]).reshape(r1 - r0, self.in_features).to(dtype)

    def forward_batch(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        y2d = torch.empty((x2d.size(0), self.out_features), dtype=x.dtype, device=x.device)
        chunk = 2048
        for r0 in range(0, self.out_features, chunk):
            r1 = min(self.out_features, r0 + chunk)
            y2d[:, r0:r1] = F.linear(x2d, self._dequant_chunk(r0, r1, x.dtype))
        return y2d.view(*lead, self.out_features)

    def forward_s1_into(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        y = self.forward_batch(x.reshape(1, self.in_features))
        out.view(self.out_features).copy_(y.view(self.out_features))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_batch(x)


# ============================================================================
# 5. V41EngramModule: ASYNC C++ IOCP BRIDGE + PURE-PYTHON FALLBACK + GPU GATE
# ============================================================================

class _EngramTableMeta:
    __slots__ = ("slot", "layer_id", "shard_path", "w_off", "s_off", "nrows")

    def __init__(
        self,
        slot: int,
        layer_id: int,
        shard_path: Path,
        w_off: int,
        s_off: int,
        nrows: int,
    ) -> None:
        self.slot = int(slot)
        self.layer_id = int(layer_id)
        self.shard_path = Path(shard_path)
        self.w_off = int(w_off)
        self.s_off = int(s_off)
        self.nrows = int(nrows)


class V41EngramModule:
    """DeepSeek-V4.1-Flash Engram Runtime for layers L1 (slot 0) and L14 (slot 1).

    Features:
      - Zero-RAM loading of `q_weight`, `k_weight`, `wkv.weight`, `wkv.scale` from Engram shards
        (`model-00047/48-of-00048.safetensors`), with pre-multiplied `qk_weight [4, 5120]` FP32.
      - `wkv [25600, 6144]` wrapped in `FastFP8LinearV8` (`[32, 32]` UE8M0) or `FastINT4G128LinearV8`.
      - Async S=1 pipeline: `prefetch_s1(tok_seq, input_id)` triggers C++ Windows IOCP NVMe fetch into
        mapped/pinned host `[2, 6144]` BF16 buffers BEFORE L0 starts; `apply_layer_s1(slot, tok_seq, h)`
        waits lock-free, H2D-copies 12 KiB, projects via `wkv`, and fuses signed-sqrt gating + residual add.
      - Batched prefill `apply_layer_batch(slot, ids_Sx24, h_4stream)` + pure-Python fallback when
        `native_bridge` is `None`.
    """

    def __init__(
        self,
        tokenizer_or_path: Any,
        shard_index: Optional[Any] = None,
        engram_dir: Optional[Union[str, Path]] = None,
        shard_paths: Optional[Sequence[Union[str, Path]]] = None,
        device: Union[str, torch.device] = "cuda",
        wkv_mode: str = "fp8",
        native_bridge: Optional[Any] = None,
        cache_mb: int = 128,
        use_direct_io: bool = True,
        hash_state: Optional[V41NgramHashState] = None,
        expected_compressed_vocab_size: Optional[int] = ENGRAM_COMPRESSED_VOCAB_SIZE,
        expected_num_embeddings: Optional[Tuple[int, ...]] = ENGRAM_NUM_EMBEDDINGS,
    ) -> None:
        self.device: torch.device = torch.device(device)
        self.wkv_mode: str = str(wkv_mode).lower().strip()
        if self.wkv_mode not in ("fp8", "int4"):
            raise ValueError(f"wkv_mode must be 'fp8' or 'int4', got {wkv_mode!r}")

        self.hash_state: V41NgramHashState = (
            hash_state
            if hash_state is not None
            else V41NgramHashState(
                tokenizer_or_path,
                expected_compressed_vocab_size=expected_compressed_vocab_size,
                expected_num_embeddings=expected_num_embeddings,
            )
        )
        self.native_bridge: Optional[Any] = native_bridge
        self._iocp_active: bool = False
        self._closed: bool = False

        # Resolve per-slot shard paths & load ONLY the 4 tiny tail tensors per shard (0 bytes of embed tables!)
        self.tables: List[_EngramTableMeta] = []
        self.qk_weights: List[torch.Tensor] = []  # 2 x [4, 5120] FP32 (pre-multiplied q_weight * k_weight)
        self.wkv_layers: List[nn.Module] = []     # 2 x [25600, 6144] FP8 [32,32] or INT4-g128

        self._load_shards_and_weights(
            shard_index=shard_index,
            engram_dir=engram_dir,
            shard_paths=shard_paths,
        )

        # Pinned/mapped host S=1 staging buffer `[2, 6144]` BF16 (24 KiB = 12 KiB/layer!)
        pin = self.device.type == "cuda"
        self._host_emb_s1: torch.Tensor = torch.zeros(
            (ENGRAM_NUM_SLOTS, ENGRAM_EMBED_FLAT_DIM), dtype=torch.bfloat16, device="cpu", pin_memory=pin
        )
        # Static GPU S=1 receive buffer (`12 KiB`) & `wkv` output buffer (`50 KiB`)
        self._gpu_emb_s1: torch.Tensor = torch.empty(
            (ENGRAM_EMBED_FLAT_DIM,), dtype=torch.bfloat16, device=self.device
        )
        self._gpu_kv_s1: torch.Tensor = torch.empty(
            (ENGRAM_WKV_OUT,), dtype=torch.bfloat16, device=self.device
        )

        # Pending S=1 state (for pure-Python fallback & token validity tracking)
        self._pending_s1_tok_seq: int = -1
        self._pending_s1_ids: Optional[np.ndarray] = None
        self._pending_s1_valid: bool = True
        self._py_fetched_slot: List[int] = [-1, -1]
        self._py_fhs: List[Optional[Any]] = [None, None]
        self._py_lock = threading.Lock()

        # Reusable CPU int64 tensor buffer `[2, 24]` for zero-alloc C++ `native_bridge.engram_prefetch_s1`
        self._ids_s1_t: torch.Tensor = torch.zeros((ENGRAM_NUM_SLOTS, ENGRAM_N_HASH_COLS), dtype=torch.int64)
        self._c_ids_l1 = (ctypes.c_int64 * ENGRAM_N_HASH_COLS)()
        self._c_ids_l14 = (ctypes.c_int64 * ENGRAM_N_HASH_COLS)()
        self._c_stats6 = (ctypes.c_int64 * 6)()

        # Optional in-memory row overrides for read-only live interpretability experiments (0 bytes modified on disk).
        # None when inactive -> zero overhead on normal inference.
        self._row_overrides: Optional[Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]] = None

        # Pure-Python fallback telemetry
        self._py_rows_req: int = 0
        self._py_nvme_reads: int = 0
        self._py_nvme_bytes: int = 0

        if self.native_bridge is not None:
            self._init_native_iocp(cache_mb=int(cache_mb), use_direct_io=bool(use_direct_io))

        atexit.register(self.close)

    # ------------------------------------------------------------------
    # Zero-RAM shard discovery & weight loading
    # ------------------------------------------------------------------
    def _wrap_wkv(self, w_fp8_cpu: torch.Tensor, w_scale_cpu: torch.Tensor) -> nn.Module:
        if self.wkv_mode == "int4":
            if FastINT4G128LinearV8 is None:
                raise RuntimeError("FastINT4G128LinearV8 unavailable; cannot build INT4 engram wkv")
            return FastINT4G128LinearV8.from_fp8(
                w_fp8_cpu,
                w_scale_cpu,
                n_groups=1,
                symmetric=False,
                device=self.device,
                block_n=32,
                num_warps=4,
            )
        w_dev = w_fp8_cpu.to(device=self.device)
        s_dev = w_scale_cpu.to(device=self.device)
        if FastFP8LinearV8 is not None:
            return FastFP8LinearV8(w_dev, s_dev, n_groups=1, block_n=32, num_warps=4)
        return _FallbackFP8B32Linear(w_dev, s_dev)

    def _load_shards_and_weights(
        self,
        shard_index: Optional[Any],
        engram_dir: Optional[Union[str, Path]],
        shard_paths: Optional[Sequence[Union[str, Path]]],
    ) -> None:
        resolved_paths: Optional[List[Path]] = None
        if shard_paths is not None:
            if len(shard_paths) != ENGRAM_NUM_SLOTS:
                raise ValueError(f"Expected {ENGRAM_NUM_SLOTS} Engram shard paths, got {len(shard_paths)}")
            resolved_paths = [Path(p) for p in shard_paths]
        elif shard_index is None and engram_dir is not None:
            edir = Path(engram_dir)
            resolved_paths = [edir / name for name in _ENGRAM_DEFAULT_SHARD_NAMES]

        if shard_index is None and resolved_paths is None:
            raise ValueError("Must provide one of `shard_index`, `engram_dir`, or `shard_paths`")

        for slot, li in enumerate(ENGRAM_LAYER_IDS):
            pfx = f"layers.{li}.engram"
            k_ew = f"{pfx}.embed.weight"
            k_es = f"{pfx}.embed.scale"
            k_qw = f"{pfx}.q_weight"
            k_kw = f"{pfx}.k_weight"
            k_ww = f"{pfx}.wkv.weight"
            k_ws = f"{pfx}.wkv.scale"

            if shard_index is not None:
                p_w, w_off, w_shape, _, _ = shard_index.get_tensor_file_offset(k_ew)
                p_s, s_off, s_shape, _, _ = shard_index.get_tensor_file_offset(k_es)
                assert p_w == p_s, f"Engram embed weight/scale split across shards: {p_w} vs {p_s}"
                nrows = int(w_shape[0])
                assert int(s_shape[0]) == nrows and int(w_shape[1]) == ENGRAM_HEAD_DIM and int(s_shape[1]) == ENGRAM_SCALE_COLS
                q_w = shard_index.read_tensor(k_qw)
                k_w = shard_index.read_tensor(k_kw)
                wkv_w = shard_index.read_tensor(k_ww)
                wkv_s = shard_index.read_tensor(k_ws)
                shard_p = Path(p_w)
            else:
                assert resolved_paths is not None
                shard_p = resolved_paths[slot]
                if not shard_p.is_file():
                    raise FileNotFoundError(f"Engram shard not found: {shard_p}")
                data_start, hdr = _parse_safetensors_header(shard_p)
                ew_info = hdr[k_ew]
                es_info = hdr[k_es]
                w_off = data_start + int(ew_info["data_offsets"][0])
                s_off = data_start + int(es_info["data_offsets"][0])
                nrows = int(ew_info["shape"][0])
                assert int(es_info["shape"][0]) == nrows
                assert int(ew_info["shape"][1]) == ENGRAM_HEAD_DIM and int(es_info["shape"][1]) == ENGRAM_SCALE_COLS

                def _rd(key: str) -> torch.Tensor:
                    info = hdr[key]
                    off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                    shp = tuple(int(d) for d in info["shape"])
                    return _read_tensor_direct(shard_p, data_start + off0, off1 - off0, shp, str(info["dtype"]))

                q_w = _rd(k_qw)
                k_w = _rd(k_kw)
                wkv_w = _rd(k_ww)
                wkv_s = _rd(k_ws)

            self.tables.append(_EngramTableMeta(slot=slot, layer_id=li, shard_path=shard_p, w_off=w_off, s_off=s_off, nrows=nrows))
            # Pre-multiply q_weight * k_weight once in FP32 (`[4, 5120]`, 80 KiB/layer)
            qk_w = (q_w.float() * k_w.float()).to(device=self.device, dtype=torch.float32).contiguous()
            assert qk_w.shape == (HC_MULT, D_HIDDEN), f"Unexpected qk_weight shape: {tuple(qk_w.shape)}"
            self.qk_weights.append(qk_w)
            self.wkv_layers.append(self._wrap_wkv(wkv_w, wkv_s))

    # ------------------------------------------------------------------
    # Native C++ IOCP Bridge Adapter (`native_bridge.engram_*` or `.lib.em_engram_*`)
    # ------------------------------------------------------------------
    def _init_native_iocp(self, cache_mb: int, use_direct_io: bool) -> None:
        nb = self.native_bridge
        assert nb is not None
        t0, t1 = self.tables[0], self.tables[1]

        if hasattr(nb, "engram_init"):
            rc = nb.engram_init(
                str(t0.shard_path), t0.w_off, t0.s_off, t0.nrows,
                str(t1.shard_path), t1.w_off, t1.s_off, t1.nrows,
                cache_mb,
                use_direct_io,
            )
            if rc is not None and int(rc) != 0:
                raise RuntimeError(f"native_bridge.engram_init failed rc={rc}")
            self._iocp_active = True
            return

        lib = getattr(nb, "lib", None)
        if lib is not None and hasattr(lib, "em_engram_init"):
            c_u64 = ctypes.c_uint64
            c_i = ctypes.c_int
            c_i64p = ctypes.POINTER(ctypes.c_int64)
            c_vp = ctypes.c_void_p

            lib.em_engram_init.argtypes = [
                ctypes.c_char_p, c_u64, c_u64, c_u64,
                ctypes.c_char_p, c_u64, c_u64, c_u64,
                c_i, c_i,
            ]
            lib.em_engram_init.restype = c_i
            lib.em_engram_prefetch_s1.argtypes = [c_u64, c_i64p, c_vp, c_i64p, c_vp]
            lib.em_engram_prefetch_s1.restype = c_i
            lib.em_engram_wait_s1.argtypes = [c_i, c_u64]
            lib.em_engram_wait_s1.restype = c_i
            lib.em_engram_fetch_batch.argtypes = [c_i, c_i64p, c_i, c_vp]
            lib.em_engram_fetch_batch.restype = c_i
            lib.em_engram_get_stats.argtypes = [c_i64p]
            lib.em_engram_get_stats.restype = None
            lib.em_engram_shutdown.argtypes = []
            lib.em_engram_shutdown.restype = None

            rc = int(
                lib.em_engram_init(
                    str(t0.shard_path).encode("utf-8"), t0.w_off, t0.s_off, t0.nrows,
                    str(t1.shard_path).encode("utf-8"), t1.w_off, t1.s_off, t1.nrows,
                    int(cache_mb),
                    1 if use_direct_io else 0,
                )
            )
            if rc != 0:
                raise RuntimeError(f"em_engram_init failed rc={rc}")
            self._iocp_active = True
            return

        raise AttributeError("Provided native_bridge exposes neither `engram_init` nor `lib.em_engram_init`")

    def _native_prefetch_s1(self, tok_seq: int, ids_2x24: np.ndarray) -> None:
        nb = self.native_bridge
        assert nb is not None and self._iocp_active
        ids_c = np.ascontiguousarray(ids_2x24, dtype=np.int64)
        self._ids_s1_t.copy_(torch.from_numpy(ids_c))

        if hasattr(nb, "engram_prefetch_s1"):
            rc = nb.engram_prefetch_s1(
                int(tok_seq),
                self._ids_s1_t[0],
                self._host_emb_s1[0],
                self._ids_s1_t[1],
                self._host_emb_s1[1],
            )
            if isinstance(rc, int) and rc != 0:
                raise RuntimeError(f"native_bridge.engram_prefetch_s1 failed rc={rc}")
            return

        lib = nb.lib
        ctypes.memmove(self._c_ids_l1, ids_c[0].ctypes.data, ENGRAM_N_HASH_COLS * 8)
        ctypes.memmove(self._c_ids_l14, ids_c[1].ctypes.data, ENGRAM_N_HASH_COLS * 8)
        rc = int(
            lib.em_engram_prefetch_s1(
                int(tok_seq),
                self._c_ids_l1,
                ctypes.c_void_p(int(self._host_emb_s1[0].data_ptr())),
                self._c_ids_l14,
                ctypes.c_void_p(int(self._host_emb_s1[1].data_ptr())),
            )
        )
        if rc != 0:
            raise RuntimeError(f"em_engram_prefetch_s1 failed rc={rc}")

    def _native_wait_s1(self, slot: int, tok_seq: int) -> None:
        nb = self.native_bridge
        assert nb is not None and self._iocp_active
        if hasattr(nb, "engram_wait_s1"):
            rc = nb.engram_wait_s1(int(slot), int(tok_seq))
            if isinstance(rc, int) and rc != 0:
                raise RuntimeError(f"native_bridge.engram_wait_s1(slot={slot}, tok={tok_seq}) failed rc={rc}")
            return
        rc = int(nb.lib.em_engram_wait_s1(int(slot), int(tok_seq)))
        if rc != 0:
            raise RuntimeError(f"em_engram_wait_s1(slot={slot}, tok={tok_seq}) failed rc={rc}")

    def _native_fetch_batch(self, slot: int, ids_Sx24: np.ndarray, dst_bf16: torch.Tensor) -> None:
        nb = self.native_bridge
        assert nb is not None and self._iocp_active
        ids_c = np.ascontiguousarray(ids_Sx24, dtype=np.int64)
        S = int(ids_c.shape[0])
        ids_t = torch.from_numpy(ids_c)

        if hasattr(nb, "engram_fetch_batch"):
            sig = inspect.signature(nb.engram_fetch_batch)
            n_params = len(sig.parameters)
            if n_params >= 4:
                res = nb.engram_fetch_batch(int(slot), ids_t, S, dst_bf16)
            else:
                res = nb.engram_fetch_batch(int(slot), ids_t, dst_bf16)
            if isinstance(res, int) and res != 0:
                raise RuntimeError(f"native_bridge.engram_fetch_batch failed rc={res}")
            elif isinstance(res, torch.Tensor) and res.data_ptr() != dst_bf16.data_ptr():
                dst_bf16.copy_(res)
            return

        c_ptr = ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        rc = int(nb.lib.em_engram_fetch_batch(int(slot), c_ptr, S, ctypes.c_void_p(int(dst_bf16.data_ptr()))))
        if rc != 0:
            raise RuntimeError(f"em_engram_fetch_batch failed rc={rc}")

    # ------------------------------------------------------------------
    # Zero-RAM Pure-Python File-Read Fallback (works without any DLL!)
    # ------------------------------------------------------------------
    def _get_py_fh(self, slot: int) -> Any:
        fh = self._py_fhs[slot]
        if fh is None or fh.closed:
            fh = open(self.tables[slot].shard_path, "rb", buffering=0)
            self._py_fhs[slot] = fh
        return fh

    def _py_fetch_rows_into(self, slot: int, row_ids_flat: np.ndarray, dst_bf16_rows: torch.Tensor) -> None:
        """Read & exact-dequantize FP8+UE8M0 rows directly from NVMe into `dst_bf16_rows [M, 256]` BF16.

        Deduplicates identical row IDs and reads in ascending offset order for optimal disk locality.
        Exact match to `model.py:317-320`.
        """
        tbl = self.tables[slot]
        M = int(row_ids_flat.size)
        self._py_rows_req += M
        if M == 0:
            return

        dst_2d = dst_bf16_rows.view(M, ENGRAM_HEAD_DIM)
        valid_mask = (row_ids_flat >= 0) & (row_ids_flat < tbl.nrows)
        if not bool(valid_mask.all()):
            dst_2d.zero_()
        valid_pos = np.nonzero(valid_mask)[0]
        if valid_pos.size == 0:
            return

        valid_rids = row_ids_flat[valid_pos]
        uniq_rids, inv = np.unique(valid_rids, return_inverse=True)  # sorted ascending!
        n_uniq = int(uniq_rids.size)

        w_raw = bytearray(n_uniq * ENGRAM_HEAD_DIM)
        s_raw = bytearray(n_uniq * ENGRAM_SCALE_COLS)
        w_mv = memoryview(w_raw)
        s_mv = memoryview(s_raw)

        with self._py_lock:
            fh = self._get_py_fh(slot)
            for idx, rid_val in enumerate(uniq_rids):
                rid = int(rid_val)
                fh.seek(tbl.w_off + rid * ENGRAM_HEAD_DIM)
                _read_exact_into(fh, w_mv[idx * ENGRAM_HEAD_DIM : (idx + 1) * ENGRAM_HEAD_DIM], label="engram_w")
                fh.seek(tbl.s_off + rid * ENGRAM_SCALE_COLS)
                _read_exact_into(fh, s_mv[idx * ENGRAM_SCALE_COLS : (idx + 1) * ENGRAM_SCALE_COLS], label="engram_s")
            self._py_nvme_reads += 2 * n_uniq
            self._py_nvme_bytes += n_uniq * (ENGRAM_HEAD_DIM + ENGRAM_SCALE_COLS)

        # Exact V4.1 FP8 E4M3FN x UE8M0 block-32 -> BF16 dequantization (`model.py:319-320`)
        w_t = torch.frombuffer(w_raw, dtype=torch.uint8).view(torch.float8_e4m3fn).view(n_uniq, ENGRAM_SCALE_COLS, ENGRAM_BLOCK_SIZE)
        s_t = _ue8m0_u8_to_fp32(torch.frombuffer(s_raw, dtype=torch.uint8)).view(n_uniq, ENGRAM_SCALE_COLS, 1)
        deq_uniq = (w_t.float() * s_t.float()).reshape(n_uniq, ENGRAM_HEAD_DIM).to(torch.bfloat16)

        if n_uniq == M and bool(valid_mask.all()) and np.array_equal(inv, np.arange(M)):
            dst_2d.copy_(deq_uniq)
        else:
            inv_t = torch.from_numpy(inv.astype(np.int64, copy=False))
            pos_t = torch.from_numpy(valid_pos.astype(np.int64, copy=False))
            dst_2d.index_copy_(0, pos_t, deq_uniq.index_select(0, inv_t))

    # ------------------------------------------------------------------
    # Public Runtime API (Decode S=1 & Prefill Batch)
    # ------------------------------------------------------------------
    def reset(self, batch_size: int = 1) -> None:
        self.hash_state.reset(batch_size=batch_size)
        self._pending_s1_tok_seq = -1
        self._pending_s1_ids = None
        self._pending_s1_valid = True
        self._py_fetched_slot = [-1, -1]

    def snapshot_state(self) -> V41NgramHashSnapshot:
        """Snapshot rolling Engram N-gram hash state prior to speculative verify."""
        return self.hash_state.snapshot_state()

    def rollback_to(
        self,
        snap: V41NgramHashSnapshot,
        accepted_tokens: Union[Sequence[int], np.ndarray, torch.Tensor] = (),
        token_mask: Optional[Union[Sequence[bool], np.ndarray, torch.Tensor]] = None,
    ) -> None:
        """Rollback rolling Engram N-gram hash state to `snap` + `accepted_tokens`."""
        self.hash_state.rollback_to(snap, accepted_tokens=accepted_tokens, token_mask=token_mask)
        self._pending_s1_tok_seq = -1
        self._pending_s1_ids = None
        self._py_fetched_slot = [-1, -1]

    def prefetch_s1(self, tok_seq: int, input_id: int, is_valid: bool = True) -> np.ndarray:
        """Compute `[2, 24]` hash IDs for `input_id` and launch async NVMe prefetch BEFORE L0 starts.

        Populates mapped/pinned host `self._host_emb_s1[0..1]` (`[2, 6144]` BF16 = 24 KiB).
        Returns the `[2, 24]` int64 hash IDs.
        """
        ids = self.hash_state.update_s1(int(input_id), is_valid=bool(is_valid))
        self._pending_s1_tok_seq = int(tok_seq)
        self._pending_s1_ids = ids
        self._pending_s1_valid = bool(is_valid)
        self._py_fetched_slot = [-1, -1]

        if self._iocp_active:
            self._native_prefetch_s1(int(tok_seq), ids)
        return ids

    def set_row_overrides(
        self, overrides: Optional[Sequence[Tuple[int, int, torch.Tensor]]]
    ) -> int:
        """Install in-memory `(slot, row_id, vec_bf16[256])` overrides (0 bytes touched on disk).

        Pass `None` or an empty sequence to clear overrides and restore zero-overhead execution.
        """
        if not overrides:
            self._row_overrides = None
            return 0
        d0: Dict[int, torch.Tensor] = {}
        d1: Dict[int, torch.Tensor] = {}
        for slot, row_id, vec in overrides:
            sl_i = int(slot)
            if sl_i not in (0, 1):
                continue
            vt = vec.detach().to(device="cpu", dtype=torch.bfloat16).reshape(ENGRAM_HEAD_DIM).contiguous().clone()
            (d0 if sl_i == 0 else d1)[int(row_id)] = vt
        if not d0 and not d1:
            self._row_overrides = None
            return 0
        self._row_overrides = (d0, d1)
        return len(d0) + len(d1)

    def clear_row_overrides(self) -> None:
        self._row_overrides = None

    def _apply_s1_row_overrides(self, slot_i: int) -> None:
        ov_pair = self._row_overrides
        if ov_pair is None or self._pending_s1_ids is None:
            return
        ov = ov_pair[slot_i]
        if not ov:
            return
        row_ids = self._pending_s1_ids[slot_i].reshape(-1)
        dst = self._host_emb_s1[slot_i].view(ENGRAM_N_HASH_COLS, ENGRAM_HEAD_DIM)
        for h_i in range(ENGRAM_N_HASH_COLS):
            rep = ov.get(int(row_ids[h_i]))
            if rep is not None:
                dst[h_i].copy_(rep)

    def prepare_host_s1(self, slot: int, tok_seq: int, token_valid: Optional[bool] = None) -> bool:
        """Wait for prefetched Engram host rows for `slot` (0=L1, 1=L14) without launching GPU ops."""
        slot_i = int(slot)
        if self._iocp_active:
            self._native_wait_s1(slot_i, int(tok_seq))
        else:
            if self._pending_s1_ids is None or self._pending_s1_tok_seq != int(tok_seq):
                raise RuntimeError(
                    f"prefetch_s1(tok_seq={tok_seq}) must be called before apply_layer_s1(slot={slot_i})"
                )
            if self._py_fetched_slot[slot_i] != int(tok_seq):
                self._py_fetch_rows_into(
                    slot_i,
                    self._pending_s1_ids[slot_i].reshape(-1),
                    self._host_emb_s1[slot_i].view(ENGRAM_N_HASH_COLS, ENGRAM_HEAD_DIM),
                )
                self._py_fetched_slot[slot_i] = int(tok_seq)
        if self._row_overrides is not None:
            self._apply_s1_row_overrides(slot_i)
        return self._pending_s1_valid if token_valid is None else bool(token_valid)

    def run_gpu_s1_for_graph(self, slot: int, h_4stream: torch.Tensor) -> None:
        """CUDA-Graph-capturable GPU body of Engram S=1 (`wkv` + fused signed-sqrt gate, `is_val=1`, inplace)."""
        slot_i = int(slot)
        self.wkv_layers[slot_i].forward_s1_into(self._gpu_emb_s1, self._gpu_kv_s1)  # type: ignore[operator]
        h_2d = h_4stream.view(HC_MULT, D_HIDDEN)
        _engram_gate_add_s1_kernel[(HC_MULT,)](
            h_2d,
            self._gpu_kv_s1,
            self.qk_weights[slot_i],
            h_2d,
            1,
            D=D_HIDDEN,
            BLOCK=1024,
            EPS=RMS_NORM_EPS,
            CLAMP_VAL=ENGRAM_CLAMP_VALUE,
            INV_SQRT_D=ENGRAM_INV_SQRT_DIM,
            num_warps=4,
        )

    def apply_layer_s1(
        self,
        slot: int,
        tok_seq: int,
        h_4stream: torch.Tensor,            # [4, 5120] or [1, 1, 4, 5120] BF16
        token_valid: Optional[bool] = None,
        inplace: bool = False,
    ) -> torch.Tensor:
        """Wait for prefetched Engram rows for `slot` (0=L1, 1=L14), H2D 12 KiB, project `wkv`,
        and apply exact signed-sqrt gating + residual add to 4-stream `h_4stream`.
        """
        slot_i = int(slot)
        if slot_i not in (0, 1):
            raise ValueError(f"slot must be 0 (L1) or 1 (L14), got {slot}")
        orig_shape = h_4stream.shape
        assert h_4stream.numel() == HC_MULT * D_HIDDEN, f"Expected 4x5120 S=1 stream, got {tuple(orig_shape)}"

        if self._iocp_active:
            self._native_wait_s1(slot_i, int(tok_seq))
        else:
            if self._pending_s1_ids is None or self._pending_s1_tok_seq != int(tok_seq):
                raise RuntimeError(
                    f"prefetch_s1(tok_seq={tok_seq}) must be called before apply_layer_s1(slot={slot_i})"
                )
            if self._py_fetched_slot[slot_i] != int(tok_seq):
                self._py_fetch_rows_into(
                    slot_i,
                    self._pending_s1_ids[slot_i].reshape(-1),
                    self._host_emb_s1[slot_i].view(ENGRAM_N_HASH_COLS, ENGRAM_HEAD_DIM),
                )
                self._py_fetched_slot[slot_i] = int(tok_seq)

        if self._row_overrides is not None:
            self._apply_s1_row_overrides(slot_i)
        is_val = self._pending_s1_valid if token_valid is None else bool(token_valid)

        # H2D 12 KiB (`6144` BF16) -> `wkv` (`[25600, 6144]`) -> fused signed-sqrt gate + residual add
        self._gpu_emb_s1.copy_(self._host_emb_s1[slot_i], non_blocking=(self.device.type == "cuda"))
        if self.device.type == "cuda":
            self.wkv_layers[slot_i].forward_s1_into(self._gpu_emb_s1, self._gpu_kv_s1)  # type: ignore[operator]
        else:
            kv_cpu = self.wkv_layers[slot_i].forward_batch(self._gpu_emb_s1.view(1, 1, ENGRAM_WKV_IN))  # type: ignore[operator]
            self._gpu_kv_s1.copy_(kv_cpu.view(ENGRAM_WKV_OUT))

        if HAS_TRITON and h_4stream.is_cuda and h_4stream.dtype == torch.bfloat16:
            h_in_2d = h_4stream.contiguous().view(HC_MULT, D_HIDDEN)
            h_out = h_4stream if (inplace and h_4stream.is_contiguous()) else torch.empty_like(h_4stream)
            h_out_2d = h_out.view(HC_MULT, D_HIDDEN)
            _engram_gate_add_s1_kernel[(HC_MULT,)](
                h_in_2d,
                self._gpu_kv_s1,
                self.qk_weights[slot_i],
                h_out_2d,
                1 if is_val else 0,
                D=D_HIDDEN,
                BLOCK=1024,
                EPS=RMS_NORM_EPS,
                CLAMP_VAL=ENGRAM_CLAMP_VALUE,
                INV_SQRT_D=ENGRAM_INV_SQRT_DIM,
                num_warps=4,
            )
            if inplace and h_out.data_ptr() != h_4stream.data_ptr():
                h_4stream.copy_(h_out)
                return h_4stream
            return h_out

        # Exact PyTorch path (CPU or non-BF16)
        mask_t = None if is_val else torch.tensor(False, dtype=torch.bool, device=h_4stream.device)
        out = engram_gate_and_add_torch(
            h_4stream.view(HC_MULT, D_HIDDEN),
            self._gpu_kv_s1,
            self.qk_weights[slot_i],
            token_mask=mask_t,
        ).view(orig_shape)
        if inplace:
            h_4stream.copy_(out)
            return h_4stream
        return out

    def apply_for_layer_id_s1(
        self,
        layer_id: int,
        tok_seq: int,
        h_4stream: torch.Tensor,
        token_valid: Optional[bool] = None,
        inplace: bool = False,
    ) -> torch.Tensor:
        """Convenience wrapper accepting `layer_id` in `(1, 14)` instead of slot `(0, 1)`."""
        if layer_id not in ENGRAM_LAYER_TO_SLOT:
            raise ValueError(f"Layer {layer_id} is not an Engram layer (expected {ENGRAM_LAYER_IDS})")
        return self.apply_layer_s1(
            ENGRAM_LAYER_TO_SLOT[layer_id], tok_seq, h_4stream, token_valid=token_valid, inplace=inplace
        )

    def fetch_embeddings_batch(
        self,
        slot: int,
        ids_Sx24: Union[torch.Tensor, np.ndarray],
    ) -> torch.Tensor:
        """Fetch & dequantize `[..., 24]` hash IDs -> CPU BF16 `[..., 6144]` embeddings."""
        slot_i = int(slot)
        if slot_i not in (0, 1):
            raise ValueError(f"slot must be 0 (L1) or 1 (L14), got {slot}")
        ids_np = (
            ids_Sx24.detach().to(device="cpu", dtype=torch.int64).numpy()
            if isinstance(ids_Sx24, torch.Tensor)
            else np.asarray(ids_Sx24, dtype=np.int64)
        )
        assert ids_np.shape[-1] == ENGRAM_N_HASH_COLS, f"Expected last dim 24, got {ids_np.shape}"
        lead_shape = ids_np.shape[:-1]
        S = int(ids_np.size // ENGRAM_N_HASH_COLS)
        if S == 0:
            return torch.empty((*lead_shape, ENGRAM_EMBED_FLAT_DIM), dtype=torch.bfloat16, device="cpu")

        ids_2d = np.ascontiguousarray(ids_np.reshape(S, ENGRAM_N_HASH_COLS), dtype=np.int64)
        out_cpu = torch.empty((S, ENGRAM_EMBED_FLAT_DIM), dtype=torch.bfloat16, device="cpu")

        if self._iocp_active:
            self._native_fetch_batch(slot_i, ids_2d, out_cpu)
        else:
            self._py_fetch_rows_into(
                slot_i,
                ids_2d.reshape(-1),
                out_cpu.view(S * ENGRAM_N_HASH_COLS, ENGRAM_HEAD_DIM),
            )
        if self._row_overrides is not None:
            ov = self._row_overrides[slot_i]
            if ov:
                dst = out_cpu.view(S, ENGRAM_N_HASH_COLS, ENGRAM_HEAD_DIM)
                ids_list = ids_2d.tolist()
                for s_i, row_ids in enumerate(ids_list):
                    for h_i, rid in enumerate(row_ids):
                        rep = ov.get(rid)
                        if rep is not None:
                            dst[s_i, h_i].copy_(rep)
        return out_cpu.view(*lead_shape, ENGRAM_EMBED_FLAT_DIM)

    def apply_layer_batch(
        self,
        slot: int,
        ids_Sx24: Union[torch.Tensor, np.ndarray],
        h_4stream: torch.Tensor,            # [B, S, 4, 5120] or [S, 4, 5120] BF16
        token_mask: Optional[torch.Tensor] = None,
        token_chunk: int = 256,
        prefetched_emb_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact batched prefill Engram application for `slot` (0=L1, 1=L14).

        Fetches embeddings in bounded chunks (`token_chunk=256` -> ~13 MiB temp VRAM per chunk),
        projects via `wkv`, and applies exact signed-sqrt gating + residual add.
        When `prefetched_emb_cpu` (`[..., 6144]` BF16) is provided (e.g., from async background
        prefetch launched before L0), skips synchronous NVMe fetch completely!
        """
        slot_i = int(slot)
        if slot_i not in (0, 1):
            raise ValueError(f"slot must be 0 (L1) or 1 (L14), got {slot}")

        orig_shape = h_4stream.shape
        assert orig_shape[-2:] == (HC_MULT, D_HIDDEN), f"Expected [..., 4, 5120], got {tuple(orig_shape)}"
        lead_shape = orig_shape[:-2]
        n_tok = int(math.prod(lead_shape))
        if n_tok == 0:
            return h_4stream

        h_flat = h_4stream.reshape(n_tok, HC_MULT, D_HIDDEN)
        mask_flat = token_mask.reshape(n_tok) if token_mask is not None else None
        out_flat = torch.empty_like(h_flat)

        wkv_mod = self.wkv_layers[slot_i]
        qk_w = self.qk_weights[slot_i]
        if prefetched_emb_cpu is not None:
            pf_flat = prefetched_emb_cpu.reshape(n_tok, ENGRAM_EMBED_FLAT_DIM)
            for s0 in range(0, n_tok, int(token_chunk)):
                s1 = min(n_tok, s0 + int(token_chunk))
                emb_dev = pf_flat[s0:s1].to(device=h_4stream.device, dtype=h_4stream.dtype, non_blocking=(self.device.type == "cuda"))
                kv = wkv_mod.forward_batch(emb_dev)  # type: ignore[operator]
                m_blk = mask_flat[s0:s1] if mask_flat is not None else None
                out_flat[s0:s1] = engram_gate_and_add_torch(h_flat[s0:s1], kv, qk_w, token_mask=m_blk)
            return out_flat.view(orig_shape)

        ids_np = (
            ids_Sx24.detach().to(device="cpu", dtype=torch.int64).numpy()
            if isinstance(ids_Sx24, torch.Tensor)
            else np.asarray(ids_Sx24, dtype=np.int64)
        )
        assert ids_np.shape[-1] == ENGRAM_N_HASH_COLS, f"Expected [..., 24] hash IDs, got {ids_np.shape}"
        ids_2d = np.ascontiguousarray(ids_np.reshape(n_tok, ENGRAM_N_HASH_COLS), dtype=np.int64)

        for s0 in range(0, n_tok, int(token_chunk)):
            s1 = min(n_tok, s0 + int(token_chunk))
            emb_cpu = self.fetch_embeddings_batch(slot_i, ids_2d[s0:s1])  # [sc, 6144] BF16
            emb_dev = emb_cpu.to(device=h_4stream.device, dtype=h_4stream.dtype, non_blocking=(self.device.type == "cuda"))
            kv = wkv_mod.forward_batch(emb_dev)  # type: ignore[operator]
            m_blk = mask_flat[s0:s1] if mask_flat is not None else None
            out_flat[s0:s1] = engram_gate_and_add_torch(h_flat[s0:s1], kv, qk_w, token_mask=m_blk)

        return out_flat.view(orig_shape)

    # ------------------------------------------------------------------
    # Telemetry & cleanup
    # ------------------------------------------------------------------
    def get_stats(self) -> Dict[str, int]:
        if self._iocp_active and self.native_bridge is not None:
            nb = self.native_bridge
            if hasattr(nb, "engram_get_stats"):
                res = nb.engram_get_stats()
                if isinstance(res, dict):
                    return {str(k): int(v) for k, v in res.items()}
                arr = list(res)
            else:
                nb.lib.em_engram_get_stats(self._c_stats6)
                arr = [int(self._c_stats6[i]) for i in range(6)]
            return {
                "rows_requested": int(arr[0]),
                "cache_hits": int(arr[1]),
                "nvme_reads": int(arr[2]),
                "nvme_bytes": int(arr[3]),
                "wait_us_total": int(arr[4]),
                "io_errors": int(arr[5]),
            }
        return {
            "rows_requested": int(self._py_rows_req),
            "cache_hits": 0,
            "nvme_reads": int(self._py_nvme_reads),
            "nvme_bytes": int(self._py_nvme_bytes),
            "wait_us_total": 0,
            "io_errors": 0,
        }

    def gpu_nbytes(self) -> int:
        tot = self._gpu_emb_s1.numel() * self._gpu_emb_s1.element_size()
        tot += self._gpu_kv_s1.numel() * self._gpu_kv_s1.element_size()
        for qk in self.qk_weights:
            tot += qk.numel() * qk.element_size()
        for mod in self.wkv_layers:
            if hasattr(mod, "nbytes"):
                tot += int(mod.nbytes)
        return tot

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for i, fh in enumerate(self._py_fhs):
            if fh is not None and not fh.closed:
                try:
                    fh.close()
                except Exception:
                    pass
            self._py_fhs[i] = None
        if self._iocp_active and self.native_bridge is not None:
            try:
                if hasattr(self.native_bridge, "engram_shutdown"):
                    self.native_bridge.engram_shutdown()
                elif hasattr(self.native_bridge, "lib") and hasattr(self.native_bridge.lib, "em_engram_shutdown"):
                    self.native_bridge.lib.em_engram_shutdown()
            except Exception:
                pass
            self._iocp_active = False
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        self.wkv_layers = []
        self.qk_weights = []
        self._gpu_emb_s1 = None  # type: ignore[assignment]
        self._gpu_kv_s1 = None   # type: ignore[assignment]


__all__ = [
    "ENGRAM_LAYER_IDS",
    "ENGRAM_LAYER_TO_SLOT",
    "ENGRAM_NUM_SLOTS",
    "ENGRAM_NUM_EMBEDDINGS",
    "ENGRAM_MAX_NGRAM_SIZE",
    "ENGRAM_VOCAB_SIZE",
    "ENGRAM_N_HEADS",
    "ENGRAM_N_HASH_COLS",
    "ENGRAM_HEAD_DIM",
    "ENGRAM_EMBED_FLAT_DIM",
    "ENGRAM_BLOCK_SIZE",
    "ENGRAM_SCALE_COLS",
    "ENGRAM_PAD_TOKEN_ID",
    "ENGRAM_COMPRESSED_VOCAB_SIZE",
    "ENGRAM_CLAMP_VALUE",
    "ENGRAM_WKV_IN",
    "ENGRAM_WKV_OUT",
    "find_next_prime",
    "build_compressed_token_map",
    "compute_hash_multipliers",
    "build_engram_primes_and_offsets",
    "V41NgramHashSnapshot",
    "V41NgramHashState",
    "engram_gate_and_add_torch",
    "V41EngramModule",
]
