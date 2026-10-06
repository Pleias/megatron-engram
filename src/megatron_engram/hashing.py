"""Deterministic multi-head n-gram hashing, on GPU.

This reproduces the addressing of the official demo (`NgramHashMapping` in
`engram_demo_v1.py`): the same multipliers, the same primes and the same XOR mix.
The only differences are that it runs in torch on the input's device instead of
numpy on the CPU, and that positions before the start of a sequence (or document)
use a dedicated padding id rather than a real token id.
"""

from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn

from .config import EngramConfig

_INT64_MAX = np.iinfo(np.int64).max
_LAYER_SEED_STRIDE = 10007  # PRIME_1 in the demo


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def _next_unused_prime(start: int, used: set) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in used:
        candidate += 1
    return candidate


def table_primes(cfg: EngramConfig) -> Dict[int, List[int]]:
    """Rows of every hash head, per Engram layer: a distinct prime for each head.

    Heads are ordered [order 2: head 0..H-1, order 3: head 0..H-1, ...]. Primes are
    unique across all layers, exactly as in the demo.
    """
    used: set = set()
    primes: Dict[int, List[int]] = {}
    for layer_id in cfg.layer_ids:
        layer_primes = []
        for order_idx in range(cfg.num_orders):
            start = cfg.table_size[order_idx] - 1
            for _ in range(cfg.n_head_per_ngram):
                p = _next_unused_prime(start, used)
                used.add(p)
                layer_primes.append(p)
                start = p
        primes[layer_id] = layer_primes
    return primes


def hash_multipliers(cfg: EngramConfig, hash_vocab_size: int) -> Dict[int, List[int]]:
    """Random odd multipliers per layer, bounded so token_id * multiplier fits in int64."""
    half_bound = max(1, (_INT64_MAX // hash_vocab_size) // 2)
    out = {}
    for layer_id in cfg.layer_ids:
        rng = np.random.default_rng(int(cfg.seed + _LAYER_SEED_STRIDE * int(layer_id)))
        r = rng.integers(low=0, high=half_bound, size=(cfg.max_ngram_size,), dtype=np.int64)
        out[layer_id] = (r * 2 + 1).tolist()
    return out


class NgramHasher(nn.Module):
    """Maps token ids [batch, seq] to hash-table row ids [batch, seq, num_heads] per layer.

    Multipliers and primes are derived deterministically from the config and vocabulary
    size, so they are not saved in checkpoints (`persistent=False`) but rebuilt on load.
    The compression lookup can be saved (`persistent_lookup`) for self-contained exports.
    """

    def __init__(
        self,
        cfg: EngramConfig,
        vocab_size: int,
        compression_lookup: Optional[torch.Tensor] = None,
        compressed_vocab_size: Optional[int] = None,
        persistent_lookup: bool = False,
        persistent_buffers: bool = False,
    ):
        """
        Args:
            cfg: Engram hyperparameters.
            vocab_size: tokenizer vocabulary size.
            compression_lookup: token id -> compressed id map, if tokenizer compression is used.
            compressed_vocab_size: number of compressed ids. Needed when the lookup is only
                loaded later (e.g. from a Hugging Face checkpoint); otherwise derived from it.
            persistent_lookup: save the lookup in the state dict (for exported models).
            persistent_buffers: also save multipliers and primes. Needed for loaders that
                build the model on the meta device and only fill in saved tensors (Hugging
                Face `from_pretrained`); training checkpoints keep them derived.
        """
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.layer_ids = list(cfg.layer_ids)

        if compression_lookup is not None:
            assert compression_lookup.numel() >= vocab_size, (
                f"compression map covers {compression_lookup.numel()} ids, vocab is {vocab_size}"
            )
            lookup = compression_lookup.to(torch.int64)
            compressed_vocab = compressed_vocab_size or int(lookup.max()) + 1
        elif compressed_vocab_size is not None:
            lookup = torch.zeros(vocab_size, dtype=torch.int64)  # filled in when weights load
            compressed_vocab = compressed_vocab_size
        else:
            lookup = None
            compressed_vocab = vocab_size
        self.compressed_vocab_size = compressed_vocab
        if cfg.pad_token_id is None:
            # Padding gets its own id just past the (compressed) vocabulary.
            self.pad_id = compressed_vocab
            hash_vocab = compressed_vocab + 1
        else:
            # Demo behaviour: pad with a real token, mapped through the compression.
            pad = cfg.pad_token_id
            self.pad_id = int(lookup[pad]) if lookup is not None else pad
            hash_vocab = compressed_vocab

        self.register_buffer("lookup", lookup, persistent=persistent_lookup and lookup is not None)
        mults = hash_multipliers(cfg, hash_vocab)
        primes = table_primes(cfg)
        self.table_rows = primes  # layer_id -> list of per-head prime sizes
        self.register_buffer(
            "multipliers",
            torch.tensor([mults[l] for l in self.layer_ids], dtype=torch.int64),
            persistent=persistent_buffers,
        )  # [num_layers, max_ngram_size]
        self.register_buffer(
            "primes",
            torch.tensor([primes[l] for l in self.layer_ids], dtype=torch.int64),
            persistent=persistent_buffers,
        )  # [num_layers, num_heads]

    def _shifted(self, ids: torch.Tensor, doc: Optional[torch.Tensor], k: int) -> torch.Tensor:
        """Token k positions back, or pad if that is before the sequence/document start."""
        if k == 0:
            return ids
        pad = torch.full_like(ids[:, :k], self.pad_id)
        shifted = torch.cat([pad, ids[:, :-k]], dim=1)
        if doc is not None:
            doc_shifted = torch.cat([torch.full_like(doc[:, :k], -1), doc[:, :-k]], dim=1)
            shifted = torch.where(doc_shifted == doc, shifted, torch.full_like(shifted, self.pad_id))
        return shifted

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        eod_id: Optional[int] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[int, torch.Tensor]:
        """
        Args:
            input_ids: [batch, seq] token ids.
            eod_id: document separator; n-grams do not reach across it (if cfg.reset_at_eod).
            valid_mask: [batch, seq], False for positions that are not real tokens (e.g. left
                padding); they are hashed as padding, like positions before the sequence start.
        """
        ids = input_ids.to(torch.int64)
        if self.lookup is not None:
            ids = self.lookup[ids]
        if valid_mask is not None:
            ids = torch.where(valid_mask, ids, torch.full_like(ids, self.pad_id))

        doc = None
        if self.cfg.reset_at_eod and eod_id is not None:
            # Document index of each position; an EOD token belongs to the document it ends.
            is_eod = (input_ids == eod_id).to(torch.int64)
            doc = torch.cumsum(is_eod, dim=1) - is_eod

        shifts = [self._shifted(ids, doc, k) for k in range(self.cfg.max_ngram_size)]
        return self._mix(shifts)

    @torch.no_grad()
    def hash_windows(
        self,
        windows: torch.Tensor,
        eod_id: Optional[int] = None,
        layer_ids: Optional[List[int]] = None,
    ) -> Dict[int, torch.Tensor]:
        """Hash tokens given only their recent history, as an inference engine keeps it.

        Args:
            windows: [n, max_ngram_size] raw token ids; windows[:, -1] is the token,
                windows[:, -1 - k] the token k positions earlier, -1 where there is none.
            eod_id: document separator (same reset rule as `forward`).
            layer_ids: restrict to these Engram layers.
        Returns:
            layer_id -> [n, num_heads] row ids, identical to `forward` on the full sequence.
        """
        raw = windows.to(torch.int64)
        present = raw >= 0
        ids = raw.clamp_min(0)
        if self.lookup is not None:
            ids = self.lookup[ids]
        pad = torch.full_like(ids[:, 0], self.pad_id)
        shifts = [torch.where(present[:, -1], ids[:, -1], pad)]
        same_doc = torch.ones_like(present[:, 0])
        for k in range(1, self.cfg.max_ngram_size):
            if self.cfg.reset_at_eod and eod_id is not None:
                # The token k back belongs to another document if it, or anything after
                # it (up to the current token), is an EOD token.
                same_doc = same_doc & (raw[:, -1 - k] != eod_id)
            shifts.append(torch.where(present[:, -1 - k] & same_doc, ids[:, -1 - k], pad))
        return self._mix(shifts, layer_ids)

    def _mix(self, shifts: List[torch.Tensor], layer_ids: Optional[List[int]] = None) -> Dict[int, torch.Tensor]:
        """Multiplicative-XOR mix of the n-gram, modulo each head's prime (the demo's hash)."""
        out = {}
        for li, layer_id in enumerate(self.layer_ids):
            if layer_ids is not None and layer_id not in layer_ids:
                continue
            m = self.multipliers[li]
            heads = []
            for n in range(2, self.cfg.max_ngram_size + 1):
                mix = shifts[0] * m[0]
                for k in range(1, n):
                    mix = torch.bitwise_xor(mix, shifts[k] * m[k])
                h = self.cfg.n_head_per_ngram
                start = (n - 2) * h
                heads.append(mix.unsqueeze(-1) % self.primes[li, start : start + h])
            out[layer_id] = torch.cat(heads, dim=-1)  # [..., num_heads]
        return out
