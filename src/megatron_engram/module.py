"""The Engram module: hashed n-gram memory fused into the residual stream.

Follows `Engram` in the official demo for the single-stream case (hc_mult = 1, i.e.
no hyper-connections):

    e     = concat of table[hash_h(n-gram)] over all heads     (memory vector)
    alpha = sigmoid(signed_sqrt(<RMSNorm(W_k e), RMSNorm(h)> / sqrt(d)))
    v     = alpha * W_v e
    out   = v + SiLU(causal_depthwise_conv(RMSNorm(v)))

The caller adds `out` to the hidden states before the host layer runs.
"""

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from .config import EngramConfig
from .sparse import allocate_state


class MultiHeadEmbedding(nn.Module):
    """One flat embedding table holding every hash head; head h owns rows
    [offset_h, offset_h + rows_h). A single lookup serves all heads.

    Dense mode: the table is an ordinary `nn.Parameter` (trained by the host optimizer).
    Sparse mode: the table is a plain fp32 tensor with sparse gradients, invisible to
    `parameters()` (and so to mixed-precision casting, DDP and the host optimizer). It
    and its optimizer state still appear in `state_dict()` under the same key, so
    checkpointing works unchanged.
    """

    def __init__(
        self,
        rows_per_head: List[int],
        dim: int,
        cfg: EngramConfig,
        device: Optional[torch.device] = None,
        persistent_offsets: bool = False,
    ):
        super().__init__()
        offsets = [0]
        for n in rows_per_head[:-1]:
            offsets.append(offsets[-1] + n)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64),
                             persistent=persistent_offsets)

        table = torch.zeros(sum(rows_per_head), dim, dtype=torch.float32, device=device)
        if cfg.table_init == "normal":
            nn.init.normal_(table, std=cfg.init_std)

        self.sparse = cfg.sparse_tables
        if self.sparse:
            self.table = table.requires_grad_(True)  # a plain attribute, not a Parameter
            self.table_state = allocate_state(cfg.table_optimizer, table)
        else:
            self.weight = nn.Parameter(table)

    @property
    def table_tensor(self) -> torch.Tensor:
        return self.table if self.sparse else self.weight

    def forward(self, hash_ids: torch.Tensor) -> torch.Tensor:
        # [..., heads] -> [..., heads, dim]
        return F.embedding(hash_ids + self.offsets, self.table_tensor, sparse=self.sparse)

    # Sparse tables are not Parameters, so add them (and their optimizer state) to the
    # state dict explicitly, under the same key a dense table would have.
    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.sparse:
            destination[prefix + "weight"] = self.table if keep_vars else self.table.detach()
            for name, t in self.table_state.items():
                destination[prefix + "table_state." + name] = t

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys,
                              unexpected_keys, error_msgs):
        if self.sparse:
            targets = {"weight": self.table}
            targets.update({"table_state." + n: t for n, t in self.table_state.items()})
            for name, target in targets.items():
                key = prefix + name
                if key in state_dict:
                    with torch.no_grad():
                        target.copy_(state_dict.pop(key))
                elif strict:
                    missing_keys.append(key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                      unexpected_keys, error_msgs)


class Engram(nn.Module):
    def __init__(
        self,
        cfg: EngramConfig,
        hidden_size: int,
        rows_per_head: List[int],
        seq_first: bool,
        device: Optional[torch.device] = None,
        persistent_buffers: bool = False,
    ):
        """
        Args:
            cfg: Engram hyperparameters.
            hidden_size: width of the host model's residual stream.
            rows_per_head: table rows of each hash head (from `NgramHasher.table_rows`).
            seq_first: True for [seq, batch, hidden] inputs (Megatron), False for
                [batch, seq, hidden] (HF-style).
            device: where to allocate sparse tables (they are not moved by `.cuda()`).
            persistent_buffers: save the table offsets in the state dict (exported models).
        """
        super().__init__()
        self.cfg = cfg
        self.hidden_size = hidden_size
        self.seq_first = seq_first

        self.embedding = MultiHeadEmbedding(rows_per_head, cfg.head_dim, cfg, device=device,
                                            persistent_offsets=persistent_buffers)
        self.key_proj = nn.Linear(cfg.memory_dim, hidden_size, bias=cfg.projection_bias)
        self.value_proj = nn.Linear(cfg.memory_dim, hidden_size, bias=cfg.projection_bias)
        self.key_norm = nn.RMSNorm(hidden_size, eps=cfg.norm_eps)
        self.query_norm = nn.RMSNorm(hidden_size, eps=cfg.norm_eps)
        self.conv_norm = nn.RMSNorm(hidden_size, eps=cfg.norm_eps)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=cfg.kernel_size,
            groups=hidden_size,  # depthwise: one filter per channel
            dilation=cfg.max_ngram_size,
            padding=(cfg.kernel_size - 1) * cfg.max_ngram_size,
            bias=False,
        )

        for proj in (self.key_proj, self.value_proj):
            nn.init.normal_(proj.weight, std=cfg.init_std)
            if proj.bias is not None:
                nn.init.zeros_(proj.bias)

    def dense_parameters(self):
        """Engram's parameters other than a dense-mode table."""
        return [p for n, p in self.named_parameters() if not n.startswith("embedding.")]

    def _causal_conv(self, x: torch.Tensor) -> torch.Tensor:
        # Conv1d wants [batch, channels, seq]; the left padding + slicing keeps it causal.
        seq_dim = 0 if self.seq_first else 1
        seq_len = x.shape[seq_dim]
        x_bcs = x.permute(1, 2, 0) if self.seq_first else x.transpose(1, 2)
        y = self.conv(x_bcs)[..., :seq_len]
        return y.permute(2, 0, 1) if self.seq_first else y.transpose(1, 2)

    @property
    def conv_state_len(self) -> int:
        """Past positions the causal conv looks at: (kernel - 1) * dilation."""
        return (self.cfg.kernel_size - 1) * self.cfg.max_ngram_size

    def _incremental_conv(self, x: torch.Tensor, state: torch.Tensor):
        """Causal conv over [batch, seq, hidden] given the previous conv inputs [batch, S, hidden]."""
        full = torch.cat([state.to(x.dtype), x], dim=1)
        y = F.conv1d(full.transpose(1, 2), self.conv.weight, groups=self.hidden_size,
                     dilation=self.cfg.max_ngram_size)  # no padding: output length = seq
        return y.transpose(1, 2), full[:, -self.conv_state_len:]

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_ids: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            hidden_states: [seq, batch, hidden] if seq_first else [batch, seq, hidden].
            hash_ids: row ids with the same leading layout, [..., num_heads].
            conv_state: for incremental decoding (batch-first only): the conv inputs of the
                previous `conv_state_len` positions, [batch, S, hidden] (zeros at the start).
            valid_mask: same leading layout as hash_ids; False marks padding positions,
                which then feed zeros into the conv, as positions before the start do.
        Returns:
            The Engram contribution, same shape as hidden_states (to be added residually);
            with conv_state, a tuple (contribution, new conv_state).
        """
        value, conv_in = self.pre_conv(hidden_states, hash_ids)
        if valid_mask is not None:
            conv_in = conv_in * valid_mask.unsqueeze(-1).to(conv_in.dtype)
        if conv_state is None:
            return value + F.silu(self._causal_conv(conv_in))
        assert not self.seq_first, "incremental decoding expects [batch, seq, hidden]"
        conv_out, new_state = self._incremental_conv(conv_in, conv_state)
        return value + F.silu(conv_out), new_state

    def pre_conv(self, hidden_states: torch.Tensor, hash_ids: torch.Tensor):
        """Everything before the conv, position by position (any leading layout):
        returns (value, conv input). The output is value + SiLU(causal_conv(conv input))."""
        memory = self.embedding(hash_ids).flatten(start_dim=-2)  # [..., memory_dim]
        memory = memory.to(hidden_states.dtype)

        key = self.key_norm(self.key_proj(memory))
        query = self.query_norm(hidden_states)
        # Gate in fp32: a dot product over thousands of bf16 products loses precision.
        gate = (key.float() * query.float()).sum(dim=-1) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()  # signed sqrt, as in the demo
        gate = torch.sigmoid(gate).unsqueeze(-1).to(hidden_states.dtype)

        value = gate * self.value_proj(memory)
        return value, self.conv_norm(value)
