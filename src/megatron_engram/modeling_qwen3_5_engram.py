"""Hugging Face model: Qwen3.5 (text) with Engram memory, for inference and evaluation.

`Qwen3_5EngramForCausalLM` is the stock `Qwen3_5ForCausalLM` plus an `engram` submodule,
attached with forward-pre-hooks exactly like the Megatron integration: one hook on the
text model hashes the token ids once per forward call, and one hook per Engram layer adds
the Engram output to that layer's input. Weight names match the Megatron checkpoint
(`engram.layers.<l>.*`), plus `engram.hasher.lookup` for the tokenizer compression map.

Cached generation. Each Engram layer needs, per sequence, the last `max_ngram - 1` token
ids (to form n-grams with new tokens) and the conv inputs of the last
(kernel - 1) * dilation positions. Both are kept in `EngramMemory` and continue across
forward calls that pass back the cache object returned by the previous call (which is
what `generate()` does); any other call starts from scratch. Left padding is supported
through the attention mask. Beam search (cache reordering) is not.
"""

import dataclasses
import weakref
from typing import Dict, Optional

import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from .config import EngramConfig
from .configuration_qwen3_5_engram import Qwen3_5EngramConfig
from .hashing import NgramHasher
from .module import Engram

_PAD = -1  # marks "no token" in the token history (sequence start or padding)


def engram_config_from_dict(d: dict) -> EngramConfig:
    fields = {f.name for f in dataclasses.fields(EngramConfig)}
    cfg = EngramConfig(**{k: v for k, v in d.items() if k in fields})
    cfg.table_optimizer = "megatron"  # inference: tables are ordinary parameters
    cfg.compression_map = None  # the lookup is part of the weights
    return cfg


class EngramMemory(nn.Module):
    """Hasher, one Engram module per layer, and the per-sequence decoding state."""

    def __init__(self, config: Qwen3_5EngramConfig):
        super().__init__()
        e = config.engram
        self.cfg = engram_config_from_dict(e)
        self.eod_id = e.get("eod_token_id")
        self.hasher = NgramHasher(
            self.cfg,
            config.vocab_size,
            compressed_vocab_size=e.get("compressed_vocab_size"),
            persistent_lookup=True,
            persistent_buffers=True,  # from_pretrained only fills in saved tensors
        )
        self.layers = nn.ModuleDict(
            {str(l): Engram(self.cfg, config.hidden_size, self.hasher.table_rows[l], seq_first=False,
                            persistent_buffers=True)
             for l in self.cfg.layer_ids}
        )
        self.history_len = self.cfg.max_ngram_size - 1
        # The cache object of the previous call. A weak reference, not id(): a new cache
        # object can get the id of a freed one, and would then continue its state.
        self._last_cache: Optional[weakref.ref] = None
        self._token_history: Optional[torch.Tensor] = None  # [batch, history_len]
        self._conv_state: Dict[int, torch.Tensor] = {}  # layer -> [batch, S, hidden]
        self._hash_ids: Dict[int, torch.Tensor] = {}
        self._valid: Optional[torch.Tensor] = None

    def begin(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor], cache) -> None:
        """Hash the new tokens, continuing from the stored history if `cache` continues it."""
        batch, new = input_ids.shape
        continuing = cache is not None and self._last_cache is not None and self._last_cache() is cache
        if not continuing or self._token_history is None or self._token_history.shape[0] != batch:
            self._token_history = torch.full((batch, self.history_len), _PAD,
                                             dtype=torch.long, device=input_ids.device)
            self._conv_state = {}
        if attention_mask is not None and attention_mask.dim() == 2:
            valid = attention_mask[:, -new:].bool()
        else:
            valid = torch.ones_like(input_ids, dtype=torch.bool)
        ids = torch.where(valid, input_ids, torch.full_like(input_ids, _PAD))
        window = torch.cat([self._token_history, ids], dim=1)
        hashes = self.hasher(window.clamp_min(0), self.eod_id, valid_mask=window != _PAD)
        self._hash_ids = {l: h[:, self.history_len:] for l, h in hashes.items()}
        self._token_history = window[:, -self.history_len:]
        self._valid = valid

    def end(self, cache) -> None:
        self._last_cache = weakref.ref(cache) if cache is not None else None

    def inject(self, layer_id: int, hidden_states: torch.Tensor) -> torch.Tensor:
        module = self.layers[str(layer_id)]
        state = self._conv_state.get(layer_id)
        if state is None:
            state = hidden_states.new_zeros(hidden_states.shape[0], module.conv_state_len,
                                            hidden_states.shape[-1])
        out, self._conv_state[layer_id] = module(
            hidden_states, self._hash_ids[layer_id], conv_state=state, valid_mask=self._valid)
        return hidden_states + out


class Qwen3_5EngramForCausalLM(Qwen3_5ForCausalLM):
    config_class = Qwen3_5EngramConfig
    config: Qwen3_5EngramConfig

    def __init__(self, config: Qwen3_5EngramConfig):
        super().__init__(config)
        self.engram = EngramMemory(config)
        self.engram_enabled = True  # set False to run the backbone alone (ablation)
        self.model.register_forward_pre_hook(self._begin_engram, with_kwargs=True)
        self.model.register_forward_hook(self._end_engram, with_kwargs=True)
        for layer_id in self.engram.cfg.layer_ids:
            self.model.layers[layer_id].register_forward_pre_hook(
                self._make_layer_hook(layer_id), with_kwargs=True)
        self.post_init()

    def _begin_engram(self, module, args, kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None:
            raise ValueError("Engram needs input_ids (inputs_embeds alone is not supported)")
        self.engram.begin(input_ids, kwargs.get("attention_mask"), kwargs.get("past_key_values"))

    def _end_engram(self, module, args, kwargs, output):
        self.engram.end(getattr(output, "past_key_values", None))

    def _make_layer_hook(self, layer_id: int):
        def hook(module, args, kwargs):
            if not self.engram_enabled:
                return args, kwargs
            if "hidden_states" in kwargs:
                kwargs["hidden_states"] = self.engram.inject(layer_id, kwargs["hidden_states"])
            else:
                args = (self.engram.inject(layer_id, args[0]),) + tuple(args[1:])
            return args, kwargs
        return hook
