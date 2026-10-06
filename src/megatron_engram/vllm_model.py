"""vLLM model: Qwen3.5 (text) with Engram memory.

Loads the directories written by `scripts/export_hf.py`. Register it with
`megatron_engram.vllm_plugin.register()` (see that module).

How Engram runs inside vLLM's continuous batching:
- Each Engram layer is a vLLM "mamba-like" state layer (`MambaBase`), so vLLM allocates
  it per-request state next to the Gated DeltaNet states and hands over, every step, which
  state slot belongs to which request. The state is
    * the last `max_ngram - 1` raw token ids (fp32), to form n-grams with new tokens;
    * the conv inputs of the last (kernel - 1) * dilation positions (model dtype).
- Decode tokens (one per request) are processed as a batch; prefill chunks per request,
  continuing from the stored state when vLLM says the request has one (chunked prefill).
- Hashing (`NgramHasher.hash_windows`) and the module math (`Engram.pre_conv`,
  `Engram._incremental_conv`) are the same code as in training and in the HF model.

Execution modes: eager (`enforce_eager=True`), or CUDA graphs for decode-only steps
(`compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}`): steps with a
prefill run eagerly, pure decode steps replay a graph of the whole forward pass.
`ENGRAM_COMPILE=1` in the environment also torch.compiles the hashing and the Engram math.
CUDA-graph decoding, ENGRAM_COMPILE and the reset of 1-token prompts come from a standalone
export of this model (`q35_engram_standalone`).

Limitations: no prefix caching (`enable_prefix_caching=False`), no speculative decoding,
tensor and pipeline parallel size 1.
"""

import os
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLMBase
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from .hashing import NgramHasher
from .modeling_qwen3_5_engram import engram_config_from_dict
from .module import Engram


class EngramLayer(Engram, MambaBase):
    """The Engram module plus vLLM's per-request state interface."""

    def __init__(self, cfg, hidden_size: int, layer_id: int, hasher: NgramHasher,
                 eod_id: Optional[int], dtype: torch.dtype, prefix: str):
        Engram.__init__(self, cfg, hidden_size, hasher.table_rows[layer_id], seq_first=False,
                        persistent_buffers=True)
        self.layer_id = layer_id
        self.history_len = cfg.max_ngram_size - 1
        self.eod_id = eod_id
        self.state_dtype = dtype
        self.prefix = prefix
        self._hasher = [hasher]  # shared; kept in a list so it is not registered twice
        ctx = get_current_vllm_config().compilation_config.static_forward_context
        if prefix in ctx:
            raise ValueError(f"duplicate layer name {prefix}")
        ctx[prefix] = self
        self.kv_cache = (torch.tensor([]),)
        if os.environ.get("ENGRAM_COMPILE", "0") == "1":
            self._hash = torch.compile(self._hash, fullgraph=True, dynamic=True)
            self.pre_conv = torch.compile(self.pre_conv, fullgraph=True, dynamic=True)

    # --- vLLM state interface ---
    def get_state_shape(self):
        return ((self.conv_state_len, self.hidden_size), (self.history_len,))

    def get_state_dtype(self):
        return (self.state_dtype, torch.float32)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        # Reuse the short-conv metadata: query start locations, state slots, and whether a
        # prefill continues from existing state. That is all Engram needs.
        return MambaAttentionBackendEnum.SHORT_CONV

    # --- forward ---
    def _hash(self, windows: torch.Tensor) -> torch.Tensor:
        return self._hasher[0].hash_windows(windows, self.eod_id, [self.layer_id])[self.layer_id]

    def engram_forward(self, hidden: torch.Tensor, input_ids: torch.Tensor,
                       positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Engram contribution for the flattened tokens of this step, [num_tokens, hidden].
        `positions` (one per token) lets a request whose first step is a decode start fresh."""
        md = get_forward_context().attn_metadata
        md = md.get(self.prefix) if isinstance(md, dict) else None
        ids = input_ids.long()
        if md is None:  # profiling / dummy run: one fresh sequence, no state
            padded = torch.cat([ids.new_full((self.history_len,), -1), ids])
            value, conv_in = self.pre_conv(hidden, self._hash(padded.unfold(0, self.history_len + 1, 1)))
            zeros = conv_in.new_zeros(1, self.conv_state_len, self.hidden_size)
            conv_out, _ = self._incremental_conv(conv_in[None], zeros)
            return value + F.silu(conv_out[0])
        assert getattr(md, "num_accepted_tokens", None) is None, "speculative decoding is not supported"

        conv_state, history = self.kv_cache
        n_dec, n_pre = md.num_decode_tokens, md.num_prefill_tokens
        n = n_dec + n_pre
        out = torch.zeros_like(hidden)

        windows = []
        if n_dec:
            slots_d = md.state_indices_tensor_d.reshape(-1)[:n_dec]
            # With CUDA graphs, vLLM pads the decode batch with rows in its null block (slot
            # 0, never given to a request; PAD_SLOT_ID = -1 in older versions, which indexing
            # would wrap to the last slot). Like vLLM's own kernels, leave all state untouched
            # for them: read slot 0 and write back what was read.
            live_d = (slots_d > 0)[:, None]
            slots_d = slots_d.clamp_min(0)
            # A request's first token has no history, even if it arrives as a decode (vLLM
            # 0.24-0.31 keep a 1-token prompt a prefill, but its slot holds stale state).
            if positions is None:
                fresh_d = torch.zeros_like(live_d)
            else:
                fresh_d = (positions[:n_dec] == 0)[:, None]
            old_history = history[slots_d]
            win = torch.cat([torch.where(fresh_d, -1, old_history.long()), ids[:n_dec, None]], dim=1)
            history[slots_d] = torch.where(live_d, win[:, 1:].to(history.dtype), old_history)
            windows.append(win)
        if n_pre:
            starts = md.query_start_loc_p.tolist()
            slots_p = md.state_indices_tensor_p.reshape(len(starts) - 1, -1)[:, 0]
            has_state = md.has_initial_states_p
            has_state = [False] * len(slots_p) if has_state is None else has_state.tolist()
            for r, slot in enumerate(slots_p.tolist()):
                toks = ids[n_dec + starts[r]: n_dec + starts[r + 1]]
                prev = history[slot].long() if has_state[r] else toks.new_full((self.history_len,), -1)
                seq = torch.cat([prev, toks])
                windows.append(seq.unfold(0, self.history_len + 1, 1))
                history[slot] = seq[-self.history_len:].to(history.dtype)

        value, conv_in = self.pre_conv(hidden[:n], self._hash(torch.cat(windows)))
        conv_out = torch.empty_like(conv_in)
        if n_dec:
            old_conv = conv_state[slots_d]
            prev = torch.where(fresh_d[..., None], 0, old_conv)
            y, new = self._incremental_conv(conv_in[:n_dec, None], prev)
            conv_state[slots_d] = torch.where(live_d[..., None], new.to(old_conv.dtype), old_conv)
            conv_out[:n_dec] = y[:, 0]
        if n_pre:
            for r, slot in enumerate(slots_p.tolist()):
                a, b = n_dec + starts[r], n_dec + starts[r + 1]
                prev = conv_state[slot][None] if has_state[r] else conv_in.new_zeros(
                    1, self.conv_state_len, self.hidden_size)
                y, new = self._incremental_conv(conv_in[None, a:b], prev)
                conv_out[a:b] = y[0]
                conv_state[slot] = new[0]
        out[:n] = value + F.silu(conv_out)
        return out


class Qwen3_5EngramForCausalLM(Qwen3_5ForCausalLMBase):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # vLLM's Qwen3.5 layers choose dense vs MoE MLP by model_type, and only know the
        # stock types. The backbone is plain Qwen3.5 text, so present it as such while it is
        # built, then restore our own type.
        hf_config = vllm_config.model_config.hf_text_config
        own_type = hf_config.model_type
        object.__setattr__(hf_config, "model_type", "qwen3_5_text")
        try:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            object.__setattr__(hf_config, "model_type", own_type)
        mc = vllm_config.model_config
        if not mc.enforce_eager:
            # The forward pass branches in Python on each step's metadata (and reads it on the
            # host for prefills), so vLLM cannot compile it into piecewise graphs. A pure
            # decode step has fixed shapes, though, and can be captured whole.
            from vllm.config.compilation import CompilationMode, CUDAGraphMode

            cc = vllm_config.compilation_config
            if cc.mode != CompilationMode.NONE or cc.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
                raise ValueError(
                    "Qwen3_5EngramForCausalLM needs enforce_eager=True, or CUDA graphs for decode "
                    'only: compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}')
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Qwen3_5EngramForCausalLM does not support prefix caching yet, which "
                             "vLLM enables by default: pass enable_prefix_caching=False "
                             "(--no-enable-prefix-caching)")
        if vllm_config.speculative_config is not None:
            raise ValueError("Qwen3_5EngramForCausalLM does not support speculative decoding")
        pc = vllm_config.parallel_config
        if pc.tensor_parallel_size != 1 or pc.pipeline_parallel_size != 1:
            raise ValueError("Qwen3_5EngramForCausalLM supports tensor and pipeline parallel size 1 only")
        e = mc.hf_config.engram
        cfg = engram_config_from_dict(e)
        hidden = mc.hf_config.hidden_size
        self.engram = nn.Module()
        self.engram.hasher = NgramHasher(cfg, mc.hf_config.vocab_size,
                                         compressed_vocab_size=e.get("compressed_vocab_size"),
                                         persistent_lookup=True, persistent_buffers=True)
        self.engram.layers = nn.ModuleDict({
            str(l): EngramLayer(cfg, hidden, l, self.engram.hasher, e.get("eod_token_id"), mc.dtype,
                                prefix=f"{prefix + '.' if prefix else ''}engram.layers.{l}")
            for l in cfg.layer_ids
        })
        self.engram.layers.to(dtype=mc.dtype)
        self.engram_at = {l: self.engram.layers[str(l)] for l in cfg.layer_ids}

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, intermediate_tensors=None,
                inputs_embeds: Optional[torch.Tensor] = None, **kwargs):
        if input_ids is None:
            raise ValueError("Engram needs input_ids")
        m = self.model
        hidden = m.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        token_pos = positions if positions.dim() == 1 else positions[0]  # M-RoPE: [3, tokens]
        residual = None
        for idx, layer in enumerate(m.layers):
            engram = self.engram_at.get(idx)
            if engram is not None:
                if residual is not None:  # fold vLLM's split residual back into one stream
                    hidden, residual = hidden + residual, None
                hidden = hidden + engram.engram_forward(hidden, input_ids, token_pos)
            hidden, residual = layer(positions=positions, hidden_states=hidden, residual=residual)
        hidden, _ = m.norm(hidden, residual)
        return hidden

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        engram = {}

        def backbone():
            for name, w in weights:
                if name.startswith("engram."):
                    engram[name] = w
                else:
                    yield name, w

        loaded = set(super().load_weights(backbone()))
        targets = dict(self.named_parameters())
        targets.update(dict(self.named_buffers()))
        for name, w in engram.items():
            target = targets[name]
            target.data.copy_(w.to(device=target.device, dtype=target.dtype))
            loaded.add(name)
        return loaded
