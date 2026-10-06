"""Export a Megatron-LM checkpoint of Qwen3.5 + Engram to a Hugging Face model directory.

    NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1 python scripts/export_hf.py \\
        --checkpoint .../checkpoints/<run>/iter_<N> \\
        --compression-map .../compression.pt --output .../hf/<run>

Run where Megatron-LM, Megatron Bridge and transformers are importable (the NeMo container).
- The backbone goes through Megatron Bridge's Qwen3.5 mapping (Megatron -> HF names,
  fused QKV/gate-up/GDN projections split back).
- The Engram tensors are read directly from the distributed checkpoint; their names
  already match the HF module (`engram.layers.<l>.*`).
- All shapes and Engram settings come from the training arguments stored in the
  checkpoint, so the export cannot drift from what was trained.
- The weights are loaded into `Qwen3_5EngramForCausalLM` with strict=True and saved
  with the model code, so the directory works with `trust_remote_code=True`.
  `scripts/make_vllm_package.py` also makes it a pip-installable vLLM plugin.
"""

import argparse
import os
import shutil
from typing import Optional

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

from megatron_engram import configuration_qwen3_5_engram, modeling_qwen3_5_engram

CODE_FILES = ["config.py", "hashing.py", "module.py", "sparse.py",
              "configuration_qwen3_5_engram.py", "modeling_qwen3_5_engram.py"]


def _norm_eps(args) -> float:
    # The CLI flag is --norm-epsilon, but the stored field is TransformerConfig.layernorm_epsilon.
    return getattr(args, "norm_epsilon", None) or args.layernorm_epsilon


def eod_token_id(args, tokenizer, override: Optional[int] = None) -> Optional[int]:
    """The document separator that training reset the n-grams at (None: no reset)."""
    if override is not None:
        eod = None if override < 0 else override
    elif args.engram_no_eod_reset or args.engram_eod_token_id is not None:
        eod = args.engram_eod_token_id
    elif getattr(args, "tokenizer_type", None) == "HuggingFaceTokenizer":
        # Checkpoints from before megatron.py stored the resolved id: training used the
        # tokenizer's EOD, which for Megatron's HuggingFaceTokenizer is its eos_token_id.
        eod = tokenizer.eos_token_id
        print(f"EOD for the n-gram reset not stored in the checkpoint; using the tokenizer's "
              f"eos_token_id {eod}", flush=True)
    else:
        raise SystemExit("The checkpoint does not record which EOD token training reset the "
                         "n-grams at; pass --eod-token-id (-1 for none)")
    return None if eod is None else int(eod)


def hf_config(args, compressed_vocab_size: int, eod_id: Optional[int]):
    """Qwen3.5 text config + Engram settings, from the Megatron training arguments."""
    freq = args.linear_attention_freq
    pattern = [bool((i + 1) % freq) for i in range(args.num_layers)] if isinstance(freq, int) else list(freq)
    text = dict(
        vocab_size=args.padded_vocab_size,
        hidden_size=args.hidden_size,
        intermediate_size=args.ffn_hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_query_groups,
        head_dim=args.kv_channels,
        max_position_embeddings=args.max_position_embeddings,
        rms_norm_eps=_norm_eps(args),
        tie_word_embeddings=not args.untie_embeddings_and_output_weights,
        attention_bias=False,
        linear_conv_kernel_dim=args.linear_conv_kernel_dim,
        linear_key_head_dim=args.linear_key_head_dim,
        linear_value_head_dim=args.linear_value_head_dim,
        linear_num_key_heads=args.linear_num_key_heads,
        linear_num_value_heads=args.linear_num_value_heads,
        layer_types=["linear_attention" if la else "full_attention" for la in pattern],
        rope_parameters={"rope_type": "default", "rope_theta": float(args.rotary_base),
                         "partial_rotary_factor": float(args.rotary_percent)},
    )
    sizes = args.engram_table_size or [5 * args.padded_vocab_size]
    if len(sizes) == 1:
        sizes = sizes * (args.engram_max_ngram - 1)
    engram = dict(
        layer_ids=list(args.engram_layers), max_ngram_size=args.engram_max_ngram,
        n_head_per_ngram=args.engram_heads_per_ngram, n_embed_per_ngram=args.engram_dim_per_ngram,
        table_size=list(sizes), kernel_size=args.engram_kernel_size, seed=args.engram_seed,
        pad_token_id=args.engram_pad_token_id, reset_at_eod=not args.engram_no_eod_reset,
        projection_bias=not args.engram_no_projection_bias, norm_eps=_norm_eps(args),
        compressed_vocab_size=compressed_vocab_size, eod_token_id=eod_id,
    )
    return text, engram


def engram_tensors(checkpoint: str):
    """The model's Engram tensors (not their optimizer state) from a torch_dist checkpoint."""
    reader = FileSystemReader(checkpoint)
    meta = reader.read_metadata().state_dict_metadata
    keys = [k for k in meta if k.startswith("engram.") and ".table_state." not in k]
    out = {k: torch.empty(meta[k].size, dtype=meta[k].properties.dtype) for k in keys}
    dcp.load(out, storage_reader=reader, planner=DefaultLoadPlanner(allow_partial_load=True), no_dist=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Megatron iteration directory (iter_XXXXXXX)")
    p.add_argument("--compression-map", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer", default=None, help="defaults to the checkpoint's --tokenizer-model")
    p.add_argument("--eod-token-id", type=int, default=None,
                   help="document separator for the n-gram reset, if the checkpoint does not record "
                        "it (-1: none). Default: the training arguments, else the tokenizer's EOS")
    a = p.parse_args()

    from megatron.bridge import AutoBridge
    from megatron.bridge.training.model_load_save import (
        build_and_load_model,
        load_model_config,
        temporary_distributed_context,
    )
    from transformers import AutoTokenizer, Qwen3_5TextConfig

    model_cfg, args = load_model_config(a.checkpoint)
    lookup = torch.load(a.compression_map).to(torch.int64)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or args.tokenizer_model)
    text, engram = hf_config(args, int(lookup.max()) + 1, eod_token_id(args, tok, a.eod_token_id))
    print("engram settings from checkpoint:", engram, flush=True)

    # 1. Backbone through Bridge's Qwen3.5 mapping. Loading and exporting both need a
    #    (single-process) distributed context, so keep one open across the two.
    bridge = AutoBridge.from_hf_config(Qwen3_5TextConfig(architectures=["Qwen3_5ForCausalLM"], **text))
    with temporary_distributed_context(backend="nccl"):
        megatron_model = build_and_load_model(a.checkpoint, model_cfg, model_type="gpt",
                                              megatron_args=args, skip_temp_dist_context=True)
        megatron_model = megatron_model if isinstance(megatron_model, list) else [megatron_model]
        state = {name: w.to(torch.bfloat16) for name, w in bridge.export_hf_weights(megatron_model, cpu=True)}
        del megatron_model
    print(f"backbone: {len(state)} tensors, {sum(t.numel() for t in state.values()) / 1e9:.3f}B params", flush=True)

    # 2. Engram, straight from the checkpoint, plus the compression lookup.
    for k, t in engram_tensors(a.checkpoint).items():
        state[k] = t.to(torch.bfloat16)
    state["engram.hasher.lookup"] = lookup

    # 3. Load into the HF class (strict) and save with its code.
    config = configuration_qwen3_5_engram.Qwen3_5EngramConfig(
        architectures=["Qwen3_5EngramForCausalLM"], engram=engram,
        bos_token_id=None, eos_token_id=None, **text)
    config.auto_map = {"AutoConfig": "configuration_qwen3_5_engram.Qwen3_5EngramConfig",
                       "AutoModelForCausalLM": "modeling_qwen3_5_engram.Qwen3_5EngramForCausalLM"}
    torch.set_default_dtype(torch.bfloat16)
    model = modeling_qwen3_5_engram.Qwen3_5EngramForCausalLM(config)
    if config.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    # Hash multipliers, primes and table offsets are derived from the config; take them
    # from the freshly built model so they are saved with the weights.
    for k, v in model.state_dict().items():
        if k.endswith((".multipliers", ".primes", ".offsets")):
            state[k] = v
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not (config.tie_word_embeddings and k == "lm_head.weight")]
    assert not missing and not unexpected, f"missing {missing[:10]}, unexpected {unexpected[:10]}"
    model.to(torch.bfloat16).save_pretrained(a.output, safe_serialization=True)

    tok.save_pretrained(a.output)
    src = os.path.dirname(modeling_qwen3_5_engram.__file__)
    for f in CODE_FILES:
        shutil.copy(os.path.join(src, f), a.output)
    # save_pretrained leaves model.safetensors at mode 600 (owner only); give every file the
    # permissions the umask allows, like the rest of the directory.
    umask = os.umask(0)
    os.umask(umask)
    for f in os.listdir(a.output):
        os.chmod(os.path.join(a.output, f), 0o666 & ~umask)
    n_backbone = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("engram."))
    n_engram = sum(p.numel() for n, p in model.named_parameters() if n.startswith("engram."))
    print(f"saved {a.output}: backbone {n_backbone / 1e9:.3f}B + engram {n_engram / 1e9:.3f}B params", flush=True)


if __name__ == "__main__":
    main()
