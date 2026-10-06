"""Megatron-Core integration: attach Engram to a GPTModel without modifying Megatron.

How it plugs in:

1. `attach_engram` registers an `EngramMemory` submodule on the GPTModel and two kinds
   of PyTorch forward-pre-hooks:
     - on the GPTModel: capture `input_ids` and hash them once per forward pass;
     - on each chosen decoder layer: add the Engram output to that layer's input
       hidden states.
   Because nothing is subclassed, this works for any layer type the spec builds
   (dense attention, Gated DeltaNet, MoE) and the backbone's parameter names are
   unchanged, so existing checkpoint converters keep working for the backbone.

2. `install()` wires this into the stock `pretrain_gpt.py` through four small patches:
     - extra `--engram-*` arguments;
     - a pre-wrap hook on the model config that calls `attach_engram`;
     - optimizer rules: no weight decay on dense-mode tables, optional learning rates
       for the tables and for Engram's dense parameters;
     - with sparse tables, a table update right after Megatron's optimizer step.
"""

import functools
import logging
import os
from typing import Dict, List, Optional

import torch
from torch import nn

from .config import TABLE_OPTIMIZERS, EngramConfig
from .hashing import NgramHasher
from .module import Engram, MultiHeadEmbedding
from .sparse import SparseTableOptimizer

logger = logging.getLogger(__name__)

TABLE_ATTR = "is_engram_table"  # dense-mode table parameters
DENSE_ATTR = "is_engram_dense"  # Engram's projections, norms and conv


class EngramMemory(nn.Module):
    """Hasher plus one Engram module per chosen layer, registered as `model.engram`."""

    def __init__(
        self,
        cfg: EngramConfig,
        vocab_size: int,
        hidden_size: int,
        eod_id: Optional[int] = None,
        compression_lookup: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.eod_id = eod_id
        self.hasher = NgramHasher(cfg, vocab_size, compression_lookup)
        self.layers = nn.ModuleDict(
            {
                str(l): Engram(cfg, hidden_size, self.hasher.table_rows[l], seq_first=True, device=device)
                for l in cfg.layer_ids
            }
        )
        for module in self.layers.values():
            if not cfg.sparse_tables:
                setattr(module.embedding.weight, TABLE_ATTR, True)
            for p in module.dense_parameters():
                setattr(p, DENSE_ATTR, True)
        self._hash_ids: Dict[int, torch.Tensor] = {}

    def set_input_ids(self, input_ids: torch.Tensor) -> None:
        """Hash the current micro-batch once; every Engram layer reuses the result."""
        hashes = self.hasher(input_ids, self.eod_id)
        # Megatron hidden states are [seq, batch, hidden]; input_ids are [batch, seq].
        self._hash_ids = {l: h.transpose(0, 1).contiguous() for l, h in hashes.items()}

    def inject(self, layer_id: int, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.layers[str(layer_id)](hidden_states, self._hash_ids[layer_id])


def _capture_input_ids(model, args, kwargs):
    input_ids = kwargs["input_ids"] if "input_ids" in kwargs else (args[0] if args else None)
    if input_ids is None:
        raise RuntimeError("Engram needs input_ids; calling the model with only decoder_input is unsupported")
    model.engram.set_input_ids(input_ids)


def _inject_before_layer(memory: EngramMemory, layer_id: int, layer, args, kwargs):
    if "hidden_states" in kwargs:
        kwargs["hidden_states"] = memory.inject(layer_id, kwargs["hidden_states"])
    else:
        args = (memory.inject(layer_id, args[0]),) + tuple(args[1:])
    return args, kwargs


def _check_supported(model, cfg: EngramConfig) -> None:
    c = model.config
    problems = []
    if not (getattr(model, "pre_process", True) and getattr(model, "post_process", True)):
        problems.append("pipeline parallelism (the hashes are computed from input_ids on the first stage only)")
    if c.tensor_model_parallel_size != 1:
        problems.append("tensor parallelism (untested)")
    if c.context_parallel_size != 1:
        problems.append("context parallelism (n-grams would cross sequence shards)")
    if c.sequence_parallel:
        problems.append("sequence parallelism")
    if getattr(c, "cuda_graph_impl", "none") not in (None, "none"):
        problems.append("CUDA graphs (the injection hooks are not captured)")
    if problems:
        raise NotImplementedError("Engram does not support: " + "; ".join(problems))
    n_layers = len(model.decoder.layers)
    bad = [l for l in cfg.layer_ids if not 0 <= l < n_layers]
    if bad:
        raise ValueError(f"engram layer ids {bad} out of range for {n_layers} decoder layers")


def attach_engram(
    model,
    cfg: EngramConfig,
    eod_id: Optional[int] = None,
    compression_lookup: Optional[torch.Tensor] = None,
):
    """Add Engram to a Megatron-Core GPTModel in place and return it.

    Call before the model is wrapped (Float16Module / DDP), e.g. from a pre-wrap hook,
    so dense parameters get the same precision and gradient handling as the rest.
    Sparse tables are allocated directly on the current CUDA device in fp32.
    """
    _check_supported(model, cfg)
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
    model.engram = EngramMemory(
        cfg,
        vocab_size=model.vocab_size,
        hidden_size=model.config.hidden_size,
        eod_id=eod_id,
        compression_lookup=compression_lookup,
        device=device,
    )
    model.register_forward_pre_hook(_capture_input_ids, with_kwargs=True)
    for layer_id in cfg.layer_ids:
        hook = functools.partial(_inject_before_layer, model.engram, layer_id)
        model.decoder.layers[layer_id].register_forward_pre_hook(hook, with_kwargs=True)
    return model


def sparse_embeddings(model_chunks) -> List[MultiHeadEmbedding]:
    """All sparse Engram tables in (possibly wrapped) model chunks."""
    return [m for chunk in model_chunks for m in chunk.modules()
            if isinstance(m, MultiHeadEmbedding) and m.sparse]


def count_parameters(model) -> Dict[str, int]:
    layers = model.engram.layers.values()
    tables = sum(m.embedding.table_tensor.numel() for m in layers)
    dense = sum(p.numel() for m in layers for p in m.dense_parameters())
    return {"engram_tables": tables, "engram_dense": dense}


# --------------------------------------------------------------------------------------
# Wiring into Megatron's training entry point
# --------------------------------------------------------------------------------------


def add_engram_args(parser):
    g = parser.add_argument_group(title="engram")
    g.add_argument("--engram-layers", type=int, nargs="+", default=None,
                   help="0-based decoder layer ids that get an Engram module. Engram is off if unset.")
    g.add_argument("--engram-max-ngram", type=int, default=3)
    g.add_argument("--engram-heads-per-ngram", type=int, default=8)
    g.add_argument("--engram-dim-per-ngram", type=int, default=512,
                   help="Embedding width per n-gram order, split over its heads.")
    g.add_argument("--engram-table-size", type=int, nargs="+", default=None,
                   help="Approximate rows per hash head, one value per order (2-gram, 3-gram, ...). "
                        "A single value is used for all orders. Default: 5x the vocabulary size.")
    g.add_argument("--engram-kernel-size", type=int, default=4)
    g.add_argument("--engram-seed", type=int, default=0)
    g.add_argument("--engram-pad-token-id", type=int, default=None,
                   help="Pad n-grams at the sequence start with this token id (as the demo does) "
                        "instead of a dedicated padding id.")
    g.add_argument("--engram-no-eod-reset", action="store_true",
                   help="Allow n-grams to span document boundaries in packed sequences.")
    g.add_argument("--engram-eod-token-id", type=int, default=None,
                   help="Token that separates documents, for the n-gram reset (default: the "
                        "tokenizer's EOD). Useful when EOD also ends chat turns.")
    g.add_argument("--engram-table-init", choices=("zeros", "normal"), default="zeros")
    g.add_argument("--engram-no-projection-bias", action="store_true")
    g.add_argument("--engram-table-optimizer", choices=TABLE_OPTIMIZERS, default="megatron",
                   help="'megatron': dense tables trained by Megatron's optimizer. Otherwise fp32 "
                        "tables with sparse gradients, updated with this optimizer.")
    g.add_argument("--engram-table-lr", type=float, default=None,
                   help="Peak table learning rate; follows Megatron's warmup/decay schedule.")
    g.add_argument("--engram-table-grad-clip", type=float, default=0.0,
                   help="Clip the global norm of sparse table gradients (0 = off).")
    g.add_argument("--engram-dense-lr-mult", type=float, default=1.0,
                   help="Learning-rate multiplier for Engram's projections, norms and conv.")
    g.add_argument("--engram-compression-map", type=str, default=None,
                   help="Token-id compression map from scripts/build_compression_map.py.")
    return parser


def engram_config_from_args(args, model_config, vocab_size: int) -> EngramConfig:
    """Build the EngramConfig from `--engram-*` args; init scale and norm eps come from the
    backbone's TransformerConfig so they always match the model."""
    orders = args.engram_max_ngram - 1
    sizes = args.engram_table_size or [5 * vocab_size]
    if len(sizes) == 1:
        sizes = sizes * orders
    return EngramConfig(
        layer_ids=list(args.engram_layers),
        max_ngram_size=args.engram_max_ngram,
        n_head_per_ngram=args.engram_heads_per_ngram,
        n_embed_per_ngram=args.engram_dim_per_ngram,
        table_size=list(sizes),
        kernel_size=args.engram_kernel_size,
        seed=args.engram_seed,
        pad_token_id=args.engram_pad_token_id,
        reset_at_eod=not args.engram_no_eod_reset,
        table_init=args.engram_table_init,
        init_std=model_config.init_method_std,
        projection_bias=not args.engram_no_projection_bias,
        norm_eps=model_config.layernorm_epsilon,
        table_optimizer=args.engram_table_optimizer,
        table_lr=args.engram_table_lr,
        table_grad_clip=args.engram_table_grad_clip,
        dense_lr_mult=args.engram_dense_lr_mult,
        compression_map=args.engram_compression_map,
    )


def _pre_wrap_hook(model_chunks):
    from megatron.training import get_args, get_tokenizer

    args = get_args()
    if args.engram_table_optimizer != "megatron" and args.calculate_per_token_loss:
        raise NotImplementedError("sparse Engram tables assume mean-reduced losses")
    eod_id = args.engram_eod_token_id
    if eod_id is None:
        try:
            eod_id = get_tokenizer().eod
        except Exception:  # tokenizer without an EOD token
            logger.warning("No EOD token id available; Engram n-grams may span document boundaries")
        # Record the id actually used: checkpoints store `args`, and export_hf.py reads it there.
        args.engram_eod_token_id = eod_id
    lookup = torch.load(args.engram_compression_map) if args.engram_compression_map else None
    for model in model_chunks:
        cfg = engram_config_from_args(args, model.config, model.vocab_size)
        attach_engram(model, cfg, eod_id=eod_id, compression_lookup=lookup)
        if torch.distributed.get_rank() == 0:
            n = count_parameters(model)
            print(f"> Engram at layers {cfg.layer_ids}: {n['engram_tables'] / 1e9:.3f}B table params "
                  f"({cfg.table_optimizer}), {n['engram_dense'] / 1e6:.2f}M dense params", flush=True)
    return model_chunks


def _lr_scale(optimizer) -> float:
    """Where Megatron's schedule is now, as a fraction of the peak LR (warmup/decay)."""
    for group in optimizer.param_groups:
        if group.get("max_lr", 0) > 0:
            return group["lr"] / group["max_lr"]
    return 1.0


def _check_tables_in_sync(tables: List[torch.Tensor], group) -> float:
    """Largest relative difference of the table checksums across data-parallel ranks.

    Every rank applies the same averaged sparse gradients, so the tables must stay
    identical; this catches a broken gradient exchange early. Returns 0 when in sync.
    """
    sums = torch.stack([t.detach().double().sum() for t in tables])
    world = torch.distributed.get_world_size(group)
    gathered = [torch.empty_like(sums) for _ in range(world)]
    torch.distributed.all_gather(gathered, sums, group=group)
    ref = gathered[0]
    return max(float(((g - ref).abs() / ref.abs().clamp_min(1e-12)).max()) for g in gathered)


def _add_sparse_table_step(model_chunks, optimizer, args) -> None:
    """Run the sparse table update right after each Megatron optimizer step."""
    from megatron.core import parallel_state

    embeddings = sparse_embeddings(model_chunks)
    if not embeddings or optimizer is None:
        return
    tables = SparseTableOptimizer(
        tables=[e.table for e in embeddings],
        states=[e.table_state for e in embeddings],
        kind=args.engram_table_optimizer,
        lr=args.engram_table_lr,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
        grad_clip=args.engram_table_grad_clip,
        group=parallel_state.get_data_parallel_group(),
    )
    megatron_step = optimizer.step
    steps = [0]
    check_sync = os.environ.get("ENGRAM_CHECK_SYNC") == "1"  # debugging aid, costs a sum per table

    @functools.wraps(megatron_step)
    def step_with_tables(*a, **kw):
        result = megatron_step(*a, **kw)
        update_successful = result[0] if isinstance(result, tuple) else True
        if update_successful:
            tables.step(lr_scale=_lr_scale(optimizer))
            steps[0] += 1
            if steps[0] % args.log_interval == 0:
                sync = _check_tables_in_sync(tables.tables, tables.group) if check_sync else None
                if torch.distributed.get_rank() == 0:
                    print(f" engram tables | grad norm {tables.last_grad_norm:.4g} | "
                          f"rows updated {tables.last_rows} | lr {tables.lr * _lr_scale(optimizer):.4g}"
                          + (f" | max rank difference {sync:.3g}" if sync is not None else ""),
                          flush=True)
        else:
            tables.zero_grad()  # Megatron skipped this step; skip the tables too
        return result

    optimizer.step = step_with_tables


def install() -> None:
    """Patch Megatron's GPT pretraining entry point to support `--engram-*` arguments.

    Call this before running `pretrain_gpt.py` (see scripts/pretrain_gpt_engram.py).
    """
    import megatron.training.argument_utils as argument_utils
    import megatron.training.arguments as arguments
    import megatron.training.training as training
    from megatron.core.optimizer.optimizer_config import ParamKey

    # 1. Extra command-line arguments, composed with whatever pretrain_gpt already adds.
    parse = arguments.parse_and_validate_args

    @functools.wraps(parse)
    def parse_with_engram(*a, extra_args_provider=None, **kw):
        def provider(parser):
            if extra_args_provider is not None:
                parser = extra_args_provider(parser)
            return add_engram_args(parser)

        return parse(*a, extra_args_provider=provider, **kw)

    arguments.parse_and_validate_args = parse_with_engram

    # 2. Attach Engram right after the model is built, before precision/DDP wrapping.
    build_cfg = argument_utils.gpt_config_from_args

    @functools.wraps(build_cfg)
    def gpt_config_with_engram(args, *a, **kw):
        model_cfg = build_cfg(args, *a, **kw)
        if getattr(args, "engram_layers", None):
            model_cfg.pre_wrap_hooks.append(_pre_wrap_hook)
        return model_cfg

    argument_utils.gpt_config_from_args = gpt_config_with_engram

    # 3. Optimizer rules for Engram parameters. Megatron merges all rules that match a
    #    parameter, so these compose with its own (e.g. no weight decay on biases).
    overrides = training.get_standard_config_overrides

    @functools.wraps(overrides)
    def overrides_with_engram(config):
        from megatron.training import get_args

        args = get_args()
        result = overrides(config=config)
        min_ratio = (config.min_lr or 0.0) / config.lr if config.lr else 0.0
        table_rule = {"wd_mult": 0.0}  # tables are embeddings
        if getattr(args, "engram_table_lr", None) is not None:
            table_rule.update(max_lr=args.engram_table_lr, min_lr=args.engram_table_lr * min_ratio)
        result[ParamKey(attr=TABLE_ATTR)] = table_rule
        mult = getattr(args, "engram_dense_lr_mult", 1.0)
        if mult != 1.0:
            result[ParamKey(attr=DENSE_ATTR)] = {"max_lr": config.lr * mult,
                                                 "min_lr": (config.min_lr or 0.0) * mult}
        return result

    training.get_standard_config_overrides = overrides_with_engram

    # 4. Sparse tables live outside Megatron's optimizer; update them after its step.
    setup = training.setup_model_and_optimizer

    @functools.wraps(setup)
    def setup_with_sparse_tables(*a, **kw):
        from megatron.training import get_args

        model, optimizer, scheduler = setup(*a, **kw)
        args = get_args()
        if getattr(args, "engram_layers", None) and args.engram_table_optimizer != "megatron":
            _add_sparse_table_step(model, optimizer, args)
        return model, optimizer, scheduler

    training.setup_model_and_optimizer = setup_with_sparse_tables
