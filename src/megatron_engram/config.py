"""Engram hyperparameters, independent of any training framework."""

from dataclasses import dataclass, field
from typing import List, Optional

TABLE_OPTIMIZERS = ("megatron", "sgd", "sparse_adam", "rowwise_adagrad")


@dataclass
class EngramConfig:
    """Configuration of the Engram n-gram memory (DeepSeek, 2026).

    Defaults follow the official demo (`deepseek-ai/Engram`, `engram_demo_v1.py`)
    except where noted.
    """

    layer_ids: List[int] = field(default_factory=lambda: [1, 15])
    """0-based indices of the decoder layers that get an Engram module. The module
    runs just before that layer and adds its output to the residual stream."""

    max_ngram_size: int = 3
    """Use n-grams of order 2..max_ngram_size (the demo uses 2-grams and 3-grams)."""

    n_head_per_ngram: int = 8
    """Hash heads per n-gram order. Each head is its own hash function into its own
    table, so a collision in one head is unlikely to repeat in the others."""

    n_embed_per_ngram: int = 512
    """Embedding width per n-gram order, split evenly over its heads
    (512 / 8 heads = 64 dims per head)."""

    table_size: List[int] = field(default_factory=lambda: [129280 * 5, 129280 * 5])
    """Approximate rows per hash head for each order (2-gram, 3-gram, ...). The actual
    size is the next unused prime above this value, so every head hashes modulo a
    different prime."""

    kernel_size: int = 4
    """Kernel of the causal depthwise convolution applied to the Engram output. Its
    dilation is max_ngram_size, as in the demo."""

    seed: int = 0
    """Seed for the hash multipliers. Changing it changes the addressing, so it must
    stay fixed for the lifetime of a checkpoint."""

    pad_token_id: Optional[int] = None
    """Token id used for positions before the start of a sequence. The demo uses a real
    token id (the tokenizer's pad token); None uses a dedicated id past the vocabulary."""

    reset_at_eod: bool = True
    """Do not form n-grams across a document boundary in packed sequences. The demo
    hashes single documents, so it has no equivalent."""

    table_init: str = "zeros"
    """"zeros" makes Engram an exact identity at initialisation (with zero-initialised
    biases): tables learn first, through the randomly initialised projections, and
    rows that never receive an update contribute nothing. "normal" draws the tables
    from N(0, init_std), closer to the demo (which keeps PyTorch's N(0, 1))."""

    init_std: float = 0.02
    """Std of the normal init for projections (and tables if table_init="normal")."""

    projection_bias: bool = True
    """Biases on the key/value projections, as in the demo. Without them an all-zero
    table row stays an exact no-op for the whole of training."""

    norm_eps: float = 1e-6

    table_optimizer: str = "megatron"
    """How the tables are trained:
    - "megatron": ordinary dense parameters, updated by the host framework's optimizer;
    - "sgd", "sparse_adam", "rowwise_adagrad": fp32 tables with sparse gradients,
      updated only on the rows looked up in the step (see `sparse.py`)."""

    table_lr: Optional[float] = None
    """Peak learning rate of the tables. Required for the sparse optimizers; for
    "megatron" it defaults to the backbone's learning rate."""

    table_grad_clip: float = 0.0
    """Clip the global norm of the sparse table gradients to this value (0 = off)."""

    dense_lr_mult: float = 1.0
    """Learning-rate multiplier for Engram's dense parameters (projections, norms, conv)."""

    compression_map: Optional[str] = None
    """Path to a token-id -> compressed-id map (see `build_compression_map`). If
    unset, raw token ids are hashed."""

    @property
    def num_orders(self) -> int:
        return self.max_ngram_size - 1

    @property
    def num_heads(self) -> int:
        return self.num_orders * self.n_head_per_ngram

    @property
    def head_dim(self) -> int:
        assert self.n_embed_per_ngram % self.n_head_per_ngram == 0
        return self.n_embed_per_ngram // self.n_head_per_ngram

    @property
    def memory_dim(self) -> int:
        """Width of the concatenated memory vector fed to the projections."""
        return self.num_orders * self.n_embed_per_ngram

    @property
    def sparse_tables(self) -> bool:
        return self.table_optimizer != "megatron"

    def validate(self) -> None:
        assert self.max_ngram_size >= 2, "Engram needs at least 2-grams"
        assert len(self.table_size) == self.num_orders, (
            f"table_size needs one entry per n-gram order (2..{self.max_ngram_size}), "
            f"got {self.table_size}"
        )
        assert len(set(self.layer_ids)) == len(self.layer_ids), "duplicate layer_ids"
        assert self.table_init in ("zeros", "normal"), self.table_init
        assert self.table_optimizer in TABLE_OPTIMIZERS, self.table_optimizer
        if self.sparse_tables:
            assert self.table_lr is not None, f"table_lr is required for {self.table_optimizer}"
        _ = self.head_dim
