import numpy as np
import pytest
import torch

from megatron_engram import Engram, EngramConfig, NgramHasher
from megatron_engram.hashing import hash_multipliers, table_primes

VOCAB = 1000


def small_cfg(**kw):
    base = dict(layer_ids=[1, 3], max_ngram_size=3, n_head_per_ngram=4, n_embed_per_ngram=32,
                table_size=[503, 701], kernel_size=4, table_init="normal")
    base.update(kw)
    return EngramConfig(**base)


def reference_hashes(ids: np.ndarray, cfg: EngramConfig, layer_id: int, pad_id: int, hash_vocab: int):
    """`NgramHashMapping._get_ngram_hashes` from deepseek-ai/Engram, verbatim logic."""
    B, T = ids.shape
    multipliers = np.array(hash_multipliers(cfg, hash_vocab)[layer_id], dtype=np.int64)
    sizes = table_primes(cfg)[layer_id]

    def shift_k(k):
        if k == 0:
            return ids
        return np.pad(ids, ((0, 0), (k, 0)), mode="constant", constant_values=pad_id)[:, :T]

    shifts = [shift_k(k) for k in range(cfg.max_ngram_size)]
    out = []
    for n in range(2, cfg.max_ngram_size + 1):
        mix = shifts[0] * multipliers[0]
        for k in range(1, n):
            mix = np.bitwise_xor(mix, shifts[k] * multipliers[k])
        for j in range(cfg.n_head_per_ngram):
            out.append(mix % sizes[(n - 2) * cfg.n_head_per_ngram + j])
    return np.stack(out, axis=2)


def test_primes_are_distinct_and_large_enough():
    cfg = small_cfg()
    primes = table_primes(cfg)
    flat = [p for l in cfg.layer_ids for p in primes[l]]
    assert len(set(flat)) == len(flat)
    for l in cfg.layer_ids:
        for order in range(cfg.num_orders):
            head_primes = primes[l][order * cfg.n_head_per_ngram:(order + 1) * cfg.n_head_per_ngram]
            assert min(head_primes) >= cfg.table_size[order]


def test_hashes_match_reference_implementation():
    cfg = small_cfg(reset_at_eod=False)
    hasher = NgramHasher(cfg, VOCAB)
    ids = torch.randint(0, VOCAB, (3, 50))
    ours = hasher(ids)
    for l in cfg.layer_ids:
        ref = reference_hashes(ids.numpy(), cfg, l, pad_id=hasher.pad_id, hash_vocab=VOCAB + 1)
        np.testing.assert_array_equal(ours[l].numpy(), ref)


def test_hashes_within_table_bounds():
    cfg = small_cfg()
    hasher = NgramHasher(cfg, VOCAB)
    ids = torch.randint(0, VOCAB, (2, 64))
    for li, l in enumerate(cfg.layer_ids):
        h = hasher(ids)[l]
        assert h.min() >= 0
        assert (h < hasher.primes[li]).all()


def test_ngrams_reset_at_document_boundary():
    cfg = small_cfg()
    hasher = NgramHasher(cfg, VOCAB)
    eod = 7
    doc2 = torch.tensor([[11, 12, 13, 14]])
    packed = torch.cat([torch.tensor([[21, 22, eod]]), doc2], dim=1)
    for l in cfg.layer_ids:
        torch.testing.assert_close(hasher(packed, eod_id=eod)[l][:, 3:], hasher(doc2, eod_id=eod)[l])
        # Without the reset, the first tokens of doc2 see the previous document.
        assert not torch.equal(hasher(packed)[l][:, 3:], hasher(doc2)[l])


@pytest.mark.parametrize("reset_at_eod", [True, False])
def test_hash_windows_match_full_sequence(reset_at_eod):
    """Hashing each token from its short window of history (what an inference engine keeps
    per request) equals hashing the whole sequence, at sequence and document starts too."""
    cfg = small_cfg(reset_at_eod=reset_at_eod)
    hasher = NgramHasher(cfg, VOCAB)
    eod = 7
    ids = torch.randint(8, VOCAB, (1, 40))
    ids[0, [5, 6, 20]] = eod  # two EODs in a row, and one more later
    full = hasher(ids, eod_id=eod)
    hist = cfg.max_ngram_size - 1
    padded = torch.cat([torch.full((1, hist), -1), ids], dim=1)[0]
    windows = padded.unfold(0, hist + 1, 1)  # [40, max_ngram]
    for l, h in hasher.hash_windows(windows, eod_id=eod).items():
        torch.testing.assert_close(h, full[l][0])


def test_compression_merges_ids():
    cfg = small_cfg(reset_at_eod=False)
    lookup = torch.arange(VOCAB)
    lookup[5] = 4  # token 5 is a variant of token 4
    hasher = NgramHasher(cfg, VOCAB, compression_lookup=lookup)
    a = hasher(torch.tensor([[1, 2, 4, 3]]))
    b = hasher(torch.tensor([[1, 2, 5, 3]]))
    for l in cfg.layer_ids:
        torch.testing.assert_close(a[l], b[l])


def _module(cfg, hidden=64, seq_first=False):
    hasher = NgramHasher(cfg, VOCAB)
    return hasher, Engram(cfg, hidden, hasher.table_rows[cfg.layer_ids[0]], seq_first=seq_first)


def test_output_is_causal():
    torch.manual_seed(0)
    cfg = small_cfg()
    hasher, engram = _module(cfg)
    ids = torch.randint(0, VOCAB, (2, 40))
    h = torch.randn(2, 40, 64)
    out = engram(h, hasher(ids)[cfg.layer_ids[0]])

    t = 25
    ids2, h2 = ids.clone(), h.clone()
    ids2[:, t:] = torch.randint(0, VOCAB, (2, 40 - t))
    h2[:, t:] = torch.randn(2, 40 - t, 64)
    out2 = engram(h2, hasher(ids2)[cfg.layer_ids[0]])
    torch.testing.assert_close(out[:, :t], out2[:, :t])
    assert not torch.allclose(out[:, t:], out2[:, t:])


def test_seq_first_layout_matches_batch_first():
    torch.manual_seed(0)
    cfg = small_cfg()
    hasher, bsh = _module(cfg, seq_first=False)
    _, sbh = _module(cfg, seq_first=True)
    sbh.load_state_dict(bsh.state_dict())
    ids = torch.randint(0, VOCAB, (2, 30))
    h = torch.randn(2, 30, 64)
    hid = hasher(ids)[cfg.layer_ids[0]]
    out_bsh = bsh(h, hid)
    out_sbh = sbh(h.transpose(0, 1), hid.transpose(0, 1))
    torch.testing.assert_close(out_bsh, out_sbh.transpose(0, 1))


def test_hashes_match_reference_with_real_pad_token():
    """With a real padding token (as the demo and a Hugging Face trainer use), the hashes
    are bit-identical to the reference, including the multiplier bound."""
    cfg = small_cfg(reset_at_eod=False, pad_token_id=2)
    hasher = NgramHasher(cfg, VOCAB)
    ids = torch.randint(0, VOCAB, (3, 50))
    for l in cfg.layer_ids:
        ref = reference_hashes(ids.numpy(), cfg, l, pad_id=2, hash_vocab=VOCAB)
        np.testing.assert_array_equal(hasher(ids)[l].numpy(), ref)


def test_incremental_conv_matches_full_sequence():
    """Feeding a sequence in chunks with the conv state (as during cached generation)
    gives the same output as one pass over the whole sequence."""
    torch.manual_seed(0)
    cfg = small_cfg()
    hasher, engram = _module(cfg)
    ids = torch.randint(0, VOCAB, (2, 30))
    h = torch.randn(2, 30, 64)
    hid = hasher(ids)[cfg.layer_ids[0]]
    full = engram(h, hid)
    state = torch.zeros(2, engram.conv_state_len, 64)
    outs, start = [], 0
    for size in (7, 1, 1, 13, 8):
        out, state = engram(h[:, start:start + size], hid[:, start:start + size], conv_state=state)
        outs.append(out)
        start += size
    torch.testing.assert_close(torch.cat(outs, dim=1), full)


@pytest.mark.parametrize("optimizer", ["megatron", "sgd"])
def test_zero_tables_are_identity_but_trainable(optimizer):
    cfg = small_cfg(table_init="zeros", table_optimizer=optimizer, table_lr=0.1)
    hasher, engram = _module(cfg)
    ids = torch.randint(0, VOCAB, (2, 20))
    h = torch.randn(2, 20, 64)
    out = engram(h, hasher(ids)[cfg.layer_ids[0]])
    assert torch.count_nonzero(out) == 0
    (out * torch.randn_like(out)).sum().backward()
    grad = engram.embedding.table_tensor.grad
    assert grad is not None and grad.is_sparse == (optimizer != "megatron")
    assert grad.coalesce().values().abs().sum() > 0 if grad.is_sparse else grad.abs().sum() > 0


def _sparse_setup(kind, seed=0):
    torch.manual_seed(seed)
    cfg = small_cfg(table_optimizer=kind, table_lr=0.1)
    hasher, engram = _module(cfg)
    ids = torch.randint(0, 30, (2, 25))  # small id range -> repeated n-grams
    h = torch.randn(2, 25, 64)
    out = engram(h, hasher(ids)[cfg.layer_ids[0]])
    (out * torch.randn_like(out)).sum().backward()
    return engram.embedding


@pytest.mark.parametrize("kind", ["sgd", "sparse_adam", "rowwise_adagrad"])
def test_sparse_optimizers_match_dense_reference(kind):
    from megatron_engram.sparse import SparseTableOptimizer

    emb = _sparse_setup(kind)
    table = emb.table
    dense_grad = table.grad.to_dense()
    rows = dense_grad.abs().sum(1).nonzero().squeeze(1)
    before = table.detach().clone()
    lr, (b1, b2), eps = 0.1, (0.9, 0.999), 1e-8

    opt = SparseTableOptimizer([table], [emb.table_state], kind, lr=lr, betas=(b1, b2), eps=eps)
    opt.step(lr_scale=0.5)
    assert table.grad is None

    g, expected = dense_grad[rows], before.clone()
    lr = lr * 0.5
    if kind == "sgd":
        expected[rows] -= lr * g
    elif kind == "sparse_adam":
        m, v = (1 - b1) * g, (1 - b2) * g * g
        expected[rows] -= lr * (m / (1 - b1)) / ((v / (1 - b2)).sqrt() + eps)
    else:
        s = g.square().mean(1)
        expected[rows] -= lr * g / (s.sqrt() + eps).unsqueeze(1)
    torch.testing.assert_close(table.detach(), expected)
    untouched = torch.ones(table.shape[0], dtype=torch.bool)
    untouched[rows] = False
    torch.testing.assert_close(table.detach()[untouched], before[untouched])  # lazy updates


def test_sparse_state_dict_round_trip():
    from megatron_engram.sparse import SparseTableOptimizer

    emb = _sparse_setup("sparse_adam")
    SparseTableOptimizer([emb.table], [emb.table_state], "sparse_adam", lr=0.1).step()
    sd = emb.state_dict()
    assert {"weight", "table_state.exp_avg", "table_state.exp_avg_sq", "table_state.step"} <= set(sd)
    fresh = _sparse_setup("sparse_adam", seed=1)
    fresh.load_state_dict(sd)  # strict
    torch.testing.assert_close(fresh.table.detach(), emb.table.detach())
    torch.testing.assert_close(fresh.table_state["exp_avg_sq"], emb.table_state["exp_avg_sq"])
    assert "weight" not in dict(fresh.named_parameters())  # still invisible to optimizers


# ---------------------------------------------------------------------------------------
# Megatron-Core integration (needs a GPU and megatron-core)
# ---------------------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def megatron_env():
    import os

    pytest.importorskip("megatron.core")
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29511")
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group("nccl", rank=0, world_size=1)
    parallel_state.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    yield
    parallel_state.destroy_model_parallel()


def _tiny_gpt(engram=True, **engram_kw):
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.transformer.transformer_config import TransformerConfig

    from megatron_engram.megatron import attach_engram

    torch.manual_seed(0)
    config = TransformerConfig(num_layers=4, hidden_size=64, num_attention_heads=4,
                               use_cpu_initialization=True, bf16=False)
    model = GPTModel(config, get_gpt_layer_with_transformer_engine_spec(), vocab_size=VOCAB,
                     max_sequence_length=64)
    if engram:
        attach_engram(model, small_cfg(**engram_kw), eod_id=0)
    return model.cuda().eval()


def _batch():
    ids = torch.randint(1, VOCAB, (2, 32), device="cuda")
    pos = torch.arange(32, device="cuda").unsqueeze(0).expand(2, -1)
    return ids, pos


@needs_gpu
def test_megatron_zero_tables_match_backbone(megatron_env):
    base = _tiny_gpt(engram=False)
    with_engram = _tiny_gpt(table_init="zeros")
    # Same seed, same backbone weights; engram params are extra.
    missing = with_engram.load_state_dict(base.state_dict(), strict=False)
    assert all(k.startswith("engram.") for k in missing.missing_keys)
    assert not missing.unexpected_keys
    ids, pos = _batch()
    with torch.no_grad():
        torch.testing.assert_close(with_engram(ids, pos, None), base(ids, pos, None))


@needs_gpu
def test_megatron_engram_changes_output_and_gets_gradients(megatron_env):
    model = _tiny_gpt().train()
    ids, pos = _batch()
    model(ids, pos, None, labels=ids).float().mean().backward()
    for l, m in model.engram.layers.items():
        assert m.embedding.weight.grad is not None and m.embedding.weight.grad.abs().sum() > 0, l
        assert getattr(m.embedding.weight, "is_engram_table", False)
        assert getattr(m.value_proj.weight, "is_engram_dense", False)
    # The backbone keeps its own parameter names; Engram lives under `engram.`.
    names = [n for n, _ in model.named_parameters()]
    assert any(n.startswith("decoder.layers.0.") for n in names)
    assert any(n.startswith("engram.layers.1.") for n in names)


@needs_gpu
def test_megatron_sparse_tables(megatron_env):
    model = _tiny_gpt(table_optimizer="sparse_adam", table_lr=1e-2).train()
    ids, pos = _batch()
    model(ids, pos, None, labels=ids).float().mean().backward()
    for m in model.engram.layers.values():
        table = m.embedding.table
        assert table.is_cuda and table.dtype == torch.float32
        assert table.grad is not None and table.grad.is_sparse
        assert all(p is not table for p in model.parameters())  # hidden from DDP/optimizer
    # ...but part of the distributed checkpoint, with its optimizer state.
    keys = set(model.sharded_state_dict().keys())
    assert "engram.layers.1.embedding.weight" in keys
    assert "engram.layers.1.embedding.table_state.exp_avg" in keys


# ---------------------------------------------------------------------------------------
# Hugging Face model (needs transformers with Qwen3.5)
# ---------------------------------------------------------------------------------------


def _tiny_hf_model():
    pytest.importorskip("transformers.models.qwen3_5")
    from megatron_engram.configuration_qwen3_5_engram import Qwen3_5EngramConfig
    from megatron_engram.modeling_qwen3_5_engram import Qwen3_5EngramForCausalLM

    engram = dict(layer_ids=[1, 2], max_ngram_size=3, n_head_per_ngram=2, n_embed_per_ngram=32,
                  table_size=[101, 103], kernel_size=4, seed=0, reset_at_eod=True,
                  table_init="normal", projection_bias=False, eod_token_id=7)
    cfg = Qwen3_5EngramConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        tie_word_embeddings=True, engram=engram)
    torch.manual_seed(0)
    return Qwen3_5EngramForCausalLM(cfg)


def test_hf_save_load_round_trip(tmp_path):
    """from_pretrained builds the model on the meta device and only fills in saved
    tensors, so every buffer Engram needs must be saved (this once broke the hashing)."""
    from megatron_engram.modeling_qwen3_5_engram import Qwen3_5EngramForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _tiny_hf_model().to(device).eval()
    model.save_pretrained(tmp_path)
    loaded = Qwen3_5EngramForCausalLM.from_pretrained(tmp_path).to(device).eval()
    torch.testing.assert_close(loaded.engram.hasher.primes, model.engram.hasher.primes)
    ids = torch.randint(8, VOCAB, (2, 20), device=device)
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids).logits, model(ids).logits)
        loaded.engram_enabled = False
        assert not torch.allclose(loaded(ids).logits, model(ids).logits)  # Engram is active


def test_hf_cached_generation_matches_uncached():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _tiny_hf_model().to(device).eval()
    ids = torch.randint(8, VOCAB, (2, 12), device=device)
    gen = dict(max_new_tokens=10, do_sample=False, pad_token_id=0)
    cached = model.generate(ids, use_cache=True, **gen)
    uncached = model.generate(ids, use_cache=False, **gen)
    assert torch.equal(cached, uncached)
