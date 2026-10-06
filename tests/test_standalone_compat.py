"""Tests for the changes merged from a standalone export (`q35_engram_standalone`)
and for the inference fixes made alongside them.

- HF model: a new cache object that happens to get a freed cache's id() starts fresh.
- vLLM Engram layer: state handling with chunked prefill, decodes, a 1-token prompt in a
  stale state slot, and CUDA-graph padding rows (needs vllm importable; runs on CPU).
- scripts/make_vllm_package.py: the bundled code is self-contained and registers itself.
- scripts/export_hf.py: which EOD token the export records.
"""

import ast
import importlib
import importlib.util
import pathlib
import sys
import types

import pytest
import torch

from megatron_engram import Engram, EngramConfig, NgramHasher

ROOT = pathlib.Path(__file__).resolve().parents[1]
VOCAB = 1000


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# HF's Qwen3.5 uses the causal_conv1d CUDA kernel whenever it is installed, also for CPU tensors,
# so tests that run the model use the GPU when there is one (as in test_engram.py).
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _tiny_hf_model(seed=0):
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
    torch.manual_seed(seed)
    return Qwen3_5EngramForCausalLM(cfg).eval()


# ---------------------------------------------------------------------------------------
# Hugging Face model: which calls continue the Engram state
# ---------------------------------------------------------------------------------------


def test_hf_new_cache_object_with_recycled_id_starts_fresh():
    """generate() passes a new cache object on its first call. CPython often gives it the
    id() of the previous, freed cache; that must not continue the previous state."""
    mem = _tiny_hf_model().engram

    class Cache:
        pass

    ids = torch.randint(8, VOCAB, (1, 6))
    cache = Cache()
    mem.begin(ids, None, cache)
    mem._conv_state = {1: torch.ones(1, 9, 64)}  # as a forward pass leaves it
    mem.end(cache)
    mem.begin(ids, None, cache)  # the same object: continues
    assert 1 in mem._conv_state
    mem.end(cache)

    old_id = id(cache)
    del cache
    keep = []  # hold non-matching objects, so the allocator moves on to other addresses
    for _ in range(1000):
        new = Cache()
        if id(new) == old_id:
            break
        keep.append(new)
    else:
        pytest.skip("the allocator did not reuse the freed cache's id")
    mem.begin(ids, None, new)
    assert mem._conv_state == {}


def test_hf_consecutive_cached_generations_start_fresh():
    """An eval loop of cached generate() calls: every prefill matches an uncached pass."""
    model, reference = _tiny_hf_model().to(DEVICE), _tiny_hf_model().to(DEVICE)  # same seed, same weights
    logits = []
    model.lm_head.register_forward_hook(lambda m, i, o: logits.append(o[:, -1].detach().clone()))
    torch.manual_seed(1)
    with torch.no_grad():
        for _ in range(20):
            ids = torch.randint(8, VOCAB, (1, 12), device=DEVICE)
            logits.clear()
            model.generate(ids, use_cache=True, max_new_tokens=3, do_sample=False, pad_token_id=0)
            # GPU kernels for the cached and uncached paths differ by ~2e-4; a stale Engram state
            # (the bug this guards against) gives differences of ~0.1.
            torch.testing.assert_close(logits[0], reference(ids, use_cache=False).logits[:, -1],
                                       atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------------------
# vLLM Engram layer (needs vllm importable; runs on CPU with fake metadata)
# ---------------------------------------------------------------------------------------


def _metadata(dec_slots=(), pre_slots=(), pre_lens=(), pre_has_state=()):
    starts = [0]
    for n in pre_lens:
        starts.append(starts[-1] + n)
    return types.SimpleNamespace(
        num_decode_tokens=len(dec_slots), num_prefill_tokens=sum(pre_lens),
        state_indices_tensor_d=torch.tensor(dec_slots, dtype=torch.int32),
        query_start_loc_p=torch.tensor(starts, dtype=torch.int32),
        state_indices_tensor_p=torch.tensor(pre_slots, dtype=torch.int32),
        has_initial_states_p=torch.tensor(pre_has_state, dtype=torch.bool) if pre_lens else None,
        num_accepted_tokens=None,
    )


def test_vllm_engram_layer_state(monkeypatch):
    """Three requests through four vLLM steps. Every token's Engram output must equal a
    full-sequence pass over its own request, whatever the slots held before, and no slot
    other than the requests' own may change."""
    pytest.importorskip("vllm")
    from megatron_engram import vllm_model

    prefix = "engram.layers.1"
    ctx = {}
    monkeypatch.setattr(vllm_model, "get_current_vllm_config", lambda: types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(static_forward_context=ctx)))
    cfg = EngramConfig(layer_ids=[1], max_ngram_size=3, n_head_per_ngram=2, n_embed_per_ngram=16,
                       table_size=[101, 103], kernel_size=4, table_init="normal")
    hidden, eod = 32, 7
    hasher = NgramHasher(cfg, VOCAB)
    torch.manual_seed(0)
    layer = vllm_model.EngramLayer(cfg, hidden, 1, hasher, eod, torch.float32, prefix=prefix).eval()

    # Stale state from earlier requests in every slot. Slot 0 is vLLM's null block.
    num_slots = 6
    conv_state = torch.randn(num_slots, layer.conv_state_len, hidden)
    history = torch.randint(8, VOCAB, (num_slots, layer.history_len)).float()
    layer.kv_cache = (conv_state, history)
    untouched = {s: (conv_state[s].clone(), history[s].clone()) for s in (0, 1, 5)}

    toks = {"a": torch.randint(8, VOCAB, (10,)), "b": torch.randint(8, VOCAB, (6,)),
            "c": torch.randint(8, VOCAB, (2,))}
    toks["a"][6] = eod  # a document boundary inside a prefill chunk
    hid = {r: torch.randn(len(t), hidden) for r, t in toks.items()}
    slot = {"a": 2, "b": 4, "c": 3}
    got = {r: [None] * len(t) for r, t in toks.items()}

    def step(decodes, prefills, pad_rows=0):
        """decodes: [(request, position)]; prefills: [(request, start, end)]. vLLM orders
        decodes first; CUDA-graph padding rows follow them, in the null block (slot 0), or
        at PAD_SLOT_ID (-1) in older vLLM versions."""
        rows = [(r, p, p + 1) for r, p in decodes] + list(prefills)
        pad = torch.zeros(pad_rows, dtype=torch.long)
        ids = torch.cat([toks[r][a:b] for r, a, b in rows] + [pad])
        h = torch.cat([hid[r][a:b] for r, a, b in rows] + [torch.zeros(pad_rows, hidden)])
        pos = torch.cat([torch.arange(a, b) for r, a, b in rows] + [pad])
        assert pad_rows <= 2 and not (pad_rows and prefills), "padding only in decode-only steps"
        md = _metadata(dec_slots=[slot[r] for r, _ in decodes] + [0, -1][:pad_rows],
                       pre_slots=[slot[r] for r, _, _ in prefills],
                       pre_lens=[b - a for _, a, b in prefills],
                       pre_has_state=[a > 0 for _, a, _ in prefills])
        monkeypatch.setattr(vllm_model, "get_forward_context",
                            lambda: types.SimpleNamespace(attn_metadata={prefix: md}))
        with torch.no_grad():
            out = layer.engram_forward(h, ids, pos)
        i = 0
        for r, a, b in rows:
            for p in range(a, b):
                got[r][p] = out[i]
                i += 1

    step([], [("a", 0, 4), ("b", 0, 4)])                 # two fresh prefills
    step([("b", 4), ("c", 0)], [("a", 4, 8)])            # c: a 1-token prompt arriving as a decode
    step([("a", 8), ("b", 5), ("c", 1)], [], pad_rows=2)  # CUDA-graph-style padded decode batch
    step([("a", 9)], [])

    for r, t in toks.items():
        with torch.no_grad():
            want = Engram.forward(layer, hid[r][None], hasher(t[None], eod_id=eod)[1])[0]
        torch.testing.assert_close(torch.stack(got[r]), want, msg=f"request {r}")
    for s, (c, h) in untouched.items():
        assert torch.equal(conv_state[s], c) and torch.equal(history[s], h), f"slot {s} changed"


# ---------------------------------------------------------------------------------------
# scripts/make_vllm_package.py and scripts/export_hf.py
# ---------------------------------------------------------------------------------------


def test_make_vllm_package(tmp_path, monkeypatch):
    pytest.importorskip("transformers.models.qwen3_5")
    make = _load_script("make_vllm_package")
    pkg = "tiny_engram_bundle"
    model_dir = tmp_path / pkg
    model = _tiny_hf_model().to(DEVICE)
    model.save_pretrained(model_dir)
    make.make_package(str(model_dir), pkg)

    pyproject = (model_dir / "pyproject.toml").read_text()
    assert f'{pkg} = "{pkg}.vllm_plugin:register"' in pyproject
    assert f'package-dir = {{{pkg} = "."}}' in pyproject
    if sys.version_info >= (3, 11):
        import tomllib

        meta = tomllib.loads(pyproject)
        assert meta["project"]["entry-points"]["vllm.general_plugins"] == {pkg: f"{pkg}.vllm_plugin:register"}
        assert meta["tool"]["setuptools"] == {"packages": [pkg], "package-dir": {pkg: "."},
                                              "include-package-data": False}

    # The bundle must not need megatron_engram.
    for f in make.CODE_FILES:
        for node in ast.walk(ast.parse((model_dir / f).read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            else:
                continue
            assert all(n.split(".")[0] != "megatron_engram" for n in names), f

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        bundled = importlib.import_module(f"{pkg}.modeling_qwen3_5_engram")
        loaded = bundled.Qwen3_5EngramForCausalLM.from_pretrained(model_dir).to(DEVICE).eval()
        ids = torch.randint(8, VOCAB, (1, 16), device=DEVICE)
        with torch.no_grad():
            torch.testing.assert_close(loaded(ids).logits, model(ids).logits)

        # Each plugin registers the model class of its own package.
        registry = {}
        fake_vllm = types.ModuleType("vllm")
        fake_vllm.ModelRegistry = types.SimpleNamespace(
            get_supported_archs=lambda: list(registry), register_model=registry.__setitem__)
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        importlib.import_module(f"{pkg}.vllm_plugin").register()
        assert registry == {"Qwen3_5EngramForCausalLM": f"{pkg}.vllm_model:Qwen3_5EngramForCausalLM"}
        registry.clear()
        from megatron_engram import vllm_plugin

        vllm_plugin.register()
        assert registry == {"Qwen3_5EngramForCausalLM": "megatron_engram.vllm_model:Qwen3_5EngramForCausalLM"}
    finally:
        for name in [m for m in sys.modules if m == pkg or m.startswith(pkg + ".")]:
            del sys.modules[name]


def test_export_records_the_training_eod_token():
    pytest.importorskip("transformers.models.qwen3_5")
    export = _load_script("export_hf")
    tok = types.SimpleNamespace(eos_token_id=5)

    def args(**kw):
        base = dict(engram_no_eod_reset=False, engram_eod_token_id=None,
                    tokenizer_type="HuggingFaceTokenizer")
        return types.SimpleNamespace(**{**base, **kw})

    assert export.eod_token_id(args(engram_eod_token_id=2), tok) == 2  # stored by training
    assert export.eod_token_id(args(), tok) == 5  # older checkpoints: Megatron's HF tokenizer EOD
    assert export.eod_token_id(args(), tok, override=3) == 3
    assert export.eod_token_id(args(), tok, override=-1) is None
    assert export.eod_token_id(args(engram_no_eod_reset=True), tok) is None
    with pytest.raises(SystemExit):
        export.eod_token_id(args(tokenizer_type="GPT2BPETokenizer"), tok)
