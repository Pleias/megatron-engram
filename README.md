# megatron-engram

[Engram](https://github.com/deepseek-ai/Engram) (DeepSeek, 2026) for
[Megatron-Core](https://github.com/NVIDIA/Megatron-LM), as a plug-in: no fork, no
patched Megatron files.

Engram adds a large, cheap memory to a transformer. For every position it hashes the
last 2 and 3 tokens into big embedding tables, gates the retrieved vector against the
current hidden state, and adds the result to the residual stream in front of a few
chosen layers. Lookups are O(1) and only the rows for the n-grams in a batch are
touched, so the tables can hold billions of parameters at almost no compute cost.

The tables can be trained two ways: as ordinary dense parameters by Megatron's own
optimizer, or as fp32 tables with **sparse gradients** and their own optimizer (SGD,
lazy Adam or row-wise Adagrad), where each step only synchronises and updates the rows
it actually looked up.

## Usage

```bash
pip install -e .            # or: export PYTHONPATH=/path/to/megatron-engram/src

torchrun --nproc_per_node=8 scripts/pretrain_gpt_engram.py \
    <your usual pretrain_gpt.py arguments> \
    --engram-layers 1 14 \
    --engram-table-size 977000 \
    --engram-table-optimizer sparse_adam --engram-table-lr 1e-3
```

`scripts/pretrain_gpt_engram.py` is Megatron-LM's own `pretrain_gpt.py` with Engram
switched on; without `--engram-layers` it behaves identically. Point `MEGATRON_LM` at
your Megatron-LM checkout (the default is the path inside the NeMo container).

| Argument | Default | Meaning |
|---|---|---|
| `--engram-layers` | off | 0-based decoder layers that get an Engram module in front of them |
| `--engram-max-ngram` | 3 | Use 2-grams up to this order |
| `--engram-heads-per-ngram` | 8 | Hash heads per order |
| `--engram-dim-per-ngram` | 512 | Embedding width per order (split over its heads) |
| `--engram-table-size` | 5 × vocab | Approximate rows per hash head, one value or one per order |
| `--engram-kernel-size` | 4 | Short causal convolution kernel |
| `--engram-seed` | 0 | Hash seed; fixed for the lifetime of a checkpoint |
| `--engram-pad-token-id` | none | Pad with this real token id, as the demo does (default: a dedicated padding id) |
| `--engram-no-eod-reset` | off | Let n-grams span document boundaries in packed sequences |
| `--engram-eod-token-id` | tokenizer EOD | Document-separator token for that reset, if not the tokenizer's EOD |
| `--engram-compression-map` | none | Token-id compression map (`scripts/build_compression_map.py`) |
| `--engram-table-init` | `zeros` | `zeros` (Engram starts as an exact identity) or `normal` |
| `--engram-no-projection-bias` | off | Drop the key/value projection biases |
| `--engram-table-optimizer` | `megatron` | `megatron` (dense), or sparse: `sgd`, `sparse_adam`, `rowwise_adagrad` |
| `--engram-table-lr` | backbone LR | Peak table LR; required for sparse optimizers; follows Megatron's schedule |
| `--engram-table-grad-clip` | 0 (off) | Global-norm clip for sparse table gradients |
| `--engram-dense-lr-mult` | 1.0 | LR multiplier for Engram's projections, norms and conv |

Table parameters = layers × orders × heads-per-order × rows-per-head × head-dim. With
2 layers, 2 orders, 8 heads, 977k rows and 64 dims that is about 2.0B.

To use it from your own code instead of the entry script:

```python
from megatron_engram import EngramConfig
from megatron_engram.megatron import attach_engram

model = attach_engram(gpt_model, EngramConfig(layer_ids=[1, 14], table_size=[977000] * 2),
                      eod_id=tokenizer.eod)
```

Call it before the model is wrapped (Float16Module, DDP); a
`ModelConfig.pre_wrap_hooks` entry is the natural place.

## Inference: Hugging Face and vLLM

Export a trained checkpoint (in the environment you trained in, e.g. the NeMo container):

```bash
NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1 python scripts/export_hf.py \
    --checkpoint .../checkpoints/<run>/iter_<N> \
    --compression-map .../compression.pt --output .../hf/<run>
```

The backbone goes through Megatron Bridge's Qwen3.5 mapping. The Engram tensors are
read directly from the checkpoint, and every shape and Engram setting comes from the
training arguments stored in it. The directory loads with
`AutoModelForCausalLM.from_pretrained(dir, trust_remote_code=True)`, which gives
`Qwen3_5EngramForCausalLM`: HF's `Qwen3_5ForCausalLM` plus Engram through the same
hooks as in Megatron. `model.engram_enabled = False` runs the backbone alone.

Checkpoints from before this version do not record the EOD token used for the n-gram
reset when `--engram-eod-token-id` was left unset. The export then uses the tokenizer's
EOS (Megatron's EOD for `HuggingFaceTokenizer`); override it with `--eod-token-id N`
(`-1` for none).

For vLLM, register the model, then load the same directory:

```python
from megatron_engram.vllm_plugin import register
register()  # or pip-install the package: its vllm.general_plugins entry point does this
llm = LLM(model=dir, trust_remote_code=True, enable_prefix_caching=False, enforce_eager=True)
# faster decoding: CUDA graphs for decode-only steps (steps with a prefill run eagerly)
llm = LLM(model=dir, trust_remote_code=True, enable_prefix_caching=False,
          compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
```

The Engram forward pass branches in Python on each step's batch, so vLLM cannot compile
it (`mode` must be 0) or capture it piecewise; a pure decode step has fixed shapes and is
captured whole. Other compilation settings raise an error, as do prefix caching (which
vLLM enables by default), speculative decoding, and tensor or pipeline parallelism.
`ENGRAM_COMPILE=1` also torch.compiles the hashing and the Engram math. As a server:

```bash
vllm serve DIR --trust-remote-code --dtype bfloat16 --no-enable-prefix-caching \
    --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
```

To serve an export without installing megatron-engram, bundle the code with it:

```bash
python scripts/make_vllm_package.py DIR --name my_engram_model
pip install DIR   # installs only the Python files, with the vLLM entry point
```

Don't install such a package next to megatron-engram: both register
`Qwen3_5EngramForCausalLM`, and the first plugin vLLM loads wins. If you set
`VLLM_PLUGINS`, include the package name. `pip install` leaves `build/` and
`*.egg-info/` in the directory.

Calling `register()` yourself only reaches vLLM's engine core when it runs in the same
process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`); the entry point registers the model in
every vLLM process.

`scripts/run_with_engram.py` wraps any vLLM script (e.g. an eval harness) with that
registration. Each Engram layer is a vLLM per-request state layer, like Mamba/Gated
DeltaNet layers. It keeps the last two token ids and the last nine conv inputs, so it
works with continuous batching and chunked prefill.

`scripts/verify_hf.py` checks an export:
- held-out loss with Engram on and off;
- cached vs uncached generation;
- left-padded batches.

`scripts/verify_vllm.py [--cuda-graphs]` compares vLLM with the HF model: prompt
log-probs including a multi-chunk prefill, continuations, and 1-token prompts.

## Layout

```
src/megatron_engram/
  config.py       EngramConfig: all hyperparameters, framework-independent
  hashing.py      NgramHasher: token ids -> table rows (GPU, bit-identical to the demo)
  module.py       Engram: lookup, gating, short conv (plain PyTorch)
  sparse.py       sparse table optimizers and data-parallel gradient averaging
  megatron.py     attach_engram() + install() for pretrain_gpt.py
  configuration_qwen3_5_engram.py, modeling_qwen3_5_engram.py   Hugging Face model
  vllm_model.py, vllm_plugin.py                                  vLLM model + registration
  compression.py  optional tokenizer compression map
scripts/          training entry point, compression-map builder, HF export, verification,
                  vLLM wrapper, vLLM packaging of an export
examples/         smoke_test.sh: unit tests + short training runs on one GPU
tests/            unit tests, Megatron integration tests (GPU), inference tests
```

`config.py`, `hashing.py`, `module.py` and `sparse.py` do not import Megatron. The
Hugging Face and vLLM models reuse `config.py`, `hashing.py` and `module.py`, so
training and inference share the same hashing and module code.

## Design decisions

**Plug-in, not fork.** Megatron is built from specs and configs, and its model
configs carry `pre_wrap_hooks`: functions that receive the freshly built model before
it is moved to the GPU, cast to bf16 (`Float16Module`) and wrapped in
`DistributedDataParallel`. Attaching Engram there means its parameters automatically
get mixed precision, fp32 master weights, gradient all-reduce, the distributed
optimizer and checkpointing, with no Megatron changes.

**Forward-pre-hooks instead of a custom layer spec.** Megatron's decoder layers only
receive hidden states, but Engram needs token ids. We register one hook on the model
that hashes `input_ids` once per micro-batch, and one hook per chosen layer that adds
the Engram output to that layer's input. The alternative, a custom `TransformerLayer`
in the layer spec, would have to be written separately for dense attention, Gated
DeltaNet and MoE layers. The hook works for all of them, and the backbone's parameter
names stay the same, so checkpoint converters such as Megatron Bridge's Qwen3.5 mapping
keep working for the backbone. Engram's own parameters live under `engram.*`.

**Hashing on the GPU, identical to the reference.** Same multipliers, same primes,
same XOR mix as `engram_demo_v1.py`, verified by a test that runs the demo's numpy
logic side by side. It runs in torch on the GPU instead of numpy on the CPU, so no
host round trip per step.

**Deviations from the demo, on purpose:**
- Positions before the start of a sequence use a dedicated padding id just past the
  vocabulary, not a real token id (`--engram-pad-token-id` restores the demo behaviour).
- N-grams do not cross `<eod>` in packed sequences (Megatron packs many documents into
  one sequence; the demo hashes single documents). `--engram-no-eod-reset` disables this.
- Tables start at zero by default, and projections use the backbone's init std (0.02)
  instead of PyTorch defaults (the demo's tables are N(0, 1)).
- The gate's dot product is computed in fp32.
- No hyper-connections (hc_mult = 1), since standard Megatron models don't use them.

**Zero-initialised tables.** With zero tables (and zero-initialised biases) Engram adds
exactly nothing at the start, so training begins from the plain backbone. The tables
still learn from the first step, because their gradient flows through the randomly
initialised value projection. Without projection biases (`--engram-no-projection-bias`),
a row that never gets an update keeps contributing nothing for the whole run.

**Sparse tables.** A step looks up about tokens × heads rows, a tiny fraction of a
billion-row table. Treating the tables as dense parameters wastes work on every step:
a full-size gradient buffer, a dense all-reduce, and an Adam update and fp32 master copy
for every row. With a sparse `--engram-table-optimizer`:
- the table is a plain fp32 tensor, not an `nn.Parameter`, so Megatron's bf16 cast,
  DDP buckets and optimizer never see it;
- `F.embedding(..., sparse=True)` produces a gradient holding only the rows looked up;
  across micro-batches these accumulate automatically;
- right after Megatron's optimizer step, the gradients are averaged across
  data-parallel ranks by all-gathering only the (row, value) pairs, optionally clipped,
  and applied with the table optimizer. The table LR follows Megatron's warmup and
  decay (it is scaled by the ratio of Megatron's current LR to its peak);
- the table and its optimizer state are added to the module's `state_dict()` under the
  same key a dense table would have, so Megatron's distributed checkpoint saves and
  restores them without extra code. The state is allocated with the model, because
  Megatron loads checkpoints before training code sees the optimizer.

**Which table optimizer.** Plain SGD has no per-row normalisation: a row's step scales
with how often its n-gram occurs in the batch, so an LR high enough for rare n-grams
over-updates frequent ones. `sparse_adam` (lazy Adam, like `torch.optim.SparseAdam`)
takes steps of about the LR for every touched row; `rowwise_adagrad` keeps one
accumulator per row, so frequent rows slow down while rare rows keep large steps, at
almost no memory cost. For 2B table parameters the extra state is 16 GB for
`sparse_adam`, 125 MB for `rowwise_adagrad` and nothing for `sgd`.

**Hash state is not checkpointed.** Multipliers and primes follow from the config and
vocabulary size, so they are rebuilt on load (`persistent=False` buffers). The
`--engram-*` arguments therefore must not change when resuming.

**Optimizer rules instead of custom parameter groups.** Megatron assigns parameters
to groups through `ParamKey` rules and merges all rules that match a parameter. The
entry script adds two: dense-mode tables (tagged `is_engram_table`) get no weight decay
and optionally `--engram-table-lr`, and Engram's dense parameters (`is_engram_dense`)
get `--engram-dense-lr-mult`. They combine with Megatron's own rules, such as no weight
decay on biases.

## Megatron concepts used here

- **Hidden states are `[seq, batch, hidden]`**, sequence first, while token ids are
  `[batch, seq]`. The adapter transposes the hash ids once.
- **Layer numbers are 1-based inside Megatron** (`layer.layer_number`), while
  `--engram-layers` are 0-based indices into `model.decoder.layers`.
- **`GPTModel` vs `HybridModel`.** Qwen3.5 is a `GPTModel` whose layers use Gated
  DeltaNet (`--experimental-attention-variant gated_delta_net --linear-attention-freq 4`).
  Recent Megatron marks `GPTModel` deprecated in favour of `HybridModel`, where every
  mixer and every MLP is its own layer; the adapter only relies on attributes both share,
  but only `GPTModel` is tested so far.
- **What a pre-wrap hook sees.** The model is built on the CPU and only moved to the
  GPU, cast and wrapped afterwards. Sparse tables are not parameters, so they are not
  moved by `.cuda()`; they are allocated directly on the current CUDA device.
- **Where the optimizer step happens.** `train_step` calls `optimizer.step()` (which
  reports whether the update succeeded) and only then advances the LR scheduler. The
  sparse table update wraps that call, uses the LR of the current step, and is skipped
  when Megatron skips its own update.
- **Micro-batches and activation recompute.** With `--recompute-granularity full`,
  a layer's forward runs again during backward. The injection hook then reads the hash
  ids of the current micro-batch, which is correct because without pipeline parallelism
  Megatron runs each micro-batch's forward and backward back to back.

## Tested with

- Training and export: NVIDIA's NeMo container `nvcr.io/nvidia/nemo:26.08.01`
  (PyTorch 2.13, Transformer Engine 2.16, transformers 5.12, and Megatron-LM and
  Megatron-Bridge as bundled in the container).
- Inference: vLLM 0.29.0 through the offline `LLM(...)` API, in eager mode, with CUDA graphs
  for decode-only steps, and with CUDA graphs plus `ENGRAM_COMPILE=1`. In all three,
  `scripts/verify_vllm.py` on a 2B + 2B-table model gave a mean |Δlogprob| of 0.0006-0.012
  against the HF model, and HF's greedy choice matched every token vLLM generated.
- Hardware: NVIDIA B300 GPUs.

The OpenAI-compatible server (`vllm serve`) has not been tested yet.

Prompts of a single token disagree with HF (mean |Δlogprob| 0.4-4). This comes from vLLM
0.29's own Qwen3.5 implementation: the plain backbone, without Engram, in stock vLLM shows
the same disagreement, while longer prompts match. Chat-formatted prompts are never a single
token.

## Limitations (v0.1)

Training. Supported: data parallelism (DDP and the distributed optimizer), bf16, FP8
backbones (Engram itself stays bf16), activation recompute, dense/GDN/MoE layers in
`GPTModel`, dense or sparse tables.

Not supported yet, with a clear error at startup:
- pipeline parallelism (hash ids are only available on the first stage),
- tensor, sequence and context parallelism,
- CUDA graphs (the hooks would not be captured).

The tables are not sharded across GPUs yet; every data-parallel rank holds a full copy.

Inference with vLLM:
- eager mode, or CUDA graphs for decode-only steps; tensor and pipeline parallel size 1;
  other settings raise an error;
- no prefix caching (pass `enable_prefix_caching=False`, since vLLM enables it by
  default) and no speculative decoding;
- the Engram tables are kept on the GPU, next to the backbone weights (in the model dtype,
  so 2B table parameters take about 4 GB in bf16);
- on some systems FlashInfer's JIT build failed; there we used the `TRITON_ATTN`
  attention backend (`LLM(..., attention_backend="TRITON_ATTN")`, the default in
  `scripts/verify_vllm.py`);
- `vllm serve` is untested (see [Tested with](#tested-with)).

## Matching a Hugging Face trainer recipe

A Hugging Face trainer that keeps the demo's addressing (with its own seed and table
sizes) and trains zero-initialised tables without projection biases using sparse SGD
corresponds to these arguments in Megatron. The values below are an example; the seed,
table sizes, padding token and tokenizer must be exactly those of the trainer you match:

```bash
python scripts/build_compression_map.py <hf-tokenizer> compression-map.pt
... --engram-layers 1 14 --engram-table-size 976562 --engram-seed <seed> \
    --engram-pad-token-id <pad-token-id> --engram-no-eod-reset \
    --engram-compression-map compression-map.pt \
    --engram-no-projection-bias --engram-table-init zeros \
    --engram-table-optimizer sgd --engram-table-lr 0.5 --engram-table-grad-clip 10 \
    --engram-dense-lr-mult 5
```

The tables use plain SGD at a high LR (0.5) with table-gradient clipping. With a
backbone LR of 2e-4, `--engram-dense-lr-mult 5` gives Engram's projections, norms and
conv an LR of 1e-3. One difference can remain: a trainer may apply no weight decay to
Engram's projections, while here they get Megatron's default weight decay (biases and
norms excluded).

## Tests

```bash
PYTHONPATH=src python -m pytest tests
```

The Megatron tests need a GPU and `megatron-core`; the rest runs on CPU.
`examples/smoke_test.sh` runs the tests plus short training runs on one GPU; set
`MEGATRON_LM`, `DATA_PREFIX`, `TOKENIZER` and `CKPT_DIR` first (see the script header).

Verified on 1× B300 (NeMo container 26.08.01: Megatron-Core with TE 2.16, torch 2.13),
Qwen3-0.6B shapes, seq 4096, global batch 64, Engram at layers 1 and 14 with
2.001B table and 4.21M dense parameters:

| Backbone | Tables | s/step | Engram overhead |
|---|---|---|---|
| Dense attention | no Engram | 1.70–1.72 | — |
| Dense attention | dense, Megatron Adam | 1.88–1.90 | ~10% |
| Dense attention | sparse, `sgd` | 1.80–1.81 | ~5% |
| Dense attention | sparse, `rowwise_adagrad` | 1.82–1.83 | ~6% |
| Dense attention | sparse, `sparse_adam` | 1.82–1.85 | ~7% |
| Gated DeltaNet hybrid (3:1, Qwen3.5-style) | no Engram | 3.71 | — |
| Gated DeltaNet hybrid | dense, Megatron Adam | 3.87 | ~4% |
| Gated DeltaNet hybrid | sparse, `sparse_adam` | 3.81–3.82 | ~3% |

- Loss decreases normally with Engram on both backbones and with every table optimizer.
- A step touches about 3.2M of the 31M table rows (262k tokens × 16 heads × 2 layers
  lookups, many repeated), which is what the sparse path synchronises and updates.
- Checkpoint save and resume via `torch_dist` work in both modes: a run interrupted at
  step 60 resumes at 61 with a continuous loss curve; the checkpoint holds all
  `engram.*` tensors, including the sparse tables' optimizer state.
- Checkpoint size at this scale: 34 GB with dense tables (bf16 weights, fp32 master
  copy and Adam state for 2B table parameters), 31 GB with `sparse_adam` (fp32 table
  plus two moments); `sgd` and `rowwise_adagrad` store only the fp32 table.

## License

Apache-2.0, see [LICENSE](LICENSE). The hashing and module logic follow DeepSeek's
Apache-2.0 [reference implementation](https://github.com/deepseek-ai/Engram); see
[NOTICE](NOTICE).
