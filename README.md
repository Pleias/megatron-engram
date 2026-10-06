# megatron-engram

This package adds [Engram](https://github.com/deepseek-ai/Engram) (DeepSeek, 2026) to
[Megatron-Core](https://github.com/NVIDIA/Megatron-LM). It is a plug-in. You do not fork
Megatron, and you do not change Megatron files.

Engram gives a transformer a large memory at a low compute cost. At each position, Engram
does these steps:

1. It hashes the last 2 tokens and the last 3 tokens into row numbers of large embedding
   tables.
2. It reads these rows from the tables.
3. A gate compares the result with the current hidden state.
4. It adds the gated result to the residual stream, before the layers that you select.

A lookup has a constant cost (O(1)). A training step changes only the rows of the n-grams
in the batch. Thus the tables can hold billions of parameters for almost no compute.

You can train the tables in two ways:

- As dense parameters. The Megatron optimizer updates them.
- As fp32 tables with **sparse gradients** and their own optimizer (SGD, lazy Adam or
  row-wise Adagrad). Each step synchronizes and updates only the rows that it read.

## Usage

```bash
pip install -e .            # or: export PYTHONPATH=/path/to/megatron-engram/src

torchrun --nproc_per_node=8 scripts/pretrain_gpt_engram.py \
    <your usual pretrain_gpt.py arguments> \
    --engram-layers 1 14 \
    --engram-table-size 977000 \
    --engram-table-optimizer sparse_adam --engram-table-lr 1e-3
```

`scripts/pretrain_gpt_engram.py` is the `pretrain_gpt.py` script of Megatron-LM, with Engram
added. If you do not set `--engram-layers`, it operates the same as `pretrain_gpt.py`. Set
`MEGATRON_LM` to the path of your Megatron-LM copy. The default is the path in the NeMo
container.

| Argument | Default | Meaning |
|---|---|---|
| `--engram-layers` | off | The decoder layers (from 0) that have an Engram module before them |
| `--engram-max-ngram` | 3 | The largest n-gram order. Engram uses all orders from 2 to this value |
| `--engram-heads-per-ngram` | 8 | The number of hash heads for each order |
| `--engram-dim-per-ngram` | 512 | The embedding width for each order. The heads of the order divide this width |
| `--engram-table-size` | 5 × vocab | The approximate number of rows for each hash head. Give one value, or one value for each order |
| `--engram-kernel-size` | 4 | The kernel size of the short causal convolution |
| `--engram-seed` | 0 | The hash seed. Do not change it during the life of a checkpoint |
| `--engram-pad-token-id` | none | Use this real token id for padding, as the demo does. The default is a special padding id |
| `--engram-no-eod-reset` | off | Let n-grams continue across document boundaries in packed sequences |
| `--engram-eod-token-id` | tokenizer EOD | The token that separates documents for this reset, if it is not the EOD token of the tokenizer |
| `--engram-compression-map` | none | A map that compresses token ids. Make it with `scripts/build_compression_map.py` |
| `--engram-table-init` | `zeros` | `zeros` (at the start, Engram has no effect) or `normal` |
| `--engram-no-projection-bias` | off | Remove the biases of the key and value projections |
| `--engram-table-optimizer` | `megatron` | `megatron` (dense tables), or a sparse optimizer: `sgd`, `sparse_adam` or `rowwise_adagrad` |
| `--engram-table-lr` | backbone LR | The peak LR of the tables. Sparse optimizers must have it. It follows the LR schedule of Megatron |
| `--engram-table-grad-clip` | 0 (off) | The global-norm clip for sparse table gradients |
| `--engram-dense-lr-mult` | 1.0 | The LR multiplier for the projections, norms and convolution of Engram |

Number of table parameters = layers × orders × heads per order × rows per head × head
dimension. For 2 layers, 2 orders, 8 heads, 977k rows and 64 dimensions, the result is
approximately 2.0B.

To use Engram from your own code instead of the entry script:

```python
from megatron_engram import EngramConfig
from megatron_engram.megatron import attach_engram

model = attach_engram(gpt_model, EngramConfig(layer_ids=[1, 14], table_size=[977000] * 2),
                      eod_id=tokenizer.eod)
```

Call `attach_engram` before Megatron wraps the model (`Float16Module`, DDP). An entry in
`ModelConfig.pre_wrap_hooks` is a good location.

## Inference: Hugging Face and vLLM

### Export a checkpoint

Do the export in the training environment, for example the NeMo container:

```bash
NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1 python scripts/export_hf.py \
    --checkpoint .../checkpoints/<run>/iter_<N> \
    --compression-map .../compression.pt --output .../hf/<run>
```

The export script does these steps:

- Megatron Bridge converts the backbone with its Qwen3.5 mapping.
- The script reads the Engram tensors directly from the checkpoint.
- All shapes and Engram settings come from the training arguments in the checkpoint.

To load the directory, use `AutoModelForCausalLM.from_pretrained(dir, trust_remote_code=True)`.
This gives `Qwen3_5EngramForCausalLM`: the Hugging Face `Qwen3_5ForCausalLM` with Engram.
Engram connects through the same hooks as in Megatron. To run the backbone without Engram,
set `model.engram_enabled = False`.

Some checkpoints from before this version do not record the EOD token for the n-gram reset.
This occurs if the training did not set `--engram-eod-token-id`. Then the export uses the EOS
token of the tokenizer. For `HuggingFaceTokenizer`, this is the Megatron EOD token. To use a
different token, set `--eod-token-id N`. To use no reset, set `-1`.

### Use the model in vLLM

Register the model. Then load the same directory:

```python
from megatron_engram.vllm_plugin import register
register()  # or install the package: its vllm.general_plugins entry point does this
llm = LLM(model=dir, trust_remote_code=True, enable_prefix_caching=False, enforce_eager=True)
# faster decode: CUDA graphs for decode-only steps (steps with a prefill run in eager mode)
llm = LLM(model=dir, trust_remote_code=True, enable_prefix_caching=False,
          compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
```

The Engram forward pass has Python branches that change with the batch of each step. Thus
vLLM cannot compile it (`mode` must be 0), and vLLM cannot capture it in pieces. A step with
only decode tokens has fixed shapes, so vLLM captures it as one graph. These settings cause
an error:

- other compilation settings;
- prefix caching (vLLM enables it by default);
- speculative decoding;
- tensor or pipeline parallelism.

To also compile the hashing and the Engram calculations with `torch.compile`, set
`ENGRAM_COMPILE=1`.

To start a server:

```bash
vllm serve DIR --trust-remote-code --dtype bfloat16 --no-enable-prefix-caching \
    --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
```

To serve an export without megatron-engram, put the code into the export directory:

```bash
python scripts/make_vllm_package.py DIR --name my_engram_model
pip install DIR   # installs only the Python files and the vLLM entry point
```

Do not install this package together with megatron-engram. The two packages register
`Qwen3_5EngramForCausalLM`, and vLLM uses the plugin that it loads first. If you set
`VLLM_PLUGINS`, include the package name. After `pip install`, the directory contains
`build/` and `*.egg-info/`.

If you call `register()` in your script, the registration applies only to that process. Thus
the vLLM engine core must run in the same process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`). The
entry point of the installed package registers the model in all vLLM processes.

`scripts/run_with_engram.py` runs a vLLM script (for example, an evaluation harness) with
this registration.

Each Engram layer is a per-request state layer in vLLM, as are Mamba and Gated DeltaNet
layers. It keeps the last two token ids and the last nine convolution inputs of each request.
Thus it operates correctly with continuous batching and chunked prefill.

### Verify an export

`scripts/verify_hf.py` does these checks on an export:

- the loss on held-out data, with Engram on and off;
- generation with the cache and without the cache;
- batches with left padding.

`scripts/verify_vllm.py [--cuda-graphs]` compares vLLM with the Hugging Face model. It
compares these items:

- the log-probabilities of prompts, also for a prefill in more than one chunk;
- continuations;
- prompts of one token.

## Inference speed

We measured the vLLM model on one NVIDIA B300 GPU with `scripts/bench_vllm.py`. The model had
a 1.97B backbone and 2.0B Engram table parameters. Each request had a 512-token prompt and
generated 256 tokens. All requests of a batch started at the same time. The run used vLLM 0.29,
bf16, CUDA graphs for decode-only steps and `ENGRAM_COMPILE=1`.

![Generated tokens per second for 1 to 512 concurrent requests on one B300 GPU](docs/vllm-throughput-b300.png)

| Concurrent requests | 1 | 8 | 64 | 512 |
|---|---:|---:|---:|---:|
| Generated tokens per second, all requests | 244 | 1,789 | 7,833 | 11,551 |
| Generated tokens per second, one request | 244 | 224 | 122 | 23 |

In eager mode (`enforce_eager=True`), one request generates only 26 tokens per second. Use CUDA
graphs for decode.

The same backbone without Engram, in an unchanged vLLM with its default compilation, generates
454 tokens per second for one request and 25,132 tokens per second for 512 requests. In eager
mode, Engram costs only 15-30%. Thus we think that most of the difference comes from the
compilation that the Engram model cannot use yet (see [Limitations](#limitations-v01)).

## Layout

```
src/megatron_engram/
  config.py       EngramConfig: all hyperparameters, no framework dependency
  hashing.py      NgramHasher: token ids to table rows (GPU, the same bits as the demo)
  module.py       Engram: lookup, gate, short convolution (plain PyTorch)
  sparse.py       sparse table optimizers, gradient average across data-parallel ranks
  megatron.py     attach_engram() and install() for pretrain_gpt.py
  configuration_qwen3_5_engram.py, modeling_qwen3_5_engram.py   Hugging Face model
  vllm_model.py, vllm_plugin.py                                  vLLM model and registration
  compression.py  optional map that compresses token ids
scripts/          training entry point, compression-map builder, HF export, verification,
                  vLLM wrapper, vLLM package for an export, vLLM speed benchmark
docs/             figures for this README
examples/         smoke_test.sh: unit tests and short training runs on one GPU
tests/            unit tests, Megatron integration tests (GPU), inference tests
```

`config.py`, `hashing.py`, `module.py` and `sparse.py` do not import Megatron. The Hugging
Face model and the vLLM model use `config.py`, `hashing.py` and `module.py`. Thus training
and inference use the same hashing and module code.

## Design decisions

**A plug-in, not a fork.** Megatron makes its models from specs and configs. A model config
has `pre_wrap_hooks`. These functions receive the new model before Megatron changes it. After
the hooks, Megatron moves the model to the GPU, casts it to bf16 (`Float16Module`) and wraps it
in `DistributedDataParallel`. We attach Engram in such a hook. Thus Megatron automatically
applies these functions to the Engram parameters, without changes to Megatron:

- mixed precision and fp32 master weights;
- the gradient all-reduce;
- the distributed optimizer;
- checkpoints.

**Forward-pre-hooks, not a custom layer spec.** Megatron decoder layers receive only hidden
states, but Engram needs token ids. We register one hook on the model. This hook hashes
`input_ids` one time for each micro-batch. We also register one hook for each selected layer.
This hook adds the Engram output to the input of the layer.

The alternative is a custom `TransformerLayer` in the layer spec. But you must write such a
layer separately for dense attention, Gated DeltaNet and MoE layers. The hooks operate with
all of these layers. Also, the parameter names of the backbone do not change. Thus checkpoint
converters continue to operate for the backbone, for example the Qwen3.5 mapping of Megatron
Bridge. The Engram parameters have the prefix `engram.*`.

**Hashing on the GPU, the same as the reference.** The hashing uses the same multipliers, the
same primes and the same XOR mix as `engram_demo_v1.py`. A test compares it with the numpy
logic of the demo. Our hashing uses torch on the GPU, not numpy on the CPU. Thus a step does
not need a transfer to the host and back.

**Intentional differences from the demo:**

- Positions before the start of a sequence use a special padding id after the last
  vocabulary id. The demo uses a real token id. To use the behavior of the demo, set
  `--engram-pad-token-id`.
- N-grams do not continue across `<eod>` in packed sequences. Megatron packs many documents
  into one sequence, but the demo hashes one document at a time. To disable this reset, set
  `--engram-no-eod-reset`.
- By default, the tables start at zero. The projections use the init std of the backbone
  (0.02), not the PyTorch defaults. The tables of the demo start from N(0, 1).
- The dot product of the gate uses fp32.
- There are no hyper-connections (hc_mult = 1), because standard Megatron models do not use
  them.

**Tables that start at zero.** If the tables and the biases start at zero, Engram adds
nothing at the start. Thus the training starts from the plain backbone. The tables learn from
the first step, because their gradient goes through the value projection, which starts with
random values. If there are no projection biases (`--engram-no-projection-bias`), a row that
the optimizer never updates adds nothing during all of the training.

**Sparse tables.** A step reads approximately tokens × heads rows. This is a very small part
of a table with a billion rows. If the tables are dense parameters, each step does work that
is not necessary:

- a gradient buffer of full size;
- a dense all-reduce;
- an Adam update and an fp32 master copy for every row.

A sparse `--engram-table-optimizer` operates differently:

- The table is a plain fp32 tensor, not an `nn.Parameter`. Thus the bf16 cast, the DDP
  buckets and the optimizer of Megatron do not see it.
- `F.embedding(..., sparse=True)` makes a gradient that has only the rows that the step read.
  These gradients add up automatically across micro-batches.
- Immediately after the Megatron optimizer step, an all-gather sends only the (row, value)
  pairs. This gives the average gradient across the data-parallel ranks.
- Then the gradients are clipped (optional), and the table optimizer applies them.
- The table LR follows the warmup and decay of Megatron. It is the peak table LR, multiplied
  by the ratio of the current Megatron LR to its peak.
- The table and its optimizer state are in the `state_dict()` of the module, under the key of
  a dense table. Thus the Megatron distributed checkpoint saves and loads them without more
  code.
- The state is allocated together with the model, because Megatron loads checkpoints before
  the training code sees the optimizer.

**How to select the table optimizer.** Plain SGD does not normalize each row. The step of a
row increases with the frequency of its n-gram in the batch. Thus an LR that is sufficiently
high for rare n-grams makes updates that are too large for frequent n-grams. The other two
optimizers prevent this:

- `sparse_adam` (lazy Adam, as `torch.optim.SparseAdam`) makes steps of approximately the LR
  for each row that it changes.
- `rowwise_adagrad` keeps one accumulator for each row. Thus frequent rows have smaller steps,
  and rare rows keep large steps. The memory cost is almost zero.

For 2B table parameters, the optimizer state is 16 GB for `sparse_adam`, 125 MB for
`rowwise_adagrad` and zero for `sgd`.

**The checkpoint does not contain the hash state.** The multipliers and the primes come from
the config and the vocabulary size. Thus the model makes them again when it loads a
checkpoint (`persistent=False` buffers). Do not change the `--engram-*` arguments when you
continue a training run from a checkpoint.

**Optimizer rules, not custom parameter groups.** Megatron puts parameters into groups with
`ParamKey` rules. If more than one rule applies to a parameter, Megatron merges the rules.
The entry script adds two rules:

- Tables in dense mode (tag `is_engram_table`) have no weight decay. If you set
  `--engram-table-lr`, they also use this LR.
- The dense parameters of Engram (tag `is_engram_dense`) use `--engram-dense-lr-mult`.

These rules combine with the Megatron rules, for example no weight decay on biases.

## Megatron concepts that this package uses

- **Hidden states are `[seq, batch, hidden]`** (sequence first), but token ids are
  `[batch, seq]`. The adapter transposes the hash ids one time.
- **Megatron counts layers from 1** (`layer.layer_number`). But `--engram-layers` are indices
  from 0 into `model.decoder.layers`.
- **`GPTModel` and `HybridModel`.** Qwen3.5 is a `GPTModel` with Gated DeltaNet layers
  (`--experimental-attention-variant gated_delta_net --linear-attention-freq 4`). Recent
  versions of Megatron mark `GPTModel` as deprecated and recommend `HybridModel`. In
  `HybridModel`, each mixer and each MLP is a separate layer. The adapter uses only attributes
  that the two models have, but we tested only `GPTModel`.
- **What a pre-wrap hook sees.** Megatron makes the model on the CPU. After the hook, it moves
  the model to the GPU, casts it and wraps it. Sparse tables are not parameters, so `.cuda()`
  does not move them. The adapter allocates them directly on the current CUDA device.
- **Where the optimizer step occurs.** `train_step` calls `optimizer.step()`, which tells if
  the update was successful. Then it advances the LR scheduler. The sparse table update wraps
  this call and uses the LR of the current step. If Megatron skips its update, the table
  update does not occur.
- **Micro-batches and activation recompute.** With `--recompute-granularity full`, the forward
  pass of a layer runs again during the backward pass. The injection hook then reads the hash
  ids of the current micro-batch. This is correct: without pipeline parallelism, Megatron runs
  the forward pass and the backward pass of each micro-batch one after the other.

## Tested with

- Training and export: the NVIDIA NeMo container `nvcr.io/nvidia/nemo:26.08.01`. It contains
  PyTorch 2.13, Transformer Engine 2.16, transformers 5.12, Megatron-LM and Megatron-Bridge.
- Inference: vLLM 0.29.0 with the offline `LLM(...)` API, in three modes: eager, CUDA graphs
  for decode-only steps, and CUDA graphs with `ENGRAM_COMPILE=1`. We used
  `scripts/verify_vllm.py` on a model with a 2B backbone and 2B table parameters. In all three
  modes, the mean |Δlogprob| against the Hugging Face model was 0.0006–0.012. For each token
  that vLLM generated, the greedy choice of Hugging Face was the same token.
- Hardware: NVIDIA B300 GPUs.

We did not test the OpenAI-compatible server (`vllm serve`).

For prompts of one token, vLLM and Hugging Face do not agree (mean |Δlogprob| 0.4–4). The
cause is the Qwen3.5 implementation of vLLM 0.29. The plain backbone without Engram, in an
unchanged vLLM, gives the same difference. Longer prompts agree. A prompt in a chat format
always has more than one token.

## Limitations (v0.1)

Training. These items operate:

- data parallelism (DDP and the distributed optimizer);
- bf16, and FP8 backbones (Engram itself stays in bf16);
- activation recompute;
- dense, Gated DeltaNet and MoE layers in `GPTModel`;
- dense or sparse tables.

These items do not operate yet. If you use one of them, an error message shows at the start:

- pipeline parallelism (the hash ids are available only on the first stage);
- tensor, sequence and context parallelism;
- CUDA graphs (the graphs do not capture the hooks).

The tables are not divided across GPUs yet. Each data-parallel rank has a full copy.

Inference with vLLM:

- Use eager mode, or CUDA graphs for decode-only steps. The tensor and pipeline parallel sizes
  must be 1. Other settings cause an error.
- Prefix caching does not operate. vLLM enables it by default, so set
  `enable_prefix_caching=False`. Speculative decoding does not operate.
- The Engram tables stay on the GPU, together with the backbone weights. They use the dtype of
  the model, so 2B table parameters use approximately 4 GB in bf16.
- On some systems, the JIT build of FlashInfer failed. On these systems, we used the
  `TRITON_ATTN` attention backend (`LLM(..., attention_backend="TRITON_ATTN")`). This backend
  is the default in `scripts/verify_vllm.py`.
- We did not test `vllm serve` (see [Tested with](#tested-with)).

## Match a Hugging Face trainer recipe

Some Hugging Face trainers keep the addressing of the demo, with their own seed and table
sizes. They train tables that start at zero, without projection biases, with sparse SGD.
These Megatron arguments give the same configuration. The values are an example. The seed,
the table sizes, the padding token and the tokenizer must be the same as in your trainer.

```bash
python scripts/build_compression_map.py <hf-tokenizer> compression-map.pt
... --engram-layers 1 14 --engram-table-size 976562 --engram-seed <seed> \
    --engram-pad-token-id <pad-token-id> --engram-no-eod-reset \
    --engram-compression-map compression-map.pt \
    --engram-no-projection-bias --engram-table-init zeros \
    --engram-table-optimizer sgd --engram-table-lr 0.5 --engram-table-grad-clip 10 \
    --engram-dense-lr-mult 5
```

The tables use plain SGD with a high LR (0.5) and gradient clipping for the tables. If the
backbone LR is 2e-4, `--engram-dense-lr-mult 5` gives an LR of 1e-3 to the projections, norms
and convolution of Engram. One difference can stay. A trainer can apply no weight decay to the
Engram projections. Here, they have the default Megatron weight decay (biases and norms
excluded).

## Tests

```bash
PYTHONPATH=src python -m pytest tests
```

The Megatron tests need a GPU and `megatron-core`. The other tests can run on the CPU. If the
`causal_conv1d` package is installed, the Hugging Face tests also need a GPU.

`examples/smoke_test.sh` runs the tests and short training runs on one GPU. Before you start
it, set `MEGATRON_LM`, `DATA_PREFIX`, `TOKENIZER` and `CKPT_DIR` (see the header of the
script).

We measured on one B300 GPU (NeMo container 26.08.01: Megatron-Core with TE 2.16, torch 2.13).
The model had the shapes of Qwen3-0.6B, a sequence length of 4096 and a global batch of 64.
Engram was at layers 1 and 14, with 2.001B table parameters and 4.21M dense parameters:

| Backbone | Tables | s/step | Engram overhead |
|---|---|---|---|
| Dense attention | no Engram | 1.70–1.72 | — |
| Dense attention | dense, Megatron Adam | 1.88–1.90 | ~10% |
| Dense attention | sparse, `sgd` | 1.80–1.81 | ~5% |
| Dense attention | sparse, `rowwise_adagrad` | 1.82–1.83 | ~6% |
| Dense attention | sparse, `sparse_adam` | 1.82–1.85 | ~7% |
| Gated DeltaNet hybrid (3:1, Qwen3.5 style) | no Engram | 3.71 | — |
| Gated DeltaNet hybrid | dense, Megatron Adam | 3.87 | ~4% |
| Gated DeltaNet hybrid | sparse, `sparse_adam` | 3.81–3.82 | ~3% |

- With Engram, the loss decreases normally on the two backbones and with all table
  optimizers.
- A step reads approximately 3.2M of the 31M table rows (262k tokens × 16 heads × 2 layers,
  with many repeated rows). The sparse path synchronizes and updates only these rows.
- Checkpoint save and resume with `torch_dist` operate in the two modes. We stopped a run at
  step 60, and it continued at step 61 with a continuous loss curve. The checkpoint contains
  all `engram.*` tensors, also the optimizer state of the sparse tables.
- The checkpoint size at this scale is 34 GB with dense tables (bf16 weights, fp32 master
  copy and Adam state for 2B table parameters). It is 31 GB with `sparse_adam` (fp32 table and
  two moments). `sgd` and `rowwise_adagrad` keep only the fp32 table.

## License

The license is Apache-2.0 (see [LICENSE](LICENSE)). The hashing and module logic follow the
[reference implementation](https://github.com/deepseek-ai/Engram) of DeepSeek, which also has
the Apache-2.0 license. See [NOTICE](NOTICE).
