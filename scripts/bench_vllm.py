"""Offline vLLM inference throughput for one model and execution mode, over a range of batch sizes.

For each batch size N: N requests with a fixed-length prompt (random token ids, so nothing is shared)
and a fixed number of generated tokens (ignore_eos), submitted together with max_num_seqs >= N, so they
run as one batch. One JSON line per batch size: wall time, output tokens/s, per-request tokens/s.

    python bench_vllm.py --model DIR --mode eager|graphs|default [--engram | --plugin MODULE] --label NAME --out results.jsonl
"""
import argparse
import json
import random
import time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--mode", choices=["eager", "graphs", "default"], required=True)
ap.add_argument("--engram", action="store_true", help="register the megatron-engram vLLM model")
ap.add_argument("--plugin", default=None, help="import this module and call its register() (another vLLM plugin)")
ap.add_argument("--label", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128,256,512")
ap.add_argument("--in-len", type=int, default=512)
ap.add_argument("--out-len", type=int, default=256)
a = ap.parse_args()
sizes = [int(x) for x in a.batch_sizes.split(",")]

if a.engram:
    from megatron_engram.vllm_plugin import register
    register()
if a.plugin:
    import importlib
    importlib.import_module(a.plugin).register()
from vllm import LLM, SamplingParams

kw = dict(model=a.model, trust_remote_code=True, dtype="bfloat16", max_model_len=a.in_len + a.out_len + 16,
          max_num_seqs=max(sizes), max_num_batched_tokens=16384, enable_prefix_caching=False,
          gpu_memory_utilization=0.85, attention_backend="TRITON_ATTN")
if a.mode == "eager":
    kw["enforce_eager"] = True
elif a.mode == "graphs":
    kw["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
t0 = time.perf_counter()
llm = LLM(**kw)
print(f"[{a.label}] engine ready in {time.perf_counter() - t0:.0f}s", flush=True)

rng = random.Random(0)
prompts = lambda n: [{"prompt_token_ids": [rng.randrange(1000, 60000) for _ in range(a.in_len)]} for _ in range(n)]
sp = SamplingParams(temperature=0, max_tokens=a.out_len, ignore_eos=True)
llm.generate(prompts(8), SamplingParams(temperature=0, max_tokens=32, ignore_eos=True), use_tqdm=False)  # warm-up

with open(a.out, "a") as f:
    for n in sizes:
        ps = prompts(n)
        t = time.perf_counter()
        outs = llm.generate(ps, sp, use_tqdm=False)
        dt = time.perf_counter() - t
        n_out = sum(len(o.outputs[0].token_ids) for o in outs)
        rec = dict(label=a.label, mode=a.mode, engram=a.engram, batch=n, in_len=a.in_len, out_len=a.out_len,
                   seconds=round(dt, 3), out_tokens=n_out, out_tok_s=round(n_out / dt, 1),
                   per_request_tok_s=round(a.out_len / dt, 2))
        print(json.dumps(rec), flush=True)
        f.write(json.dumps(rec) + "\n")
