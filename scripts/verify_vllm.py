"""Check the vLLM Engram model against the Hugging Face implementation.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python scripts/verify_vllm.py --model HF_DIR [--cuda-graphs]

1. Prompt log-probabilities (vLLM vs HF) on chat prompts and on a long prompt that vLLM
   must prefill in several chunks (continuing the Engram state between chunks).
2. The same comparison against HF with Engram switched off, to show Engram is active.
3. vLLM's continuations scored by HF, and greedy continuations: the first tokens agree.
4. Prompts of a single token, which vLLM schedules as decodes in state slots that earlier
   requests used: their continuations, scored by HF, must be as close as the others.
"""

import argparse
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch  # noqa: E402

from megatron_engram.vllm_plugin import register  # noqa: E402

QUESTIONS = [
    "What is the maximum daily dose of paracetamol for an adult?",
    "Quelles sont les contre-indications de l'ibuprofène ?",
    "Wat zijn de meest voorkomende bijwerkingen van metformine?",
]
LONG = ("Metformin is a first-line medication for type 2 diabetes. It lowers hepatic glucose "
        "production and improves insulin sensitivity. Common side effects are gastrointestinal: "
        "nausea, diarrhoea and abdominal pain, usually transient. Lactic acidosis is rare. ") * 40


@torch.no_grad()
def cache_vs_full(model, ids, n_new=64):
    """Teacher-forced: log-probs of a generated sequence from one full pass vs token by
    token through the KV/Engram cache. Small differences = bf16 noise; a state bug would
    show large ones."""
    seq = model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=n_new, do_sample=False)[0]
    full = model(seq[None], use_cache=False).logits[0, len(ids) - 1:-1].float().log_softmax(-1)
    out = model(seq[None, :len(ids)], use_cache=True)
    steps, cache = [out.logits[0, -1]], out.past_key_values
    for t in range(len(ids), len(seq) - 1):
        out = model(seq[None, t:t + 1], past_key_values=cache, use_cache=True)
        steps.append(out.logits[0, -1])
        cache = out.past_key_values
    inc = torch.stack(steps).float().log_softmax(-1)
    target = seq[len(ids):]
    d = (full.gather(1, target[:, None]) - inc.gather(1, target[:, None])).abs()
    same_argmax = (full.argmax(-1) == inc.argmax(-1)).float().mean()
    return float(d.mean()), float(d.max()), float(same_argmax)


@torch.no_grad()
def score_continuations(hf, ids, outs):
    """HF log-probs of vLLM's sampled tokens (teacher-forced) vs vLLM's own."""
    for prompt_ids, out in zip(ids, outs):
        v_tok = list(out.outputs[0].token_ids)
        v_lp = torch.tensor([d[t].logprob for d, t in zip(out.outputs[0].logprobs, v_tok)])
        seq = torch.tensor([prompt_ids + v_tok], device="cuda")
        lp = hf(seq, use_cache=False).logits[0, len(prompt_ids) - 1:-1].float().log_softmax(-1)
        h_lp = lp.gather(1, torch.tensor(v_tok, device="cuda")[:, None])[:, 0].cpu()
        top2 = lp.topk(2, dim=-1)
        differ = (lp.argmax(-1).cpu() != torch.tensor(v_tok)).nonzero().flatten().tolist()
        margins = [float(top2.values[k, 0] - top2.values[k, 1]) for k in differ]
        print(f"{len(prompt_ids)}-token prompt, {len(v_tok)} tokens: mean |dlogprob| "
              f"{(v_lp - h_lp).abs().mean():.4f}, max {(v_lp - h_lp).abs().max():.3f}, "
              f"HF argmax differs at {differ} with HF top-2 margins {[round(m, 3) for m in margins]}")


@torch.no_grad()
def hf_logprobs(model, ids):
    logits = model(torch.tensor([ids], device="cuda"), use_cache=False).logits[0].float()
    lp = torch.log_softmax(logits[:-1], dim=-1)
    return lp.gather(1, torch.tensor(ids[1:], device="cuda")[:, None])[:, 0].cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--max-num-batched-tokens", type=int, default=512)
    p.add_argument("--attention-backend", default="TRITON_ATTN",
                   help="attention backend (TRITON_ATTN avoids FlashInfer JIT builds)")
    p.add_argument("--cuda-graphs", action="store_true",
                   help="capture decode steps in CUDA graphs instead of running eagerly")
    a = p.parse_args()

    register()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from megatron_engram.modeling_qwen3_5_engram import Qwen3_5EngramForCausalLM

    tok = AutoTokenizer.from_pretrained(a.model)
    chat = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                    add_generation_prompt=True) for q in QUESTIONS]
    prompts = chat + [tok.apply_chat_template([{"role": "user", "content": "Summarise:\n" + LONG}],
                                              tokenize=False, add_generation_prompt=True)]
    ids = [tok(p).input_ids for p in prompts]
    print("prompt lengths:", [len(i) for i in ids], "| chunk size", a.max_num_batched_tokens)

    mode = (dict(compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
            if a.cuda_graphs else dict(enforce_eager=True))
    llm = LLM(model=a.model, dtype="bfloat16", trust_remote_code=True,
              enable_prefix_caching=False, max_model_len=4096, gpu_memory_utilization=0.5,
              max_num_batched_tokens=a.max_num_batched_tokens, seed=0,
              attention_backend=a.attention_backend, **mode)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    sp = SamplingParams(temperature=0, max_tokens=32, prompt_logprobs=0, logprobs=0,
                        stop_token_ids=[im_end], skip_special_tokens=False)
    outs = llm.generate([{"prompt_token_ids": i} for i in ids], sp)

    hf = Qwen3_5EngramForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    for enabled in (True, False):
        hf.engram_enabled = enabled
        print(f"--- HF with engram {'on' if enabled else 'off'} vs vLLM")
        for i, (prompt_ids, out) in enumerate(zip(ids, outs)):
            v = torch.tensor([next(iter(d.values())).logprob for d in out.prompt_logprobs[1:]])
            h = hf_logprobs(hf, prompt_ids)
            diff = (v - h).abs()
            print(f"prompt {i} ({len(prompt_ids)} tokens): mean |dlogprob| {diff.mean():.4f}, "
                  f"max {diff.max():.3f}, mean logprob vLLM {v.mean():.3f} / HF {h.mean():.3f}")
    hf.engram_enabled = True

    print("--- HF cache consistency (teacher-forced, generated tokens)")
    for i, prompt_ids in enumerate(ids):
        mean, mx, agree = cache_vs_full(hf, prompt_ids)
        print(f"prompt {i}: mean |dlogprob| {mean:.4f}, max {mx:.3f}, same argmax {agree:.0%}")

    print("--- vLLM continuations scored by HF (teacher-forced)")
    score_continuations(hf, ids, outs)

    # vLLM 0.29's own Qwen3.5 (plain backbone, no Engram) also disagrees with HF on 1-token prompts.
    print("--- 1-token prompts: vLLM continuations scored by HF (teacher-forced; stock vLLM Qwen3.5 differs here too)")
    singles = [[t] for t in ids[-1][1:13:3]]  # four different tokens of the long prompt
    outs1 = llm.generate([{"prompt_token_ids": s} for s in singles],
                         SamplingParams(temperature=0, max_tokens=24, logprobs=0, ignore_eos=True))
    score_continuations(hf, singles, outs1)

    print("--- greedy continuations (first tokens)")
    for prompt_ids, out in zip(ids, outs):
        v_tok = list(out.outputs[0].token_ids)
        h_tok = hf.generate(torch.tensor([prompt_ids], device="cuda"), max_new_tokens=len(v_tok),
                            do_sample=False, eos_token_id=im_end)[0, len(prompt_ids):].tolist()
        agree = next((k for k, (x, y) in enumerate(zip(v_tok, h_tok)) if x != y), min(len(v_tok), len(h_tok)))
        print(f"agree on first {agree}/{len(v_tok)} tokens:", repr(tok.decode(v_tok)[:200]))


if __name__ == "__main__":
    main()
