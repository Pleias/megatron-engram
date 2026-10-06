"""Check an exported Qwen3.5 + Engram Hugging Face model.

    python scripts/verify_hf.py --model HF_DIR --data-prefix MEGATRON_DATA_PREFIX

1. Held-out loss on the last documents of a Megatron indexed dataset (the validation
   split takes the tail of each shard), with Engram on and off.
2. Greedy generation with the KV/Engram cache equals generation without any cache.
3. A left-padded batch gives the same tokens as each prompt alone.
"""

import argparse
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "What is the maximum daily dose of paracetamol for an adult?",
    "Quelles sont les contre-indications de l'ibuprofène ?",
    "Wat zijn de meest voorkomende bijwerkingen van metformine?",
]


def chat(tok, question):
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True)


@torch.no_grad()
def heldout_loss(model, data_prefix, n_seq, seq_len):
    from megatron.core.datasets.indexed_dataset import IndexedDataset

    ds = IndexedDataset(data_prefix)
    tokens, i = [], len(ds) - 1
    while len(tokens) < n_seq * seq_len + 1 and i >= 0:
        tokens = ds[i].tolist() + tokens
        i -= 1
    x = torch.tensor(tokens[-(n_seq * seq_len + 1):], device="cuda")
    total, count = 0.0, 0
    for s in range(n_seq):
        chunk = x[s * seq_len: (s + 1) * seq_len + 1]
        logits = model(chunk[None, :-1], use_cache=False).logits.float()
        loss = torch.nn.functional.cross_entropy(logits[0], chunk[1:], reduction="sum")
        total, count = total + float(loss), count + seq_len
    return total / count, len(ds) - 1 - i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data-prefix", required=True)
    p.add_argument("--n-seq", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=4096)
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True,
                                                 dtype=torch.bfloat16).cuda().eval()
    print(type(model).__name__, f"{sum(p.numel() for p in model.parameters()) / 1e9:.3f}B params")

    for enabled in (True, False):
        model.engram_enabled = enabled
        loss, docs = heldout_loss(model, a.data_prefix, a.n_seq, a.seq_len)
        print(f"held-out loss (last {docs} docs, {a.n_seq}x{a.seq_len} tokens), engram "
              f"{'on ' if enabled else 'off'}: {loss:.4f} (ppl {math.exp(loss):.2f})", flush=True)
    model.engram_enabled = True

    eos = tok.convert_tokens_to_ids("<|im_end|>")
    gen = dict(max_new_tokens=64, do_sample=False, eos_token_id=eos, pad_token_id=tok.pad_token_id)
    singles = []
    for q in PROMPTS:
        enc = tok(chat(tok, q), return_tensors="pt").to("cuda")
        cached = model.generate(**enc, use_cache=True, **gen)[0, enc.input_ids.shape[1]:]
        uncached = model.generate(**enc, use_cache=False, **gen)[0, enc.input_ids.shape[1]:]
        n = min(len(cached), len(uncached))
        same = bool((cached[:n] == uncached[:n]).all()) and len(cached) == len(uncached)
        print(f"cached == uncached: {same} ({len(cached)} tokens)")
        print("  ", repr(tok.decode(cached, skip_special_tokens=False)[:400]))
        singles.append(cached)

    tok.padding_side = "left"
    enc = tok([chat(tok, q) for q in PROMPTS], return_tensors="pt", padding=True).to("cuda")
    batch = model.generate(**enc, use_cache=True, **gen)[:, enc.input_ids.shape[1]:]
    for single, row in zip(singles, batch):
        row = row[: len(single)]
        print("left-padded batch == single:", bool((row == single).all()))


if __name__ == "__main__":
    main()
