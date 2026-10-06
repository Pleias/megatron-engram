"""Build the Engram token-compression map for a Hugging Face tokenizer.

    python scripts/build_compression_map.py <tokenizer_dir> <out.pt>
"""

import sys

import torch

from megatron_engram.compression import build_compression_map

tokenizer, out = sys.argv[1], sys.argv[2]
lookup = build_compression_map(tokenizer)
torch.save(torch.from_numpy(lookup), out)
print(f"{len(lookup)} token ids -> {lookup.max() + 1} compressed ids, saved to {out}")
