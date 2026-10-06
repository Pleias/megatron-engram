"""Tokenizer compression: map token ids that differ only in case, accents, Unicode form
or surrounding whitespace to one canonical id, so they share n-gram table rows.

Same normalisation as `CompressedTokenizer` in the official demo.
"""

import numpy as np


def build_compression_map(tokenizer_name_or_path: str) -> np.ndarray:
    """Return an int64 array mapping every token id to its compressed id."""
    from tokenizers import Regex, normalizers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, trust_remote_code=True)
    sentinel = ""
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])

    key_to_new = {}
    lookup = np.empty(len(tokenizer), dtype=np.int64)
    for tid in range(len(tokenizer)):
        text = tokenizer.decode([tid], skip_special_tokens=False)
        if "�" in text:  # partial UTF-8 byte token: keep it distinct
            key = tokenizer.convert_ids_to_tokens(tid)
        else:
            key = normalizer.normalize_str(text) or text
        lookup[tid] = key_to_new.setdefault(key, len(key_to_new))
    return lookup
