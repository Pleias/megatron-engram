"""Hugging Face config for Qwen3.5 (text) with Engram memory.

A plain `Qwen3_5TextConfig` plus one field, `engram`: the EngramConfig as a dict, extended
with `compressed_vocab_size` and `eod_token_id` (needed to rebuild the hashing exactly).
"""

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

try:  # transformers >= 5 builds configs as strict dataclasses
    from huggingface_hub.dataclasses import strict
except ImportError:  # pragma: no cover
    def strict(cls):
        return cls


@strict
class Qwen3_5EngramConfig(Qwen3_5TextConfig):
    model_type = "qwen3_5_engram"
    engram: dict | None = None
