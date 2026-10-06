"""Engram n-gram memory (DeepSeek, 2026) for Megatron-Core."""

from .config import EngramConfig
from .hashing import NgramHasher
from .module import Engram

__all__ = ["EngramConfig", "NgramHasher", "Engram"]
__version__ = "0.1.0"
