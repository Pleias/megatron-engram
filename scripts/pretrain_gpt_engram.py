"""Megatron-LM's stock pretrain_gpt.py, with Engram support.

Accepts every pretrain_gpt.py argument plus the `--engram-*` ones; without
`--engram-layers` it behaves exactly like pretrain_gpt.py.

    torchrun ... scripts/pretrain_gpt_engram.py <pretrain_gpt args> \
        --engram-layers 1 14 --engram-table-size 1000000

Set MEGATRON_LM to your Megatron-LM checkout (defaults to the NeMo container's copy).
"""

import os
import runpy
import sys

MEGATRON_LM = os.environ.get("MEGATRON_LM", "/opt/Megatron-Bridge/3rdparty/Megatron-LM")
sys.path.insert(0, MEGATRON_LM)  # pretrain_gpt.py imports sibling modules (gpt_builders, ...)

from megatron_engram.megatron import install  # noqa: E402

install()
entry = os.path.join(MEGATRON_LM, "pretrain_gpt.py")
sys.argv[0] = entry
runpy.run_path(entry, run_name="__main__")
