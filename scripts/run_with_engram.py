"""Run a Python script that uses vLLM, with the Engram model registered.

    python scripts/run_with_engram.py path/to/run_eval.py --config cfg.yaml --stage generate

vLLM's engine core normally runs in a separate process, which would not see a
registration done here; this wrapper therefore runs it in-process
(VLLM_ENABLE_V1_MULTIPROCESSING=0). Installing the package instead registers the model in
every process through its `vllm.general_plugins` entry point.
"""

import os
import runpy
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from megatron_engram.vllm_plugin import register  # noqa: E402

register()
script, sys.argv = sys.argv[1], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
