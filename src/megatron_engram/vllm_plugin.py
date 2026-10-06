"""Register the Engram model with vLLM (and its config with transformers).

Either call `register()` before creating `vllm.LLM(...)` in the same process (and set
VLLM_ENABLE_V1_MULTIPROCESSING=0 so the engine core runs in that process too), or
install this package: its `vllm.general_plugins` entry point calls `register()` in every
vLLM process automatically.

The model class is registered relative to this package, so the same file also works in a
copy of the code bundled with an export (`scripts/make_vllm_package.py`).
"""


def register() -> None:
    from transformers import AutoConfig

    from .configuration_qwen3_5_engram import Qwen3_5EngramConfig

    try:
        AutoConfig.register("qwen3_5_engram", Qwen3_5EngramConfig)
    except ValueError:  # already registered
        pass

    from vllm import ModelRegistry

    if "Qwen3_5EngramForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "Qwen3_5EngramForCausalLM", f"{__package__}.vllm_model:Qwen3_5EngramForCausalLM")
