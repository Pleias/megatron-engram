"""Make an exported model directory pip-installable as its own vLLM plugin.

    python scripts/make_vllm_package.py HF_DIR --name q35_engram
    pip install HF_DIR        # in the serving environment; megatron-engram is not needed
    vllm serve HF_DIR --trust-remote-code --enforce-eager --no-enable-prefix-caching

`scripts/export_hf.py` already copies the Hugging Face model code into the export, so
transformers needs nothing else. vLLM also needs the model class registered in each of its
processes, which is what the `vllm.general_plugins` entry point of an installed package does.
This script copies the vLLM model code next to the HF code (refreshing the HF code too, so
the two match) and writes a `pyproject.toml` that installs the directory's Python files as
package NAME with that entry point. Only the code is installed; vLLM reads the weights
from the directory.

The bundled code is then frozen with the weights, independent of any installed
megatron-engram. Install only one of the two in an environment: both register the
architecture `Qwen3_5EngramForCausalLM`, and the first plugin vLLM loads wins. If you set
VLLM_PLUGINS, include NAME.

The packaging layout follows a standalone export of this model (`q35_engram_standalone`).
"""

import argparse
import importlib.util
import os
import shutil

CODE_FILES = ["config.py", "hashing.py", "module.py", "sparse.py",
              "configuration_qwen3_5_engram.py", "modeling_qwen3_5_engram.py",
              "vllm_model.py", "vllm_plugin.py"]

PYPROJECT = """\
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "{dist}"
version = "{version}"
description = "Qwen3.5 + Engram model code exported with megatron-engram, as a vLLM plugin"
requires-python = ">=3.10"

[project.entry-points."vllm.general_plugins"]
{name} = "{name}.vllm_plugin:register"

[tool.setuptools]
packages = ["{name}"]
package-dir = {{{name} = "."}}
include-package-data = false
"""


def source_dir() -> str:
    """The megatron_engram sources: the importable package if any, else this checkout's."""
    spec = importlib.util.find_spec("megatron_engram")  # locates without importing torch
    if spec is not None and spec.submodule_search_locations:
        return list(spec.submodule_search_locations)[0]
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src", "megatron_engram")


def make_package(model_dir: str, name: str, version: str = "0.1.0") -> None:
    if not name.isidentifier():
        raise ValueError(f"the package name must be a Python identifier, got {name!r}")
    src = source_dir()
    for f in CODE_FILES:
        shutil.copy(os.path.join(src, f), model_dir)
    with open(os.path.join(model_dir, "__init__.py"), "w") as fh:
        fh.write(f'"""{name}: Qwen3.5 + Engram model code, bundled with its weights."""\n')
    with open(os.path.join(model_dir, "pyproject.toml"), "w") as fh:
        fh.write(PYPROJECT.format(name=name, dist=name.replace("_", "-"), version=version))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dir", help="directory written by scripts/export_hf.py")
    p.add_argument("--name", required=True, help="Python package name, e.g. q35_engram")
    p.add_argument("--version", default="0.1.0")
    a = p.parse_args()
    make_package(a.model_dir, a.name, a.version)
    print(f"{a.model_dir}: package {a.name} ({', '.join(CODE_FILES)}, __init__.py, pyproject.toml); "
          f"install with: pip install {a.model_dir}")


if __name__ == "__main__":
    main()
