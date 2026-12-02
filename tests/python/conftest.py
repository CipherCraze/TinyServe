"""Shared fixtures for the Python tests.

GPU tests need the compiled `_tinyserve` module (build with TINYSERVE_BUILD_PYTHON=ON), the
weights (scripts/download_weights.py) and the reference dumps (scripts/dump_reference.py).
They are skipped automatically when any of these is missing, e.g. in CI.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("TINYSERVE_BUILD", ROOT / "build"))
WEIGHTS = ROOT / "weights" / "gpt2" / "model.safetensors"
REF = ROOT / "ref"


def _import_engine():
    """Import _tinyserve from the build folder, or return None if it isn't available."""
    if os.name == "nt":
        # Python on Windows doesn't search PATH for an extension's DLLs (cudart, cublas).
        # CUDA_PATH is set by the CUDA installer but only seen by new logins, so also look in
        # the default install folder.
        roots = [os.environ.get("CUDA_PATH")]
        roots += sorted(Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA").glob("v*"), reverse=True)
        for root in filter(None, roots):
            dirs = [Path(root, sub) for sub in ("bin", "bin/x64") if Path(root, sub).is_dir()]
            for d in dirs:
                os.add_dll_directory(str(d))
            if dirs:
                break
    sys.path.insert(0, str(BUILD))
    try:
        import _tinyserve

        return _tinyserve
    except ImportError as e:
        print(f"\n[conftest] cannot import _tinyserve: {e}")
        return None


@pytest.fixture(scope="session")
def engine_module():
    mod = _import_engine()
    if mod is None:
        pytest.skip(f"_tinyserve module not built in {BUILD}")
    return mod


@pytest.fixture(scope="session")
def model(engine_module):
    if not WEIGHTS.exists():
        pytest.skip("weights missing: run scripts/download_weights.py")
    return engine_module.GPT2Model(str(WEIGHTS))


def _manifest(precision: str) -> dict:
    path = REF / precision / "manifest.json"
    if not path.exists():
        pytest.skip("reference dumps missing: run scripts/dump_reference.py")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def manifest32():
    return _manifest("fp32")


def load_ref(precision: str, prompt: int, name: str) -> np.ndarray:
    """Load ref/<precision>/p<prompt>_<name>.bin with the shape from its .json."""
    stem = REF / precision / f"p{prompt}_{name}"
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    return np.fromfile(stem.with_suffix(".bin"), dtype="<f4").reshape(meta["shape"])
