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


def assert_logits_close_to_hf(ours: np.ndarray, prompt: int, positions: slice, what: str) -> None:
    """Our logits for `positions` of a reference prompt must be within 2x of PyTorch FP16's own
    error vs HF FP32 over the whole prompt (plan §14.3, criterion 3).

    Used instead of comparing two of our own code paths with each other: each path has its own
    FP16 rounding, so their difference can be up to twice the error of either. Measured on
    Day 10: our error is 0.06-0.57 where PyTorch FP16's is 0.13-0.32; a wrong KV-cache read is
    off by ~12.
    """
    ref = load_ref("fp32", prompt, "logits")
    yardstick = np.abs(load_ref("fp16", prompt, "logits") - ref).max()
    err = float(np.abs(ours - ref[positions]).max())
    assert err <= 2 * yardstick, f"{what}: max |ours - HF32| = {err:.3f} > 2 x {yardstick:.3f}"
