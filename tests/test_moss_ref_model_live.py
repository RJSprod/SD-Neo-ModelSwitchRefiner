"""MOSS Ref Fast on Forge's own MOSS-Image (opt-in): ``tests/live/moss_ref_model_live.py``.

Runs where ``MC_TORCH_PYTHON`` names a Python with PyTorch (the CPU build does),
``safetensors``, ``einops`` and Forge Neo's ``comfy-kitchen`` and ``gguf``, and
``MC_FORGE_ROOT`` a Forge Neo checkout. Run it whenever :mod:`mc_moss_ref`'s model half
changes, and whenever Forge Neo changes ``backend/nn/moss_image.py``: nothing else here
runs the model.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent / "live" / "moss_ref_model_live.py"


def test_it_makes_what_the_node_makes_on_forges_own_model():
    python, forge = os.environ.get("MC_TORCH_PYTHON"), os.environ.get("MC_FORGE_ROOT")
    if not python or not forge:
        pytest.skip("MC_TORCH_PYTHON and MC_FORGE_ROOT name no PyTorch and Forge Neo here")
    done = subprocess.run([python, str(SCRIPT)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    assert done.stdout.count("ok   ") >= 25
