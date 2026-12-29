"""onnxruntime sends usage events to its maker unless ORT_DISABLE_TELEMETRY is set before it starts."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# What the C library sees, not only Python's own copy of the environment.
SHOW = "import ctypes; g = ctypes.CDLL(None).getenv; g.restype = ctypes.c_char_p; print((g(b'ORT_DISABLE_TELEMETRY') or b'unset').decode())"


def _seen_after(statement: str, value: str | None) -> str:
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    env["PYTHONPATH"] = str(ROOT)
    if value is not None:
        env["ORT_DISABLE_TELEMETRY"] = value
    done = subprocess.run([sys.executable, "-c", f"{statement}; {SHOW}"], env=env, cwd=ROOT,
                          capture_output=True, text=True, timeout=120, check=True)
    return done.stdout.strip()


pytestmark = pytest.mark.skipif(os.name == "nt", reason="reads the environment through the C library")


@pytest.mark.parametrize("statement", ["import taosmd", "import taosmd.vector_memory", "import taosmd.cross_encoder"])
def test_the_events_are_off_before_onnxruntime_can_start(statement):
    assert _seen_after(statement, None) == "1"


def test_a_value_the_user_set_stays():
    assert _seen_after("import taosmd", "0") == "0"
