"""Input validation for benchmarks/locomo_rescore.py.

Every input path (default offline and --rejudge-model) must reject bad inputs
with exit code 2 and an 'ERROR:' message on stderr, never a traceback.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "benchmarks" / "locomo_rescore.py"


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )


def _assert_bad_input(result: subprocess.CompletedProcess[str]) -> None:
    assert result.returncode == 2, (
        f"expected exit code 2, got {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    assert "ERROR:" in result.stderr, (
        f"expected 'ERROR:' on stderr\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


# Each bad input is exercised on BOTH paths: default (offline) and --rejudge-model.
# The --rejudge-model path validates input before making any network call.


def test_invalid_json_default_path(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("nope")
    _assert_bad_input(_run([str(p)]))


def test_invalid_json_rejudge_path(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("nope")
    _assert_bad_input(_run([str(p), "--rejudge-model", "fake-model"]))


def test_top_level_list_default_path(tmp_path: Path) -> None:
    p = tmp_path / "list.json"
    p.write_text("[1,2]")
    _assert_bad_input(_run([str(p)]))


def test_top_level_list_rejudge_path(tmp_path: Path) -> None:
    p = tmp_path / "list.json"
    p.write_text("[1,2]")
    _assert_bad_input(_run([str(p), "--rejudge-model", "fake-model"]))


def test_non_list_results_default_path(tmp_path: Path) -> None:
    p = tmp_path / "badshape.json"
    p.write_text('{"results": {}}')
    _assert_bad_input(_run([str(p)]))


def test_non_list_results_rejudge_path(tmp_path: Path) -> None:
    p = tmp_path / "badshape.json"
    p.write_text('{"results": {}}')
    _assert_bad_input(_run([str(p), "--rejudge-model", "fake-model"]))


def test_missing_file_default_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    _assert_bad_input(_run([str(missing)]))


def test_missing_file_rejudge_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    _assert_bad_input(_run([str(missing), "--rejudge-model", "fake-model"]))
