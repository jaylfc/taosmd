"""Tests for --question-ids help text across runners."""

from __future__ import annotations

import pytest

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCOMO = REPO_ROOT / "benchmarks" / "locomo_runner.py"
LONGMEMEVAL = REPO_ROOT / "benchmarks" / "longmemeval_runner.py"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def locomo():
    return _load(LOCOMO, "locomo_runner_e059")


@pytest.fixture(scope="module")
def lme():
    return _load(LONGMEMEVAL, "longmemeval_runner_e059")


def _get_question_ids_help(mod, is_locomo: bool) -> str:
    if is_locomo:
        parser = mod._build_parser()
    else:
        parser = mod.build_parser()
    for action in parser._actions:
        if "--question-ids" in action.option_strings:
            return action.help
    return ""


def _assert_help_contains(help_text: str, *words: str) -> None:
    lower = help_text.lower()
    for word in words:
        assert word.lower() in lower, (
            f"help text missing {word!r}: {help_text!r}"
        )


def test_locomo_question_ids_help_contains_required_words(locomo):
    help_text = _get_question_ids_help(locomo, is_locomo=True)
    _assert_help_contains(help_text, "bypasses", "--limit", "--per-conv-limit", "category")


def test_longmemeval_question_ids_help_contains_required_words(lme):
    help_text = _get_question_ids_help(lme, is_locomo=False)
    _assert_help_contains(help_text, "bypasses", "--limit")