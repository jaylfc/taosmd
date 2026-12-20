"""Doc invariants for the LongMemEval variant labels (tsk-abob66)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

RECALL5_SENTENCE = (
    "Recall@5 counts a question as found when at least one of its evidence "
    "sessions is in the top 5."
)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "rel",
    ["docs/benchmarks.md", "AGENTS.md", "README.md", "docs/research-report.md"],
)
def test_recall5_definition_is_stated_once_per_file(rel: str) -> None:
    assert read(rel).count(RECALL5_SENTENCE) == 1


def test_benchmarks_judge_section_is_longmemeval_oracle() -> None:
    text = read("docs/benchmarks.md")
    assert (
        "### End-to-end Judge on LongMemEval oracle (the generation-side number)"
        in text
    )
    assert "### End-to-end Judge on LongMemEval-S" not in text
    assert (
        '<a id="end-to-end-judge-on-longmemeval-s-the-generation-side-number"></a>'
        in text
    )


@pytest.mark.parametrize("rel", ["docs/benchmarks.md", "AGENTS.md", "README.md"])
def test_no_end_to_end_judge_number_is_labeled_longmemeval_s(rel: str) -> None:
    text = read(rel)
    assert "LongMemEval-S full-500" not in text
    assert "End-to-end Judge on LongMemEval-S" not in text
    assert "LongMemEval-S end-to-end Judge" not in text


def test_agents_headline_splits_retrieval_and_judge_variants() -> None:
    text = read("AGENTS.md")
    assert "97.0% Recall@5 on LongMemEval-S" in text
    assert "end-to-end Judge baseline on LongMemEval oracle" in text
    assert "on the same LongMemEval oracle set" in text


def test_agents_headline_names_the_shipped_factual_recall_reader() -> None:
    """AGENTS.md must name the reader the factual-recall profile ships
    (granite4.1:8b at the 12 and 8 GB tiers, F-016), as README and
    generator_profiles do. A different pick at either tier fails the test."""
    from taosmd import generator_profiles as gp

    models = gp.get_profile("factual-recall").models
    shipped = {tier: models[tier].split(":", 1)[1] for tier in ("gpu-12gb", "gpu-8gb")}
    assert shipped == {"gpu-12gb": "granite4.1:8b", "gpu-8gb": "granite4.1:8b"}
    text = read("AGENTS.md")
    assert "`factual-recall` generator profile (granite4.1:8b at the 12 and 8 GB tiers)" in text
    assert "gemma4:12b" not in text.replace("prior gemma4:12b pick", "")


def test_readme_headline_splits_retrieval_and_judge_variants() -> None:
    text = read("README.md")
    assert "97.0% Recall@5 on LongMemEval-S" in text
    assert "end-to-end Judge number on LongMemEval oracle" in text
    assert "end-to-end Judge on LongMemEval oracle" in text
    assert "end-to-end-judge-on-longmemeval-oracle-the-generation-side-number" in text
    assert "end-to-end-judge-on-longmemeval-s-the-generation-side-number" not in text


def test_research_report_index_labels_judge_numbers_as_oracle() -> None:
    text = read("docs/research-report.md")
    assert "| F-012 | LongMemEval oracle end-to-end Judge" in text
    assert "| F-013 | LongMemEval oracle end-to-end Judge" in text
    assert "| E-021 | Generator-prompt ablation on LongMemEval oracle" in text
    assert "| F-012 | LongMemEval-S end-to-end Judge" not in text
    assert "| F-013 | LongMemEval-S end-to-end Judge" not in text


def test_changelog_fragment_has_no_forbidden_trailer() -> None:
    fragments = sorted((ROOT / "changelog.d").glob("*abob66*.md"))
    assert len(fragments) == 1
    text = fragments[0].read_text(encoding="utf-8")
    assert text.lstrip().startswith("### ")
    for line in text.splitlines():
        assert not re.match(r"^\s*Migration:", line)
        assert not re.match(r"^\s*Manual:", line)


def test_headline_numbers_are_unchanged() -> None:
    agents = read("AGENTS.md")
    for number in ("97.0%", "42.8%", "51.2%", "53.8", "61.4"):
        assert number in agents
    benchmarks = read("docs/benchmarks.md")
    for number in ("54.8", "60.4", "74.6%", "47.2%"):
        assert number in benchmarks
