"""E-062 reranker bake-off harness: offline, fake-adapter tests.

No GPU, no HF downloads. Everything is deterministic.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import e062_adapters  # noqa: E402
import e062_rerank_bakeoff  # noqa: E402
import e062_abstention_gate  # noqa: E402
from taosmd.cross_encoder import CrossEncoderReranker  # noqa: E402

OFF = e062_adapters.OFF
BGE = e062_adapters.BGE
ETTIN = e062_adapters.ETTIN


# --- fakes ------------------------------------------------------------------

class FakeArmA(e062_adapters.RerankerAdapter):
    """Moves gold items into the top 10."""

    name = "fake-a"

    def _rerank(self, query, candidates):
        gold = [c for c in candidates if c.get("_gold")]
        rest = [c for c in candidates if not c.get("_gold")]
        return gold + rest


class FakeArmB(e062_adapters.RerankerAdapter):
    """Preserves input order (gold items stay at rank 15 / 16)."""

    name = "fake-b"

    def _rerank(self, query, candidates):
        return list(candidates)


class FakeC0(e062_adapters.RerankerAdapter):
    """Control that preserves input order."""

    name = "c0"

    def _rerank(self, query, candidates):
        return list(candidates)


def _make_pool(qid, gold_positions=(14, 15), n=50):
    """Pool of 50 candidates; gold items at gold_positions (0-based)."""
    candidates = []
    for i in range(n):
        candidates.append({
            "text": f"candidate {i}",
            "metadata": {"dia_id": f"dia-{i}"},
            "_gold": i in gold_positions,
        })
    return {
        "question_id": qid,
        "question": f"question {qid}",
        "question_date": "2024-01-01",
        "question_type": "temporal",
        "gold_sessions": ["s1"],
        "gold_turns": [f"dia-{i}" for i in gold_positions],
        "candidates": candidates,
    }


# --- 1. default-off invariance ---------------------------------------------

def test_default_off_invariance_unchanged():
    """Shipped CrossEncoderReranker() default lookup and recipes are untouched."""
    import taosmd.recipes as recipes

    schema = recipes.recipe_schema()
    reranker_prop = schema["properties"]["retrieval"]["properties"]["reranker"]
    assert reranker_prop["enum"] == ["none", "bge-v2-m3"]
    assert reranker_prop["default"] == "none"

    # Default lookup: model.onnx wins over onnx/model.onnx, unchanged from master.
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "model.onnx").write_bytes(b"root-model")
        (root / "onnx").mkdir()
        (root / "onnx" / "model.onnx").write_bytes(b"nested-model")
        reranker = CrossEncoderReranker(onnx_path=str(root))
        assert reranker.available is True
        assert reranker._model_file.endswith("model.onnx")
        assert reranker._model_file == str(root / "model.onnx")


# --- 2. contamination denylist enforcement ----------------------------------

@pytest.mark.parametrize("repo", [
    "zstanjj/MemSifter-4B-Thinking",
    "wtqiu/DimMem-4B-Longmemeval",
    "Belha83/privatmemo-locomo-ranker",
])
def test_contamination_denylist_exits_2(repo):
    """Excluded contaminated models refuse with exit code 2 before any load."""
    with pytest.raises(SystemExit) as exc:
        e062_adapters.refuse_contaminated(repo)
    assert exc.value.code == 2


def test_contamination_denylist_allows_clean_model():
    """A non-excluded model passes the denylist gate (no exit)."""
    e062_adapters.refuse_contaminated("Daecore/ettin-150m-memory-reranker-ft-v1")
    e062_adapters.refuse_contaminated("BAAI/bge-reranker-v2-m3")


# --- 3. explicit ONNX filename loading --------------------------------------

def test_explicit_onnx_filename_loads_model_vulkan(tmp_path):
    """Ettin-style explicit model_file=model.vulkan.onnx is located; LFS pointers refused."""
    onnx_dir = tmp_path / "ettin"
    onnx_dir.mkdir()
    (onnx_dir / "model.vulkan.onnx").write_bytes(b"vulkan-model")

    reranker = CrossEncoderReranker(
        onnx_path=str(onnx_dir), model_file="model.vulkan.onnx"
    )
    assert reranker.available is True
    assert reranker._model_file == str(onnx_dir / "model.vulkan.onnx")

    # An LFS pointer in place of the model file is refused.
    (onnx_dir / "model.vulkan.onnx").write_text(
        "version https://git-lfs.github.com/spec/v1\nsha256=deadbeef\n"
    )
    refused = CrossEncoderReranker(
        onnx_path=str(onnx_dir), model_file="model.vulkan.onnx"
    )
    assert refused.available is False
    assert refused._model_file is None


# --- 4. frozen-pool paired metrics ------------------------------------------

def test_frozen_pool_paired_metrics():
    """Paired any_r10 / all_r10 / r5 / ndcg10 and deltas vs C0 / F0."""
    pools = [_make_pool(f"q{i}") for i in range(3)]
    arms = [
        ("C0", FakeC0()),
        ("F0", e062_adapters.NoRerankerAdapter()),
        ("A", FakeArmA()),
        ("B", FakeArmB()),
    ]
    results = e062_rerank_bakeoff.evaluate_pool(arms, pools[0], top_k=10)

    # FakeArmA moves both gold items into top 10 (ranks 1, 2).
    a = results["A"]
    assert a["any_r10"] == 1.0
    assert a["all_r10"] == 1.0
    assert a["r5"] == 1.0
    assert a["ndcg10"] == 1.0

    # FakeArmB / F0 / C0 leave gold at rank 15/16: nothing in top 10.
    for name in ("B", "F0", "C0"):
        assert results[name]["any_r10"] == 0.0
        assert results[name]["all_r10"] == 0.0
        assert results[name]["r5"] == 0.0
        assert results[name]["ndcg10"] == 0.0

    # Paired delta vs C0 / F0: A gains exactly +1.0 on any_r10 / all_r10.
    assert a["delta_vs_c0"]["any_r10"] == 1.0
    assert a["delta_vs_c0"]["all_r10"] == 1.0
    assert a["delta_vs_f0"]["any_r10"] == 1.0
    assert a["delta_vs_f0"]["all_r10"] == 1.0


# --- 5. latency & VRAM cap enforcement --------------------------------------

def test_latency_vram_cap_enforcement_cpu():
    """CPU caps: p50 <= 2.0s, p95 <= 4.0s; FAIL even if R@10 beats C0 by +3."""
    verdict, reasons = e062_rerank_bakeoff.check_caps(
        {"p50_ms": 2500.0, "p95_ms": 1000.0, "any_r10": 0.8}, "cpu"
    )
    assert verdict == "FAIL"
    assert any("p50" in r for r in reasons)

    verdict, reasons = e062_rerank_bakeoff.check_caps(
        {"p50_ms": 1500.0, "p95_ms": 4500.0}, "cpu"
    )
    assert verdict == "FAIL"
    assert any("p95" in r for r in reasons)

    verdict, reasons = e062_rerank_bakeoff.check_caps(
        {"p50_ms": 1000.0, "p95_ms": 3000.0}, "cpu"
    )
    assert verdict == "PASS"


def test_latency_vram_cap_enforcement_gpu():
    """GPU caps: p50 <= 1.0s, p95 <= 2.0s, peak VRAM <= 10 GiB."""
    verdict, reasons = e062_rerank_bakeoff.check_caps(
        {"p50_ms": 1500.0, "p95_ms": 500.0, "peak_vram_gib": 11.0}, "cuda"
    )
    assert verdict == "FAIL"
    assert any("VRAM" in r for r in reasons)

    verdict, reasons = e062_rerank_bakeoff.check_caps(
        {"p50_ms": 1500.0, "p95_ms": 500.0, "peak_vram_gib": 8.0}, "cuda"
    )
    assert verdict == "FAIL"
    assert any("p50" in r for r in reasons)

    verdict, reasons = e062_rerank_bakeoff.check_caps(
        {"p50_ms": 800.0, "p95_ms": 1500.0, "peak_vram_gib": 8.0}, "cuda"
    )
    assert verdict == "PASS"


# --- 6. conditional Arm 4 trigger guard -------------------------------------

def test_arm4_trigger_guard_not_triggered():
    """_abs=0.85, false_abs=0.04: trigger not met, Arm 4 does not execute."""
    triggered, reason = e062_abstention_gate.check_trigger(
        {"_abs": 0.85, "false_abs": 0.04}
    )
    assert triggered is False
    assert reason == "trigger not met"


def test_arm4_trigger_guard_triggered():
    """_abs=0.70 OR false_abs=0.10: trigger met, Arm 4 executes."""
    triggered, _ = e062_abstention_gate.check_trigger(
        {"_abs": 0.70, "false_abs": 0.04}
    )
    assert triggered is True
    triggered, _ = e062_abstention_gate.check_trigger(
        {"_abs": 0.85, "false_abs": 0.10}
    )
    assert triggered is True


def test_arm4_stratified_split_zero_overlap():
    """Dev split (50: 3 _abs + 47 answerable) vs held-out (450), zero ID overlap."""
    items = []
    for i in range(500):
        items.append({
            "question_id": f"q{i:04d}" + ("_abs" if i < 3 else ""),
            "question": f"question {i}",
        })
    dev, held_out = e062_abstention_gate.stratified_split(items)
    assert len(dev) == 50, len(dev)
    assert len(held_out) == 450, len(held_out)
    dev_abs = [it for it in dev if it["question_id"].endswith("_abs")]
    assert len(dev_abs) == 3, dev_abs
    dev_ids = {it["question_id"] for it in dev}
    held_ids = {it["question_id"] for it in held_out}
    assert not (dev_ids & held_ids)
    assert dev_ids | held_ids == {it["question_id"] for it in items}
