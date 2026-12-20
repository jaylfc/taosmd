"""E-062 reranker bake-off harness: offline, fake-adapter tests.

No GPU, no HF downloads. Everything is deterministic.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import e062_adapters  # noqa: E402
import e062_rerank_bakeoff  # noqa: E402
import e062_abstention_gate  # noqa: E402
from taosmd.cross_encoder import CrossEncoderReranker  # noqa: E402
import taosmd.recipes  # noqa: E402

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
        candidates.append(
            {
                "text": f"candidate {i}",
                "metadata": {"dia_id": f"dia-{i}"},
                "_gold": i in gold_positions,
            }
        )
    return {
        "question_id": qid,
        "question": f"question {qid}",
        "question_date": "2024-01-01",
        "question_type": "temporal",
        "gold_sessions": ["s1"],
        "gold_turns": [f"dia-{i}" for i in gold_positions],
        "candidates": candidates,
    }


# --- 1. default-off invariance ----------------------------------------------


def test_default_off_invariance_unchanged():
    """Shipped CrossEncoderReranker() default lookup and recipes are untouched."""
    schema = taosmd.recipes.recipe_schema()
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


@pytest.mark.parametrize(
    "repo",
    [
        "zstanjj/MemSifter-4B-Thinking",
        "wtqiu/DimMem-4B-Longmemeval",
        "Belha83/privatmemo-locomo-ranker",
    ],
)
def test_contamination_denylist_exits_2(repo):
    """Excluded contaminated models refuse with exit code 2 before any load."""
    with pytest.raises(SystemExit) as exc:
        e062_adapters.refuse_contaminated(repo)
    assert exc.value.code == 2


def test_contamination_denylist_allows_clean_model():
    """A non-excluded model passes the denylist gate (no exit)."""
    e062_adapters.refuse_contaminated("Daecore/ettin-150m-memory-reranker-ft-v1")
    e062_adapters.refuse_contaminated("BAAI/bge-reranker-v2-m3")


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


# --- 5b. missing latency/VRAM metrics must FAIL (E-062 blocker 1) ----------


def test_check_caps_missing_metrics_fail_names_metric():
    """check_caps({}, 'cuda') must FAIL with a reason naming each missing metric."""
    verdict, reasons = e062_rerank_bakeoff.check_caps({}, "cuda")
    assert verdict == "FAIL"
    assert any("p50" in r for r in reasons), reasons
    assert any("p95" in r for r in reasons), reasons
    assert any("VRAM" in r or "peak_vram" in r for r in reasons), reasons

    verdict, reasons = e062_rerank_bakeoff.check_caps({}, "cpu")
    assert verdict == "FAIL"
    assert any("p50" in r for r in reasons), reasons
    assert any("p95" in r for r in reasons), reasons

    # p50 present but p95 missing -> FAIL naming p95.
    verdict, reasons = e062_rerank_bakeoff.check_caps({"p50_ms": 500.0}, "cpu")
    assert verdict == "FAIL"
    assert any("p95" in r for r in reasons), reasons

    # p95 present but p50 missing -> FAIL naming p50.
    verdict, reasons = e062_rerank_bakeoff.check_caps({"p95_ms": 500.0}, "cpu")
    assert verdict == "FAIL"
    assert any("p50" in r for r in reasons), reasons

    # All metrics present and within caps -> PASS.
    verdict, reasons = e062_rerank_bakeoff.check_caps(
        {"p50_ms": 800.0, "p95_ms": 1500.0, "peak_vram_gib": 8.0}, "cuda"
    )
    assert verdict == "PASS"
    assert reasons == []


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
    triggered, _ = e062_abstention_gate.check_trigger({"_abs": 0.70, "false_abs": 0.04})
    assert triggered is True
    triggered, _ = e062_abstention_gate.check_trigger({"_abs": 0.85, "false_abs": 0.10})
    assert triggered is True


def test_arm4_stratified_split_zero_overlap():
    """Dev split (50: 3 _abs + 47 answerable) vs held-out (450), zero ID overlap."""
    items = []
    for i in range(500):
        items.append(
            {
                "question_id": f"q{i:04d}" + ("_abs" if i < 3 else ""),
                "question": f"question {i}",
            }
        )
    dev, held_out = e062_abstention_gate.stratified_split(items)
    assert len(dev) == 50, len(dev)
    assert len(held_out) == 450, len(held_out)
    dev_abs = [it for it in dev if it["question_id"].endswith("_abs")]
    assert len(dev_abs) == 3, dev_abs
    dev_ids = {it["question_id"] for it in dev}
    held_ids = {it["question_id"] for it in held_out}
    assert not (dev_ids & held_ids)
    assert dev_ids | held_ids == {it["question_id"] for it in items}


# --- 7. frozen-pool dumping writes JSONL with ids + text (E-062 blocker 2) --


def test_build_pools_writes_jsonl_with_ids_and_text(tmp_path):
    """build_pools dumps top-k candidates (ids + text) per question as JSONL."""
    questions = [
        {
            "question_id": "q1",
            "question": "what is x",
            "question_date": "2024-01-01",
            "question_type": "temporal",
            "gold_sessions": ["s1"],
            "gold_turns": ["t1"],
        },
        {
            "question_id": "q2",
            "question": "who is y",
            "question_date": "2024-01-02",
            "question_type": "factual",
            "gold_sessions": [],
            "gold_turns": [],
        },
    ]

    def fake_fetch(query, top_k, data_dir):
        assert top_k == 2
        return [
            {"id": "c1", "text": "alpha"},
            {"id": "c2", "text": "beta"},
        ]

    with (
        patch.object(
            e062_rerank_bakeoff, "_load_dataset_questions", return_value=questions
        ),
        patch.object(e062_rerank_bakeoff, "_fetch_candidates", side_effect=fake_fetch),
    ):
        out = tmp_path / "pools.jsonl"
        code = e062_rerank_bakeoff.build_pools("locomo", str(out), rerank_pool=2)
    assert code == 0

    pools = e062_rerank_bakeoff.load_pools(str(out))
    assert len(pools) == 2
    assert pools[0]["question_id"] == "q1"
    assert pools[0]["question"] == "what is x"
    assert pools[0]["gold_turns"] == ["t1"]
    assert pools[0]["candidates"] == [
        {"id": "c1", "text": "alpha"},
        {"id": "c2", "text": "beta"},
    ]
    assert pools[1]["question_id"] == "q2"
    assert pools[1]["candidates"] == [
        {"id": "c1", "text": "alpha"},
        {"id": "c2", "text": "beta"},
    ]


def test_build_pools_empty_dataset_writes_empty_jsonl(tmp_path):
    """build_pools with no questions writes an empty JSONL file, no crash."""
    with (
        patch.object(e062_rerank_bakeoff, "_load_dataset_questions", return_value=[]),
        patch.object(e062_rerank_bakeoff, "_fetch_candidates") as fetch,
    ):
        out = tmp_path / "pools.jsonl"
        code = e062_rerank_bakeoff.build_pools("longmemeval", str(out))
    assert code == 0
    fetch.assert_not_called()
    assert out.read_text() == ""


# --- 8. --check-caps wired to --pools + per-arm metrics (E-062 blocker 3) --


def _write(path, text):
    path.write_text(text)
    return str(path)


def test_check_caps_cli_missing_pools_is_error():
    """--check-caps without --pools is an error (exit 2)."""
    code = e062_rerank_bakeoff.main(["--check-caps"])
    assert code == 2


def test_check_caps_cli_missing_pools_file_is_error(tmp_path):
    """--check-caps with a nonexistent --pools file is an error (exit 2)."""
    code = e062_rerank_bakeoff.main(
        ["--check-caps", "--pools", str(tmp_path / "nope.jsonl")]
    )
    assert code == 2


def test_check_caps_cli_fail_metrics_exits_nonzero(tmp_path):
    """--check-caps exits non-zero when any arm breaches a cap."""
    pools = _write(tmp_path / "pools.jsonl", '{"question_id":"q1"}\n')
    metrics = _write(
        tmp_path / "metrics.jsonl",
        '{"arm":"c0","device":"cpu","p50_ms":3000.0,"p95_ms":1000.0}\n',
    )
    code = e062_rerank_bakeoff.main(
        [
            "--check-caps",
            "--pools",
            pools,
            "--metrics",
            metrics,
            "--device",
            "cpu",
        ]
    )
    assert code != 0


def test_check_caps_cli_pass_metrics_exits_zero(tmp_path):
    """--check-caps exits zero when all arms are within caps."""
    pools = _write(tmp_path / "pools.jsonl", '{"question_id":"q1"}\n')
    metrics = _write(
        tmp_path / "metrics.jsonl",
        '{"arm":"c0","device":"cpu","p50_ms":500.0,"p95_ms":1000.0}\n'
        '{"arm":"q","device":"cuda","p50_ms":800.0,"p95_ms":1500.0,"peak_vram_gib":8.0}\n',
    )
    code = e062_rerank_bakeoff.main(
        [
            "--check-caps",
            "--pools",
            pools,
            "--metrics",
            metrics,
            "--device",
            "cuda",
        ]
    )
    assert code == 0


# --- 9. --check-caps fails closed when metrics are missing (tsk-cspc22) ---


def test_check_caps_cli_missing_metrics_flag_exits_2(tmp_path, capsys):
    """--check-caps without --metrics exits 2, naming the flag on stderr."""
    pools = _write(tmp_path / "pools.jsonl", '{"question_id":"q1"}\n')
    code = e062_rerank_bakeoff.main(["--check-caps", "--pools", pools])
    assert code == 2
    err = capsys.readouterr().err
    assert "ERROR" in err, err
    assert "--metrics" in err, err


def test_check_caps_cli_missing_metrics_file_exits_2(tmp_path, capsys):
    """--check-caps with a nonexistent --metrics file exits 2, naming the file."""
    pools = _write(tmp_path / "pools.jsonl", '{"question_id":"q1"}\n')
    missing = str(tmp_path / "does-not-exist.jsonl")
    code = e062_rerank_bakeoff.main(
        ["--check-caps", "--pools", pools, "--metrics", missing]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "ERROR" in err, err
    assert missing in err, err


def test_check_caps_cli_zero_arms_metrics_exits_2(tmp_path, capsys):
    """A --metrics file with zero arms exits 2, naming the file."""
    pools = _write(tmp_path / "pools.jsonl", '{"question_id":"q1"}\n')
    metrics = _write(tmp_path / "metrics.jsonl", "\n   \n\n")
    code = e062_rerank_bakeoff.main(
        ["--check-caps", "--pools", pools, "--metrics", metrics]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "ERROR" in err, err
    assert "arm" in err, err
    assert metrics in err, err


def test_check_caps_cli_malformed_metrics_line_exits_2(tmp_path, capsys):
    """A metrics line that is not JSON exits 2 with an ERROR line, not a traceback."""
    pools = _write(tmp_path / "pools.jsonl", '{"question_id":"q1"}\n')
    metrics = _write(tmp_path / "metrics.jsonl", '{"arm":"c0",\n')
    code = e062_rerank_bakeoff.main(
        ["--check-caps", "--pools", pools, "--metrics", metrics]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "ERROR" in err, err
    assert metrics in err, err


def test_check_caps_cli_pools_no_longer_loaded(tmp_path, capsys):
    """--check-caps no longer loads the pools file: invalid JSONL pools do not fail it."""
    pools = _write(tmp_path / "pools.jsonl", "{not valid jsonl\n")
    metrics = _write(
        tmp_path / "metrics.jsonl",
        '{"arm":"c0","device":"cpu","p50_ms":500.0,"p95_ms":1000.0}\n',
    )
    code = e062_rerank_bakeoff.main(
        ["--check-caps", "--pools", pools, "--metrics", metrics]
    )
    assert code == 0


# --- 10. build_pools logs and counts fetch failures (tsk-cspc22) ---------


def _questions(qids):
    return [
        {
            "question_id": qid,
            "question": f"question {qid}",
            "question_date": "2024-01-01",
            "question_type": "temporal",
            "gold_sessions": [],
            "gold_turns": [],
        }
        for qid in qids
    ]


def test_build_pools_fetch_failure_logs_qid_and_exception_type(tmp_path, capsys):
    """build_pools logs the question id and exception type for a failed fetch."""
    questions = _questions(["q1", "q2"])

    def failing_fetch(query, top_k, data_dir):
        if query == "question q1":
            raise ConnectionError("boom")
        return [{"id": "c1", "text": "alpha"}]

    with (
        patch.object(
            e062_rerank_bakeoff, "_load_dataset_questions", return_value=questions
        ),
        patch.object(
            e062_rerank_bakeoff, "_fetch_candidates", side_effect=failing_fetch
        ),
    ):
        out = tmp_path / "pools.jsonl"
        code = e062_rerank_bakeoff.build_pools("locomo", str(out), rerank_pool=2)
    assert code == 0
    err = capsys.readouterr().err
    assert "q1" in err, err
    assert "ConnectionError" in err, err


def test_build_pools_fetch_failure_counted_in_summary(tmp_path, capsys):
    """The build_pools summary counts fetches that failed; pools keep their structure."""
    questions = _questions(["q1", "q2", "q3"])

    def failing_fetch(query, top_k, data_dir):
        if query in ("question q1", "question q3"):
            raise RuntimeError("down")
        return [{"id": "c1", "text": "alpha"}]

    with (
        patch.object(
            e062_rerank_bakeoff, "_load_dataset_questions", return_value=questions
        ),
        patch.object(
            e062_rerank_bakeoff, "_fetch_candidates", side_effect=failing_fetch
        ),
    ):
        out = tmp_path / "pools.jsonl"
        code = e062_rerank_bakeoff.build_pools("longmemeval", str(out), rerank_pool=2)
    assert code == 0
    pools = e062_rerank_bakeoff.load_pools(str(out))
    assert len(pools) == 3
    assert pools[0]["candidates"] == []
    assert pools[1]["candidates"] == [{"id": "c1", "text": "alpha"}]
    assert pools[2]["candidates"] == []
    out_text, err = capsys.readouterr()
    assert "2 fetch failures" in out_text, out_text
