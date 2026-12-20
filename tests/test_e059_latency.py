"""E-059 latency driver: run order, resume, and the summary gate. No network."""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from benchmarks import e059_latency as lat
from benchmarks import openai_reader

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def cleared(monkeypatch):
    """Record the untimed requests instead of sending them."""
    sent = []
    monkeypatch.setattr(lat, "clear_prompt", lambda gateway, model: sent.append(model))
    return sent


@pytest.fixture
def ids_dir(tmp_path):
    d = tmp_path / "ids"
    d.mkdir()
    for ds, name in lat.ID_FILES:
        (d / name).write_text("".join(f"{ds}-{i}\n" for i in range(40)))
    return d


def _doc(dataset: str, wall_ms: float, **extra) -> str:
    meta = {"wall_ms": wall_ms, "prompt_tokens": 100, "completion_tokens": 10,
            "cached_tokens": 4, **extra}
    row = {"reader": meta} if dataset == "locomo" else {"product": {"reader": meta}}
    return json.dumps({"results": [row]})


def _run_args(ids_dir, out, *extra):
    return ["run", "--ids", str(ids_dir), "--out", str(out), "--taostask-ref", "lease-1", *extra]


def test_order_is_balanced_over_sixty_questions():
    orders = [lat.combo_order(i) for i in range(60)]
    assert all(sorted(o) == sorted(lat.COMBOS) for o in orders)
    assert Counter(o[0] for o in orders) == {c: 10 for c in lat.COMBOS}
    # Combos with the same effort share a cacheable prompt prefix, so each must
    # come first in its pair equally often.
    for a, b in (("low-vendor", "low-t0"), ("high-vendor", "high-t0")):
        assert sum(o.index(a) < o.index(b) for o in orders) == 30


def test_dry_run_prints_360_planned_runs(ids_dir, tmp_path, capsys):
    assert lat.main(_run_args(ids_dir, tmp_path / "out", "--dry-run")) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(set(lines)) == 360
    assert lines[0] == "q00 lme lme-0 low-vendor"
    assert sum(" locomo " in ln for ln in lines) == 180
    assert not (tmp_path / "out").exists()


def test_command_uses_flags_the_runners_define():
    shared = (REPO / "benchmarks/openai_reader.py").read_text()
    for ds in ("lme", "locomo"):
        cmd = lat.command(ds, "low-t0", Path("i"), Path("o"), gateway="http://g",
                          model="qwen4", taostask_ref="r")
        source = (REPO / cmd[1]).read_text() + shared
        flags = [x for x in cmd if x.startswith("--")]
        assert flags and all(f'"{f}"' in source for f in flags)
        assert cmd[cmd.index("--reasoning-effort") + 1] == "low"
        assert cmd[cmd.index("--gen-temp") + 1] == "0.0"


def test_run_warms_up_resumes_and_retries_failures(ids_dir, tmp_path, monkeypatch, capsys, cleared):
    calls, fail = [], {"high-t0"}

    def fake_run(cmd, **kw):
        target = Path(cmd[cmd.index("--out") + 1])
        calls.append(target)
        if target.parent.name != "warmup" and target.stem.split("_")[-1] in fail:
            return subprocess.CompletedProcess(cmd, 1)
        ds = "lme" if "longmemeval" in cmd[1] else "locomo"
        target.write_text(_doc(ds, 50.0))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(lat.subprocess, "run", fake_run)
    out = tmp_path / "out"
    argv = _run_args(ids_dir, out, "--limit", "2")
    assert lat.main(argv) == 1  # two failures, reported, the rest kept
    assert len(calls) == len(cleared) == 6 + 12
    assert "2 runs rejected" in capsys.readouterr().err
    assert {p.name.split("_")[1] for p in out.glob("q*.json")} == {"lme", "locomo"}

    calls.clear()
    fail.clear()
    assert lat.main(argv) == 0
    assert len(calls) == 6 + 2  # warm-up again, then only the failed runs
    calls.clear()
    assert lat.main(argv) == 0
    assert calls == []


def test_exit_zero_without_a_timed_reader_call_is_a_failure(ids_dir, tmp_path, monkeypatch):
    def fake_run(cmd, **kw):
        Path(cmd[cmd.index("--out") + 1]).write_text(
            json.dumps({"results": [{"product": {"answer_error": "timeout"}}]}))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(lat.subprocess, "run", fake_run)
    out = tmp_path / "out"
    assert lat.main(_run_args(ids_dir, out, "--limit", "1")) == 1
    assert not list(out.rglob("*.json"))


@pytest.mark.parametrize("cached, why", [(900, "900 prompt tokens"), (None, "did not report")])
def test_a_run_that_reused_the_prompt_cache_is_rejected(
        ids_dir, tmp_path, monkeypatch, capsys, cached, why):
    def fake_run(cmd, **kw):
        Path(cmd[cmd.index("--out") + 1]).write_text(_doc("lme", 5.0, cached_tokens=cached))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(lat.subprocess, "run", fake_run)
    out = tmp_path / "out"
    assert lat.main(_run_args(ids_dir, out, "--limit", "1")) == 1
    assert why in capsys.readouterr().out
    assert not list(out.glob("*.json"))


def test_unreachable_gateway_stops_the_warm_up(ids_dir, tmp_path, monkeypatch, capsys):
    def down(gateway, model):
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(lat, "clear_prompt", down)
    assert lat.main(_run_args(ids_dir, tmp_path / "out", "--limit", "1")) == 1
    assert "ConnectionRefusedError" in capsys.readouterr().err


def _fill(out: Path, skip: str | None = None):
    out.mkdir()
    for i in range(60):
        ds = "lme" if i < 30 else "locomo"
        for k, combo in enumerate(lat.COMBOS):
            path = lat.result_path(out, i, ds, combo)
            if path.name != skip:
                path.write_text(_doc(ds, 1000.0 * (6 - k) + i, queue_wait_ms=float(i)))


def test_summary_ranks_by_p50(tmp_path, capsys):
    _fill(tmp_path / "out")
    assert lat.main(["summary", "--out", str(tmp_path / "out")]) == 0
    header, first, *_ = [ln.split("\t") for ln in capsys.readouterr().out.splitlines()]
    row = dict(zip(header, first))
    assert row["combo"] == "xhigh-t0" and row["n"] == "60"
    assert float(row["p50_ms"]) == 1029.5
    assert float(row["mean_prompt_tokens"]) == 100
    assert float(row["max_queue_wait_ms"]) == 59


def test_summary_refuses_an_incomplete_set(tmp_path, capsys):
    _fill(tmp_path / "out", skip="q07_lme_low-t0.json")
    assert lat.main(["summary", "--out", str(tmp_path / "out")]) == 2
    assert "low-t0 59/60" in capsys.readouterr().err


def test_wall_ms_covers_the_whole_http_call():
    class Resp:
        headers: dict = {}

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "a"}}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3,
                              "prompt_tokens_details": {"cached_tokens": 2}}}

    class Client:
        async def post(self, url, **kw):
            await asyncio.sleep(0.2)
            return Resp()

    _, meta = asyncio.run(openai_reader.openai_chat(
        Client(), "http://x", model="m", messages=[], temperature=0.0))
    assert 195 <= meta["wall_ms"] < 1500
    assert (meta["prompt_tokens"], meta["cached_tokens"], meta["completion_tokens"]) == (7, 2, 3)
