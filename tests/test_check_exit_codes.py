"""Exit code tests for `taosmd reconcile --check` and `taosmd reindex --check`.

These tests prove the exit codes are correct before and after the fix.
They import helpers from ``.test_reindex_repair`` so they share the same
store-building primitives.
"""

# ruff: noqa: F811 - `install` is a fixture of test_reindex_repair

from __future__ import annotations

import base64
import shutil

from .test_embedder_fallback_guard import _state  # noqa: F401
from .test_reindex_repair import install, _build, run  # noqa: F401
from taosmd import cli
from taosmd import api as taosmd_api


def _add_unrelated_row(install, text="unrelated vector-only row"):
    """Insert a vector row with no archive id whose text matches no archived turn."""
    conn = install.vmem()._conn
    embedding = base64.b64encode(b"\x00" * 384).decode("ascii")
    conn.execute(
        "INSERT INTO vector_memory (text, embedding, metadata_json, created_at, valid_to) "
        "VALUES (?, ?, ?, ?, NULL)",
        (text, embedding, '{"agent": "a"}', 1000000.0),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Helper: run a CLI subcommand and return the exit code
# ---------------------------------------------------------------------------

def _run_cli(cmd):
    """Run ``cli.main(cmd)`` and return the exit code."""
    return cli.main(cmd)


# ---------------------------------------------------------------------------
# RED-FIRST: exit code of reconcile --check
# ---------------------------------------------------------------------------

def test_reconcile_check_missing_turn_gives_exit_1(install, monkeypatch, capsys):
    """one missing turn beside one unrelated vector-only row gives exit 1."""
    install.ingest("the first turn", timestamp=1000)
    install.ingest("the second turn", timestamp=2000)  # this one will be missing from vector
    conn = install.vmem()._conn
    rows = conn.execute("SELECT id FROM vector_memory ORDER BY id").fetchall()
    conn.execute("DELETE FROM vector_memory WHERE id = ?", (rows[1][0],))
    # An unrelated vector-only row keeps the totals balanced (2 archive turns,
    # 2 vector rows) so a totals-based check would wrongly report ok.
    _add_unrelated_row(install)
    conn.commit()
    install.open()

    out = run(taosmd_api.reconcile(repair=False, agent="a", data_dir=install.data))
    assert out["missing"] == 1

    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a", "--check",
    ])
    assert rc == 1, f"expected exit 1 for missing turn, got {rc}"


def test_reconcile_check_unclear_turn_gives_exit_0(install, monkeypatch, capsys):
    """only unclear turns give exit 0 for reconcile --check."""
    install.ingest("the first turn", timestamp=1000)
    # Hide the first turn's vector row
    conn = install.vmem()._conn
    rows = conn.execute("SELECT id FROM vector_memory ORDER BY id").fetchall()
    conn.execute("UPDATE vector_memory SET valid_to = 1 WHERE id = ?", (rows[0][0],))
    conn.commit()
    install.open()

    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a", "--check",
    ])
    # Unclear turns should give exit 0
    assert rc == 0, f"expected exit 0 for unclear-only turns, got {rc}"


def test_reconcile_check_missing_with_unclear_gives_exit_1(install, monkeypatch, capsys):
    """missing turn beside an unclear turn gives exit 1."""
    install.ingest("the first turn", timestamp=1000)
    install.ingest("the second turn", timestamp=2000)  # this one will be missing from vector
    conn = install.vmem()._conn
    rows = conn.execute("SELECT id FROM vector_memory ORDER BY id").fetchall()
    conn.execute("UPDATE vector_memory SET valid_to = 1 WHERE id = ?", (rows[0][0],))
    conn.execute("DELETE FROM vector_memory WHERE id = ?", (rows[1][0],))
    _add_unrelated_row(install)
    conn.commit()
    install.open()

    out = run(taosmd_api.reconcile(repair=False, agent="a", data_dir=install.data))
    assert out["missing"] == 1

    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a", "--check",
    ])
    assert rc == 1, f"expected exit 1 for missing+unclear, got {rc}"


def test_reconcile_check_healthy_gives_exit_0(install, monkeypatch):
    """healthy store of plain turns gives exit 0 for reconcile --check."""
    install.ingest("a turn", timestamp=1000)
    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a", "--check",
    ])
    assert rc == 0, f"expected exit 0 for healthy store, got {rc}"


def test_reconcile_check_other_length_exit_1(install, monkeypatch):
    """reconcile --check exits 1 when other_length > 0 (vectors of another embedder)."""
    install.ingest("a turn", timestamp=1000)
    vmem = install.open()
    real = vmem.reindex_needed

    def fake(agent):
        result = real(agent)
        result["other_length"] = 2
        return result

    monkeypatch.setattr(vmem, "reindex_needed", fake)

    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a", "--check",
    ])
    assert rc == 1, f"expected exit 1 for other_length > 0, got {rc}"


def test_reconcile_check_unfinished_exit_1(install, monkeypatch):
    """reconcile --check exits 1 when unfinished is true."""
    install.ingest("a turn", timestamp=1000)
    vmem = install.open()
    real = vmem.reindex_needed

    def fake(agent):
        result = real(agent)
        result["unfinished"] = True
        return result

    monkeypatch.setattr(vmem, "reindex_needed", fake)

    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a", "--check",
    ])
    assert rc == 1, f"expected exit 1 for unfinished, got {rc}"


# ---------------------------------------------------------------------------
# RED-FIRST: exit code of reindex --check
# ---------------------------------------------------------------------------

def test_reindex_check_mismatch_gives_exit_1(install, monkeypatch, capsys):
    """one missing turn beside one unrelated vector-only row gives MISMATCH exit 1."""
    install.ingest("the first turn", timestamp=1000)
    install.ingest("the second turn", timestamp=2000)  # this one will be missing
    conn = install.vmem()._conn
    rows = conn.execute("SELECT id FROM vector_memory ORDER BY id").fetchall()
    conn.execute("DELETE FROM vector_memory WHERE id = ?", (rows[1][0],))
    # An unrelated vector-only row keeps the totals balanced so a totals-based
    # check would wrongly report ok; per-turn matching reports missing.
    _add_unrelated_row(install)
    conn.commit()
    install.open()

    out = run(taosmd_api.reindex(check=True, agent="a", data_dir=install.data))
    assert out["missing"] == 1

    rc = _run_cli([
        "--data-dir", install.data, "reindex", "--agent", "a", "--check",
    ])
    assert rc == 1, f"expected exit 1 for mismatch, got {rc}"


def test_reindex_check_unclear_gives_exit_0(install, monkeypatch, capsys):
    """only unclear turns give exit 0 for reindex --check."""
    install.ingest("the first turn", timestamp=1000)
    # Hide the first turn's vector row
    conn = install.vmem()._conn
    rows = conn.execute("SELECT id FROM vector_memory ORDER BY id").fetchall()
    conn.execute("UPDATE vector_memory SET valid_to = 1 WHERE id = ?", (rows[0][0],))
    conn.commit()
    install.open()

    rc = _run_cli([
        "--data-dir", install.data, "reindex", "--agent", "a", "--check",
    ])
    # Unclear turns should give exit 0
    assert rc == 0, f"expected exit 0 for unclear-only, got {rc}"


def test_reindex_check_healthy_gives_exit_0(install, monkeypatch):
    """healthy store of plain turns gives exit 0 for reindex --check."""
    install.ingest("a turn", timestamp=1000)
    rc = _run_cli([
        "--data-dir", install.data, "reindex", "--agent", "a", "--check",
    ])
    assert rc == 0, f"expected exit 0 for healthy store, got {rc}"


def test_reindex_check_unrelated_row_of_agent_exits_0(
    install, monkeypatch, capsys,
):
    """An unrelated row of the same agent beside an unclear turn: missing 0, exit 0.

    The unrelated row records the agent, so it balances nothing; the single
    unclear turn leaves missing 0 and unclear_hidden 1, hence exit 0. On the
    base branch the totals-based check (3 vector rows + 1 unclear vs 3 archive
    turns) reports MISMATCH and exits 1.
    """
    _build(install, (None, "p", None), gone=[0], old=[1, 2], hide=[1])
    conn = install.vmem()._conn
    conn.execute(
        "INSERT INTO vector_memory (text, embedding, metadata_json, created_at) "
        "VALUES ('unrelated', '', '{\"agent\": \"a\"}', 1.0)",
    )
    conn.commit()
    install.open()

    out = run(taosmd_api.reindex(check=True, agent="a", data_dir=install.data))
    assert out["missing"] == 0
    assert out["unclear_hidden"] == 1

    rc = _run_cli([
        "--data-dir", install.data, "reindex", "--agent", "a", "--check",
    ])
    assert rc == 0, f"expected exit 0 for unclear-only with an unrelated row of the agent, got {rc}"


def test_reindex_check_missing_turn_beside_unclear_and_unrelated_exits_1(install, capsys):
    """A turn really missing, one unclear and one unrelated row: exit 1.

    The totals balance here (3 vector rows + 1 unclear = 4 archive turns), so a check
    of totals calls it UNCLEAR and exits 0.
    """
    install.ingest("quite other words", timestamp=5)
    conn = install.vmem()._conn
    conn.execute("DELETE FROM vector_memory WHERE text = 'quite other words'")
    conn.commit()
    install.open()
    _build(install, (None, "p", None), gone=[0], old=[1, 2], hide=[1])
    _add_unrelated_row(install)
    install.open()

    out = run(taosmd_api.reindex(check=True, agent="a", data_dir=install.data))
    assert (out["missing"], out["unclear_hidden"]) == (1, 1)
    rc = _run_cli(["--data-dir", install.data, "reindex", "--agent", "a", "--check"])
    printed = capsys.readouterr().out
    assert rc == 1
    assert "missing=1" in printed and "MISMATCH" in printed


def test_reindex_check_two_turns_same_words_one_row_gives_missing_1(
    install, monkeypatch, capsys,
):
    """two turns with the same words and one row give missing 1 for reindex --check."""
    install.ingest("shared text", project="p1", timestamp=1000)
    install.ingest("shared text", project="p1", timestamp=2000)
    # Remove one vector row
    conn = install.vmem()._conn
    rows = conn.execute("SELECT id FROM vector_memory ORDER BY id").fetchall()
    conn.execute("DELETE FROM vector_memory WHERE id = ?", (rows[1][0],))
    conn.commit()
    install.open()

    out = run(taosmd_api.reindex(check=True, agent="a", data_dir=install.data))
    assert out["missing"] == 1

    rc = _run_cli([
        "--data-dir", install.data, "reindex", "--agent", "a", "--check",
    ])
    # Should report missing=1 and exit 1 (MISMATCH)
    assert rc == 1, f"expected exit 1 for two-turns-one-row, got {rc}"


def test_reindex_check_same_words_two_projects_one_row_gives_missing_1(
    install, monkeypatch, capsys,
):
    """two turns with the same words in two projects and one visible row without
    archive id and project give missing 1 for reindex --check."""
    install.ingest("shared text", project="p1", timestamp=1000)
    install.ingest("shared text", project="p2", timestamp=2000)
    # Keep one visible row with no archive id and no project; remove the other.
    conn = install.vmem()._conn
    rows = conn.execute("SELECT id FROM vector_memory ORDER BY id").fetchall()
    conn.execute(
        "UPDATE vector_memory SET metadata_json = "
        "json_remove(metadata_json, '$.archive_span_id', '$.project') WHERE id = ?",
        (rows[0][0],),
    )
    conn.execute("DELETE FROM vector_memory WHERE id = ?", (rows[1][0],))
    conn.commit()
    install.open()

    out = run(taosmd_api.reindex(check=True, agent="a", data_dir=install.data))
    assert out["missing"] == 1

    rc = _run_cli([
        "--data-dir", install.data, "reindex", "--agent", "a", "--check",
    ])
    # Should report missing=1 and exit 1 (MISMATCH)
    assert rc == 1, f"expected exit 1 for same-words-two-projects, got {rc}"


# ---------------------------------------------------------------------------
# CROSS-CHECK: missing + unclear_hidden of reindex(check=True) equals
# reconcile(repair=False) sum
# ---------------------------------------------------------------------------

def test_cross_check_missing_unclear_sum(
    install, monkeypatch,
):
    """For stores made with _build, missing + unclear_hidden of
    reindex(check=True) equals the same sum of reconcile(repair=False).
    """
    # Build several stores with varying configurations (gone, old, hide,
    # noproject). Every index must be a valid turn position. The data dir is
    # reset between configurations so each store is built cleanly.
    configs = [
        (("p1", "p2"), {"gone": [0], "old": [1], "hide": [1], "noproject": []}),
        (("p1", "p2", None), {"gone": [0], "old": [1, 2], "hide": [1], "noproject": []}),
        (("p1", "p2"), {"gone": [], "old": [0, 1], "hide": [1], "noproject": [0]}),
        (("p1", "p2", None), {"gone": [2], "old": [0], "hide": [1], "noproject": [2]}),
        (("p1",), {"gone": [], "old": [0], "hide": [], "noproject": [0]}),
        (("p1", "p2"), {"gone": [1], "old": [0], "hide": [], "noproject": [1]}),
        (("p1", "p2", None), {"gone": [0, 2], "old": [1], "hide": [2], "noproject": []}),
        (("p1", "p2"), {"gone": [], "old": [], "hide": [0], "noproject": [1]}),
        (("p1", "p2", None), {"gone": [1], "old": [0, 2], "hide": [], "noproject": [0]}),
        (("p1", "p2"), {"gone": [], "old": [1], "hide": [0], "noproject": [0]}),
    ]
    first = True
    for projects, edits in configs:
        if not first:
            install.close()
            shutil.rmtree(install.data, ignore_errors=True)
            install.path.mkdir(parents=True, exist_ok=True)
        first = False
        _build(install, projects, **edits)
        reindex_out = run(taosmd_api.reindex(check=True, agent="a", data_dir=install.data))
        reconcile_out = run(taosmd_api.reconcile(repair=False, agent="a", data_dir=install.data))

        reindex_sum = reindex_out["missing"] + reindex_out["unclear_hidden"]
        reconcile_sum = reconcile_out["missing"] + reconcile_out["unclear_hidden"]

        assert reindex_sum == reconcile_sum, (
            f"reindex missing+unclear={reindex_sum} "
            f"but reconcile missing+unclear={reconcile_sum}"
            f" for projects={projects} edits={edits}"
        )


# ---------------------------------------------------------------------------
# Guard: --check of both commands changes no file of the data directory
# ---------------------------------------------------------------------------

def test_reindex_check_no_file_written(install, monkeypatch):
    """--check of reindex changes no file of the data directory."""
    # The install fixture has no model file; that is a default install and must stay healthy.
    install.ingest("a turn", timestamp=1000)
    initial_state = _state(install.path)
    rc = _run_cli([
        "--data-dir", install.data, "reindex", "--agent", "a", "--check",
    ])
    assert rc == 0, f"reindex --check should exit 0 for healthy store, got {rc}"
    assert _state(install.path) == initial_state, (
        "reindex --check modified the data directory"
    )


def test_reconcile_check_no_file_written(install, monkeypatch):
    """--check of reconcile changes no file of the data directory."""
    install.ingest("a turn", timestamp=1000)
    initial_state = _state(install.path)
    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a", "--check",
    ])
    assert rc == 0, f"reconcile --check should exit 0 for healthy store, got {rc}"
    assert _state(install.path) == initial_state, (
        "reconcile --check modified the data directory"
    )


# ---------------------------------------------------------------------------
# RED-FIRST: a repair that brings back fewer turns than missing exits 1
# ---------------------------------------------------------------------------

def test_reconcile_repair_10_of_12_exits_1(install, monkeypatch):
    """A repair that brings back fewer turns than missing exits 1 (two adds fail with -1)."""
    for n in range(12):
        install.ingest(f"turn {n}", timestamp=1000 + n)
    conn = install.vmem()._conn
    rows = conn.execute("SELECT id FROM vector_memory ORDER BY id").fetchall()
    for row in rows[-2:]:
        conn.execute("DELETE FROM vector_memory WHERE id = ?", (row[0],))
    conn.commit()
    install.open()

    missing_texts = {"turn 10", "turn 11"}
    from taosmd import vector_memory  # noqa: PLC0415
    real_add = vector_memory.VectorMemory.add

    async def add_fails(self, text, metadata=None, *, since=None, hides=None, archived_at=None):
        if text in missing_texts:
            return -1
        return await real_add(
            self, text, metadata=metadata, since=since, hides=hides,
            archived_at=archived_at,
        )

    monkeypatch.setattr(vector_memory.VectorMemory, "add", add_fails)

    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a",
    ])
    assert rc == 1, f"expected exit 1 for repair that comes back short, got {rc}"


# ---------------------------------------------------------------------------
# RED-FIRST: vectors off -> other_length is None, exit 1 with and without --check
# ---------------------------------------------------------------------------

def test_reconcile_check_vectors_off_exit_1(install, monkeypatch):
    """vectors off: other_length is None, exit 1 with --check."""
    install.ingest("a turn", timestamp=1000)
    install.open().vectors_disabled = True

    out = run(taosmd_api.reconcile(repair=False, agent="a", data_dir=install.data))
    assert out["vectors"] == "off"
    assert out["other_length"] is None

    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a", "--check",
    ])
    assert rc == 1, f"expected exit 1 with vectors off and --check, got {rc}"


def test_reconcile_vectors_off_exit_1_no_check(install, monkeypatch):
    """vectors off: exit 1 without --check too (healthy store, vectors off)."""
    install.ingest("a turn", timestamp=1000)
    install.open().vectors_disabled = True

    rc = _run_cli([
        "--data-dir", install.data, "reconcile", "--agent", "a",
    ])
    assert rc == 1, f"expected exit 1 with vectors off and no --check, got {rc}"
