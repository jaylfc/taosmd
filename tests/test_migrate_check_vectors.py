"""`taosmd migrate --check/--status` and the pending float32 conversion.

The conversion is not a schema step. `--check` must report an unconverted or
inconsistent vector store as pending using the same detection as `--probe`,
plain `taosmd migrate` must never make it look done, and `--check` must not
touch the store.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import struct
from pathlib import Path

import pytest

from taosmd import cli

LEGACY = "late_interaction=0;binary_quant=0;embedder=minilm-onnx"
F32 = "late_interaction=0;binary_quant=0;dense_format=f32;embedder=minilm-onnx"
J = "[0.1, 0.2, 0.3]"


def _b64(vec=(0.1, 0.2, 0.3)):
    return base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode()


def _store(d: Path, marker, rows, version=2):
    from taosmd.vector_memory import SCHEMA

    path = d / "vector-memory.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    if marker is not None:
        conn.execute("INSERT INTO store_meta (key, value) VALUES ('mode', ?)", (marker,))
    for i, emb in enumerate(rows):
        conn.execute(
            "INSERT INTO vector_memory (text, embedding, created_at) VALUES (?, ?, 1.0)",
            (f"t{i}", emb),
        )
    conn.execute(f"PRAGMA user_version={version}")
    conn.commit()
    conn.close()
    return path


def _digest(d: Path):
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.iterdir()) if p.is_file()
    }


def _check(d, *extra):
    return cli.main(["--data-dir", str(d), "migrate", "--check", *extra])


def _vec_row(capsys):
    out = capsys.readouterr().out
    return out, next(ln for ln in out.splitlines() if ln.lstrip().startswith("vector_memory"))


def test_plain_migrate_leaves_a_legacy_store_pending(tmp_path, capsys):
    """Running the migrate runner must not turn --check green on JSON rows."""
    _store(tmp_path, LEGACY, [J, J])
    assert _check(tmp_path) == 1
    assert cli.main(["--data-dir", str(tmp_path), "migrate"]) == 0
    capsys.readouterr()
    assert _check(tmp_path) == 1
    out = capsys.readouterr().out
    assert "PENDING" in out
    conn = sqlite3.connect(tmp_path / "vector-memory.db")
    assert conn.execute(
        "SELECT COUNT(*) FROM vector_memory WHERE embedding LIKE '[%'"
    ).fetchone()[0] == 2
    conn.close()


def test_check_points_at_the_convert_command(tmp_path, capsys):
    _store(tmp_path, LEGACY, [J])
    assert _check(tmp_path) == 1
    out = capsys.readouterr().out
    assert "--convert-vectors" in out


def test_convert_then_check_is_clean(tmp_path, capsys):
    _store(tmp_path, LEGACY, [J, "[0.4, 0.5, 0.6]"])
    assert _check(tmp_path) == 1
    capsys.readouterr()
    assert cli.main(["--data-dir", str(tmp_path), "migrate", "--convert-vectors"]) == 0
    capsys.readouterr()
    assert _check(tmp_path) == 0


@pytest.mark.parametrize(
    "marker,rows,pending",
    [
        (LEGACY, [J, J], True),                  # legacy JSON store
        (F32, [_b64(), _b64()], False),          # converted
        (F32, [_b64(), J], True),                # f32 marker, leftover JSON row
        (LEGACY, [J, _b64()], True),             # JSON marker, f32 row present
        (None, [], False),                       # fresh, no marker, no rows
        (None, [J], True),                       # JSON rows, no marker
        (None, [_b64()], True),                  # f32 rows, no marker
        (F32, [], False),                        # converted and empty
    ],
)
def test_check_agrees_with_the_probe(tmp_path, capsys, marker, rows, pending):
    _store(tmp_path, marker, rows)
    rc = _check(tmp_path, "--json")
    data = json.loads(capsys.readouterr().out)
    vec = next(r for r in data["databases"] if r["db"] == "vector_memory")
    assert (rc == 1) is pending
    assert bool(vec["conversion"]) is pending
    assert vec["current"] is (not pending)
    # Same detection as the probe, not a second detector.
    from taosmd import store_probe

    state = store_probe.probe_store(tmp_path)
    vstate = next(d for d in state.databases if d.db == "vector_memory").state
    assert (vstate.value in ("old", "unknown")) is pending


def test_check_fails_closed_when_the_vector_table_is_unreadable(tmp_path, capsys):
    path = tmp_path / "vector-memory.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO store_meta VALUES ('mode', ?)", (F32,))
    conn.execute("CREATE TABLE vector_memory (id INTEGER PRIMARY KEY, text TEXT)")
    conn.execute("PRAGMA user_version=2")
    conn.commit()
    conn.close()
    assert _check(tmp_path) == 1
    assert "PENDING" in capsys.readouterr().out


def test_check_and_status_never_modify_the_store(tmp_path, capsys):
    _store(tmp_path, LEGACY, [J, J])
    before = _digest(tmp_path)
    for flag in ("--check", "--status"):
        cli.main(["--data-dir", str(tmp_path), "migrate", flag])
    capsys.readouterr()
    assert _digest(tmp_path) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["vector-memory.db"]


def test_status_names_the_conversion_on_the_vector_row(tmp_path, capsys):
    _store(tmp_path, LEGACY, [J])
    assert cli.main(["--data-dir", str(tmp_path), "migrate", "--status"]) == 0
    _out, row = _vec_row(capsys)
    assert "PENDING" in row and "convert" in row
