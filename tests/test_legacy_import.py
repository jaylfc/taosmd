"""``taosmd migrate --import-legacy``: copy-then-verify of a legacy ./data tree.

Real SQLite files in tmp dirs. The source is never modified, moved, renamed,
or deleted: no write, no rename, no chmod.

Tests use ``_fresh()`` so they are idempotent across runs (pytest reuses the
per-test temporary directory between invocations).
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sqlite3
import stat
import types
from pathlib import Path
from unittest import mock

from taosmd import cli
import taosmd.legacy_import as legacy_import


VECTOR_DDL = "CREATE TABLE vector_memory(id INTEGER PRIMARY KEY, content TEXT, embedding BLOB)"
KG_DDL = {
    "entities": "CREATE TABLE entities(id INTEGER PRIMARY KEY, name TEXT)",
    "triples": "CREATE TABLE triples(id INTEGER PRIMARY KEY, subject TEXT, predicate TEXT, object TEXT)",
}


def _fresh(path: Path) -> Path:
    """Return an empty directory at ``path``, removing any prior contents."""
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir()
    return path


def _make_db(path: Path, tables: dict[str, str], rows: dict[str, list[tuple]]) -> None:
    conn = sqlite3.connect(str(path))
    try:
        for table, ddl in tables.items():
            conn.execute(ddl)
        for table, table_rows in rows.items():
            if not table_rows:
                continue
            placeholders = ", ".join("?" for _ in table_rows[0])
            conn.executemany(
                f"INSERT INTO {table} VALUES ({placeholders})", table_rows
            )
        conn.commit()
    finally:
        conn.close()


def _make_legacy_source(src: Path) -> None:
    """Build a 0.4-era ./data tree with real SQLite stores."""
    src.mkdir(exist_ok=True)
    _make_db(
        src / "vector-memory.db",
        {"vector_memory": VECTOR_DDL},
        {"vector_memory": [(1, "turn one", b"\x01\x02"), (2, "turn two", b"\x03")]},
    )
    _make_db(
        src / "knowledge-graph.db",
        KG_DDL,
        {
            "entities": [(1, "alice"), (2, "bob")],
            "triples": [(1, "alice", "knows", "bob")],
        },
    )
    (src / "agents.json").write_text('{"agents": []}')
    (src / "archive").mkdir()
    (src / "archive" / "turn-1.json").write_text('{"text": "hello"}')


def _snapshot(path: Path) -> dict:
    """Relative path -> (size, mtime_ns, is_dir) for the whole tree."""
    out: dict[str, tuple] = {}
    for entry in sorted(path.rglob("*")):
        st = entry.stat()
        out[str(entry.relative_to(path))] = (st.st_size, st.st_mtime_ns, entry.is_dir())
    return out


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row_count(path: Path, table: str) -> int:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
    finally:
        conn.close()


def _run_import(src: Path, dest: Path, apply: bool = False) -> int:
    argv = ["migrate", "--import-legacy", str(src), "--data-dir", str(dest)]
    if apply:
        argv.append("--apply")
    return cli.main(argv)


# ----------------------------------------------------------------------
# (a) dry run
# ----------------------------------------------------------------------


def test_dry_run_lists_files_and_changes_nothing(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    before_src = _snapshot(src)
    before_dest = _snapshot(dest)

    rc = _run_import(src, dest, apply=False)

    assert rc == 0
    out = capsys.readouterr().out
    assert "dry run" in out.lower()
    for store in ("vector-memory.db", "knowledge-graph.db", "archive", "agents.json"):
        assert store in out, f"missing {store} in dry-run listing: {out!r}"
    assert _snapshot(src) == before_src
    assert _snapshot(dest) == before_dest


# ----------------------------------------------------------------------
# (b) --apply copies and verifies
# ----------------------------------------------------------------------


def test_apply_copies_and_verifies(tmp_path):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    before_src = _snapshot(src)

    rc = _run_import(src, dest, apply=True)

    assert rc == 0
    # databases: per-table row counts match
    assert _row_count(dest / "vector-memory.db", "vector_memory") == 2
    assert _row_count(dest / "knowledge-graph.db", "entities") == 2
    assert _row_count(dest / "knowledge-graph.db", "triples") == 1
    # plain files: sha256 matches
    assert _sha256(src / "agents.json") == _sha256(dest / "agents.json")
    for entry in (src / "archive").rglob("*"):
        rel = entry.relative_to(src / "archive")
        assert _sha256(entry) == _sha256(dest / "archive" / rel)
    # source untouched, mtimes included
    assert _snapshot(src) == before_src


# ----------------------------------------------------------------------
# (c) collision
# ----------------------------------------------------------------------


def test_collision_refuses_and_leaves_trees_unchanged(tmp_path):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    (dest / "knowledge-graph.db").write_bytes(b"pre-existing")
    before_src = _snapshot(src)
    before_dest = _snapshot(dest)

    rc = _run_import(src, dest, apply=True)

    assert rc != 0
    assert _snapshot(src) == before_src
    assert _snapshot(dest) == before_dest
    assert (dest / "knowledge-graph.db").read_bytes() == b"pre-existing"


# ----------------------------------------------------------------------
# (d) verify failure
# ----------------------------------------------------------------------


def test_verify_failure_removes_temps_and_leaves_source(tmp_path):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    before_src = _snapshot(src)

    with mock.patch.object(legacy_import, "_verify_database", return_value=False):
        rc = _run_import(src, dest, apply=True)

    assert rc != 0
    leftovers = [p for p in dest.iterdir()]
    assert not leftovers, f"temp or copy left in dest: {leftovers}"
    assert _snapshot(src) == before_src


# ----------------------------------------------------------------------
# (e) SRC == DEST
# ----------------------------------------------------------------------


def test_source_equals_dest_refused(tmp_path):
    src = _fresh(tmp_path / "data")
    _make_legacy_source(src)
    rc = cli.main(["migrate", "--import-legacy", str(src), "--data-dir", str(src)])
    assert rc != 0


# ----------------------------------------------------------------------
# (f) non-empty -wal
# ----------------------------------------------------------------------


def test_non_empty_wal_refused(tmp_path):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    (src / "vector-memory.db-wal").write_bytes(b"\x01" * 100)
    before_src = _snapshot(src)

    rc = _run_import(src, dest, apply=True)

    assert rc != 0
    assert not list(dest.iterdir())
    assert _snapshot(src) == before_src


# ----------------------------------------------------------------------
# (g) the command the warning prints parses and runs (dry run)
# ----------------------------------------------------------------------


def test_warning_command_parses_and_runs_dry_run(tmp_path, capsys):
    """`taosmd migrate --import-legacy ./data` (from the gate D warning)
    parses and runs a dry run successfully. Replaces the message-only test."""
    src = _fresh(tmp_path / "data")
    _make_legacy_source(src)
    dest = _fresh(tmp_path / "dest")

    rc = cli.main(["migrate", "--import-legacy", str(src), "--data-dir", str(dest)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "dry run" in out.lower()
    for store in ("vector-memory.db", "knowledge-graph.db", "archive", "agents.json"):
        assert store in out, f"missing {store} in dry-run output: {out!r}"


# ----------------------------------------------------------------------
# (5) after import the legacy warning no longer fires for that SRC
# ----------------------------------------------------------------------


def test_import_silences_legacy_warning(monkeypatch, tmp_path, caplog):
    """After a successful import the gate D warning no longer fires for that SRC."""
    import taosmd.agents as agents_mod

    monkeypatch.setattr(cli, "_legacy_data_dir_warned", False)
    monkeypatch.setattr(agents_mod, "_legacy_registry_warned", False)

    monkeypatch.chdir(tmp_path)
    legacy = _fresh(tmp_path / "data")
    (legacy / "vector-memory.db").write_text("")
    real = _fresh(tmp_path / "real-data")
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(real))

    # DEST lacks the store -> warning fires
    with caplog.at_level(logging.WARNING, logger="taosmd.cli"):
        cli.main(["agent", "list"])
    assert any("import-legacy" in r.getMessage() for r in caplog.records)

    # complete the import into DEST
    monkeypatch.setattr(cli, "_legacy_data_dir_warned", False)
    rc = cli.main(["migrate", "--import-legacy", str(legacy), "--data-dir", str(real), "--apply"])
    assert rc == 0
    assert (real / "vector-memory.db").exists()

    # DEST now holds the store -> warning no longer fires
    monkeypatch.setattr(cli, "_legacy_data_dir_warned", False)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="taosmd.cli"):
        cli.main(["agent", "list"])
    assert not any("import-legacy" in r.getMessage() for r in caplog.records)


# ----------------------------------------------------------------------
# (a) WAL-mode source stays byte-identical, DEST gets no sidecars or temps
# ----------------------------------------------------------------------


def test_wal_source_stays_byte_identical_no_temps_in_dest(tmp_path):
    """A WAL-mode source with uncheckpointed writes (-wal and -shm present):
    the import is refused (non-empty -wal), the source stays byte-identical
    including its -wal/-shm files, and DEST holds no -wal/-shm/temp files."""
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    conn = sqlite3.connect(str(src / "vector-memory.db"))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE vector_memory(id INTEGER PRIMARY KEY, content TEXT, embedding BLOB)"
        )
        conn.executemany(
            "INSERT INTO vector_memory VALUES (?,?,?)",
            [(1, "turn one", b"\x01\x02"), (2, "turn two", b"\x03")],
        )
        conn.commit()
    finally:
        # Leave the connection open so -wal and -shm stay present with
        # uncheckpointed writes at import time.
        pass
    wal = src / "vector-memory.db-wal"
    shm = src / "vector-memory.db-shm"
    assert wal.exists() and wal.stat().st_size > 0
    assert shm.exists()
    before_src = _snapshot(src)

    rc = _run_import(src, dest, apply=True)

    try:
        assert rc == 2
        # source untouched, -wal/-shm present, mtimes included
        assert _snapshot(src) == before_src
        # dest holds no -wal, -shm or temp files
        leftovers = [p for p in dest.iterdir()]
        assert not leftovers, f"temp or copy left in dest: {leftovers}"
    finally:
        conn.close()


# ----------------------------------------------------------------------
# (c) Corrupted agents.json copy refused via real _verify_tree plain-file sha256
# ----------------------------------------------------------------------


def test_corrupted_agents_json_in_dest_refused(tmp_path, capsys):
    """DEST already holds a corrupted agents.json: the import refuses with
    rc 2 and the refusal message, and never touches either tree."""
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    (dest / "agents.json").write_bytes(b"{bad json")
    before_src = _snapshot(src)
    before_dest = _snapshot(dest)

    rc = _run_import(src, dest, apply=True)

    assert rc == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "already holds" in err
    assert "agents.json" in err
    assert "refusing to overwrite or merge" in err
    # Neither tree is touched: the corrupted file is never overwritten.
    assert _snapshot(src) == before_src
    assert _snapshot(dest) == before_dest
    assert (dest / "agents.json").read_bytes() == b"{bad json"


# ----------------------------------------------------------------------
# (X) Missing DEST is created on --apply; existing regular-file DEST exits 2
# ----------------------------------------------------------------------


def test_missing_dest_created_on_apply(tmp_path):
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    dest = tmp_path / "dest"
    assert not dest.exists()

    rc = _run_import(src, dest, apply=True)

    assert rc == 0
    assert dest.is_dir()
    assert (dest / "agents.json").exists()
    assert (dest / "vector-memory.db").exists()


def test_regular_file_dest_refused(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    dest = tmp_path / "dest"
    dest.write_text("not a directory")

    rc = _run_import(src, dest, apply=True)

    assert rc == 2
    err = capsys.readouterr().err
    assert "not a directory" in err
    assert dest.is_file()
    assert dest.read_text() == "not a directory"


# ----------------------------------------------------------------------
# NIT: dry run changes nothing, so a missing DEST stays missing
# ----------------------------------------------------------------------


def test_dry_run_leaves_missing_dest_missing(tmp_path):
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    dest = tmp_path / "dest"
    assert not dest.exists()

    rc = _run_import(src, dest, apply=False)

    assert rc == 0
    assert not dest.exists()


def test_fifo_dest_refused(tmp_path, capsys):
    """A FIFO DEST is refused with 'not a directory' and left untouched."""
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    dest = tmp_path / "dest"
    os.mkfifo(str(dest))

    rc = _run_import(src, dest, apply=True)

    assert rc == 2
    err = capsys.readouterr().err
    assert "not a directory" in err
    assert os.path.lexists(dest)
    assert stat.S_ISFIFO(os.stat(dest).st_mode)


def test_socket_dest_refused(tmp_path, capsys):
    """A socket DEST is refused with 'not a directory' and left untouched."""
    import socket

    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    dest = tmp_path / "dest"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(dest))
        rc = _run_import(src, dest, apply=True)
    finally:
        server.close()

    assert rc == 2
    err = capsys.readouterr().err
    assert "not a directory" in err
    assert stat.S_ISSOCK(os.stat(dest).st_mode)


def test_dangling_symlink_dest_refused(tmp_path, capsys):
    """A dangling symlink DEST is refused with 'not a directory' and left
    dangling: no empty directory is created in its place."""
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    dest = tmp_path / "dest"
    os.symlink("does-not-exist", str(dest))

    rc = _run_import(src, dest, apply=True)

    assert rc == 2
    err = capsys.readouterr().err
    assert "not a directory" in err
    assert os.path.lexists(dest)
    assert not os.path.exists(dest)


def test_no_space_refused_leaves_no_empty_dest(tmp_path, monkeypatch):
    """A --apply refusal for lack of space leaves no DEST behind: free space
    is checked against the nearest existing ancestor before DEST is created."""
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    dest = tmp_path / "deep" / "nested" / "dest"

    monkeypatch.setattr(
        legacy_import.shutil,
        "disk_usage",
        lambda path: types.SimpleNamespace(free=0),
    )

    rc = _run_import(src, dest, apply=True)

    assert rc == 2
    assert not dest.exists()
    assert not (tmp_path / "deep").exists()


# ----------------------------------------------------------------------
# NIT: _warn_if_legacy_data_dir must not fire during migrate --import-legacy
# ----------------------------------------------------------------------


def test_import_legacy_does_not_fire_legacy_warning(tmp_path, caplog, monkeypatch):
    """migrate --import-legacy is itself the migration, so the legacy ./data
    warning must not fire while it is running, and rc == 0 must mean the
    import really ran (DEST/agents.json exists and matches the source)."""
    monkeypatch.setattr(cli, "_legacy_data_dir_warned", False)
    monkeypatch.chdir(tmp_path)
    legacy = _fresh(tmp_path / "data")
    _make_legacy_source(legacy)
    real = _fresh(tmp_path / "real-data")
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(real))

    with caplog.at_level(logging.WARNING, logger="taosmd.cli"):
        rc = cli.main(["migrate", "--import-legacy", str(legacy), "--apply"])

    assert rc == 0
    # The import is observable: DEST/agents.json exists and is byte-identical
    # to the source. A stubbed import returning 0 and copying nothing fails
    # this assertion.
    assert (real / "agents.json").exists()
    assert _sha256(legacy / "agents.json") == _sha256(real / "agents.json")
    assert not any(
        "import-legacy" in r.getMessage() for r in caplog.records
    )
