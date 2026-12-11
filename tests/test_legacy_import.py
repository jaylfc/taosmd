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

import pytest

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


def test_dry_run_total_excludes_extra_databases(tmp_path, capsys):
    """The dry-run total counts stores on the copy list only. An extra database
    in the source (custom-extra.db) is not copied, so it is excluded from the
    total and listed separately."""
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    conn = sqlite3.connect(str(src / "custom-extra.db"))
    conn.execute("CREATE TABLE t(x)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()
    extra_size = (src / "custom-extra.db").stat().st_size

    rc = _run_import(src, dest, apply=False)

    assert rc == 0
    out = capsys.readouterr().out
    assert f"  total: {legacy_import._directory_size(src) - extra_size} bytes" in out
    assert "excluded (not copied): custom-extra.db" in out
    assert not (dest / "custom-extra.db").exists()


def test_dry_run_tolerates_store_outside_copy_list(tmp_path, capsys):
    """A store in src that is not in ALL_STORES (outside the copy list) and
    has a nonzero size: store_probe still reports it, the dry run prints the
    report with it listed as excluded, and returns 0 instead of raising the
    deleted total == total_bytes assert."""
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    (src / "scratch.db").write_bytes(b"\x00" * 1000)

    report = legacy_import.store_probe(src)
    assert "scratch.db" in report["stores"]
    assert report["stores"]["scratch.db"]["size"] == 1000
    assert report["total_bytes"] == legacy_import._directory_size(src) - 1000

    rc = _run_import(src, dest, apply=False)

    assert rc == 0
    out = capsys.readouterr().out
    assert "dry run" in out.lower()
    assert "excluded (not copied): scratch.db" in out
    assert f"  total: {report['total_bytes']} bytes" in out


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


def test_no_space_refused_leaves_no_empty_dest(tmp_path, monkeypatch, capsys):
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
    err = capsys.readouterr().err
    total = legacy_import._directory_size(src)
    assert err == (
        f"error: only 0 bytes free at {tmp_path.resolve()}; importing {src.resolve()} "
        f"needs at least {2 * total} bytes (2x source size {total})\n"
    )
    assert not dest.exists()
    assert not (tmp_path / "deep").exists()


def test_global_data_dir_is_used_for_import_legacy(tmp_path):
    """Global --data-dir is honoured for migrate --import-legacy (subparser
    uses argparse.SUPPRESS so it does not override the global value)."""
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    dest = tmp_path / "real-dest"
    rc = cli.main([
        "--data-dir", str(dest),
        "migrate", "--import-legacy", str(src), "--apply",
    ])
    assert rc == 0
    assert (dest / "agents.json").exists()
    assert (dest / "vector-memory.db").exists()
    # The source was not copied anywhere else (e.g. CWD/default data dir).
    assert not (tmp_path / "data").exists()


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


# ----------------------------------------------------------------------
# (1) rename-phase rollback: failure on second rename leaves DEST unchanged
# ----------------------------------------------------------------------


def test_rename_failure_rolls_back_earlier_renames(tmp_path, capsys):
    """If a rename fails after the first store was renamed into place, the
    earlier rename is undone so DEST is exactly as it was before the command."""
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    before_src = _snapshot(src)
    before_dest = _snapshot(dest)

    real_replace = legacy_import.os.replace
    calls = {"n": 0}

    def flaky_replace(src_path, dst_path):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("injected rename failure")
        return real_replace(src_path, dst_path)

    with mock.patch.object(legacy_import.os, "replace", side_effect=flaky_replace):
        rc = _run_import(src, dest, apply=True)

    assert rc == 1
    err = capsys.readouterr().err
    assert "rolled back earlier renames" in err
    assert "injected rename failure" in err
    # DEST is exactly as before the command: no finals, no temps.
    assert _snapshot(dest) == before_dest
    assert sorted(dest.iterdir()) == []
    # source untouched
    assert _snapshot(src) == before_src


# ----------------------------------------------------------------------
# (2) store probe reuses store_probe.probe_store for DB detection
# ----------------------------------------------------------------------


def test_store_probe_uses_store_probe_module(tmp_path):
    """legacy_import.store_probe delegates DB discovery to
    taosmd.store_probe.probe_store so the same detector is used."""
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)

    from taosmd import store_probe as sp

    seen = {}
    real = sp.probe_store

    def spy(data_dir):
        seen["data_dir"] = Path(data_dir)
        return real(data_dir)

    with mock.patch.object(sp, "probe_store", side_effect=spy):
        report = legacy_import.store_probe(src)

    assert seen["data_dir"] == src
    # The report still contains the DB stores the real probe recognises.
    assert "vector-memory.db" in report["stores"]
    assert "knowledge-graph.db" in report["stores"]
    assert report["stores"]["vector-memory.db"]["kind"] == "db"
    # The probe verdict is surfaced from the store_probe module.
    assert "probe_state" in report["stores"]["vector-memory.db"]


def test_store_probe_reports_unknown_db_via_store_probe(tmp_path):
    """A *.db file not in DB_FILES is reported by store_probe.probe_store;
    the old detector only looked at DB_STORES and would miss it."""
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    # extra db not in migrations.DB_FILES / DB_STORES
    conn = sqlite3.connect(str(src / "custom-extra.db"))
    conn.execute("CREATE TABLE t(x)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()

    report = legacy_import.store_probe(src)

    assert "custom-extra.db" in report["stores"]
    assert report["stores"]["custom-extra.db"]["kind"] == "db"


# ----------------------------------------------------------------------
# (4) --probe/--check combined with --import-legacy is refused (exit 2)
# ----------------------------------------------------------------------


def test_import_legacy_refuses_probe_flag(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)

    rc = cli.main([
        "migrate", "--import-legacy", str(src), "--data-dir", str(dest), "--probe",
    ])

    assert rc == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--probe" in err
    assert "cannot be combined with --import-legacy" in err


def test_import_legacy_refuses_check_flag(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)

    rc = cli.main([
        "migrate", "--import-legacy", str(src), "--data-dir", str(dest), "--check",
    ])

    assert rc == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--check" in err
    assert "cannot be combined with --import-legacy" in err


# ----------------------------------------------------------------------
# (5) partial-missing guidance: dry run lists present and missing
# ----------------------------------------------------------------------


def test_dry_run_lists_present_and_missing_stores(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    # Only a subset of stores exist.
    _make_db(
        src / "vector-memory.db",
        {"vector_memory": VECTOR_DDL},
        {"vector_memory": [(1, "turn one", b"\x01\x02")]},
    )
    (src / "agents.json").write_text('{"agents": []}')

    rc = _run_import(src, dest, apply=False)

    assert rc == 0
    out = capsys.readouterr().out
    assert "stores present:" in out
    assert "vector-memory.db" in out
    assert "agents.json" in out
    assert "stores missing" in out
    assert "knowledge-graph.db" in out
    assert "archive" in out
    assert "will not be imported" in out


# ----------------------------------------------------------------------
# (6) refusal mutants: exact exit code and message
# ----------------------------------------------------------------------


def test_source_equals_dest_refused_message(tmp_path, capsys):
    src = _fresh(tmp_path / "data")
    _make_legacy_source(src)
    rc = cli.main(["migrate", "--import-legacy", str(src), "--data-dir", str(src)])
    assert rc == 2
    err = capsys.readouterr().err
    assert err == (
        f"error: --import-legacy source {src.resolve()} is the same as the data "
        f"dir {src.resolve()}; refusing to copy a directory onto itself\n"
    )


def test_collision_refused_message(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    (dest / "knowledge-graph.db").write_bytes(b"pre-existing")
    rc = _run_import(src, dest, apply=True)
    assert rc == 2
    err = capsys.readouterr().err
    assert err == (
        f"error: {dest.resolve()} already holds knowledge-graph.db; "
        f"refusing to overwrite or merge\n"
    )


def test_non_empty_wal_refused_message(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    (src / "vector-memory.db-wal").write_bytes(b"\x01" * 100)
    rc = _run_import(src, dest, apply=True)
    assert rc == 2
    err = capsys.readouterr().err
    assert err == (
        "error: vector-memory.db has a non-empty -wal; stop the writer, or "
        "run `taosmd migrate --checkpoint` if that exists, then retry\n"
    )


def test_hot_journal_refused_message(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    (src / "vector-memory.db-journal").write_bytes(b"\x01" * 100)
    rc = _run_import(src, dest, apply=True)
    assert rc == 2
    err = capsys.readouterr().err
    assert err == (
        "error: vector-memory.db has a hot journal; stop the writer and let "
        "it checkpoint, or run `taosmd migrate --checkpoint` if that exists, then retry\n"
    )


def test_no_stores_found_refused_message(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    # empty src
    rc = _run_import(src, dest, apply=True)
    assert rc == 2
    err = capsys.readouterr().err
    assert err == (
        f"error: no legacy stores found in {src.resolve()}; nothing to import "
        f"(expected one of: {', '.join(legacy_import.ALL_STORES)})\n"
    )


def test_regular_file_dest_refused_exact_message(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    _make_legacy_source(src)
    dest = tmp_path / "dest"
    dest.write_text("not a directory")

    rc = _run_import(src, dest, apply=True)

    assert rc == 2
    err = capsys.readouterr().err
    assert err == (
        f"error: --data-dir {dest.resolve()} exists but is not a directory; "
        f"refusing to import\n"
    )


def test_verify_failure_removes_temps_and_leaves_source_message(tmp_path, capsys):
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)

    with mock.patch.object(legacy_import, "_verify_database", return_value=False):
        rc = _run_import(src, dest, apply=True)

    assert rc == 1
    err = capsys.readouterr().err
    assert err == (
        f"error: import aborted; removed temp copies from {dest.resolve()}; "
        f"source {src.resolve()} is unchanged\n"
    )


# ----------------------------------------------------------------------
# (i) temp cleanup reports paths it could not remove
# ----------------------------------------------------------------------


def test_remove_temps_reports_failed_on_unwritable_dest(tmp_path):
    """_remove_temps returns the paths it could not remove instead of
    swallowing the error: an injected removal failure keeps its temp copies."""
    dest = _fresh(tmp_path / "dest")
    temp = dest / ".vector-memory.db.taosmd-import-tmp-42"
    temp.write_bytes(b"temp copy")
    with mock.patch.object(os, "unlink", side_effect=OSError("permission denied")):
        failed = legacy_import._remove_temps([(temp, dest / "vector-memory.db")])
    assert failed == [temp]
    assert temp.exists()


def test_remove_temps_removes_all_on_writable_dest(tmp_path):
    dest = _fresh(tmp_path / "dest")
    temp = dest / ".vector-memory.db.taosmd-import-tmp-42"
    temp.write_bytes(b"temp copy")
    assert legacy_import._remove_temps([(temp, dest / "vector-memory.db")]) == []
    assert not temp.exists()


def test_abort_message_reports_kept_temps(tmp_path, capsys):
    """When cleanup fails, the abort message reports the kept temps instead of
    claiming they were removed."""
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    kept = dest / ".knowledge-graph.db.taosmd-import-tmp-9"
    with mock.patch.object(legacy_import, "_verify_database", return_value=False), \
         mock.patch.object(legacy_import, "_remove_temps", return_value=[kept]):
        rc = _run_import(src, dest, apply=True)

    assert rc == 1
    err = capsys.readouterr().err
    assert err == (
        f"error: import aborted; could not remove temp copies from "
        f"{dest.resolve()}: {kept}; source {src.resolve()} is unchanged\n"
    )


# ----------------------------------------------------------------------
# (1) rename-phase rollback: failure on second rename leaves DEST unchanged
# ----------------------------------------------------------------------


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_rename_failure_with_failed_rollback_reports_it(tmp_path, capsys):
    """If a rename fails after the first store was renamed and the rollback
    itself fails, the message says 'rollback also failed for ...'."""
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    before_src = _snapshot(src)

    real_replace = legacy_import.os.replace
    outcomes = iter([None, OSError("injected rename failure"), OSError("injected rollback failure")])

    def flaky_replace(src_path, dst_path):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return real_replace(src_path, dst_path)

    with mock.patch.object(legacy_import.os, "replace", side_effect=flaky_replace):
        rc = _run_import(src, dest, apply=True)

    assert rc == 1
    err = capsys.readouterr().err
    assert "rollback also failed for" in err
    assert "injected rollback failure" in err
    # the source is never touched
    assert _snapshot(src) == before_src


# ----------------------------------------------------------------------
# (j) temp cleanup: honest per-path reporting on a real unwritable DEST
# ----------------------------------------------------------------------


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_remove_temps_directory_temp_kept_on_unwritable_dest(tmp_path):
    """_remove_temps reports a directory temp it cannot remove: rmtree no
    longer uses ignore_errors, so a failed removal keeps and reports the
    directory path. Real unwritable DEST (chmod 0o500), no mocked os.unlink."""
    dest = _fresh(tmp_path / "dest")
    temp = dest / ".archive.taosmd-import-tmp-7"
    temp.mkdir()
    (temp / "turn-1.json").write_bytes(b"{}")
    os.chmod(dest, 0o500)
    try:
        failed = legacy_import._remove_temps([(temp, dest / "archive")])
    finally:
        os.chmod(dest, 0o755)
    assert failed == [temp]
    assert temp.exists()


def test_remove_temps_reports_kept_sidecar_not_temp(tmp_path):
    """The temp file is removed but its -shm sidecar (left behind as a
    directory) cannot be unlinked: report the sidecar path as kept, not the
    temp, and report only paths that actually remain. Real filesystem
    failure, no mocked os.unlink."""
    dest = _fresh(tmp_path / "dest")
    temp = dest / ".vector-memory.db.taosmd-import-tmp-42"
    temp.write_bytes(b"temp copy")
    sidecar = Path(str(temp) + "-shm")
    sidecar.mkdir()
    failed = legacy_import._remove_temps([(temp, dest / "vector-memory.db")])
    assert failed == [sidecar]
    assert not temp.exists()
    assert sidecar.is_dir()


def test_remove_temps_sidecars_still_cleaned_when_temp_unlink_fails(tmp_path):
    """The temp file's unlink fails but its -wal and -shm sidecars are still
    removed: both suffixes are processed and the temp itself is the only kept path."""
    dest = _fresh(tmp_path / "dest")
    temp = dest / ".vector-memory.db.taosmd-import-tmp-42"
    temp.write_bytes(b"temp copy")
    sidecar = Path(str(temp) + "-shm")
    sidecar.write_bytes(b"sidecar")
    wal_sidecar = Path(str(temp) + "-wal")
    wal_sidecar.write_bytes(b"wal")

    real_unlink = Path.unlink

    def unlink_raises_for_temp(self, *args, **kwargs):
        if self == temp:
            raise PermissionError("temp unlink failed")
        return real_unlink(self, *args, **kwargs)

    with mock.patch.object(Path, "unlink", unlink_raises_for_temp):
        failed = legacy_import._remove_temps([(temp, dest / "vector-memory.db")])

    assert failed == [temp]
    assert temp.exists()
    assert not sidecar.exists()
    assert not wal_sidecar.exists()


def test_remove_temps_temp_and_sidecar_both_unlink_fail(tmp_path):
    """The temp unlink fails and so does its -shm sidecar's: both paths are
    reported as kept, and only those two paths."""
    dest = _fresh(tmp_path / "dest")
    temp = dest / ".vector-memory.db.taosmd-import-tmp-42"
    temp.write_bytes(b"temp copy")
    sidecar = Path(str(temp) + "-shm")
    sidecar.write_bytes(b"sidecar")

    real_unlink = Path.unlink

    def unlink_raises_for_both(self, *args, **kwargs):
        if self in (temp, sidecar):
            raise OSError("permission denied")
        return real_unlink(self, *args, **kwargs)

    with mock.patch.object(Path, "unlink", unlink_raises_for_both):
        failed = legacy_import._remove_temps([(temp, dest / "vector-memory.db")])

    assert failed == [temp, sidecar]
    assert temp.exists()
    assert sidecar.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_rollback_message_lists_cleanup_failures_too(tmp_path, capsys):
    """When rollback fails, the failure message must also list the cleanup
    failures: today `elif failed:` makes the cleanup branch unreachable.
    The first rename succeeds, then DEST is made unwritable (chmod 0o500) so
    the second rename, its rollback, and the temp cleanup all fail for real."""
    src = _fresh(tmp_path / "src")
    dest = _fresh(tmp_path / "dest")
    _make_legacy_source(src)
    before_src = _snapshot(src)

    real_replace = legacy_import.os.replace
    state = {"done": False}

    def interposed(src_path, dst_path):
        result = real_replace(src_path, dst_path)
        if not state["done"]:
            state["done"] = True
            os.chmod(dest, 0o500)
        return result

    with mock.patch.object(legacy_import.os, "replace", side_effect=interposed):
        rc = _run_import(src, dest, apply=True)
    os.chmod(dest, 0o755)

    assert rc == 1
    err = capsys.readouterr().err
    assert "rollback also failed for" in err
    assert "could not remove temp copies from" in err
    # the first store in copy order was renamed before DEST became
    # unwritable, so its temp was renamed into place (no temp remains);
    # every later store still has its temp, all listed in the message
    present = [name for name in legacy_import.ALL_STORES if (src / name).exists()]
    renamed_final = dest / present[0]
    assert renamed_final.exists()
    assert not legacy_import._temp_name(dest, present[0]).exists()
    for name in present[1:]:
        temp_path = legacy_import._temp_name(dest, name)
        assert str(temp_path) in err, f"kept temp missing from message: {err!r}"
        assert temp_path.exists(), f"kept temp was removed: {temp_path}"
    assert _snapshot(src) == before_src
