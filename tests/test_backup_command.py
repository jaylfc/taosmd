"""taosmd backup: consistent copy of the data folder while the server runs."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import threading
import time
from pathlib import Path

import pytest

from taosmd import cli


def _run(argv: list[str]) -> int:
    return cli.main(argv)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _row_set(path: Path, table: str = "t", col: str = "v") -> set:
    from urllib.parse import quote
    uri = f"file:{quote(str(path), safe='/:')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        return {r[0] for r in conn.execute(f"SELECT {col} FROM {table}")}
    finally:
        conn.close()


def _user_version(path: Path) -> int:
    from urllib.parse import quote
    conn = sqlite3.connect(f"file:{quote(str(path), safe='/:')}?mode=ro", uri=True)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _quick_check(path: Path) -> str:
    from urllib.parse import quote
    conn = sqlite3.connect(f"file:{quote(str(path), safe='/:')}?mode=ro", uri=True)
    try:
        return conn.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        conn.close()


def _make_db(path: Path, rows: list[int], *, wal: bool = False, user_version: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        if user_version:
            conn.execute(f"PRAGMA user_version={user_version}")
        conn.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, v INTEGER)")
        for v in rows:
            conn.execute("INSERT INTO t(v) VALUES (?)", (v,))
        conn.commit()
    finally:
        conn.close()


def _backup_dirs(to_dir: Path) -> list[Path]:
    return sorted(p for p in to_dir.iterdir() if p.is_dir() and p.name.startswith("taosmd-backup-") and not p.name.endswith(".part"))


def _read_manifest(backup: Path) -> dict:
    return json.loads((backup / "taosmd-backup.json").read_text())


def test_wal_rows_in_copy(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    db = data / "vector-memory.db"
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, v INTEGER)")
    for v in range(100):
        conn.execute("INSERT INTO t(v) VALUES (?)", (v,))
    conn.commit()
    # rows only in WAL while writer stays open
    for v in range(100, 600):
        conn.execute("INSERT INTO t(v) VALUES (?)", (v,))
    conn.commit()
    try:
        to_dir = tmp_path / "backups"
        rc = _run(["--data-dir", str(data), "backup", "--to", str(to_dir)])
        assert rc == 0
        copies = _backup_dirs(to_dir)
        assert len(copies) == 1
        copied = copies[0] / "vector-memory.db"
        assert _row_set(copied, "t") == set(range(600))
        assert _quick_check(copied) == "ok"
    finally:
        conn.close()


def test_writer_commits_during_copy(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    db = data / "vector-memory.db"
    _make_db(db, list(range(200)), wal=True)

    started = threading.Event()
    stop = threading.Event()
    committed_before_start = []
    lock = threading.Lock()

    def writer():
        conn = sqlite3.connect(str(db))
        try:
            conn.execute("PRAGMA wal_autocheckpoint=0")
            for v in range(200, 400):
                conn.execute("INSERT INTO t(v) VALUES (?)", (v,))
                conn.commit()
                if v == 250:
                    with lock:
                        committed_before_start.extend(range(200, 251))
                    started.set()
                if stop.is_set():
                    break
                time.sleep(0.01)
        finally:
            conn.close()

    # slow down the backup after sqlite snapshot to let writer keep committing
    import taosmd.backup as backup_mod

    real_copy_sqlite = backup_mod._copy_sqlite

    def slow_copy(*args, **kwargs):
        started.wait(timeout=5)
        result = real_copy_sqlite(*args, **kwargs)
        time.sleep(0.2)
        return result

    t = threading.Thread(target=writer)
    t.start()
    started.wait(timeout=5)
    try:
        monkeypatch.setattr(backup_mod, "_copy_sqlite", slow_copy)
        to_dir = tmp_path / "backups"
        rc = _run(["--data-dir", str(data), "backup", "--to", str(to_dir)])
    finally:
        stop.set()
        t.join(timeout=5)

    assert rc == 0
    copied = _backup_dirs(to_dir)[0] / "vector-memory.db"
    rows = _row_set(copied, "t")
    with lock:
        must_have = set(range(200)) | set(committed_before_start)
    assert must_have <= rows
    assert _quick_check(copied) == "ok"


def test_source_unchanged_and_no_store_open(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    db = data / "vector-memory.db"
    _make_db(db, [1, 2, 3], wal=True, user_version=7)
    (data / "agents.json").write_text('{"agents": []}\n')
    (data / "archive").mkdir()
    (data / "archive" / "note.txt").write_text("hello\n")

    before = {}
    for p in data.rglob("*"):
        if p.is_file() and not p.name.endswith(("-wal", "-shm", "-journal")):
            before[str(p.relative_to(data))] = (p.read_bytes(), os.stat(p).st_mode)

    opened = []
    real_connect = sqlite3.connect

    def tracked_connect(target, *args, **kwargs):
        opened.append(str(target))
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", tracked_connect)

    # block store classes from being used
    import taosmd.vector_memory as vm
    import taosmd.knowledge_graph as kg
    if hasattr(vm, "VectorMemory"):
        monkeypatch.setattr(vm, "VectorMemory", None)
    if hasattr(kg, "KnowledgeGraph"):
        monkeypatch.setattr(kg, "KnowledgeGraph", None)
    if hasattr(kg, "TemporalKnowledgeGraph"):
        monkeypatch.setattr(kg, "TemporalKnowledgeGraph", None)

    to_dir = tmp_path / "backups"
    rc = _run(["--data-dir", str(data), "backup", "--to", str(to_dir)])
    assert rc == 0

    after = {}
    for p in data.rglob("*"):
        if p.is_file() and not p.name.endswith(("-wal", "-shm", "-journal")):
            after[str(p.relative_to(data))] = (p.read_bytes(), os.stat(p).st_mode)
    assert before == after
    assert _user_version(db) == 7
    copied_db = _backup_dirs(to_dir)[0] / "vector-memory.db"
    assert _user_version(copied_db) == 7

    # any sqlite connect to a source-db path must be a read-only file: URI
    data_resolved = str(data.resolve())
    source_opens = []
    for target in opened:
        raw = str(target).replace("file:", "").split("?")[0]
        try:
            resolved = os.path.realpath(raw)
        except OSError:
            resolved = raw
        if resolved.startswith(data_resolved + os.sep) or resolved == data_resolved:
            source_opens.append(str(target))
    assert source_opens, "backup must open the source database"
    for target in source_opens:
        assert str(target).startswith("file:"), target
        assert "mode=ro" in str(target), target



def test_sqlite_first_then_other_and_order_recorded(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _make_db(data / "z.db", [1], wal=True)
    (data / "archive").mkdir()
    (data / "archive" / "a.txt").write_text("a")

    import taosmd.backup as backup_mod
    order = []
    real_sqlite = backup_mod._copy_sqlite
    real_other = backup_mod._copy_regular

    def rec_sqlite(*a, **k):
        order.append(("db", Path(a[0]).name))
        return real_sqlite(*a, **k)

    def rec_other(*a, **k):
        order.append(("other", Path(a[0]).name))
        return real_other(*a, **k)

    orig_sqlite, orig_other = backup_mod._copy_sqlite, backup_mod._copy_regular
    backup_mod._copy_sqlite = rec_sqlite
    backup_mod._copy_regular = rec_other
    try:
        rc = _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")])
    finally:
        backup_mod._copy_sqlite = orig_sqlite
        backup_mod._copy_regular = orig_other
    assert rc == 0
    kinds = [k for k, _ in order]
    assert kinds == ["db", "other"]


def test_jsonl_replaced_by_gz_and_grows_and_agents_replaced(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "archive" / "2026" / "12").mkdir(parents=True)
    _make_db(data / "kg.db", [1])
    day = data / "archive" / "2026" / "12" / "31.jsonl"
    day.write_text('{"a":1}\n')
    agents = data / "agents.json"
    agents.write_text('{"v":1}')

    import taosmd.backup as backup_mod
    real_other = backup_mod._copy_regular
    seen = {"did": False}

    def tricky_copy(src, dst):
        if src.name == "31.jsonl" and not seen["did"]:
            seen["did"] = True
            # simulate: jsonl grows then gets compressed (jsonl removed, gz appears)
            src.write_text('{"a":1}\n{"a":2}\n')
            # compress and remove original atomically-ish
            import gzip
            gz = src.with_suffix(".jsonl.gz")
            with gzip.open(gz, "wt") as f:
                f.write(src.read_text())
            src.unlink()
            # also replace agents.json during copy
            agents.write_text('{"v":2}')
            # this specific file vanished; copy_regular should surface error -> handled by runner
            return real_other(src, dst)
        return real_other(src, dst)

    monkeypatch.setattr(backup_mod, "_copy_regular", tricky_copy)
    to_dir = tmp_path / "bk"
    rc = _run(["--data-dir", str(data), "backup", "--to", str(to_dir)])
    assert rc == 0
    bk = _backup_dirs(to_dir)[0]
    # gz must be present
    gz = bk / "archive" / "2026" / "12" / "31.jsonl.gz"
    assert gz.exists()
    import gzip
    content = gzip.open(gz, "rt").read()
    assert '{"a":1}' in content
    # agents.json copied (value may be v1 or v2 depending on timing, but must exist and be valid)
    copied_agents = json.loads((bk / "agents.json").read_text())
    assert "v" in copied_agents


def _change_after_read(monkeypatch, name, change, times=1):
    """Run *change* right after the file *name* was read, before the copy is judged."""
    import taosmd.backup as backup_mod
    real, left = backup_mod._copy_bytes, [times]

    def copy_then_change(src, dst):
        result = real(src, dst)
        if src.name == name and left[0]:
            left[0] -= 1
            change(src)
        return result

    monkeypatch.setattr(backup_mod, "_copy_bytes", copy_then_change)


def test_jsonl_that_grows_is_copied_up_to_what_was_read(tmp_path, monkeypatch):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    log = data / "events.jsonl"
    log.write_text("line1\n")
    _change_after_read(monkeypatch, "events.jsonl", lambda p: p.write_text("line1\nline2\n"))
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    assert (_backup_dirs(tmp_path / "bk")[0] / "events.jsonl").read_text() == "line1\n"


def test_replaced_file_is_read_again_and_given_up_after_three(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    agents = data / "agents.json"
    agents.write_text('{"v":1}')

    def replace(p):
        new = p.with_name("new")
        new.write_text(json.dumps({"v": json.loads(p.read_text())["v"] + 1}))
        os.replace(new, p)

    with monkeypatch.context() as m:
        _change_after_read(m, "agents.json", replace)
        assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    assert json.loads((_backup_dirs(tmp_path / "bk")[0] / "agents.json").read_text()) == {"v": 2}
    _change_after_read(monkeypatch, "agents.json", replace, times=99)
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk2")]) == 1
    assert "agents.json" in capsys.readouterr().err
    assert list((tmp_path / "bk2").iterdir()) == []


def test_file_that_vanishes_while_listing_is_no_failure(tmp_path, monkeypatch):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    gone = data / "agents.json.tmp"
    gone.write_text("x")
    real = Path.lstat

    def lstat(self):
        if self.name == gone.name and os.path.exists(gone):
            os.unlink(gone)
        return real(self)

    monkeypatch.setattr(Path, "lstat", lstat)
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    assert _row_set(_backup_dirs(tmp_path / "bk")[0] / "kg.db") == {1}


def test_day_file_made_while_the_index_is_copied_is_in_the_copy(tmp_path, monkeypatch):
    import taosmd.backup as backup_mod
    data = tmp_path / "data"
    _make_db(data / "archive-index.db", [1])
    day = data / "archive" / "2027" / "01" / "01.jsonl"
    real = backup_mod._copy_sqlite

    def midnight(src, dst):
        day.parent.mkdir(parents=True, exist_ok=True)
        day.write_text("first line of the new day\n")
        return real(src, dst)

    monkeypatch.setattr(backup_mod, "_copy_sqlite", midnight)
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    assert (_backup_dirs(tmp_path / "bk")[0] / "archive/2027/01/01.jsonl").read_text() == "first line of the new day\n"


def test_index_that_appears_during_the_copy_finds_its_day_file(tmp_path, monkeypatch):
    import taosmd.backup as backup_mod
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    index, day = data / "archive-index.db", data / "archive" / "01.jsonl"
    real = backup_mod._copy_sqlite

    def appear(src, dst):
        if src.name == "kg.db":
            _make_db(index, [1])
        else:
            day.parent.mkdir(exist_ok=True)
            day.write_text("line\n")
        return real(src, dst)

    monkeypatch.setattr(backup_mod, "_copy_sqlite", appear)
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    copy = _backup_dirs(tmp_path / "bk")[0]
    assert _row_set(copy / "archive-index.db") == {1}
    assert (copy / "archive" / "01.jsonl").read_text() == "line\n"


def test_temporary_file_that_gets_its_name_during_the_copy(tmp_path, monkeypatch):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    (data / "a.json").write_text("{}")
    (data / "new-x7f3").write_text('{"v":2}')
    _change_after_read(monkeypatch, "a.json", lambda p: os.rename(data / "new-x7f3", data / "registry.json"))
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    copy = _backup_dirs(tmp_path / "bk")[0]
    assert (copy / "registry.json").read_text() == '{"v":2}'
    assert not (copy / "new-x7f3").exists()


def test_files_that_appear_while_files_are_copied_are_in_the_copy(tmp_path, monkeypatch):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    (data / "a.json").write_text("{}")
    (data / "agents.json.tmp").write_text('{"agents":[]}')

    def appear(path):
        os.rename(data / "agents.json.tmp", data / "agents.json")
        _make_db(data / "new" / "late.db", [5])

    _change_after_read(monkeypatch, "a.json", appear)
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    copy = _backup_dirs(tmp_path / "bk")[0]
    assert (copy / "agents.json").read_text() == '{"agents":[]}'
    assert _row_set(copy / "new" / "late.db") == {5}


def test_folder_without_files_that_appears_at_the_end(tmp_path, monkeypatch):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    (data / "a.json").write_text("{}")

    def appear(path):
        (data / "late" / "empty").mkdir(parents=True)
        (data / "late" / "link").symlink_to("../a.json")

    _change_after_read(monkeypatch, "a.json", appear)
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    copy = _backup_dirs(tmp_path / "bk")[0]
    assert (copy / "late" / "empty").is_dir()
    assert (copy / "late" / "link").read_text() == "{}"


def test_unfinished_write_is_left_out(tmp_path):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    (data / "agents.json").write_text("{}")
    (data / "agents.json.tmp").write_text("{")
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    assert sorted(p.name for p in _backup_dirs(tmp_path / "bk")[0].iterdir()) == [
        "agents.json", "kg.db", "taosmd-backup.json"]


def test_day_file_that_is_gone_without_a_packed_one_is_a_failure(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    (data / "a.json").write_text("{}")
    (data / "z.jsonl").write_text("line\n")
    _change_after_read(monkeypatch, "a.json", lambda p: os.unlink(data / "z.jsonl"))
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 1
    assert "z.jsonl" in capsys.readouterr().err
    assert list((tmp_path / "bk").iterdir()) == []


def test_second_backup_into_the_same_folder_waits_for_no_one(tmp_path, monkeypatch, capsys):
    import taosmd.backup as backup_mod
    data, to = tmp_path / "data", tmp_path / "bk"
    _make_db(data / "kg.db", [1])
    argv = ["--data-dir", str(data), "backup", "--to", str(to), "--keep", "1"]
    real, codes = backup_mod._copy_sqlite, []

    def second(src, dst):
        if not codes:
            codes.append(None)
            codes[0] = _run(argv)
        return real(src, dst)

    monkeypatch.setattr(backup_mod, "_copy_sqlite", second)
    assert _run(argv) == 0
    assert codes == [1]
    assert "running" in capsys.readouterr().err
    assert len(list(to.iterdir())) == 1


def test_read_only_folder_can_be_copied_and_removed_again(tmp_path, monkeypatch):
    if os.geteuid() == 0:
        pytest.skip("rights do not stop root")
    import taosmd.backup as backup_mod
    data, to = tmp_path / "data", tmp_path / "bk"
    _make_db(data / "kg.db", [1])
    closed = data / "closed" / "inner"
    closed.mkdir(parents=True)
    (closed / "a.txt").write_text("a")
    closed.chmod(0o555)
    closed.parent.chmod(0o555)
    stamps = iter(["20260101T000001Z", "20260101T000002Z", "20260101T000003Z"])
    monkeypatch.setattr(backup_mod, "_utc_stamp", lambda: next(stamps))
    argv = ["--data-dir", str(data), "backup", "--to", str(to), "--keep", "1"]
    try:
        assert _run(argv) == 0
        assert _run(argv) == 0
        assert [p.name for p in to.iterdir()] == ["taosmd-backup-20260101T000002Z"]
        assert stat.S_IMODE((to / "taosmd-backup-20260101T000002Z" / "closed").stat().st_mode) == 0o555

        def no_rename(self, target):
            raise OSError("no")

        with monkeypatch.context() as m:
            m.setattr(Path, "rename", no_rename)
            assert _run(argv) == 1
        assert [p.name for p in to.iterdir()] == ["taosmd-backup-20260101T000002Z"]
        assert stat.S_IMODE(closed.stat().st_mode) == 0o555
    finally:
        for folder in [data / "closed", closed, *to.rglob("closed"), *to.rglob("closed/inner")]:
            folder.chmod(0o755)


def test_folder_that_was_there_keeps_its_rights_and_subfolders_too(tmp_path):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    (data / "private").mkdir(mode=0o700)
    (data / "private" / "a.txt").write_text("a")
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    assert _run(["--data-dir", str(data), "backup", "--to", str(shared)]) == 0
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755
    assert stat.S_IMODE((_backup_dirs(shared)[0] / "private").stat().st_mode) == 0o700


def test_new_copy_stays_when_the_clock_went_back(tmp_path, monkeypatch, capsys):
    import taosmd.backup as backup_mod
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    stamps = iter(["20260105T000000Z", "20260106T000000Z", "20200101T000000Z"])
    monkeypatch.setattr(backup_mod, "_utc_stamp", lambda: next(stamps))
    for _ in range(3):
        assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    assert Path(capsys.readouterr().out.splitlines()[-1]).is_dir()
    assert [p.name[14:] for p in _backup_dirs(tmp_path / "bk")] == ["20200101T000000Z", "20260106T000000Z"]


def test_copy_holds_no_leftovers_of_the_check(tmp_path):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1], wal=True)
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    assert sorted(p.name for p in _backup_dirs(tmp_path / "bk")[0].iterdir()) == ["kg.db", "taosmd-backup.json"]


def test_large_files_are_not_read_into_memory(tmp_path):
    import tracemalloc
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    conn = sqlite3.connect(data / "kg.db")
    conn.execute("CREATE TABLE big(b BLOB)")
    conn.execute("INSERT INTO big VALUES (zeroblob(30000000))")
    conn.commit()
    conn.close()
    (data / "big.bin").write_bytes(b"x" * 30_000_000)
    tracemalloc.start()
    try:
        assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
        assert tracemalloc.get_traced_memory()[1] < 10_000_000
    finally:
        tracemalloc.stop()


def test_link_is_named_because_its_target_is_not_in_the_copy(tmp_path, capsys):
    data = tmp_path / "data"
    _make_db(data / "kg.db", [1])
    _make_db(tmp_path / "elsewhere.db", [2])
    (data / "linked.db").symlink_to(tmp_path / "elsewhere.db")
    assert _run(["--data-dir", str(data), "backup", "--to", str(tmp_path / "bk")]) == 0
    assert (_backup_dirs(tmp_path / "bk")[0] / "linked.db").is_symlink()
    assert "linked.db" in capsys.readouterr().err


def test_weird_dir_name_space_hash_question_percent(tmp_path):
    data = tmp_path / "data dir#q?percent%"
    data.mkdir()
    _make_db(data / "kg.db", [42])
    (data / "a file #1?.txt").write_text("ok")
    to_dir = tmp_path / "back ups#?%"
    rc = _run(["--data-dir", str(data), "backup", "--to", str(to_dir)])
    assert rc == 0
    bk = _backup_dirs(to_dir)[0]
    assert _row_set(bk / "kg.db", "t") == {42}
    assert (bk / "a file #1?.txt").read_text() == "ok"


def test_exit3_dir_in_data_dir_and_reverse_and_links(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _make_db(data / "kg.db", [1])

    # DIR inside data dir
    inside = data / "bk"
    rc = _run(["--data-dir", str(data), "backup", "--to", str(inside)])
    assert rc == 3
    assert not inside.exists()

    # data dir inside DIR
    outside = tmp_path / "outside"
    outside.mkdir()
    nested = outside / "data"
    nested.mkdir()
    _make_db(nested / "kg.db", [1])
    rc = _run(["--data-dir", str(nested), "backup", "--to", str(outside)])
    assert rc == 3
    assert not _backup_dirs(outside)

    # through symlink: DIR is symlink into data
    data2 = tmp_path / "data2"
    data2.mkdir()
    _make_db(data2 / "kg.db", [1])
    real_target = data2 / "realbk"
    real_target.mkdir()
    link = tmp_path / "linkbk"
    link.symlink_to(real_target)
    rc = _run(["--data-dir", str(data2), "backup", "--to", str(link)])
    assert rc == 3
    assert not _backup_dirs(real_target)

    # reverse through link: data dir is symlink inside DIR
    data3real = tmp_path / "data3real"
    data3real.mkdir()
    _make_db(data3real / "kg.db", [1])
    container = tmp_path / "container"
    container.mkdir()
    link2 = container / "dlink"
    link2.symlink_to(data3real)
    rc = _run(["--data-dir", str(link2), "backup", "--to", str(container)])
    assert rc == 3
    assert not _backup_dirs(container)


def test_exit3_missing_no_db_negative_keep(tmp_path):
    missing = tmp_path / "missing"
    to_dir = tmp_path / "bk"
    to_dir.mkdir()
    rc = _run(["--data-dir", str(missing), "backup", "--to", str(to_dir)])
    assert rc == 3
    assert not _backup_dirs(to_dir)

    nodb = tmp_path / "nodb"
    nodb.mkdir()
    (nodb / "note.txt").write_text("hi")
    rc = _run(["--data-dir", str(nodb), "backup", "--to", str(to_dir)])
    assert rc == 3
    assert not _backup_dirs(to_dir)

    data = tmp_path / "data"
    data.mkdir()
    _make_db(data / "kg.db", [1])
    rc = _run(["--data-dir", str(data), "backup", "--to", str(to_dir), "--keep", "-1"])
    assert rc == 3
    assert not _backup_dirs(to_dir)


def test_exit4_disk_space(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    _make_db(data / "kg.db", list(range(100)))
    to_dir = tmp_path / "bk"

    import taosmd.backup as backup_mod

    class Usage:
        total = 10_000_000
        used = 0
        free = 10

    monkeypatch.setattr(backup_mod.shutil, "disk_usage", lambda p: Usage())
    rc = _run(["--data-dir", str(data), "backup", "--to", str(to_dir)])
    assert rc == 4
    assert not to_dir.exists() or not _backup_dirs(to_dir)


def test_broken_db_and_unreadable_file_no_part_no_new_folder(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    # broken db
    (data / "bad.db").write_bytes(b"not a sqlite db but has header? nope")
    # actually needs sqlite header to be detected as db
    (data / "bad2.db").write_bytes(b"SQLite format 3\x00" + b"garbage" * 100)
    to_dir = tmp_path / "bk"
    to_dir.mkdir()
    # place an older valid copy
    old = to_dir / "taosmd-backup-20200101T000000Z"
    old.mkdir()
    (old / "taosmd-backup.json").write_text(json.dumps({
        "format": 1, "taosmd_version": "0", "created_at_utc": "20200101T000000Z",
        "data_dir": str(data.resolve()), "files": 0, "databases": 0, "bytes": 0,
    }))

    rc = _run(["--data-dir", str(data), "backup", "--to", str(to_dir)])
    assert rc == 1
    assert old.exists()
    # no new final folder, no part
    names = [p.name for p in to_dir.iterdir()]
    assert names == ["taosmd-backup-20200101T000000Z"]

    # unreadable regular file
    data2 = tmp_path / "data2"
    data2.mkdir()
    _make_db(data2 / "kg.db", [1])
    secret = data2 / "secret.txt"
    secret.write_text("x")
    to_dir2 = tmp_path / "bk2"
    to_dir2.mkdir()
    old2 = to_dir2 / "taosmd-backup-20200101T000000Z"
    old2.mkdir()
    (old2 / "taosmd-backup.json").write_text(json.dumps({
        "format": 1, "taosmd_version": "0", "created_at_utc": "20200101T000000Z",
        "data_dir": str(data2.resolve()), "files": 0, "databases": 0, "bytes": 0,
    }))
    if os.geteuid() == 0:
        pytest.skip("unreadable-file case skipped when run as root")
    secret.chmod(0)
    try:
        rc = _run(["--data-dir", str(data2), "backup", "--to", str(to_dir2)])
    finally:
        secret.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert rc == 1
    assert old2.exists()
    names2 = [p.name for p in to_dir2.iterdir()]
    assert names2 == ["taosmd-backup-20200101T000000Z"]


def test_keep_removes_only_oldest_and_keep0_keeps_all(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    _make_db(data / "kg.db", [1])
    to_dir = tmp_path / "bk"

    import taosmd.backup as backup_mod
    counter = {"n": 0}

    def fake_ts():
        counter["n"] += 1
        return f"20260101T00000{counter['n']}Z"

    monkeypatch.setattr(backup_mod, "_utc_stamp", fake_ts)
    assert _run(["--data-dir", str(data), "backup", "--to", str(to_dir), "--keep", "2"]) == 0
    assert _run(["--data-dir", str(data), "backup", "--to", str(to_dir), "--keep", "2"]) == 0
    assert _run(["--data-dir", str(data), "backup", "--to", str(to_dir), "--keep", "2"]) == 0
    names = [p.name for p in _backup_dirs(to_dir)]
    assert names == ["taosmd-backup-20260101T000002Z", "taosmd-backup-20260101T000003Z"]

    # keep 0 keeps all
    counter["n"] = 10
    to2 = tmp_path / "bk2"
    assert _run(["--data-dir", str(data), "backup", "--to", str(to2), "--keep", "0"]) == 0
    assert _run(["--data-dir", str(data), "backup", "--to", str(to2), "--keep", "0"]) == 0
    assert len(_backup_dirs(to2)) == 2


def test_keep_skips_unsafe_entries(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    _make_db(data / "kg.db", [1])
    to_dir = tmp_path / "bk"
    to_dir.mkdir()

    # items that must never be removed
    (to_dir / "taosmd-backup-20200101T000000Z.nopart").mkdir()  # not matching .part but weird name - not exact pattern
    nojson = to_dir / "taosmd-backup-20200101T000001Z"
    nojson.mkdir()  # no json
    other = to_dir / "taosmd-backup-20200101T000002Z"
    other.mkdir()
    (other / "taosmd-backup.json").write_text(json.dumps({
        "format": 1, "taosmd_version": "0", "created_at_utc": "x",
        "data_dir": str((tmp_path / "other").resolve()), "files": 0, "databases": 0, "bytes": 0,
    }))
    lookalike = to_dir / "taosmd-backup-20200101T000003Z-extra"
    lookalike.mkdir()
    (lookalike / "taosmd-backup.json").write_text("{}")
    link_target = tmp_path / "linktarget"
    link_target.mkdir()
    (to_dir / "taosmd-backup-20200101T000004Z").symlink_to(link_target, target_is_directory=True)
    part = to_dir / "taosmd-backup-20200101T000005Z.part"
    part.mkdir()

    # add two real backups
    import taosmd.backup as backup_mod
    counter = {"n": 20}
    def fake_ts():
        counter["n"] += 1
        return f"20260101T0000{counter['n']}Z"
    monkeypatch.setattr(backup_mod, "_utc_stamp", fake_ts)
    assert _run(["--data-dir", str(data), "backup", "--to", str(to_dir), "--keep", "1"]) == 0
    assert _run(["--data-dir", str(data), "backup", "--to", str(to_dir), "--keep", "1"]) == 0

    # only the real oldest was removed (21 removed, 22 kept) and all unsafe remain
    names = {p.name for p in to_dir.iterdir()}
    assert "taosmd-backup-20200101T000000Z.nopart" in names  # not a match; left alone anyway
    assert "taosmd-backup-20200101T000001Z" in names
    assert "taosmd-backup-20200101T000002Z" in names
    assert "taosmd-backup-20200101T000003Z-extra" in names
    assert "taosmd-backup-20200101T000004Z" in names
    assert "taosmd-backup-20200101T000005Z.part" in names
    assert "taosmd-backup-20260101T000022Z" in names
    assert "taosmd-backup-20260101T000021Z" not in names


def test_mode_0700_json_one_object_and_reopen(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    _make_db(data / "kg.db", [7, 8, 9], wal=True)
    to_dir = tmp_path / "bk"
    rc = _run(["--data-dir", str(data), "backup", "--to", str(to_dir), "--json"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    obj = json.loads(out)
    assert "\n" not in out
    assert set(["path", "files", "databases", "bytes", "seconds", "removed"]) <= set(obj.keys())
    bk = Path(obj["path"])
    assert bk.exists()
    mode = stat.S_IMODE(bk.stat().st_mode)
    assert mode == 0o700
    # copy opens and shows same rows
    conn = sqlite3.connect(str(bk / "kg.db"))
    try:
        rows = {r[0] for r in conn.execute("SELECT v FROM t")}
    finally:
        conn.close()
    assert rows == {7, 8, 9}
    manifest = _read_manifest(bk)
    assert manifest["format"] == 1
    assert manifest["databases"] == 1
