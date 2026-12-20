"""A large spool: the drain time limits hold and every open and close makes progress."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import threading
import time
import tracemalloc

import pytest

from taosmd.archive import ArchiveStore

from ._seal_support import keywrap_module

BIG = 100_001
MARGIN = 1.5  # seconds above a budget: one batch plus scheduling, not a bound on the work


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    getattr(keywrap_module(), "_reset_process_state", lambda: None)()


@pytest.fixture
def kw():
    mod = keywrap_module()
    if not getattr(mod, "_mlkem_supported", lambda: True)():
        pytest.skip("this platform's crypto library has no ML-KEM")
    return mod


def _store(tmp_path):
    return ArchiveStore(
        archive_dir=tmp_path / "archive", index_path=tmp_path / "idx" / "archive-index.db",
        keys_dir=tmp_path / "keys",
    )


def _big_spool(kw, monkeypatch, keys, n):
    """One closed spool file of ``n`` entries (written directly: the file is the contract)."""
    first = kw.Sealer(keys)  # the install key exists already: minting it is not part of a drain
    first.open()
    assert first.wrap(b"\x02" * 32, "f" * 16) == "hybrid"
    with monkeypatch.context() as m:
        m.setattr(kw, "_mlkem_supported", lambda: False)
        s = kw.Sealer(keys)
        s.open()
        assert s.wrap(b"\x01" * 32, "0" * 16) == "spool"
    (log,) = sorted((keys / "wraps").glob("spool-*.jsonl"))
    skid = log.name[len("spool-"):-len(".jsonl")]
    key = (keys / "spool" / f"{skid}.key").read_bytes()
    aes = kw._load_aesgcm()(key)
    out = []
    for i in range(1, n):
        dek_id, line_key = f"{i:016x}", f"{i:032x}"
        nonce = os.urandom(12)
        ct = aes.encrypt(nonce, bytes([i % 251]) * 32, kw._spool_aad(kw.V, kw.ALG_SPOOL, line_key, dek_id, skid))
        out.append(json.dumps({
            "v": kw.V, "alg": kw.ALG_SPOOL, "line_key": line_key, "dek_id": dek_id, "kid": skid,
            "nonce": base64.b64encode(nonce).decode().rstrip("="), "wrapped_dek": base64.b64encode(ct).decode().rstrip("="),
        }, separators=(",", ":")))
    with open(log, "ab") as f:
        f.write(("\n".join(out) + "\n").encode())
    (keys / "spool" / "current").unlink(missing_ok=True)  # a closed file: new secrets start another
    return log


def _spooled(tmp_path, kw):
    s = kw.Sealer(tmp_path / "keys")
    s.open()
    return s.status()["spooled_entries"]


@pytest.mark.asyncio
async def test_a_huge_spool_drains_in_bounded_steps_and_always_shrinks(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    _big_spool(kw, monkeypatch, keys, BIG)
    monkeypatch.setattr(ArchiveStore, "INIT_DRAIN_SECONDS", 0.4)
    monkeypatch.setattr(ArchiveStore, "CLOSE_DRAIN_SECONDS", 0.8)
    warm = ArchiveStore(archive_dir=tmp_path / "archive", index_path=tmp_path / "idx" / "archive-index.db",
                        keys_dir=tmp_path / "other-keys")
    await warm.init()  # the index schema is made once (slow fsyncs): not part of what is timed
    await warm.close()
    left = [_spooled(tmp_path, kw)]
    assert left[0] == BIG
    tracemalloc.start()
    peaks = []
    try:
        for _cycle in range(3):
            t0 = time.monotonic()
            store = _store(tmp_path)
            await store.init()
            t_init = time.monotonic() - t0
            t1 = time.monotonic()
            await store.close()
            t_close = time.monotonic() - t1
            assert t_init <= 0.4 + MARGIN, t_init
            assert t_close <= 0.8 + MARGIN, t_close
            peaks.append(tracemalloc.get_traced_memory()[1])
            left.append(_spooled(tmp_path, kw))
    finally:
        tracemalloc.stop()
    assert all(b < a for a, b in zip(left, left[1:])), left
    assert left[-1] > 0, left  # the scaled budgets must not finish the job: the test is about progress
    assert max(peaks) < 60_000_000, peaks  # was 332 MB at this size


@pytest.mark.asyncio
async def test_a_huge_spool_finishes_over_several_opens_and_keeps_every_key(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    n = 3_001
    log = _big_spool(kw, monkeypatch, keys, n)
    monkeypatch.setattr(kw, "REWRAP_BATCH", 200)
    s = kw.Sealer(keys)
    s.open()
    # Stop a pass after a few steps, again and again: progress carries over.
    for _ in range(3):
        it = s.rewrap_iter(200)
        for _step in range(3):
            assert s.rewrap_step(it) is not None
        it.close()
    assert log.exists()  # a partial pass never deletes
    for _ in range(40):
        s.rewrap_spool()
        if not log.exists():
            break
    assert not log.exists()
    h = kw.Sealer(keys)
    h.open()
    for i in (1, 1500, n - 1):
        assert h.get_dek(f"{i:016x}", f"{i:032x}") == bytes([i % 251]) * 32


def test_close_stops_waiting_for_a_record_abandoned_on_another_loop(kw, monkeypatch, tmp_path):
    monkeypatch.setattr(ArchiveStore, "INFLIGHT_WAIT_SECONDS", 0.5)
    store = _store(tmp_path)
    private = asyncio.new_event_loop()
    private.run_until_complete(store.init())
    entered, release = threading.Event(), threading.Event()
    real = store._seal_prepare

    def stuck(hits):
        entered.set()
        release.wait(20)
        return real(hits)

    store._seal_prepare = stuck
    task = private.create_task(store.record("note", {"k": "ghp_" + "A" * 36}))

    async def until_entered():
        while not entered.is_set():
            await asyncio.sleep(0.01)

    private.run_until_complete(until_entered())  # this loop is now abandoned mid-wrap
    assert store._inflight == 1

    async def close_elsewhere():
        t0 = time.monotonic()
        await asyncio.wait_for(store.close(), 15)
        return time.monotonic() - t0

    try:
        took = asyncio.run(close_elsewhere())
        assert took < 0.5 + 3, "close() waited for a record it can never finish"
    finally:
        release.set()
        task.cancel()
        private.run_until_complete(asyncio.sleep(0.05))
        private.close()


# ------------------------------------------------------------------ the progress note is only a hint


def _small(kw, monkeypatch, tmp_path, n=601):
    keys = tmp_path / "keys"
    log = _big_spool(kw, monkeypatch, keys, n)
    s = kw.Sealer(keys)
    s.open()
    skid = log.name[len("spool-"):-len(".jsonl")]
    return keys, log, s, skid, s._ensure_hybrid()


def _all_open(kw, keys, n):
    h = kw.Sealer(keys)
    h.open()
    for i in range(1, n, 97):
        assert h.get_dek(f"{i:016x}", f"{i:032x}") == bytes([i % 251]) * 32


def _note(s, skid, keys_obj, file_size, **kw_args):
    doc = {"v": 1, "kid": keys_obj.kid, "size": file_size, "phase": "verify", "offset": file_size, "entries": 600,
           "opened": 600, "failed": 0, "bad": 0, "torn": False}
    doc.update(kw_args)
    s._progress_path(skid).write_text(json.dumps(doc))


@pytest.mark.parametrize("what", ["size", "kid", "mid-line"])
def test_a_note_that_does_not_match_is_ignored_and_never_loses_a_key(kw, monkeypatch, tmp_path, what):
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path)
    size = log.stat().st_size
    if what == "size":
        _note(s, skid, ko, size, size=size + 1)
    elif what == "kid":
        _note(s, skid, ko, size, kid="0" * 64)
    else:
        _note(s, skid, ko, size, phase="wrap", offset=10)
    s.rewrap_spool()
    assert not log.exists()
    _all_open(kw, keys, 601)


def test_the_verify_pass_checks_the_hybrid_log_on_disk(kw, monkeypatch, tmp_path):
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path)
    it = s.rewrap_iter(200)
    while True:
        assert s.rewrap_step(it) is not None
        try:
            if json.loads(s._progress_path(skid).read_text())["phase"] == "verify":
                break
        except (OSError, ValueError):
            pass
    open(s._hybrid_log(ko.kid), "wb").close()  # the verified wraps vanish before the verify
    for _ in it:
        pass
    assert log.exists(), "a spool file was deleted that was no longer covered by the hybrid log"
    s.rewrap_spool()  # the next pass notices, wraps again and finishes
    assert not log.exists()
    _all_open(kw, keys, 601)


def test_progress_only_moves_forward(kw, monkeypatch, tmp_path):
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path)
    size = log.stat().st_size
    base = {"entries": 3, "opened": 3, "failed": 0, "bad": 0, "torn": False}
    s._save_progress(skid, ko, size, {"phase": "verify", "offset": 50, **base})
    s._save_progress(skid, ko, size, {"phase": "wrap", "offset": 10, **base})
    doc = s._read_progress(skid, ko.kid, size)
    assert (doc["phase"], doc["offset"]) == ("verify", 50)


def test_a_stale_hybrid_log_entry_is_never_returned_for_another_dek(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    for i in range(1, 3):
        assert s.wrap(bytes([i]) * 32, f"{i:016x}", f"{i:032x}") == "hybrid"
    log = s._hybrid_log(s._ensure_hybrid().kid)
    assert [e["dek_id"] for e in s._index.lookup(log, f"{1:016x}")] == [f"{1:016x}"]
    lines = log.read_bytes().splitlines(keepends=True)
    log.write_bytes(lines[1] + lines[0] + lines[1])  # same inode, entries swapped, one appended
    for e in s._index.lookup(log, f"{1:016x}"):
        assert e["dek_id"] == f"{1:016x}"


def test_count_entries_agrees_with_reading_them_all(kw, tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a":1}\n\n[1]\nnot json\n{"b":2}\n{"c":3}')  # the last line has no newline
    assert kw._count_entries(p) == len(kw._read_entries(p)) == 2
    assert kw._count_entries(tmp_path / "missing.jsonl") == 0


def test_a_file_that_failed_is_looked_at_again_once_the_cause_is_gone(kw, monkeypatch, tmp_path):
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path, n=401)
    key_file = keys / "spool" / f"{skid}.key"
    hidden = key_file.with_suffix(".hidden")
    key_file.rename(hidden)  # the spool key is briefly unreadable: every entry fails to open
    report = s.rewrap_spool()
    assert report["failed"] and log.exists()
    hidden.rename(key_file)
    s.rewrap_spool()
    assert not log.exists()
    _all_open(kw, keys, 401)


# ------------------------------------------------------------------ a verify note never permits a delete by itself


def _run_until_verified(s, skid, size, batch=10):
    """Step a pass until its note says the whole file was verified, and stop before the unlink."""
    it = s.rewrap_iter(batch)
    while True:
        assert s.rewrap_step(it) is not None
        try:
            doc = json.loads(s._progress_path(skid).read_text())
        except (OSError, ValueError):
            continue
        if doc["phase"] == "verify" and doc["offset"] == size:
            return it, doc


def _drain_again(kw, s, log, keys, n):
    for _ in range(4):
        s.rewrap_spool()
        if not log.exists():
            break
    assert not log.exists()
    _all_open(kw, keys, n)


def test_a_verified_note_does_not_delete_after_the_hybrid_log_lost_entries(kw, monkeypatch, tmp_path):
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path, n=41)
    hybrid = s._hybrid_log(ko.kid)
    pre = hybrid.stat().st_size  # the log before this pass added anything
    it, _doc = _run_until_verified(s, skid, log.stat().st_size)
    it.close()
    assert hybrid.stat().st_size > pre
    with open(hybrid, "r+b") as f:
        f.truncate(pre)  # the wraps are gone (lost fsync, a partial restore)
    key_file = keys / "spool" / f"{skid}.key"
    report = s.rewrap_spool()
    assert log.exists() and key_file.exists(), "the spool was deleted with no hybrid wraps behind it"
    assert report["files_removed"] == 0 and report["failed"] >= 1
    _drain_again(kw, s, log, keys, 41)


@pytest.mark.parametrize("what", ["no-binding", "bad-binding", "binding-of-the-short-log"])
def test_a_crafted_verified_note_cannot_skip_the_verify(kw, monkeypatch, tmp_path, what):
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path, n=41)
    hybrid = s._hybrid_log(ko.kid)
    pre = hybrid.stat().st_size
    size = log.stat().st_size
    if what == "no-binding":
        _note(s, skid, ko, size, entries=40, opened=40)
    elif what == "bad-binding":
        _note(s, skid, ko, size, entries=40, opened=40,
              h={"dev": 1, "ino": 2, "size": 3, "tail": "0" * 64, "last_id": "0" * 16, "last": "0" * 64})
    else:  # a binding computed from the log as it is now, naming an entry that is not there
        st = hybrid.stat()
        tail = hashlib.sha256(hybrid.read_bytes()[-4096:]).hexdigest()
        _note(s, skid, ko, size, entries=40, opened=40,
              h={"dev": st.st_dev, "ino": st.st_ino, "size": st.st_size, "tail": tail,
                 "last_id": f"{40:016x}", "last": "0" * 64,
                 "segs": [[st.st_size, hashlib.sha256(hybrid.read_bytes()).hexdigest()]]})
    report = s.rewrap_spool()
    assert hybrid.stat().st_size >= pre
    assert log.exists(), "a note skipped the verify and the file was deleted"
    assert report["files_removed"] == 0
    _drain_again(kw, s, log, keys, 41)


# ------------------------------------------------------------------ a verify may resume only on the same hybrid log


def _mid_verify(s, skid, size, at_least=0):
    it = s.rewrap_iter(10)
    while True:
        assert s.rewrap_step(it) is not None
        try:
            doc = json.loads(s._progress_path(skid).read_text())
        except (OSError, ValueError):
            continue
        if doc["phase"] == "verify" and max(0, at_least) < doc["offset"] < size:
            it.close()
            return doc


def _verify_starts(kw, monkeypatch, keys):
    starts = []
    real = kw.Sealer._spool_chunks

    def spy(log, start, batch):
        starts.append(start)
        return real(log, start, batch)

    monkeypatch.setattr(kw.Sealer, "_spool_chunks", staticmethod(spy))
    s = kw.Sealer(keys)
    s.open()
    s.rewrap_spool()
    return starts


def _tamper(what, hybrid, doc):
    h = doc["h"]
    if what == "other-inode":
        data = hybrid.read_bytes()
        copy = hybrid.with_name("copy.tmp")
        copy.write_bytes(data)
        os.replace(copy, hybrid)  # the same bytes in a new file
    elif what == "shorter":
        with open(hybrid, "r+b") as f:
            f.truncate(h["size"] - 1)
    elif what == "tail-changed":
        data = bytearray(hybrid.read_bytes())
        i = h["size"] - 10
        data[i] = ord("A") if data[i] != ord("A") else ord("B")
        hybrid.write_bytes(bytes(data))
    elif what == "last-entry-changed":
        data = hybrid.read_bytes()
        needle = f'"dek_id":"{h["last_id"]}"'.encode()
        at = data.index(needle)
        at = data.index(b'"wrapped_dek":"', at) + len(b'"wrapped_dek":"') + 3
        mutated = bytearray(data)
        mutated[at] = ord("A") if mutated[at] != ord("A") else ord("B")
        hybrid.write_bytes(bytes(mutated))
        assert at < h["size"] - 4096


@pytest.mark.parametrize("what", ["intact", "other-inode", "shorter", "tail-changed", "last-entry-changed"])
def test_a_verify_resumes_only_on_the_same_hybrid_log(kw, monkeypatch, tmp_path, what):
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path, n=61)
    doc = _mid_verify(s, skid, log.stat().st_size)
    hybrid = s._hybrid_log(ko.kid)
    if what != "intact":
        _tamper(what, hybrid, doc)
    starts = _verify_starts(kw, monkeypatch, keys)
    if what == "intact":
        assert starts[0] == doc["offset"] > 0, starts  # progress carries over
        assert not log.exists()
        _all_open(kw, keys, 61)
    else:
        assert starts[0] == 0, starts  # in doubt, the verify starts again from entry 0


def test_the_hybrid_log_is_checked_again_right_before_the_unlink(kw, monkeypatch, tmp_path):
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path, n=41)
    hybrid = s._hybrid_log(ko.kid)
    pre = hybrid.stat().st_size
    real = s._install_key_unchanged

    def check(keys_obj, deep=False):
        if deep:
            with open(hybrid, "r+b") as f:
                f.truncate(pre)  # the wraps vanish after the last verify chunk
        return real(keys_obj, deep)

    s._install_key_unchanged = check
    s.rewrap_spool()
    assert log.exists(), "the file was deleted although the hybrid log changed after the verify"
    s._install_key_unchanged = real
    _drain_again(kw, s, log, keys, 41)


def test_a_restarted_verify_saves_its_own_progress_over_the_stale_note(kw, monkeypatch, tmp_path):
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path, n=61)
    doc = _mid_verify(s, skid, log.stat().st_size, at_least=4000)
    _tamper("other-inode", s._hybrid_log(ko.kid), doc)
    s2 = kw.Sealer(keys)
    s2.open()
    it = s2.rewrap_iter(10)
    for _ in range(1):
        assert s2.rewrap_step(it) is not None
    it.close()
    note = s2._read_progress(skid, ko.kid, log.stat().st_size)
    assert note["phase"] == "verify" and 0 < note["offset"] < doc["offset"], (note, doc)
    assert s2._binding_holds(ko, note["h"])


# ------------------------------------------------------------------ the delete gate hashes the whole hybrid log


def _zero_early_wraps(hybrid, lines_to_zero):
    """Zero some wraps in the verified part of the log, keeping its size, inode and tail."""
    data = bytearray(hybrid.read_bytes())
    lines = bytes(data).split(b"\n")
    pos = 0
    for i, ln in enumerate(lines):
        if i in lines_to_zero:
            data[pos:pos + len(ln)] = b"\0" * len(ln)
        pos += len(ln) + 1
    inode = hybrid.stat().st_ino
    with open(hybrid, "r+b") as f:  # in place: the same inode
        f.write(bytes(data))
    assert hybrid.stat().st_ino == inode


@pytest.mark.parametrize("zeroed", [{0}, {2, 3, 4, 5, 6}, {9}], ids=["first-line", "early-wraps", "a-middle-wrap"])
@pytest.mark.parametrize("segment", [1 << 20, 1500], ids=["one-segment", "many-segments"])
def test_zeroed_wraps_in_the_verified_part_stop_the_delete(kw, monkeypatch, tmp_path, zeroed, segment):
    monkeypatch.setattr(kw, "HYBRID_SEGMENT_BYTES", segment)
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path, n=61)
    doc = _mid_verify(s, skid, log.stat().st_size, at_least=1000)
    hybrid = s._hybrid_log(ko.kid)
    size = hybrid.stat().st_size
    _zero_early_wraps(hybrid, zeroed)
    assert hybrid.stat().st_size == size
    fresh = kw.Sealer(keys)
    fresh.open()
    report = fresh.rewrap_spool()
    assert log.exists() and (keys / "spool" / f"{skid}.key").exists(), \
        "the spool was deleted although verified wraps were zeroed afterwards"
    assert report["files_removed"] == 0
    _drain_again(kw, fresh, log, keys, 61)
    assert doc["offset"] > 0


def test_a_big_hybrid_log_is_hashed_in_small_steps(kw, monkeypatch, tmp_path):
    monkeypatch.setattr(kw, "HYBRID_SEGMENT_BYTES", 1500)
    keys, log, s, skid, ko = _small(kw, monkeypatch, tmp_path, n=41)
    it = s.rewrap_iter(10)
    steps = 0
    while True:
        assert s.rewrap_step(it) is not None
        steps += 1
        try:
            doc = json.loads(s._progress_path(skid).read_text())
        except (OSError, ValueError):
            continue
        if doc["phase"] == "verify" and doc["offset"] > 0:
            break
    it.close()
    # The wrap takes 5 steps; hashing the log it made takes one step per 1500 bytes.
    assert steps >= s._hybrid_log(ko.kid).stat().st_size // 1500, steps


def test_health_says_spooled_until_every_waiting_entry_is_moved(kw, monkeypatch, tmp_path):
    """A working hybrid wrap does not hide secrets still held by the local key."""
    keys = tmp_path / "keys"
    _big_spool(kw, monkeypatch, keys, 3)
    kw._reset_process_state()
    s = kw.Sealer(keys)
    s.open()
    assert s.state == "ready" and s.status()["spooled_entries"] == 3
    assert kw.process_sealing_state() == "spooled"
    s.rewrap_spool()
    assert s.status()["spooled_entries"] == 0
    assert kw.process_sealing_state() == "ready"
    s.close()
    assert kw.process_sealing_state() == "unknown"


def test_health_says_spooled_when_the_wrap_logs_cannot_be_listed(kw, monkeypatch, tmp_path):
    s = kw.Sealer(tmp_path / "keys")
    s.open()
    assert kw.process_sealing_state() == "ready"

    def broken(path):
        raise PermissionError("no listing")

    monkeypatch.setattr(kw, "_scan", broken)
    assert kw.process_sealing_state() == "spooled"
