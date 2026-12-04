"""Lifecycle of sealed secrets: event loops, close, self-test gate, key loss,
memory of the re-wrap, fork, and the honest size bound.

Bytes, counts and events only: no wall-clock bounds, no hardware, no hash().
"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import os
import threading
import tracemalloc

import pytest

from taosmd.archive import ArchiveStore

from ._seal_support import TOKEN, TOKEN2, jsonl_lines, keywrap_module, last_record

OVERHEAD = 80_000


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


def _dek(n=0):
    return bytes([n % 251]) * 32


def _store(tmp_path, **kw_args):
    return ArchiveStore(
        archive_dir=tmp_path / "archive", index_path=tmp_path / "idx" / "archive-index.db",
        keys_dir=tmp_path / "keys", **kw_args,
    )


def _spool_some(kw, monkeypatch, keys, n=3):
    with monkeypatch.context() as m:
        m.setattr(kw, "_mlkem_supported", lambda: False)
        s = kw.Sealer(keys)
        s.open()
        for i in range(n):
            assert s.wrap(_dek(i), f"d{i}") == "spool"
    h = kw.Sealer(keys)
    h.open()
    h._ensure_hybrid()
    return h


def _spool_logs(keys):
    return sorted((keys / "wraps").glob("spool-*.jsonl"))


# ------------------------------------------------------------------ z is bound, canonically


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [False, 0.0, True, 1.0])
async def test_z_must_have_its_exact_authenticated_value(kw, tmp_path, value):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"c": "a " + TOKEN}, summary="s")
        span = last_record(tmp_path / "archive")
        await store.record("conversation", {"k" * 40_000: ["t " + TOKEN] * 600}, summary="s")
        tree = last_record(tmp_path / "archive")
        for rec, orig in ((span, 0), (tree, 1)):
            if type(value) is type(orig) and value == orig:
                continue
            r = copy.deepcopy(rec)
            r["enc_spans"][0]["z"] = value
            if value == orig:  # equal but not identical: 0 == False == 0.0, 1 == True == 1.0
                with pytest.raises(Exception):
                    await store.reveal(r)
    finally:
        await store.close()


# ------------------------------------------------------------------ R1: other event loops


def test_a_store_opened_on_one_loop_works_from_other_loops(kw, tmp_path):
    store = _store(tmp_path)
    l1 = asyncio.new_event_loop()
    try:
        l1.run_until_complete(store.init())
        assert asyncio.run(asyncio.wait_for(store.record("conversation", {"text": "plain"}, summary="s"), 10)) == 1
        assert asyncio.run(asyncio.wait_for(store.record("conversation", {"text": TOKEN}, summary="s"), 10)) == 2
        asyncio.run(asyncio.wait_for(store.close(), 10))
    finally:
        l1.close()
    assert len(jsonl_lines(tmp_path / "archive")) == 2


# ------------------------------------------------------------------ R2: close drains


def test_init_then_close_in_one_run_drains_the_spool(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    _spool_some(kw, monkeypatch, keys, n=4)
    monkeypatch.setattr(ArchiveStore, "INIT_DRAIN_SECONDS", 0.0)  # force the close() path

    async def run():
        s = _store(tmp_path)
        await s.init()
        await s.close()

    asyncio.run(run())
    assert not _spool_logs(keys) and not list((keys / "spool").glob("*.key"))


def test_init_alone_in_a_short_lived_run_drains_a_small_spool(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    _spool_some(kw, monkeypatch, keys, n=4)
    asyncio.run(_store(tmp_path).init())
    assert not _spool_logs(keys)


def test_what_cannot_be_drained_stays_on_disk_and_is_drained_next_time(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    _spool_some(kw, monkeypatch, keys, n=4)
    monkeypatch.setattr(ArchiveStore, "INIT_DRAIN_SECONDS", 0.0)
    monkeypatch.setattr(ArchiveStore, "CLOSE_DRAIN_SECONDS", 0.0)

    async def run():
        s = _store(tmp_path)
        await s.init()
        await s.close()

    asyncio.run(run())
    assert _spool_logs(keys)  # nothing lost
    monkeypatch.undo()
    asyncio.run(run())
    assert not _spool_logs(keys)


# ------------------------------------------------------------------ R3: key lost during the pass


@pytest.mark.parametrize("how", ["deleted", "swapped"])
def test_rewrap_does_not_delete_spool_keys_if_the_install_key_changed(kw, monkeypatch, tmp_path, how):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=5)
    it = h.rewrap_iter(batch=2)
    next(it)
    if how == "deleted":
        (keys / kw.PRIVATE_KEY_FILE).unlink()
        (keys / kw.PUBLIC_KEY_FILE).unlink()
    else:
        other = kw.Sealer(keys.parent / "other")
        other.open()
        other.wrap(_dek(9), "x")
        (keys / kw.PRIVATE_KEY_FILE).write_bytes((keys.parent / "other" / kw.PRIVATE_KEY_FILE).read_bytes())
        (keys / kw.PUBLIC_KEY_FILE).write_bytes((keys.parent / "other" / kw.PUBLIC_KEY_FILE).read_bytes())
    for _ in it:
        pass
    assert list((keys / "spool").glob("*.key")) and _spool_logs(keys)
    assert h.counts["rewrap_aborted"] >= 1


# ------------------------------------------------------------------ R4 + R13: the self-test gate


@pytest.mark.skipif(os.name != "posix" or os.getuid() == 0, reason="needs a non-root posix user")
def test_a_reveal_before_the_first_wrap_does_not_skip_the_self_test(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s1 = kw.Sealer(keys)
    s1.open()
    s1.wrap(_dek(1), "d1")
    keys.chmod(0o500)  # unwritable at open: the key is not loaded then
    try:
        s2 = kw.Sealer(keys)
        s2.open()
        assert s2.get_dek("d1") == _dek(1)  # reveal loads and caches the key
    finally:
        keys.chmod(0o700)
    monkeypatch.setattr(kw, "_roundtrip", lambda k: False)
    s2._hybrid_retry_at = 0.0
    assert s2.wrap(_dek(2), "d2") == "spool"
    assert s2.reason == "roundtrip_failed"


def test_a_damaged_key_never_writes_a_public_file_and_the_good_key_still_works(kw, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    priv = keys / kw.PRIVATE_KEY_FILE
    good = priv.read_bytes()
    doc = json.loads(good)
    seed = bytearray(base64.b64decode(doc["mlkem768_seed"]))
    seed[0] ^= 1
    doc["mlkem768_seed"] = base64.b64encode(bytes(seed)).decode()
    priv.write_text(json.dumps(doc))
    (keys / kw.PUBLIC_KEY_FILE).unlink()
    loaded, reason = kw._load_keys(keys, mint=False, repair=True)
    assert reason == "roundtrip_failed"
    assert not (keys / kw.PUBLIC_KEY_FILE).exists()
    priv.write_bytes(good)  # the good key comes back
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "ready"
    assert s2.wrap(_dek(2), "d2") == "hybrid"


# ------------------------------------------------------------------ R12: the re-wrap streams the log


def test_rewrap_memory_does_not_grow_with_the_hybrid_log(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=40)
    log = h._hybrid_log(h.kid)
    h.wrap(_dek(200), "real")
    template = json.loads(log.read_text().splitlines()[0])
    with open(log, "a") as f:
        for i in range(20_000):
            f.write(json.dumps({**template, "dek_id": f"fill{i:012d}"}) + "\n")
    assert log.stat().st_size > 30_000_000
    tracemalloc.start()
    try:
        rep = h.rewrap_spool(batch=10)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert rep["rewrapped"] == 40 and rep["files_removed"] >= 1
    assert peak < 25_000_000, peak  # the whole log in memory would be several hundred MB


# ------------------------------------------------------------------ N7 follow-up: plain records do not wait


@pytest.mark.asyncio
async def test_a_plain_record_goes_through_while_a_secret_record_is_waiting(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    gate = threading.Event()
    real = kw.Sealer.wrap

    def blocked(self, *a, **k):
        gate.wait(20)
        return real(self, *a, **k)

    monkeypatch.setattr(kw.Sealer, "wrap", blocked)
    secret = asyncio.ensure_future(store.record("conversation", {"c": TOKEN}, summary="s"))
    await asyncio.sleep(0.2)
    try:
        assert await asyncio.wait_for(store.record("conversation", {"c": "plain"}, summary="p"), 5) > 0
        assert not secret.done()
    finally:
        gate.set()
    assert await asyncio.wait_for(secret, 20) > 0
    assert len(jsonl_lines(tmp_path / "archive")) == 2
    await store.close()


@pytest.mark.asyncio
async def test_close_waits_for_a_secret_record_that_is_still_wrapping(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    gate = threading.Event()
    real = kw.Sealer.wrap

    def blocked(self, *a, **k):
        gate.wait(20)
        return real(self, *a, **k)

    monkeypatch.setattr(kw.Sealer, "wrap", blocked)
    secret = asyncio.ensure_future(store.record("conversation", {"c": TOKEN}, summary="s"))
    await asyncio.sleep(0.2)
    closer = asyncio.ensure_future(store.close())
    await asyncio.sleep(0.2)
    assert not closer.done()
    gate.set()
    assert await asyncio.wait_for(secret, 20) > 0
    await asyncio.wait_for(closer, 20)
    assert len(jsonl_lines(tmp_path / "archive")) == 1


# ------------------------------------------------------------------ R5, R7, R8, R9


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["wraps", "spool"])
async def test_an_archive_named_like_a_key_subdirectory_keeps_its_index(kw, tmp_path, name):
    store = ArchiveStore(archive_dir=tmp_path / name, index_path=tmp_path / "idx.db", keys_dir=tmp_path)
    await store.init()
    try:
        for i in range(3):
            await store.record("conversation", {"content": f"row {i}"}, summary=f"s{i}")
        res = await store.rebuild()
        assert res["indexed"] == 3 and (await store.stats())["total_events"] == 3
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_a_tree_too_big_to_reveal_is_redacted_not_sealed(kw, monkeypatch, tmp_path):
    from taosmd import secret_spans

    monkeypatch.setattr(secret_spans, "MAX_PLAIN", 20_000)
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"k" * 40_000: ["t " + TOKEN] * 600}, summary="s")
        rec = last_record(tmp_path / "archive")
        assert rec.get("sealing") == "unavailable" and "enc_spans" not in rec
        assert TOKEN not in json.dumps(rec)
    finally:
        await store.close()


def test_a_log_that_vanishes_between_stat_and_open_is_just_empty(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    log = s._hybrid_log(s.kid)
    idx = kw._LogIndex()
    real = os.stat
    state = {"n": 0}

    def racing(path, *a, **k):
        out = real(path, *a, **k)
        if str(path) == str(log) and state["n"] == 0:
            state["n"] = 1
            log.rename(log.with_suffix(".moved"))
        return out

    monkeypatch.setattr(os, "stat", racing)
    assert idx.lookup(log, "d1") == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_can_reveal_even_if_the_index_lock_was_held(kw, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    reader = kw.Sealer(keys)
    reader.open()
    held, go = threading.Event(), threading.Event()

    def holder():
        with reader._index._lock:
            held.set()
            go.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    pid = os.fork()
    if pid == 0:
        import signal

        signal.alarm(8)
        code = 1
        try:
            code = 0 if reader.get_dek("d1") == _dek(1) else 1
        except BaseException:
            code = 1
        finally:
            os._exit(code)
    go.set()
    t.join()
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


# ------------------------------------------------------------------ the honest size bound


@pytest.mark.asyncio
async def test_line_growth_over_the_redacted_record_is_at_most_1_4x_the_input(kw, tmp_path):
    import random

    rnd = random.Random(7)
    filler = "".join(rnd.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(8))
    shapes = {
        "short_passwords": {"c": ("pwd:" + filler + " ") * 40_000},
        "random_filler_with_300_secrets": {f"k{i}": "".join(rnd.choice("abcdefghijklmnopqrstuvwxyz0123456789 ") for _ in range(3000))
                                           + (" pwd:abcdefgh" if i < 300 else "") for i in range(400)},
    }
    for name, data in shapes.items():
        store = _store(tmp_path / name)
        await store.init()
        try:
            size_in = len(json.dumps(data))
            await store.record("conversation", data, summary="s")
            line = jsonl_lines(tmp_path / name / "archive")[-1]
            rec = json.loads(line)
            assert rec["enc_spans"][0]["kind"] == "tree"
            plain = {k: v for k, v in rec.items() if k not in ("secret_schema", "seal", "enc_paths", "enc_spans", "sha256")}
            growth = len(line) - len(json.dumps(plain, default=str))
            assert growth <= 1.4 * size_in + OVERHEAD, (name, growth, size_in)
            assert (await store.reveal(rec))["data"] == data
        finally:
            await store.close()


# ------------------------------------------------------------------ more guards


def test_a_background_rewrap_left_on_a_dead_loop_holds_nothing(kw, monkeypatch, tmp_path):
    _spool_some(kw, monkeypatch, tmp_path / "keys", n=3)
    monkeypatch.setattr(ArchiveStore, "INIT_DRAIN_SECONDS", 0.0)  # leave the whole job to the task
    store = _store(tmp_path)
    l1 = asyncio.new_event_loop()
    try:
        l1.run_until_complete(store.init())
        assert store._rewrap_task is not None
        assert asyncio.run(asyncio.wait_for(store.record("conversation", {"text": "plain"}, summary="s"), 10)) == 1
        asyncio.run(asyncio.wait_for(store.close(), 20))
    finally:
        l1.close()


def test_a_swapped_install_key_with_the_same_stat_is_still_caught(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=5)
    it = h.rewrap_iter(batch=2)
    next(it)
    other = kw.Sealer(keys.parent / "other")
    other.open()
    other.wrap(_dek(9), "x")
    priv = keys / kw.PRIVATE_KEY_FILE
    st = os.stat(priv)
    new = (keys.parent / "other" / kw.PRIVATE_KEY_FILE).read_bytes()
    assert len(new) == st.st_size  # same size, same inode, same mtime: only the content differs
    priv.write_bytes(new)
    os.utime(priv, ns=(st.st_atime_ns, st.st_mtime_ns))
    # the public file still names the old key; the private one no longer matches it
    for _ in it:
        pass
    assert list((keys / "spool").glob("*.key")) and _spool_logs(keys)


def test_a_key_that_fails_its_self_test_never_publishes_a_public_file(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    (keys / kw.PUBLIC_KEY_FILE).unlink()
    (keys / "wraps" / f"{s.kid}.jsonl").unlink()  # no log names the key: only the self-test can object
    monkeypatch.setattr(kw, "_roundtrip", lambda k: False)
    kw._load_keys(keys, mint=False, repair=True)
    assert not (keys / kw.PUBLIC_KEY_FILE).exists()


def test_after_the_install_key_vanishes_no_further_wraps_are_made_to_it(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=7)
    log = h._hybrid_log(h.kid)
    it = h.rewrap_iter(batch=2)
    next(it)
    (keys / kw.PRIVATE_KEY_FILE).unlink()
    (keys / kw.PUBLIC_KEY_FILE).unlink()
    size = log.stat().st_size
    for _ in it:
        pass
    assert log.stat().st_size == size  # no wraps to a key that is gone


@pytest.mark.asyncio
async def test_a_wrap_log_name_outside_wraps_is_archive_data(kw, tmp_path):
    store = ArchiveStore(
        archive_dir=tmp_path / "archive", index_path=tmp_path / "i.db", keys_dir=tmp_path / "archive" / "keys",
    )
    await store.init()
    try:
        keys = tmp_path / "archive" / "keys"
        keys.mkdir(parents=True, exist_ok=True)
        (keys / ("a" * 64 + ".jsonl")).write_text("")
        (keys / "wraps").mkdir(exist_ok=True)
        (keys / "wraps" / ("b" * 64 + ".jsonl")).write_text("")
        names = [p.name for p in store._iter_archive_files()]
        assert ("a" * 64 + ".jsonl") in names and ("b" * 64 + ".jsonl") not in names
    finally:
        await store.close()
