"""Hardening of the sealed-secret path: key safety, record format, bounds, state.

CI is a CPU-only box without ONNX models: nothing here depends on hardware,
ranking, wall-clock time or hash().
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import threading
import time

import pytest

from taosmd.archive import ArchiveStore

from ._seal_support import TOKEN, TOKEN2, jsonl_lines, keywrap_module, last_record

REVEAL_ERRORS = (ValueError, KeyError, Exception)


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
        archive_dir=tmp_path / "archive",
        index_path=tmp_path / "idx" / "archive-index.db",
        keys_dir=tmp_path / "keys",
        **kw_args,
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


# ---------------------------------------------------------------- 1: no delete on a bad listing


def test_failed_listing_never_deletes_or_mints(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys)
    real = os.scandir

    def broken(path="."):
        if "wraps" in str(path) or str(path).endswith("spool"):
            raise PermissionError("listing denied")
        return real(path)

    monkeypatch.setattr(os, "scandir", broken)
    rep = h.rewrap_spool()
    assert rep["rewrapped"] == 0 and rep["files_removed"] == 0
    monkeypatch.undo()
    assert _spool_logs(keys) and list((keys / "spool").glob("*.key"))


def test_minting_is_refused_when_the_wrap_listing_fails(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    real = os.scandir

    def broken(path="."):
        if str(path).endswith("wraps"):
            raise PermissionError("listing denied")
        return real(path)

    s = kw.Sealer(keys)
    s.open()
    monkeypatch.setattr(os, "scandir", broken)
    assert s.wrap(_dek(1), "d1") == "spool"
    monkeypatch.undo()
    assert not (keys / kw.PRIVATE_KEY_FILE).exists()


def test_closed_file_rewrap_still_deletes_after_verification(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys)
    rep = h.rewrap_spool()
    assert rep["rewrapped"] == 3 and rep["files_removed"] == 1
    assert not list((keys / "spool").glob("*.key"))


# ---------------------------------------------------------------- 2: unparseable is a failure


def test_unparseable_spool_line_keeps_file_and_key(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys)
    log = _spool_logs(keys)[0]
    log.write_bytes(log.read_bytes() + b"this is not json\n")
    rep = h.rewrap_spool()
    assert rep["failed"] >= 1 and rep["files_removed"] == 0
    assert log.exists() and list((keys / "spool").glob("*.key"))


def test_torn_final_line_is_ignored_but_file_and_key_are_kept(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys)
    log = _spool_logs(keys)[0]
    log.write_bytes(log.read_bytes() + b'{"v":1,"alg":"A256GCM-SP')
    rep = h.rewrap_spool()
    assert rep["files_removed"] == 0
    assert log.exists() and list((keys / "spool").glob("*.key"))
    for i in range(3):
        assert kw.Sealer(keys).get_dek(f"d{i}") == _dek(i)


# ---------------------------------------------------------------- 3: write-all


def test_short_writes_are_completed(kw, monkeypatch, tmp_path):
    real = os.write
    monkeypatch.setattr(kw, "_os_write", lambda fd, data: real(fd, bytes(data[:7])))
    s = kw.Sealer(tmp_path / "keys")
    s.open()
    assert s.wrap(_dek(1), "d1") == "hybrid"
    monkeypatch.undo()
    assert kw.Sealer(tmp_path / "keys").get_dek("d1") == _dek(1)


def test_failed_append_is_truncated_back_and_not_reported_as_wrapped(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    assert s.wrap(_dek(1), "d1") == "hybrid"
    log = keys / "wraps" / f"{s.kid}.jsonl"
    before = log.read_bytes()
    real = os.write
    state = {"n": 0}

    def flaky(fd, data):
        state["n"] += 1
        if state["n"] == 2:
            raise OSError(28, "no space left")
        return real(fd, bytes(data[:50]))

    monkeypatch.setattr(kw, "_os_write", flaky)
    with pytest.raises(OSError):
        kw._append_lines(log, [{"v": 1, "x": "y" * 200}])
    monkeypatch.undo()
    assert log.read_bytes() == before


def test_create_new_refuses_a_file_that_does_not_read_back(kw, monkeypatch, tmp_path):
    real = os.write
    monkeypatch.setattr(kw, "_os_write", lambda fd, data: (real(fd, bytes(data[:-1])), len(data))[1])
    with pytest.raises(OSError):
        kw._create_new(tmp_path / "k", b"0123456789")
    assert not (tmp_path / "k").exists()


def test_binary_open_flag_is_used_where_it_exists(kw):
    assert kw._BIN == getattr(os, "O_BINARY", 0)


# ---------------------------------------------------------------- 4: argument types


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"summary": 123},
        {"summary": None},
        {"summary": ["x"]},
        {"data": "not a dict"},
        {"agent_name": ["a"]},
        {"project": {"p": 1}},
        {"app_id": object()},
    ],
)
async def test_bad_argument_types_raise_before_any_write(tmp_path, kwargs):
    store = _store(tmp_path)
    await store.init()
    try:
        args = {"data": {"content": "x"}, "summary": "ok"}
        args.update(kwargs)
        data = args.pop("data")
        with pytest.raises(TypeError):
            await store.record("conversation", data, **args)
        assert jsonl_lines(tmp_path / "archive") == [] if (tmp_path / "archive").exists() else True
        rid = await store.record("conversation", {"content": "fine"}, summary="ok")
        assert rid == 1  # no seq was burnt, no orphan line
        await store.rebuild()
    finally:
        await store.close()


# ---------------------------------------------------------------- 5: bounds


def _growth_ok(line: str, input_len: int) -> bool:
    return len(line) <= 4 * input_len + 20000


@pytest.mark.asyncio
async def test_one_megabyte_of_secrets_stays_bounded(kw, tmp_path, monkeypatch):
    from taosmd import secret_spans

    calls = {"encrypt": 0}
    real = secret_spans.AESGCM

    class Counting:
        def __init__(self, key):
            self._a = real(key)

        def encrypt(self, *a):
            calls["encrypt"] += 1
            return self._a.encrypt(*a)

        def decrypt(self, *a):
            return self._a.decrypt(*a)

    monkeypatch.setattr(secret_spans, "AESGCM", Counting)
    text = (TOKEN + " ") * (1024 * 1024 // (len(TOKEN) + 1))
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": text}, summary="s")
        line = jsonl_lines(tmp_path / "archive")[-1]
        assert _growth_ok(line, len(text))
        assert calls["encrypt"] <= secret_spans.CAP_SPANS + 1  # operation count, not seconds
        rec = last_record(tmp_path / "archive")
        assert TOKEN not in line
        back = await store.reveal(rec)
        assert back["data"]["content"] == text
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_long_dict_keys_do_not_multiply_the_line(kw, tmp_path):
    key = "k" * 50_000
    data = {key: {key: TOKEN}, "b": [TOKEN] * 40}
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", data, summary="s")
        line = jsonl_lines(tmp_path / "archive")[-1]
        assert _growth_ok(line, len(json.dumps(data)))
        assert line.count(key) <= 4  # data twice, its path twice: never once per span
        back = await store.reveal(last_record(tmp_path / "archive"))
        assert back["data"] == data
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_many_leaves_cap_and_bulk_fallback_round_trip(kw, tmp_path):
    from taosmd import secret_spans

    data = {f"k{i}": f"a {TOKEN} b" for i in range(secret_spans.CAP_SPANS + 50)}
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", data, summary="s")
        rec = last_record(tmp_path / "archive")
        assert len(rec["enc_spans"]) <= secret_spans.CAP_SPANS
        assert (await store.reveal(rec))["data"] == data
    finally:
        await store.close()


def test_sealing_work_is_linear_in_spans(kw):
    from taosmd import secret_spans
    from taosmd.secret_filter import find_secret_spans

    text = ("x " + TOKEN + " ") * 200
    spans = find_secret_spans(text)
    seen = {"n": 0}
    real_enc = secret_spans.AESGCM

    class C:
        def __init__(self, k):
            self._a = real_enc(k)

        def encrypt(self, *a):
            seen["n"] += 1
            return self._a.encrypt(*a)

    secret_spans.AESGCM, orig = C, secret_spans.AESGCM
    try:
        out = secret_spans.seal_record(
            hits=[(["data", "c"], text, spans)], summary="s", data={"c": "r"}, original_summary="s",
            original_data={"c": text}, dek=_dek(1), dek_id="d",
            line_key="l", seq=1, app_id=None, agent_name="a", project=None, event_type="t", ts=1.0,
        )
    finally:
        secret_spans.AESGCM = orig
    assert seen["n"] == len(spans) == len(out["enc_spans"])
    assert len(out["enc_paths"]) == 1  # the path is stored once, not once per span


# ---------------------------------------------------------------- 6/10: state, identity, probe, health


def test_state_follows_the_last_outcome_and_hybrid_is_retried(kw, monkeypatch, tmp_path):
    s = kw.Sealer(tmp_path / "keys")
    s.open()
    real = s._hybrid_wrap
    monkeypatch.setattr(s, "_hybrid_wrap", lambda *a: (_ for _ in ()).throw(OSError("transient")))
    assert s.wrap(_dek(1), "d1") == "spool" and s.state == "spooled"
    monkeypatch.setattr(s, "_hybrid_wrap", real)
    s._hybrid_retry_at = 0.0
    assert s.wrap(_dek(2), "d2") == "hybrid"
    assert s.state == "ready" and s.reason is None


def test_deleted_key_files_are_not_sealed_to_from_memory(kw, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    assert s.wrap(_dek(1), "d1") == "hybrid"
    (keys / kw.PRIVATE_KEY_FILE).unlink()
    (keys / kw.PUBLIC_KEY_FILE).unlink()
    assert s.wrap(_dek(2), "d2") == "spool"
    assert not (keys / kw.PRIVATE_KEY_FILE).exists()  # and nothing was minted


def test_replaced_key_file_is_noticed_before_wrap(kw, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    other = kw.Sealer(tmp_path / "other")
    other.open()
    other.wrap(_dek(9), "x")
    (keys / kw.PRIVATE_KEY_FILE).write_bytes((tmp_path / "other" / kw.PRIVATE_KEY_FILE).read_bytes())
    assert s.wrap(_dek(2), "d2") == "spool"  # public file no longer matches: never seal to a new identity


def test_open_creates_nothing_and_probes_writability(kw, tmp_path):
    keys = tmp_path / "deep" / "keys"
    s = kw.Sealer(keys)
    s.open()
    assert not (tmp_path / "deep").exists()
    assert s.state == "ready"


@pytest.mark.skipif(os.name != "posix" or os.getuid() == 0, reason="needs a non-root posix user")
def test_unwritable_keys_dir_is_reported_at_open(kw, tmp_path):
    parent = tmp_path / "ro"
    parent.mkdir()
    parent.chmod(0o500)
    try:
        s = kw.Sealer(parent / "keys")
        s.open()
        assert s.state == "unavailable" and s.reason == "keys_dir_unwritable"
        assert not (parent / "keys").exists()
    finally:
        parent.chmod(0o700)


def test_health_entry_does_not_outlive_its_store(kw, tmp_path):
    s = kw.Sealer(tmp_path / "keys")
    s.open()
    assert kw.process_sealing_state() == "ready"
    s.close()
    assert kw.process_sealing_state() == "unknown"
    s2 = kw.Sealer(tmp_path / "keys2")
    s2.open()
    assert kw.process_sealing_state() == "ready"
    del s2
    import gc

    gc.collect()
    assert kw.process_sealing_state() == "unknown"


# ---------------------------------------------------------------- 7: surrogates


@pytest.mark.asyncio
async def test_lone_surrogates_round_trip(kw, tmp_path):
    data = {"a": "\ud800 lead " + TOKEN + " \udfff", "b": "plain " + TOKEN2}
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", data, summary="s")
        rec = last_record(tmp_path / "archive")
        assert "enc_spans" in rec and rec.get("sealing") != "unavailable"
        back = await store.reveal(rec)
        assert back["data"] == data
    finally:
        await store.close()


def test_a_span_that_cannot_be_encoded_is_dropped_alone(kw):
    from taosmd import secret_spans
    from taosmd.secret_filter import find_secret_spans

    text = TOKEN + " mid " + TOKEN2
    spans = find_secret_spans(text)
    real = str.encode
    assert len(spans) == 2

    class Bad(str):
        def __getitem__(self, k):
            out = super().__getitem__(k)
            if isinstance(k, slice) and k.start == spans[0].start:
                raise UnicodeError("boom")
            return str(out)

    out = secret_spans.seal_record(
        hits=[(["data", "c"], Bad(text), spans)], summary="s", data={"c": "r"}, original_summary="s",
        original_data={"c": text}, dek=_dek(1), dek_id="d",
        line_key="l", seq=1, app_id=None, agent_name="a", project=None, event_type="t", ts=1.0,
    )
    assert out["seal"]["lost"] == 1 and len(out["enc_spans"]) == 1
    del real


# ---------------------------------------------------------------- 8: summary


def test_safe_summary_cuts_after_detection():
    from taosmd.secret_filter import safe_summary

    text = "x" * 60 + TOKEN
    out = safe_summary(text, 80)
    assert TOKEN[:10] not in out and "sk-ant" not in out
    assert len(out) <= 80


def test_every_summary_truncating_caller_detects_first():
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parent.parent / "taosmd"
    for name in ("api.py", "service.py"):
        src = (root / name).read_text()
        assert not re.search(r"summary=\w+\[:\d+\]", src), name
        assert "safe_summary(" in src


# ---------------------------------------------------------------- 9: locks, loop, batches


def test_lock_wait_is_bounded_then_spools(kw, monkeypatch, tmp_path):
    monkeypatch.setattr(kw, "LOCK_TIMEOUT", 0.2)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(0), "d0")
    held, release = threading.Event(), threading.Event()

    def holder():
        with kw._KeysLock(keys):
            held.set()
            release.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    try:
        t0 = time.monotonic()
        assert s.wrap(_dek(1), "d1") == "spool"
        assert time.monotonic() - t0 < 5
        assert s.reason == "lock_timeout"
    finally:
        release.set()
        t.join()


def test_both_locks_busy_means_unavailable_not_a_hang(kw, monkeypatch, tmp_path):
    monkeypatch.setattr(kw, "LOCK_TIMEOUT", 0.2)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(0), "d0")
    held, release = threading.Event(), threading.Event()

    def holder():
        with kw._KeysLock(keys), kw._KeysLock(keys, "spool"):
            held.set()
            release.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    try:
        with pytest.raises(kw.SealingUnavailable):
            s.wrap(_dek(1), "d1")
        assert s.state == "unavailable"
    finally:
        release.set()
        t.join()


@pytest.mark.asyncio
async def test_key_work_does_not_block_the_event_loop(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    real = kw.Sealer.wrap

    def slow(self, *a, **k):
        time.sleep(0.5)
        return real(self, *a, **k)

    monkeypatch.setattr(kw.Sealer, "wrap", slow)
    ticks = []

    async def ticker():
        for _ in range(20):
            ticks.append(1)
            await asyncio.sleep(0.01)

    try:
        await asyncio.gather(store.record("conversation", {"c": TOKEN}, summary="s"), ticker())
        assert len(ticks) == 20
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_record_order_and_seq_are_unchanged_by_sealing(kw, tmp_path):
    store = _store(tmp_path)
    await store.init()
    try:
        ids = await asyncio.gather(*[
            store.record("conversation", {"c": (TOKEN if i % 2 else "plain") + str(i)}, summary=f"m{i}")
            for i in range(10)
        ])
        assert sorted(ids) == list(range(1, 11))
        seqs = [json.loads(x)["seq"] for x in jsonl_lines(tmp_path / "archive")]
        assert seqs == sorted(seqs) == list(range(1, 11))
    finally:
        await store.close()


def test_rewrap_runs_in_bounded_batches(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=7)
    steps = list(h.rewrap_iter(batch=2))
    assert len(steps) >= 4  # 7 entries in batches of 2, then the file step
    assert sum(s.get("rewrapped", 0) for s in steps) == 7


# ---------------------------------------------------------------- 11: format, all or nothing


@pytest.mark.asyncio
async def test_line_key_is_on_the_line_and_the_wrap_is_bound_to_it(kw, tmp_path):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"c": TOKEN}, summary="s")
        rec = last_record(tmp_path / "archive")
        lk = rec["seal"]["line_key"]
        wrap = next((tmp_path / "keys" / "wraps").glob("*.jsonl")).read_text()
        assert lk in wrap
        sealer = store._sealer
        with pytest.raises(KeyError):
            sealer.get_dek(rec["seal"]["dek_id"], "0" * 32)
        assert sealer.get_dek(rec["seal"]["dek_id"], lk)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_reveal_is_all_or_nothing(kw, tmp_path):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"a": TOKEN, "b": TOKEN2}, summary="s " + TOKEN)
        rec = last_record(tmp_path / "archive")
        assert len(rec["enc_spans"]) == 3
        for mutate in (
            lambda r: r["enc_spans"].pop(),
            lambda r: r["enc_spans"].append(copy.deepcopy(r["enc_spans"][0])),
            lambda r: r["enc_spans"].reverse(),
            lambda r: r["data"].__setitem__("a", "[REDACTED:other]"),
            lambda r: r.__setitem__("summary", "changed"),
            lambda r: r["enc_paths"].reverse(),
            lambda r: r.__setitem__("timestamp", r["timestamp"] + 1),
            lambda r: r.__setitem__("event_type", "other"),
            lambda r: r.__setitem__("project", "p"),
            lambda r: r.__setitem__("app_id", "x"),
        ):
            r = copy.deepcopy(rec)
            mutate(r)
            with pytest.raises(Exception):
                await store.reveal(r)
        assert (await store.reveal(rec))["data"] == {"a": TOKEN, "b": TOKEN2}
    finally:
        await store.close()


# ---------------------------------------------------------------- 12/14/15: public file, index


def test_damaged_public_file_does_not_stop_sealing(kw, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    (keys / kw.PUBLIC_KEY_FILE).write_text("{ damaged")
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "ready"
    assert s2.status()["public_key_file"] == "damaged"
    assert s2.wrap(_dek(2), "d2") == "hybrid"
    assert s2.get_dek("d1") == _dek(1)


def test_get_dek_does_not_rescan_every_log_per_call(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    for i in range(20):
        s.wrap(_dek(i), f"d{i}")
    s2 = kw.Sealer(keys)
    s2.open()
    s2.get_dek("d0")
    opens = {"n": 0}
    real = open

    def counting(*a, **k):
        opens["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr("builtins.open", counting)
    for i in range(20):
        assert s2.get_dek(f"d{i}") == _dek(i)
    assert opens["n"] <= 25  # incremental index, not a full parse of every log per reveal


def test_get_dek_rescans_once_on_a_miss(kw, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    reader = kw.Sealer(keys)
    reader.open()
    assert reader.get_dek("d1") == _dek(1)
    s.wrap(_dek(2), "d2")  # written by "another process" after the reader indexed
    assert reader.get_dek("d2") == _dek(2)


# ---------------------------------------------------------------- 13: keys never inside the archive


@pytest.mark.asyncio
async def test_keys_inside_the_archive_dir_refuse_sealing_but_archive_works(kw, tmp_path):
    store = ArchiveStore(
        archive_dir=tmp_path / "archive",
        index_path=tmp_path / "archive-index.db",
        keys_dir=tmp_path / "archive" / "keys",
    )
    await store.init()
    try:
        st = store.sealing_status()
        assert st["state"] == "unavailable" and st["reason"] == "keys_dir_in_archive"
        await store.record("conversation", {"c": "a " + TOKEN}, summary="s")
        rec = last_record(tmp_path / "archive")
        assert rec["sealing"] == "unavailable" and TOKEN not in json.dumps(rec)
        assert not (tmp_path / "archive" / "keys").exists()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_default_keys_dir_beside_the_index_when_the_index_is_outside(kw, tmp_path):
    store = ArchiveStore(archive_dir=tmp_path / "archive", index_path=tmp_path / "idx" / "i.db")
    await store.init()
    try:
        assert store.sealing_status()["state"] == "ready"
        await store.record("conversation", {"c": TOKEN}, summary="s")
        assert (tmp_path / "idx" / "keys" / "wraps").is_dir()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_scans_skip_only_wrap_logs_and_spool_files(kw, tmp_path):
    store = ArchiveStore(
        archive_dir=tmp_path / "archive", index_path=tmp_path / "archive-index.db",
        keys_dir=tmp_path / "archive" / "keys",
    )
    await store.init()
    try:
        await store.record("conversation", {"c": "plain"}, summary="s")
        stray = tmp_path / "archive" / "keys"
        (stray / "wraps").mkdir(parents=True)
        (stray / "wraps" / ("a" * 64 + ".jsonl")).write_text('{"seq": 99999}\n')
        (stray / "wraps" / "abc.jsonl").write_text("")
        (stray / "other.jsonl").write_text("")
        names = [p.name for p in store._iter_archive_files()]
        # only the names the keys code writes are skipped; any other name is archive data
        assert ("a" * 64 + ".jsonl") not in names and "other.jsonl" in names and "abc.jsonl" in names
    finally:
        await store.close()


# ---------------------------------------------------------------- guards added after mutation runs


def test_binary_open_flag_comes_from_os_at_import():
    import subprocess
    import sys

    code = (
        "import os; os.O_BINARY = os.O_CLOEXEC\n"
        "from taosmd import keywrap\n"
        "print(keywrap._BIN == os.O_CLOEXEC)"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": root})
    assert out.stdout.strip() == "True", out.stderr


@pytest.mark.asyncio
async def test_text_and_path_table_checks_fail_before_any_key_is_used(kw, tmp_path):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"c": TOKEN}, summary="s")
        rec = last_record(tmp_path / "archive")
        for mutate in (
            lambda r: r.__setitem__("summary", "changed"),
            lambda r: r["enc_paths"].append(["data", "c"]),
        ):
            r = copy.deepcopy(rec)
            mutate(r)
            with pytest.raises(kw.WrapError):
                await store.reveal(r)
    finally:
        await store.close()


def test_surrogates_inside_a_sealed_span_round_trip(kw):
    from taosmd import secret_spans
    from taosmd.secret_filter import SecretSpan

    text = "pre \ud800sec\udfffret post"
    sp = SecretSpan(start=4, end=len("pre \ud800sec\udfffret"), kind="k", replacement="[R]")
    args = dict(seq=1, app_id=None, agent_name="a", project=None, event_type="t", ts=1.0)
    red = "pre [R] post"
    out = secret_spans.seal_record(
        hits=[(["data", "c"], text, [sp])], summary="s", data={"c": red}, original_summary="s",
        original_data={"c": text}, dek=_dek(1), dek_id="d", line_key="l", **args
    )
    assert out["seal"]["lost"] == 0 and len(out["enc_spans"]) == 1
    event = {"seq": 1, "timestamp": 1.0, "event_type": "t", "agent_name": "a", "app_id": None, "project": None,
             "summary": "s", "data": {"c": red}, **out}
    back = secret_spans.open_record(event, lambda dek_id, line_key: _dek(1))
    assert back["data"]["c"] == text


def test_lock_wait_is_bounded_against_another_process(kw, monkeypatch, tmp_path):
    from ._seal_support import run_py

    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(0), "d0")
    hold = (
        "import sys, time\n"
        "from taosmd import keywrap\n"
        "with keywrap._KeysLock(sys.argv[1]):\n"
        "    print('held', flush=True)\n"
        "    time.sleep(3)\n"
    )
    monkeypatch.setattr(kw, "LOCK_TIMEOUT", 0.3)
    p = run_py(hold, str(keys), home=tmp_path / "home2")
    try:
        assert p.stdout.readline().strip() == "held"
        assert s.wrap(_dek(1), "d1") == "spool"
        assert s.reason == "lock_timeout"
    finally:
        p.communicate(timeout=60)


@pytest.mark.asyncio
async def test_key_work_runs_off_the_event_loop_deterministically(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    real = kw.Sealer.wrap
    ticked = threading.Event()
    seen = {}

    def waits_for_the_loop(self, *a, **k):
        seen["loop_alive"] = ticked.wait(5)  # only true if the loop keeps running while we work
        return real(self, *a, **k)

    monkeypatch.setattr(kw.Sealer, "wrap", waits_for_the_loop)

    async def ticker():
        await asyncio.sleep(0.01)
        ticked.set()

    try:
        await asyncio.gather(store.record("conversation", {"c": TOKEN}, summary="s"), ticker())
        assert seen["loop_alive"] is True
    finally:
        await store.close()


def test_rewrap_appends_at_most_one_batch_per_lock_hold(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=7)
    sizes = []
    real = kw._append_lines

    def spy(path, entries):
        if not path.name.startswith("spool-"):
            sizes.append(len(entries))
        return real(path, entries)

    monkeypatch.setattr(kw, "_append_lines", spy)
    h.rewrap_spool(batch=2)
    assert sizes and max(sizes) <= 2 and sum(sizes) == 7


def test_reveal_index_parses_each_log_once_not_per_call(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    for i in range(20):
        s.wrap(_dek(i), f"d{i}")
    reader = kw.Sealer(keys)
    reader.open()
    parsed = {"n": 0}
    real = kw._parse_lines

    def counting(raw):
        parsed["n"] += 1
        return real(raw)

    monkeypatch.setattr(kw, "_parse_lines", counting)
    for i in range(20):
        assert reader.get_dek(f"d{i}") == _dek(i)
    assert parsed["n"] <= 2


def test_a_stale_index_is_rebuilt_once_on_a_miss(kw, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    reader = kw.Sealer(keys)
    reader.open()
    real = reader._index.lookup
    calls = {"n": 0}

    def stale_once(path, dek_id):
        calls["n"] += 1
        return [] if calls["n"] == 1 else real(path, dek_id)

    reader._index.lookup = stale_once
    assert reader.get_dek("d1") == _dek(1)
