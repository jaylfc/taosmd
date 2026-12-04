"""Size bounds, directory layout, close/shutdown safety and key-identity rules
for sealed archive secrets. Bytes and operation counts only: no wall-clock bounds,
no hardware, no ranking, no hash().
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import threading
import time

import pytest

from taosmd.archive import ArchiveStore

from ._seal_support import TOKEN, TOKEN2, jsonl_lines, keywrap_module, last_record

OVERHEAD = 80_000  # the fixed part of the bound: at most 256 entries plus the header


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


# ------------------------------------------------------------------ N1: nested layouts


@pytest.mark.asyncio
@pytest.mark.parametrize("layout", ["archive_in_keys", "archive_under_data_keys", "keys_in_archive"])
async def test_nested_layouts_refuse_sealing_and_rebuild_keeps_the_index(kw, tmp_path, layout):
    if layout == "archive_in_keys":
        archive, keys, idx = tmp_path / "k" / "archive", tmp_path / "k", tmp_path / "idx.db"
    elif layout == "archive_under_data_keys":
        archive, keys, idx = tmp_path / "data" / "keys" / "archive", tmp_path / "data" / "keys", tmp_path / "data" / "i.db"
    else:
        archive, keys, idx = tmp_path / "archive", tmp_path / "archive" / "keys", tmp_path / "i.db"
    store = ArchiveStore(archive_dir=archive, index_path=idx, keys_dir=keys)
    await store.init()
    try:
        for i in range(6):
            await store.record("conversation", {"content": f"row {i}"}, summary=f"s{i}")
        before = (await store.stats())["total_events"]
        assert store.sealing_status()["reason"] == "keys_dir_in_archive"
        res = await store.rebuild()
        after = (await store.stats())["total_events"]
        assert before == 6 and after == 6 and res["indexed"] == 6
        assert (await store.stats())["active_files"] == 1
        n = len(store._iter_archive_files())
        assert n >= 1
        assert len(await store.search_fts("row")) > 0
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_skipped_names_are_only_wrap_logs_and_spool_files(kw, tmp_path):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"c": "x"}, summary="s")
        # a sibling directory that merely CALLS itself keys, holding an install key file,
        # is archive data like any other
        weird = tmp_path / "archive" / "keys"
        weird.mkdir()
        (weird / "install_key.json").write_text("{}")
        (weird / "day.jsonl").write_text("")
        names = [p.name for p in store._iter_archive_files()]
        assert "day.jsonl" in names
    finally:
        await store.close()


# ------------------------------------------------------------------ N2: line size by bytes


def _shapes():
    long_key = "k" * 55_000
    return {
        "long_key_256_leaves": {long_key: {f"l{i}": TOKEN for i in range(256)}},
        "bulk_1000_leaves_40k_key": {"k" * 40_000: {f"l{i}": f"v {TOKEN2}" for i in range(1000)}},
        "list_1500_leaves_38k_key": {"k" * 38_000: [f"x {TOKEN}" for _ in range(1500)]},
        "a2a_63k_body": {"from": "a", "body": ("m " + TOKEN + " ") * (63 * 1024 // (len(TOKEN) + 3)), "blocks": None},
        "a2a_blocks_list": {"from": "a", "blocks": [{"t": TOKEN2} for _ in range(900)], "body": "x"},
        "deep_dict": {"a": {"b": {"c": {"d": [TOKEN] * 40}}}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(_shapes()))
async def test_line_is_at_most_twice_the_input_plus_a_fixed_overhead(kw, tmp_path, name):
    data = _shapes()[name]
    size_in = len(json.dumps(data))
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", data, summary="s")
        line = jsonl_lines(tmp_path / "archive")[-1]
        assert len(line.encode()) <= 2 * size_in + OVERHEAD, (name, len(line), size_in)
        assert TOKEN not in line and TOKEN2 not in line
        back = await store.reveal(last_record(tmp_path / "archive"))
        assert back["data"] == data
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_path_table_never_exceeds_the_cap(kw, tmp_path):
    from taosmd import secret_spans

    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", _shapes()["long_key_256_leaves"], summary="s")
        rec = last_record(tmp_path / "archive")
        assert len(json.dumps(rec["enc_paths"])) <= secret_spans.PATH_TABLE_CAP
        assert [e["kind"] for e in rec["enc_spans"]] == ["tree"] and rec["enc_paths"] == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_summary_and_data_come_back_whole_from_a_tree_entry(kw, tmp_path):
    data = {"z": 1, "a": {"y": [TOKEN, 2.5, None, True], "x": "\ud800 plain"}, "k" * 40_000: TOKEN2}
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", data, summary="sum " + TOKEN)
        rec = last_record(tmp_path / "archive")
        assert rec["enc_spans"][0]["kind"] == "tree"
        back = await store.reveal(rec)
        assert back["data"] == data and back["summary"] == "sum " + TOKEN
        assert list(back["data"]) == list(data)  # order restored
    finally:
        await store.close()


# ------------------------------------------------------------------ N3: close, executor, transaction


@pytest.mark.asyncio
async def test_close_during_a_wrap_does_not_lose_the_record(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    real = kw.Sealer.wrap

    def slow(self, *a, **k):
        time.sleep(0.4)
        return real(self, *a, **k)

    monkeypatch.setattr(kw.Sealer, "wrap", slow)
    t = asyncio.ensure_future(store.record("conversation", {"c": TOKEN}, summary="s"))
    await asyncio.sleep(0.1)
    await store.close()  # must wait for the record, not pull the connection away
    assert await t > 0
    assert len(jsonl_lines(tmp_path / "archive")) == 1


@pytest.mark.asyncio
async def test_executor_shutdown_still_writes_the_record(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()

    async def dead(*a, **k):
        raise RuntimeError("Executor shutdown has been called")

    monkeypatch.setattr(asyncio, "to_thread", dead)
    try:
        assert await store.record("conversation", {"c": TOKEN}, summary="s") > 0
        rec = last_record(tmp_path / "archive")
        assert TOKEN not in json.dumps(rec)
        assert "enc_spans" in rec or rec.get("sealing") == "unavailable"
    finally:
        monkeypatch.undo()
        await store.close()


@pytest.mark.asyncio
async def test_a_transaction_opened_during_the_wrap_does_not_lose_the_record(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    real = asyncio.to_thread

    async def with_open_transaction(fn, *a, **k):
        out = await real(fn, *a, **k)
        store._conn.execute("BEGIN")  # another coroutine left one open across the await
        return out

    monkeypatch.setattr(asyncio, "to_thread", with_open_transaction)
    try:
        assert await store.record("conversation", {"c": TOKEN}, summary="s") > 0
        assert len(jsonl_lines(tmp_path / "archive")) == 1
    finally:
        monkeypatch.undo()
        await store.close()


# ------------------------------------------------------------------ N4: sticky failures, identity


def test_failed_round_trip_is_sticky_through_the_cached_key(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")

    class Broken:
        def encrypt(self, *a, **k):
            return b"x" * 1168

        def decrypt(self, *a, **k):
            return b"nope"

    with monkeypatch.context() as m:
        m.setattr(kw, "_suite", lambda: Broken())
        s2 = kw.Sealer(keys)
        s2.open()
    assert s2.state == "spooled" and s2.reason == "roundtrip_failed"
    for i in range(3):
        s2._hybrid_retry_at = 0.0
        assert s2.wrap(_dek(10 + i), f"n{i}") == "spool"
        assert s2.state == "spooled" and s2.reason == "roundtrip_failed"
    logs = sorted(p.name for p in (keys / "wraps").glob("*.jsonl") if not p.name.startswith("spool-"))
    assert len(logs) == 1


def test_a_damaged_private_seed_never_becomes_a_new_identity(kw, tmp_path):
    import base64

    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    first = sorted(p.name for p in (keys / "wraps").glob("*.jsonl"))
    priv = json.loads((keys / kw.PRIVATE_KEY_FILE).read_text())
    seed = bytearray(base64.b64decode(priv["mlkem768_seed"]))
    seed[0] ^= 1
    priv["mlkem768_seed"] = base64.b64encode(bytes(seed)).decode()
    (keys / kw.PRIVATE_KEY_FILE).write_text(json.dumps(priv))
    (keys / kw.PUBLIC_KEY_FILE).unlink()
    damaged = (keys / kw.PRIVATE_KEY_FILE).read_bytes()
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "spooled" and s2.reason == "roundtrip_failed"
    assert s2.wrap(_dek(2), "d2") == "spool"
    assert s2.status()["reveal"] is False
    assert sorted(p.name for p in (keys / "wraps").glob("*.jsonl") if not p.name.startswith("spool-")) == first
    assert (keys / kw.PRIVATE_KEY_FILE).read_bytes() == damaged  # nothing minted or replaced
    assert not (keys / kw.PUBLIC_KEY_FILE).exists()


# ------------------------------------------------------------------ N5: no delete without a verified entry


@pytest.mark.parametrize("how", ["empty", "missing", "other_kid"])
def test_a_spool_key_is_kept_unless_an_entry_naming_it_was_verified(kw, monkeypatch, tmp_path, how):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=2)
    (log,) = _spool_logs(keys)
    saved = log.read_bytes()
    if how == "empty":
        log.write_bytes(b"")
    elif how == "missing":
        log.unlink()
    else:
        entries = [json.loads(x) for x in saved.splitlines()]
        for e in entries:
            e["kid"] = "0" * 16
        log.write_text("".join(json.dumps(e) + "\n" for e in entries))
    rep = h.rewrap_spool()
    assert rep["files_removed"] == 0
    assert list((keys / "spool").glob("*.key")), how
    if how != "other_kid":
        log.write_bytes(saved)  # restored from backup: both open
        for i in range(2):
            assert kw.Sealer(keys).get_dek(f"d{i}") == _dek(i)


# ------------------------------------------------------------------ N6: every entry field is bound


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value", [
    ("replacement", ""), ("replacement", "[REDACTED:anthropic_key] is NOT"), ("z", 1), ("p", 0),
    ("start", 3), ("end", 99), ("kind", "x"),
])
async def test_every_entry_field_is_authenticated(kw, tmp_path, field, value):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"c": "a " + TOKEN + " b"}, summary="s")
        rec = last_record(tmp_path / "archive")
        e = rec["enc_spans"][0]
        if e[field] == value:
            pytest.skip("same value")
        e[field] = value
        with pytest.raises(Exception):
            await store.reveal(rec)
    finally:
        await store.close()


# ------------------------------------------------------------------ N7: fork, verify, lock waits


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_gets_the_locks(kw, tmp_path):
    keys = tmp_path / "keys"
    kw.Sealer(keys).open()
    held, go, done = threading.Event(), threading.Event(), threading.Event()

    def holder():
        with kw._KeysLock(keys):
            held.set()
            go.wait(10)
        done.set()

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    pid = os.fork()
    if pid == 0:  # child: the holder thread does not exist here
        code = 1
        try:
            time.sleep(0.5)  # the parent's thread has released the file lock by now
            kw.LOCK_TIMEOUT = 0.5
            with kw._KeysLock(keys):
                code = 0
        except BaseException:
            code = 1
        finally:
            os._exit(code)
    go.set()
    done.wait(5)
    t.join()
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


def test_rewrap_verify_does_not_hold_the_spool_lock(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=6)
    real = h._opens_to
    seen = []

    def probing(idx, dek_id, dek):
        result = {}

        def try_lock():
            try:
                with kw._KeysLock(keys, "spool", timeout=0.2):
                    result["ok"] = True
            except kw.LockTimeout:
                result["ok"] = False

        t = threading.Thread(target=try_lock)
        t.start()
        t.join()
        seen.append(result["ok"])
        return real(idx, dek_id, dek)

    monkeypatch.setattr(h, "_opens_to", probing)
    h.rewrap_spool(batch=2)
    assert seen and all(seen)


def test_spool_lock_timeout_is_retried_before_redacting(kw, monkeypatch, tmp_path):
    monkeypatch.setattr(kw, "_mlkem_supported", lambda: False)
    monkeypatch.setattr(kw, "LOCK_TIMEOUT", 0.2)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    held, release = threading.Event(), threading.Event()

    def holder():
        with kw._KeysLock(keys, "spool"):
            held.set()
            release.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    threading.Timer(0.3, release.set).start()
    try:
        assert s.wrap(_dek(1), "d1") == "spool"
        assert s.counts["lock_waits"] >= 1 and s.counts["lock_redacted"] == 0
    finally:
        release.set()
        t.join()


def test_a_permanently_held_lock_ends_in_redaction_and_is_reported(kw, monkeypatch, tmp_path):
    monkeypatch.setattr(kw, "_mlkem_supported", lambda: False)
    monkeypatch.setattr(kw, "LOCK_TIMEOUT", 0.1)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    held, release = threading.Event(), threading.Event()

    def holder():
        with kw._KeysLock(keys, "spool"):
            held.set()
            release.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    try:
        with pytest.raises(kw.SealingUnavailable):
            s.wrap(_dek(1), "d1")
        st = s.status()
        assert st["counts"]["lock_redacted"] == 1 and st["counts"]["lock_waits"] == kw.SPOOL_LOCK_TRIES
    finally:
        release.set()
        t.join()


# ------------------------------------------------------------------ N8: the index holds offsets


def test_reveal_index_holds_offsets_not_entries(kw, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    for i in range(300):
        s.wrap(_dek(i), f"d{i}")
    r = kw.Sealer(keys)
    r.open()
    for i in range(300):
        assert r.get_dek(f"d{i}") == _dek(i)
    assert r._index.entries_held() == 300
    for rec in r._index._files.values():
        for refs in rec[2].values():
            assert all(isinstance(x, tuple) and all(isinstance(v, int) for v in x) for x in refs)


# ------------------------------------------------------------------ N9: init cost and background re-wrap


@pytest.mark.asyncio
async def test_init_and_scans_make_a_constant_number_of_path_resolutions(kw, monkeypatch, tmp_path):
    arch = tmp_path / "archive"
    arch.mkdir()
    for i in range(400):
        (arch / f"2020-01-{i:04d}.jsonl").write_text(json.dumps({"seq": i + 1}) + "\n")
    calls = {"n": 0}
    real = os.path.realpath

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(os.path, "realpath", counting)
    store = _store(tmp_path)
    await store.init()
    try:
        store._iter_archive_files()
        assert calls["n"] <= 12, calls["n"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_init_returns_before_the_rewrap_and_close_waits_for_it(kw, monkeypatch, tmp_path):
    _spool_some(kw, monkeypatch, tmp_path / "keys", n=2)
    gate = threading.Event()
    real = kw.Sealer.rewrap_iter

    def gated(self, batch=None):
        gate.wait(10)
        yield from real(self, batch)

    monkeypatch.setattr(kw.Sealer, "rewrap_iter", gated)
    store = _store(tmp_path)
    await store.init()
    assert store._rewrap_task is not None and not store._rewrap_task.done()
    closer = asyncio.ensure_future(store.close())
    await asyncio.sleep(0.1)
    assert not closer.done()  # close waits for the task
    gate.set()
    await closer
    assert store._rewrap_task is None


# ------------------------------------------------------------------ N10: deep records


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [400, 900])
async def test_deep_records_seal_and_reveal(kw, tmp_path, depth):
    node = {"leaf": "x " + TOKEN}
    for _ in range(depth):
        node = {"n": node}
    data = copy.deepcopy(node) if depth < 300 else node
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", data, summary="s")
        rec = json.loads(jsonl_lines(tmp_path / "archive")[-1])
        back = await store.reveal(rec)
        cur = back["data"]
        for _ in range(depth):
            cur = cur["n"]
        assert cur["leaf"] == "x " + TOKEN
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_reveal_does_not_change_the_callers_event(kw, tmp_path):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"a": [{"b": TOKEN}], "c": "plain"}, summary="s")
        rec = last_record(tmp_path / "archive")
        snap = copy.deepcopy(rec)
        back = await store.reveal(rec)
        assert rec == snap
        assert back["data"]["a"][0]["b"] == TOKEN and rec["data"]["a"][0]["b"] != TOKEN
    finally:
        await store.close()


# ------------------------------------------------------------------ old 10: retry after unwritable


@pytest.mark.skipif(os.name != "posix" or os.getuid() == 0, reason="needs a non-root posix user")
def test_hybrid_is_retried_after_the_keys_dir_is_fixed(kw, tmp_path):
    parent = tmp_path / "ro"
    parent.mkdir()
    parent.chmod(0o500)
    try:
        s = kw.Sealer(parent / "keys")
        s.open()
        assert s.state == "unavailable" and s.reason == "keys_dir_unwritable"
        with pytest.raises(kw.SealingUnavailable):
            s.wrap(_dek(1), "d1")
    finally:
        parent.chmod(0o700)
    s._hybrid_retry_at = 0.0
    assert s.wrap(_dek(2), "d2") == "hybrid"
    assert s.state == "ready" and s.reason is None


# ------------------------------------------------------------------ tree entry details


@pytest.mark.asyncio
async def test_tree_entry_is_compressed_when_that_helps(kw, tmp_path):
    store = _store(tmp_path)
    await store.init()
    try:
        data = {"k" * 40_000: ["t " + TOKEN] * 600}
        await store.record("conversation", data, summary="s")
        rec = last_record(tmp_path / "archive")
        e = rec["enc_spans"][0]
        assert e["kind"] == "tree" and e["z"] == 1
        assert len(e["ct"]) < len(json.dumps(data)) // 4
        assert (await store.reveal(rec))["data"] == data
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_a_tree_entry_that_inflates_past_the_bound_is_refused(kw, monkeypatch, tmp_path):
    from taosmd import secret_spans

    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"k" * 40_000: ["t " + TOKEN] * 600}, summary="s")
        rec = last_record(tmp_path / "archive")
        monkeypatch.setattr(secret_spans, "MAX_PLAIN", 1000)
        with pytest.raises(kw.WrapError, match="too large"):
            await store.reveal(rec)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_a_record_can_only_carry_one_entry_kind(kw, tmp_path):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"k" * 40_000: ["t " + TOKEN] * 600}, summary="s")
        rec = last_record(tmp_path / "archive")
        rec["enc_spans"].append(copy.deepcopy(rec["enc_spans"][0]))
        rec["seal"]["n"] = 2
        with pytest.raises(Exception):
            await store.reveal(rec)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_mixed_span_and_tree_entries_are_refused_even_when_authentic(kw):
    import hashlib

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from taosmd import secret_spans as ss

    dek = _dek(7)
    red = {"c": "a [R] b"}
    paths = [["data", "c"]]
    seal = {"v": 1, "alg": "A256GCM", "line_key": "l", "dek_id": "d", "n": 2, "lost": 0,
            "tree": ss.tree_digest("s", red), "paths": hashlib.sha256(ss.canonical(paths)).hexdigest()}
    base = {"seq": 1, "timestamp": 1.0, "event_type": "t", "agent_name": "a", "app_id": None, "project": None}
    header = ss._header(seal, 1, None, "a", None, "t", 1.0)
    # the tree carries the placeholder too, so a span applied on top of it would still "fit"
    tree = json.dumps({"summary": "s", "data": {"c": "a [R] b"}}, separators=(",", ":")).encode()
    aead = AESGCM(dek)
    import base64

    def entry(i, p, start, end, kind, repl, pt):
        nonce = os.urandom(12)
        ct = aead.encrypt(nonce, pt, ss._entry_aad(header, i, p, start, end, kind, repl, 0))
        return {"p": p, "start": start, "end": end, "kind": kind, "replacement": repl, "z": 0,
                "nonce": base64.b64encode(nonce).decode(), "ct": base64.b64encode(ct).decode()}

    event = {**base, "summary": "s", "data": red, "secret_schema": 2, "seal": seal, "enc_paths": paths,
             "enc_spans": [entry(0, 0, 2, 8, "k", "[R]", b"SECRET"), entry(1, -1, 0, len(tree), "tree", "", tree)]}
    with pytest.raises(kw.WrapError):
        ss.open_record(event, lambda dek_id, line_key: dek)
    event["enc_spans"] = event["enc_spans"][:1]  # control: the same material without the tree entry opens
    event["seal"] = dict(seal, n=1)
    header = ss._header(event["seal"], 1, None, "a", None, "t", 1.0)
    event["enc_spans"] = [entry(0, 0, 2, 8, "k", "[R]", b"SECRET")]
    assert ss.open_record(event, lambda dek_id, line_key: dek)["data"]["c"] == "a SECRET b"


@pytest.mark.asyncio
async def test_a_path_table_over_64k_seals_one_tree_even_for_a_large_input(kw, tmp_path):
    from taosmd import secret_spans

    big = "word " * 20_000
    data = {"k" * 40_000: {"a": big + TOKEN, "b": big + TOKEN2}}
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", data, summary="s")
        rec = last_record(tmp_path / "archive")
        table = len(secret_spans.canonical([["data", "k" * 40_000, "a"], ["data", "k" * 40_000, "b"]]))
        assert table > secret_spans.PATH_TABLE_CAP and table < len(json.dumps(data)) // 2
        assert [e["kind"] for e in rec["enc_spans"]] == ["tree"]
    finally:
        await store.close()


def test_an_entry_that_names_another_spool_key_does_not_verify_its_file(kw, monkeypatch, tmp_path):
    monkeypatch.setattr(kw, "SPOOL_ROTATE_AT", 1)
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=2)
    a, b = _spool_logs(keys)
    a.write_bytes(b.read_bytes())  # file A now holds only an entry made under key B
    h.rewrap_spool()
    assert a.exists()
    kids = {p.stem for p in (keys / "spool").glob("*.key")}
    assert a.name[len("spool-"):-len(".jsonl")] in kids  # key A is kept


def test_a_failed_round_trip_after_a_key_change_is_remembered(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    priv = keys / kw.PRIVATE_KEY_FILE
    priv.write_bytes(priv.read_bytes() + b"\n")  # the key file changed under a running process

    class Broken:
        def encrypt(self, *a, **k):
            return b"x" * 1168

        def decrypt(self, *a, **k):
            return b"nope"

    with monkeypatch.context() as m:
        m.setattr(kw, "_suite", lambda: Broken())
        s._hybrid_retry_at = 0.0
        assert s.wrap(_dek(2), "d2") == "spool"
    s._hybrid_retry_at = 0.0
    assert s.wrap(_dek(3), "d3") == "spool" and s.reason == "roundtrip_failed"


def test_a_log_that_grows_after_verification_is_not_deleted(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=2)
    (log,) = _spool_logs(keys)
    real = h._opens_to
    state = {"n": 0}

    def growing(idx, dek_id, dek):
        state["n"] += 1
        if state["n"] == 1:  # during the verify of the first pass
            pass
        if state["n"] == 2:
            with open(log, "ab") as f:
                f.write(b"\n")  # something appended to the closed file after it was read
        return real(idx, dek_id, dek)

    # count only the verify-phase calls: the append phase also calls _opens_to
    monkeypatch.setattr(h, "_opens_to", growing)
    h.rewrap_spool(batch=100)
    assert log.exists() and list((keys / "spool").glob("*.key"))


@pytest.mark.asyncio
async def test_close_waits_for_the_background_rewrap_task(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    release = asyncio.Event()

    async def slow_rewrap():
        await release.wait()
        return {}

    await store.init()
    monkeypatch.setattr(store, "rewrap_spool", slow_rewrap)
    store._rewrap_task = asyncio.ensure_future(store._background_rewrap())
    closer = asyncio.ensure_future(store.close())
    await asyncio.sleep(0.1)
    assert not closer.done()
    release.set()
    await closer


def test_the_reveal_index_parses_each_line_once_not_per_lookup(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    for i in range(20):
        s.wrap(_dek(i), f"d{i}")
    r = kw.Sealer(keys)
    r.open()
    calls = {"n": 0}
    real = json.loads

    class J:
        dumps = staticmethod(json.dumps)

        @staticmethod
        def loads(*a, **k):
            calls["n"] += 1
            return real(*a, **k)

    monkeypatch.setattr(kw, "json", J)
    for i in range(20):
        assert r.get_dek(f"d{i}") == _dek(i)
    assert calls["n"] <= 60, calls["n"]  # about 2 per entry; a rescan per lookup would be ~400


@pytest.mark.asyncio
async def test_entries_cannot_be_pointed_at_another_leaf_of_the_same_shape(kw, tmp_path):
    other = "sk-ant-api03-" + "B" * 40  # same kind and length as TOKEN: only p tells the entries apart
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"a": "x " + TOKEN, "b": "x " + other}, summary="s")
        rec = last_record(tmp_path / "archive")
        assert [e["p"] for e in rec["enc_spans"]] == [0, 1]
        rec["enc_spans"][0]["p"], rec["enc_spans"][1]["p"] = 1, 0
        with pytest.raises(Exception):
            await store.reveal(rec)
    finally:
        await store.close()
