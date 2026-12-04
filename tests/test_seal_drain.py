"""A large spool: the drain time limits hold and every open and close makes progress."""

from __future__ import annotations

import asyncio
import base64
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
