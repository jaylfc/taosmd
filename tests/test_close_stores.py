"""Tests for taosmd.close_stores(), the public release of the cached stores."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading

import pytest

import taosmd
from taosmd import api as taosmd_api
from taosmd.vector_memory import VectorMemory

DB_FILES = (
    "archive-index.db",
    "vector-memory.db",
    "knowledge-graph.db",
    "claims.db",
    "a2a-mentions.db",
    "a2a-receipts.db",
)
# Only a deadlock takes this long; opening stores can take seconds on a busy disk.
_STUCK_S = 60
TEXT = "Jay keeps the green tea in the second drawer."


@pytest.fixture(autouse=True)
def clean_cache(monkeypatch):
    """A fresh cache and lock per test, and an embedder that needs no model.

    The embedder really suspends, so a running search or ingest yields to the
    event loop the way it does with a remote embed server. The lock is replaced
    because an asyncio.Lock stays bound to the loop that first contended it.
    """

    async def _embed(self, text: str, task: str = "search_document") -> list[float]:
        await asyncio.sleep(0.001)
        return [b / 255.0 for b in hashlib.sha256(text.encode("utf-8")).digest()[:8]]

    monkeypatch.setattr(VectorMemory, "embed", _embed)
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    monkeypatch.setattr(taosmd_api, "_closing", [])
    monkeypatch.setattr(taosmd_api, "_stores_lock", asyncio.Lock())


def _locked_files(data_dir) -> list[str]:
    """The store databases some other connection still holds open."""
    held = []
    for name in DB_FILES:
        conn = sqlite3.connect(data_dir / name, timeout=0)
        try:
            conn.execute("PRAGMA locking_mode=EXCLUSIVE")
            conn.execute("BEGIN EXCLUSIVE")
            conn.rollback()
        except sqlite3.OperationalError as exc:
            assert "locked" in str(exc) or "busy" in str(exc), exc
            held.append(name)
        finally:
            conn.close()
    return held


async def _ingest(data_dir):
    await taosmd.ingest(TEXT, agent="a", data_dir=data_dir)


async def _search(data_dir):
    return await taosmd.search("green tea", agent="a", data_dir=data_dir)


def _texts(hits) -> list[str]:
    return [hit["text"] for hit in hits]


def test_close_releases_every_sqlite_file(tmp_path):
    async def run():
        await _ingest(tmp_path)
        assert await _search(tmp_path)
        assert _locked_files(tmp_path) == list(DB_FILES)
        await taosmd.close_stores(tmp_path)
        assert _locked_files(tmp_path) == []

    asyncio.run(run())


def test_close_counts_once_then_zero(tmp_path):
    async def run():
        await _search(tmp_path / "d")
        assert await taosmd.close_stores(tmp_path / "d") == 1
        assert await taosmd.close_stores(tmp_path / "d") == 0
        assert await taosmd.close_stores(tmp_path / "never") == 0
        assert await taosmd.close_stores() == 0
        assert not (tmp_path / "never").exists()

    asyncio.run(run())


def test_data_dir_is_resolved_like_the_other_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(tmp_path / "env"))

    async def run():
        await taosmd.search("tea", agent="a")
        assert await taosmd.close_stores(f"{tmp_path / 'env'}/") == 1
        await taosmd.search("tea", agent="a")
        assert await taosmd.close_stores() == 1

    asyncio.run(run())


def test_search_reopens_with_the_same_results(tmp_path):
    async def run():
        await _ingest(tmp_path)
        before = _texts(await _search(tmp_path))
        assert before
        assert await taosmd.close_stores(tmp_path) == 1
        assert _texts(await _search(tmp_path)) == before
        answer = await taosmd.answer_context(
            "green tea", agent="a", data_dir=tmp_path, budget_tokens=500
        )
        assert "second drawer" in answer["context"]
        assert await taosmd.close_stores(tmp_path) == 1

    asyncio.run(run())


def test_close_all_data_dirs(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"

    async def run():
        await _search(one)
        await _search(two)
        assert await taosmd.close_stores(None) == 2
        assert _locked_files(one) == []
        assert _locked_files(two) == []

    asyncio.run(run())


def test_close_and_search_together(tmp_path):
    async def run():
        await _ingest(tmp_path)
        expected = _texts(await _search(tmp_path))
        for i in range(50):
            calls = [taosmd.close_stores(tmp_path), _search(tmp_path)]
            # Both orders: close first, and close while a search is running.
            if i % 2:
                calls.reverse()
            results = await asyncio.gather(*calls)
            hits = results[0] if i % 2 else results[1]
            assert _texts(hits) == expected
        await taosmd.close_stores(tmp_path)
        assert _locked_files(tmp_path) == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "operation",
    [
        _search,
        _ingest,
        lambda d: taosmd.ingest_batch(
            [{"text": TEXT, "source_id": "s1"}], agent="a", data_dir=d
        ),
        lambda d: taosmd.answer_context(
            "green tea", agent="a", data_dir=d, budget_tokens=500
        ),
    ],
    ids=["search", "ingest", "ingest_batch", "answer_context"],
)
def test_close_waits_for_a_running_call(tmp_path, monkeypatch, operation):
    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        fake = VectorMemory.embed

        async def _gated(self, text, task="search_document"):
            started.set()
            await release.wait()
            return await fake(self, text, task)

        # Something to search, so the running search reaches the embedder. The
        # session fields make answer_context go back to the stores afterwards.
        await taosmd.ingest(
            {"content": TEXT, "session_id": "s", "turn_index": 0},
            agent="a",
            data_dir=tmp_path,
        )
        monkeypatch.setattr(VectorMemory, "embed", _gated)
        running = asyncio.create_task(operation(tmp_path))
        await started.wait()
        closing = asyncio.create_task(taosmd.close_stores(tmp_path))
        await asyncio.sleep(0.05)
        assert not closing.done()
        release.set()
        await running
        assert await closing == 1
        assert _locked_files(tmp_path) == []

    asyncio.run(run())


def test_cancelled_wait_closes_nothing(tmp_path, monkeypatch):
    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        fake = VectorMemory.embed

        async def _gated(self, text, task="search_document"):
            started.set()
            await release.wait()
            return await fake(self, text, task)

        await _ingest(tmp_path)
        monkeypatch.setattr(VectorMemory, "embed", _gated)
        running = asyncio.create_task(_search(tmp_path))
        await started.wait()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(taosmd.close_stores(tmp_path), 0.05)
        release.set()
        assert await running
        assert await taosmd.close_stores(tmp_path) == 1
        assert _locked_files(tmp_path) == []

    asyncio.run(run())


def test_one_failing_close_does_not_stop_the_others(tmp_path):
    async def run():
        await _search(tmp_path)
        stores = await taosmd_api._ensure_stores(tmp_path)
        vector_close = stores["vector"].close

        async def _boom():
            await vector_close()
            raise RuntimeError("boom")

        stores["vector"].close = _boom
        with pytest.raises(RuntimeError, match="boom"):
            await taosmd.close_stores(tmp_path)
        assert _locked_files(tmp_path) == []
        assert await taosmd.close_stores(tmp_path) == 0

    asyncio.run(run())


def test_wrong_thread_is_refused_and_nothing_is_closed(tmp_path):
    async def run():
        await _search(tmp_path)

    asyncio.run(run())
    errors: list[BaseException] = []

    def _close_elsewhere():
        try:
            asyncio.run(taosmd.close_stores(tmp_path))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_close_elsewhere)
    thread.start()
    thread.join()
    assert [type(e) for e in errors] == [RuntimeError]
    assert _locked_files(tmp_path) == list(DB_FILES)
    assert asyncio.run(taosmd.close_stores(tmp_path)) == 1


def test_remote_server_configured_returns_zero(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"server_url": "http://memory.invalid:7900"})
    )
    assert asyncio.run(taosmd.close_stores(tmp_path)) == 0
    assert asyncio.run(taosmd.close_stores()) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["config.json"]


def _gate_embedder(monkeypatch):
    """Make every embed call wait; returns (started, release) events."""
    started, release = asyncio.Event(), asyncio.Event()
    fake = VectorMemory.embed

    async def _gated(self, text, task="search_document"):
        started.set()
        await release.wait()
        return await fake(self, text, task)

    monkeypatch.setattr(VectorMemory, "embed", _gated)
    return started, release


@pytest.mark.parametrize("child_dir", ["same", "other"])
@pytest.mark.parametrize("child_starts", ["before-parent-ends", "after-parent-ends"])
def test_close_waits_for_a_child_task_that_outlives_its_parent(
    tmp_path, monkeypatch, child_dir, child_starts
):
    parent_dir = tmp_path / "same"
    target = tmp_path / child_dir

    async def run():
        await _ingest(parent_dir)
        await _ingest(target)
        started, release = _gate_embedder(monkeypatch)

        @taosmd_api._holds_stores
        async def _parent():
            await taosmd_api._ensure_stores(parent_dir)
            child = asyncio.create_task(_search(target))
            if child_starts == "before-parent-ends":
                await started.wait()
            return child

        child = await _parent()
        await started.wait()
        closing = asyncio.create_task(taosmd.close_stores(target))
        await asyncio.sleep(0.05)
        assert not closing.done()
        release.set()
        assert await child
        assert await asyncio.wait_for(closing, _STUCK_S) == 1
        assert _locked_files(target) == []

    asyncio.run(run())


def test_close_does_not_deadlock_with_a_child_the_parent_waits_for(tmp_path):
    async def run():
        await _ingest(tmp_path)

        @taosmd_api._holds_stores
        async def _parent():
            await taosmd_api._ensure_stores(tmp_path)
            closing = asyncio.create_task(taosmd.close_stores(tmp_path))
            await asyncio.sleep(0.02)
            assert await asyncio.create_task(_search(tmp_path))
            return closing

        closing = await asyncio.wait_for(_parent(), _STUCK_S)
        assert await asyncio.wait_for(closing, _STUCK_S) == 1

    asyncio.run(run())


def test_answer_context_keeps_its_data_dir_when_the_environment_changes(
    tmp_path, monkeypatch
):
    one, two = tmp_path / "one", tmp_path / "two"
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(one))

    async def run():
        await taosmd.ingest(
            {"content": TEXT, "session_id": "s", "turn_index": 0}, agent="a"
        )
        started, release = _gate_embedder(monkeypatch)
        running = asyncio.create_task(
            taosmd.answer_context("green tea", agent="a", budget_tokens=500)
        )
        await started.wait()
        monkeypatch.setenv("TAOSMD_DATA_DIR", str(two))
        closing = asyncio.create_task(taosmd.close_stores(one))
        await asyncio.sleep(0.05)
        release.set()
        answer = await asyncio.wait_for(running, _STUCK_S)
        assert "second drawer" in answer["context"]
        assert await asyncio.wait_for(closing, _STUCK_S) == 1
        assert not two.exists()

    asyncio.run(run())


@pytest.mark.parametrize("in_child", [False, True], ids=["itself", "child-task"])
def test_a_running_call_can_open_a_second_data_dir_during_a_close(tmp_path, in_child):
    one, two = tmp_path / "one", tmp_path / "two"

    async def run():
        @taosmd_api._holds_stores
        async def _call():
            await taosmd_api._ensure_stores(one)
            closing = asyncio.create_task(taosmd.close_stores(one))
            await asyncio.sleep(0.02)
            if in_child:
                await asyncio.create_task(_search(two))
            else:
                await taosmd_api._ensure_stores(two)
            return closing

        closing = await asyncio.wait_for(_call(), _STUCK_S)
        assert await asyncio.wait_for(closing, _STUCK_S) == 1
        assert _locked_files(one) == []
        assert await taosmd.close_stores(two) == 1

    asyncio.run(run())


def test_close_all_lets_two_calls_use_each_others_data_dir(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"

    async def run():
        closing = []

        @taosmd_api._holds_stores
        async def _call(first, second):
            mine = await taosmd_api._ensure_stores(first)
            theirs = taosmd_api._stores_cache
            while len(theirs) < 2 and not closing:
                await asyncio.sleep(0.001)
            if not closing:
                closing.append(asyncio.create_task(taosmd.close_stores()))
            await asyncio.sleep(0.02)
            other = await taosmd_api._ensure_stores(second)
            # Still usable, and still the same stores for both calls.
            assert await other["archive"].query(limit=1) == []
            return mine, other

        a, b = await asyncio.wait_for(
            asyncio.gather(_call(one, two), _call(two, one)), _STUCK_S
        )
        assert a[0] is b[1] and a[1] is b[0]
        assert await asyncio.wait_for(closing[0], _STUCK_S) == 2
        assert _locked_files(one) == _locked_files(two) == []

    asyncio.run(run())


@pytest.mark.parametrize("alias", [False, True], ids=["same-path", "symlink"])
def test_a_new_call_reopens_only_after_the_close(tmp_path, monkeypatch, alias):
    real, other = tmp_path / "real", tmp_path / "other"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)

    async def run():
        await _ingest(real)
        first = taosmd_api._stores_cache[str(real)]
        started, release = _gate_embedder(monkeypatch)
        running = asyncio.create_task(_search(real))
        await started.wait()
        closing = asyncio.create_task(taosmd.close_stores(real))
        await asyncio.sleep(0.02)

        # A second set of stores must not open beside the first.
        late = asyncio.create_task(taosmd_api._ensure_stores(link if alias else real))
        await asyncio.sleep(0.05)
        assert not late.done() and not closing.done()
        # Another data dir is not held up.
        await asyncio.wait_for(taosmd_api._ensure_stores(other), _STUCK_S)

        release.set()
        assert await running
        assert await asyncio.wait_for(closing, _STUCK_S) == 1
        assert await asyncio.wait_for(late, _STUCK_S) is not first
        assert await taosmd.close_stores() == 2
        assert _locked_files(real) == []

    asyncio.run(run())


def test_a_second_close_returns_only_when_the_files_are_free(tmp_path, monkeypatch):
    async def run():
        await _ingest(tmp_path)
        started, release = _gate_embedder(monkeypatch)
        running = asyncio.create_task(_search(tmp_path))
        await started.wait()
        first = asyncio.create_task(taosmd.close_stores(tmp_path))
        await asyncio.sleep(0.02)
        second = asyncio.create_task(taosmd.close_stores(tmp_path))
        await asyncio.sleep(0.02)
        # The first one gives up, so the second has to do the work.
        first.cancel()
        await asyncio.sleep(0.02)
        assert not second.done()
        release.set()
        assert await running
        assert await asyncio.wait_for(second, _STUCK_S) == 1
        assert _locked_files(tmp_path) == []

    asyncio.run(run())


@pytest.mark.parametrize("ask_for", ["absolute", "relative"])
def test_a_relative_data_dir_is_closed_after_a_chdir(tmp_path, monkeypatch, ask_for):
    data, elsewhere = tmp_path / "data", tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)

    async def run():
        await _search("data")
        monkeypatch.chdir(elsewhere)
        assert await taosmd.close_stores(data if ask_for == "absolute" else "data") == 1
        assert _locked_files(data) == []

    asyncio.run(run())


def test_a_wrong_thread_is_refused_while_a_close_waits(tmp_path, monkeypatch):
    """A close call on a thread that did not open the stores does not wait.

    It gets the same RuntimeError as one that finds nothing open, and the
    operation on the opening thread still closes the stores when it ends.
    """

    async def _open_and_start():
        await _ingest(tmp_path)
        started, release = _gate_embedder(monkeypatch)
        running = asyncio.create_task(_search(tmp_path))
        await started.wait()
        closing = asyncio.create_task(taosmd.close_stores(tmp_path))
        await asyncio.sleep(0.05)
        assert not closing.done()
        return running, closing, release

    errors: list[BaseException] = []

    def _call_elsewhere():
        try:
            asyncio.run(taosmd.close_stores(tmp_path))
        except BaseException as exc:
            errors.append(exc)

    async def _main():
        running, closing, release = await _open_and_start()
        wrong = threading.Thread(target=_call_elsewhere, daemon=True)
        wrong.start()
        await asyncio.to_thread(wrong.join, 10)
        assert not wrong.is_alive()
        # The wrong thread returned on its own: nothing it owns waited, and
        # the opening thread's close still finishes when the search does.
        assert not closing.done()
        release.set()
        await running
        assert await asyncio.wait_for(closing, _STUCK_S) == 1
        assert _locked_files(tmp_path) == []

    asyncio.run(_main())
    assert [type(e) for e in errors] == [RuntimeError]
    assert "must run on the thread that opened" in str(errors[0])


def test_a_close_that_started_during_the_wait_for_the_lock_is_waited_for(
    tmp_path, monkeypatch
):
    """Two closes wait for the lock together. The second one gets it while the
    first is still closing, so it must wait again and not return 0 at once."""

    async def run():
        await _ingest(tmp_path)
        started, release = _gate_embedder(monkeypatch)
        running = asyncio.create_task(_search(tmp_path))
        await started.wait()
        async with taosmd_api._stores_lock:
            first = asyncio.create_task(taosmd.close_stores(tmp_path))
            second = asyncio.create_task(taosmd.close_stores(tmp_path))
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.05)
        assert taosmd_api._closing
        assert not first.done()
        assert not second.done()
        release.set()
        assert await asyncio.wait_for(second, _STUCK_S) == 0
        assert _locked_files(tmp_path) == []
        assert await asyncio.wait_for(first, _STUCK_S) == 1
        await running

    asyncio.run(run())


def test_close_all_is_refused_when_another_thread_starts_closing_during_the_wait(
    tmp_path, monkeypatch
):
    """The thread is checked on every turn of the wait, not only before it."""

    async def run():
        await _ingest(tmp_path)
        started, release = _gate_embedder(monkeypatch)
        running = asyncio.create_task(_search(tmp_path))
        await started.wait()
        closing = asyncio.create_task(taosmd.close_stores(tmp_path))
        await asyncio.sleep(0.05)
        close_all = asyncio.create_task(taosmd.close_stores())
        await asyncio.sleep(0.05)
        assert not close_all.done()
        other = ("other", {"thread": -1, "real_dir": "other"})
        taosmd_api._closing.append(other)
        with pytest.raises(RuntimeError, match="must run on the thread"):
            await asyncio.wait_for(close_all, 10)
        taosmd_api._closing.remove(other)
        assert not closing.done()
        release.set()
        assert await asyncio.wait_for(closing, _STUCK_S) == 1
        await running

    asyncio.run(run())
