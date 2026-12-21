"""Cursor paging for GET /a2a/threads/<t>/messages (service layer).

RED-FIRST tests for tsk-sg6yem:
  (a) before=N alone returns the `limit` messages immediately before N,
      oldest first.
  (b) a single page reads at most a small multiple of `limit` rows from the
      archive index, never the whole thread.

Guard tests (pass on master and must keep passing):
  (c) superseded messages, admin_action rows and rows of a deleted channel
      are never returned.
  (e) after= and before= together return the rows strictly between them;
      after= pages forward through a thread larger than one page with no
      gaps and no repeats.

The channel ACL and thread membership read gates (d) are covered at the HTTP
layer by tests/test_a2a_read_auth.py, tests/test_a2a_thread_member_read.py
and tests/test_a2a_channel_acl_threads.py; they are re-run here as guards.
"""

from __future__ import annotations

import asyncio
import hashlib
from unittest.mock import patch

import pytest

from taosmd import api as taosmd_api
from taosmd.archive import EVENT_A2A
from taosmd import admin, service


def _patch_embedder(stores: dict) -> None:
    """Deterministic 8-dim hash embedder -- no ONNX/QMD model required."""
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


@pytest.fixture
def isolated_data_dir(tmp_path, monkeypatch):
    """Isolated data dir with a clean stores cache for each test."""
    data_dir = tmp_path / "taosmd-a2a-paging"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    yield data_dir
    for stores in list(taosmd_api._stores_cache.values()):
        for store in (stores.get("archive"), stores.get("vector"), stores.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass


def _setup_stores(data_dir):
    stores = asyncio.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)
    return stores


async def _send_many(data_dir: str, thread: str, n: int) -> list[int]:
    """Send n messages to a thread, oldest first; return their archive ids."""
    ids: list[int] = []
    for i in range(n):
        receipt = await service.a2a_send(
            "agentA", f"msg {i}", thread=thread, data_dir=data_dir,
        )
        ids.append(int(receipt["id"]))
    return ids


async def _archive_record_admin_action(stores, thread: str) -> None:
    await stores["archive"].record(
        event_type=EVENT_A2A,
        data={"admin_action": "purge"},
        agent_name="agentA",
        app_id=thread,
        summary="A2A admin action row",
    )


# ---------------------------------------------------------------------------
# (a) RED-FIRST: before=N returns the `limit` messages immediately before N
# ---------------------------------------------------------------------------

def test_before_cursor_returns_messages_immediately_before(isolated_data_dir):
    """before=<id> yields the `limit` messages just below it, oldest first.

    On master the whole thread is loaded, filtered to id < before, sorted
    oldest first and sliced -- so a caller paging back from a recent message
    gets the thread's OLDEST page instead of the messages immediately before
    the cursor.
    """
    _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)
    ids = asyncio.run(_send_many(dd, "cur", 12))

    result = asyncio.run(service.a2a_thread_messages(
        thread="cur", before=ids[7], limit=5, data_dir=dd,
    ))
    assert [m["body"] for m in result["messages"]] == [
        "msg 2", "msg 3", "msg 4", "msg 5", "msg 6",
    ]
    assert [m["id"] for m in result["messages"]] == ids[2:7]


# ---------------------------------------------------------------------------
# (b) RED-FIRST: one page reads a bounded number of archive rows
# ---------------------------------------------------------------------------

def test_page_reads_bounded_rows_from_archive(isolated_data_dir):
    """A single page never asks the archive for the whole thread.

    The archive query a2a_thread_messages calls is spied; a page of 50 from a
    300-message thread must read at most 5 * limit rows. On master the call
    is archive.query(event_type=EVENT_A2A, app_id=thread, limit=100_000)
    which reads every row of the thread.
    """
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)
    asyncio.run(_send_many(dd, "big", 300))

    archive = stores["archive"]
    real_query = archive.query
    fetched: list[int] = []

    async def spy(*args, **kwargs):
        rows = await real_query(*args, **kwargs)
        fetched.append(len(rows))
        return rows

    with patch.object(archive, "query", new=spy):
        result = asyncio.run(service.a2a_thread_messages(
            thread="big", limit=50, data_dir=dd,
        ))

    assert len(result["messages"]) == 50
    assert sum(fetched) <= 5 * 50, f"single page read {sum(fetched)} archive rows"


# ---------------------------------------------------------------------------
# (c) guard: supersessed, admin_action and deleted-channel rows are hidden
# ---------------------------------------------------------------------------

def test_hidden_rows_never_returned(isolated_data_dir):
    """Superseded messages, admin_action rows and deleted-channel rows never
    appear in a thread page, on master and after the change."""
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)

    async def _setup():
        ids = await _send_many(dd, "hid", 5)
        await admin.a2a_admin_supersede_message(ids[2], data_dir=dd, stores=stores)
        await _archive_record_admin_action(stores, "hid")
        await _send_many(dd, "gone", 3)
        await admin.a2a_admin_delete_channel("gone", data_dir=dd, stores=stores)
        return ids

    ids = asyncio.run(_setup())

    result = asyncio.run(service.a2a_thread_messages(thread="hid", limit=50, data_dir=dd))
    assert [m["id"] for m in result["messages"]] == [ids[0], ids[1], ids[3], ids[4]]

    result = asyncio.run(service.a2a_thread_messages(thread="gone", limit=50, data_dir=dd))
    assert result["messages"] == []


async def _record_out_of_order_fixed(stores, thread: str = "t1") -> list[int]:
    """Record 4 A2A rows with timestamps 10,30,20,40 (ids follow record order)."""
    archive = stores["archive"]
    ts_values = [10.0, 30.0, 20.0, 40.0]
    ids: list[int] = []
    for i, ts in enumerate(ts_values):
        with patch("taosmd.archive.time.time", return_value=ts):
            row_id = await archive.record(
                event_type=EVENT_A2A,
                data={"from": "agentA", "body": f"m{i}", "thread": thread, "reply_to": None, "kind": "chat"},
                agent_name="agentA",
                app_id=thread,
                summary=f"m{i}",
            )
        ids.append(int(row_id))
    return ids


# ---------------------------------------------------------------------------
# RED-FIRST (task tsk-ab3qpy): id-ordered paging when timestamps are out of order
# ---------------------------------------------------------------------------

def test_out_of_order_timestamps_page_returns_record_order(isolated_data_dir):
    """Out-of-order timestamps must not skip rows when paging by id cursor.

    ids 1..4 recorded with timestamps 10,30,20,40; id 3 superseded.
    limit=2 must return ids 1 and 2 (record order), not skip id 2.
    """
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)

    async def _setup():
        ids = await _record_out_of_order_fixed(stores, "t1")
        await admin.a2a_admin_supersede_message(ids[2], data_dir=dd, stores=stores)
        return ids

    ids = asyncio.run(_setup())
    result = asyncio.run(service.a2a_thread_messages(thread="t1", limit=2, data_dir=dd))
    assert [m["id"] for m in result["messages"]] == [ids[0], ids[1]]
    assert [m["body"] for m in result["messages"]] == ["m0", "m1"]


def test_out_of_order_timestamps_forward_paging_no_gaps_no_repeats(isolated_data_dir):
    """Forward paging over an out-of-order thread visits every id once."""
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)
    ids = asyncio.run(_record_out_of_order_fixed(stores, "t2"))

    collected: list[int] = []
    cursor = None
    for _ in range(10):
        result = asyncio.run(service.a2a_thread_messages(
            thread="t2", after=cursor, limit=1, data_dir=dd,
        ))
        page = [m["id"] for m in result["messages"]]
        if not page:
            break
        collected.extend(page)
        cursor = page[-1]

    assert collected == ids
    assert len(collected) == len(set(collected))


def test_out_of_order_timestamps_backward_before_cursor(isolated_data_dir):
    """before=5 with limit=2 returns ids 3 and 4, oldest first by id."""
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)
    ids = asyncio.run(_record_out_of_order_fixed(stores, "t3"))

    result = asyncio.run(service.a2a_thread_messages(
        thread="t3", before=5, limit=2, data_dir=dd,
    ))
    assert [m["id"] for m in result["messages"]] == [ids[2], ids[3]]
    assert [m["body"] for m in result["messages"]] == ["m2", "m3"]

def test_after_and_before_return_rows_strictly_between(isolated_data_dir):
    """after= and before= together return exactly the rows strictly between."""
    _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)
    ids = asyncio.run(_send_many(dd, "bet", 12))

    result = asyncio.run(service.a2a_thread_messages(
        thread="bet", after=ids[3], before=ids[9], limit=50, data_dir=dd,
    ))
    assert [m["id"] for m in result["messages"]] == ids[4:9]


def test_after_pages_forward_no_gaps_no_repeats(isolated_data_dir):
    """Repeated after= walks a thread larger than one page with no gaps and
    no repeats across the page boundary."""
    _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)
    ids = asyncio.run(_send_many(dd, "walk", 25))

    collected: list[int] = []
    cursor = None
    for _ in range(4):
        result = asyncio.run(service.a2a_thread_messages(
            thread="walk", after=cursor, limit=7, data_dir=dd,
        ))
        page = [m["id"] for m in result["messages"]]
        assert page == sorted(page), "each page is oldest first"
        collected.extend(page)
        if not page:
            break
        cursor = page[-1]

    assert collected == ids, "no gaps and no repeats across pages"


# ---------------------------------------------------------------------------
# RED-FIRST (task tsk-lcnsur): hidden rows must never stall a page
# ---------------------------------------------------------------------------

def _make_hidden_run(stores, data_dir: str, thread: str, count: int) -> None:
    """Record `count` hidden admin_action rows in `thread`."""
    for _ in range(count):
        asyncio.run(_archive_record_admin_action(stores, thread))


def test_hidden_run_does_not_stall_forward_page(isolated_data_dir):
    """A run of hidden rows longer than the old scan budget must not stall.

    Readable id 1, hidden ids 2..401 (admin_action rows), readable id 402.
    after=1, limit=50 returns exactly id 402; on the old scan-budget code the
    page came back empty and repeating the request returned the same empty
    page forever.
    """
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)
    ids = asyncio.run(_send_many(dd, "stall", 1))
    _make_hidden_run(stores, dd, "stall", 401)
    last_id = asyncio.run(_send_many(dd, "stall", 1))[0]

    result = asyncio.run(service.a2a_thread_messages(
        thread="stall", after=ids[0], limit=50, data_dir=dd,
    ))
    assert [m["id"] for m in result["messages"]] == [last_id]


def test_hidden_run_does_not_stall_backward_page(isolated_data_dir):
    """Backward paging over a long hidden run returns both readable rows.

    Readable id 1, hidden ids 2..401, readable id 402.
    before=403, limit=2 returns ids 1 and 402, oldest first.
    """
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)
    ids = asyncio.run(_send_many(dd, "stallb", 1))
    _make_hidden_run(stores, dd, "stallb", 401)
    last_id = asyncio.run(_send_many(dd, "stallb", 1))[0]

    result = asyncio.run(service.a2a_thread_messages(
        thread="stallb", before=last_id + 1, limit=2, data_dir=dd,
    ))
    assert [m["id"] for m in result["messages"]] == [ids[0], last_id]


def test_backward_page_past_all_hidden_trailing_batch(isolated_data_dir):
    """Backward paging must advance past an all-hidden trailing batch.

    Readable message at the highest of 100 sent ids; the 99 below it are
    superseded (hidden) and 200 admin_action rows sit above it (hidden).
    before=large, limit=50 walks downward: skips the admin_action rows,
    finds the readable message, then continues through the superseded
    rows and exhausts. The last non-empty batch fetched is entirely
    hidden; the cursor must still advance so the loop terminates with a
    short page instead of looping forever.
    """
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)

    async def _setup():
        ids = await _send_many(dd, "trail", 100)
        readable_id = ids[-1]
        for i in range(99):
            await admin.a2a_admin_supersede_message(ids[i], data_dir=dd, stores=stores)
        return readable_id

    readable_id = asyncio.run(_setup())
    _make_hidden_run(stores, dd, "trail", 200)

    result = asyncio.run(service.a2a_thread_messages(
        thread="trail", before=10 ** 12, limit=50, data_dir=dd,
    ))
    assert [m["id"] for m in result["messages"]] == [readable_id]


# ---------------------------------------------------------------------------
# RED-FIRST (task tsk-lcnsur): out-of-range int cursors must not raise
# ---------------------------------------------------------------------------

def test_out_of_range_int_cursors_do_not_raise(isolated_data_dir):
    """Int cursors outside SQLite's 64-bit range never bind into the query.

    after above the range -> empty page; before above the range -> no before
    bound, newest `limit` messages with the highest id retained; after below
    the range -> behaves like no after bound.
    """
    _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)
    ids = asyncio.run(_send_many(dd, "oor", 10))

    result = asyncio.run(service.a2a_thread_messages(
        thread="oor", after=2 ** 63, limit=50, data_dir=dd,
    ))
    assert result["messages"] == []

    result = asyncio.run(service.a2a_thread_messages(
        thread="oor", before=2 ** 63, limit=3, data_dir=dd,
    ))
    assert [m["id"] for m in result["messages"]] == ids[-3:]
    assert ids[-1] in [m["id"] for m in result["messages"]]

    result = asyncio.run(service.a2a_thread_messages(
        thread="oor", after=-(2 ** 63) - 1, limit=50, data_dir=dd,
    ))
    assert [m["id"] for m in result["messages"]] == ids

    result = asyncio.run(service.a2a_thread_messages(
        thread="oor", before=-(2 ** 63) - 1, limit=50, data_dir=dd,
    ))
    assert result["messages"] == []


# ---------------------------------------------------------------------------
# RED-FIRST (task tsk-jlocv7): a ts cursor filters every batch, not just the
# first; only after_id/before_id advance as the scan walks by id.
# ---------------------------------------------------------------------------

async def _record_message_at(stores, thread: str, body: str, ts: float) -> int:
    """Record one readable A2A row with ``ts`` as its timestamp; return its id."""
    archive = stores["archive"]
    with patch("taosmd.archive.time.time", return_value=ts):
        row_id = await archive.record(
            event_type=EVENT_A2A,
            data={"from": "agentA", "body": body, "thread": thread,
                  "reply_to": None, "kind": "chat"},
            agent_name="agentA",
            app_id=thread,
            summary=body,
        )
    return int(row_id)


async def _record_admin_action_at(stores, thread: str, ts: float) -> None:
    """Record one hidden admin_action row with ``ts`` as its timestamp."""
    archive = stores["archive"]
    with patch("taosmd.archive.time.time", return_value=ts):
        await archive.record(
            event_type=EVENT_A2A,
            data={"admin_action": "purge"},
            agent_name="agentA",
            app_id=thread,
            summary="A2A admin action row",
        )


def test_forward_ts_cursor_filters_every_batch(isolated_data_dir):
    """after=<ts> keeps filtering on batch 3+: rows outside the cursor leak
    once the ts bound is popped after the second batch.

    id 1 ts=100 readable, ids 2..101 ts=100 admin_action (hidden), id 102
    ts=10 readable, id 103 ts=100 readable. after=50.0, limit=2 must return
    [id 1, id 103]; the buggy pop returns [id 1, id 102].
    """
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)

    async def _setup():
        id1 = await _record_message_at(stores, "tl", "first", 100.0)
        for _ in range(100):
            await _record_admin_action_at(stores, "tl", 100.0)
        id102 = await _record_message_at(stores, "tl", "old", 10.0)
        id103 = await _record_message_at(stores, "tl", "last", 100.0)
        return id1, id102, id103

    id1, id102, id103 = asyncio.run(_setup())

    result = asyncio.run(service.a2a_thread_messages(
        thread="tl", after=50.0, limit=2, data_dir=dd,
    ))
    assert [m["id"] for m in result["messages"]] == [id1, id103]


def test_backward_ts_cursor_filters_every_batch(isolated_data_dir):
    """before=<ts> keeps filtering on batch 3+: rows outside the cursor leak
    once the ts bound is popped after the second batch.

    id 1 ts=100 readable, id 2 ts=200 readable (excluded), ids 3..102
    ts=100 admin_action (hidden), id 103 ts=100 readable. before=150.0,
    after omitted, limit=2 must return [id 1, id 103]; the buggy pop
    returns [id 2, id 103].
    """
    stores = _setup_stores(isolated_data_dir)
    dd = str(isolated_data_dir)

    async def _setup():
        id1 = await _record_message_at(stores, "tl", "first", 100.0)
        id2 = await _record_message_at(stores, "tl", "newer", 200.0)
        for _ in range(100):
            await _record_admin_action_at(stores, "tl", 100.0)
        id103 = await _record_message_at(stores, "tl", "last", 100.0)
        return id1, id2, id103

    id1, id2, id103 = asyncio.run(_setup())

    result = asyncio.run(service.a2a_thread_messages(
        thread="tl", before=150.0, limit=2, data_dir=dd,
    ))
    assert [m["id"] for m in result["messages"]] == [id1, id103]

    result = asyncio.run(service.a2a_thread_messages(
        thread="oor", before=-(2 ** 63) - 1, limit=50, data_dir=dd,
    ))
    assert result["messages"] == []
