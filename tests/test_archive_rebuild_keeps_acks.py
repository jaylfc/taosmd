"""rebuild() keeps what only the index knows about an agent message: who
acknowledged it, and the kind a migration added."""
from __future__ import annotations

import json
import sqlite3

import pytest

import taosmd.api as api
from taosmd import service

pytestmark = pytest.mark.asyncio


async def _open(tmp_path):
    return str(tmp_path), (await api._ensure_stores(str(tmp_path)))["archive"]


async def _rows(archive) -> list[tuple]:
    return [
        tuple(r)
        for r in archive._conn.execute("SELECT id, timestamp, summary, data_json FROM archive_index ORDER BY id")
    ]


async def _data(archive, row_id: int) -> dict:
    row = archive._conn.execute("SELECT data_json FROM archive_index WHERE id = ?", (row_id,)).fetchone()
    return json.loads(row[0])


async def test_acks_survive_a_rebuild_in_order(tmp_path):
    data_dir, archive = await _open(tmp_path)
    sent = await service.a2a_send(sender="a", body="hello", thread="general", data_dir=data_dir)
    quiet = await service.a2a_send(sender="a", body="nobody acks this", thread="general", data_dir=data_dir)
    for who in ("zoe", "ben"):
        await service.a2a_ack(sent["id"], who, data_dir=data_dir)
    before = await _rows(archive)

    for _ in range(2):  # a second rebuild gives the same
        await archive.rebuild()
        assert (await _data(archive, sent["id"]))["acked_by"] == ["zoe", "ben"]
        assert "acked_by" not in await _data(archive, quiet["id"])
        assert [r[:3] for r in await _rows(archive)] == [r[:3] for r in before]
    feed = await service.a2a_feed(thread="general", data_dir=data_dir)
    assert [m.get("acked_by") for m in feed if m["id"] == sent["id"]] == [["zoe", "ben"]]


async def test_a_kind_added_by_the_migration_survives(tmp_path):
    data_dir, archive = await _open(tmp_path)
    old = await archive.record(
        "a2a", {"from": "a", "body": "[AUTO-ACK] seen", "thread": "general"}, agent_name="a", app_id="general"
    )
    assert (await service.a2a_migrate_kinds(data_dir=data_dir))["ack"] == 1

    await archive.rebuild()

    assert (await _data(archive, old))["kind"] == "ack"
    assert (await service.a2a_migrate_kinds(data_dir=data_dir))["migrated"] == 0


async def test_a_value_in_the_raw_line_wins(tmp_path):
    _, archive = await _open(tmp_path)
    row_id = await archive.record(
        "a2a", {"from": "a", "body": "x", "thread": "t", "kind": "review", "acked_by": ["raw"]}
    )
    await archive.update_event_data_json(row_id, {"body": "x", "kind": "chat", "acked_by": ["index"]})

    await archive.rebuild()

    data = await _data(archive, row_id)
    assert (data["kind"], data["acked_by"]) == ("review", ["raw"])


async def test_nothing_is_put_on_another_record_with_that_id(tmp_path):
    data_dir, archive = await _open(tmp_path)
    sent = await service.a2a_send(sender="a", body="hello", thread="general", data_dir=data_dir)
    await service.a2a_ack(sent["id"], "ben", data_dir=data_dir)
    archive._conn.execute("UPDATE archive_index SET timestamp = timestamp - 60 WHERE id = ?", (sent["id"],))
    archive._conn.commit()

    await archive.rebuild()

    assert "acked_by" not in await _data(archive, sent["id"])


async def test_other_events_are_not_touched(tmp_path):
    _, archive = await _open(tmp_path)
    row_id = await archive.record("conversation", {"role": "user", "content": "hi"})
    await archive.update_event_data_json(row_id, {"content": "hi", "kind": "x", "acked_by": ["ben"]})

    await archive.rebuild()

    assert set(await _data(archive, row_id)) == {"role", "content"}


async def test_a_rebuild_that_fails_leaves_the_acks(tmp_path, monkeypatch):
    data_dir, archive = await _open(tmp_path)
    sent = await service.a2a_send(sender="a", body="hello", thread="general", data_dir=data_dir)
    await service.a2a_ack(sent["id"], "ben", data_dir=data_dir)

    def broken(*_):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(archive, "_raise_setting_to", broken)
    with pytest.raises(sqlite3.OperationalError):
        await archive.rebuild()

    assert (await _data(archive, sent["id"]))["acked_by"] == ["ben"]
