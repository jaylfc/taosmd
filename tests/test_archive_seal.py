"""Sealed secret spans in the raw archive.

The raw JSONL line keeps the exact secret bytes, AES-GCM encrypted under a
per-record data key. The data key is wrapped to the install hybrid key
(X25519 + ML-KEM-768 via HPKE X-Wing); when that is unavailable it is spooled
under a local key, and only when neither works is the secret redacted (with
``sealing: "unavailable"`` on the line). Every readable view (JSONL, index,
FTS) shows the redacted form. ``ArchiveStore.reveal()`` (Python API only)
returns the caller's original bytes.

CI is a CPU-only box without ONNX models: nothing here depends on hardware,
ranking or hash().
"""

from __future__ import annotations

import base64
import copy
import gzip
import hashlib
import json
import logging
import threading
import urllib.request
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag

from taosmd.archive import ArchiveStore

from ._seal_support import (
    TOKEN,
    TOKEN2,
    Crash,
    crash_at,
    files_containing,
    jsonl_lines,
    keywrap_module,
    last_record,
    run_py,
)

SENSITIVE = {
    "content": "\n  ledger entry: " + TOKEN + "  \t\ncaf\xe9\n",
    "nested": [{"messages": [{"body": "in " + TOKEN + " out"}]}],
    "result": "tool said " + TOKEN2,
    "plain": "no secrets here",
}
SUMMARY = "ticket " + TOKEN + " -- " + "B" * 20

REVEAL_ERRORS = (InvalidTag, ValueError, KeyError)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    getattr(keywrap_module(), "_reset_process_state", lambda: None)()


@pytest.fixture
def kw():
    return keywrap_module()


def _store(tmp_path, **kw_args):
    return ArchiveStore(
        archive_dir=tmp_path / "archive",
        index_path=tmp_path / "archive-index.db",
        keys_dir=tmp_path / "keys",
        **kw_args,
    )


def _force_spool(monkeypatch, kw):
    monkeypatch.setattr(kw, "_mlkem_supported", lambda: False)


def _force_unavailable(monkeypatch, kw):
    def boom():
        raise ImportError("no cryptography")

    monkeypatch.setattr(kw, "_load_aesgcm", boom)
    monkeypatch.setattr(kw, "_load_hpke", boom)


def _needs_mlkem(kw):
    if not getattr(kw, "_mlkem_supported", lambda: True)():
        pytest.skip("this platform's crypto library has no ML-KEM (spool path covers it)")


def _no_plaintext_anywhere(tmp_path, *needles):
    for needle in needles:
        assert files_containing(tmp_path, needle) == [], needle


# ------------------------------------------------------------- round trip


@pytest.mark.asyncio
async def test_hybrid_round_trip_and_plaintext_nowhere(tmp_path, kw):
    _needs_mlkem(kw)
    store = _store(tmp_path)
    await store.init()
    try:
        before = copy.deepcopy(SENSITIVE)
        row_id = await store.record("conversation", SENSITIVE, summary=SUMMARY)
        assert SENSITIVE == before  # the caller's input is untouched
        assert row_id > 0
        record = last_record(tmp_path / "archive")
        assert record["secret_schema"] == 2
        assert "sealing" not in record
        paths = {tuple(x) for x in record["enc_paths"]}
        assert ("summary",) in paths
        assert ("data", "content") in paths
        assert ("data", "result") in paths  # outside the old five keys
        assert ("data", "nested", 0, "messages", 0, "body") in paths
        assert record["seal"]["v"] == 1 and record["seal"]["alg"] == "A256GCM"
        assert record["data"]["plain"] == "no secrets here"
        assert "[REDACTED:anthropic_key]" in record["data"]["content"]

        # derived views carry the redacted form only
        row = store._conn.execute("SELECT summary, data_json FROM archive_index WHERE id=?", (row_id,)).fetchone()
        assert TOKEN not in row["data_json"] and TOKEN not in row["summary"]
        fts = store._conn.execute("SELECT content FROM archive_fts WHERE rowid=?", (row_id,)).fetchone()
        assert TOKEN not in fts["content"] and TOKEN2 not in fts["content"]
        assert await store.search_fts(TOKEN) == []

        revealed = await store.reveal(record)
        assert revealed["data"]["content"] == SENSITIVE["content"]
        assert revealed["data"]["result"] == SENSITIVE["result"]
        assert revealed["data"]["nested"][0]["messages"][0]["body"] == "in " + TOKEN + " out"
        assert revealed["summary"] == SUMMARY
        assert "enc_spans" not in revealed and "secret_schema" not in revealed
    finally:
        await store.close()
    _no_plaintext_anywhere(tmp_path, TOKEN, TOKEN2)
    # the wrap went to the hybrid log, not the spool
    assert list((tmp_path / "keys" / "wraps").glob("*.jsonl"))
    assert not (tmp_path / "keys" / "spool").exists()


@pytest.mark.asyncio
async def test_reveal_in_a_new_process_after_reopen(tmp_path, kw):
    _needs_mlkem(kw)
    store = _store(tmp_path)
    await store.init()
    await store.record("conversation", {"content": "k " + TOKEN})
    await store.close()
    store2 = _store(tmp_path)
    await store2.init()
    try:
        rec = last_record(tmp_path / "archive")
        assert (await store2.reveal(rec))["data"]["content"] == "k " + TOKEN
    finally:
        await store2.close()


@pytest.mark.asyncio
async def test_record_without_secret_has_no_seal_keys_and_is_not_rewritten(tmp_path, kw):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": "just hello", "n": 3}, summary="hi")
        rec = last_record(tmp_path / "archive")
        assert "enc_spans" not in rec and "secret_schema" not in rec and "sealing" not in rec
        assert rec["data"] == {"content": "just hello", "n": 3}
        assert not (tmp_path / "keys").exists()  # nothing to seal: no key minted
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_init_writes_no_key_material(tmp_path, kw):
    store = _store(tmp_path)
    await store.init()
    try:
        assert not (tmp_path / "keys").exists()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_default_keys_dir_sits_beside_the_index_not_in_the_archive(tmp_path, kw):
    _needs_mlkem(kw)
    store = ArchiveStore(archive_dir=tmp_path / "archive", index_path=tmp_path / "idx" / "archive-index.db")
    await store.init()
    try:
        await store.record("conversation", {"content": TOKEN})
    finally:
        await store.close()
    assert (tmp_path / "idx" / "keys" / kw.PRIVATE_KEY_FILE).exists()
    assert not list((tmp_path / "archive").rglob("install*"))


# ---------------------------------------------------- tamper / swap / truncate


async def _sealed_two(tmp_path, kw):
    _needs_mlkem(kw)
    store = _store(tmp_path)
    await store.init()
    await store.record("conversation", {"content": "first " + TOKEN})
    await store.record("conversation", {"content": "second " + TOKEN})
    recs = [json.loads(x) for x in jsonl_lines(tmp_path / "archive")]
    return store, recs


def _flip(b64: str) -> str:
    raw = bytearray(base64.b64decode(b64))
    raw[0] ^= 1
    return base64.b64encode(bytes(raw)).decode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["ct", "nonce", "seal_v", "seal_alg", "dek_id", "line_key", "kind", "start", "p", "n", "tree", "paths", "seq", "agent"],
)
async def test_tampered_span_entry_refuses_to_reveal(tmp_path, kw, change):
    store, recs = await _sealed_two(tmp_path, kw)
    try:
        rec = copy.deepcopy(recs[0])
        e = rec["enc_spans"][0]
        if change == "ct":
            e["ct"] = _flip(e["ct"])
        elif change == "nonce":
            e["nonce"] = _flip(e["nonce"])
        elif change == "seal_v":
            rec["seal"]["v"] = 2
        elif change == "seal_alg":
            rec["seal"]["alg"] = "A128GCM"
        elif change == "dek_id":
            rec["seal"]["dek_id"] = recs[1]["seal"]["dek_id"]
        elif change == "line_key":
            rec["seal"]["line_key"] = recs[1]["seal"]["line_key"]
        elif change == "kind":
            e["kind"] = "password_field"
        elif change == "start":
            e["start"] += 1
        elif change == "p":
            e["p"] = 99
        elif change == "n":
            rec["seal"]["n"] += 1
        elif change == "tree":
            rec["seal"]["tree"] = recs[1]["seal"]["tree"]
        elif change == "paths":
            rec["seal"]["paths"] = "0" * 64
        elif change == "seq":
            rec["seq"] += 1000
        elif change == "agent":
            rec["agent_name"] = "someone-else"
        with pytest.raises(REVEAL_ERRORS):
            await store.reveal(rec)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_removing_seal_fields_is_refused(tmp_path, kw):
    store, recs = await _sealed_two(tmp_path, kw)
    try:
        for key in ("v", "alg", "line_key", "dek_id", "n", "lost", "tree", "paths"):
            rec = copy.deepcopy(recs[0])
            del rec["seal"][key]
            with pytest.raises(REVEAL_ERRORS):
                await store.reveal(rec)
        for key in ("seal", "enc_paths"):
            rec = copy.deepcopy(recs[0])
            del rec[key]
            with pytest.raises(REVEAL_ERRORS):
                await store.reveal(rec)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_v_and_alg_are_bound_in_the_aad(tmp_path, kw):
    """A header re-labelled to another version or algorithm gives different AAD bytes."""
    from taosmd import secret_spans

    store, recs = await _sealed_two(tmp_path, kw)
    try:
        rec = recs[0]
        seal = rec["seal"]
        args = (rec["seq"], rec["app_id"], rec["agent_name"], rec["project"], rec["event_type"], rec["timestamp"])
        base = secret_spans._header(seal, *args)
        assert base != secret_spans._header({**seal, "v": 2}, *args)
        assert base != secret_spans._header({**seal, "alg": "X"}, *args)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_spans_swapped_between_records_fail(tmp_path, kw):
    store, recs = await _sealed_two(tmp_path, kw)
    try:
        a, b = copy.deepcopy(recs[0]), copy.deepcopy(recs[1])
        a["enc_spans"], b["enc_spans"] = b["enc_spans"], a["enc_spans"]
        for rec in (a, b):
            with pytest.raises(REVEAL_ERRORS):
                await store.reveal(rec)
        # same kid, other record's ciphertext only
        c = copy.deepcopy(recs[0])
        c["enc_spans"][0]["ct"] = recs[1]["enc_spans"][0]["ct"]
        c["enc_spans"][0]["nonce"] = recs[1]["enc_spans"][0]["nonce"]
        with pytest.raises(REVEAL_ERRORS):
            await store.reveal(c)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_truncated_data_fails(tmp_path, kw):
    store, recs = await _sealed_two(tmp_path, kw)
    try:
        for field in ("ct", "nonce"):
            rec = copy.deepcopy(recs[0])
            raw = base64.b64decode(rec["enc_spans"][0][field])
            rec["enc_spans"][0][field] = base64.b64encode(raw[:-1]).decode()
            with pytest.raises(REVEAL_ERRORS):
                await store.reveal(rec)
        rec = copy.deepcopy(recs[0])
        rec["data"]["content"] = rec["data"]["content"][:3]  # redacted text cut short
        with pytest.raises(REVEAL_ERRORS):
            await store.reveal(rec)
        # the wrap log is cut short
        log = next((tmp_path / "keys" / "wraps").glob("*.jsonl"))
        data = log.read_bytes()
        log.write_bytes(data[: len(data) // 3])
        with pytest.raises(REVEAL_ERRORS + (kw.WrapError,)):
            await store.reveal(copy.deepcopy(recs[1]))
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_unknown_line_schema_is_refused(tmp_path, kw):
    store, recs = await _sealed_two(tmp_path, kw)
    try:
        rec = copy.deepcopy(recs[0])
        rec["secret_schema"] = 3
        with pytest.raises(REVEAL_ERRORS + (kw.UnsupportedFormat,)):
            await store.reveal(rec)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_wrong_install_key_cannot_reveal(tmp_path, kw):
    store, recs = await _sealed_two(tmp_path, kw)
    await store.close()
    # a different install: same wrap log copied in, different key pair
    other = tmp_path / "other"
    o = ArchiveStore(archive_dir=other / "a", index_path=other / "i.db", keys_dir=other / "keys")
    await o.init()
    await o.record("conversation", {"content": TOKEN2})
    try:
        src = next((tmp_path / "keys" / "wraps").glob("*.jsonl"))
        dst = next((other / "keys" / "wraps").glob("*.jsonl"))
        dst.write_bytes(src.read_bytes())
        with pytest.raises(REVEAL_ERRORS + (kw.WrapError,)):
            await o.reveal(copy.deepcopy(recs[0]))
    finally:
        await o.close()


# ------------------------------------------------------- chain, rebuild, ids


@pytest.mark.asyncio
async def test_hash_chain_still_verifies(tmp_path, kw):
    _needs_mlkem(kw)
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": "a " + TOKEN})
        await store.record("conversation", {"content": "plain"})
        for line in jsonl_lines(tmp_path / "archive"):
            assert store.verify_entry(line)
        from datetime import datetime, timezone

        rec = json.loads(jsonl_lines(tmp_path / "archive")[0])
        d = datetime.fromtimestamp(rec["timestamp"], tz=timezone.utc).strftime("%Y-%m-%d")
        res = await store.verify_day(d)
        assert res["total"] == 2 and res["ok"] == 2 and res["bad"] == 0
        # changing one byte of a sealed span breaks the line hash
        line = jsonl_lines(tmp_path / "archive")[0]
        ct = json.loads(line)["enc_spans"][0]["ct"]
        assert not store.verify_entry(line.replace(ct, _flip(ct)))
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_rebuild_keeps_sealed_lines_and_ids(tmp_path, kw):
    _needs_mlkem(kw)
    store = _store(tmp_path)
    await store.init()
    try:
        ids = [
            await store.record("conversation", {"content": "a " + TOKEN}),
            await store.record("conversation", {"content": "plain one"}),
            await store.record("tool_call", {"result": "r " + TOKEN2}, summary="s " + TOKEN),
        ]
        raw_before = {p: p.read_bytes() for p in (tmp_path / "archive").rglob("*.jsonl")}
        res = await store.rebuild()
        assert res["indexed"] == 3
        assert {p: p.read_bytes() for p in (tmp_path / "archive").rglob("*.jsonl")} == raw_before
        got = [r["id"] for r in store._conn.execute("SELECT id FROM archive_index ORDER BY id").fetchall()]
        assert got == ids
        assert await store.search_fts(TOKEN) == [] and await store.search_fts(TOKEN2) == []
        rec = json.loads(jsonl_lines(tmp_path / "archive")[2])
        revealed = await store.reveal(rec)
        assert revealed["data"]["result"] == "r " + TOKEN2 and revealed["summary"] == "s " + TOKEN
    finally:
        await store.close()
    _no_plaintext_anywhere(tmp_path, TOKEN, TOKEN2)


@pytest.mark.asyncio
async def test_old_unsealed_archives_are_left_exactly_as_they_were(tmp_path, kw):
    arch = tmp_path / "archive" / "2026" / "01"
    arch.mkdir(parents=True)
    old = arch / "05.jsonl"
    legacy = {"timestamp": 1767571200.0, "event_type": "conversation", "agent_name": "a", "app_id": None,
              "project": None, "summary": "old", "data": {"content": "old [REDACTED:openai_key] line"}}
    legacy["sha256"] = hashlib.sha256(json.dumps({k: v for k, v in legacy.items()}, default=str).encode()).hexdigest()
    seqd = dict(legacy, seq=7, sha256=None)
    seqd.pop("sha256")
    seqd["sha256"] = hashlib.sha256(json.dumps({k: v for k, v in seqd.items() if k != "sha256"}, default=str).encode()).hexdigest()
    old.write_text(json.dumps(legacy) + "\n" + json.dumps(seqd) + "\n")
    before = old.read_bytes()
    gz = arch / "04.jsonl.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as f:
        f.write(json.dumps(legacy) + "\n")
    gz_before = gz.read_bytes()
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": "new " + TOKEN})
        await store.rebuild()
        rows = [dict(r) for r in store._conn.execute("SELECT id, file_path, line_number FROM archive_index ORDER BY id")]
        assert len(rows) == 4
        assert old.read_bytes() == before and gz.read_bytes() == gz_before
    finally:
        await store.close()


# ------------------------------------------------------------ spool + option A


@pytest.mark.asyncio
async def test_spool_when_mlkem_unavailable_then_rewrapped_when_it_returns(tmp_path, kw, monkeypatch, caplog):
    _needs_mlkem(kw)
    with monkeypatch.context() as m:
        _force_spool(m, kw)
        store = _store(tmp_path)
        with caplog.at_level(logging.ERROR):
            await store.init()
        assert store.sealing_status()["state"] == "spooled"
        try:
            rid = await store.record("conversation", dict(SENSITIVE), summary=SUMMARY)
            assert rid > 0
            rec = last_record(tmp_path / "archive")
            assert rec["secret_schema"] == 2 and "sealing" not in rec  # the line says nothing about spool
            assert (await store.reveal(rec))["data"]["content"] == SENSITIVE["content"]
            assert store.sealing_status()["counts"]["spooled"] >= 1
        finally:
            await store.close()
        _no_plaintext_anywhere(tmp_path, TOKEN, TOKEN2)
        assert list((tmp_path / "keys" / "spool").glob("*.key"))
        for r in caplog.records:
            assert TOKEN not in r.getMessage()
    # ML-KEM is back: the next init re-wraps and the spool goes away
    store2 = _store(tmp_path)
    await store2.init()
    await store2.wait_background()
    try:
        assert store2.sealing_status()["state"] == "ready"
        assert not list((tmp_path / "keys" / "spool").glob("*.key"))
        rec = json.loads(jsonl_lines(tmp_path / "archive")[0])
        revealed = await store2.reveal(rec)
        assert revealed["data"]["content"] == SENSITIVE["content"]
    finally:
        await store2.close()
    assert not list((tmp_path / "keys" / "spool").glob("*.key"))
    assert not list((tmp_path / "keys" / "wraps").glob("spool-*.jsonl"))
    _no_plaintext_anywhere(tmp_path, TOKEN, TOKEN2)


@pytest.mark.asyncio
async def test_option_a_redacts_loudly_when_nothing_can_seal(tmp_path, kw, monkeypatch, caplog):
    _force_unavailable(monkeypatch, kw)
    store = _store(tmp_path)
    with caplog.at_level(logging.ERROR):
        await store.init()  # never raises for sealing
    try:
        assert store.sealing_status()["state"] == "unavailable"
        rid = await store.record("conversation", dict(SENSITIVE), summary=SUMMARY)
        assert rid > 0
        rec = last_record(tmp_path / "archive")
        assert rec["sealing"] == "unavailable"
        assert "enc_spans" not in rec and "secret_schema" not in rec
        assert "[REDACTED:anthropic_key]" in rec["data"]["content"]
        assert "[REDACTED:github_pat]" in rec["data"]["result"]  # whole record, not five keys
        assert store.verify_entry(jsonl_lines(tmp_path / "archive")[-1])
        # memory still works: search and a clean record
        await store.record("conversation", {"content": "searchable words here"})
        assert await store.search_fts("searchable")
        assert store.sealing_status()["counts"]["redacted"] == 1
    finally:
        await store.close()
    _no_plaintext_anywhere(tmp_path, TOKEN, TOKEN2)
    assert not (tmp_path / "keys").exists()
    assert "Secret sealing is off" in "\n".join(r.getMessage() for r in caplog.records)
    for r in caplog.records:
        assert TOKEN not in r.getMessage() and str(tmp_path) not in r.getMessage()


@pytest.mark.asyncio
async def test_spool_unwritable_falls_through_to_option_a(tmp_path, kw, monkeypatch):
    _force_spool(monkeypatch, kw)
    (tmp_path / "keys").write_text("a file, not a directory")
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": "x " + TOKEN})
        rec = last_record(tmp_path / "archive")
        assert rec["sealing"] == "unavailable" and "enc_spans" not in rec
    finally:
        await store.close()
    _no_plaintext_anywhere(tmp_path, TOKEN)


@pytest.mark.asyncio
async def test_runtime_hybrid_failure_spools_that_record(tmp_path, kw, monkeypatch):
    _needs_mlkem(kw)
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": "ok " + TOKEN})
        assert store.sealing_status()["state"] == "ready"

        def boom(*a, **k):
            raise RuntimeError("hpke exploded at /secret/path with " + TOKEN)

        monkeypatch.setattr(kw.Sealer, "_hybrid_wrap", boom)
        await store.record("conversation", {"content": "second " + TOKEN2})
        rec = last_record(tmp_path / "archive")
        assert "enc_spans" in rec and "sealing" not in rec
        assert (await store.reveal(rec))["data"]["content"] == "second " + TOKEN2
        assert store.sealing_status()["state"] == "spooled"
    finally:
        await store.close()
    _no_plaintext_anywhere(tmp_path, TOKEN, TOKEN2)


@pytest.mark.asyncio
async def test_unreadable_key_file_never_fails_init_and_never_loses_a_turn(tmp_path, kw, caplog):
    _needs_mlkem(kw)
    s = _store(tmp_path)
    await s.init()
    await s.record("conversation", {"content": "one " + TOKEN})
    await s.close()
    keyfile = tmp_path / "keys" / kw.PRIVATE_KEY_FILE
    keyfile.write_text("garbage")
    garbage = keyfile.read_bytes()
    store = _store(tmp_path)
    with caplog.at_level(logging.ERROR):
        await store.init()
    try:
        st = store.sealing_status()
        assert st["state"] == "spooled" and st["reason"] == "key_unreadable"
        assert "restore keys/ from backup" in st["fix"]
        await store.record("conversation", {"content": "two " + TOKEN2})
        rec = last_record(tmp_path / "archive")
        assert "enc_spans" in rec
    finally:
        await store.close()
    assert keyfile.read_bytes() == garbage  # never replaced
    _no_plaintext_anywhere(tmp_path, TOKEN, TOKEN2)
    for r in caplog.records:
        assert str(tmp_path) not in r.getMessage()


@pytest.mark.asyncio
async def test_missing_key_file_with_wraps_present_is_not_minted(tmp_path, kw):
    _needs_mlkem(kw)
    s = _store(tmp_path)
    await s.init()
    await s.record("conversation", {"content": "one " + TOKEN})
    await s.close()
    (tmp_path / "keys" / kw.PRIVATE_KEY_FILE).unlink()
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": "two " + TOKEN2})
        assert not (tmp_path / "keys" / kw.PRIVATE_KEY_FILE).exists()
        assert store.sealing_status()["state"] == "spooled"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_corrupt_private_intact_public_secret_still_reveals_via_spool(tmp_path, kw):
    _needs_mlkem(kw)
    s = _store(tmp_path)
    await s.init()
    await s.record("conversation", {"content": "one"})
    await s.record("conversation", {"content": "k " + TOKEN})
    good = (tmp_path / "keys" / kw.PRIVATE_KEY_FILE).read_text()
    await s.close()
    priv = json.loads(good)
    seed = bytearray(base64.b64decode(priv["mlkem768_seed"]))
    seed[3] ^= 0x55
    priv["mlkem768_seed"] = base64.b64encode(bytes(seed)).decode()
    (tmp_path / "keys" / kw.PRIVATE_KEY_FILE).write_text(json.dumps(priv))
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": "k2 " + TOKEN2})
        rec = last_record(tmp_path / "archive")
        assert (await store.reveal(rec))["data"]["content"] == "k2 " + TOKEN2
    finally:
        await store.close()
    _no_plaintext_anywhere(tmp_path, TOKEN, TOKEN2)


# ------------------------------------------------------------ crash injection


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["hybrid", "spool"])
async def test_crash_after_wrap_before_line_loses_nothing_and_leaks_nothing(tmp_path, kw, monkeypatch, mode):
    point = "hybrid_appended" if mode == "hybrid" else "spool_appended"
    if mode == "hybrid":
        _needs_mlkem(kw)
    else:
        _force_spool(monkeypatch, kw)
    store = _store(tmp_path)
    await store.init()
    try:
        first = await store.record("conversation", {"content": "first " + TOKEN})
        seen = crash_at(monkeypatch, kw, point, nth=1)
        with pytest.raises(Crash):
            await store.record("conversation", {"content": "second " + TOKEN2})
        assert seen["n"] == 1
        monkeypatch.setattr(kw, "_crash_hook", lambda name: None)
        # the wrap is on disk, the archive line is not
        lines = jsonl_lines(tmp_path / "archive")
        assert len(lines) == 1
        # the store carries on and every earlier record still opens
        third = await store.record("conversation", {"content": "third " + TOKEN2})
        assert third > first
        recs = [json.loads(x) for x in jsonl_lines(tmp_path / "archive")]
        assert [(await store.reveal(r))["data"]["content"] for r in recs] == ["first " + TOKEN, "third " + TOKEN2]
    finally:
        await store.close()
    _no_plaintext_anywhere(tmp_path, TOKEN, TOKEN2)


@pytest.mark.asyncio
async def test_wrap_is_on_disk_before_the_line_is_written(tmp_path, kw, monkeypatch):
    _needs_mlkem(kw)
    store = _store(tmp_path)
    await store.init()
    order = []
    real = kw.Sealer.wrap

    def spy(self, dek, dek_id, line_key=None):
        out = real(self, dek, dek_id, line_key)
        wraps = list((tmp_path / "keys" / "wraps").glob("*.jsonl"))
        order.append(("wrapped", dek_id, bool(wraps) and dek_id in wraps[0].read_text(), len(jsonl_lines(tmp_path / "archive")) if (tmp_path / "archive").exists() else 0))
        return out

    monkeypatch.setattr(kw.Sealer, "wrap", spy)
    try:
        await store.record("conversation", {"content": "x " + TOKEN})
    finally:
        await store.close()
    assert order and order[0][2] is True and order[0][3] == 0


# ------------------------------------------------------------ concurrency


_WRITER = r"""
import asyncio, sys, json
from taosmd.archive import ArchiveStore
root, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
async def main():
    s = ArchiveStore(archive_dir=root + "/archive", index_path=root + "/archive-index.db", keys_dir=root + "/keys")
    await s.init()
    ids = []
    for i in range(n):
        ids.append(await s.record("conversation", {"content": "%s-%d ghp_%s" % (tag, i, (tag * 40)[:40])}))
    await s.close()
    print(json.dumps(ids))
asyncio.run(main())
"""


def test_two_processes_record_secrets_into_one_store(tmp_path, kw):
    _needs_mlkem(kw)
    root = tmp_path / "data"
    root.mkdir()
    procs = [run_py(_WRITER, str(root), tag, "8", home=tmp_path / "home") for tag in ("A", "B")]
    ids = []
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, err
        ids += json.loads(out.strip().splitlines()[-1])
    assert len(set(ids)) == 16
    lines = [json.loads(x) for x in jsonl_lines(root / "archive")]
    assert len(lines) == 16

    import asyncio

    async def check():
        s = ArchiveStore(archive_dir=root / "archive", index_path=root / "archive-index.db", keys_dir=root / "keys")
        await s.init()
        try:
            for rec in lines:
                got = await s.reveal(rec)
                tag = got["data"]["content"].split("-")[0]
                assert ("ghp_" + (tag * 40)[:40]) in got["data"]["content"]
        finally:
            await s.close()

    asyncio.run(check())
    _no_plaintext_anywhere(root, "ghp_" + "A" * 40, "ghp_" + "B" * 40)


# ------------------------------------------------------------ status / health


@pytest.mark.asyncio
async def test_status_texts_and_counts(tmp_path, kw, monkeypatch):
    _force_spool(monkeypatch, kw)
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": "x " + TOKEN})
        st = store.sealing_status()
        assert st["state"] == "spooled" and st["reason"] == "mlkem_unsupported"
        assert "Memory still works" in st["message"] and "cryptography 50+" in st["message"]
        assert st["spooled_entries"] == 1
        blob = json.dumps(st)
        assert str(tmp_path) not in blob and TOKEN not in blob
    finally:
        await store.close()


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode())


@pytest.mark.parametrize("which,expect", [("ready", "ready"), ("spool", "spooled"), ("off", "unavailable")])
def test_health_shows_the_state_enum_only(tmp_path, kw, monkeypatch, which, expect):
    if which == "ready":
        _needs_mlkem(kw)
    elif which == "spool":
        _force_spool(monkeypatch, kw)
    else:
        _force_unavailable(monkeypatch, kw)
    from taosmd import api as taosmd_api
    from taosmd import http_server

    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))
    httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        body = _get(f"http://{host}:{port}/health")
    finally:
        httpd.shutdown()
        httpd.server_close()
        for stores in list(taosmd_api._stores_cache.values()):
            httpd.service_loop.run(stores["archive"].close())
        httpd.service_loop.close()
    assert body["status"] == "ok"  # status is not degraded by this
    assert body["sealing"] == expect
    assert isinstance(body["sealing"], str)
    assert body["sealing_redacted"] is False
    blob = json.dumps(body)
    assert str(tmp_path) not in blob and "reason" not in blob and "fix" not in blob


# ------------------------------------------------------ guards added in review


@pytest.mark.asyncio
async def test_the_plaintext_scan_has_teeth_and_covers_the_wal(tmp_path, kw):
    """Scan while the store is OPEN (the sqlite -wal exists), with a positive control."""
    _needs_mlkem(kw)
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"content": "MARKERWORD42 " + TOKEN})
        found = files_containing(tmp_path, "MARKERWORD42")
        names = {Path(f).name for f in found}
        assert any(n.endswith(".jsonl") for n in names)  # the raw line
        assert any(n.startswith("archive-index.db") for n in names)  # db or its -wal
        assert files_containing(tmp_path, TOKEN) == []
        wal = tmp_path / "archive-index.db-wal"
        assert wal.exists() and wal.stat().st_size > 0  # the scan really read a live WAL
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_every_log_level_is_free_of_the_secret_on_a_failing_path(tmp_path, kw, monkeypatch, caplog):
    _needs_mlkem(kw)
    store = _store(tmp_path)
    caplog.set_level(logging.DEBUG)
    await store.init()
    try:
        def boom(*a, **k):
            raise RuntimeError("exploded with " + TOKEN)

        monkeypatch.setattr(kw.Sealer, "_hybrid_wrap", boom)
        monkeypatch.setattr(kw.Sealer, "_spool_wrap", boom)
        await store.record("conversation", {"content": "x " + TOKEN})
        rec = last_record(tmp_path / "archive")
        assert rec["sealing"] == "unavailable"
    finally:
        await store.close()
    for r in caplog.records:
        assert TOKEN not in r.getMessage() and TOKEN not in str(r.exc_info)
    _no_plaintext_anywhere(tmp_path, TOKEN)


_SUBPROC = r"""
import asyncio, logging, sys, json
mode = sys.argv[2]
if mode == "absent":
    sys.modules["cryptography"] = None
elif mode == "old":
    sys.modules["cryptography.hazmat.primitives.hpke"] = None
logging.basicConfig(level=logging.ERROR, stream=sys.stderr, format="%(message)s")
from taosmd.archive import ArchiveStore
root = sys.argv[1]
async def main():
    s = ArchiveStore(archive_dir=root + "/archive", index_path=root + "/archive-index.db", keys_dir=root + "/keys")
    await s.init()
    for i in range(3):
        await s.record("conversation", {"content": "k ghp_" + "Z" * 40})
    st = s.sealing_status()
    await s.close()
    print(json.dumps({"state": st["state"], "reason": st["reason"], "counts": st["counts"]}))
asyncio.run(main())
"""


@pytest.mark.parametrize("mode,state,reason", [("absent", "unavailable", "crypto_missing"), ("old", "spooled", "crypto_old")])
def test_really_missing_or_old_cryptography(tmp_path, mode, state, reason):
    root = tmp_path / "data"
    root.mkdir()
    p = run_py(_SUBPROC, str(root), mode, home=tmp_path / "home")
    out, err = p.communicate(timeout=120)
    assert p.returncode == 0, err
    got = json.loads(out.strip().splitlines()[-1])
    assert got["state"] == state and got["reason"] == reason
    assert err.count("Secret sealing is") == 1  # once per start, not once per record
    assert TOKEN2 not in err and TOKEN2 not in out
    _no_plaintext_anywhere(root, TOKEN2)
    rec = last_record(root / "archive")
    if mode == "absent":
        assert rec["sealing"] == "unavailable" and got["counts"]["redacted"] == 3
    else:
        assert "enc_spans" in rec and got["counts"]["spooled"] == 3


@pytest.mark.asyncio
async def test_both_key_files_deleted_is_not_a_fresh_start(tmp_path, kw):
    _needs_mlkem(kw)
    s = _store(tmp_path)
    await s.init()
    await s.record("conversation", {"content": "one " + TOKEN})
    await s.close()
    (tmp_path / "keys" / kw.PRIVATE_KEY_FILE).unlink()
    (tmp_path / "keys" / kw.PUBLIC_KEY_FILE).unlink()
    store = _store(tmp_path)
    await store.init()
    try:
        assert store.sealing_status()["state"] == "spooled"
        await store.record("conversation", {"content": "two " + TOKEN2})
        assert not (tmp_path / "keys" / kw.PRIVATE_KEY_FILE).exists()
        assert "enc_spans" in last_record(tmp_path / "archive")
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value", [("v", 2), ("v", True), ("alg", "A128GCM")])
async def test_span_with_unknown_version_or_alg_gets_a_clear_refusal(tmp_path, kw, field, value):
    store, recs = await _sealed_two(tmp_path, kw)
    try:
        rec = copy.deepcopy(recs[0])
        rec["seal"][field] = value
        with pytest.raises(kw.UnsupportedFormat) as err:
            await store.reveal(rec)
        assert "unsupported" in str(err.value)
    finally:
        await store.close()
