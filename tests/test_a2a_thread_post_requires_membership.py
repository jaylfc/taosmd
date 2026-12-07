"""Posting to a thread that has membership rows needs an active member.

Applies to ``POST /a2a/send`` and ``POST /a2a/import``. The poster is the
verified token ``sub``. A tokenless post to such a thread is 401 even in warn
mode; a verified non-member (or a removed member) is 403. Threads with no
membership rows keep their existing behaviour. Refusals write nothing.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request

import pytest

pytest.importorskip("jwt")
pytest.importorskip("cryptography")

import jwt as pyjwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from taosmd import api as taosmd_api
from taosmd import config as cfg
from taosmd import http_server, registry_auth, service
from taosmd.registry_auth import REGISTRY_ISS

_PRIV = Ed25519PrivateKey.generate()
PRIV_PEM = _PRIV.private_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PrivateFormat.PKCS8,
    encryption_algorithm=serialization.NoEncryption(),
).decode()
PUB_PEM = _PRIV.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
).decode()

OWNER, MEMBER, OUTSIDER = "principal-owner", "principal-member", "principal-outsider"
MEMBER_THREAD, OPEN_THREAD = "member-thread", "open-thread"


def _token(sub):
    return pyjwt.encode({"sub": sub, "iss": REGISTRY_ISS}, PRIV_PEM, algorithm="EdDSA")


def _post(url, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode() or "{}")


def _opener(url, token=None):
    if url.endswith("pubkey"):
        return json.dumps({"pubkey": PUB_PEM})
    return json.dumps([])


@pytest.fixture(params=["warn", "enforce"])
def srv(request, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    if request.param == "enforce":
        cfg.set_a2a_auth_enforce(True, str(data_dir))
    verifier = registry_auth.verifier_from_url(
        "http://reg.test", opener=_opener, expected_iss=REGISTRY_ISS,
    )
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir), verifier=verifier)
    httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    httpd.service_loop.run(service.a2a_create_thread(
        thread=MEMBER_THREAD, participants=[MEMBER], agent=OWNER, data_dir=str(data_dir),
    ))
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://{host}:{port}", data_dir, httpd, request.param
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        httpd.service_loop.close()


def _state(data_dir):
    out = []
    for name, table in (("archive-index.db", "archive_index"), ("archive-index.db", "a2a_import_dedup")):
        db = sqlite3.connect(str(data_dir / name))
        try:
            out.append(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        finally:
            db.close()
    return tuple(out)


def _send(base, sender, thread, token=None, body="hi"):
    return _post(f"{base}/a2a/send", {"from": sender, "body": body, "thread": thread}, token)


def _import(base, envs, token=None):
    return _post(f"{base}/a2a/import", {"envelopes": envs}, token)


def _env(sender, thread, body="hi"):
    return {"from": sender, "body": body, "thread": thread}


def test_non_member_send_is_403_and_writes_nothing(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _send(base, OUTSIDER, MEMBER_THREAD, _token(OUTSIDER))
    assert (s, body.get("error")) == (403, "not a member of this thread")
    assert _state(data_dir) == before


def test_tokenless_send_to_member_thread_is_401(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _send(base, MEMBER, MEMBER_THREAD)
    assert s == 401, body
    assert _state(data_dir) == before


def test_non_member_import_is_403_and_writes_nothing(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _import(base, [_env(OUTSIDER, MEMBER_THREAD)], _token(OUTSIDER))
    assert (s, body.get("error")) == (403, "not a member of this thread")
    assert _state(data_dir) == before


def test_tokenless_import_to_member_thread_is_401(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _import(base, [_env(MEMBER, MEMBER_THREAD)])
    # The import route refuses any tokenless request first (import hardening).
    assert (s, body.get("error")) == (401, "a2a import requires a verified token")
    assert _state(data_dir) == before


def test_mixed_import_batch_refused_whole(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _import(
        base, [_env(OUTSIDER, OPEN_THREAD), _env(OUTSIDER, MEMBER_THREAD)], _token(OUTSIDER),
    )
    assert (s, body.get("error")) == (403, "not a member of this thread")
    assert _state(data_dir) == before


def test_member_send_and_import_work(srv):
    base, _, _, _ = srv
    s, body = _send(base, MEMBER, MEMBER_THREAD, _token(MEMBER))
    assert s == 200, body
    s, body = _import(base, [_env(OWNER, MEMBER_THREAD)], _token(OWNER))
    assert s == 200 and body["imported"] == 1, body


def test_open_thread_warn_mode_tokenless_send_still_accepted(srv):
    base, data_dir, _, mode = srv
    s, body = _send(base, OUTSIDER, OPEN_THREAD)
    if mode == "warn":
        assert s == 200, body
    else:
        assert s == 401, body


def test_open_thread_non_member_token_still_posts(srv):
    base, _, _, _ = srv
    s, body = _send(base, OUTSIDER, OPEN_THREAD, _token(OUTSIDER))
    assert s == 200, body


def test_removed_member_is_refused(srv):
    base, data_dir, httpd, _ = srv
    httpd.service_loop.run(service.a2a_remove_member(
        thread=MEMBER_THREAD, principal_id=MEMBER, agent=OWNER, data_dir=str(data_dir),
    ))
    before = _state(data_dir)
    s, body = _send(base, MEMBER, MEMBER_THREAD, _token(MEMBER))
    assert (s, body.get("error")) == (403, "not a member of this thread")
    s, body = _import(base, [_env(MEMBER, MEMBER_THREAD)], _token(MEMBER))
    assert s == 403, body
    assert _state(data_dir) == before


def test_warn_mode_tokenless_send_error_string(srv):
    base, _, _, mode = srv
    if mode != "warn":
        pytest.skip("enforce mode answers from the registry auth path")
    s, body = _send(base, MEMBER, MEMBER_THREAD)
    assert (s, body.get("error")) == (401, "thread posts require a verified token")


# ---------------------------------------------------------------------------
# Review follow-ups: thread type, renamed channels, claiming, atomicity
# ---------------------------------------------------------------------------

import asyncio  # noqa: E402

from taosmd.admin import A2AAdminState  # noqa: E402


def _rows(data_dir):
    db = sqlite3.connect(str(data_dir / "archive-index.db"))
    try:
        return db.execute(
            "SELECT app_id, data_json FROM archive_index WHERE event_type='a2a'"
        ).fetchall()
    finally:
        db.close()


def _make_thread(httpd, data_dir, name, members=(MEMBER,)):
    httpd.service_loop.run(service.a2a_create_thread(
        thread=name, participants=list(members), agent=OWNER, data_dir=str(data_dir),
    ))


def test_non_string_thread_send_is_400_and_writes_nothing(srv):
    base, data_dir, httpd, _ = srv
    _make_thread(httpd, data_dir, "123")
    before = _state(data_dir)
    for tok in (_token(OUTSIDER), None):
        for bad in (123, 1.5, True, ["123"], {"a": 1}, ""):
            s, body = _post(
                f"{base}/a2a/send",
                {"from": OUTSIDER, "body": "bypass", "thread": bad}, tok,
            )
            assert s in (400, 401), (bad, tok is None, s, body)
            if tok is not None:
                assert s == 400, (bad, body)
    assert _state(data_dir) == before


def test_post_gate_refuses_non_string_thread_entries(srv):
    # The gate itself fails closed on a non-string entry (defence in depth).
    base, data_dir, httpd, _ = srv
    _make_thread(httpd, data_dir, "123")
    refusal, result = httpd.service_loop.run(service.a2a_guarded_post(
        [123], MEMBER, lambda: asyncio.sleep(0, result={"wrote": True}),
        data_dir=str(data_dir),
    ))
    assert refusal is not None and result is None


def test_alias_send_to_member_thread_by_outsider_is_403(srv):
    base, data_dir, httpd, _ = srv
    A2AAdminState(str(data_dir)).add_alias("old-name", MEMBER_THREAD)
    before = _state(data_dir)
    s, body = _send(base, OUTSIDER, "old-name", _token(OUTSIDER))
    assert (s, body.get("error")) == (403, "not a member of this thread")
    assert _state(data_dir) == before


def test_alias_import_to_member_thread_by_outsider_is_403(srv):
    base, data_dir, httpd, _ = srv
    A2AAdminState(str(data_dir)).add_alias("old-name", MEMBER_THREAD)
    before = _state(data_dir)
    s, body = _import(base, [_env(OUTSIDER, "old-name")], _token(OUTSIDER))
    assert (s, body.get("error")) == (403, "not a member of this thread")
    assert _state(data_dir) == before


def test_member_can_post_through_alias(srv):
    base, data_dir, httpd, _ = srv
    A2AAdminState(str(data_dir)).add_alias("old-name", MEMBER_THREAD)
    s, body = _send(base, MEMBER, "old-name", _token(MEMBER))
    assert s == 200, body
    s, body = _import(base, [_env(MEMBER, "old-name", "again")], _token(MEMBER))
    assert s == 200, body


def test_renamed_member_thread_new_name_is_not_open(srv):
    base, data_dir, httpd, _ = srv
    A2AAdminState(str(data_dir)).add_alias(MEMBER_THREAD, "new-name")
    before = _state(data_dir)
    s, body = _send(base, OUTSIDER, "new-name", _token(OUTSIDER))
    assert s == 403, body
    s, body = _import(base, [_env(OUTSIDER, "new-name")], _token(OUTSIDER))
    assert s == 403, body
    assert _state(data_dir) == before
    s, body = _send(base, MEMBER, "new-name", _token(MEMBER))
    assert s == 200, body


def test_legacy_alias_shares_the_member_set(srv):
    base, data_dir, httpd, _ = srv
    A2AAdminState(str(data_dir)).add_alias(MEMBER_THREAD, "carried-name")
    members = httpd.service_loop.run(
        service.a2a_list_members(thread="carried-name", data_dir=str(data_dir))
    )
    assert {m["principal_id"] for m in members} == {OWNER, MEMBER}
    assert {m["role"] for m in members if m["principal_id"] == OWNER} == {"owner"}


def test_claiming_a_thread_with_history_is_409(srv):
    base, data_dir, httpd, _ = srv
    s, body = _send(base, MEMBER, "general", _token(MEMBER))
    assert s == 200, body
    before = _state(data_dir)
    s, body = _post(
        f"{base}/a2a/threads", {"thread": "general", "participants": [OUTSIDER]},
        _token(OUTSIDER),
    )
    assert (s, body.get("error")) == (409, "thread already exists")
    assert _state(data_dir) == before
    s, body = _send(base, MEMBER, "general", _token(MEMBER))
    assert s == 200, body


def test_creating_an_existing_member_thread_is_409(srv):
    base, data_dir, httpd, _ = srv
    s, body = _post(
        f"{base}/a2a/threads", {"thread": MEMBER_THREAD, "participants": [OUTSIDER]},
        _token(OUTSIDER),
    )
    assert (s, body.get("error")) == (409, "thread already exists")


def test_creating_a_fresh_thread_still_works(srv):
    base, _, _, _ = srv
    s, body = _post(
        f"{base}/a2a/threads", {"thread": "fresh-thread", "participants": [MEMBER]},
        _token(OWNER),
    )
    assert s == 200 and body["created"] is True, body


@pytest.fixture
def admin_srv(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    cfg.set_admin_token("admin-secret-token", data_dir=str(data_dir))
    verifier = registry_auth.verifier_from_url(
        "http://reg.test", opener=_opener, expected_iss=REGISTRY_ISS,
    )
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir), verifier=verifier)
    httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://{host}:{port}", data_dir
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        httpd.service_loop.close()


def _post_h(url, payload, token, extra):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}", **extra}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode() or "{}")


def test_admin_token_caller_may_convert_an_existing_thread(admin_srv):
    base, data_dir = admin_srv
    assert _send(base, MEMBER, "general", _token(MEMBER))[0] == 200
    payload = {"thread": "general", "participants": [MEMBER]}
    s, body = _post_h(f"{base}/a2a/threads", payload, _token(OWNER), {"X-Taosmd-Admin-Token": "wrong"})
    assert s == 409, body
    s, body = _post_h(
        f"{base}/a2a/threads", payload, _token(OWNER),
        {"X-Taosmd-Admin-Token": "admin-secret-token"},
    )
    assert s == 200 and body["created"] is True, body


def test_membership_check_and_write_are_atomic_against_removal(srv):
    base, data_dir, httpd, _ = srv
    dd = str(data_dir)

    async def scenario():
        order = []

        async def write():
            order.append("write-start")
            await asyncio.sleep(0.15)
            order.append("write-end")
            return {"ok": True}

        post = asyncio.ensure_future(service.a2a_guarded_post(
            [MEMBER_THREAD], MEMBER, write, data_dir=dd,
        ))
        await asyncio.sleep(0.03)
        await service.a2a_remove_member(
            thread=MEMBER_THREAD, principal_id=MEMBER, agent=OWNER, data_dir=dd,
        )
        order.append("removed")
        refusal, result = await post
        return order, refusal, result

    order, refusal, result = httpd.service_loop.run(scenario())
    assert refusal is None and result == {"ok": True}
    assert order == ["write-start", "write-end", "removed"]


# ---------------------------------------------------------------------------
# Round 2: one membership set per group of linked names
# ---------------------------------------------------------------------------

NEWBIE = "principal-newbie"


def _rename(httpd, data_dir, old, new):
    httpd.service_loop.run(service.admin_a2a_rename_channel(old, new, data_dir=str(data_dir)))


def _remove(httpd, data_dir, thread, who):
    return httpd.service_loop.run(service.a2a_remove_member(
        thread=thread, principal_id=who, agent=OWNER, data_dir=str(data_dir),
    ))


def _get(url, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode() or "{}")


def test_open_rename_then_rename_back_leaves_no_cycle(srv):
    base, data_dir, httpd, _ = srv
    _rename(httpd, data_dir, "open-a", "open-b")
    _rename(httpd, data_dir, "open-b", "open-a")
    assert A2AAdminState(str(data_dir)).channel_aliases() == {"open-b": "open-a"}
    assert _send(base, OUTSIDER, "open-a", _token(OUTSIDER))[0] == 200
    assert _send(base, OUTSIDER, "open-b", _token(OUTSIDER))[0] == 200


def test_removed_member_cannot_post_to_either_name_of_a_legacy_cycle(srv):
    base, data_dir, httpd, _ = srv
    state = A2AAdminState(str(data_dir))
    state.add_alias(MEMBER_THREAD, "renamed")
    state.add_alias("renamed", MEMBER_THREAD)  # a cycle left on disk
    _remove(httpd, data_dir, MEMBER_THREAD, MEMBER)
    before = _state(data_dir)
    for name in (MEMBER_THREAD, "renamed"):
        s, body = _send(base, MEMBER, name, _token(MEMBER))
        assert (s, body.get("error")) == (403, "not a member of this thread"), name
        s, body = _import(base, [_env(MEMBER, name)], _token(MEMBER))
        assert s == 403, (name, body)
    assert _state(data_dir) == before
    for name in (MEMBER_THREAD, "renamed"):
        assert _send(base, OWNER, name, _token(OWNER))[0] == 200


def test_member_added_after_rename_can_post_to_both_names(srv):
    base, data_dir, httpd, _ = srv
    A2AAdminState(str(data_dir)).add_alias(MEMBER_THREAD, "new-name")
    s, body = _post(f"{base}/a2a/threads/new-name/members", {"principal_id": NEWBIE}, _token(OWNER))
    assert s == 200 and body["added"] is True, body
    for name in ("new-name", MEMBER_THREAD):
        s, body = _send(base, NEWBIE, name, _token(NEWBIE))
        assert s == 200, (name, body)
    assert _send(base, OUTSIDER, "new-name", _token(OUTSIDER))[0] == 403


def test_member_removed_after_rename_is_refused_on_both_names(srv):
    base, data_dir, httpd, _ = srv
    A2AAdminState(str(data_dir)).add_alias(MEMBER_THREAD, "new-name")
    _remove(httpd, data_dir, "new-name", MEMBER)
    for name in ("new-name", MEMBER_THREAD):
        assert _send(base, MEMBER, name, _token(MEMBER))[0] == 403, name


def test_old_name_read_stays_gated_after_rename(srv):
    base, data_dir, httpd, _ = srv
    assert _send(base, MEMBER, MEMBER_THREAD, _token(MEMBER))[0] == 200
    A2AAdminState(str(data_dir)).add_alias(MEMBER_THREAD, "new-name")
    for name in (MEMBER_THREAD, "new-name"):
        s, _ = _get(f"{base}/a2a/threads/{name}/messages", _token(OUTSIDER))
        assert s == 403, name
        s, _ = _get(f"{base}/a2a/threads/{name}/messages", _token(MEMBER))
        assert s == 200, name


def test_legacy_alias_cycle_is_gated_by_the_one_member_set(srv):
    base, data_dir, httpd, _ = srv
    state = A2AAdminState(str(data_dir))
    # Left over from before this change: a two-way alias, rows under one name only.
    state.add_alias("aaa-legacy", MEMBER_THREAD)
    state.add_alias(MEMBER_THREAD, "aaa-legacy")
    before = _state(data_dir)
    for name in ("aaa-legacy", MEMBER_THREAD):
        assert _send(base, OUTSIDER, name, _token(OUTSIDER))[0] == 403, name
        assert _import(base, [_env(OUTSIDER, name)], _token(OUTSIDER))[0] == 403, name
    assert _state(data_dir) == before
    assert _send(base, MEMBER, "aaa-legacy", _token(MEMBER))[0] == 200
    _remove(httpd, data_dir, MEMBER_THREAD, MEMBER)
    for name in ("aaa-legacy", MEMBER_THREAD):
        assert _send(base, MEMBER, name, _token(MEMBER))[0] == 403, name


def test_legacy_plain_alias_with_rows_under_the_old_name(srv):
    base, data_dir, httpd, _ = srv
    A2AAdminState(str(data_dir)).add_alias(MEMBER_THREAD, "legacy-new")
    assert _send(base, OUTSIDER, "legacy-new", _token(OUTSIDER))[0] == 403
    assert _send(base, MEMBER, "legacy-new", _token(MEMBER))[0] == 200
    _remove(httpd, data_dir, MEMBER_THREAD, MEMBER)
    assert _send(base, MEMBER, "legacy-new", _token(MEMBER))[0] == 403


def test_alias_set_is_read_inside_the_lock(srv):
    base, data_dir, httpd, _ = srv
    dd = str(data_dir)

    async def scenario():
        async with service._membership_lock():
            post = asyncio.ensure_future(service.a2a_guarded_post(
                ["late-alias"], OUTSIDER, lambda: asyncio.sleep(0, result={"wrote": True}),
                data_dir=dd,
            ))
            await asyncio.sleep(0.05)  # the post is now waiting on the lock
            A2AAdminState(dd).add_alias("late-alias", MEMBER_THREAD)
        return await post

    refusal, result = httpd.service_loop.run(scenario())
    assert refusal is not None and refusal[0] == 403 and result is None


def _rows_by_thread(data_dir):
    db = sqlite3.connect(str(data_dir / "a2a-membership.db"))
    try:
        return sorted(db.execute("SELECT thread, principal_id FROM a2a_membership"))
    finally:
        db.close()


def _rename_refused(httpd, data_dir, old, new):
    with pytest.raises(service.MembersOnlyRenameError) as exc:
        httpd.service_loop.run(
            service.admin_a2a_rename_channel(old, new, data_dir=str(data_dir))
        )
    assert str(exc.value) == "members-only threads cannot be renamed"


def test_renaming_a_members_only_thread_is_refused_and_moves_nothing(srv):
    base, data_dir, httpd, _ = srv
    rows = _rows_by_thread(data_dir)
    aliases = A2AAdminState(str(data_dir)).channel_aliases()
    _rename_refused(httpd, data_dir, MEMBER_THREAD, "new-name")
    assert _rows_by_thread(data_dir) == rows
    assert A2AAdminState(str(data_dir)).channel_aliases() == aliases
    assert _send(base, OUTSIDER, MEMBER_THREAD, _token(OUTSIDER))[0] == 403


def test_repointing_an_old_alias_of_a_members_only_thread_is_refused(srv):
    # R3-1: old -> member-thread left on disk; re-pointing it must not move
    # the group's members or open the thread.
    base, data_dir, httpd, _ = srv
    A2AAdminState(str(data_dir)).add_alias("old", MEMBER_THREAD)
    rows = _rows_by_thread(data_dir)
    _rename_refused(httpd, data_dir, "old", "elsewhere")
    assert _rows_by_thread(data_dir) == rows
    assert A2AAdminState(str(data_dir)).channel_aliases() == {"old": MEMBER_THREAD}
    assert _send(base, OUTSIDER, MEMBER_THREAD, _token(OUTSIDER))[0] == 403
    assert _send(base, OUTSIDER, "old", _token(OUTSIDER))[0] == 403
    s, _ = _get(f"{base}/a2a/threads/{MEMBER_THREAD}/messages", _token(OUTSIDER))
    assert s == 403


def test_renaming_onto_a_members_only_thread_is_refused(srv):
    # R3-2: both directions, and through an alias of the target.
    base, data_dir, httpd, _ = srv
    _make_thread(httpd, data_dir, "other-members", members=("bmember",))
    rows = _rows_by_thread(data_dir)
    _rename_refused(httpd, data_dir, MEMBER_THREAD, "other-members")
    _rename_refused(httpd, data_dir, "other-members", MEMBER_THREAD)
    _rename_refused(httpd, data_dir, "open-source", "other-members")
    A2AAdminState(str(data_dir)).add_alias("alias-of-other", "other-members")
    _rename_refused(httpd, data_dir, "open-source", "alias-of-other")
    assert _rows_by_thread(data_dir) == rows
    assert _send(base, "bmember", MEMBER_THREAD, _token("bmember"))[0] == 403
    assert _send(base, MEMBER, MEMBER_THREAD, _token(MEMBER))[0] == 200


def test_open_to_open_rename_still_works(srv):
    base, data_dir, httpd, _ = srv
    _rename(httpd, data_dir, "open-one", "open-two")
    assert A2AAdminState(str(data_dir)).channel_aliases() == {"open-one": "open-two"}
    assert _send(base, OUTSIDER, "open-one", _token(OUTSIDER))[0] == 200


def test_members_only_rename_over_http_is_409(admin_srv):
    base, data_dir = admin_srv
    s, body = _post(f"{base}/a2a/threads", {"thread": "hm-thread", "participants": [MEMBER]}, _token(OWNER))
    assert s == 200, body
    s, body = _post(
        f"{base}/a2a/admin/rename-channel", {"from": "hm-thread", "to": "hm-new"},
        "admin-secret-token",
    )
    assert (s, body.get("error")) == (409, "members-only threads cannot be renamed")
    s, body = _post(
        f"{base}/a2a/admin/rename-channel", {"from": "open-x", "to": "open-y"},
        "admin-secret-token",
    )
    assert s == 200, body
