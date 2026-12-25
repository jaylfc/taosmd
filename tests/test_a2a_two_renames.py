"""A channel renamed twice is listed and read under its last name.

Regression: a->b->c. Sends follow the whole chain; reads/listings used to
follow one rename only, so the middle name leaked and a's history was lost.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import urllib.error
import urllib.request

import pytest

from taosmd import api as taosmd_api
from taosmd import config as cfg
from taosmd import http_server, service
from taosmd.admin import A2AAdminState

pytest.importorskip("jwt")
pytest.importorskip("cryptography")

import jwt as pyjwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def _patch_embedder(stores: dict) -> None:
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


@pytest.fixture
def isolated_data_dir(tmp_path, monkeypatch):
    data_dir = tmp_path / "taosmd-two-renames"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    stores = asyncio.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)
    yield data_dir
    for s in list(taosmd_api._stores_cache.values()):
        for store in (s.get("archive"), s.get("vector"), s.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass


def _send_three(dd: str) -> list[int]:
    """One message each in a, b and c, sent BEFORE the renames. Returns ids."""
    ids = []
    ids.append(asyncio.run(service.a2a_send("alice", "msg-a", thread="a", data_dir=dd))["id"])
    ids.append(asyncio.run(service.a2a_send("bob", "msg-b", thread="b", data_dir=dd))["id"])
    ids.append(asyncio.run(service.a2a_send("carol", "msg-c", thread="c", data_dir=dd))["id"])
    return ids


def _rename_a_b_c(data_dir) -> None:
    admin = A2AAdminState(data_dir)
    admin.add_alias("a", "b")
    admin.add_alias("b", "c")


def test_channels_threads_census_show_last_name_only(isolated_data_dir):
    dd = str(isolated_data_dir)
    _send_three(dd)
    _rename_a_b_c(isolated_data_dir)

    channels = asyncio.run(service.a2a_channels(data_dir=dd))
    assert [c["channel"] for c in channels] == ["c"]
    ch = channels[0]
    assert ch["message_count"] == 3
    assert ch["members"] == ["alice", "bob", "carol"]

    threads = asyncio.run(service.a2a_threads(data_dir=dd))
    assert [t["thread"] for t in threads] == ["c"]
    assert sorted(threads[0]["participants"]) == ["alice", "bob", "carol"]

    census = asyncio.run(service.a2a_sender_census(data_dir=dd))
    assert set(census.keys()) == {"alice", "bob", "carol"}
    for sender in ("alice", "bob", "carol"):
        assert census[sender]["total"] == 1
        assert census[sender]["channels"] == {"c": 1}


def test_feed_c_gives_all_three_messages(isolated_data_dir):
    dd = str(isolated_data_dir)
    ids = _send_three(dd)
    _rename_a_b_c(isolated_data_dir)

    msgs = asyncio.run(service.a2a_feed(thread="c", data_dir=dd))
    assert [m["id"] for m in msgs] == ids
    assert [m["thread"] for m in msgs] == ["a", "b", "c"]


def test_delete_old_names_keeps_c_listed_and_readable(isolated_data_dir):
    dd = str(isolated_data_dir)
    ids = _send_three(dd)
    _rename_a_b_c(isolated_data_dir)

    admin = A2AAdminState(isolated_data_dir)
    admin.delete_channel("a")
    admin.delete_channel("b")

    channels = asyncio.run(service.a2a_channels(data_dir=dd))
    assert [c["channel"] for c in channels] == ["c"]
    assert channels[0]["message_count"] == 3

    msgs = asyncio.run(service.a2a_feed(thread="c", data_dir=dd))
    assert [m["id"] for m in msgs] == ids


def test_delete_final_name_hides_all_three(isolated_data_dir):
    dd = str(isolated_data_dir)
    ids = _send_three(dd)
    _rename_a_b_c(isolated_data_dir)

    A2AAdminState(isolated_data_dir).delete_channel("c")

    assert asyncio.run(service.a2a_channels(data_dir=dd)) == []
    assert asyncio.run(service.a2a_feed(thread="c", data_dir=dd)) == []
    # no old name should surface either
    assert asyncio.run(service.a2a_feed(thread="b", data_dir=dd)) == []
    assert asyncio.run(service.a2a_feed(thread="a", data_dir=dd)) == []
    assert asyncio.run(service.a2a_link_envelopes(ids, data_dir=dd)) == {}


def test_link_envelopes_survive_old_name_delete(isolated_data_dir):
    dd = str(isolated_data_dir)
    ids = _send_three(dd)
    _rename_a_b_c(isolated_data_dir)

    got = asyncio.run(service.a2a_link_envelopes(ids, data_dir=dd))
    assert set(got.keys()) == set(ids)

    A2AAdminState(isolated_data_dir).delete_channel("b")
    got = asyncio.run(service.a2a_link_envelopes(ids, data_dir=dd))
    assert set(got.keys()) == set(ids)


def test_one_rename_only_same_as_master(isolated_data_dir):
    dd = str(isolated_data_dir)
    ids = _send_three(dd)
    A2AAdminState(isolated_data_dir).add_alias("a", "b")

    channels = asyncio.run(service.a2a_channels(data_dir=dd))
    names = sorted(c["channel"] for c in channels)
    assert names == ["b", "c"]
    by_name = {c["channel"]: c for c in channels}
    assert by_name["b"]["message_count"] == 2
    assert sorted(by_name["b"]["members"]) == ["alice", "bob"]
    assert by_name["c"]["message_count"] == 1

    msgs = asyncio.run(service.a2a_feed(thread="b", data_dir=dd))
    assert [m["id"] for m in msgs] == ids[:2]


def test_cycle_resolves_to_smallest_name_no_loop(isolated_data_dir):
    dd = str(isolated_data_dir)
    id_a = asyncio.run(service.a2a_send("alice", "msg-a", thread="a", data_dir=dd))["id"]
    id_b = asyncio.run(service.a2a_send("bob", "msg-b", thread="b", data_dir=dd))["id"]
    admin = A2AAdminState(isolated_data_dir)
    admin.add_alias("a", "b")
    admin.add_alias("b", "a")

    channels = asyncio.run(service.a2a_channels(data_dir=dd))
    assert [c["channel"] for c in channels] == ["a"]
    assert channels[0]["message_count"] == 2
    assert sorted(channels[0]["members"]) == ["alice", "bob"]

    msgs = asyncio.run(service.a2a_feed(thread="a", data_dir=dd))
    assert sorted(m["id"] for m in msgs) == sorted([id_a, id_b])


# ---------------------------------------------------------------------------
# HTTP: read restriction on the middle name b
# ---------------------------------------------------------------------------

ADMIN = "admin-token-for-two-renames"
CANARY_A = "CANARY-A-middle-restrict"
CANARY_B = "CANARY-B-middle-restrict"
ALICE = "alice-two-r"
BOB = "bob-two-r"
CAROL = "carol-two-r"


def _keypair():
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode()
    return priv_pem, pub_pem


PRIV_PEM, PUB_PEM = _keypair()


def _token(sub):
    return pyjwt.encode({"sub": sub}, PRIV_PEM, algorithm="EdDSA")


def _call(method, url, payload=None, token=None):
    headers = {}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


@pytest.fixture
def http_srv(tmp_path, monkeypatch):
    data_dir = tmp_path / "taosmd-two-renames-http"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    cfg.set_admin_token(ADMIN, data_dir=str(data_dir))
    cfg.set_a2a_auth_enforce(False, str(data_dir))

    def fake_opener(url, token=None):
        if url.endswith("pubkey"):
            return json.dumps({"pubkey": PUB_PEM})
        return json.dumps([])

    from taosmd import registry_auth
    verifier = registry_auth.verifier_from_url(
        "http://reg.test", opener=fake_opener, expected_iss=None,
    )
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir), verifier=verifier)
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://{host}:{port}"
    try:
        yield base, str(data_dir)
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        for s in list(taosmd_api._stores_cache.values()):
            for store in (s.get("archive"), s.get("vector"), s.get("kg")):
                if store and hasattr(store, "close"):
                    try:
                        httpd.service_loop.run(store.close())
                    except Exception:
                        pass
        httpd.service_loop.close()


def test_http_middle_name_read_restriction_applies(http_srv):
    base, dd = http_srv
    # one message each in a, b and c, sent BEFORE the renames
    s1, r1 = _call("POST", f"{base}/a2a/send",
                   {"from": ALICE, "body": f"a-body {CANARY_A}", "thread": "a"}, _token(ALICE))
    assert s1 == 200, r1
    s2, r2 = _call("POST", f"{base}/a2a/send",
                   {"from": BOB, "body": f"b-body {CANARY_B}", "thread": "b"}, _token(BOB))
    assert s2 == 200, r2
    s3, r3 = _call("POST", f"{base}/a2a/send",
                   {"from": CAROL, "body": "c-body", "thread": "c"}, _token(CAROL))
    assert s3 == 200, r3

    admin = A2AAdminState(dd)
    admin.add_alias("a", "b")
    admin.add_alias("b", "c")

    # read restriction on the middle name b (only ALICE may read b)
    s, r = _call("POST", f"{base}/a2a/admin/set-channel-acl",
                 {"channel": "b", "read": [ALICE]}, ADMIN)
    assert s == 200, r

    # a caller who may read b gets the messages of a and b
    status, raw = _call("GET", f"{base}/a2a/messages?thread=c", token=_token(ALICE))
    assert status == 200, raw
    body = json.loads(raw)
    bodies = [m["body"] for m in body["messages"]]
    assert any(CANARY_A in b for b in bodies)
    assert any(CANARY_B in b for b in bodies)

    # a caller who may not read b gets no message of a and no message of b
    status, raw = _call("GET", f"{base}/a2a/messages?thread=c", token=_token(CAROL))
    assert status == 200, raw
    body = json.loads(raw)
    bodies = [m["body"] for m in body["messages"]]
    assert not any(CANARY_A in b for b in bodies)
    assert not any(CANARY_B in b for b in bodies)


def test_http_restriction_counts_for_every_name_of_a_cycle(http_srv):
    """A cycle left by older versions: the listing shows it under its smallest
    name, so a restriction on any of its names must hold for that name."""
    base, dd = http_srv
    s, r = _call("POST", f"{base}/a2a/send",
                 {"from": ALICE, "body": f"a-body {CANARY_A}", "thread": "a"}, _token(ALICE))
    assert s == 200, r
    admin = A2AAdminState(dd)
    admin.add_alias("a", "b")
    admin.add_alias("b", "c")
    admin.add_alias("c", "a")
    s, r = _call("POST", f"{base}/a2a/admin/set-channel-acl",
                 {"channel": "b", "read": [ALICE]}, ADMIN)
    assert s == 200, r

    for path in ("/a2a/channels", "/a2a/threads", "/a2a/messages?thread=a"):
        status, raw = _call("GET", f"{base}{path}", token=_token(ALICE))
        assert status == 200, raw
        assert ALICE in raw, path
        status, raw = _call("GET", f"{base}{path}", token=_token(CAROL))
        assert status in (200, 403), raw
        assert ALICE not in raw and CANARY_A not in raw, path


# ---------------------------------------------------------------------------
# Delivery: the same rule for mail
# ---------------------------------------------------------------------------


def test_delivery_judges_a_renamed_channel_by_its_last_name(tmp_path):
    from taosmd.a2a_delivery import Threads

    admin = A2AAdminState(tmp_path)
    admin.add_alias("a", "b")
    admin.add_alias("b", "c")
    admin.delete_channel("a")
    admin.delete_channel("b")
    assert [Threads(tmp_path).is_hidden(n) for n in "abc"] == [False] * 3
    admin.delete_channel("c")
    assert [Threads(tmp_path).is_hidden(n) for n in "abc"] == [True] * 3


def test_delivery_gives_a_cycle_one_name(tmp_path):
    from taosmd.a2a_delivery import Threads

    admin = A2AAdminState(tmp_path)
    admin.add_alias("a", "b")
    admin.add_alias("b", "a")
    assert [sorted(Threads(tmp_path).names(n)) for n in "ab"] == [["a", "b"]] * 2
    assert [Threads(tmp_path).names(n)[0] for n in "ab"] == ["a", "a"]
    admin.delete_channel("a")
    assert [Threads(tmp_path).is_hidden(n) for n in "ab"] == [True, True]
