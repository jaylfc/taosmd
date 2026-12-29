"""GET /a2a/search shows a caller exactly the messages GET /a2a/messages shows."""

import json

import pytest

from tests.test_a2a_channel_acl_threads import ALICE, _call, _token
from tests.test_a2a_search import OWNER, SECRET, _import, _search
from tests.test_a2a_search import srv as srv

ADMIN = "admin-token-for-acl-tests"
THREADS = ("general", "closed-t", "vault", "gone")
CALLERS = {
    "alice": (ALICE, {"general"}),
    "bob": ("bob", {"general", "vault"}),
    "member": ("member-x", {"general", "closed-t"}),
    "owner": (OWNER, {"general", "closed-t"}),
}


def _fill(srv):
    status, _ = _call("POST", f"{srv.base}/a2a/threads",
                      {"thread": "closed-t", "participants": ["member-x"]}, _token(OWNER))
    assert status in (200, 201)
    for sender, thread in (("bob", "general"), (OWNER, "closed-t"), ("bob", "vault"), ("bob", "gone")):
        _import(srv, sender, thread, *[f"{SECRET} {thread} {n}" for n in range(3)])
    assert srv.admin_set({"channel": "vault", "read": ["bob"], "post": ["bob"]})[0] == 200
    removed = _search(srv, f"{SECRET} general 0", _token(ALICE))[1]["messages"][0]["id"]
    assert _call("POST", f"{srv.base}/a2a/admin/supersede-message", {"id": removed}, ADMIN)[0] == 200
    assert _call("POST", f"{srv.base}/a2a/admin/delete-channel", {"channel": "gone"}, ADMIN)[0] == 200


def _shown(srv, token):
    """thread -> ids of the test messages the caller gets from /a2a/messages."""
    shown = {}
    for thread in THREADS:
        status, raw = _call("GET", f"{srv.base}/a2a/messages?thread={thread}&limit=50", token=token)
        rows = json.loads(raw).get("messages", []) if status == 200 else []
        ids = {m["id"] for m in rows if SECRET in m["body"]}
        if ids:
            shown[thread] = ids
    return shown


@pytest.mark.parametrize("caller", CALLERS)
def test_every_caller_finds_what_the_bus_shows_and_nothing_else(srv, caller):  # noqa: F811
    _fill(srv)
    handle, readable = CALLERS[caller]
    shown = _shown(srv, _token(handle))
    assert set(shown) == readable
    status, answer = _search(srv, SECRET, _token(handle), limit=50)
    assert status == 200
    assert {m["id"] for m in answer["messages"]} == set().union(*shown.values())
    for thread in THREADS:
        only = _search(srv, SECRET, _token(handle), limit=50, thread=thread)[1].get("messages", [])
        assert {m["id"] for m in only} == shown.get(thread, set())


def test_a_caller_who_may_read_nothing_learns_nothing(srv):  # noqa: F811
    _fill(srv)
    assert srv.admin_set({"channel": "general", "read": ["bob"], "post": ["bob"]})[0] == 200
    token = _token("nobody-n0n0")
    assert _shown(srv, token) == {}
    status, hit = _search(srv, SECRET, token, limit=50)
    assert status == 200 and hit["messages"] == []
    # A word that is on the bus and one that is not give the same answer.
    miss = _search(srv, "quagmire", token, limit=50)[1]
    assert {**hit, "query": None} == {**miss, "query": None}
