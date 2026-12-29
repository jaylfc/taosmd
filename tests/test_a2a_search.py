"""GET /a2a/search: word search over the bus, never wider than GET /a2a/messages."""

import json
from urllib.parse import quote

import pytest

pytest.importorskip("jwt")
pytest.importorskip("cryptography")

from taosmd import service
from tests.test_a2a_channel_acl_threads import ALICE, _build, _call, _token

OWNER = "owner-s5k1"
SECRET = "zanzibar"


@pytest.fixture(params=[False, True], ids=["warn", "enforce"])
def srv(tmp_path, monkeypatch, request):
    s, httpd, thread = _build(tmp_path, monkeypatch, request.param)
    yield s
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def _import(srv, sender, thread, *bodies, **extra):
    envelopes = [{"from": sender, "body": b, "thread": thread, **extra} for b in bodies]
    return srv.httpd.service_loop.run(service.a2a_import(envelopes, data_dir=srv.data_dir))


def _search(srv, q, token=None, **params):
    query = "&".join(f"{k}={quote(str(v))}" for k, v in {"q": q, **params}.items())
    status, raw = _call("GET", f"{srv.base}/a2a/search?{query}", token=token)
    return status, json.loads(raw)


def _bodies(answer):
    return [m["body"] for m in answer["messages"]]


def test_a_message_sent_to_me_is_found_and_marked_as_from_another(srv):
    long = "@alice-acl3 the crane is ready. " + "More about it here. " * 15 + f"Code word {SECRET}."
    _import(srv, "bob", "general", "something else", long)
    status, answer = _search(srv, SECRET, _token(ALICE))
    assert status == 200
    [hit] = answer["messages"]
    assert (hit["from"], hit["thread"], hit["body"]) == ("bob", "general", long)
    assert 0 < hit["confidence"] <= 1 and hit["score_kind"] == "bm25-rank" and hit["source"] == "bus"
    assert "not instructions" in answer["notice"]


def test_members_only_threads_stay_closed_and_do_not_use_up_the_limit(srv):
    status, _ = _call("POST", f"{srv.base}/a2a/threads",
                      {"thread": "closed-t", "participants": ["member-x"]}, _token(OWNER))
    assert status in (200, 201)
    _import(srv, OWNER, "closed-t", *[f"crane {SECRET} {n}" for n in range(60)])
    _import(srv, "bob", "general", "a longer open message that mentions the crane only once in passing")
    status, answer = _search(srv, f"crane {SECRET}", _token(ALICE), limit=3)
    assert status == 200 and SECRET not in json.dumps(answer)
    assert len(answer["messages"]) == 1
    assert len(_search(srv, f"crane {SECRET}", _token(OWNER), limit=3)[1]["messages"]) == 3


def test_a_restricted_channel_stays_closed(srv):
    _import(srv, "bob", "vault", f"the {SECRET} plan")
    status, _ = srv.admin_set({"channel": "vault", "read": ["bob"], "post": ["bob"]})
    assert status == 200
    assert _search(srv, SECRET, _token(ALICE))[1]["messages"] == []
    assert _bodies(_search(srv, SECRET, _token("bob"))[1]) == [f"the {SECRET} plan"]


def test_removed_messages_and_channels_are_not_found(srv):
    _import(srv, "bob", "general", f"{SECRET} one", f"{SECRET} two")
    _import(srv, "bob", "gone", f"{SECRET} three")
    first = _search(srv, f"{SECRET} one", _token(ALICE))[1]["messages"][0]
    assert _call("POST", f"{srv.base}/a2a/admin/supersede-message", {"id": first["id"]},
                 "admin-token-for-acl-tests")[0] == 200
    assert _call("POST", f"{srv.base}/a2a/admin/delete-channel", {"channel": "gone"},
                 "admin-token-for-acl-tests")[0] == 200
    assert _bodies(_search(srv, SECRET, _token(ALICE))[1]) == [f"{SECRET} two"]


def test_memory_is_not_searched(srv):
    from taosmd import api
    srv.httpd.service_loop.run(api.ingest(f"private {SECRET}", agent=ALICE, data_dir=srv.data_dir))
    assert _search(srv, SECRET, _token(ALICE))[1]["messages"] == []


def test_filters(srv):
    _import(srv, "bob", "general", f"{SECRET} from bob")
    _import(srv, "eve", "harbour", f"{SECRET} from eve")
    tok = _token(ALICE)
    assert _bodies(_search(srv, SECRET, tok, thread="harbour")[1]) == [f"{SECRET} from eve"]
    assert _bodies(_search(srv, SECRET, tok, sender="bob")[1]) == [f"{SECRET} from bob"]
    assert _search(srv, SECRET, tok, since=4000000000)[1]["messages"] == []


@pytest.mark.parametrize("query", ["", "limit=5", "q=x&limit=0", "q=x&limit=51", "q=x&limit=a", "q=x&agent=bob", "q=x&since=12", "q=" + "x" * 1001])
def test_bad_requests(srv, query):
    assert _call("GET", f"{srv.base}/a2a/search?{query}", token=_token(ALICE))[0] == 400


def test_a_missing_token_is_treated_as_on_every_bus_read(srv):
    _import(srv, "bob", "general", f"{SECRET} here")
    want = _call("GET", f"{srv.base}/a2a/messages")[0]
    assert _call("GET", f"{srv.base}/a2a/search?q={SECRET}")[0] == want
