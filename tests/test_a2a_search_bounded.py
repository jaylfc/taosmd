"""GET /a2a/search does one search per request, however much the caller may not read."""

import pytest

from taosmd import service
from taosmd.archive import ArchiveStore
from tests.test_a2a_channel_acl_threads import ALICE, _call, _token
from tests.test_a2a_search import OWNER, SECRET, _bodies, _import, _search
from tests.test_a2a_search import srv as srv

ADMIN = "admin-token-for-acl-tests"


@pytest.fixture
def searches(monkeypatch):
    """The limits asked for, one entry per search in the archive."""
    seen = []
    real = ArchiveStore.search_fts

    async def counted(self, query, limit=20, **kw):
        seen.append(limit)
        return await real(self, query, limit, **kw)

    monkeypatch.setattr(ArchiveStore, "search_fts", counted)
    return seen


def test_many_closed_threads_cost_one_search(srv, searches):  # noqa: F811
    for n in range(300):
        status, _ = _call("POST", f"{srv.base}/a2a/threads",
                          {"thread": f"closed-{n}", "participants": ["member-x"]}, _token(OWNER))
        assert status in (200, 201)
    for start in range(0, 300, 100):
        srv.httpd.service_loop.run(service.a2a_import(
            [{"from": OWNER, "body": f"{SECRET} plan", "thread": f"closed-{n}"}
             for n in range(start, start + 100)],
            data_dir=srv.data_dir,
        ))
    status, answer = _search(srv, SECRET, _token(ALICE))
    assert status == 200 and answer["messages"] == []
    assert len(searches) == 1
    # A readable message is found behind all of them, again in one search.
    _import(srv, "bob", "general", f"a much longer message that has the word {SECRET} in it once")
    assert len(_search(srv, SECRET, _token(ALICE))[1]["messages"]) == 1
    assert len(searches) == 2


def test_removed_messages_cost_one_search(srv, searches):  # noqa: F811
    _import(srv, "bob", "gone", *[f"{SECRET} {n}" for n in range(40)])
    _import(srv, "bob", "general", *[f"{SECRET} {n}" for n in range(40)])
    ids = [m["id"] for m in _search(srv, SECRET, _token(ALICE), thread="general", limit=50)[1]["messages"]]
    for msg_id in ids:
        assert _call("POST", f"{srv.base}/a2a/admin/supersede-message", {"id": msg_id}, ADMIN)[0] == 200
    assert _call("POST", f"{srv.base}/a2a/admin/delete-channel", {"channel": "gone"}, ADMIN)[0] == 200
    last = f"a much longer message that has the word {SECRET} in it once"
    _import(srv, "bob", "general", last)
    searches.clear()
    assert _bodies(_search(srv, SECRET, _token(ALICE), limit=2)[1]) == [last]
    assert len(searches) == 1


def test_a_thread_closed_after_the_check_is_still_dropped(srv, searches, monkeypatch):  # noqa: F811
    status, _ = _call("POST", f"{srv.base}/a2a/threads",
                      {"thread": "late", "participants": ["member-x"]}, _token(OWNER))
    assert status in (200, 201)
    _import(srv, OWNER, "late", f"{SECRET} plan")

    async def before_it_existed(**kw):
        return ["general"]

    monkeypatch.setattr(service, "_a2a_thread_names", before_it_existed)
    status, answer = _search(srv, SECRET, _token(ALICE))
    assert status == 200 and answer["messages"] == []
    assert len(searches) == 1


def test_a_renamed_channel_is_searched_under_both_names(srv, searches):  # noqa: F811
    _import(srv, "bob", "old-name", f"{SECRET} plan")
    assert _call("POST", f"{srv.base}/a2a/admin/rename-channel",
                 {"from": "old-name", "to": "new-name"}, ADMIN)[0] == 200
    assert len(_search(srv, SECRET, _token(ALICE), thread="new-name")[1]["messages"]) == 1
    assert srv.admin_set({"channel": "new-name", "read": ["bob"], "post": ["bob"]})[0] == 200
    assert _search(srv, SECRET, _token(ALICE))[1]["messages"] == []
    assert len(_search(srv, SECRET, _token("bob"))[1]["messages"]) == 1
