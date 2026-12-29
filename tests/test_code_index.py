"""Source code in collections: split, stored and found by exact names."""
from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

import pytest

from taosmd import api, code_index, config
from taosmd.collections import CollectionStore, ingest_folder

LIMITS = '''"""Limits of the camera."""
SHOT_LIMIT = 12


def makeStreamKey(name):
    """Build the key under which a stream is stored."""
    return name + "::live"


class CameraRoll:
    def rewind(self):
        return os.path.join("roll", "start")
'''
OTHER = 'SHOT_LIMITS_OLD = 3\n\n\ndef makeStreamKeys():\n    return []\n'
SCRIPT = '#!/bin/sh\n# show what is not visible\nif [ "$1" = --list-hidden ]; then\n  show_all\nfi\n'


async def _embed(text, task="search_document"):
    return [float(len(text) % 7), 1.0, 0.5, 0.25]


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "limits.py").write_text(LIMITS)
    (root / "src" / "other.py").write_text(OTHER)
    (root / "show.sh").write_text(SCRIPT)
    (root / "readme.md").write_text("# Camera\n\nThe camera has a limit for every shot.")
    return root


@pytest.fixture
def data(tmp_path, monkeypatch, repo):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(d))
    monkeypatch.delenv("TAOSMD_COLLECTIONS_ALLOWED_ROOTS", raising=False)
    monkeypatch.setattr(api, "_stores_cache", {})
    config.set_collections_allowed_roots([str(tmp_path)], data_dir=str(d))
    asyncio.run(api._ensure_stores(str(d)))["vector"].embed = _embed
    return str(d)


def _collection(data, source, kind="codebase", agent="me", name="c"):
    store = CollectionStore(data)
    try:
        cid = store.create(name=name, kind=kind, source_path=str(source))["id"]
        if agent:
            store.grant(cid, agent)
        return cid
    finally:
        store.close()


def _index(cid, data):
    return asyncio.run(ingest_folder(cid, data_dir=data))


def _find(query, data, cid, agent="me", **kw):
    kw.setdefault("collections_only", True)
    return asyncio.run(api.search(query, agent=agent, collections=[cid], data_dir=data, **kw))


def _files(hits):
    return [h["metadata"].get("file_path") for h in hits]


def _count(data, db, table):
    path = Path(data) / db
    if not path.exists():
        return 0
    with sqlite3.connect(path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# --- splitting ---------------------------------------------------------------

@pytest.mark.parametrize("text", [
    LIMITS, SCRIPT, "", "\n\n", "x = 1", "a\r\nb\r\n\r\ndef f():\r\n    pass\r\n",
    "".join(f"def f{i}():\n    return {i}\n\n" for i in range(400)),
    "x" * 4900 + "\ny = 2\n", "é = 'ü'\n" * 900,
])
def test_the_pieces_are_the_file_again(text):
    pieces = code_index.split_code(text)
    assert "".join(p["text"] for p in pieces) == text
    lines = text.splitlines(keepends=True)
    for p in pieces:
        assert "".join(lines[p["line_start"] - 1:p["line_end"]]) == p["text"]


def test_a_piece_starts_at_a_definition_with_its_decorator():
    body = "    x = 1\n" * 30
    text = "".join(f"@wraps\ndef f{i}():\n{body}\n" for i in range(20))
    pieces = code_index.split_code(text)
    assert len(pieces) > 3
    assert all(p["text"].startswith("@wraps\n") for p in pieces)


def test_the_files_of_the_package_survive_the_split():
    for path in Path(code_index.__file__).parent.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "".join(p["text"] for p in code_index.split_code(text)) == text


# --- finding -----------------------------------------------------------------

@pytest.mark.parametrize("query, path, symbol", [
    ("SHOT_LIMIT", "src/limits.py", "SHOT_LIMIT"),
    ("SHOT_LIMITS_OLD", "src/other.py", "SHOT_LIMITS_OLD"),
    ("makeStreamKey", "src/limits.py", "makeStreamKey"),
    ("makeStreamKeys", "src/other.py", "makeStreamKeys"),
    ("--list-hidden", "show.sh", None),
    ("os.path.join", "src/limits.py", None),
])
def test_an_exact_name_finds_its_file_first(repo, data, query, path, symbol):
    cid = _collection(data, repo)
    _index(cid, data)
    top = _find(query, data, cid)[0]
    assert (top["source"], top["place"]) == ("code", 1)
    md = top["metadata"]
    assert md["file_path"] == path and md["exact_name"] is True
    assert symbol is None or symbol in md["symbols"]
    lines = (repo / path).read_text().splitlines(keepends=True)
    assert "".join(lines[md["line_start"] - 1:md["line_end"]]) == top["text"]


def test_a_question_and_a_part_of_a_name_find_the_code(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    assert "src/limits.py" in _files(_find("which key is a stream stored under?", data, cid))
    assert "src/limits.py" in _files(_find("StreamKey", data, cid))
    assert [h for h in _find("xylophone", data, cid) if h["source"] == "code"] == []


@pytest.mark.parametrize("query", ['"', "''", "a OR", "NEAR(", "*", "foo(bar)", "x" * 5000, "-", "::"])
def test_no_query_breaks_the_search(repo, data, query):
    cid = _collection(data, repo)
    _index(cid, data)
    code_index.search(data, [cid], query)


def test_keyword_mode_finds_code_too(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    assert _find("SHOT_LIMIT", data, cid, mode="bm25")[0]["metadata"]["file_path"] == "src/limits.py"


def test_documents_and_code_take_turns(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    hits = _find("limit of a shot of the camera", data, cid)
    assert _files(hits)[0] == "readme.md" and hits[1]["source"] == "code"
    assert [h["place"] for h in hits] == list(range(1, len(hits) + 1))


# --- access ------------------------------------------------------------------

def test_without_a_grant_nothing_comes_back(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    assert _find("SHOT_LIMIT", data, cid, agent="stranger") == []
    # Neither with the collection's id as the name, nor through also_include.
    assert not [h for h in _find("SHOT_LIMIT", data, cid, agent=cid) if h["source"] == "code"]
    hits = _find("SHOT_LIMIT", data, cid, agent="stranger", project="p", also_include=[cid],
                 collections_only=False)
    assert not [h for h in hits if h["source"] == "code"]


def test_code_only_comes_when_the_call_names_the_collection(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    assert asyncio.run(api.search("SHOT_LIMIT", agent="me", data_dir=data)) == []


def test_an_archived_collection_shows_no_code(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    store = CollectionStore(data)
    store.archive(cid)
    store.close()
    assert _find("SHOT_LIMIT", data, cid) == []


def test_another_collection_changes_no_score(repo, data, tmp_path):
    cid = _collection(data, repo)
    _index(cid, data)
    before = _find("SHOT_LIMIT stream", data, cid)
    raw = code_index.search(data, [cid], "SHOT_LIMIT stream")
    other = tmp_path / "secret"
    other.mkdir()
    for i in range(30):
        (other / f"s{i}.py").write_text(f"SHOT_LIMIT = {i}\nstream = SHOT_LIMIT\n")
    _index(_collection(data, other, agent="someone", name="d"), data)
    assert _find("SHOT_LIMIT stream", data, cid) == before
    assert code_index.search(data, [cid], "SHOT_LIMIT stream") == raw


# --- storing -----------------------------------------------------------------

def test_secrets_never_reach_the_index(repo, data):
    token = "ghp_" + "a1B2" * 10
    (repo / "conf.py").write_text(f'TOKEN_FOR_TEST = "{token}"\nAFTER_IT = 1\n')
    cid = _collection(data, repo)
    _index(cid, data)
    hit = _find("TOKEN_FOR_TEST", data, cid)[0]
    assert "[REDACTED:" in hit["text"] and token not in hit["text"]
    for path in Path(data).rglob("*"):
        if path.is_file():
            assert token.encode() not in path.read_bytes(), path.name
            assert token.lower().encode() not in path.read_bytes(), path.name


def test_a_removed_secret_keeps_the_line_numbers():
    key = "-----BEGIN PRIVATE KEY-----\nabc\ndef\n-----END PRIVATE KEY-----"
    text = f'K = """{key}"""\nAFTER = 1\n'
    out = code_index.redact_code(text)
    assert "abc" not in out and out.count("\n") == text.count("\n")
    assert out.splitlines()[-1] == "AFTER = 1"


def test_code_makes_no_claims_no_facts_no_archive_rows(tmp_path, data):
    src = tmp_path / "only"
    src.mkdir()
    (src / "a.py").write_text(LIMITS + "# The user prefers dark mode. Jay lives in Rome.\n")
    where = [("claims.db", "claims"), ("knowledge-graph.db", "kg_triples"),
             ("archive-index.db", "archive_index"), ("vector-memory.db", "vector_memory")]
    before = [_count(data, *w) for w in where]
    stats = _index(_collection(data, src), data)
    assert stats["code_files_indexed"] == 1 and stats["chunks_ingested"] >= 1
    assert [_count(data, *w) for w in where] == before


def test_a_docs_collection_takes_no_code(repo, data):
    cid = _collection(data, repo, kind="docs")
    stats = _index(cid, data)
    assert stats["files_indexed"] == 1 and stats["skipped_unclaimed"] == 3
    assert "code_files_indexed" not in stats
    assert not (Path(data) / code_index.DB_FILE).exists()


def test_a_mixed_collection_takes_both(repo, data):
    stats = _index(_collection(data, repo, kind="mixed"), data)
    assert (stats["files_indexed"], stats["code_files_indexed"]) == (4, 3)


def test_generated_files_are_left_out(repo, data):
    (repo / "bundle.js").write_text("var a=1;" * 2000)
    (repo / "lib.min.js").write_text("var a=1;\n")
    stats = _index(_collection(data, repo), data)
    assert stats["skipped_generated"] == 1 and stats["code_files_indexed"] == 3


def test_a_second_run_keeps_the_old_version_and_shows_the_new_one(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    pieces = _count(data, code_index.DB_FILE, "code_pieces")
    assert _index(cid, data)["files_unchanged"] == 4
    assert _count(data, code_index.DB_FILE, "code_pieces") == pieces

    (repo / "src" / "limits.py").write_text(LIMITS.replace("SHOT_LIMIT = 12", "PHOTO_LIMIT = 12"))
    (repo / "show.sh").rename(repo / "display.sh")
    (repo / "src" / "other.py").unlink()
    stats = _index(cid, data)
    assert (stats["files_deleted"], stats["code_files_indexed"]) == (2, 2)
    assert _files(_find("PHOTO_LIMIT", data, cid))[0] == "src/limits.py"
    assert _files(_find("--list-hidden", data, cid))[0] == "display.sh"
    for old in ("SHOT_LIMIT", "SHOT_LIMITS_OLD"):
        assert not any(h["metadata"].get("exact_name") for h in _find(old, data, cid))
    with sqlite3.connect(Path(data) / code_index.DB_FILE) as conn:
        kept = conn.execute("SELECT group_concat(text) FROM code_pieces WHERE valid_to IS NOT NULL").fetchone()[0]
    assert "SHOT_LIMIT = 12" in kept and "SHOT_LIMITS_OLD" in kept and "--list-hidden" in kept


def test_a_failed_write_leaves_the_old_state(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    good = [("new.py", "code:1", code_index.split_code("BRAND_NEW = 1\n"))]
    with pytest.raises(KeyError):
        code_index.replace_files(data, cid, good + [("bad.py", "code:2", [{}])], ["src/limits.py"])
    assert _files(_find("SHOT_LIMIT", data, cid))[0] == "src/limits.py"
    assert code_index.search(data, [cid], "BRAND_NEW") == []


def test_a_search_during_a_run_sees_the_state_before(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    seen = []

    def files():
        yield "src/limits.py", "code:x", code_index.split_code("OTHER_THING = 1\n")
        seen.append([h["file_path"] for h in code_index.search(data, [cid], "SHOT_LIMIT")][0])

    code_index.replace_files(data, cid, files())
    assert seen == ["src/limits.py"]
    assert not any(h["exact"] for h in code_index.search(data, [cid], "SHOT_LIMIT"))


def test_a_file_that_was_a_document_before_is_read_as_code(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    store = CollectionStore(data)
    store.set_file_state(cid, "src/limits.py", "0" * 64)
    store.close()
    code_index.replace_files(data, cid, [], ["src/limits.py"])
    assert _index(cid, data)["code_files_indexed"] == 1
    assert _files(_find("SHOT_LIMIT", data, cid))[0] == "src/limits.py"


def test_an_unreadable_index_costs_the_code_not_the_search(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    for name in (code_index.DB_FILE, code_index.DB_FILE + "-wal", code_index.DB_FILE + "-shm"):
        (Path(data) / name).unlink(missing_ok=True)
    (Path(data) / code_index.DB_FILE).write_text("not a database, but long enough to be read as one" * 50)
    assert "readme.md" in _files(_find("camera limit", data, cid))


def test_a_pasted_page_as_a_query_still_answers_quickly(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    page = "SHOT_LIMIT " + " ".join(f"word{i} thing_{i}" for i in range(20000))
    start = time.monotonic()
    assert code_index.search(data, [cid], page)[0]["file_path"] == "src/limits.py"
    assert time.monotonic() - start < 2


@pytest.fixture
def talk(repo, data):
    """A code collection, and an agent with messages about the same words."""
    (repo / "readme.md").unlink()  # documents take part in the memory search itself
    for i in range(12):
        (repo / "src" / f"gpu{i}.py").write_text(f"def queue_{i}(job):\n    # GPU review of the PR\n    return job\n")
    cid = _collection(data, repo)
    _index(cid, data)
    for text in ("The GPU review of the PR is done, the queue is free.",
                 "The GPU queue was full during the review of the PR.",
                 "After the PR review the GPU queue can take a job."):
        asyncio.run(api.ingest(text, agent="me", data_dir=data))
    return cid


def test_code_does_not_push_messages_out_of_an_ordinary_question(talk, data):
    question = "is the GPU queue free after the review of the PR"
    alone = asyncio.run(api.search(question, agent="me", limit=3, data_dir=data))
    both = _find(question, data, talk, limit=3, collections_only=False)
    assert len(alone) == 3
    assert [h["text"] for h in both] == [h["text"] for h in alone]


@pytest.mark.parametrize("query", ["SHOT_LIMIT", "makeStreamKey", "--list-hidden", "where is SHOT_LIMIT set"])
def test_a_code_name_comes_first_next_to_messages_too(talk, data, query):
    asyncio.run(api.ingest(f"We talked about {query} yesterday.", agent="me", data_dir=data))
    hits = _find(query, data, talk, collections_only=False)
    assert hits[0]["source"] == "code" and hits[0]["metadata"]["exact_name"]
    assert any("yesterday" in h["text"] for h in hits)


def test_code_that_fits_better_than_the_messages_is_shown(talk, data):
    hits = _find("build the key under which a stream is stored", data, talk, collections_only=False)
    assert "src/limits.py" in _files(hits)


def test_answer_context_holds_the_code(repo, data):
    from taosmd import answer_context

    cid = _collection(data, repo)
    _index(cid, data)
    r = asyncio.run(answer_context("SHOT_LIMIT", agent="me", budget_tokens=2000, collections=[cid], data_dir=data))
    assert "SHOT_LIMIT = 12" in r["context"]
    r = asyncio.run(answer_context("SHOT_LIMIT", agent="stranger", budget_tokens=2000, collections=[cid], data_dir=data))
    assert "SHOT_LIMIT" not in r["context"]


def test_a_lost_index_is_made_again_by_the_next_run(repo, data):
    cid = _collection(data, repo)
    _index(cid, data)
    for name in ("", "-wal", "-shm"):
        (Path(data) / (code_index.DB_FILE + name)).unlink(missing_ok=True)
    stats = _index(cid, data)
    assert (stats["code_files_indexed"], stats["files_unchanged"]) == (3, 1)
    assert _files(_find("SHOT_LIMIT", data, cid))[0] == "src/limits.py"


def test_code_that_fits_better_moves_up_to_place_two_but_not_one(talk, data):
    question = "is the GPU queue free after the review of the PR"
    (Path(CollectionStore(data).get(talk)["source_path"]) / "best.py").write_text(
        "# GPU queue: free after the review of the PR\nx = 1\n")
    _index(talk, data)
    for i in range(4):
        asyncio.run(api.ingest(f"The queue number {i} at the bakery was long.", agent="you", data_dir=data))
    store = CollectionStore(data)
    store.grant(talk, "you")
    store.close()
    hits = _find(question, data, talk, agent="you", collections_only=False)
    assert hits[0]["source"] != "code"  # the best memory keeps the first place
    assert hits[1]["metadata"].get("file_path") == "best.py"
    assert any("bakery" in h["text"] for h in hits[2:])


# --- from the review of the first version -------------------------------------

@pytest.mark.parametrize("asked, others", [
    ("_load", "load"), ("load", "_load"), ("load_", "load"), ("pkg.load", "pkg_load"), ("pkg_load", "pkg.load"),
])
def test_names_that_differ_only_in_signs_are_not_the_same(data, asked, others):
    code_index.replace_files(data, "col-a", [
        ("a.py", "h", code_index.split_code(f"{others}(1)\n{others}(2)\n")),
        ("b.py", "h", code_index.split_code(f"x = 1\ny = 2\nz = {asked}(1)\n")),
    ])
    hits = code_index.search(data, ["col-a"], asked)
    if asked != "pkg.load":  # its parts are in the other file too, which may come first
        assert hits[0]["file_path"] == "b.py"
    if code_index._is_name(asked):
        assert [h["file_path"] for h in hits if h["exact"]] == ["b.py"]


def test_one_big_file_does_not_hide_the_others(data):
    many = [{"text": "shutter speed speed\n", "line_start": i, "line_end": i, "symbols": []} for i in range(1, 300)]
    files = [("big.py", "h", many)]
    files += [(f"small{i}.py", "h", code_index.split_code("shutter = 1\n" + "other = 2\n" * 30)) for i in range(4)]
    code_index.replace_files(data, "col-a", files)
    hits = code_index.search(data, ["col-a"], "shutter speed", 5)
    assert len(hits) == 5 and len({h["file_path"] for h in hits}) == 4


def test_a_form_feed_or_a_lone_return_does_not_shift_the_line_numbers():
    text = "A_ONE = 1\n\x0c\nB_TWO = 2\rrest\n\u2028C_THREE = 3\n"
    pieces = code_index.split_code(text, max_chars=1)
    assert "".join(p["text"] for p in pieces) == text
    assert [p["line_start"] for p in pieces] == [1, 2, 3, 4]


def test_text_and_confidence_come_from_the_same_state(data, monkeypatch):
    old = code_index.split_code("SHUTTER_SPEED = 1\n")
    code_index.replace_files(data, "col-a", [("a.py", "1", old)])
    real = code_index._add_share

    def late(conn, match, hits):
        code_index.replace_files(data, "col-a", [("a.py", "2", code_index.split_code("NOTHING = 1\n"))])
        real(conn, match, hits)

    monkeypatch.setattr(code_index, "_add_share", late)
    hit = code_index.search(data, ["col-a"], "SHUTTER_SPEED")[0]
    assert (hit["exact"], hit["share"]) == (True, 1.0)


def test_a_file_that_vanishes_during_the_run_costs_only_itself(repo, data, monkeypatch):
    from taosmd import collections

    (repo / "empty.py").write_text("\n")
    real = collections._read_code

    def vanish(path, *args):
        result = real(path, *args)
        if path.name == "empty.py":
            path.unlink()
        return result

    monkeypatch.setattr(collections, "_read_code", vanish)
    cid = _collection(data, repo)
    assert _index(cid, data)["code_files_indexed"] == 3


@pytest.mark.parametrize("state", ["cleared by an older version", "never written"])
def test_deleted_files_go_away_whatever_the_file_states_say(repo, data, state):
    cid = _collection(data, repo)
    _index(cid, data)
    store = CollectionStore(data)
    for path in list(store.file_states(cid)):
        if path != "readme.md" and (state.startswith("cleared") or path == "src/other.py"):
            store.remove_file_state(cid, path)
    store.close()
    (repo / "src" / "other.py").unlink()
    stats = _index(cid, data)
    assert (stats["files_deleted"], stats["code_files_indexed"], stats["files_total"]) == (1, 0, 3)
    assert "src/other.py" not in _files(_find("SHOT_LIMITS_OLD", data, cid))


def test_older_code_written_late_is_put_right_by_the_next_run(repo, data):
    """A cancelled run's thread may still write after a newer run has finished."""
    cid = _collection(data, repo)
    _index(cid, data)
    late = [("src/limits.py", "code:older", code_index.split_code("OLD_STATE = 1\n"))]
    code_index.replace_files(data, cid, late)
    assert _index(cid, data)["code_files_indexed"] == 1
    assert _find("SHOT_LIMIT", data, cid)[0]["metadata"]["exact_name"]


def test_a_conversion_that_stopped_halfway_still_hides_the_old_document(repo, data, monkeypatch):
    """The code was stored, the run ended before the document rows were hidden."""
    from taosmd import collections
    from taosmd.loaders.doc_loader import DocLoader

    cid = _collection(data, repo)
    with monkeypatch.context() as older:
        older.setattr(collections._code_index, "language_of", lambda rel: None)
        older.setattr(collections, "_loader_for", lambda path: DocLoader())
        _index(cid, data)
    assert any(h["source"] != "code" for h in _find("SHOT_LIMIT", data, cid))

    def stop(*args):
        raise RuntimeError("stopped")

    with monkeypatch.context() as halfway:
        halfway.setattr(collections, "_supersede_collection_rows", stop)
        with pytest.raises(RuntimeError):
            _index(cid, data)
    stats = _index(cid, data)
    assert (stats["files_unchanged"], stats["code_files_indexed"]) == (4, 0)
    rows = asyncio.run(api._ensure_stores(data))["vector"]._conn.execute(
        "SELECT metadata_json FROM vector_memory WHERE valid_to IS NULL").fetchall()
    assert not [r for r in rows if '.py"' in r[0]]


def test_a_deleted_file_leaves_no_state_when_its_run_stopped_halfway(repo, data, monkeypatch):
    from taosmd import collections

    cid = _collection(data, repo)
    _index(cid, data)
    (repo / "src" / "other.py").unlink()

    def stop(*args):
        raise RuntimeError("stopped")

    with monkeypatch.context() as halfway:
        halfway.setattr(collections, "_supersede_collection_rows", stop)
        with pytest.raises(RuntimeError):
            _index(cid, data)
    stats = _index(cid, data)
    assert (stats["files_deleted"], stats["files_total"]) == (1, 3)
