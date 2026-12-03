"""Read paths must not write to the agent registry.

A search with an agent name the registry does not know used to register the
agent and store an applied recipe (plus a recipe-derived librarian block) for
it. On a registered agent with no applied recipe the same path replaced the
librarian block, so a user's task toggles were lost on the first search.

These tests use temporary data dirs and a HOME inside tmp_path only.
"""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from taosmd import agents as taosmd_agents
from taosmd import api as taosmd_api
from taosmd import config as taosmd_config
from taosmd import http_server, recipes
from taosmd import retrieval as taosmd_retrieval
from taosmd import service as taosmd_service


def _patch_embedder(stores: dict) -> None:
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = hash(text) & 0xFFFFFFFF
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    d = tmp_path / "taosmd-data"
    d.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(d))
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    # No real download if a recipe wants a reranker that is absent.
    monkeypatch.setattr(recipes, "ensure_reranker_model", lambda *a, **k: "downloading")
    orig = taosmd_api._ensure_stores

    async def _ensure(data_dir=None):
        stores = await orig(data_dir)
        _patch_embedder(stores)
        return stores

    monkeypatch.setattr(taosmd_api, "_ensure_stores", _ensure)
    yield str(d)
    for stores in list(taosmd_api._stores_cache.values()):
        for store in (stores.get("archive"), stores.get("vector"), stores.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass


def _registry_bytes(data_dir):
    p = taosmd_agents.AgentRegistry(data_dir).registry_path
    return p.read_bytes() if p.exists() else None


SEED = [
    "the capital of France is Paris",
    "my favourite colour is green",
    "the project deadline is next Friday",
]


def _seed(run, data_dir, agent):
    for text in SEED:
        run(taosmd_api.ingest(text, agent=agent, data_dir=data_dir))


def _forget(data_dir, agent):
    """Leave the shelf in place but drop the registry record."""
    taosmd_agents.AgentRegistry(data_dir).delete_agent(agent)


# ----- surfaces ------------------------------------------------------------


class _Python:
    name = "python"

    def __init__(self, data_dir):
        self.data_dir = data_dir

    def run(self, coro):
        return asyncio.run(coro)

    def search(self, agent):
        return self.run(taosmd_api.search("capital of France", agent=agent, data_dir=self.data_dir))

    def close(self):
        pass


class _Service(_Python):
    name = "service"

    def search(self, agent):
        return self.run(taosmd_service.search("capital of France", agent=agent, data_dir=self.data_dir))


class _AnswerContext(_Python):
    name = "answer_context"

    def search(self, agent):
        out = self.run(taosmd_service.answer_context(
            "capital of France", agent=agent, data_dir=self.data_dir, budget_tokens=2000))
        return out["context"]


class _Http:
    def __init__(self, data_dir, mode):
        self.name = f"http_{mode}"
        self.mode = mode
        self.data_dir = data_dir
        self.httpd = http_server.make_server("127.0.0.1", 0, data_dir=data_dir)
        host, port = self.httpd.server_address[:2]
        self.url = f"http://{host}:{port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def run(self, coro):
        return self.httpd.service_loop.run(coro)

    def _call(self, req):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:  # pragma: no cover - failure detail
            raise AssertionError(f"{exc.code}: {exc.read()!r}") from exc

    def search(self, agent):
        if self.mode == "get":
            q = urllib.parse.urlencode({"q": "capital of France", "agent": agent})
            out = self._call(urllib.request.Request(f"{self.url}/search?{q}"))
        elif self.mode == "post":
            body = json.dumps({"query": "capital of France", "agent": agent}).encode()
            out = self._call(urllib.request.Request(
                f"{self.url}/search", data=body, headers={"Content-Type": "application/json"},
                method="POST"))
        else:
            body = json.dumps({"query": "capital of France", "agent": agent,
                               "budget_tokens": 2000}).encode()
            out = self._call(urllib.request.Request(
                f"{self.url}/answer-context", data=body,
                headers={"Content-Type": "application/json"}, method="POST"))
        if self.mode == "answer_context":
            return out["context"]
        return out

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class _Mcp:
    name = "mcp"

    def __init__(self, data_dir):
        pytest.importorskip("mcp")
        from taosmd import mcp_server

        self.data_dir = data_dir
        self.mcp = mcp_server.build_server(data_dir=data_dir)
        self.loop = self.mcp._taosmd_service_loop

    def run(self, coro):
        return self.loop.run(coro)

    def search(self, agent):
        async def go():
            result = await self.mcp.call_tool(
                "memory_search", {"query": "capital of France", "agent": agent})
            if isinstance(result, tuple):
                return result[1].get("result", result[1])
            return json.loads(result[0].text)

        return self.loop.run(go())

    def close(self):
        self.loop.close()


SURFACES = ["python", "service", "answer_context", "http_get", "http_post",
            "http_answer_context", "mcp"]


def _make(name, data_dir):
    if name == "python":
        return _Python(data_dir)
    if name == "service":
        return _Service(data_dir)
    if name == "answer_context":
        return _AnswerContext(data_dir)
    if name.startswith("http_"):
        return _Http(data_dir, name[len("http_"):])
    return _Mcp(data_dir)


@pytest.fixture
def surface(request, data_dir):
    s = _make(request.param, data_dir)
    yield s
    s.close()


# ----- the reads ----------------------------------------------------------


@pytest.mark.parametrize("surface", SURFACES, indirect=True)
def test_unknown_agent_read_leaves_the_registry_untouched(surface, data_dir):
    _seed(surface.run, data_dir, "shelf")
    _forget(data_dir, "shelf")  # shelf rows stay, the registry record is gone
    before = _registry_bytes(data_dir)
    out = surface.search("shelf")
    assert out, "the existing shelf must still be readable"
    assert _registry_bytes(data_dir) == before
    assert "shelf" not in {a["name"] for a in taosmd_agents.AgentRegistry(data_dir).list_agents()}


@pytest.mark.parametrize("surface", SURFACES, indirect=True)
def test_never_seen_agent_read_creates_no_registry_file(surface, data_dir):
    assert _registry_bytes(data_dir) is None
    surface.search("nobody-home")
    assert _registry_bytes(data_dir) is None


def _forget_recipe(data_dir, name):
    """Put a registered agent back to the state before any recipe was stored."""
    reg = taosmd_agents.AgentRegistry(data_dir)
    data = reg._read()
    for a in data["agents"]:
        if a["name"] == name:
            a.pop("applied_recipe_id", None)
            a.pop("retrieval_config", None)
            a.pop("librarian", None)
    reg._write(data)


@pytest.mark.parametrize("surface", SURFACES, indirect=True)
def test_known_agent_without_recipe_read_leaves_the_registry_untouched(surface, data_dir):
    _seed(surface.run, data_dir, "known")
    _forget_recipe(data_dir, "known")
    rec = taosmd_agents.AgentRegistry(data_dir).get_agent("known")
    assert not rec.get("applied_recipe_id")
    before = _registry_bytes(data_dir)
    out = surface.search("known")
    assert out
    assert _registry_bytes(data_dir) == before


# ----- claim 2: librarian toggles ----------------------------------------------


def test_librarian_toggles_survive_the_first_search(data_dir):
    taosmd_agents.AgentRegistry(data_dir).register_agent("kept")
    taosmd_agents.AgentRegistry(data_dir).set_librarian(
        "kept", tasks={"crystallise": False, "reflect": False}, fanout="high")
    before = taosmd_agents.AgentRegistry(data_dir).get_librarian("kept")
    assert before["tasks"]["crystallise"] is False

    asyncio.run(taosmd_api.search("anything", agent="kept", data_dir=data_dir))

    after = taosmd_agents.AgentRegistry(data_dir).get_librarian("kept")
    assert after == before
    assert after["tasks"]["crystallise"] is False


def test_librarian_toggles_survive_the_first_ingest(data_dir):
    taosmd_agents.AgentRegistry(data_dir).register_agent("kept")
    taosmd_agents.AgentRegistry(data_dir).set_librarian("kept", tasks={"crystallise": False})
    before = taosmd_agents.AgentRegistry(data_dir).get_librarian("kept")
    asyncio.run(taosmd_api.ingest("hello there", agent="kept", data_dir=data_dir))
    assert taosmd_agents.AgentRegistry(data_dir).get_librarian("kept") == before


def test_ingest_still_registers_the_agent(data_dir):
    asyncio.run(taosmd_api.ingest("hello there", agent="fresh", data_dir=data_dir))
    assert taosmd_agents.AgentRegistry(data_dir).agent_exists("fresh")


# ----- write paths keep today's behaviour -------------------------------------


def test_explicit_apply_still_stores_the_recipe_and_librarian_block(data_dir):
    taosmd_agents.AgentRegistry(data_dir).register_agent("applied")
    recipes.apply_recipe("applied", "maxsim-rerank-9b", data_dir=data_dir)
    rec = taosmd_agents.AgentRegistry(data_dir).get_agent("applied")
    assert rec["applied_recipe_id"] == "maxsim-rerank-9b"
    assert rec["retrieval_config"]
    assert rec["librarian"]["fanout"]["default"] == "med"


def test_resolve_recipe_without_persist_flag_still_writes_through(data_dir):
    taosmd_agents.AgentRegistry(data_dir).register_agent("wt")
    recipe = recipes.resolve_recipe("wt", data_dir=data_dir)
    rec = taosmd_agents.AgentRegistry(data_dir).get_agent("wt")
    assert rec["applied_recipe_id"] == recipe.id


# ----- in-memory resolution is the same result as today -------------------------


def _all_recipe_ids():
    return sorted(r.id for r in recipes.list_recipes())


@pytest.mark.parametrize("rid", _all_recipe_ids())
def test_in_memory_search_equals_explicitly_applied_recipe(data_dir, rid):
    """A registered agent with an applied recipe is what a lazy store used to
    produce; the in-memory path for an agent with none must search the same."""
    taosmd_config.set_default_recipe(rid, data_dir=data_dir)
    reg = taosmd_agents.AgentRegistry(data_dir)
    _seed(asyncio.run, data_dir, "stored")
    recipes.apply_recipe("stored", rid, data_dir=data_dir)
    stored_hits = asyncio.run(taosmd_api.search("capital of France", agent="stored", data_dir=data_dir))

    _seed(asyncio.run, data_dir, "lazy")
    _forget(data_dir, "lazy")
    before = _registry_bytes(data_dir)
    lazy_hits = asyncio.run(taosmd_api.search("capital of France", agent="lazy", data_dir=data_dir))
    assert _registry_bytes(data_dir) == before
    assert not reg.agent_exists("lazy")

    def view(hits):
        return [(h["text"], round(h["score"], 9) if "score" in h else None) for h in hits]

    assert stored_hits
    assert view(lazy_hits) == view(stored_hits)


@pytest.mark.parametrize("rid", _all_recipe_ids())
def test_in_memory_read_uses_the_recipe_fanout_like_a_stored_one(data_dir, monkeypatch, rid):
    recipe = recipes.get_recipe(rid)
    expected = taosmd_agents.FANOUT_LEVELS[recipe.librarian.get("fanout", "low")]
    taosmd_config.set_default_recipe(rid, data_dir=data_dir)

    seen = []
    real = taosmd_retrieval.retrieve

    async def spy(*a, **kw):
        seen.append(kw)
        return await real(*a, **kw)

    monkeypatch.setattr(taosmd_retrieval, "retrieve", spy)

    _seed(asyncio.run, data_dir, "stored")
    recipes.apply_recipe("stored", rid, data_dir=data_dir)
    _seed(asyncio.run, data_dir, "lazy")
    _forget(data_dir, "lazy")

    def effective(agent):
        seen.clear()
        asyncio.run(taosmd_api.search("capital of France", agent=agent, data_dir=data_dir))
        kw = seen[-1]
        k = kw.get("fanout_k")
        return k if k is not None else taosmd_agents.effective_fanout(agent)

    assert effective("stored") == expected
    assert effective("lazy") == expected


# ----- the other read routes -----------------------------------------------------


def _other_reads(data_dir):
    s = taosmd_service
    return {
        "stats": lambda: s.stats(agent="ghost", data_dir=data_dir),
        "list_projects": lambda: s.list_projects(data_dir=data_dir),
        "dashboard_stats": lambda: s.dashboard_stats(data_dir=data_dir),
        "list_memories": lambda: s.list_memories(data_dir=data_dir),
        "graph": lambda: s.graph(data_dir=data_dir),
        "list_shelves": lambda: s.list_shelves(project="p", data_dir=data_dir),
        "a2a_feed": lambda: s.a2a_feed(data_dir=data_dir),
        "a2a_mentions_feed": lambda: s.a2a_mentions_feed("ghost", data_dir=data_dir),
        "a2a_inbox": lambda: s.a2a_inbox("ghost", data_dir=data_dir),
        "task_list": lambda: s.task_list(data_dir=data_dir),
    }


@pytest.mark.parametrize("route", [
    "stats", "list_projects", "dashboard_stats", "list_memories", "graph", "list_shelves",
    "a2a_feed", "a2a_mentions_feed", "a2a_inbox", "task_list",
])
def test_other_read_routes_do_not_write_the_registry(data_dir, route):
    asyncio.run(taosmd_api.ingest("seed", agent="real", data_dir=data_dir))
    before = _registry_bytes(data_dir)
    asyncio.run(_other_reads(data_dir)[route]())
    assert _registry_bytes(data_dir) == before


def test_stored_retrieval_edits_still_apply_on_a_read(data_dir):
    taosmd_agents.AgentRegistry(data_dir).register_agent("edited")
    recipes.apply_recipe("edited", "fast-8b", data_dir=data_dir)
    base = recipes.get_recipe("fast-8b").retrieval
    taosmd_agents.AgentRegistry(data_dir).set_agent_recipe_config(
        "edited", recipe_id="fast-8b", retrieval_config={**base, "candidate_top_k": 77})
    before = _registry_bytes(data_dir)
    recipe, implied = recipes.resolve_recipe_in_memory("edited", data_dir=data_dir)
    assert recipe.retrieval["candidate_top_k"] == 77
    assert implied is None  # the stored record is the source of truth
    assert _registry_bytes(data_dir) == before


# ----- a stored fan-out wins; ingest stores the recipe a search used to -------


@pytest.mark.parametrize("level,want", [("high", "high"), ("med", "med")])
def test_search_uses_a_fanout_the_user_set(data_dir, monkeypatch, level, want):
    taosmd_agents.AgentRegistry(data_dir).register_agent("mine")
    taosmd_agents.AgentRegistry(data_dir).set_librarian("mine", fanout=level)
    import taosmd.retrieval as retrieval

    seen = {}

    async def fake(query, **kw):
        seen.update(kw)
        return []

    monkeypatch.setattr(retrieval, "retrieve", fake)
    monkeypatch.setattr(recipes, "recommend", lambda *_: [recipes.get_recipe("lite-pi")])
    asyncio.run(taosmd_api.search("x", agent="mine", data_dir=data_dir))
    k = seen["fanout_k"]
    if k is None:
        k = taosmd_agents.effective_fanout("mine", data_dir=data_dir)
    assert k == taosmd_agents.FANOUT_LEVELS[want]


def test_ingest_of_a_new_agent_stores_the_recipe_a_search_used_to(data_dir, monkeypatch):
    monkeypatch.setattr(recipes, "recommend", lambda *_: [recipes.get_recipe("lite-pi")])
    asyncio.run(taosmd_api.ingest("hello", agent="fresh", data_dir=data_dir))
    rec = taosmd_agents.AgentRegistry(data_dir).get_agent("fresh")
    assert rec["applied_recipe_id"] == "lite-pi"
    assert not taosmd_agents.is_task_enabled("fresh", "fact_extraction", data_dir=data_dir)


def test_ingest_never_replaces_settings_the_user_changed(data_dir, monkeypatch):
    monkeypatch.setattr(recipes, "recommend", lambda *_: [recipes.get_recipe("lite-pi")])
    taosmd_agents.AgentRegistry(data_dir).register_agent("mine")
    taosmd_agents.AgentRegistry(data_dir).set_librarian("mine", fanout="high")
    before = taosmd_agents.AgentRegistry(data_dir).get_librarian("mine")
    asyncio.run(taosmd_api.ingest("hello", agent="mine", data_dir=data_dir))
    assert taosmd_agents.AgentRegistry(data_dir).get_librarian("mine") == before


def test_ingest_survives_a_recipe_failure(data_dir, monkeypatch):
    def boom(*_):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(recipes, "recommend", boom)
    asyncio.run(taosmd_api.ingest("hello", agent="fresh", data_dir=data_dir))
    assert taosmd_agents.AgentRegistry(data_dir).agent_exists("fresh")
