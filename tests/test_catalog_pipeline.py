"""Tests for taosmd.catalog_pipeline — orchestrator."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from taosmd.catalog_pipeline import CatalogPipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BASE_TS = 1744531200  # 2025-04-13 00:00:00 UTC


def _make_event(ts: float, summary: str = "test event") -> dict:
    return {
        "timestamp": ts,
        "event_type": "conversation",
        "summary": summary,
        "data": {},
    }


def _write_archive(archive_dir: Path, events: list[dict]) -> Path:
    """Write events to archive/YYYY/MM/DD.jsonl and return the file path."""
    first_ts = events[0]["timestamp"]
    dt = datetime.fromtimestamp(first_ts, tz=timezone.utc)
    day_dir = archive_dir / dt.strftime("%Y") / dt.strftime("%m")
    day_dir.mkdir(parents=True, exist_ok=True)
    archive_file = day_dir / f"{dt.strftime('%d')}.jsonl"
    with open(archive_file, "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    return archive_file


def _make_pipeline(tmp_path: Path) -> CatalogPipeline:
    return CatalogPipeline(
        archive_dir=tmp_path / "archive",
        sessions_dir=tmp_path / "sessions",
        catalog_db=tmp_path / "catalog.db",
        crystals_db=tmp_path / "crystals.db",
        kg_db=tmp_path / "kg.db",
        llm_url="http://localhost:11434",
    )


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Fixture: 3 events — 2 + gap + 1 = 2 sessions
#
#   session 1:  t+0, t+5min      (2 events)
#   [45-min gap]
#   session 2:  t+50min          (1 event)
# ---------------------------------------------------------------------------

def _make_three_events():
    t = BASE_TS
    return [
        _make_event(t + 0,       "started working on the feature"),
        _make_event(t + 5 * 60,  "made progress on the feature"),
        _make_event(t + 50 * 60, "reviewed the pull request"),
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPipelineIndexDay:

    def setup_method(self, method):
        import tempfile
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def teardown_method(self, method):
        self._tmpdir.cleanup()

    def test_pipeline_index_day(self):
        """index_day() should split 3 events (with 45-min gap) into 2 sessions
        and report enriched == 2 (tier 1 heuristic path)."""
        pipeline = _make_pipeline(self.tmp)

        # Write archive: 3 events, gap after 2nd → 2 sessions
        _write_archive(self.tmp / "archive", _make_three_events())

        async def run():
            await pipeline.init()
            result = await pipeline.index_day("2025-04-13", skip_crystallize=True)
            await pipeline.close()
            return result

        result = _run(run())

        assert result["date"] == "2025-04-13"
        assert result["split"]["sessions_created"] == 2, (
            f"Expected 2 sessions, got {result['split']['sessions_created']}"
        )
        assert result["enrich"]["enriched"] == 2, (
            f"Expected 2 enriched sessions, got {result['enrich']['enriched']}"
        )

    def test_a_forced_split_that_cannot_be_done_stops_there(self, monkeypatch):
        """Without the archive the day keeps its sessions, and no later stage rewrites them."""
        pipeline = _make_pipeline(self.tmp)
        archive = _write_archive(self.tmp / "archive", _make_three_events())
        enriched = []

        async def best():
            return 2, "ollama:some-model"

        async def enrich(**kwargs):
            enriched.append(kwargs["session_id"])

        async def run():
            await pipeline.init()
            await pipeline.index_day("2025-04-13", skip_crystallize=True)
            before = await pipeline.catalog.lookup_date("2025-04-13")
            archive.rename(self.tmp / "moved.jsonl")
            monkeypatch.setattr(pipeline, "detect_best_tier", best)
            monkeypatch.setattr(pipeline.catalog, "enrich_session", enrich)
            result = await pipeline.index_day("2025-04-13", force=True)
            after = await pipeline.catalog.lookup_date("2025-04-13")
            await pipeline.close()
            return before, result, after

        before, result, after = _run(run())
        assert result["split"]["error"] == "no archive file"
        assert enriched == []
        assert len(before) == 2 and after == before
        assert result["enrich"]["enriched"] == 0 and result["enrich"]["errors"] == []
        assert "total_time" in result


class TestPipelineDetectBestTier:

    def test_pipeline_detect_best_tier_no_ollama(self, tmp_path):
        """detect_best_tier() with no Ollama returns tier 1 or 2 depending on NPU."""
        pipeline = CatalogPipeline(
            archive_dir=tmp_path / "archive",
            sessions_dir=tmp_path / "sessions",
            catalog_db=tmp_path / "catalog.db",
            crystals_db=tmp_path / "crystals.db",
            kg_db=tmp_path / "kg.db",
            llm_url="http://127.0.0.1:19999",  # No Ollama
        )

        async def run():
            return await pipeline.detect_best_tier()

        tier, model = _run(run())

        # On Pi with qmd/rkllama running → tier 2 (NPU detected)
        # On machines without NPU → tier 1
        assert tier in (1, 2), f"Expected tier 1 or 2, got {tier}"
        if tier == 2:
            assert model is not None, "Tier 2 should have a model name"


class TestPipelineOpenAIGatewayTier:
    """OpenAI-compatible gateway tier detection.

    When the configured llm_endpoint backend is 'openai' (or detection finds an
    OpenAI-compatible server), the tier must not depend on model names starting
    with qwen3/qwen3.5: a reachable gateway serving the configured or pinned
    memory model is enough for tier 2 or higher, so enrichment and
    crystallization run. Ollama tiering stays exactly as now.
    """

    def setup_method(self, method):
        import tempfile
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def teardown_method(self, method):
        self._tmpdir.cleanup()

    @staticmethod
    def _resp(status, payload):
        class _R:
            def __init__(self, status, payload):
                self.status_code = status
                self._payload = payload

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

            def json(self):
                return self._payload

        return _R(status, payload)

    @staticmethod
    def _client(tags=(), v1_models=None, health_status=404):
        """Fake httpx.AsyncClient for detect_best_tier, routed by URL substring."""

        class _C:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, url, **kw):
                if "/api/tags" in url:
                    return TestPipelineOpenAIGatewayTier._resp(
                        200, {"models": [{"name": n} for n in tags]}
                    )
                if "/v1/models" in url:
                    if v1_models is None:
                        return TestPipelineOpenAIGatewayTier._resp(404, {})
                    return TestPipelineOpenAIGatewayTier._resp(
                        200, {"data": [{"id": m} for m in v1_models]}
                    )
                if "/health" in url:
                    return TestPipelineOpenAIGatewayTier._resp(health_status, {})
                return TestPipelineOpenAIGatewayTier._resp(404, {})

        return _C

    def _make_pipeline(self, llm_backend="openai"):
        return CatalogPipeline(
            archive_dir=self.tmp / "archive",
            sessions_dir=self.tmp / "sessions",
            catalog_db=self.tmp / "catalog.db",
            crystals_db=self.tmp / "crystals.db",
            kg_db=self.tmp / "kg.db",
            llm_url="http://gateway:19999",
            llm_backend=llm_backend,
        )

    def test_detect_best_tier_openai_backend_gateway_gives_tier_2(self, monkeypatch):
        """Configured backend=openai + fake gateway listing only gpt-4o-mini
        -> tier >= 2 (tier does not depend on qwen3/qwen3.5 names)."""
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.httpx.AsyncClient",
            self._client(v1_models=["gpt-4o-mini"]),
        )
        pipeline = self._make_pipeline(llm_backend="openai")

        async def run():
            return await pipeline.detect_best_tier()

        tier, model = _run(run())

        assert tier >= 2, f"Expected tier >= 2 for openai gateway, got {tier}"
        assert model == "gpt-4o-mini", f"Expected gpt-4o-mini, got {model!r}"

    def test_detect_best_tier_ollama_no_qwen_models_keeps_tier_1(self, monkeypatch):
        """Ollama /api/tags with only non-qwen models and no /v1/models
        -> tier 1 (today's tier, unchanged)."""
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.httpx.AsyncClient",
            self._client(tags=["llama3.1:8b"], v1_models=None, health_status=404),
        )
        pipeline = self._make_pipeline(llm_backend="ollama")

        async def run():
            return await pipeline.detect_best_tier()

        tier, model = _run(run())

        assert tier == 1, f"Expected tier 1 (unchanged), got {tier}"
        assert model is None

    def test_detect_best_tier_openai_backend_pinned_model_preferred(self, monkeypatch):
        """backend=openai, gateway serves [llama3:8b, qwen3:4b] with qwen3:4b
        pinned -> tier 2 with the pinned model id, not models[0]."""
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.httpx.AsyncClient",
            self._client(v1_models=["llama3:8b", "qwen3:4b"]),
        )
        # split_provider() only strips known provider prefixes (ollama), so the
        # pin must carry the "ollama:" prefix to be matched against served ids.
        # The llm_backend and the pin's provider prefix are independent: the
        # bare model name is what gets compared with the gateway's served ids.
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.resolve_memory_model",
            lambda fallback=None, **kw: "ollama:qwen3:4b",
        )
        pipeline = self._make_pipeline(llm_backend="openai")

        async def run():
            return await pipeline.detect_best_tier()

        tier, model = _run(run())

        assert tier == 2, f"Expected tier 2, got {tier}"
        assert model == "qwen3:4b", f"Expected pinned qwen3:4b, got {model!r}"

    def test_detect_best_tier_openai_backend_pinned_not_served_uses_models0(
        self, monkeypatch
    ):
        """backend=openai, gateway serves models that exclude the pin ->
        tier 2 with models[0] (the pin is honoured only when actually served)."""
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.httpx.AsyncClient",
            self._client(v1_models=["gpt-4o-mini", "gpt-3.5-turbo"]),
        )
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.resolve_memory_model",
            lambda fallback=None, **kw: "openai:qwen3:4b",  # pinned, not served
        )
        pipeline = self._make_pipeline(llm_backend="openai")

        async def run():
            return await pipeline.detect_best_tier()

        tier, model = _run(run())

        assert tier == 2, f"Expected tier 2, got {tier}"
        assert model == "gpt-4o-mini", f"Expected models[0] gpt-4o-mini, got {model!r}"

    def test_detect_best_tier_openai_logs_served_model_lookup_errors(
        self, monkeypatch, caplog
    ):
        """A TypeError from resolve_memory_model / split_provider inside the
        served-model lookup is logged at debug level with the exception type
        instead of being swallowed silently; tier detection falls back to 1."""
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.httpx.AsyncClient",
            self._client(tags=[], v1_models=["gpt-4o-mini"]),
        )
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.resolve_memory_model",
            lambda fallback=None, **kw: (_ for _ in ()).throw(TypeError("kaboom")),
        )
        pipeline = self._make_pipeline(llm_backend="openai")

        caplog.set_level(logging.DEBUG, logger="taosmd.catalog_pipeline")

        async def run():
            return await pipeline.detect_best_tier()

        tier, model = _run(run())

        assert tier == 1, f"Expected tier 1 (no served model usable), got {tier}"
        assert model is None
        assert any(
            "TypeError" in rec.getMessage() for rec in caplog.records
        ), (
            f"expected a debug log naming TypeError, got: "
            f"{[rec.getMessage() for rec in caplog.records]}"
        )

    def test_pinned_model_is_resolved_from_the_pipeline_data_dir(self, monkeypatch):
        """The pin is read from the pipeline's data_dir, not the default config dir."""
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.httpx.AsyncClient",
            self._client(v1_models=["llama3:8b", "qwen3:4b"]),
        )
        seen = []

        def fake_resolve(fallback=None, **kw):
            seen.append(kw.get("data_dir"))
            return "ollama:qwen3:4b" if kw.get("data_dir") == custom else "ollama:llama3:8b"

        monkeypatch.setattr("taosmd.catalog_pipeline.resolve_memory_model", fake_resolve)
        custom = str(self.tmp / "custom-data")
        pipeline = self._make_pipeline(llm_backend="openai")
        pipeline._data_dir = custom

        tier, model = _run(pipeline.detect_best_tier())

        assert tier == 2
        assert model == "qwen3:4b", f"pin from the default dir won: {model!r}"
        assert seen and all(d == custom for d in seen)

    def test_detect_best_tier_ollama_v1_models_any_name_stays_tier_1(self, monkeypatch):
        """backend=ollama, /api_tags and /v1_models list only llama3.1:8b and
        nomic-embed-text (a real Ollama answers both) -> tier stays 1, the
        any-name /v1_models rule does not apply to Ollama."""
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.httpx.AsyncClient",
            self._client(
                tags=["llama3.1:8b", "nomic-embed-text"],
                v1_models=["llama3.1:8b", "nomic-embed-text"],
                health_status=404,
            ),
        )
        pipeline = self._make_pipeline(llm_backend="ollama")

        async def run():
            return await pipeline.detect_best_tier()

        tier, model = _run(run())

        assert tier == 1, f"Expected tier 1 (unchanged), got {tier}"
        assert model is None

    def test_detect_best_tier_ollama_v1_models_qwen_filter_tier_2(self, monkeypatch):
        """Non-openai fallback branch: backend=ollama, /api_tags yields tier 1
        but /v1_models lists a non-qwen model before qwen3:4b -> the old
        qwen3/qwen3.5 name filter still promotes qwen3:4b, not models[0]."""
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.httpx.AsyncClient",
            self._client(
                tags=["llama3.1:8b"],
                v1_models=["nomic-embed-text", "qwen3:4b"],
                health_status=404,
            ),
        )
        pipeline = self._make_pipeline(llm_backend="ollama")

        async def run():
            return await pipeline.detect_best_tier()

        tier, model = _run(run())

        assert tier == 2, f"Expected tier 2 via qwen name filter, got {tier}"
        assert model == "qwen3:4b", f"Expected qwen3:4b (not models[0]), got {model!r}"

    def test_index_day_openai_gateway_both_stages_run(self, tmp_path, monkeypatch):
        """Fake openai gateway (gpt-4o-mini) -> tier >= 2; enrichment and
        crystallization stages both run."""
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.httpx.AsyncClient",
            self._client(v1_models=["gpt-4o-mini"]),
        )
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.resolve_memory_model",
            lambda fallback=None, **kw: "gpt-4o-mini",
        )
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.run_if_enabled",
            lambda agent, task, fn, *a, fallback=None, data_dir=None, **kw: fn(
                *a, **kw
            ),
        )

        _write_archive(self.tmp / "archive", _make_three_events())  # 2 sessions

        pipeline = self._make_pipeline(llm_backend="openai")

        enrich_spy = AsyncMock()
        with patch.object(pipeline.catalog, "enrich_session", enrich_spy):
            crystallize_spy = AsyncMock(return_value={})
            with patch(
                "taosmd.catalog_pipeline.CrystalStore.crystallize",
                new=crystallize_spy,
            ):

                async def run():
                    await pipeline.init()
                    result = await pipeline.index_day("2025-04-13")
                    await pipeline.close()
                    return result

                result = _run(run())

        assert result["enrich"]["tier"] >= 2, result
        assert result["enrich"]["enriched"] == 2, result
        assert enrich_spy.await_count == 2, "enrichment stage did not run"
        assert result["crystallize"]["crystallized"] == 2, result
        assert not result["crystallize"].get("skipped", False), result
        assert crystallize_spy.await_count == 2, "crystallization stage did not run"


class TestCrystallizeAgentScoping:

    def setup_method(self, method):
        import tempfile
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def teardown_method(self, method):
        self._tmpdir.cleanup()

    def test_crystallize_stage_passes_agent_name_to_lookup_date(self, live_embed_backend):
        """index_day(agent_name='alice') must call lookup_date with agent_name='alice'
        in the crystallize stage, so bob's sessions are never touched."""
        from unittest.mock import AsyncMock, patch

        t = BASE_TS

        alice_events = [
            {
                "timestamp": t,
                "event_type": "conversation",
                "agent_name": "alice",
                "summary": "alice started coding",
                "data": {},
            },
        ]
        bob_events = [
            {
                "timestamp": t + 55 * 60,
                "event_type": "conversation",
                "agent_name": "bob",
                "summary": "bob reviewing PR",
                "data": {},
            },
        ]

        _write_archive(self.tmp / "archive", alice_events + bob_events)

        pipeline = _make_pipeline(self.tmp)

        lookup_calls: list[dict] = []

        async def run():
            await pipeline.init()

            # Record calls to lookup_date so we can assert on agent_name.
            original_lookup = pipeline.catalog.lookup_date

            async def recording_lookup(date, *, agent_name=None):
                lookup_calls.append({"date": date, "agent_name": agent_name})
                return await original_lookup(date, agent_name=agent_name)

            pipeline.catalog.lookup_date = recording_lookup

            # Patch detect_best_tier → tier 2, and run_if_enabled → True so
            # the crystallize block is entered (alice is not a registered agent).
            with patch.object(
                pipeline, "detect_best_tier", new=AsyncMock(return_value=(2, "test-model"))
            ), patch("taosmd.catalog_pipeline.run_if_enabled", return_value=True):
                await pipeline.index_day("2025-04-13", agent_name="alice")

            await pipeline.close()

        _run(run())

        # The crystallize stage must have called lookup_date with agent_name="alice".
        # (Other stages also call lookup_date unscoped — only the crystallize fix
        # is verified here.)
        scoped_calls = [c for c in lookup_calls if c["agent_name"] == "alice"]
        assert scoped_calls, (
            f"Expected at least one lookup_date call with agent_name='alice' "
            f"(crystallize stage); got calls: {lookup_calls}"
        )


# ---------------------------------------------------------------------------
# Provider prefix must not reach the /api/generate payload
# ---------------------------------------------------------------------------

class TestEnrichModelResolution:

    def test_index_day_sends_bare_model_to_api_generate(self, tmp_path, monkeypatch):
        """A provider-prefixed resolved model ("ollama:qwen3.5:9b") reaches
        session enrichment's /api/generate call as the bare model name.

        This is the nightly auto_setup cron path: catalog_pipeline resolves
        the memory model (which can be a provider-prefixed profile value) and
        forwards it to session_catalog.enrich_session / crystallize.
        """
        pipeline = _make_pipeline(tmp_path)
        _write_archive(tmp_path / "archive", _make_three_events())

        async def _fake_detect(self):
            return (3, "qwen3.5:9b")

        monkeypatch.setattr(CatalogPipeline, "detect_best_tier", _fake_detect)
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.resolve_memory_model",
            lambda fallback=None, **kw: "ollama:qwen3.5:9b",
        )
        # Bypass the per-agent librarian task gate: this test is about the
        # model string at the HTTP boundary, not task enablement.
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.run_if_enabled",
            lambda agent, task, fn, *a, fallback=None, data_dir=None, **kw: fn(*a, **kw),
        )

        payloads: list[dict] = []
        canned = json.dumps({
            "topic": "feature work",
            "description": "worked on the feature",
            "category": "other",
        })

        class _FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"response": canned}

        class _FakeAsyncClient:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, json=None, **kw):
                payloads.append(json)
                return _FakeResponse()

        monkeypatch.setattr(
            "taosmd.session_catalog.httpx.AsyncClient", _FakeAsyncClient
        )

        async def run():
            await pipeline.init()
            result = await pipeline.index_day("2025-04-13", skip_crystallize=True)
            await pipeline.close()
            return result

        result = asyncio.run(run())

        assert result["enrich"]["enriched"] == 2
        assert len(payloads) == 2, "expected one /api/generate call per session"
        for payload in payloads:
            assert payload["model"] == "qwen3.5:9b", (
                f"provider prefix leaked into the /api/generate payload: "
                f"{payload['model']!r}"
            )


# ---------------------------------------------------------------------------
# Gate wiring: CatalogPipeline.index_day (intake_classification, catalog_enrichment)
# ---------------------------------------------------------------------------


class TestCatalogPipelineAgentGates:
    """Test that anonymous/empty agent_name always runs enrichment + intake classification,
    while registered agents respect their librarian config."""

    def setup_method(self, method):
        import tempfile
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def teardown_method(self, method):
        self._tmpdir.cleanup()

    def _write_single_session(self, date: str = "2025-04-13", agent_name: str = "") -> None:
        """Write a single-session archive file for the given date."""
        t = BASE_TS
        events = [
            {
                "timestamp": t,
                "event_type": "conversation",
                "agent_name": agent_name,
                "summary": "test session content",
                "data": {},
            },
        ]
        _write_archive(self.tmp / "archive", events)

    def test_anonymous_agent_always_runs_enrichment_and_classification(self, tmp_path, monkeypatch):
        """agent_name='' (anonymous/nightly cron) -> enrich_session awaited and classify status 'queued'."""
        from unittest.mock import AsyncMock, patch

        monkeypatch.setenv("TAOSMD_DATA_DIR", str(self.tmp))

        self._write_single_session(agent_name="")

        pipeline = _make_pipeline(self.tmp)

        # Pin memory-model resolution so the cpu-tier CI profile ("") cannot
        # override the patched detect_best_tier model and silently gate out
        # both stages (#678 head fails on CPU-only runners without this).
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.resolve_memory_model",
            lambda fallback=None, **kw: "test-model",
        )

        # Force tier >= 2 and a model so the enrichment/classification blocks are entered
        with patch.object(
            pipeline, "detect_best_tier", new=AsyncMock(return_value=(2, "test-model"))
        ):
            # Stub enrich_session to verify it's called
            enrich_spy = AsyncMock()
            with patch.object(pipeline.catalog, "enrich_session", enrich_spy):
                async def run():
                    await pipeline.init()
                    result = await pipeline.index_day("2025-04-13", agent_name="")
                    await pipeline.close()
                    return result

                result = asyncio.run(run())

        # Before fix: enrich_spy.assert_not_called() and classify_results[0]["status"] == "disabled"
        # After fix: enrich_spy.assert_awaited_once() and classify_results[0]["status"] == "queued"
        enrich_spy.assert_awaited_once()
        classify_results = result["intake_classify"]["results"]
        assert classify_results, "Expected at least one classify result"
        assert classify_results[0]["status"] == "queued", (
            f"Anonymous agent should get 'queued', got {classify_results[0]['status']!r}"
        )

    def test_registered_agent_with_enrichment_disabled_skips_enrichment(self, tmp_path, monkeypatch):
        """Registered agent with catalog_enrichment=False -> enrich_session NOT awaited."""
        from unittest.mock import AsyncMock, patch

        monkeypatch.setenv("TAOSMD_DATA_DIR", str(self.tmp))

        import taosmd.agents as agents_mod

        # Create a temp registry and register an agent with catalog_enrichment disabled
        registry = agents_mod.AgentRegistry(self.tmp)
        registry.register_agent("alice")
        registry.set_librarian("alice", tasks={"catalog_enrichment": False})

        self._write_single_session(agent_name="alice")

        pipeline = _make_pipeline(self.tmp)

        # Pin memory-model resolution so the cpu-tier CI profile ("") cannot
        # override the patched detect_best_tier model and silently gate out
        # both stages (#678 head fails on CPU-only runners without this).
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.resolve_memory_model",
            lambda fallback=None, **kw: "test-model",
        )

        # Patch is_task_enabled to use our tmp registry
        with patch("taosmd.catalog_pipeline.run_if_enabled", side_effect=agents_mod.run_if_enabled):
            with patch.object(
                pipeline, "detect_best_tier", new=AsyncMock(return_value=(2, "test-model"))
            ):
                enrich_spy = AsyncMock()
                with patch.object(pipeline.catalog, "enrich_session", enrich_spy):
                    async def run():
                        await pipeline.init()
                        result = await pipeline.index_day("2025-04-13", agent_name="alice")
                        await pipeline.close()
                        return result

                    result = asyncio.run(run())

        # enrich_session should NOT be called because catalog_enrichment is disabled for alice
        enrich_spy.assert_not_awaited()
        # intake_classification defaults to enabled, so it should be "queued"
        classify_results = result["intake_classify"]["results"]
        assert classify_results, "Expected at least one classify result"
        assert classify_results[0]["status"] == "queued", (
            f"Agent with intake_classification enabled should get 'queued', got {classify_results[0]['status']!r}"
        )

    def test_unregistered_nonempty_agent_skips_enrichment(self, tmp_path, monkeypatch):
        """Unregistered non-empty agent_name -> enrich_session NOT awaited (unchanged behavior)."""
        from unittest.mock import AsyncMock, patch

        monkeypatch.setenv("TAOSMD_DATA_DIR", str(self.tmp))

        self._write_single_session(agent_name="unknown_agent")

        pipeline = _make_pipeline(self.tmp)

        # Pin memory-model resolution so the cpu-tier CI profile ("") cannot
        # override the patched detect_best_tier model and silently gate out
        # both stages (#678 head fails on CPU-only runners without this).
        monkeypatch.setattr(
            "taosmd.catalog_pipeline.resolve_memory_model",
            lambda fallback=None, **kw: "test-model",
        )

        with patch.object(
            pipeline, "detect_best_tier", new=AsyncMock(return_value=(2, "test-model"))
        ):
            enrich_spy = AsyncMock()
            with patch.object(pipeline.catalog, "enrich_session", enrich_spy):
                async def run():
                    await pipeline.init()
                    result = await pipeline.index_day("2025-04-13", agent_name="unknown_agent")
                    await pipeline.close()
                    return result

                result = asyncio.run(run())

        # Unknown agent should NOT run enrichment (is_task_enabled returns False for unknown)
        enrich_spy.assert_not_awaited()
        classify_results = result["intake_classify"]["results"]
        assert classify_results, "Expected at least one classify result"
        assert classify_results[0]["status"] == "disabled", (
            f"Unknown agent should get 'disabled', got {classify_results[0]['status']!r}"
        )
