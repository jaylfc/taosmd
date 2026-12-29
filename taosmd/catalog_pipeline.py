"""Catalog Pipeline Orchestrator (taOSmd).

Orchestrates the three-stage session processing pipeline:
  1. Split: split day's archive JSONL into per-session files
  2. Enrich: LLM-based topic/description/category enrichment
  3. Crystallize: compact digest + KG lesson extraction (tier >= 2 only)

The pipeline runs synchronously; each stage completes before the next begins.
For resource-constrained scheduling, taOS wraps this with its own job queue.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from .agents import run_if_enabled
from .config import get_llm_endpoint, resolve_memory_model
from . import generator_profiles as _gp
from .generator_profiles import split_provider
from .session_catalog import SessionCatalog
from .crystallize import CrystalStore
from .knowledge_graph import TemporalKnowledgeGraph

logger = logging.getLogger(__name__)


class CatalogPipeline:
    """Three-stage pipeline: split → enrich → crystallize.

    When job_queue and resource_manager are provided, heavy tasks
    (enrichment, crystallization) are dispatched through the queue
    """

    def __init__(
        self,
        archive_dir: str | Path,
        sessions_dir: str | Path,
        catalog_db: str | Path,
        crystals_db: str | Path,
        kg_db: str | Path,
        llm_url: str | None = None,
        llm_backend: str | None = None,
        data_dir: str | Path | None = None,
    ):
        self._archive_dir = Path(archive_dir)
        self._sessions_dir = Path(sessions_dir)
        self._catalog_db = Path(catalog_db)
        self._crystals_db = Path(crystals_db)
        self._kg_db = Path(kg_db)
        self._data_dir = data_dir

        # Resolve llm_url and llm_backend from config if not explicitly provided
        if llm_url is None or llm_backend is None:
            endpoint = get_llm_endpoint(data_dir)
            if endpoint:
                if llm_url is None:
                    llm_url = endpoint["url"]
                if llm_backend is None:
                    llm_backend = endpoint["backend"]
        self._llm_url = llm_url or "http://localhost:11434"
        self._llm_backend = llm_backend or "ollama"

        self.catalog = SessionCatalog(
            db_path=self._catalog_db,
            archive_dir=self._archive_dir,
            sessions_dir=self._sessions_dir,
        )

    async def init(self) -> None:
        """Initialise the SessionCatalog."""
        await self.catalog.init()

    async def close(self) -> None:
        """Close the SessionCatalog."""
        await self.catalog.close()

    # ------------------------------------------------------------------
    # Tier detection
    # ------------------------------------------------------------------

    async def detect_best_tier(self) -> tuple[int, str | None]:
        """Detect the best available processing tier and model.

        Checks Ollama first (GPU/CPU), then an OpenAI-compatible gateway, then
        rkllama/qmd (NPU).

        Tier 3: qwen3.5:9b+ (GPU worker or local GPU)
        Tier 2: qwen3:4b / qwen3.5:4b (NPU or CPU), or any reachable
                OpenAI-compatible gateway when backend=openai serving the
                configured or pinned memory model (any served model as
                fallback); backend=ollama keeps the qwen3/qwen3.5 name filter.
        Tier 1: no LLM available (heuristic only)
        """
        # Check Ollama first (standard endpoint)
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self._llm_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [m["name"] for m in data.get("models", [])]

                tier, model = _gp.select_catalog_model(models)
                if model is not None:
                    return (tier, model)
        except Exception as exc:
            logger.debug("Ollama not reachable at %s: %s", self._llm_url, exc)

        # OpenAI-compatible gateway: when the configured llm_endpoint backend is
        # 'openai', a reachable gateway serving the configured or pinned memory
        # model is enough for tier 2 or higher, and the tier does not depend on
        # model names starting with qwen3/qwen3.5. Ollama tiering (above) is
        # unchanged, so an Ollama fake with no qwen models keeps today's tier.
        if self._llm_backend == "openai":
            served = await self._openai_served_model()
            if served is not None:
                return (2, served)

        # Check rkllama/qmd (NPU on RK3588), typically on port 7832
        npu_default = _gp.resolve_model(
            "catalog_npu",
            fallback=_gp.resolve_role_default("catalog_npu"),
            data_dir=self._data_dir,
        )
        for npu_url in ["http://localhost:7832", "http://localhost:8080"]:
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(f"{npu_url}/health")
                    if resp.status_code == 200:
                        # rkllama is running; model comes from config/default.
                        logger.info("NPU backend detected at %s", npu_url)
                        return (2, npu_default)
            except Exception:
                continue

        # Fallback: an OpenAI-compatible server detected at the LLM URL (some
        # setups serve /v1/models under the Ollama backend). backend=openai:
        # reachability is enough for tier 2, model names need not start with
        # qwen3/qwen3.5, and the configured or pinned memory model is served
        # in preference to models[0]. backend=ollama keeps the old qwen3
        # /qwen3.5 name filter, so an Ollama with no qwen models stays tier 1.
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self._llm_url}/v1/models")
                if resp.status_code == 200:
                    models = [m["id"] for m in resp.json().get("data", [])]
                    if self._llm_backend == "openai":
                        if models:
                            return (2, self._preferred_served_model(models))
                    else:
                        tier, model = _gp.select_catalog_model(models)
                        if model is not None:
                            return (tier, model)
        except Exception as exc:
            logger.debug(
                "OpenAI-compatible /v1/models probe at %s failed: %s: %s",
                self._llm_url, type(exc).__name__, exc
            )

        return (1, None)

    def _preferred_served_model(self, models: list[str]) -> str | None:
        """Return the pinned/configured memory model when served, else models[0].

        ``resolve_memory_model`` returns a ``provider:model`` string; only the
        bare model name is compared against the served ids.
        """
        if not models:
            return None
        # The pipeline's own data_dir, so a custom install's pin is the one honoured.
        pinned = resolve_memory_model(data_dir=self._data_dir)
        if pinned:
            _, pinned_name = split_provider(pinned)
            if pinned_name and pinned_name in models:
                return pinned_name
        return models[0]

    async def _openai_served_model(self) -> str | None:
        """Return the id of a model served by the OpenAI-compatible gateway.

        Used when the configured llm_endpoint backend is 'openai'. A reachable
        gateway is enough for tier 2; the model name need not start with
        qwen3/qwen3.5. When the configured or pinned memory model is among the
        served models it is returned in preference to models[0]. Returns None
        when the gateway is unreachable or serves no models.
        """
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self._llm_url}/v1/models")
                if resp.status_code != 200:
                    return None
                models = [m["id"] for m in resp.json().get("data", [])]
                return self._preferred_served_model(models)
        except Exception as exc:
            logger.debug(
                "OpenAI served-model lookup at %s failed: %s: %s",
                self._llm_url, type(exc).__name__, exc
            )
            return None

    # ------------------------------------------------------------------
    # Stage runner
    # ------------------------------------------------------------------

    async def index_day(
        self,
        date: str,
        force: bool = False,
        skip_crystallize: bool = False,
        agent_name: str = "",
        data_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run all 3 stages for one day.

        Args:
            date: YYYY-MM-DD
            force: force re-split even if entries already exist
            skip_crystallize: skip stage 3 even when tier >= 2

        Returns:
            dict with keys date, split, enrich, crystallize, total_time
        """
        data_dir = data_dir or self._data_dir
        t0 = time.time()
        result: dict[str, Any] = {
            "date": date,
            "split": {},
            "intake_classify": {},
            "enrich": {},
            "crystallize": {},
            "total_time": 0.0,
        }

        # --- Stage 1: Split ---
        split_result = self.catalog.split_day(date, force=force)
        result["split"] = split_result
        if split_result.get("error"):
            # The day keeps what it had: the later stages must not rewrite it.
            result["intake_classify"] = {"count": 0, "results": [], "errors": []}
            result["enrich"] = {"enriched": 0, "tier": None, "model": None, "errors": []}
            result["total_time"] = round(time.time() - t0, 3)
            return result

        tier, model = await self.detect_best_tier()
        # The memory model is a system-wide setting. When configured it
        # overrides the auto-detected model; when unset, the detected model
        # (prior behaviour) is kept as the fallback.
        model = resolve_memory_model(fallback=model)
        if model:
            # Resolved profile values are provider-prefixed ("ollama:qwen3.5:9b");
            # enrich_session and crystallize POST the model name verbatim to
            # /api/generate, which wants the bare model name.
            _, model = split_provider(model)

        # --- Stage 1b: Intake Classification (taxonomy filing) ---
        classify_results = []
        classify_errors = []
        if tier >= 2 and model:
            sessions_to_classify = await self.catalog.lookup_date(date)
            for session in sessions_to_classify:
                sid = session["id"]
                # Gate on the agent that OWNS the session. The pipeline-level
                # agent_name is empty in the documented nightly cron
                # (auto_setup._install_cron), which used to resolve every
                # tenant's tasks as disabled regardless of their librarian
                # config (#636).
                _owner = session.get("agent_name") or agent_name
                enabled = (not _owner) or run_if_enabled(
                    _owner, "intake_classification",
                    lambda: True, fallback=False, data_dir=data_dir
                )
                # Anonymous callers (agent_name is None or "") always run.
                if enabled:
                    classify_results.append({"session_id": sid, "status": "queued"})
                else:
                    classify_results.append({"session_id": sid, "status": "disabled"})
        result["intake_classify"] = {
            "count": len(classify_results),
            "results": classify_results,
            "errors": classify_errors,
        }

        # --- Stage 2: Enrich ---

        sessions = await self.catalog.lookup_date(date)
        enriched_count = 0
        enrich_errors = []

        for session in sessions:
            sid = session["id"]
            _owner = session.get("agent_name") or agent_name
            if tier >= 2 and model:
                _enrich_enabled = (not _owner) or run_if_enabled(
                    _owner, "catalog_enrichment",
                    lambda: True, fallback=False, data_dir=data_dir
                )
                # Anonymous callers (agent_name is None or "") always run.
                if _enrich_enabled:
                    try:
                        await self.catalog.enrich_session(
                            session_id=sid,
                            llm_url=self._llm_url,
                            model=model,
                            tier=tier,
                            agent_name=_owner,
                            llm_backend=self._llm_backend,
                            data_dir=self._data_dir,
                        )
                        enriched_count += 1
                    except Exception as exc:
                        logger.warning("Enrich failed for session %s: %s", sid, exc)
                        enrich_errors.append({"session_id": sid, "error": str(exc)})
                else:
                    enriched_count += 1  # heuristic fallback, counted as done
            else:
                enriched_count += 1

        result["enrich"] = {
            "enriched": enriched_count,
            "tier": tier,
            "model": model,
            "errors": enrich_errors,
        }

        # --- Stage 3: Crystallize ---
        # Gate per-session on the owning agent (see #636): a stage-level gate
        # on the pipeline agent_name would skip all tenants whenever any one
        # tenant disables the task, or none when the nightly cron passes "".
        _any_crystallize_enabled = False
        sessions_fresh_all = await self.catalog.lookup_date(date)
        for session in sessions_fresh_all:
            if run_if_enabled(session.get("agent_name") or agent_name,
                              "crystallise", lambda: True, fallback=False,
                              data_dir=data_dir):
                _any_crystallize_enabled = True
                break
        if tier >= 2 and not skip_crystallize and model and _any_crystallize_enabled:
            crystallized_count = 0
            crystal_errors = []

            cs = CrystalStore(db_path=self._crystals_db)
            await cs.init()
            kg = TemporalKnowledgeGraph(db_path=self._kg_db)
            await kg.init()

            sessions_fresh = await self.catalog.lookup_date(date, agent_name=agent_name or None)
            for session in sessions_fresh:
                sid = session["id"]
                if not run_if_enabled(session.get("agent_name") or agent_name,
                                      "crystallise", lambda: True, fallback=False,
                                      data_dir=data_dir):
                    continue
                try:
                    ctx = await self.catalog.get_session_context(sid, agent_name=agent_name or None)
                    if ctx is None:
                        continue

                    content_lines = ctx.get("archive_lines") or []
                    turns = []
                    for line in content_lines:
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        summary = event.get("summary") or (
                            event.get("data", {}) or {}
                        ).get("content", "")
                        turn = {
                            "role": "user",
                            "content": summary,
                        }
                        ts = event.get("timestamp")
                        if ts is not None:
                            turn["timestamp"] = ts
                        turns.append(turn)

                    if turns:
                        await cs.crystallize(
                            session_id=str(sid),
                            turns=turns,
                            llm_url=self._llm_url,
                            model=model,
                            kg=kg,
                            llm_backend=self._llm_backend,
                        )
                        crystallized_count += 1

                except Exception as exc:
                    logger.warning("Crystallize failed for session %s: %s", sid, exc)
                    crystal_errors.append({"session_id": sid, "error": str(exc)})

            await cs.close()
            await kg.close()

            result["crystallize"] = {
                "crystallized": crystallized_count,
                "errors": crystal_errors,
            }
        else:
            if tier < 2:
                _skip_reason = "tier < 2"
            elif not model:
                _skip_reason = "no model resolved"
            elif not _any_crystallize_enabled:
                _skip_reason = "task gate off (crystallise disabled for agent)"
            else:
                _skip_reason = "skip_crystallize=True"
            result["crystallize"] = {
                "crystallized": 0,
                "skipped": True,
                "reason": _skip_reason,
            }

        result["total_time"] = round(time.time() - t0, 3)
        return result

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    async def index_yesterday(self) -> dict[str, Any]:
        """Convenience for cron: index yesterday's date."""
        yesterday = (datetime.now(tz=timezone.utc) - timedelta(days=1)).strftime(
            "%Y-%m-%d"
        )
        return await self.index_day(yesterday)

    async def index_range(
        self,
        start_date: str,
        end_date: str,
        force: bool = False,
    ) -> list[dict[str, Any]]:
        """Index all dates in an inclusive range.

        Args:
            start_date: YYYY-MM-DD
            end_date:   YYYY-MM-DD
            force:      force re-split for each day

        Returns:
            List of per-day result dicts.
        """
        start = datetime.strptime(start_date, "%Y-%m-%d").date()
        end = datetime.strptime(end_date, "%Y-%m-%d").date()

        results = []
        current = start
        while current <= end:
            day_str = current.strftime("%Y-%m-%d")
            result = await self.index_day(day_str, force=force)
            results.append(result)
            current += timedelta(days=1)

        return results

    async def rebuild(self) -> list[dict[str, Any]]:
        """Find all archive files by globbing and index each date with force=True.

        Returns:
            List of per-day result dicts.
        """
        archive_files = sorted(self._archive_dir.glob("**/*.jsonl"))
        archive_files += sorted(self._archive_dir.glob("**/*.jsonl.gz"))
        # Sealing wrap logs are never archive data. Only files directly under a
        # keys directory's wraps/ are skipped (a keys directory is one that holds
        # an install key file), never a subtree by name.
        def _in_keys(f) -> bool:
            wraps = f.parent
            return (
                wraps.name == "wraps"
                and re.fullmatch(r"(?:[0-9a-f]{64}|spool-[0-9a-f]{16})\.jsonl", f.name) is not None
                and any((wraps.parent / n).exists() for n in ("install_key.json", "install_public.json"))
            )

        archive_files = [f for f in archive_files if not _in_keys(f)]

        dates_seen: set[str] = set()
        results = []

        for path in archive_files:
            # Expect structure: archive_dir/YYYY/MM/DD.jsonl[.gz]
            try:
                # Walk up from filename to get year/month/day
                day_part = path.stem  # "DD" (strip .jsonl or .jsonl from .gz)
                if day_part.endswith(".jsonl"):
                    day_part = day_part[:-6]
                month_part = path.parent.name
                year_part = path.parent.parent.name
                date_str = f"{year_part}-{month_part}-{day_part}"
                # Validate
                datetime.strptime(date_str, "%Y-%m-%d")
            except (ValueError, IndexError):
                logger.warning("Skipping unrecognised archive path: %s", path)
                continue

            if date_str in dates_seen:
                continue
            dates_seen.add(date_str)

            result = await self.index_day(date_str, force=True)
            results.append(result)

        return results
