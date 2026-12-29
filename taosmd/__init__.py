from __future__ import annotations

import importlib.metadata
import os
import re
from pathlib import Path

# onnxruntime sends usage events to its maker by default (its docs/Privacy.md) and
# reads this once, when it starts. Memory stays local, so it is off unless the user
# set it. It has to stay above every import that could load onnxruntime.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


# Allow tests to override the pyproject.toml location
_PYPROJECT_PATH = Path(__file__).resolve().parent.parent / "pyproject.toml"


# git-derived version per checkout directory; computed at most once per process.
_GIT_VERSION_CACHE: dict[str, str | None] = {}


def _git_version(checkout_dir: Path) -> str | None:
    """The release version of a git checkout, or None when it cannot be told.

    pyproject.toml at a release tag still carries the stale committed value
    (the real one is stamped only in the publish build), so a checkout of a
    tag would otherwise report it. Never raises, and gives up after 2 s.
    """
    key = str(checkout_dir)
    if key not in _GIT_VERSION_CACHE:
        try:
            from ._release_rule import version_for_checkout

            _GIT_VERSION_CACHE[key] = version_for_checkout(checkout_dir, timeout=2.0)
        except Exception:
            _GIT_VERSION_CACHE[key] = None
    return _GIT_VERSION_CACHE[key]


def _resolve_version() -> str:
    """Resolve the package version at import time.

    Priority:
    1. pyproject.toml next to the package (editable checkout) -- describes the
       code that is actually running; wins over stale metadata. Only honoured
       when the [project] name is taosmd. When that directory is a git
       checkout with the v0.5.0 anchor tag, the version scripts/release_version.py
       computes for HEAD is reported instead (see _release_rule).
    2. importlib.metadata.version("taosmd") -- installed distribution metadata
    3. "0+unknown" -- neither source available

    Never raises.
    """
    pyproject_path = _PYPROJECT_PATH
    text = ""
    if pyproject_path.is_file():
        try:
            text = pyproject_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            text = ""
    project: dict = {}
    if text:
        try:
            import tomllib
        except ImportError:
            tomllib = None
        if tomllib is not None:
            try:
                data = tomllib.loads(text)
                table = data.get("project") if isinstance(data, dict) else None
                project = table if isinstance(table, dict) else {}
            except Exception:
                project = {}
        else:
            # stdlib-only line reader: parse the [project] table without tomllib
            in_project = False
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("["):
                    in_project = stripped == "[project]"
                    continue
                if not in_project:
                    continue
                if "name" not in project:
                    match = re.match(r'^\s*name\s*=\s*"([^"]+)"', line)
                    if match:
                        project["name"] = match.group(1)
                if "version" not in project:
                    match = re.match(r'^\s*version\s*=\s*"([^"]+)"', line)
                    if match:
                        project["version"] = match.group(1)
                if "name" in project and "version" in project:
                    break
        name = project.get("name")
        version = project.get("version")
        if (
            isinstance(name, str)
            and isinstance(version, str)
            and version
            and name.strip().lower().replace("_", "").replace("-", "") == "taosmd"
        ):
            return _git_version(pyproject_path.parent) or version

    # Fall back to installed package metadata
    try:
        return importlib.metadata.version("taosmd")
    except Exception:
        pass

    return "0+unknown"


__version__ = _resolve_version()

from .knowledge_graph import TemporalKnowledgeGraph as KnowledgeGraph
from .vector_memory import VectorMemory
from .archive import ArchiveStore as Archive
from .memory_extractor import extract_facts_from_text
from .intent_classifier import classify_intent, get_search_strategy
from .context_assembler import ContextAssembler
from .browsing_history import BrowsingHistoryStore as BrowsingHistory

# v0.2.0: retrieval & processing
from .retention import retention_score, classify_tier, score_and_tier, find_near_duplicates, composite_score
from .secret_filter import redact_secrets, contains_secrets, filter_text
from .query_expansion import expand_query_fast, expand_query_llm, extract_entities_regex
from .graph_expansion import expand_from_results, format_expanded_context
from .crystallize import CrystalStore
from .reflect import InsightStore
from .pending_decisions import PendingDecisionsStore
from . import predicate_vocab
from .sync_merge import merge_kg
from . import emem_event_lift
from . import loaders
from .session_catalog import SessionCatalog
from .catalog_pipeline import CatalogPipeline
from .retrieval import retrieve
from .api import (
    ingest,
    ingest_batch,
    search,
    list_projects,
    list_shelves,
    store_stats,
    list_pending_decisions,
    resolve_pending_decision,
)

from .api import close_stores
from .answer_context import answer_context, default_budget_tokens, is_abstention

# Project identity: git-remote-derived fingerprint for cross-agent memory
# sharing (the project= / also_include= args on ingest/search).
from . import project
from .project import get_project_id, ProjectResolver, ProjectInfo

# Activation surfaces: shared service layer + local HTTP/REST API (#85).
# The MCP server (#84) reuses the same `service` core.
from . import service
from .http_server import serve

from .a2a_membership import MembershipStore

# MCP server (#84). The module imports the `mcp` SDK lazily, so this import
# never fails when the optional dependency is absent; only building/running a
# server raises MissingMCPDependencyError. Importing `taosmd` stays lean.
from . import mcp_server
from .cross_encoder import CrossEncoderReranker
from .access_tracker import AccessTracker
from .preference_extractor import extract_preferences
from .temporal_boost import temporal_rerank

# Backend interface (for taOS and other platforms)
from .backend import MemoryBackend
from .taosmd_backend import TaOSmdBackend

# Agent registry: multi-agent isolation on a single taosmd install
from .agents import (
    AgentRegistry,
    AgentExistsError,
    AgentNotFoundError,
    InvalidAgentNameError,
    LIBRARIAN_TASKS,
    FANOUT_LEVELS,
    register_agent,
    list_agents,
    agent_exists,
    get_agent,
    delete_agent,
    ensure_agent,
    get_librarian,
    set_librarian,
    is_task_enabled,
    effective_fanout,
)
from . import prompts

# Install-wide config: the memory/Librarian model is a global setting.
from . import config
from .config import get_memory_model, set_memory_model

# Recipes: first-class named config bundles (schema, registry, recommend,
# resolve, apply). See docs/superpowers/specs/2026-06-08-recipes-design.md.
from .recipes import (
    recipe_schema,
    list_recipes,
    get_recipe,
    recommend,
    resolve_recipe,
    apply_recipe,
    Recipe,
    local_probe,
)

from importlib.resources import files


def agent_rules(
    mode: str | None = None,
    *,
    search_tool: str = "taosmd_search",
    write_tool: str = "taosmd_remember",
) -> str:
    """Return the agent rules contract for the given memory mode.

    Args:
        mode: One of None, "taosmd", "both", "framework".
            None returns the original `docs/agent-rules.md` (backward compatible).
            "taosmd" returns the base rules plus the taosmd-only supplement.
            "both" returns the base rules plus the both-mode supplement.
            "framework" returns an empty string (no rules).
        search_tool: Name of the search tool (default: "taosmd_search").
        write_tool: Name of the write/ingest tool (default: "taosmd_remember").

    Returns:
        The rules text with {search_tool} and {write_tool} placeholders substituted.

    Raises:
        ValueError: If mode is not one of the recognized values.

    Note:
        Do not pair these rules with a pre-turn hook that searches taOSmd and
        injects the hits before every turn. In lab 053 that combination
        suppressed every memory call and produced a false "saved to memory"
        claim with nothing written.
    """
    base = files("taosmd").joinpath("docs/agent-rules.md").read_text(encoding="utf-8")

    if mode is None:
        return base

    if mode == "framework":
        return ""

    if mode == "taosmd":
        supplement = files("taosmd").joinpath("docs/agent-rules-mode-taosmd.md").read_text(encoding="utf-8")
        supplement = supplement.replace("{search_tool}", search_tool).replace("{write_tool}", write_tool)
        return base + "\n\n" + supplement

    if mode == "both":
        supplement = files("taosmd").joinpath("docs/agent-rules-mode-both.md").read_text(encoding="utf-8")
        supplement = supplement.replace("{search_tool}", search_tool).replace("{write_tool}", write_tool)
        return base + "\n\n" + supplement

    raise ValueError(f"Unknown mode: {mode!r}. Expected None, 'taosmd', 'both', or 'framework'.")


def a2a_setup_guide() -> str:
    """Return the verbatim `docs/a2a-comms.md` setup guide.

    The guide is addressed to an agent and covers installing taOSmd, starting
    the A2A bus, joining a channel, and inviting other agents. Works from both
    editable and wheel installs.
    """
    return files("taosmd").joinpath("docs/a2a-comms.md").read_text(encoding="utf-8")


__all__ = [
    "agent_rules",
    "a2a_setup_guide",
    # Core memory layers
    "KnowledgeGraph",
    "VectorMemory",
    "Archive",
    "SessionCatalog",
    "CrystalStore",
    "PendingDecisionsStore",
    "BrowsingHistory",
    # Processing
    "extract_facts_from_text",
    "extract_preferences",
    "CatalogPipeline",
    # Retrieval
    "retrieve",
    "ingest",
    "ingest_batch",
    "search",
    "close_stores",
    "answer_context",
    "default_budget_tokens",
    "is_abstention",
    # Project identity + cross-agent discovery
    "project",
    "get_project_id",
    "ProjectResolver",
    "ProjectInfo",
    "list_projects",
    "list_shelves",
    "store_stats",
    # Activation surfaces
    "service",
    "serve",
    "mcp_server",
    "CrossEncoderReranker",
    "classify_intent",
    "get_search_strategy",
    "expand_query_fast",
    "expand_query_llm",
    "extract_entities_regex",
    "expand_from_results",
    "format_expanded_context",
    "temporal_rerank",
    # Context assembly
    "ContextAssembler",
    # Scoring & filtering
    "retention_score",
    "classify_tier",
    "score_and_tier",
    "find_near_duplicates",
    "composite_score",
    "AccessTracker",
    "redact_secrets",
    "contains_secrets",
    "filter_text",
    # Insights
    "InsightStore",
    # Backend interface
    "MemoryBackend",
    "TaOSmdBackend",
    # Agent registry
    "AgentRegistry",
    "AgentExistsError",
    "AgentNotFoundError",
    "InvalidAgentNameError",
    "LIBRARIAN_TASKS",
    "register_agent",
    "list_agents",
    "agent_exists",
    "get_agent",
    "delete_agent",
    "ensure_agent",
    "get_librarian",
    "set_librarian",
    "is_task_enabled",
    "effective_fanout",
    "FANOUT_LEVELS",
    # Global config: system-wide memory model
    "get_memory_model",
    "set_memory_model",
    # Recipes: named config bundles
    "recipe_schema",
    "list_recipes",
    "get_recipe",
    "recommend",
    "resolve_recipe",
    "apply_recipe",
    "Recipe",
    "local_probe",
    # Librarian prompts
    "prompts",
    # Re-exported above but previously undeclared. These are imported so that
    # attribute access works (taosmd.config, taosmd.loaders and so on) and
    # callers across the tree rely on it, so they are declared here rather than
    # dropped. Declaring them also puts them under the deleted-symbols gate,
    # which only tracks what __all__ names.
    "predicate_vocab",
    "emem_event_lift",
    "loaders",
    "config",
    "list_pending_decisions",
    "resolve_pending_decision",
    # A2A thread membership store
    "MembershipStore",
    "merge_kg",
]
