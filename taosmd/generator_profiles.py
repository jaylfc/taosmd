"""Task-aware generator profiles.

A GeneratorProfile maps a workload to the best answer/memory generator PER
hardware tier. The active profile overrides the retrieval recipe's generator at
resolution time (see resolve_generator, added in a later task). An empty model
string is the retrieval-only (no local LLM) backend. Profiles are pure data, so
a new workload-to-model mapping is one row.

Design: docs/superpowers/specs/2026-06-24-task-aware-generator-profiles-design.md
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from . import recipes
from . import config as _config
from . import agents as _agents

# Highest VRAM first. Mirrors recipes.tier_of's vocabulary.
TIER_ORDER: tuple[str, ...] = ("gpu-12gb", "gpu-8gb", "gpu-4gb", "pi-npu", "cpu")

# Provider tokens recognised at the model boundary. Registry values are
# "provider:model" strings; backends want the bare model name.
KNOWN_PROVIDERS: tuple[str, ...] = ("ollama",)

# Default model names per role. These are the shipped defaults when no
# config override is set. Kept in one place so new hardcoded fallbacks
# are easy to audit (see tests/test_task_tsk_bpkune_defaults.py).
ROLE_DEFAULTS: dict[str, str] = {
    "reflect": "qwen3:4b",
    "crystallize": "qwen3:4b",
    "query_expansion": "qwen3:4b",
    "enricher": "qwen3:4b",
    "catalog_npu": "qwen3:4b",
    "verify": "qwen3:4b-instruct-2507",
}

# Ordered preference for picking a catalog enricher from available Ollama
# model names. Each entry is matched as a case-insensitive substring; first
# match wins. Order preserves today's selection (prefer 9b/27b, then any
# qwen3.5/qwen3 family).
CATALOG_MODEL_PREFERENCE: tuple[str, ...] = (
    "qwen3.5:9b",
    "qwen3.5:27b",
    "qwen3.5",
    "qwen3",
)

CATALOG_TIER3_PREFERENCES: tuple[str, ...] = ("qwen3.5:9b", "qwen3.5:27b")


def split_provider(resolved: str) -> tuple[str, str]:
    """Split a resolved ``provider:model`` string into ``(provider, model)``.

    Only a LEADING known provider token counts: model names legitimately
    contain colons (``qwen3.5:9b`` is a bare model, not a provider), so
    anything that doesn't start with a known provider passes through
    unchanged as ``("", resolved)``. Empty input yields ``("", "")``.

    Use this at HTTP call sites so the bare model name is what reaches the
    backend (live Ollama rejects the prefixed form); keep the prefixed
    string for storage and CLI display.
    """
    if not resolved:
        return ("", "")
    head, sep, rest = resolved.partition(":")
    if sep and head.lower() in KNOWN_PROVIDERS:
        return (head.lower(), rest)
    return ("", resolved)


@dataclass
class GeneratorProfile:
    id: str
    label: str
    workload: str
    models: dict  # tier -> "provider:model" ("" == retrieval-only / none)
    evidence: dict = field(default_factory=dict)
    notes: str = ""


_REGISTRY: dict[str, GeneratorProfile] = {}


def _register(p: GeneratorProfile) -> None:
    _REGISTRY[p.id] = p


_register(GeneratorProfile(
    id="balanced",
    label="Balanced (multi-session and long-context)",
    workload="multi-session conversational and long-context recall; the LoCoMo "
             "and BEAM leader. The default.",
    models={
        "gpu-12gb": "ollama:qwen3.5:9b",
        "gpu-8gb": "ollama:qwen3.5:9b",
        "gpu-4gb": "ollama:llama3.1:8b",
        "pi-npu": "",
        "cpu": "",
    },
    evidence={"source": "docs/benchmarks.md LoCoMo full-1540 tri-judge + BEAM"},
    notes="Mirrors the shipped per-tier recipe generators, so this default "
          "reproduces today's behaviour.",
))

_register(GeneratorProfile(
    id="factual-recall",
    label="Factual recall (single-fact QA)",
    workload="single-fact retrieval QA, LongMemEval style. NOT for "
             "conversational or long-context use.",
    models={
        "gpu-12gb": "ollama:granite4.1:8b",
        "gpu-8gb": "ollama:granite4.1:8b",
        "gpu-4gb": "ollama:llama3.1:8b",
    },
    evidence={
        "source": "docs/research-report.md F-016 / E-024 (granite4.1:8b "
                  "full-500 + LoCoMo probe) + N-017 (gemma4:12b prior pick) + "
                  "F-015 / E-023 (8 and 4GB full-500)",
        "scores": {"gpu-12gb": "granite4.1:8b 54.8 Qwen / 60.4 llama "
                               "(full-500, F-016)",
                   "gpu-8gb": "granite4.1:8b 54.8 Qwen / 60.4 llama (F-016) vs "
                              "prior llama3.1:8b 49.2 / 54.4 (E-023)"},
    },
    notes="Loses on conversational and long-context workloads (LoCoMo 0.475 "
          "vs 0.515 external judge, E-024 kill criterion), so pick it only "
          "for single-fact QA. granite4.1:8b at 4.9GB q4 (Apache-2.0) is a "
          "statistical tie with the prior 12GB pick gemma4:12b (54.8/60.4 vs "
          "53.8/61.4); the VRAM headroom and license break the tie, and the "
          "same weights serve the 8GB tier. The 4GB pick stays llama3.1:8b "
          "(granite does not fit 4GB).",
))


def get_profile(profile_id: str) -> GeneratorProfile | None:
    return _REGISTRY.get(profile_id)


def list_profiles() -> list[GeneratorProfile]:
    return list(_REGISTRY.values())


def default_profile_id() -> str:
    return "balanced"


def resolve_generator(agent: str | None = None, *, fallback: str | None = None,
                      data_dir=None) -> str:
    """Resolve the active generator model string for the current tier.

    Precedence: explicit pin > active profile (per-agent, then global,
    default balanced) for the detected tier > fallback > "".
    A "" result means retrieval-only (no local generator).
    """
    pin = _config.get_memory_model(data_dir)
    if pin:
        return pin
    pid = None
    if agent:
        try:
            pid = _agents.get_agent_generator_profile(agent, data_dir=data_dir)
        except _agents.AgentNotFoundError:
            pid = None
    pid = pid or _config.get_generator_profile(data_dir) or default_profile_id()
    prof = get_profile(pid)
    if prof is not None:
        tier = recipes.tier_of(recipes.local_probe())
        if tier in prof.models:
            return prof.models[tier]
    return fallback or ""


def resolve_model(role: str, *, fallback: str | None = None, data_dir=None) -> str | None:
    """Resolve a model role from config, with a fallback.

    This is deliberately simple: it does NOT consult the generator profile.
    An install without a `models` section gets exactly `fallback`, i.e.
    today's hard-coded value.

    Args:
        role: One of the recognised model roles (crystallize, reflect,
            query_expansion, cross_encoder_path, cross_encoder_provider).
        fallback: Value to return when config has no entry for the role.
        data_dir: Optional taosmd data dir.

    Returns:
        The configured model string, or `fallback` if unset/empty.
    """
    from . import config as _config  # local import to avoid cycle
    configured = _config.get_model_role(role, data_dir=data_dir)
    if configured is not None:
        return configured
    return fallback


def resolve_reranker_path(data_dir: str | os.PathLike | None = None) -> str:
    """Resolve the reranker ONNX model directory shared by the loader and setup.

    One path is resolved once and reused by both :class:`CrossEncoderReranker`
    and :func:`recipes.ensure_reranker_model`, so setup and the loader never
    look in different directories.

    Resolution:
      * an absolute configured ``cross_encoder_path`` is used as is;
      * a relative configured value resolves under ``<data_dir>`` and is
        reported as absent under that resolved location if missing, never
        silently replaced by the default;
      * with no config, search ``<data_dir>/models/cross-encoder-onnx``, then
        ``$TAOSMD_DIR/models/cross-encoder-onnx`` (same order as
        ``api._resolve_onnx_path`` for the embedder), then the legacy
        working-directory path ``models/cross-encoder-onnx`` only if it holds
        a model;
      * when none holds a model, the download or export target is
        ``<data_dir>/models/cross-encoder-onnx``.
    """
    from .api import _has_onnx_model  # local import to avoid cycle

    if data_dir is not None:
        resolved = os.fspath(data_dir)
    else:
        resolved = os.environ.get("TAOSMD_DATA_DIR") or os.path.expanduser("~/.taosmd")

    configured = _config.get_model_role("cross_encoder_path", data_dir=resolved)
    if configured is not None:
        p = Path(configured)
        if p.is_absolute():
            return str(p)
        # A relative configured value resolves under the served data dir. It is
        # reported as absent under that resolved location if missing; never
        # silently replaced by the default.
        return str(Path(resolved) / configured)

    # No config: search the install locations in order, then the legacy CWD
    # path only if it holds a model.
    taosmd_dir = Path(os.environ.get("TAOSMD_DIR", os.path.expanduser("~/taosmd")))
    candidates = [
        Path(resolved) / "models" / "cross-encoder-onnx",
        taosmd_dir / "models" / "cross-encoder-onnx",
        Path("models/cross-encoder-onnx"),
    ]
    for c in candidates:
        if _has_onnx_model(c):
            return str(c)
    # None holds a model: the download or export target lives under data_dir.
    return str(Path(resolved) / "models" / "cross-encoder-onnx")


def resolve_role_default(role: str) -> str | None:
    """Return the shipped default model name for a role, or None."""
    return ROLE_DEFAULTS.get(role)


def select_catalog_model(
    available_models: list[str],
    *,
    preference: tuple[str, ...] = CATALOG_MODEL_PREFERENCE,
    tier3: tuple[str, ...] = CATALOG_TIER3_PREFERENCES,
) -> tuple[int, str | None]:
    """Pick the best catalog enricher model from available Ollama names.

    Master semantics, exactly: first scan the whole list for a tier-3 model
    (a name CONTAINING a tier-3 preference entry, so tag-extended and
    namespaced names like ``hf.co/x/qwen3.5:9b`` count), then scan it for a
    tier-2 model (a name STARTING WITH any other preference entry). Within a
    pass, the first model in list order wins. Ollama's /api/tags order is not
    a preference order, so a tier-3 model later in the list still wins over
    a tier-2 model earlier in it. Returns (1, None) when nothing matches.

    Args:
        available_models: Ollama model names as returned by /api/tags.
        preference: Ordered candidate names; entries listed in `tier3` go in
            the first (substring, tier-3) pass, the rest in the second
            (prefix, tier-2) pass, each in preference order.
        tier3: Which preference entries count as tier-3. Defaults to
            CATALOG_TIER3_PREFERENCES, so default callers keep the fixed
            tier-3 set; pass a custom tuple to honour a caller's own tier-3
            membership instead of the module-level list.
    """
    tier3_names = {n.lower() for n in tier3}
    needles = tuple(n.lower() for n in preference)
    tier3_needles = tuple(n for n in needles if n in tier3_names)
    tier2 = tuple(n for n in needles if n not in tier3_names)
    for name in available_models:
        lower = name.lower()
        if any(needle in lower for needle in tier3_needles):
            return (3, name)
    for name in available_models:
        lower = name.lower()
        if any(lower.startswith(needle) for needle in tier2):
            return (2, name)
    return (1, None)
