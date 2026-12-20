"""Recipes: first-class named config bundles for taosmd retrieval + ingest.

A Recipe declares four typed config sections (retrieval, ingest, generator,
librarian) plus a read-only metadata block (benchmark scores, tier, pros/cons).
The schema export lets any consumer render a recipe generically; the registry
holds the recipes we have actually benchmarked; resolution + application make a
fresh install run a real recipe. See docs/superpowers/specs/2026-06-08-recipes-design.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Recipe:
    id: str
    name: str
    retrieval: dict
    ingest: dict
    generator: dict
    librarian: dict
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Recipe":
        return cls(
            id=d["id"], name=d["name"],
            retrieval=dict(d["retrieval"]), ingest=dict(d["ingest"]),
            generator=dict(d["generator"]), librarian=dict(d["librarian"]),
            metadata=dict(d.get("metadata", {})),
        )


def recipe_schema() -> dict:
    """JSON Schema for the recipe config bundle (renderable generically)."""
    return {
        "type": "object",
        "required": ["id", "name", "retrieval", "ingest", "generator", "librarian"],
        "properties": {
            "id": {"type": "string", "description": "Stable recipe slug"},
            "name": {"type": "string", "description": "Human label"},
            "retrieval": {
                "type": "object",
                "properties": {
                    "strategy": {"type": "string",
                                 "enum": ["thorough", "fast", "minimal", "custom"],
                                 "default": "thorough",
                                 "description": "Retrieval strategy"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50,
                              "default": 5, "description": "Final result count"},
                    "candidate_top_k": {"type": "integer", "minimum": 5,
                                        "maximum": 100, "default": 20,
                                        "description": "Pool size before rerank"},
                    "fusion": {"type": "string",
                               "enum": ["boost", "rrf", "mem0_additive"],
                               "default": "boost",
                               "description": "Hybrid fusion mode"},
                    "reranker": {"type": "string",
                                 "enum": ["none", "bge-v2-m3"], "default": "none",
                                 "description": "Cross-encoder reranker"},
                    "adjacent_neighbors": {"type": "integer", "minimum": 0,
                                           "maximum": 4, "default": 0,
                                           "description": "Positional neighbours per hit"},
                    "llm_reranker": {"type": "boolean", "default": False,
                                     "description": "Listwise LLM second pass"},
                    "late_interaction": {"type": "boolean", "default": False,
                                         "description": "ColBERT-style token-level MaxSim scoring"},
                    "colbert_model": {"type": "string", "default": "",
                                      "description": "HuggingFace model ID for the ColBERT backbone"},
                    "embed_model": {"type": "string", "default": "minilm-onnx",
                                    "description": "Dense ONNX embedder model dir name (e.g. minilm-onnx, arctic-embed-s). Seeds config.vector_memory.embed_model at setup; a store-level choice, not per-query"},
                },
            },
            "ingest": {
                "type": "object",
                "properties": {
                    "extraction": {"type": "boolean", "default": True,
                                   "description": "Run LLM enrichment on ingest"},
                    "extraction_model": {"type": "string", "default": "",
                                         "description": "provider:model or '' to inherit"},
                    "embed_verbatim": {"type": "boolean", "default": True,
                                       "description": "Archive + embed raw turns"},
                },
            },
            "generator": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "default": "",
                              "description": "provider:model for synthesis, '' to inherit"},
                },
            },
            "librarian": {
                "type": "object",
                "properties": {
                    "fanout": {"type": "string",
                               "enum": ["off", "low", "med", "high"], "default": "low",
                               "description": "Per-layer fan-out level"},
                    "worker_aware": {"type": "boolean", "default": True,
                                     "description": "Scale fanout by worker capabilities"},
                },
            },
            "metadata": {
                "type": "object",
                "description": "Read-only display + ranking input",
                "properties": {
                    "tier": {"type": "string",
                             "enum": ["pi-npu", "cpu", "gpu-4gb", "gpu-8gb",
                                      "gpu-12gb", "unconstrained"]},
                    "scores": {"type": "object",
                               "description": "judge -> float"},
                    "pros": {"type": "array", "items": {"type": "string"}},
                    "cons": {"type": "array", "items": {"type": "string"}},
                    "est_latency": {"type": "string",
                                    "enum": ["low", "medium", "high"]},
                    "est_footprint": {"type": "string",
                                      "enum": ["low", "medium", "high"]},
                    "source": {"type": "string"},
                },
            },
        },
    }


# Built-in recipes. Scores are copied verbatim from docs/benchmarks.md
# "Full-1540 leader (tri-judge, Jun 2026)". Do not invent numbers.
_REGISTRY: dict[str, Recipe] = {}


def _register(r: Recipe) -> None:
    _REGISTRY[r.id] = r


_register(Recipe(
    id="maxsim-rerank-9b",
    name="MaxSim + rerank (12 GB GPU)",
    retrieval={"strategy": "thorough", "limit": 5, "candidate_top_k": 50,
               "fusion": "mem0_additive", "reranker": "bge-v2-m3",
               "adjacent_neighbors": 2, "llm_reranker": False},
    ingest={"extraction": True, "extraction_model": "", "embed_verbatim": True},
    generator={"model": "ollama:qwen3.5:9b"},
    librarian={"fanout": "med", "worker_aware": True},
    metadata={"tier": "gpu-12gb",
              "scores": {"gemma4:e2b": 0.748, "llama3.1:8b": 0.394,
                         "qwen3:4b-instruct-2507": 0.659},
              "pros": ["Highest recall on every judge",
                       "Best on a 12 GB GPU where the reranker fits"],
              "cons": ["Needs the bge-v2-m3 cross-encoder (a model download)",
                       "Higher per-query latency than RRF"],
              "est_latency": "high", "est_footprint": "high",
              "source": "docs/benchmarks.md full-1540 tri-judge"}))

_register(Recipe(
    id="rrf-9b",
    name="RRF (12 GB GPU, no reranker)",
    retrieval={"strategy": "thorough", "limit": 5, "candidate_top_k": 20,
               "fusion": "rrf", "reranker": "none",
               "adjacent_neighbors": 2, "llm_reranker": True},
    ingest={"extraction": True, "extraction_model": "", "embed_verbatim": True},
    generator={"model": "ollama:qwen3.5:9b"},
    librarian={"fanout": "med", "worker_aware": True},
    metadata={"tier": "gpu-12gb",
              "scores": {"gemma4:e2b": 0.723, "llama3.1:8b": 0.390,
                         "qwen3:4b-instruct-2507": 0.634},
              "pros": ["Leader-class recall with no reranker download",
                       "Lower latency than MaxSim+rerank"],
              "cons": ["About 0.025 below the leader on lenient + qwen judges"],
              "est_latency": "medium", "est_footprint": "medium",
              "source": "docs/benchmarks.md full-1540 tri-judge"}))

_register(Recipe(
    id="fast-8b",
    name="Fast (4 GB GPU / realtime)",
    retrieval={"strategy": "thorough", "limit": 5, "candidate_top_k": 20,
               "fusion": "rrf", "reranker": "none",
               "adjacent_neighbors": 2, "llm_reranker": False,
               "embed_model": "arctic-embed-s"},
    ingest={"extraction": True, "extraction_model": "", "embed_verbatim": True},
    generator={"model": "ollama:llama3.1:8b"},
    librarian={"fanout": "low", "worker_aware": True},
    metadata={"tier": "gpu-4gb",
              "scores": {"gemma4:e2b": 0.636, "llama3.1:8b": 0.433,
                         "qwen3:4b-instruct-2507": 0.608},
              "pros": ["About 2.4x faster than the 9B leader, fits a 4 GB GPU",
                       "Edges the leader on the strict llama judge (noise band)",
                       "Dense embedder is arctic-embed-s, +0.157 R@K and +0.0565 judged over MiniLM at the same dim and latency (F-010); recipe-level tri-judge re-run pending"],
              "cons": ["About 0.04 to 0.05 below the leader on the other two judges"],
              "est_latency": "low", "est_footprint": "low",
              "source": "docs/benchmarks.md full-1540 tri-judge"}))

_register(Recipe(
    id="lite-pi",
    name="Lite (no-LLM ingest, Pi / CPU)",
    retrieval={"strategy": "fast", "limit": 5, "candidate_top_k": 20,
               "fusion": "boost", "reranker": "none",
               "adjacent_neighbors": 2, "llm_reranker": False,
               "embed_model": "arctic-embed-s"},
    ingest={"extraction": False, "extraction_model": "", "embed_verbatim": True},
    generator={"model": ""},
    librarian={"fanout": "low", "worker_aware": False},
    metadata={"tier": "pi-npu",
              "scores": {"gemma4:e2b": 0.607, "llama3.1:8b": 0.353,
                         "qwen3:4b-instruct-2507": 0.568},
              "pros": ["No LLM extraction cost per turn; safe on Pi 4B CPU",
                       "Archive + embed + retrieve unchanged, so recall holds",
                       "Dense embedder is arctic-embed-s, +0.157 R@K and +0.0565 judged over MiniLM at the same dim and latency (F-010); recipe-level tri-judge re-run pending"],
              "cons": ["No enriched facts/events; relies on raw embedding recall",
                       "About 0.04 to 0.07 below the leader across judges"],
              "est_latency": "low", "est_footprint": "low",
              "source": "docs/benchmarks.md full-1540 tri-judge"}))

_register(Recipe(
    id="lateint-9b",
    name="Late-interaction MaxSim (CPU-viable, no reranker)",
    retrieval={"strategy": "thorough", "limit": 10, "candidate_top_k": 20,
               "fusion": "mem0_additive", "reranker": "none",
               "adjacent_neighbors": 2, "llm_reranker": False,
               "late_interaction": True,
               "colbert_model": "answerdotai/answerai-colbert-small-v1"},
    ingest={"extraction": True, "extraction_model": "", "embed_verbatim": True},
    generator={"model": "ollama:qwen3.5:9b"},
    librarian={"fanout": "med", "worker_aware": True},
    metadata={"tier": "gpu-8gb",
              "scores": {"gemma4:e2b": 0.716, "llama3.1:8b": 0.388,
                         "qwen3:4b-instruct-2507": 0.656,
                         "qwen3:14b": 0.542},
              "pros": ["No reranker model download required",
                       "+0.04 over dense retrieval on strict judges",
                       "Retrieval CPU-viable at about 110ms per query"],
              "cons": ["Requires sentence-transformers for the token embedding path",
                       "Backbone MaxSim, not the trained ColBERT projected space yet (pylate measures that next)",
                       "Larger per-memory footprint than pooled cosine (full token matrix stored)"],
              "est_latency": "medium", "est_footprint": "medium",
              "source": "docs/benchmarks.md full-1540 tri-judge"}))


def get_recipe(recipe_id: str) -> Recipe | None:
    return _REGISTRY.get(recipe_id)


def list_recipes() -> list[Recipe]:
    return list(_REGISTRY.values())


import os
import shutil
import subprocess


def _detect_gpu() -> dict:
    """Best-effort, dependency-free GPU sniff."""
    # NVIDIA via nvidia-smi
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                vram = int(out.stdout.strip().splitlines()[0].strip())
                return {"type": "nvidia", "vram_mb": vram}
        except Exception:
            pass

    # AMD via rocm-smi / amd-smi, then sysfs
    # rocm-smi reports VRAM Total Memory (B) in bytes; amd-smi reports MiB.
    # Each tool parses only its VRAM column instead of max() over every number.
    for cmd, args, label, divisor in (
        ("rocm-smi", ["--showmeminfo", "vram", "--csv"], "VRAM Total Memory (B)", 1024 * 1024),
        ("amd-smi", ["metric", "--mem", "--csv"], "VRAM Total Memory (MiB)", 1),
    ):
        if shutil.which(cmd):
            try:
                out = subprocess.run(
                    [cmd, *args],
                    capture_output=True, text=True, timeout=5,
                )
                if out.returncode == 0 and out.stdout:
                    raw = _csv_value_after_label(out.stdout, label)
                    if raw:
                        vram_mb = raw // divisor
                        if vram_mb > 0:
                            return {"type": "amd", "vram_mb": vram_mb}
            except Exception:
                pass
    amd_vram = _read_sysfs_vram_mb(vendor_ids={"0x1002"})
    if amd_vram:
        return {"type": "amd", "vram_mb": amd_vram}

    # Intel via xpu-smi, then sysfs
    if shutil.which("xpu-smi"):
        try:
            out = subprocess.run(
                ["xpu-smi", "discovery", "-d", "0", "-j"],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                # JSON output may include "memory_physical_size_byte" or similar.
                import json as _json
                data = _json.loads(out.stdout)
                # Walk nested dict/list to find a memory size field.
                def _find_mem(obj):
                    if isinstance(obj, dict):
                        for k, v in obj.items():
                            lk = str(k).lower()
                            if "memory" in lk and ("byte" in lk or "size" in lk) and isinstance(v, (int, float)):
                                return int(v)
                            found = _find_mem(v)
                            if found:
                                return found
                    elif isinstance(obj, list):
                        for v in obj:
                            found = _find_mem(v)
                            if found:
                                return found
                    return None
                mem = _find_mem(data)
                if mem:
                    # xpu-smi reports bytes.
                    vram_mb = mem // (1024 * 1024)
                    if vram_mb > 0:
                        return {"type": "intel", "vram_mb": vram_mb}
        except Exception:
            pass
    intel_vram = _read_sysfs_vram_mb(vendor_ids={"0x8086"})
    if intel_vram:
        return {"type": "intel", "vram_mb": intel_vram}

    # Apple Metal (unified memory): present on darwin with arm64
    import platform
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return {"type": "metal", "vram_mb": _total_ram_mb()}
    return {"type": "none", "vram_mb": 0}


def _csv_value_after_label(stdout: str, label: str) -> int | None:
    """First integer cell directly after a CSV cell equal to ``label`` (case-insensitive).

    Parses only the named column instead of max() over every number, so a stray
    large integer elsewhere in tool output is not mistaken for VRAM.
    """
    for line in stdout.splitlines():
        parts = [cell.strip() for cell in line.split(",")]
        for index, cell in enumerate(parts):
            if cell.lower() == label.lower() and index + 1 < len(parts):
                try:
                    return int(parts[index + 1])
                except ValueError:
                    continue
    return None


def _read_sysfs_vram_mb(*, vendor_ids: set[str], drm_root: Path = Path("/sys/class/drm")) -> int:
    """Read total VRAM (MB) from DRM sysfs for matching GPU vendor IDs.

    ``drm_root`` is injectable so the read can be pointed at a fake tree in
    tests. ``mem_info_vram_total`` reports bytes, so the value is always divided
    by 1 MiB (no bytes-versus-MiB heuristic).
    """
    if not drm_root.exists():
        return 0
    best = 0
    for card in sorted(drm_root.glob("card[0-9]*")):
        dev = card / "device"
        try:
            vendor = (dev / "vendor").read_text().strip().lower()
        except Exception:
            continue
        if vendor not in vendor_ids:
            continue
        for name in ("mem_info_vram_total", "mem_info_vis_vram_total"):
            try:
                raw = int((dev / name).read_text().strip())
            except Exception:
                continue
            mb = raw // (1024 * 1024)
            if mb > best:
                best = mb
    return best


def _detect_npu() -> dict:
    # Rockchip RKNPU exposes /sys/kernel/debug/rknpu or a devfreq node.
    for p in ("/sys/kernel/debug/rknpu", "/sys/class/devfreq/fdab0000.npu"):
        if os.path.exists(p):
            return {"type": "rknpu"}
    return {"type": "none"}


def _total_ram_mb() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 * 1024))
    except (ValueError, OSError, AttributeError):
        return 0


def local_probe() -> dict:
    """Minimal, dependency-free hardware sniff.

    Returns the same ``device_info`` shape taOS produces (host section only,
    no cluster), so ``recommend()`` has one input vocabulary. Standalone never
    needs taOS to run.
    """
    import platform
    return {"host": {
        "cpu": {"arch": platform.machine(), "cores": os.cpu_count() or 1},
        "ram_mb": _total_ram_mb(),
        "npu": _detect_npu(),
        "gpu": _detect_gpu(),
    }}


def tier_of(device_info: dict) -> str:
    """Classify a device_info dict into a coarse tier string."""
    host = device_info.get("host", {})
    gpu = host.get("gpu", {})
    npu = host.get("npu", {})
    vram = gpu.get("vram_mb", 0) or 0
    if gpu.get("type") not in (None, "none") and vram >= 11000:
        return "gpu-12gb"
    if gpu.get("type") not in (None, "none") and vram >= 7000:
        return "gpu-8gb"
    if gpu.get("type") not in (None, "none") and vram >= 3500:
        return "gpu-4gb"
    if npu.get("type") not in (None, "none"):
        return "pi-npu"
    return "cpu"


# Tier capability order: a recipe whose tier needs MORE than the device has
# must never outrank one that fits. Lower index = lighter requirement.
_TIER_RANK = {"pi-npu": 0, "cpu": 0, "gpu-4gb": 1, "gpu-8gb": 2,
              "gpu-12gb": 3, "unconstrained": 4}


def _fits(recipe_tier: str, device_tier: str) -> bool:
    """True if a recipe built for recipe_tier can run on device_tier."""
    # CPU/pi devices cannot run gpu-tier recipes; gpu devices can run lighter.
    dev = _TIER_RANK.get(device_tier, 0)
    req = _TIER_RANK.get(recipe_tier, 0)
    if device_tier in ("cpu", "pi-npu"):
        return recipe_tier in ("cpu", "pi-npu")
    return req <= dev


def _score_for(recipe: Recipe) -> float:
    """A single comparable quality number for ranking (lenient judge, else 0)."""
    scores = recipe.metadata.get("scores", {})
    return scores.get("gemma4:e2b", 0.0)


def recommend(device_info: dict | None = None) -> list[Recipe]:
    """Rank the built-in registry best-first for the given (or probed) device.

    Recipes that do not fit the device tier are sorted last; among fitting
    recipes, higher benchmarked quality ranks first. Returns Recipe objects.
    """
    if device_info is None:
        device_info = local_probe()
    device_tier = tier_of(device_info)

    def key(r: Recipe):
        fits = _fits(r.metadata.get("tier", "cpu"), device_tier)
        # fits first (True sorts before False via not-fits=0), then quality desc
        return (0 if fits else 1, -_score_for(r))

    return sorted(list_recipes(), key=key)


from . import config as _config
from . import agents as _agents

# Which librarian tasks count as "LLM extraction" for the lite path.
_EXTRACTION_TASKS = ("fact_extraction", "preference_extraction",
                     "intake_classification", "catalog_enrichment")


def _librarian_for(recipe: Recipe) -> dict:
    """Build the agent librarian block this recipe implies (write-through)."""
    base = _agents._default_librarian()
    base["fanout"]["default"] = recipe.librarian.get("fanout", "low")
    base["fanout"]["auto_scale"] = recipe.librarian.get("worker_aware", True)
    if not recipe.ingest.get("extraction", True):
        base["enabled"] = False
        for t in _EXTRACTION_TASKS:
            if t in base["tasks"]:
                base["tasks"][t] = False
    return base


def apply_recipe(agent: str, recipe_id: str, data_dir=None) -> Recipe:
    """Apply a recipe to an agent: write its knobs through to the stores.

    Writes applied_recipe_id + the flattened retrieval_config + the implied
    librarian block to the agent record. Raises ValueError on an unknown id.
    """
    recipe = get_recipe(recipe_id)
    if recipe is None:
        raise ValueError(f"unknown recipe id: {recipe_id!r}")
    _agents.set_agent_recipe_config(
        agent, recipe_id=recipe_id,
        retrieval_config=dict(recipe.retrieval),
        librarian=_librarian_for(recipe), data_dir=data_dir)
    # The generator is no longer copied into config here. The active generator
    # profile (default "balanced") mirrors the recipe generators per tier and is
    # read live by generator_profiles.resolve_generator, so auto-seeding would
    # masquerade as a user pin and shadow a profile selection.
    return recipe


# One hardware probe per process for reads: an agent without a stored recipe
# would otherwise start nvidia-smi on every search. Keyed on the probe function
# so a replaced probe is never answered from the cache.
_probe_cache: dict = {}


def _cached_probe() -> dict:
    if local_probe not in _probe_cache:
        _probe_cache.clear()
        _probe_cache[local_probe] = local_probe()
    return _probe_cache[local_probe]


def resolve_recipe_in_memory(agent: str, data_dir=None) -> tuple[Recipe, dict | None]:
    """Resolve the active recipe without storing anything.

    Same order as :func:`resolve_recipe`: per-agent, then the global default,
    then ``recommend()[0]``. The agent need not be registered. Returns
    ``(recipe, librarian)`` where ``librarian`` is the block applying the
    recipe would have stored, or None when the agent already has a recipe
    applied (its stored record is then the source of truth).
    """
    try:
        rid = _agents.get_applied_recipe(agent, data_dir=data_dir)
        stored = _agents.get_agent_retrieval_config(agent, data_dir=data_dir) if rid else {}
    except _agents.AgentNotFoundError:
        rid, stored = None, {}
    if rid and get_recipe(rid):
        # Merge stored (possibly manually-edited) retrieval_config over the recipe.
        recipe = get_recipe(rid)
        if stored:
            merged = Recipe.from_dict(recipe.to_dict())
            merged.retrieval.update(stored)
            return merged, None
        return recipe, None
    gid = _config.get_default_recipe(data_dir=data_dir)
    recipe = get_recipe(gid) if gid else None
    if recipe is None:
        recipe = recommend(_cached_probe())[0]
    return recipe, _librarian_for(recipe)


def resolve_recipe(agent: str, data_dir=None) -> Recipe:
    """Resolve the active recipe: per-agent -> global default -> recommend()[0].

    On a fresh agent with nothing configured, lazily materialise the choice
    via apply_recipe so it is stored and visible (write-through). Write paths
    use this; read paths (search) use :func:`resolve_recipe_in_memory`.
    """
    recipe, librarian = resolve_recipe_in_memory(agent, data_dir=data_dir)
    if librarian is None:
        return recipe
    return apply_recipe(agent, recipe.id, data_dir=data_dir)


import threading

# HuggingFace repo for the bge reranker v2-m3 ONNX export.
_RERANKER_REPO = "BAAI/bge-reranker-v2-m3"
_RERANKER_DOWNLOADS: dict[str, str] = {}  # onnx_path -> "downloading"|"ready"|"error"


def _reranker_present(onnx_path: str) -> bool:
    from .api import _is_lfs_pointer
    for c in (Path(onnx_path) / "model.onnx", Path(onnx_path) / "onnx" / "model.onnx"):
        if c.exists() and not _is_lfs_pointer(c):
            return True
    return False


def _fetch_reranker_onnx(dest: str, on_progress) -> str | None:
    """RAISES: BAAI/bge-reranker-v2-m3 publishes no ONNX file.

    The repo has only config/tokenizer/safetensors. Downloading with
    allow_patterns *.onnx yields no model.onnx, so this function now fails
    loudly instead of silently producing an incomplete directory.

    To obtain the ONNX model, run the export script:
      bash scripts/export_reranker_onnx.sh <dest>

    The script creates a throwaway venv, installs CPU torch + optimum-onnx,
    and exports the model via optimum-cli (revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e).
    Output is ~2.2 GB fp32.
    """
    raise RuntimeError(
        f"Reranker ONNX not found at {dest}. "
        f"BAAI/bge-reranker-v2-m3 publishes no ONNX file (only config/tokenizer/safetensors). "
        f"Export it with: bash scripts/export_reranker_onnx.sh {dest}"
    )


def ensure_reranker_model(onnx_path: str | None = None,
                          on_progress=None, block: bool = False,
                          data_dir=None) -> str:
    """Ensure the bge-v2-m3 ONNX is present; download with visible progress.

    Returns "ready" if present, "downloading" if a background fetch is in
    flight (block=False), or "error". Never blocks a caller unless block=True.
    Progress events are dicts {phase, pct, ...} passed to on_progress.

    When ``onnx_path`` is not given it is resolved once via
    :func:`generator_profiles.resolve_reranker_path`, so setup and the loader
    share one reranker path under the served data dir.

    NOTE: BAAI/bge-reranker-v2-m3 publishes no ONNX file. The internal
    _fetch_reranker_onnx now raises RuntimeError with the export command.
    This function only marks "ready" if _reranker_present(onnx_path) is True
    after the fetch attempt; otherwise it marks "error" and emits an error
    progress event naming the missing path and the export command.
    """
    on_progress = on_progress or (lambda e: None)
    from . import generator_profiles as _gp
    onnx_path = onnx_path or _gp.resolve_reranker_path(data_dir=data_dir)
    if _reranker_present(onnx_path):
        return "ready"
    if _RERANKER_DOWNLOADS.get(onnx_path) == "downloading":
        return "downloading"

    # Mark "downloading" on the main thread BEFORE starting the worker, so a
    # concurrent caller observes the in-flight status and does not spawn a
    # duplicate download (closes the TOCTOU window between start() and _run()).
    _RERANKER_DOWNLOADS[onnx_path] = "downloading"

    def _run():
        try:
            _fetch_reranker_onnx(onnx_path, on_progress)
            if _reranker_present(onnx_path):
                _RERANKER_DOWNLOADS[onnx_path] = "ready"
            else:
                _RERANKER_DOWNLOADS[onnx_path] = "error"
                on_progress({"phase": "error", "error": f"Reranker ONNX not found at {onnx_path}. Export it with: bash scripts/export_reranker_onnx.sh {onnx_path}"})
        except Exception as exc:  # noqa: BLE001
            _RERANKER_DOWNLOADS[onnx_path] = "error"
            on_progress({"phase": "error", "error": str(exc)})

    if block:
        _run()
        return _RERANKER_DOWNLOADS.get(onnx_path, "error")
    threading.Thread(target=_run, daemon=True).start()
    return "downloading"
