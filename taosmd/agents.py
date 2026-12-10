"""Agent registry: formal naming and isolation for multi-agent installs.

Per-agent indexes live at ``data/agent-memory/{name}/index.sqlite`` and
have always existed; agents could just call ``search(agent="x")`` and
the index would appear lazily on first write. That worked for solo
installs but left two real problems:

1. Two agents in the same framework could pick the same name and start
   sharing memory without anyone noticing until a wrong fact surfaced.
2. The agent install message couldn't say "I registered as X" with
   certainty, there was no registration to point at.

The registry is a single ``agents.json`` envelope in the canonical data
dir (``TAOSMD_DATA_DIR``, then ``~/.taosmd``) that lists every agent on
this taosmd install. Lazy creation on first write still works
(back-compat): search/ingest auto-register an agent if it isn't in the
registry yet, with ``display_name == name``. Explicit registration just
gives the install agent a clean success/fail signal and lets the CLI
list/remove agents.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import json
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")


class AgentExistsError(ValueError):
    """Raised when registering a name that already exists without clobber=True."""


class AgentNotFoundError(KeyError):
    """Raised when an operation references an agent that isn't registered."""


class InvalidAgentNameError(ValueError):
    """Raised when a name fails the ``NAME_RE`` check."""


# Librarian config: controls the LLM enrichment passes for an agent.
# All tasks default ON for new agents on capable installs; the on/off
# switches let users disable enrichment per-agent on resource-constrained
# hardware or when they don't need it for a particular agent.
LIBRARIAN_TASKS = (
    "fact_extraction",
    "preference_extraction",
    "intake_classification",
    "crystallise",
    "reflect",
    "catalog_enrichment",
    "query_expansion",
    "verification",
)

# Fan-out levels map to the integer K passed to each retrieval layer.
# off  -- single-result pass (K=1); essentially disables fan-out.
# low  -- conservative multi-doc (K=3); safe on Pi NPU with 8K context.
# med  -- moderate fan-out (K=10); suits GPU workers or large-context models.
# high -- extended reasoning (K=20); use only when context window allows.
FANOUT_LEVELS: dict[str, int] = {"off": 1, "low": 3, "med": 10, "high": 20}

_FANOUT_ORDER = ["off", "low", "med", "high"]


def _default_fanout() -> dict:
    return {
        # Opt-in level: low keeps latency safe on Pi-class hardware by default.
        "default": "low",
        # When True, auto-bumps one tier on workers with GPU + TurboQuant + ≥12GB VRAM.
        "auto_scale": True,
    }


def _default_librarian() -> dict:
    # The memory/Librarian model used to live here as a per-agent "model"
    # key; it is now a system-wide setting (see taosmd.config). Records that
    # still carry a legacy "model" key get it stripped on read (see
    # _strip_legacy_model), so it disappears on the next write.
    return {
        "enabled": True,
        "tasks": {t: True for t in LIBRARIAN_TASKS},
        "fanout": _default_fanout(),
    }


def _strip_legacy_model(lib: dict) -> dict:
    """Drop the deprecated per-agent ``model`` key from a librarian dict.

    Old records persisted ``librarian.model``; the model is now global, so
    we ignore the stored value on read. Mutates and returns the dict.
    """
    lib.pop("model", None)
    return lib


def _ensure_fanout(lib: dict) -> dict:
    """Back-fill the fanout block on records that predate it."""
    if "fanout" not in lib:
        lib["fanout"] = _default_fanout()
    else:
        # Ensure both sub-keys are present (partial legacy records).
        fo = lib["fanout"]
        if "default" not in fo:
            fo["default"] = "low"
        if "auto_scale" not in fo:
            fo["auto_scale"] = True
    return lib


@dataclass
class AgentRecord:
    name: str
    display_name: str
    created_at: int
    last_ingest_at: int = 0
    total_chunks: int = 0
    librarian: dict | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "created_at": self.created_at,
            "last_ingest_at": self.last_ingest_at,
            "total_chunks": self.total_chunks,
            "librarian": self.librarian or _default_librarian(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AgentRecord":
        raw_lib = data.get("librarian") or _default_librarian()
        return cls(
            name=data["name"],
            display_name=data.get("display_name", data["name"]),
            created_at=int(data.get("created_at", 0)),
            last_ingest_at=int(data.get("last_ingest_at", 0)),
            total_chunks=int(data.get("total_chunks", 0)),
            librarian=_strip_legacy_model(_ensure_fanout(raw_lib)),
        )


# Once-per-process guard for the legacy ./data/agents.json warning. Module
# level (not per instance) because _registry() constructs a fresh
# AgentRegistry per call; a per-instance flag would re-warn on every call.
# Being process-scoped it re-fires on every boot for as long as the
# stranded legacy file exists, which is the intent: durable nagging, no
# auto-migration.
_legacy_registry_warned = False
# Once-per-process guards for non-default data_dir registry upgrade/mismatch.
_upgrade_copied: set[str] = set()
_upgrade_warned: set = set()


def fanout_for_librarian(lib: dict, worker_capabilities: dict | None = None) -> int:
    """Resolve the fan-out K from a librarian block (stored or in memory).

    The rule :meth:`AgentRegistry.effective_fanout` applies to a stored
    record, usable on a block that was never stored (read paths resolve a
    recipe's librarian block this way without writing it).
    """
    fo = lib.get("fanout") or _default_fanout()
    level = fo.get("default", "low")
    if level not in FANOUT_LEVELS:
        level = "low"

    if fo.get("auto_scale", True) and worker_capabilities is not None:
        caps = worker_capabilities
        has_capable_gpu = (
            caps.get("gpu_vram_gb", 0) >= 12
            and caps.get("turboquant", False)
        )
        if has_capable_gpu:
            current_idx = _FANOUT_ORDER.index(level)
            # Bump one tier; clamp at the top.
            bumped_idx = min(current_idx + 1, len(_FANOUT_ORDER) - 1)
            level = _FANOUT_ORDER[bumped_idx]

    return FANOUT_LEVELS[level]


class AgentRegistry:
    """File-backed registry of agents on this taosmd install.

    Storage is a single JSON envelope rather than SQLite. Agent records
    are tiny, writes are rare, and a flat file makes the registry easy
    to back up alongside the rest of the canonical data dir.
    """

    def __init__(self, data_dir: Path | str | None = None):
        # None resolves through the canonical resolver (TAOSMD_DATA_DIR,
        # then ~/.taosmd) via taosmd.config._resolve_data_dir, so the
        # registry lives in the SAME data dir as every other store. The
        # historical default was the CWD-relative "data", which split the
        # registry away from the service layer's stores. Explicit data_dir
        # arguments (tests, non-default installs) are honored verbatim.
        self._default_resolved = data_dir is None
        if data_dir is None:
            from . import config as _config  # noqa: PLC0415

            data_dir = _config._resolve_data_dir(None)
        self.data_dir = Path(data_dir)
        self.registry_path = self.data_dir / "agents.json"
        self._maybe_upgrade_registry()
        self._warn_if_legacy_registry()

    # ----- internal -----------------------------------------------------

    def _warn_if_legacy_registry(self) -> None:
        """Warn (once per process) when a pre-fix CWD-relative ./data/agents.json exists.

        Earlier releases wrote the registry to $CWD/data/agents.json. We
        never auto-move data; we tell the user where the stray file is and
        where it should live. Runs at construction regardless of whether the
        canonical registry file exists (the stranded legacy config matters
        either way), but only for default-resolved registries; explicit
        data_dir callers opted out of canonical resolution.
        """
        global _legacy_registry_warned
        if _legacy_registry_warned or not self._default_resolved:
            return
        legacy = Path("data") / "agents.json"
        try:
            if legacy.exists() and legacy.resolve() != self.registry_path.resolve():
                _legacy_registry_warned = True
                logger.warning(
                    "taosmd: found a legacy agent registry at %s but the active "
                    "registry is %s. Agents registered in the legacy file are "
                    "invisible here; move it to %s manually to migrate (it is "
                    "never moved automatically).",
                    legacy.resolve(), self.registry_path, self.registry_path,
                )
        except OSError:
            pass

    def _default_registry_path(self) -> Path:
        # 0.4 default location; literal per #771 upgrade contract.
        return Path.home() / ".taosmd" / "agents.json"

    def _maybe_upgrade_registry(self) -> None:
        """Copy a stranded default-dir registry into a fresh served data_dir.

        After PR #771, registries are per data_dir. When a non-default served
        data_dir has no agents.json but the canonical default-dir registry
        exists and resolves to a different file, copy it once (never move) so
        settings (gates, fanout, stats, librarian config) survive the upgrade.
        If both exist, prefer the served file and warn once per process. Never
        merge records silently.
        """
        global _upgrade_copied, _upgrade_warned
        try:
            default_path = self._default_registry_path()
        except OSError:
            return
        try:
            same_path = default_path.resolve() == self.registry_path.resolve()
        except OSError:
            same_path = str(default_path) == str(self.registry_path)
        if same_path or not default_path.exists():
            return

        # Key the once-per-process guards on the resolved path, so a trailing
        # slash or a symlink spelling of the same dir counts as one registry.
        try:
            served_key = str(self.registry_path.resolve())
        except OSError:
            served_key = str(self.registry_path)
        if self.registry_path.exists():
            # Both registries exist. Warn once per process only when they
            # differ and the served one was not produced by this upgrade copy.
            if not self._copied_from_default(default_path) and served_key not in _upgrade_warned:
                try:
                    default_bytes = default_path.read_bytes()
                    served_bytes = self.registry_path.read_bytes()
                except OSError:
                    default_bytes = b""
                    served_bytes = b""
                if default_bytes != served_bytes:
                    _upgrade_warned.add(served_key)
                    logger.warning(
                        "taosmd: agent registries exist at both %s (active, served data_dir) "
                        "and %s (default). Using the served registry; the default file was "
                        "left in place and records were not merged.",
                        self.registry_path, default_path,
                    )
            return

        if served_key in _upgrade_copied:
            return
        try:
            default_data = json.loads(default_path.read_text())
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            default_data = None
        else:
            if not isinstance(default_data, dict):
                # Valid JSON but not a registry: copying it would leave a
                # served file the registry cannot read. Leave things alone.
                if ("not-object", served_key) not in _upgrade_warned:
                    _upgrade_warned.add(("not-object", served_key))
                    logger.warning(
                        "taosmd: default agent registry %s is not a JSON object; "
                        "not copying it to %s.",
                        default_path, self.registry_path,
                    )
                return
        tmp = self.registry_path.with_suffix(".json.tmp")
        try:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            if default_data is None:
                shutil.copy2(default_path, tmp)
                tmp.replace(self.registry_path)
            else:
                default_data["migrated_from"] = str(default_path)
                self._write(default_data)
        except OSError as exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            logger.warning(
                "taosmd: failed to copy default agent registry %s to %s: %s",
                default_path, self.registry_path, exc,
            )
            return
        _upgrade_copied.add(served_key)
        logger.info(
            "taosmd: copied agent registry from default %s to served %s; "
            "the default file was left in place.",
            default_path, self.registry_path,
        )

    def _copied_from_default(self, default_path: Path) -> bool:
        if not self.registry_path.exists():
            return False
        try:
            data = json.loads(self.registry_path.read_text())
        except (json.JSONDecodeError, OSError):
            return False
        return isinstance(data, dict) and data.get("migrated_from") == str(default_path)

    def _read(self) -> dict:
        if not self.registry_path.exists():
            return {"agents": []}
        try:
            return json.loads(self.registry_path.read_text())
        except (json.JSONDecodeError, OSError):
            return {"agents": []}

    def _write(self, data: dict) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: tmp + rename so a crash mid-write can't leave a
        # truncated registry on disk.
        tmp = self.registry_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.registry_path)

    def _agent_dir(self, name: str) -> Path:
        return self.data_dir / "agent-memory" / name

    def _archived_agents_dir(self) -> Path:
        return self.data_dir / "archived-agents"

    def _archived_agent_dir(self, name: str) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        return self._archived_agents_dir() / f"{name}-{ts}"

    @staticmethod
    def _archived_dir_pattern(name: str) -> re.Pattern[str]:
        # Anchored matcher shared by wipe and drop-data: matches only archived
        # dirs for this exact agent name (<name>-YYYYMMDD-HHMMSS).
        return re.compile(rf"^{re.escape(name)}-\d{{8}}-\d{{6}}$")

    @staticmethod
    def _validate_name(name: str) -> None:
        if not name or "/" in name or "\\" in name or ".." in name:
            raise InvalidAgentNameError(
                "agent name must not be empty or contain path separators or traversal patterns"
            )
        if not NAME_RE.match(name):
            raise InvalidAgentNameError(
                f"agent name must match {NAME_RE.pattern!r} "
                "(lowercase, starts with a letter, alnum + - + _ only, max 63 chars)"
            )

    # ----- public API ---------------------------------------------------

    def register_agent(
        self,
        name: str,
        *,
        display_name: str = "",
        clobber: bool = False,
    ) -> dict:
        """Create the agent record + index directory.

        Returns the public agent record. Raises :class:`AgentExistsError`
        if the name is already taken and ``clobber`` is False.
        """
        self._validate_name(name)
        data = self._read()
        existing_idx = next(
            (i for i, a in enumerate(data["agents"]) if a["name"] == name),
            None,
        )
        if existing_idx is not None and not clobber:
            raise AgentExistsError(f"agent {name!r} is already registered")

        record = AgentRecord(
            name=name,
            display_name=display_name or name,
            created_at=int(time.time()),
            librarian=_default_librarian(),
        )
        if existing_idx is not None:
            data["agents"][existing_idx] = record.to_dict()
        else:
            data["agents"].append(record.to_dict())
        self._write(data)

        # Eagerly create the per-agent dir so back-end stores can write
        # without surprising the install agent with a directory error.
        self._agent_dir(name).mkdir(parents=True, exist_ok=True)

        return record.to_dict()

    def ensure_agent(self, name: str, *, display_name: str = "") -> dict:
        """Auto-register on first use (back-compat with lazy index creation).

        Returns the existing record if already registered, otherwise
        creates a new one. Used by ``search()`` / ``ingest()`` so callers
        that never run ``register_agent()`` still work.
        """
        try:
            return self.get_agent(name)
        except AgentNotFoundError:
            return self.register_agent(name, display_name=display_name)

    def list_agents(self) -> list[dict]:
        return list(self._read()["agents"])

    def agent_exists(self, name: str) -> bool:
        return any(a["name"] == name for a in self._read()["agents"])

    def get_agent(self, name: str) -> dict:
        for a in self._read()["agents"]:
            if a["name"] == name:
                return a
        raise AgentNotFoundError(f"agent {name!r} is not registered")

    def delete_agent(self, name: str, *, drop_data: bool = False, wipe: bool = False) -> None:
        # Validate name before any filesystem call (e.g. /tmp/victim must never
        # reach the filesystem).
        self._validate_name(name)

        agent_dir = self._agent_dir(name)
        archived_dir = self._archived_agent_dir(name)

        data = self._read()
        exists = any(a["name"] == name for a in data["agents"])
        if not exists:
            raise AgentNotFoundError(f"agent {name!r} is not registered")

        archived_root = self._archived_agents_dir()
        pat = self._archived_dir_pattern(name)

        if drop_data:
            # Explicit real delete (no archiving). Unregistered names already
            # raised above.
            if agent_dir.exists():
                for p in sorted(agent_dir.rglob("*")):
                    logger.info("delete_agent drop_data removing %s", p)
                logger.info("delete_agent drop_data removing %s", agent_dir)
                shutil.rmtree(agent_dir)
            # Remove matching archived dirs for this exact agent name.
            if archived_root.exists():
                for p in sorted(archived_root.iterdir()):
                    if p.is_dir() and pat.fullmatch(p.name):
                        for child in sorted(p.rglob("*")):
                            logger.info("delete_agent drop_data removing %s", child)
                        logger.info("delete_agent drop_data removing %s", p)
                        shutil.rmtree(p)
            # Remove registry entry after filesystem work.
            data = self._read()
            data["agents"] = [a for a in data["agents"] if a["name"] != name]
            self._write(data)
            return

        if wipe:
            # Explicit wipe: move live dir to archive first (so move happens
            # before registry removal), then wipe archived dirs for this exact
            # agent name. A failed move leaves the agent registered.
            if agent_dir.exists():
                archived_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(agent_dir), str(archived_dir))
            if archived_root.exists():
                for p in sorted(archived_root.iterdir()):
                    if p.is_dir() and pat.fullmatch(p.name):
                        for child in sorted(p.rglob("*")):
                            logger.info("delete_agent wipe removing %s", child)
                        logger.info("delete_agent wipe removing %s", p)
                        shutil.rmtree(p)
            # Remove registry entry only AFTER successful move/delete work.
            data = self._read()
            data["agents"] = [a for a in data["agents"] if a["name"] != name]
            self._write(data)
            return

        # Default: archive (safe, reversible). Move first; only remove registry
        # entry after a successful move. A failed move leaves the original
        # entry unchanged so a retry works.
        if agent_dir.exists():
            archived_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(agent_dir), str(archived_dir))
        # Move succeeded (or nothing to move): now remove registry entry.
        data = self._read()
        before = len(data["agents"])
        data["agents"] = [a for a in data["agents"] if a["name"] != name]
        if len(data["agents"]) == before:
            raise AgentNotFoundError(f"agent {name!r} is not registered")
        self._write(data)

    def update_stats(
        self,
        name: str,
        *,
        last_ingest_at: int | None = None,
        total_chunks: int | None = None,
    ) -> dict:
        """Patch the per-agent stats. Returns the updated record."""
        data = self._read()
        for a in data["agents"]:
            if a["name"] == name:
                if last_ingest_at is not None:
                    a["last_ingest_at"] = int(last_ingest_at)
                if total_chunks is not None:
                    a["total_chunks"] = int(total_chunks)
                self._write(data)
                return dict(a)
        raise AgentNotFoundError(f"agent {name!r} is not registered")

    # ----- recipe config -----------------------------------------------

    def get_applied_recipe(self, name: str) -> str | None:
        """Return the id of the recipe last applied to this agent, or None."""
        rid = self.get_agent(name).get("applied_recipe_id")
        return rid if isinstance(rid, str) and rid else None

    def get_agent_retrieval_config(self, name: str) -> dict:
        """Return the flattened retrieval knobs stored on the agent record."""
        return dict(self.get_agent(name).get("retrieval_config") or {})

    def set_agent_recipe_config(
        self,
        name: str,
        *,
        recipe_id: str,
        retrieval_config: dict,
        librarian: dict | None = None,
    ) -> dict:
        """Write-through the applied recipe id + its flattened retrieval knobs.

        Mirrors :meth:`update_stats`: mutate the record in the loaded envelope
        and re-save via the registry's atomic ``_write``. Optionally replaces
        the librarian block (used by the lite path). Returns the record.
        """
        data = self._read()
        for a in data["agents"]:
            if a["name"] == name:
                a["applied_recipe_id"] = recipe_id
                a["retrieval_config"] = dict(retrieval_config)
                if librarian is not None:
                    a["librarian"] = librarian
                self._write(data)
                return dict(a)
        raise AgentNotFoundError(f"agent {name!r} is not registered")

    def get_agent_generator_profile(self, name: str) -> str | None:
        """Return the per-agent generator-profile id, or None if unset."""
        rec = self.get_agent(name)
        pid = rec.get("generator_profile_id")
        return pid if isinstance(pid, str) and pid.strip() else None

    def set_agent_generator_profile(self, name: str, profile_id: str | None) -> dict:
        """Set or clear the per-agent generator-profile id (None/'' clears)."""
        data = self._read()
        for a in data["agents"]:
            if a["name"] == name:
                if profile_id and profile_id.strip():
                    a["generator_profile_id"] = profile_id.strip()
                else:
                    a.pop("generator_profile_id", None)
                self._write(data)
                return dict(a)
        raise AgentNotFoundError(f"agent {name!r} is not registered")

    # ----- librarian config --------------------------------------------

    def get_librarian(self, name: str) -> dict:
        """Return the librarian config for an agent.

        Older records may have been saved before the librarian field
        existed; those get the default config back so callers don't
        need a back-compat branch. Records saved before the fanout block
        was added get it auto-populated.
        """
        agent = self.get_agent(name)
        lib = agent.get("librarian") or _default_librarian()
        return _strip_legacy_model(_ensure_fanout(lib))

    def set_librarian(
        self,
        name: str,
        *,
        enabled: bool | None = None,
        model: str | None = None,
        tasks: dict[str, bool] | None = None,
        clear_model: bool = False,
        fanout: str | None = None,
        fanout_auto_scale: bool | None = None,
    ) -> dict:
        """Patch an agent's librarian config. Returns the updated config.

        - ``enabled``: master on/off switch. When False, every LLM
          enrichment task is skipped regardless of per-task settings.
        - ``model`` / ``clear_model``: **deprecated**. The memory model is
          now a system-wide setting; passing either redirects to
          :func:`taosmd.set_memory_model` and emits a ``DeprecationWarning``.
          Nothing is stored on the agent.
        - ``tasks``: dict of per-task switches. Keys must come from
          :data:`LIBRARIAN_TASKS`. Unknown keys raise ValueError.
        - ``fanout``: fan-out level, one of ``off | low | med | high``.
          Controls the per-layer top-K used during retrieval.
        - ``fanout_auto_scale``: when True the resolver bumps the fanout
          level one tier up on workers with GPU + TurboQuant + ≥12 GB VRAM.
        """
        if tasks is not None:
            unknown = set(tasks) - set(LIBRARIAN_TASKS)
            if unknown:
                raise ValueError(
                    f"unknown librarian task(s): {sorted(unknown)}. "
                    f"Valid tasks: {LIBRARIAN_TASKS}"
                )

        # Deprecated per-agent model shim: redirect to the global setting.
        # The model is no longer stored on the agent record.
        if clear_model or model is not None:
            import warnings  # noqa: PLC0415
            from . import config as _config  # noqa: PLC0415

            warnings.warn(
                "per-agent librarian model is deprecated; the memory model "
                "is now global; use taosmd.set_memory_model()",
                DeprecationWarning,
                stacklevel=2,
            )
            _config.set_memory_model(model or "", clear=clear_model)

        if fanout is not None and fanout not in FANOUT_LEVELS:
            raise ValueError(
                f"unknown fanout level {fanout!r}. "
                f"Valid levels: {list(FANOUT_LEVELS)}"
            )

        data = self._read()
        for a in data["agents"]:
            if a["name"] == name:
                lib = a.get("librarian") or _default_librarian()
                lib = _strip_legacy_model(_ensure_fanout(lib))
                if enabled is not None:
                    lib["enabled"] = bool(enabled)
                if tasks is not None:
                    # Preserve unset tasks; only patch the keys provided.
                    lib_tasks = lib.get("tasks") or {t: True for t in LIBRARIAN_TASKS}
                    lib_tasks.update({k: bool(v) for k, v in tasks.items()})
                    lib["tasks"] = lib_tasks
                if fanout is not None:
                    lib["fanout"]["default"] = fanout
                    # Tells an explicit "low" from the untouched default.
                    lib["fanout"]["explicit"] = True
                if fanout_auto_scale is not None:
                    lib["fanout"]["auto_scale"] = bool(fanout_auto_scale)
                a["librarian"] = lib
                self._write(data)
                return lib
        raise AgentNotFoundError(f"agent {name!r} is not registered")

    def is_task_enabled(self, name: str, task: str) -> bool:
        """Convenience check used by enrichment call paths.

        Returns True when both the master enabled flag and the per-task
        flag are on. Unknown agents and unknown tasks return False (a
        wrong name shouldn't accidentally enable everything).
        """
        if task not in LIBRARIAN_TASKS:
            return False
        try:
            lib = self.get_librarian(name)
        except AgentNotFoundError:
            return False
        if not lib.get("enabled", True):
            return False
        return bool(lib.get("tasks", {}).get(task, True))

    def effective_fanout(
        self,
        name: str,
        worker_capabilities: dict | None = None,
    ) -> int:
        """Resolve the retrieval fan-out K for an agent.

        Reads ``librarian.fanout.default`` and returns its integer K.
        If ``librarian.fanout.auto_scale`` is True **and** the supplied
        *worker_capabilities* dict signals a capable GPU worker
        (``gpu_vram_gb >= 12`` **and** ``turboquant == True``), the tier
        is bumped up by one step (low→med, med→high). The ceiling is
        ``high``; calling with a ``high`` baseline + GPU worker stays at
        ``high``.

        Args:
            name: Registered agent name.
            worker_capabilities: Optional dict with keys:
                - ``gpu_vram_gb`` (float/int): VRAM in GB (default 0)
                - ``turboquant`` (bool): whether TurboQuant is active (default False)

        Returns:
            Integer K (1, 3, 10, or 20).
        """
        try:
            lib = self.get_librarian(name)
        except AgentNotFoundError:
            return FANOUT_LEVELS["low"]
        return fanout_for_librarian(lib, worker_capabilities)



def run_if_enabled(agent_name: str, task: str, fn, *args, fallback=None,
                   data_dir: Path | str | None = None, **kw):
    """Invoke fn only when the task is enabled for this agent; else return fallback.

    Designed to be the single gate point in orchestrators (catalog_pipeline,
    retrieval). Extractors stay pure; they do not check agent config.

    Usage:
        result = run_if_enabled(agent, fact_extraction, extract_facts, text,
                                 fallback=[])

    Args:
        agent_name: Registered agent name.
        task: One of LIBRARIAN_TASKS.
        fn: Callable to invoke when enabled.
        *args: Positional args for fn.
        fallback: Value to return when task is disabled. Defaults to None.
        data_dir: Optional data dir resolving the agent registry. Defaults to
            the canonical dir (TAOSMD_DATA_DIR, then ~/.taosmd).
        **kw: Keyword args for fn.

    Returns:
        fn(*args, **kw) when enabled, else fallback.
    """
    if not is_task_enabled(agent_name, task, data_dir=data_dir):
        logger.debug(
            "run_if_enabled: task=%r agent=%r disabled", task, agent_name
        )
        return fallback
    return fn(*args, **kw)

# ---------------------------------------------------------------------------
# Module-level convenience wrappers around a registry rooted at the canonical
# data dir (TAOSMD_DATA_DIR, then ~/.taosmd — see taosmd.config._resolve_data_dir),
# matching the rest of taosmd. Pass a different ``data_dir`` to AgentRegistry
# directly for tests or non-default installs.
# ---------------------------------------------------------------------------


def _registry(data_dir: Path | str | None = None) -> AgentRegistry:
    # Constructed per call rather than cached: construction is two Path
    # objects (no I/O), and a process-wide singleton would pin the FIRST
    # resolution of TAOSMD_DATA_DIR forever, breaking anything (tests,
    # embedding hosts) that legitimately changes the env between calls.
    return AgentRegistry(data_dir)


def register_agent(name: str, *, display_name: str = "", clobber: bool = False,
                   data_dir: Path | str | None = None) -> dict:
    return _registry(data_dir).register_agent(name, display_name=display_name, clobber=clobber)


def list_agents(data_dir: Path | str | None = None) -> list[dict]:
    return _registry(data_dir).list_agents()


def agent_exists(name: str, data_dir: Path | str | None = None) -> bool:
    return _registry(data_dir).agent_exists(name)


def get_agent(name: str, data_dir: Path | str | None = None) -> dict:
    return _registry(data_dir).get_agent(name)


def delete_agent(name: str, *, drop_data: bool = False,
                 data_dir: Path | str | None = None) -> None:
    _registry(data_dir).delete_agent(name, drop_data=drop_data)


def ensure_agent(name: str, *, display_name: str = "", data_dir: Path | str | None = None) -> dict:
    return _registry(data_dir).ensure_agent(name, display_name=display_name)


def update_stats(
    name: str,
    *,
    last_ingest_at: int | None = None,
    total_chunks: int | None = None,
    data_dir: Path | str | None = None,
) -> dict:
    return _registry(data_dir).update_stats(name, last_ingest_at=last_ingest_at, total_chunks=total_chunks)


def get_applied_recipe(name: str, data_dir: Path | str | None = None) -> str | None:
    """Return the recipe id last applied to an agent, or None if unset."""
    return _registry(data_dir).get_applied_recipe(name)


def get_agent_retrieval_config(name: str, data_dir: Path | str | None = None) -> dict:
    """Return the flattened retrieval knobs stored on an agent record."""
    return _registry(data_dir).get_agent_retrieval_config(name)


def set_agent_recipe_config(
    name: str,
    *,
    recipe_id: str,
    retrieval_config: dict,
    librarian: dict | None = None,
    data_dir: Path | str | None = None,
) -> dict:
    """Persist an agent's applied recipe id + flattened retrieval knobs.

    Write-through via the registry's atomic store; does not hand-write
    agents.json. Optionally replaces the librarian block (lite path).
    """
    return _registry(data_dir).set_agent_recipe_config(
        name,
        recipe_id=recipe_id,
        retrieval_config=retrieval_config,
        librarian=librarian,
    )


def get_agent_generator_profile(name: str, data_dir=None) -> str | None:
    return _registry(data_dir).get_agent_generator_profile(name)


def set_agent_generator_profile(name: str, profile_id: str | None, data_dir=None) -> dict:
    return _registry(data_dir).set_agent_generator_profile(name, profile_id)


def get_librarian(name: str, data_dir: Path | str | None = None) -> dict:
    return _registry(data_dir).get_librarian(name)


def set_librarian(
    name: str,
    *,
    enabled: bool | None = None,
    model: str | None = None,
    tasks: dict[str, bool] | None = None,
    clear_model: bool = False,
    fanout: str | None = None,
    fanout_auto_scale: bool | None = None,
    data_dir: Path | str | None = None,
) -> dict:
    return _registry(data_dir).set_librarian(
        name,
        enabled=enabled,
        model=model,
        tasks=tasks,
        clear_model=clear_model,
        fanout=fanout,
        fanout_auto_scale=fanout_auto_scale,
    )


def is_task_enabled(
    name: str, task: str,
    data_dir: Path | str | None = None,
) -> bool:
    return _registry(data_dir).is_task_enabled(name, task)


def effective_fanout(
    agent_name: str,
    worker_capabilities: dict | None = None,
    data_dir: Path | str | None = None,
) -> int:
    """Resolve the retrieval fan-out K for an agent given its worker capabilities.

    Returns the integer K. Reads ``librarian.fanout.default``; if
    ``librarian.fanout.auto_scale`` is True AND the worker reports
    GPU + TurboQuant + ≥12 GB VRAM, bumps up one tier (low→med, med→high).

    Args:
        agent_name: Registered agent name.
        worker_capabilities: Optional dict with keys ``gpu_vram_gb`` and
            ``turboquant``. Pass ``None`` (or omit) for Pi-class workers with
            no GPU information.

    Returns:
        Integer K (1, 3, 10, or 20).
    """
    return _registry(data_dir).effective_fanout(agent_name, worker_capabilities)


def has_custom_fanout(name: str, data_dir: Path | str | None = None) -> bool:
    """True when a registered agent's fan-out was set, or differs from the default."""
    try:
        lib = _registry(data_dir).get_librarian(name)
    except AgentNotFoundError:
        return False
    return (lib.get("fanout") or _default_fanout()) != _default_fanout()


__all__ = [
    "AgentRegistry",
    "AgentRecord",
    "AgentExistsError",
    "AgentNotFoundError",
    "InvalidAgentNameError",
    "LIBRARIAN_TASKS",
    "FANOUT_LEVELS",
    "register_agent",
    "list_agents",
    "agent_exists",
    "get_agent",
    "delete_agent",
    "ensure_agent",
    "update_stats",
    "get_applied_recipe",
    "get_agent_retrieval_config",
    "set_agent_recipe_config",
    "get_librarian",
    "set_librarian",
    "is_task_enabled",
    "effective_fanout",
    "fanout_for_librarian",
    "has_custom_fanout",
    "run_if_enabled",
]
