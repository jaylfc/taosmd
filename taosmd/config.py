"""Install-wide taOSmd config: a single JSON file at ``~/.taosmd/config.json``.

Historically the memory/Librarian model was a per-agent setting stored on
each agent record. That made the model awkward to manage on a single-user
install (set it once, get it everywhere) and impossible to use standalone
without first registering an agent. The model is now a system-wide setting
that lives here instead.

The data dir is resolved exactly like :mod:`taosmd.api`: ``TAOSMD_DATA_DIR``
when set, otherwise ``~/.taosmd``. The file is read/written defensively: a
missing or corrupt file is treated as "nothing configured" rather than an
error, so a hand-edited or half-written config never bricks ingest.

Stdlib only: this module must stay dependency-free so it can be imported
from anywhere in the package without pulling in heavier deps.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_DATA_DIR = os.path.expanduser("~/.taosmd")

# Key under which the global memory/Librarian model is stored.
_MEMORY_MODEL_KEY = "memory_model"
# Key under which the optional remote server URL is stored.
_SERVER_URL_KEY = "server_url"
# Key under which the optional remote server bearer token is stored.
_SERVER_TOKEN_KEY = "server_token"
# Key under which the optional admin bearer token is stored. Distinct from the
# data-plane server token (#154): gates the admin surface only, so admin can be
# authorized without locking data/A2A endpoints behind a server token.
_ADMIN_TOKEN_KEY = "admin_token"
# Key under which the global default recipe id is stored.
_DEFAULT_RECIPE_KEY = "default_recipe"
_REGISTRY_URL_KEY = "registry_url"
# Key under which the registry auth token (taOS local/admin token) is stored.
# Used to poll the auth-gated registry revoked feed; the pubkey feed is public.
_REGISTRY_TOKEN_KEY = "registry_token"
# Key under which the taOS Files base URL is stored.
_FILES_URL_KEY = "files_url"
# Who manages this taosmd instance: "standalone" (default) or "taos".
_MANAGED_BY_KEY = "managed_by"
# Override: serve the web dashboard even when managed_by=taos.
_SERVE_DASHBOARD_KEY = "serve_dashboard"
# Key under which the active global generator-profile id is stored.
_GENERATOR_PROFILE_KEY = "generator_profile"
# Section under which model role overrides live.
_MODELS_SECTION_KEY = "models"
# Recognised model roles (keys under the models section).
_MODEL_ROLES: tuple[str, ...] = (
    "crystallize",
    "reflect",
    "query_expansion",
    "enricher",
    "catalog_npu",
    "verify",
    "cross_encoder_path",
    "cross_encoder_provider",
    "embedder_provider",
    "embedder_gpu_mem_mb",
)
# Whether A2A registry auth runs in enforce mode (True) or verify-and-warn mode (False).
_A2A_AUTH_ENFORCE_KEY = "a2a_auth_enforce"
# Maximum age (seconds) of a cached revocation set before refresh failures fail
# closed. Defaults to 6 * refresh_interval inside RegistryVerifier.
_REGISTRY_STALENESS_BOUND_KEY = "registry_staleness_bound"
# Canonical IDs of human principals (controller sessions). These IDs skip the
# registry revocation check and the grants check; a sub/from mismatch on a
# human token is always rejected, even in verify-and-warn mode. They are also
# exempt from the fail-closed refusal that fires when the revocation feed has
# never loaded. The id is not validated as belonging to a human: the controller
# has no human_principal concept. Naming an agent's canonical_id here silently
# disables that agent's revocation. The set resolves from
# ``TAOSMD_HUMAN_PRINCIPAL_IDS`` (comma separated) before the config file.
_HUMAN_PRINCIPAL_IDS_KEY = "human_principal_ids"
# Section under which collections settings live. ``allowed_roots`` is the
# safety line of the collections contract: source paths must resolve inside
# one of these directories. Empty (the default) means collections are off.
_COLLECTIONS_SECTION_KEY = "collections"
_COLLECTIONS_ALLOWED_ROOTS_KEY = "allowed_roots"

# Section under which the LLM endpoint settings live.
# One config key for the LLM endpoint (base URL plus backend: ollama or openai-compatible)
# that every LLM caller reads, so taOS can point all of them at its gateway with one setting.
_LLM_ENDPOINT_SECTION_KEY = "llm_endpoint"
_LLM_ENDPOINT_URL_KEY = "url"
_LLM_ENDPOINT_BACKEND_KEY = "backend"  # "ollama" or "openai"

# Section and key under which the LLM job band is stored. The band is sent as
# the X-Taos-Band header on every llm_complete call that targets a configured
# gateway endpoint; default "background".
_LLM_BAND_SECTION_KEY = "llm"
_LLM_BAND_KEY = "band"

# Section under which GPU lease settings live. When gpu.require_lease is True,
# local models (SentenceTransformer/ColBERT, ONNX cross-encoder) fall back to
# CPU unless a taOS lease is held against the configured lease URL.
_GPU_SECTION_KEY = "gpu"
_GPU_REQUIRE_LEASE_KEY = "require_lease"
_GPU_LEASE_URL_KEY = "lease_url"

# Section under which the QMD remote embed route lives.
# One config key for the QMD embed server base URL so taOS can route QMD
# embeddings through its gateway with one setting.
_EMBED_ROUTE_SECTION_KEY = "embed_route"
_EMBED_ROUTE_URL_KEY = "url"
# Default QMD remote embed URL: unchanged when embed_route.url is unset.
_DEFAULT_QMD_URL = "http://localhost:7832"

# Key under which the embedder device setting is stored.
_EMBED_DEVICE_KEY = "embed_device"  # "auto", "cpu", "cuda:N" (any N >= 0)


def _valid_embed_device(device: str) -> bool:
    """True for "auto", "cpu", or "cuda:N" with any non-negative integer N.

    GPU indices are not capped at 0-7: a headless install may target any CUDA
    device the runtime exposes. "cuda:x", "cuda:-1", "cuda:" are invalid.
    """
    if device in ("auto", "cpu"):
        return True
    head, sep, tail = device.partition(":")
    if not sep or head != "cuda":
        return False
    return tail.isascii() and tail.isdigit()

MANAGED_BY_STANDALONE = "standalone"
MANAGED_BY_TAOS = "taos"


def _resolve_data_dir(data_dir=None) -> str:
    """Resolve the data dir, mirroring ``taosmd.api._resolve_data_dir``."""
    if data_dir is not None:
        return os.fspath(data_dir)
    env = os.environ.get("TAOSMD_DATA_DIR")
    if env:
        return env
    return _DEFAULT_DATA_DIR


def _config_path(data_dir=None) -> Path:
    return Path(_resolve_data_dir(data_dir)) / "config.json"


def _read(data_dir=None) -> dict:
    """Load the config dict. Missing/corrupt file → empty dict (unset)."""
    path = _config_path(data_dir)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("taosmd: failed to read %s: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def _write(data: dict, data_dir=None) -> None:
    """Persist the config dict atomically (tmp + rename)."""
    path = _config_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def get_memory_model(data_dir=None) -> str | None:
    """Return the configured global memory model, or ``None`` if unset.

    The value is a ``provider:model`` string such as ``"ollama:qwen3:4b"``.
    """
    model = _read(data_dir).get(_MEMORY_MODEL_KEY)
    if isinstance(model, str) and model.strip():
        return model
    return None


def set_memory_model(model: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the global memory model.

    Args:
        model: ``provider:model`` string. Ignored when ``clear`` is True.
        clear: when True, remove the setting (unset → ``get`` returns None).

    Raises:
        ValueError: when ``clear`` is False and ``model`` is not a
            non-empty string.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_MEMORY_MODEL_KEY, None)
    else:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string (or pass clear=True)")
        data[_MEMORY_MODEL_KEY] = model.strip()
    _write(data, data_dir)


def get_generator_profile(data_dir=None) -> str | None:
    """Return the active global generator-profile id, or None if unset."""
    pid = _read(data_dir).get(_GENERATOR_PROFILE_KEY)
    if isinstance(pid, str) and pid.strip():
        return pid
    return None


def set_generator_profile(profile_id: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the active global generator-profile id.

    Args:
        profile_id: a registered profile id. Ignored when clear is True.
        clear: when True, remove the setting (unset).

    Raises:
        ValueError: when clear is False and profile_id is not a non-empty str.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_GENERATOR_PROFILE_KEY, None)
        _write(data, data_dir)
        return
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ValueError("profile_id must be a non-empty string")
    data[_GENERATOR_PROFILE_KEY] = profile_id.strip()
    _write(data, data_dir)


def get_model_role(role: str, data_dir=None) -> str | None:
    """Return the configured model for a role, or ``None`` if unset.

    Args:
        role: One of the recognised model roles.
        data_dir: Optional taosmd data dir.

    Raises:
        ValueError: when role is not a recognised model role.
    """
    if role not in _MODEL_ROLES:
        raise ValueError(
            f"unknown model role: {role!r}; valid roles: {', '.join(_MODEL_ROLES)}"
        )
    section = _read(data_dir).get(_MODELS_SECTION_KEY)
    if not isinstance(section, dict):
        return None
    val = section.get(role)
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    return None


def set_model_role(role: str, value: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist a model role override.

    Args:
        role: One of the recognised model roles.
        value: Model string (e.g. ``"ollama:qwen3:4b"`` or a path). Ignored when ``clear`` is True.
        clear: When True, remove the setting.
        data_dir: Optional taosmd data dir.

    Raises:
        ValueError: when role is not recognised, or when ``clear`` is False
            and ``value`` is not a non-empty string.
    """
    if role not in _MODEL_ROLES:
        raise ValueError(
            f"unknown model role: {role!r}; valid roles: {', '.join(_MODEL_ROLES)}"
        )
    data = _read(data_dir)
    section = data.get(_MODELS_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}
    if clear:
        section.pop(role, None)
    else:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("value must be a non-empty string (or pass clear=True)")
        section[role] = value.strip()
    data[_MODELS_SECTION_KEY] = section
    _write(data, data_dir)


def get_default_recipe(data_dir=None) -> str | None:
    """Return the configured global default recipe id, or None if unset."""
    rid = _read(data_dir).get(_DEFAULT_RECIPE_KEY)
    if isinstance(rid, str) and rid.strip():
        return rid
    return None


def set_default_recipe(recipe_id: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the global default recipe id (or clear it).

    Args:
        recipe_id: Stable recipe slug. Ignored when ``clear`` is True.
        clear: when True, remove the setting (unset -> ``get`` returns None).

    Raises:
        ValueError: when ``clear`` is False and ``recipe_id`` is not a
            non-empty string.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_DEFAULT_RECIPE_KEY, None)
    else:
        if not isinstance(recipe_id, str) or not recipe_id.strip():
            raise ValueError("recipe_id must be a non-empty string (or pass clear=True)")
        data[_DEFAULT_RECIPE_KEY] = recipe_id.strip()
    _write(data, data_dir)


def get_controls(data_dir=None) -> dict:
    """Resolved value for every memory control.

    Registry defaults (``taosmd.controls.default_controls``) overlaid with any
    persisted runtime-control overrides under the config ``controls`` section.
    Store-level and consumer-scope controls report their registry default, since
    they are not live toggles (see :mod:`taosmd.controls`).
    """
    from taosmd import controls as _c  # noqa: PLC0415
    resolved = _c.default_controls()
    stored = _read(data_dir).get("controls")
    if isinstance(stored, dict):
        for cid, val in stored.items():
            ctrl = _c.CONTROLS.get(cid)
            if ctrl is None or ctrl.scope != "runtime":
                continue
            try:
                resolved[cid] = _c.validate_control(cid, val)
            except ValueError:
                pass  # ignore a bad persisted value, keep the default
    return resolved


def set_control(control_id: str, value, data_dir=None) -> dict:
    """Validate and persist one runtime control; return the new resolved controls.

    Raises ValueError for an unknown control, a bad value, or a non-runtime
    control: store-level controls (embedder, binary_quant) require a re-index,
    and consumer-scope controls (self_verify) are applied in the consumer's
    answer-generation, not in taOSmd core.
    """
    from taosmd import controls as _c  # noqa: PLC0415
    ctrl = _c.CONTROLS.get(control_id)
    if ctrl is None:
        raise ValueError(f"unknown control: {control_id!r}")
    if ctrl.scope != "runtime":
        raise ValueError(
            f"{control_id} is {ctrl.scope}-scope, not a live toggle "
            "(store-level controls need a re-index; consumer controls apply in answer-gen)")
    coerced = _c.validate_control(control_id, value)
    data = _read(data_dir)
    section = data.get("controls")
    if not isinstance(section, dict):
        section = {}
    section[control_id] = coerced
    data["controls"] = section
    _write(data, data_dir)
    return get_controls(data_dir)


def get_runtime_overrides(data_dir=None) -> dict:
    """Persisted runtime-control overrides only, with no registry defaults filled.

    ``get_controls`` fills every control with its default (for display). This
    returns only the runtime controls a user has actually persisted, so the
    retrieval path can treat the recipe as the baseline and apply a control
    *only* when it was explicitly set. Bad or non-runtime persisted values are
    skipped. ``prefer_verified`` is excluded here because it has no recipe
    baseline and is resolved separately via :func:`get_controls`.
    """
    from taosmd import controls as _c  # noqa: PLC0415
    out: dict = {}
    stored = _read(data_dir).get("controls")
    if not isinstance(stored, dict):
        return out
    for cid, val in stored.items():
        if cid == "prefer_verified":
            continue
        ctrl = _c.CONTROLS.get(cid)
        if ctrl is None or ctrl.scope != "runtime":
            continue
        try:
            out[cid] = _c.validate_control(cid, val)
        except ValueError:
            pass
    return out


def resolve_memory_model(fallback: str | None = None, agent: str | None = None, data_dir=None) -> str | None:
    """Resolve the active generator model: pin > profile(tier) > fallback.

    When agent is provided, a per-agent generator profile is consulted before
    the global profile, mirroring the resolution order in resolve_generator.
    Delegates to generator_profiles.resolve_generator (lazy import to avoid a
    cycle). Returns None when resolution yields the empty (retrieval-only)
    value AND no fallback was given, preserving the historical None contract.
    """
    from . import generator_profiles  # lazy: avoids config<->profiles cycle
    resolved = generator_profiles.resolve_generator(agent=agent, fallback=fallback, data_dir=data_dir)
    return resolved or None


# ---------------------------------------------------------------------------
# Remote server URL
# ---------------------------------------------------------------------------

def get_server_url(data_dir=None) -> str | None:
    """Return the configured remote server URL, or ``None`` if unset.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_SERVER_URL`` environment variable
    2. ``server_url`` key in ``~/.taosmd/config.json``

    A remote URL tells the service layer to delegate every data call to
    that server instead of running a local store.  Example value:
    ``"http://pi.local:7900"`` or a Tailscale MagicDNS URL.
    """
    env = os.environ.get("TAOSMD_SERVER_URL")
    if env and env.strip():
        return env.strip()
    url = _read(data_dir).get(_SERVER_URL_KEY)
    if isinstance(url, str) and url.strip():
        return url.strip()
    return None


def set_server_url(url: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the remote server URL.

    Args:
        url: Base URL of the remote taOSmd server, e.g. ``"http://pi:7900"``.
            Ignored when ``clear`` is True.
        clear: when True, remove the setting.

    Raises:
        ValueError: when ``clear`` is False and ``url`` is not a non-empty string.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_SERVER_URL_KEY, None)
    else:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("url must be a non-empty string (or pass clear=True)")
        data[_SERVER_URL_KEY] = url.strip()
    _write(data, data_dir)


_BUS_ID_KEY = "bus_id"


def get_bus_id(data_dir=None) -> str | None:
    """Return this bus's configured id, or ``None`` when unset.

    Resolution order (first non-empty wins): ``TAOSMD_BUS_ID`` environment
    variable, then the ``bus_id`` key in ``~/.taosmd/config.json``. Human
    assertions must carry this value as ``aud``; with it unset the bus refuses
    every human assertion (fail closed).
    """
    env = os.environ.get("TAOSMD_BUS_ID")
    if env and env.strip():
        return env.strip()
    val = _read(data_dir).get(_BUS_ID_KEY)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


_A2A_BROADCAST_THREADS_KEY = "a2a_broadcast_threads"


def get_a2a_broadcast_threads(data_dir=None) -> list[str]:
    """Return the A2A threads that are never a talk between two agents.

    In any other thread with exactly two senders, a message is for the other
    one even without an @name. Read from the ``a2a_broadcast_threads`` list in
    ``~/.taosmd/config.json``; default ``["general"]``.
    """
    val = _read(data_dir).get(_A2A_BROADCAST_THREADS_KEY)
    if isinstance(val, list) and all(isinstance(name, str) for name in val):
        return val
    return ["general"]


# ---------------------------------------------------------------------------
# Agent registry URL (opt-in A2A bus authentication)
# ---------------------------------------------------------------------------

def get_registry_url(data_dir=None) -> str | None:
    """Return the configured taOS agent-registry base URL, or ``None``.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_REGISTRY_URL`` environment variable
    2. ``registry_url`` key in ``~/.taosmd/config.json``

    When set, the A2A bus authenticates senders against this registry (verify
    the EdDSA-JWT against ``<url>/api/agents/registry/pubkey`` and check the
    revocation feed). When unset, the bus keeps free-handle behaviour so a
    standalone install is unaffected.
    """
    env = os.environ.get("TAOSMD_REGISTRY_URL")
    if env and env.strip():
        return env.strip()
    url = _read(data_dir).get(_REGISTRY_URL_KEY)
    if isinstance(url, str) and url.strip():
        return url.strip()
    return None


def set_registry_url(url: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the agent-registry base URL (or clear it).

    Args:
        url: Base URL of the taOS registry, e.g. ``"http://taos:8000"``.
            Ignored when ``clear`` is True.
        clear: when True, remove the setting (bus reverts to free handles).

    Raises:
        ValueError: when ``clear`` is False and ``url`` is not a non-empty string.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_REGISTRY_URL_KEY, None)
    else:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("url must be a non-empty string (or pass clear=True)")
        data[_REGISTRY_URL_KEY] = url.strip()
    _write(data, data_dir)


def get_registry_token(data_dir=None) -> str | None:
    """Return the configured registry auth token (taOS local/admin), or ``None``.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_REGISTRY_TOKEN`` environment variable
    2. ``registry_token`` key in ``~/.taosmd/config.json``

    The token is sent as ``Authorization: Bearer <token>`` only on the
    auth-gated registry revoked feed; the pubkey feed is public and is fetched
    without it. Unset means the revoked poll is unauthenticated (pre-#710
    behaviour). The token is never logged or printed.
    """
    env = os.environ.get("TAOSMD_REGISTRY_TOKEN")
    if env and env.strip():
        return env.strip()
    token = _read(data_dir).get(_REGISTRY_TOKEN_KEY)
    if isinstance(token, str) and token.strip():
        return token.strip()
    return None


def set_registry_token(token: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the registry auth token (or clear it).

    Args:
        token: The taOS local/admin token used to poll the revoked feed.
            Ignored when ``clear`` is True.
        clear: when True, remove the setting.

    Raises:
        ValueError: when ``clear`` is False and ``token`` is not a
            non-empty string.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_REGISTRY_TOKEN_KEY, None)
    else:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("token must be a non-empty string (or pass clear=True)")
        data[_REGISTRY_TOKEN_KEY] = token.strip()
    _write(data, data_dir)


def get_files_url(data_dir=None) -> str | None:
    """Return the configured taOS Files base URL, or ``None`` if unset.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_FILES_URL`` environment variable
    2. ``files_url`` key in ``~/.taosmd/config.json``

    When set, the ref-fetch helper resolves ``taos://`` refs against this
    controller. When unset, the helper falls back to ``registry_url`` so a
    single-controller install needs only one setting.
    """
    env = os.environ.get("TAOSMD_FILES_URL")
    if env and env.strip():
        return env.strip()
    url = _read(data_dir).get(_FILES_URL_KEY)
    if isinstance(url, str) and url.strip():
        return url.strip()
    return None


def set_files_url(url: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the taOS Files base URL (or clear it).

    Args:
        url: Base URL of the taOS controller serving the Files API, e.g.
            ``"http://taos:8000"``. Ignored when ``clear`` is True.
        clear: when True, remove the setting (ref-fetch falls back to
            ``registry_url``).

    Raises:
        ValueError: when ``clear`` is False and ``url`` is not a non-empty string.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_FILES_URL_KEY, None)
    else:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("url must be a non-empty string (or pass clear=True)")
        data[_FILES_URL_KEY] = url.strip()
    _write(data, data_dir)


# ---------------------------------------------------------------------------
# Remote server bearer token
# ---------------------------------------------------------------------------

def get_server_token(data_dir=None) -> str | None:
    """Return the configured remote server bearer token, or ``None`` if unset.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_TOKEN`` environment variable
    2. ``server_token`` key in ``~/.taosmd/config.json``

    When set, the token is sent as ``Authorization: Bearer <token>`` on every
    request to the remote server.  The token is never logged or printed.
    """
    env = os.environ.get("TAOSMD_TOKEN")
    if env and env.strip():
        return env.strip()
    token = _read(data_dir).get(_SERVER_TOKEN_KEY)
    if isinstance(token, str) and token.strip():
        return token.strip()
    return None


def set_server_token(token: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the remote server bearer token.

    Args:
        token: Bearer token string.  Ignored when ``clear`` is True.
        clear: when True, remove the setting.

    Raises:
        ValueError: when ``clear`` is False and ``token`` is not a
            non-empty string.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_SERVER_TOKEN_KEY, None)
    else:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("token must be a non-empty string (or pass clear=True)")
        data[_SERVER_TOKEN_KEY] = token.strip()
    _write(data, data_dir)


def get_admin_token(data_dir=None) -> str | None:
    """Return the configured admin bearer token, or ``None`` if unset.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_ADMIN_TOKEN`` environment variable
    2. ``admin_token`` key in ``~/.taosmd/config.json``

    This token gates the admin surface only. It is DISTINCT from the data-plane
    :func:`get_server_token`: when an admin token is set the admin endpoints
    require it, while data and A2A endpoints remain governed by (and only by)
    the server token. When no admin token is configured, the admin surface
    falls back to the server token for backward compatibility (#154). The token
    is never logged or printed.
    """
    env = os.environ.get("TAOSMD_ADMIN_TOKEN")
    if env and env.strip():
        return env.strip()
    token = _read(data_dir).get(_ADMIN_TOKEN_KEY)
    if isinstance(token, str) and token.strip():
        return token.strip()
    return None


def set_admin_token(token: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the admin bearer token.

    Args:
        token: Bearer token string.  Ignored when ``clear`` is True.
        clear: when True, remove the setting.

    Raises:
        ValueError: when ``clear`` is False and ``token`` is not a
            non-empty string.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_ADMIN_TOKEN_KEY, None)
    else:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("token must be a non-empty string (or pass clear=True)")
        data[_ADMIN_TOKEN_KEY] = token.strip()
    _write(data, data_dir)


def get_managed_by(data_dir=None) -> str:
    """Return the managed_by value: ``"standalone"`` (default) or ``"taos"``.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_MANAGED_BY`` environment variable
    2. ``managed_by`` key in ``~/.taosmd/config.json``
    3. ``"standalone"`` (default)

    When ``"taos"``, the taOS app owns the auth/permission UX and the web
    dashboard is hidden by default (controlled by :func:`get_serve_dashboard`).
    taOS writes this at provision time; standalone installs never set it.
    """
    env = os.environ.get("TAOSMD_MANAGED_BY")
    if env and env.strip() in (MANAGED_BY_STANDALONE, MANAGED_BY_TAOS):
        return env.strip()
    val = _read(data_dir).get(_MANAGED_BY_KEY)
    if val in (MANAGED_BY_STANDALONE, MANAGED_BY_TAOS):
        return val
    return MANAGED_BY_STANDALONE


def set_managed_by(value: str, data_dir=None) -> None:
    """Persist the managed_by value (``"standalone"`` or ``"taos"``).

    Raises:
        ValueError: when ``value`` is not one of the allowed strings.
    """
    if value not in (MANAGED_BY_STANDALONE, MANAGED_BY_TAOS):
        raise ValueError(f"managed_by must be 'standalone' or 'taos', got {value!r}")
    data = _read(data_dir)
    data[_MANAGED_BY_KEY] = value
    _write(data, data_dir)


def get_serve_dashboard(data_dir=None) -> bool:
    """Return whether the web dashboard should be served.

    Resolution order:

    1. ``TAOSMD_SERVE_DASHBOARD`` env var (``"1"`` or ``"true"`` = True)
    2. ``serve_dashboard`` bool in ``~/.taosmd/config.json``
    3. Derived default: True when managed_by=standalone, False when managed_by=taos.

    When managed_by=taos, the taOS apps render all UI. taOS can override this
    back to True via the config key or env var for debugging.
    """
    env = os.environ.get("TAOSMD_SERVE_DASHBOARD")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes")
    data = _read(data_dir)
    if _SERVE_DASHBOARD_KEY in data:
        return bool(data[_SERVE_DASHBOARD_KEY])
    return get_managed_by(data_dir) == MANAGED_BY_STANDALONE


def set_serve_dashboard(value: bool, data_dir=None) -> None:
    """Persist the serve_dashboard override."""
    data = _read(data_dir)
    data[_SERVE_DASHBOARD_KEY] = bool(value)
    _write(data, data_dir)


# ---------------------------------------------------------------------------
# A2A auth enforce mode
# ---------------------------------------------------------------------------

def get_a2a_auth_enforce(data_dir=None) -> bool:
    """Return whether A2A registry auth is in enforce mode.

    Resolution order:

    1. ``TAOSMD_A2A_AUTH_ENFORCE`` env var (``"1"``, ``"true"``, or ``"yes"`` = True)
    2. ``a2a_auth_enforce`` bool in ``~/.taosmd/config.json``
    3. Default: ``False`` (verify-and-warn mode)

    When False (default), the A2A bus logs a warning when a post fails
    registry auth checks but still accepts the message (verify-and-warn).
    When True, failing posts are rejected with 401/403 as they were before
    verify-and-warn was introduced.
    """
    env = os.environ.get("TAOSMD_A2A_AUTH_ENFORCE")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes")
    data = _read(data_dir)
    if _A2A_AUTH_ENFORCE_KEY in data:
        return bool(data[_A2A_AUTH_ENFORCE_KEY])
    return False


def set_a2a_auth_enforce(value: bool, data_dir=None) -> None:
    """Persist the a2a_auth_enforce flag."""
    data = _read(data_dir)
    data[_A2A_AUTH_ENFORCE_KEY] = bool(value)
    _write(data, data_dir)


def get_registry_staleness_bound(data_dir=None) -> float | None:
    """Return the configured revocation staleness bound in seconds, or ``None``.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_REGISTRY_STALENESS_BOUND`` environment variable
    2. ``registry_staleness_bound`` key in ``~/.taosmd/config.json``

    When set, a cached revocation set older than this many seconds is considered
    stale: a refresh is attempted, and if it fails auth fails closed instead of
    tolerating the old set indefinitely. When unset (``None``), the verifier
    defaults to ``6 * refresh_interval`` (30 min with the default 5-min refresh).
    """
    env = os.environ.get("TAOSMD_REGISTRY_STALENESS_BOUND")
    if env and env.strip():
        try:
            val = float(env.strip())
            if val > 0:
                return val
        except ValueError:
            pass
    val = _read(data_dir).get(_REGISTRY_STALENESS_BOUND_KEY)
    if val is not None:
        try:
            fval = float(val)
            if fval > 0:
                return fval
        except (TypeError, ValueError):
            pass
    return None


def set_registry_staleness_bound(value: float, *, clear: bool = False,
                                 data_dir=None) -> None:
    """Persist the revocation staleness bound in seconds (or clear it).

    Args:
        value: Staleness bound in seconds (must be positive). Ignored when
            ``clear`` is True.
        clear: when True, remove the setting (verifier reverts to its default
            of ``6 * refresh_interval``).

    Raises:
        ValueError: when ``clear`` is False and ``value`` is not a positive
            number.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_REGISTRY_STALENESS_BOUND_KEY, None)
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(
                "staleness_bound must be a positive number (or pass clear=True)"
            )
        data[_REGISTRY_STALENESS_BOUND_KEY] = float(value)
    _write(data, data_dir)


# ---------------------------------------------------------------------------
# Human principal IDs (controller sessions)
# ---------------------------------------------------------------------------

def get_human_principal_ids(data_dir=None) -> list[str]:
    """Return the configured human principal IDs, or [] if unset.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_HUMAN_PRINCIPAL_IDS`` environment variable (comma-separated)
    2. ``human_principal_ids`` list in ``~/.taosmd/config.json``

    These IDs belong to human principals (controller sessions). They skip the
    registry revocation check and the grants check; a sub/from mismatch on a
    human token is always rejected, even in verify-and-warn mode. They are also
    exempt from the revocation feed and from the fail-closed refusal that fires
    when the feed has never loaded. The id is not validated as belonging to a
    human: the controller has no human_principal concept, so naming an agent's
    canonical_id here silently disables that agent's revocation. Resolution is
    from ``TAOSMD_HUMAN_PRINCIPAL_IDS`` before the config file.
    """
    env = os.environ.get("TAOSMD_HUMAN_PRINCIPAL_IDS")
    if env and env.strip():
        return [p.strip() for p in env.split(",") if p.strip()]
    ids = _read(data_dir).get(_HUMAN_PRINCIPAL_IDS_KEY)
    if isinstance(ids, list):
        return [str(i) for i in ids if isinstance(i, str) and str(i).strip()]
    return []


def set_human_principal_ids(ids, *, clear: bool = False, data_dir=None) -> None:
    """Persist the human principal IDs list (or clear it).

    Args:
        ids: List of human principal canonical ID strings. Ignored when
            ``clear`` is True.
        clear: when True, remove the setting.

    Raises:
        ValueError: when ``clear`` is False and ``ids`` is not a list of
            non-empty strings.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_HUMAN_PRINCIPAL_IDS_KEY, None)
    else:
        if not isinstance(ids, list):
            raise ValueError("ids must be a list of strings (or pass clear=True)")
        cleaned = []
        for i in ids:
            if not isinstance(i, str):
                raise ValueError(f"human principal id must be a string, got {type(i).__name__}")
            s = i.strip()
            if s:
                cleaned.append(s)
        data[_HUMAN_PRINCIPAL_IDS_KEY] = cleaned
    _write(data, data_dir)


# ---------------------------------------------------------------------------
# Collections: allowed roots
# ---------------------------------------------------------------------------

def get_collections_allowed_roots(data_dir=None) -> list[str]:
    """Return the configured collections allowed-roots list (default empty).

    The allowed-roots list is the single most important safety line in the
    collections contract: a collection's ``source_path`` must resolve inside
    one of these directories or collection creation and indexing are refused.
    The default is an EMPTY list, which means the collections feature is
    effectively off until an operator opts in.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_COLLECTIONS_ALLOWED_ROOTS`` env var (``os.pathsep``-separated)
    2. ``collections.allowed_roots`` list in ``~/.taosmd/config.json``
    3. ``[]`` (collections off)

    Blank entries are dropped; a corrupt config section reads as empty.
    """
    env = os.environ.get("TAOSMD_COLLECTIONS_ALLOWED_ROOTS")
    if env is not None and env.strip():
        return [p.strip() for p in env.split(os.pathsep) if p.strip()]
    section = _read(data_dir).get(_COLLECTIONS_SECTION_KEY)
    if not isinstance(section, dict):
        return []
    roots = section.get(_COLLECTIONS_ALLOWED_ROOTS_KEY)
    if not isinstance(roots, list):
        return []
    return [r.strip() for r in roots if isinstance(r, str) and r.strip()]


def set_collections_allowed_roots(roots, *, clear: bool = False, data_dir=None) -> None:
    """Persist the collections allowed-roots list (or clear it).

    Args:
        roots: List of directory paths. Blank entries are dropped. Ignored
            when ``clear`` is True.
        clear: when True, remove the setting (collections revert to off).

    Raises:
        ValueError: when ``clear`` is False and ``roots`` is not a list of
            strings.
    """
    data = _read(data_dir)
    section = data.get(_COLLECTIONS_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}
    if clear:
        section.pop(_COLLECTIONS_ALLOWED_ROOTS_KEY, None)
    else:
        if not isinstance(roots, list):
            raise ValueError("roots must be a list of strings (or pass clear=True)")
        cleaned = []
        for r in roots:
            if not isinstance(r, str):
                raise ValueError(f"allowed root must be a string, got {type(r).__name__}")
            if r.strip():
                cleaned.append(r.strip())
        section[_COLLECTIONS_ALLOWED_ROOTS_KEY] = cleaned
    data[_COLLECTIONS_SECTION_KEY] = section
    _write(data, data_dir)


# ---------------------------------------------------------------------------
# LLM Endpoint (base URL + backend)
# ---------------------------------------------------------------------------

def get_llm_endpoint(data_dir=None) -> dict:
    """Return the configured LLM endpoint dict with 'url' and 'backend' keys.

    The endpoint dict contains:
    - url: base URL (e.g., "http://localhost:11434" or "http://taos-gateway:8000")
    - backend: "ollama" (native /api/generate) or "openai" (OpenAI-compatible /v1/chat/completions)

    Resolution order (first non-empty wins):
    1. TAOSMD_LLM_URL / TAOSMD_LLM_BACKEND environment variables
    2. llm_endpoint.url / llm_endpoint.backend keys in ~/.taosmd/config.json
    3. Defaults: url="http://localhost:11434", backend="ollama" (historical behaviour).
    """
    env_url = os.environ.get("TAOSMD_LLM_URL")
    env_backend = os.environ.get("TAOSMD_LLM_BACKEND")

    section = _read(data_dir).get(_LLM_ENDPOINT_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}

    url = env_url if env_url and env_url.strip() else section.get(_LLM_ENDPOINT_URL_KEY)
    backend = env_backend if env_backend and env_backend.strip() else section.get(_LLM_ENDPOINT_BACKEND_KEY)

    return {
        "url": url.strip() if isinstance(url, str) and url.strip() else "http://localhost:11434",
        "backend": backend.strip() if isinstance(backend, str) and backend.strip() else "ollama",
    }


def set_llm_endpoint(url: str | None = None, backend: str | None = None, *,
                     clear: bool = False, data_dir=None) -> None:
    """Persist the LLM endpoint configuration.

    Args:
        url: Base URL of the LLM server. Ignored when clear=True.
        backend: Backend type: "ollama" or "openai". Ignored when clear=True.
        clear: When True, remove the entire llm_endpoint section.
        data_dir: Optional taosmd data dir.

    Raises:
        ValueError: When clear=False and neither url nor backend is provided,
            or when backend is not "ollama" or "openai".
    """
    data = _read(data_dir)
    if clear:
        data.pop(_LLM_ENDPOINT_SECTION_KEY, None)
        _write(data, data_dir)
        return

    if not url and not backend:
        raise ValueError("provide url=, backend=, or clear=True")

    section = data.get(_LLM_ENDPOINT_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}

    if url is not None:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("url must be a non-empty string")
        section[_LLM_ENDPOINT_URL_KEY] = url.strip()
    if backend is not None:
        if backend not in ("ollama", "openai"):
            raise ValueError("backend must be 'ollama' or 'openai'")
        section[_LLM_ENDPOINT_BACKEND_KEY] = backend

    data[_LLM_ENDPOINT_SECTION_KEY] = section
    _write(data, data_dir)


def get_embed_route(data_dir=None) -> str:
    """Return the configured QMD remote embed route URL.

    Resolution order (first non-empty wins):

    1. ``TAOSMD_EMBED_ROUTE_URL`` environment variable
    2. ``embed_route.url`` key in ``~/.taosmd/config.json``
    3. Default: ``"http://localhost:7832"`` (historical behaviour, unchanged
       when the key is unset).

    taOS can route QMD embeddings through its gateway with this one setting.
    """
    env = os.environ.get("TAOSMD_EMBED_ROUTE_URL")
    if env and env.strip():
        return env.strip()
    section = _read(data_dir).get(_EMBED_ROUTE_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}
    url = section.get(_EMBED_ROUTE_URL_KEY)
    if isinstance(url, str) and url.strip():
        return url.strip()
    return _DEFAULT_QMD_URL


def set_embed_route(url: str | None = None, *, clear: bool = False, data_dir=None) -> None:
    """Persist the QMD remote embed route URL (or clear it).

    Args:
        url: Base URL of the QMD embed server, e.g. ``"http://localhost:7832"``.
            Ignored when ``clear`` is True.
        clear: when True, remove the setting (reverts to the default URL).
            Note ``TAOSMD_EMBED_ROUTE_URL`` still wins: with the env var set,
            resolution keeps the env value even after the config key is cleared.
        data_dir: Optional taosmd data dir.

    Raises:
        ValueError: when ``clear`` is False and ``url`` is not a
            non-empty string.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_EMBED_ROUTE_SECTION_KEY, None)
        _write(data, data_dir)
        return
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string (or pass clear=True)")
    section = data.get(_EMBED_ROUTE_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}
    section[_EMBED_ROUTE_URL_KEY] = url.strip()
    data[_EMBED_ROUTE_SECTION_KEY] = section
    _write(data, data_dir)


# ---------------------------------------------------------------------------
# Embedder device setting
# ---------------------------------------------------------------------------

def get_embed_device(data_dir=None) -> str:
    """Return the configured embedder device setting.

    Valid values: "auto" (default, lets torch pick), "cpu", "cuda:N".

    Resolution order (first non-empty wins):
    1. TAOSMD_EMBED_DEVICE environment variable
    2. embed_device key in ~/.taosmd/config.json
    3. "auto" (default)

    An invalid env or config value logs one warning naming the bad value and
    falls back to "auto"; it never reaches SentenceTransformer.
    """
    env = os.environ.get("TAOSMD_EMBED_DEVICE")
    if env and env.strip():
        device = env.strip()
        if _valid_embed_device(device):
            return device
        logger.warning(
            "taosmd: invalid TAOSMD_EMBED_DEVICE %r: want 'auto', 'cpu', or "
            "'cuda:N' (N >= 0), falling back to 'auto'",
            device,
        )
        return "auto"
    val = _read(data_dir).get(_EMBED_DEVICE_KEY)
    if isinstance(val, str) and val.strip():
        device = val.strip()
        if _valid_embed_device(device):
            return device
        logger.warning(
            "taosmd: invalid embed_device %r in config: want 'auto', 'cpu', or "
            "'cuda:N' (N >= 0), falling back to 'auto'",
            device,
        )
        return "auto"
    return "auto"


def set_embed_device(device: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the embedder device setting.

    Args:
        device: Device string ("auto", "cpu", "cuda:N"). Ignored when clear=True.
        clear: When True, remove the setting (reverts to "auto").
        data_dir: Optional taosmd data dir.

    Raises:
        ValueError: When clear=False and device is not a valid value.
    """
    data = _read(data_dir)
    if clear:
        data.pop(_EMBED_DEVICE_KEY, None)
        _write(data, data_dir)
        return
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string (or pass clear=True)")
    device = device.strip()
    if not _valid_embed_device(device):
        raise ValueError(
            f"device must be 'auto', 'cpu', or 'cuda:N' (N >= 0), got {device!r}"
        )
    data[_EMBED_DEVICE_KEY] = device
    _write(data, data_dir)


# ---------------------------------------------------------------------------
# LLM job band (sent as X-Taos-Band on gateway calls)
# ---------------------------------------------------------------------------

def get_llm_band(data_dir=None) -> str:
    """Return the configured LLM job band, defaulting to "background".

    The band is sent as the ``X-Taos-Band`` header on every llm_complete call
    that targets a configured gateway endpoint. With no gateway configured,
    llm_complete is unchanged (the resolved band is simply not sent).
    Resolution order: ``TAOSMD_LLM_BAND`` env, then ``llm.band`` in config,
    then ``"background"``.
    """
    env = os.environ.get("TAOSMD_LLM_BAND")
    if env and env.strip():
        return env.strip()
    section = _read(data_dir).get(_LLM_BAND_SECTION_KEY)
    if isinstance(section, dict):
        val = section.get(_LLM_BAND_KEY)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "background"


def set_llm_band(band: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the LLM job band (or clear it)."""
    data = _read(data_dir)
    if clear:
        data.pop(_LLM_BAND_SECTION_KEY, None)
        _write(data, data_dir)
        return
    if not isinstance(band, str) or not band.strip():
        raise ValueError("band must be a non-empty string (or pass clear=True)")
    section = data.get(_LLM_BAND_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}
    section[_LLM_BAND_KEY] = band.strip()
    data[_LLM_BAND_SECTION_KEY] = section
    _write(data, data_dir)


def get_llm_gateway(data_dir=None) -> str | None:
    """Return the explicitly-configured gateway endpoint URL, or None.

    Unlike :func:`get_llm_endpoint` (which falls back to localhost:11434),
    this returns ``None`` when no gateway endpoint has been explicitly
    configured, so callers can tell "no gateway" (leave llm_complete
    unchanged) from "gateway configured" (carry the band and log the job id).
    Resolution order: ``TAOSMD_LLM_URL`` env, then ``llm_endpoint.url`` in
    config, then ``None``.
    """
    env = os.environ.get("TAOSMD_LLM_URL")
    if env and env.strip():
        return env.strip()
    section = _read(data_dir).get(_LLM_ENDPOINT_SECTION_KEY)
    if isinstance(section, dict):
        url = section.get(_LLM_ENDPOINT_URL_KEY)
        if isinstance(url, str) and url.strip():
            return url.strip()
    return None


# ---------------------------------------------------------------------------
# GPU lease: local models use CPU unless a taOS lease is held
# ---------------------------------------------------------------------------

def get_gpu_require_lease(data_dir=None) -> bool:
    """Return whether local GPU models require a held taOS lease.

    When True, SentenceTransformer/ColBERT and ONNX cross-encoder loads fall
    back to CPU unless a lease is held against the configured lease URL.
    Default False: behaviour is unchanged (local models may use GPU per
    embed_device), so standalone installs are unaffected.
    Resolution order: ``TAOSMD_GPU_REQUIRE_LEASE`` env, then
    ``gpu.require_lease`` in config, then ``False``.
    """
    env = os.environ.get("TAOSMD_GPU_REQUIRE_LEASE")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes")
    val = _read(data_dir).get(_GPU_SECTION_KEY)
    if isinstance(val, dict):
        v = val.get(_GPU_REQUIRE_LEASE_KEY)
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "yes")
    return False


def set_gpu_require_lease(value: bool, *, clear: bool = False, data_dir=None) -> None:
    """Persist the gpu.require_lease flag (or clear it)."""
    data = _read(data_dir)
    section = data.get(_GPU_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}
    if clear:
        section.pop(_GPU_REQUIRE_LEASE_KEY, None)
    else:
        if not isinstance(value, bool):
            raise ValueError("require_lease must be a boolean")
        section[_GPU_REQUIRE_LEASE_KEY] = bool(value)
    data[_GPU_SECTION_KEY] = section
    _write(data, data_dir)


def get_gpu_lease_url(data_dir=None) -> str | None:
    """Return the configured taOS GPU lease URL, or None if unset.

    Resolution order: ``TAOSMD_GPU_LEASE_URL`` env, then ``gpu.lease_url`` in
    config, then ``None``.
    """
    env = os.environ.get("TAOSMD_GPU_LEASE_URL")
    if env and env.strip():
        return env.strip()
    val = _read(data_dir).get(_GPU_SECTION_KEY)
    if isinstance(val, dict):
        url = val.get(_GPU_LEASE_URL_KEY)
        if isinstance(url, str) and url.strip():
            return url.strip()
    return None


def set_gpu_lease_url(url: str, *, clear: bool = False, data_dir=None) -> None:
    """Persist the gpu.lease_url setting (or clear it)."""
    data = _read(data_dir)
    section = data.get(_GPU_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}
    if clear:
        section.pop(_GPU_LEASE_URL_KEY, None)
    else:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("lease_url must be a non-empty string (or pass clear=True)")
        section[_GPU_LEASE_URL_KEY] = url.strip()
    data[_GPU_SECTION_KEY] = section
    _write(data, data_dir)


# ---------------------------------------------------------------------------
# Per-channel A2A ACL (fail-closed)
# ---------------------------------------------------------------------------

_CHANNEL_ACL_SECTION_KEY = "channel_acl"
_ACL_DIMS = ("read", "post")
_OPEN = ["*"]

# R-ONCE: memoize the parsed ACL section on (path, mtime_ns, size) so a hot
# loop never re-reads config.json per message.
_ACL_SECTION_CACHE: dict[str, tuple[int, int, object]] = {}


def _acl_section(data_dir=None):
    """Return the raw ``channel_acl`` section, memoized on file stat."""
    path = _config_path(data_dir)
    key = os.fspath(path)
    try:
        st = path.stat()
    except OSError:
        _ACL_SECTION_CACHE.pop(key, None)
        return {}
    sig = (st.st_mtime_ns, st.st_size)
    hit = _ACL_SECTION_CACHE.get(key)
    if hit is not None and (hit[0], hit[1]) == sig:
        return hit[2]
    section = _read(data_dir).get(_CHANNEL_ACL_SECTION_KEY)
    if section is None:
        section = {}
    _ACL_SECTION_CACHE[key] = (sig[0], sig[1], section)
    return section


def _is_str_list(val) -> bool:
    return isinstance(val, list) and all(isinstance(x, str) and x.strip() for x in val)


def _normalize_acl(entry):
    """Normalize one raw per-channel entry. Fails CLOSED on anything malformed.

    ``None`` (no entry) or a missing dimension is open (``["*"]``). Any entry
    that is not a dict, or a dimension that is not a list of non-empty
    strings, closes BOTH dimensions.
    """
    closed = {"read": [], "post": []}
    if entry is None:
        return {"read": list(_OPEN), "post": list(_OPEN)}
    if not isinstance(entry, dict):
        return closed
    result = {}
    for dim in _ACL_DIMS:
        if dim not in entry:
            result[dim] = list(_OPEN)
        elif _is_str_list(entry[dim]):
            result[dim] = list(entry[dim])
        else:
            return closed
    return result


def get_acl(channel: str, data_dir=None) -> dict:
    """Return ``{"read": [...], "post": [...]}`` for ``channel``.

    A missing entry or dimension is ``["*"]`` (open). A malformed entry is
    ``{"read": [], "post": []}`` (closed).
    """
    section = _acl_section(data_dir)
    if not isinstance(section, dict):
        return {"read": [], "post": []}
    return _normalize_acl(section.get(channel))


def set_acl(channel: str, read=None, post=None, clear: bool = False, data_dir=None) -> None:
    """Persist a per-channel ACL, MERGING supplied dimensions into the entry.

    Setting ``post`` alone keeps an existing ``read`` list (and vice versa).
    ``clear=True`` removes the channel entry.

    Raises:
        ValueError: ``clear`` is not a real bool, a list is not a list of
            non-empty strings, or nothing was supplied and ``clear`` is False.
    """
    if not isinstance(clear, bool):
        raise ValueError("clear must be a boolean")
    if not isinstance(channel, str) or not channel:
        raise ValueError("channel must be a non-empty string")
    data = _read(data_dir)
    section = data.get(_CHANNEL_ACL_SECTION_KEY)
    if not isinstance(section, dict):
        section = {}
    if clear:
        section.pop(channel, None)
    else:
        if read is None and post is None:
            raise ValueError("read or post is required when clear is False")
        for name, val in (("read", read), ("post", post)):
            if val is not None and not _is_str_list(val):
                raise ValueError(f"{name} must be a list of non-empty strings")
        existing = section.get(channel)
        entry = dict(existing) if isinstance(existing, dict) else {}
        if read is not None:
            entry["read"] = list(read)
        if post is not None:
            entry["post"] = list(post)
        section[channel] = entry
    data[_CHANNEL_ACL_SECTION_KEY] = section
    _write(data, data_dir)
    _ACL_SECTION_CACHE.pop(os.fspath(_config_path(data_dir)), None)


__all__ = [
    "get_acl",
    "set_acl",
    "get_memory_model",
    "set_memory_model",
    "resolve_memory_model",
    "get_default_recipe",
    "set_default_recipe",
    "get_server_url",
    "set_server_url",
    "get_server_token",
    "set_server_token",
    "get_admin_token",
    "set_admin_token",
    "get_registry_url",
    "set_registry_url",
    "get_files_url",
    "set_files_url",
    "get_registry_token",
    "set_registry_token",
    "get_managed_by",
    "set_managed_by",
    "get_serve_dashboard",
    "set_serve_dashboard",
    "get_a2a_auth_enforce",
    "set_a2a_auth_enforce",
    "get_registry_staleness_bound",
    "set_registry_staleness_bound",
    "get_bus_id",
    "get_a2a_broadcast_threads",
    "get_human_principal_ids",
    "set_human_principal_ids",
    "MANAGED_BY_STANDALONE",
    "MANAGED_BY_TAOS",
    "get_generator_profile",
    "set_generator_profile",
    "get_model_role",
    "set_model_role",
    "get_collections_allowed_roots",
    "set_collections_allowed_roots",
    "get_llm_endpoint",
    "set_llm_endpoint",
    "get_llm_band",
    "set_llm_band",
    "get_llm_gateway",
    "get_embed_route",
    "set_embed_route",
    "get_embed_device",
    "set_embed_device",
    "get_gpu_require_lease",
    "set_gpu_require_lease",
    "get_gpu_lease_url",
    "set_gpu_lease_url",
]
