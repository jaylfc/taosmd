"""``taosmd`` command-line interface.

Today this is just an agent registry CLI: list, add, remove agents.
Will grow as more operational surface needs to be reachable from the
shell (e.g. compaction, re-indexing, exporting an agent's shelf).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from .agents import (
    AgentExistsError,
    AgentNotFoundError,
    AgentRegistry,
    InvalidAgentNameError,
    LIBRARIAN_TASKS,
    FANOUT_LEVELS,
)
from .migrations import DB_FILES


logger = logging.getLogger(__name__)

# Once-per-process guard for the legacy ./data store warning.
_legacy_data_dir_warned = False


def _warn_if_legacy_data_dir(resolved_data_dir: Path) -> None:
    """Warn (once per process) when a legacy ./data directory contains stores.

    v0.4.0 wrote all CLI stores to $CWD/data/. The current default is
    ~/.taosmd (or TAOSMD_DATA_DIR). When the user runs the CLI from a
    directory that still has a ./data tree from a 0.4.0 install, we print
    one warning listing every legacy store found and the exact migration
    command. Never auto-move.
    """
    global _legacy_data_dir_warned
    if _legacy_data_dir_warned:
        return

    legacy_root = Path("data")
    try:
        if not legacy_root.exists():
            return
        # If ./data IS the resolved dir, no warning needed (explicit --data-dir ./data)
        if legacy_root.resolve() == resolved_data_dir.resolve():
            return
    except OSError:
        return

    found: list[str] = []

    # Check for DB_FILES entries
    for logical_name, fname in DB_FILES.items():
        path = legacy_root / fname
        if path.exists():
            found.append(fname)

    # Check for archive/, agent-memory/, agents.json
    for name in ("archive", "agent-memory", "agents.json"):
        path = legacy_root / name
        if path.exists():
            found.append(name + ("/" if name in ("archive", "agent-memory") else ""))

    # Only warn while the resolved data dir lacks the stores. Once the user
    # has imported them (taosmd migrate --import-legacy --apply), the warning
    # stops firing even though the legacy tree is still on disk.
    missing = [name for name in found if not (resolved_data_dir / name.rstrip("/")).exists()]
    if not missing:
        return

    _legacy_data_dir_warned = True
    logger.warning(
        "taosmd: found legacy stores in %s: %s. The active data dir is %s. "
        "Run `taosmd migrate --import-legacy ./data` to copy and verify "
        "(never moves or deletes the originals).",
        legacy_root.resolve(),
        ", ".join(missing),
        resolved_data_dir,
    )


def _fmt_ts(epoch: int) -> str:
    if not epoch:
        return "—"
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _agent_list(registry: AgentRegistry, json_out: bool) -> int:
    agents = registry.list_agents()
    if json_out:
        print(json.dumps(agents, indent=2))
        return 0
    if not agents:
        print("No agents registered.")
        return 0
    # Tiny table, no external deps, fixed column widths.
    print(f"{'NAME':<24} {'DISPLAY':<24} {'CREATED':<18} {'LAST INGEST':<18} {'CHUNKS':>8}")
    for a in agents:
        print(
            f"{a['name']:<24} "
            f"{a.get('display_name', a['name'])[:24]:<24} "
            f"{_fmt_ts(a.get('created_at', 0)):<18} "
            f"{_fmt_ts(a.get('last_ingest_at', 0)):<18} "
            f"{a.get('total_chunks', 0):>8}"
        )
    return 0


def _agent_add(registry: AgentRegistry, name: str, display_name: str, clobber: bool) -> int:
    try:
        record = registry.register_agent(name, display_name=display_name, clobber=clobber)
    except AgentExistsError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        print("hint: re-run with --clobber to overwrite the existing record.", file=sys.stderr, flush=True)
        return 2
    except InvalidAgentNameError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2
    print(f"Registered agent: {record['name']}  Registry: {registry.registry_path}", flush=True)
    return 0


def _librarian_show(registry: AgentRegistry, name: str, json_out: bool) -> int:
    try:
        lib = registry.get_librarian(name)
    except AgentNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2
    if json_out:
        print(json.dumps(lib, indent=2), flush=True)
        return 0
    enabled = "ON" if lib.get("enabled", True) else "OFF"
    print(f"Agent:      {name}", flush=True)
    print(f"Registry:   {registry.registry_path}", flush=True)
    print(f"Librarian:  {enabled}", flush=True)
    print("Tasks:")
    tasks = lib.get("tasks", {})
    for t in LIBRARIAN_TASKS:
        state = "on " if tasks.get(t, True) else "off"
        print(f"  [{state}] {t}")
    return 0


def _librarian_set(
    registry: AgentRegistry,
    name: str,
    enabled: bool | None,
    enable_tasks: list[str],
    disable_tasks: list[str],
    fanout: str | None = None,
    fanout_auto_scale: bool | None = None,
) -> int:
    tasks: dict[str, bool] = {}
    for t in enable_tasks:
        tasks[t] = True
    for t in disable_tasks:
        tasks[t] = False
    try:
        lib = registry.set_librarian(
            name,
            enabled=enabled,
            tasks=tasks or None,
            fanout=fanout,
            fanout_auto_scale=fanout_auto_scale,
        )
    except AgentNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2
    print(f"Registry: {registry.registry_path}", flush=True)
    print(json.dumps(lib, indent=2), flush=True)
    return 0


def _memory_model_get() -> int:
    from . import config  # noqa: PLC0415

    model = config.get_memory_model()
    print(model if model else "(default)")
    return 0


def _memory_model_set(model: str | None, clear: bool) -> int:
    from . import config  # noqa: PLC0415

    if not clear and not model:
        print("error: provide --model <provider:model> or --clear", file=sys.stderr)
        return 2
    try:
        config.set_memory_model(model or "", clear=clear)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if clear:
        print("Memory model cleared (using default).")
    else:
        print(f"Memory model set: {model}")
    return 0


def _generator_profile_list(data_dir=None) -> int:
    from . import generator_profiles as gp
    from . import config
    active = config.get_generator_profile(data_dir=data_dir) or gp.default_profile_id()
    for p in gp.list_profiles():
        mark = "*" if p.id == active else " "
        print(f"{mark} {p.id:16} {p.label}")
    return 0


def _generator_profile_show(profile_id: str, data_dir=None) -> int:
    from . import generator_profiles as gp
    p = gp.get_profile(profile_id)
    if p is None:
        print(f"error: unknown profile {profile_id!r}", file=sys.stderr)
        return 1
    print(f"{p.id}: {p.label}")
    print(f"workload: {p.workload}")
    for tier, model in p.models.items():
        print(f"  {tier:9} {model or '(retrieval-only)'}")
    if p.notes:
        print(f"notes: {p.notes}")
    return 0


def _generator_profile_set(profile_id: str, agent=None, data_dir=None) -> int:
    from . import generator_profiles as gp
    from . import config, agents
    if gp.get_profile(profile_id) is None:
        print(f"error: unknown profile {profile_id!r}", file=sys.stderr)
        return 1
    if agent:
        try:
            agents.set_agent_generator_profile(agent, profile_id, data_dir=data_dir)
        except agents.AgentNotFoundError:
            print(f"error: agent {agent!r} is not registered", file=sys.stderr)
            return 1
        print(f"agent {agent}: generator profile = {profile_id}")
    else:
        config.set_generator_profile(profile_id, data_dir=data_dir)
        print(f"global generator profile = {profile_id}")
    return 0


def _config_set_server(url: str | None, clear: bool) -> int:
    from . import config  # noqa: PLC0415

    if not clear and not url:
        print("error: provide <url> or --clear", file=sys.stderr)
        return 2
    try:
        config.set_server_url(url or "", clear=clear)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if clear:
        print("Server URL cleared (local mode).")
    else:
        print(f"Remote server URL set: {url}")
    return 0


def _config_set_token(token: str | None, clear: bool) -> int:
    from . import config  # noqa: PLC0415

    if not clear and not token:
        print("error: provide <token> or --clear", file=sys.stderr)
        return 2
    try:
        config.set_server_token(token or "", clear=clear)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if clear:
        print("Server token cleared.")
    else:
        print("Server token stored.")
    return 0


def _config_set_admin_token(token: str | None, clear: bool) -> int:
    from . import config  # noqa: PLC0415

    if not clear and not token:
        print("error: provide <token> or --clear", file=sys.stderr)
        return 2
    try:
        config.set_admin_token(token or "", clear=clear)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if clear:
        print("Admin token cleared.")
    else:
        print("Admin token stored.")
    return 0


def _config_show() -> int:
    from . import config  # noqa: PLC0415

    url = config.get_server_url()
    token = config.get_server_token()
    admin_token = config.get_admin_token()
    model = config.get_memory_model()
    registry_url = config.get_registry_url()
    registry_token = config.get_registry_token()
    print(f"server_url   : {url or '(unset, local mode)'}")
    print(f"server_token : {'(set)' if token else '(unset)'}")
    print(f"admin_token  : {'(set)' if admin_token else '(unset, falls back to server_token)'}")
    print(f"memory_model : {model or '(default)'}")
    print(f"registry_url : {registry_url or '(unset)'}")
    print(f"registry_token : {'(set)' if registry_token else '(unset)'}")
    if registry_url is not None and registry_token is None:
        print(
            "WARNING: registry_url is set but registry_token is unset; "
            "sends will be rejected. Set it with "
            "`taosmd config set-registry-token ...` or clear registry_url.",
            file=sys.stderr,
        )
    return 0


def _format_a2a_line(msg: dict, show_thread: bool = False) -> str:
    """Render one A2A message as a single human-readable line.

    Shared by ``a2a-poll`` and ``a2a-watch``. Default format:
    ``[<ts UTC>] <sender>[ (reply_to=N)] <body>``. When ``show_thread`` is
    True (all-channels mode) the channel is included:
    ``[<ts UTC>] (<thread>) <sender>[ (reply_to=N)] <body>``.
    """
    from datetime import datetime, timezone  # noqa: PLC0415

    ts = msg.get("ts", 0)
    try:
        ts_str = datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    except Exception:  # noqa: BLE001 - never let a bad ts crash the line
        ts_str = str(ts)
    from_ = msg.get("from", "?")
    body = msg.get("body", "")
    reply = f" (reply_to={msg.get('reply_to')})" if msg.get("reply_to") else ""
    thread = f" ({msg.get('thread')})" if show_thread else ""
    return f"[{ts_str}]{thread} <{from_}>{reply} {body}"


class A2AAuthRefused(Exception):
    """The bus refused the stream connection with 401 or 403."""

    def __init__(self, status: int):
        super().__init__(f"the bus refused the connection (HTTP {status}); "
                         "a verified registry token is required")
        self.status = status


def _a2a_stream(server_url: str, channel: str | None, exclude: str | None, since: float | None):
    """Yield new A2A messages from the bus SSE endpoint, one at a time.

    Holds a long-lived connection to ``GET {server}/a2a/stream?thread=&since=``
    and yields each parsed message dict as it arrives. When ``channel`` is
    ``None``, ``""`` or ``"all"``, the ``thread`` filter is omitted so the
    server streams EVERY channel over the one connection (and newly created or
    renamed channels appear automatically). Robustness mirrors ``a2a-poll``:

    * **id-dedup** - the server stream filters by timestamp (``ts > since``),
      which can miss or repeat same-second siblings across a reconnect. We
      track the max message id seen and drop anything ``<= last_id``, so the
      stream is exactly-once regardless of timestamp granularity.
    * **client-side exclude** - messages from ``exclude`` (usually our own
      agent) are skipped but still advance the cursor.
    * **auto-reconnect** - on any read/connection error the connection is
      retried with a short backoff, resuming from ``last_ts`` rewound by one
      second (id-dedup absorbs the overlap). The bus emits ``: keepalive``
      frames about every five seconds, so a dropped peer is detected.

    This is a generator: callers (``a2a-watch``, ``a2a-bridge``) decide what to
    do with each message. It runs until the caller stops consuming or the
    process is interrupted.
    """
    import json  # noqa: PLC0415
    import time  # noqa: PLC0415
    import urllib.error  # noqa: PLC0415
    import urllib.parse  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    all_mode = channel in (None, "", "all")
    last_id = -1
    last_ts = since if since is not None else time.time()
    backoff = 1.0

    while True:
        # Rewind a second so a same-timestamp sibling is not skipped; id-dedup
        # below drops anything we have already emitted.
        params = {"since": max(0.0, last_ts - 1.0)}
        if not all_mode:
            params["thread"] = channel  # omit -> server streams every thread
        q = urllib.parse.urlencode(params)
        url = f"{server_url.rstrip('/')}/a2a/stream?{q}"
        try:
            req = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                backoff = 1.0  # connected: reset backoff
                for raw in resp:
                    line = raw.decode("utf-8", "replace").rstrip("\n")
                    if not line.startswith("data:"):
                        continue  # keepalive (": ...") or blank frame separator
                    payload = line[len("data:"):].strip()
                    if not payload:
                        continue
                    try:
                        msg = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    try:
                        msg_id = int(msg.get("id"))
                    except (TypeError, ValueError):
                        continue
                    ts = msg.get("ts")
                    if isinstance(ts, (int, float)):
                        last_ts = max(last_ts, float(ts))
                    if msg_id <= last_id:
                        continue
                    last_id = msg_id
                    if exclude and msg.get("from") == exclude:
                        continue  # advance cursor (done above) but do not emit
                    yield msg
        except KeyboardInterrupt:
            return
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                # An auth refusal is permanent: retrying only spins. Stop.
                raise A2AAuthRefused(exc.code) from exc
            time.sleep(backoff)
            backoff = min(backoff * 2, 30.0)
        except Exception:  # noqa: BLE001 - any transport error: reconnect with backoff
            time.sleep(backoff)
            backoff = min(backoff * 2, 30.0)


def _resolve_a2a_server(args: argparse.Namespace) -> str:
    """Resolve the bus base URL for streaming commands.

    Streaming requires the HTTP server (``taosmd serve``); unlike ``a2a-poll``
    there is no in-process fallback. Order: explicit ``--server`` flag,
    then ``$TAOSMD_SERVER_URL``, then the configured server_url, then the
    local default ``http://127.0.0.1:7900``.
    """
    import os  # noqa: PLC0415

    explicit = getattr(args, "server", None)
    if explicit:
        return explicit
    env = os.environ.get("TAOSMD_SERVER_URL")
    if env:
        return env
    try:
        from . import config as _config  # noqa: PLC0415

        configured = _config.get_server_url()
        if configured:
            return configured
    except Exception:  # noqa: BLE001 - config is optional
        pass
    return "http://127.0.0.1:7900"


def _a2a_watch_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd a2a-watch``: stream new messages, one line each.

    Holds the bus SSE and prints one line per new message in the same format
    as ``a2a-poll``, flushing immediately so a consumer (or a harness Monitor)
    gets instant pickup. ``--count N`` exits after N messages (0 = forever).
    When ``--channel`` is omitted (or ``all``), every channel is streamed over
    one connection and each line is prefixed with its ``(thread)``.
    """
    server_url = _resolve_a2a_server(args)
    channel = getattr(args, "channel", None)
    exclude = getattr(args, "exclude", None)
    count = getattr(args, "count", 0) or 0
    all_mode = channel in (None, "", "all")

    emitted = 0
    try:
        for msg in _a2a_stream(server_url, channel, exclude, since=None):
            print(_format_a2a_line(msg, show_thread=all_mode), flush=True)
            emitted += 1
            if count and emitted >= count:
                break
    except KeyboardInterrupt:
        return 0
    except A2AAuthRefused as exc:
        print(f"a2a-watch: {exc}", file=sys.stderr)
        return 1
    return 0


def _a2a_bridge_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd a2a-bridge``: run a trigger command on each new message.

    On every new message, spawn ``--trigger`` (a shell command) with the
    message JSON on stdin. This is the only way to wake a dormant local
    session: a headless agent can be spawned on message arrival.

    * ``--debounce S`` coalesces a burst: messages arriving within S seconds of
      the last spawn are batched and passed together (as a JSON array) to the
      next spawn.
    * ``--max-concurrency N`` caps simultaneous trigger processes; while N are
      running, new messages are batched for the next free slot rather than
      piling up overlapping spawns.
    """
    import json  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import time  # noqa: PLC0415

    server_url = _resolve_a2a_server(args)
    exclude = getattr(args, "exclude", None)
    trigger = args.trigger
    debounce = max(0.0, getattr(args, "debounce", 0.0) or 0.0)
    max_conc = max(1, getattr(args, "max_concurrency", 1) or 1)
    count = getattr(args, "count", 0) or 0

    running: list[subprocess.Popen] = []
    last_spawn = 0.0
    fired = 0

    def _reap() -> None:
        running[:] = [p for p in running if p.poll() is None]

    def _spawn(batch: list[dict]) -> None:
        nonlocal last_spawn, fired
        payload = json.dumps(batch[0] if len(batch) == 1 else batch)
        try:
            proc = subprocess.Popen(
                trigger, shell=True, stdin=subprocess.PIPE, text=True,
            )
        except Exception as exc:  # noqa: BLE001 - bad trigger command
            print(
                f"taosmd a2a-bridge: failed to spawn trigger ({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            return
        try:
            assert proc.stdin is not None
            proc.stdin.write(payload)
            proc.stdin.close()
        except Exception:  # noqa: BLE001 - process may have exited already
            pass
        running.append(proc)
        last_spawn = time.time()
        fired += 1

    try:
        for msg in _a2a_stream(server_url, args.channel, exclude, since=None):
            _reap()
            now = time.time()
            within_debounce = debounce and (now - last_spawn) < debounce
            if len(running) >= max_conc or within_debounce:
                # Wait for a slot / for the debounce window to pass, batching
                # any further messages that the generator would yield next.
                while len(running) >= max_conc or (
                    debounce and (time.time() - last_spawn) < debounce
                ):
                    time.sleep(0.1)
                    _reap()
            _spawn([msg])
            if count and fired >= count:
                break
    except KeyboardInterrupt:
        return 0
    except A2AAuthRefused as exc:
        print(f"a2a-bridge: {exc}", file=sys.stderr)
        return 1
    return 0


def _a2a_poll_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd a2a-poll``: fetch new messages and update state file."""
    import asyncio  # noqa: PLC0415
    import json  # noqa: PLC0415 (already imported at module level but guard for type-checker)
    import os  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    state_file = Path(args.state_file).expanduser()
    channel = args.channel

    # --- load / initialise state (BEFORE the fetch, so the ts cursor can
    # bound the query) ----------------------------------------------------
    state: dict = {}
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text())
        except (json.JSONDecodeError, OSError):
            state = {}
    last_id: int = state.get(channel, -1)
    last_ts: float | None = None
    try:
        last_ts = float(state.get("_ts", {}).get(channel))
    except (TypeError, ValueError, AttributeError):
        last_ts = None

    # Fetch from just before the ts cursor (1s overlap; the id filter below
    # dedups). A plain most-recent-500 fetch silently dropped anything older
    # than the 500th message after a long cron outage; the cursor plus a wide
    # window bounds the query to genuinely-new rows instead.
    since = (last_ts - 1.0) if last_ts is not None else None
    fetch_limit = 2000

    # --- resolve messages from remote or local service -------------------
    # A fetch failure (bus unreachable, server down) must not dump a traceback
    # into a cron inbox, and must not touch the state file (so the cursor is
    # preserved and we do not re-emit the whole channel on the next run).
    server_url = getattr(args, "server", None)
    try:
        if server_url:
            # One-shot override: create a temporary RemoteClient.
            from .remote import RemoteClient  # noqa: PLC0415
            client = RemoteClient(server_url)

            async def _fetch(since):
                return await client.a2a_feed(thread=channel, since=since, limit=fetch_limit)

            messages = asyncio.run(_fetch(since))
        else:
            from . import service  # noqa: PLC0415

            async def _fetch_local(since):
                return await service.a2a_feed(thread=channel, since=since, limit=fetch_limit)

            messages = asyncio.run(_fetch_local(since))
    except Exception as exc:  # noqa: BLE001 - any fetch error: one line, no traceback
        print(
            f"taosmd a2a-poll: could not reach the bus "
            f"({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        return 2

    if len(messages) >= fetch_limit:
        # The window overflowed; the feed returns the most recent N, so
        # messages between the cursor and the oldest returned row were
        # dropped. Say so instead of pretending the poll was complete.
        print(
            f"taosmd a2a-poll: WARNING fetched {fetch_limit} messages (window "
            f"full) — older unseen messages on {channel!r} may have been skipped",
            file=sys.stderr,
        )

    # --- filter to only new messages ------------------------------------
    exclude = getattr(args, "exclude", None)
    new_messages = []
    for msg in messages:
        msg_id = msg.get("id")
        # IDs from the archive are integers; coerce defensively.
        try:
            msg_id_int = int(msg_id)
        except (TypeError, ValueError):
            continue
        try:
            ts_val = float(msg.get("ts"))
            last_ts = ts_val if last_ts is None else max(last_ts, ts_val)
        except (TypeError, ValueError):
            pass
        if msg_id_int <= last_id:
            continue
        if exclude and msg.get("from") == exclude:
            # Skip messages from the excluded sender (usually "ourselves"),
            # but still advance last_id so we don't re-see them next poll.
            last_id = max(last_id, msg_id_int)
            continue
        new_messages.append((msg_id_int, msg))

    # --- print new messages and update state ----------------------------
    for msg_id_int, msg in sorted(new_messages, key=lambda t: t[0]):
        print(_format_a2a_line(msg))
        last_id = max(last_id, msg_id_int)

    # --- persist state (atomic: tmp write + os.replace) -----------------
    # An in-place write that crashes mid-flush leaves corrupt JSON, which the
    # next run treats as a reset (cursor -1) and re-emits the whole channel.
    # Write to a temp file in the same dir, then atomically rename over it.
    state[channel] = last_id
    if last_ts is not None:
        state.setdefault("_ts", {})[channel] = last_ts
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_file.with_name(state_file.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, state_file)
    return 0


def _install_skill_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd install-skill``: copy the packaged skill into ~/.claude/skills/."""
    import shutil  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    from importlib.resources import files as _pkg_files  # noqa: PLC0415

    dest_dir = Path("~/.claude/skills/taosmd-a2a").expanduser()
    skill_src_dir = Path(__file__).parent / "skills" / "taosmd-a2a"

    if not skill_src_dir.is_dir():
        # Fallback: try importlib.resources (wheel installs)
        try:
            _ref = _pkg_files("taosmd").joinpath("skills/taosmd-a2a")
            # Convert Traversable to a concrete path via __file__ approach.
            skill_src_dir = Path(__file__).parent / "skills" / "taosmd-a2a"
        except Exception:
            pass

    if not skill_src_dir.is_dir():
        print("error: packaged skill not found in taosmd/skills/taosmd-a2a/", file=sys.stderr)
        print("  Re-install the package to include skill assets.", file=sys.stderr)
        return 2

    force = getattr(args, "force", False)
    skill_md = dest_dir / "SKILL.md"
    if skill_md.exists() and not force:
        print(f"Skill already installed at {dest_dir}")
        print("  Re-run with --force to overwrite.")
        return 0

    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(str(skill_src_dir), str(dest_dir), dirs_exist_ok=True)
    print(f"taosmd-a2a skill installed at {dest_dir}")
    return 0


def _setup_prompt_cmd(args: argparse.Namespace) -> int:
    import json  # noqa: PLC0415
    from . import recipes  # noqa: PLC0415
    from . import setup_prompt  # noqa: PLC0415

    if getattr(args, "device_info", None):
        try:
            with open(args.device_info, "r", encoding="utf-8") as fh:
                device_info = json.load(fh)
        except Exception as exc:
            print(f"error: could not read --device-info {args.device_info}: {exc}")
            return 1
    else:
        device_info = recipes.local_probe()

    print(setup_prompt.render_setup_prompt(device_info, getattr(args, "needs", None)))
    return 0


def _agent_rm(registry: AgentRegistry, name: str, drop_data: bool) -> int:
    try:
        registry.delete_agent(name, drop_data=drop_data)
    except AgentNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2
    if drop_data:
        print(f"Removed agent {name!r} and deleted its index files.", flush=True)
    else:
        print(f"Removed agent {name!r}. Index files preserved (use --drop-data to delete).", flush=True)
    print(f"Registry: {registry.registry_path}", flush=True)
    return 0


_RESOLUTION_BY_ACTION = {
    "accept": "accepted",
    "reject": "rejected",
    "modify": "modified",
}


def _review_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd review`` subcommand."""
    import asyncio
    from pathlib import Path
    from .pending_decisions import PendingDecisionsStore

    kg_path = Path(args.data_dir) / "knowledge-graph.db"
    if not kg_path.exists():
        print(f"error: knowledge-graph.db not found at {kg_path}", file=sys.stderr)
        print("  Run `python -m taosmd.auto_setup` first.", file=sys.stderr)
        return 2

    async def _run() -> int:
        store = PendingDecisionsStore(db_path=kg_path)
        await store.init()
        try:
            if args.resolve_id is not None:
                return await _review_resolve_single(store, args, kg_path)
            return await _review_browse(store, args, kg_path)
        finally:
            await store.close()

    return asyncio.run(_run())


async def _review_resolve_single(
    store, args: argparse.Namespace, kg_path,
) -> int:
    if args.action is None:
        print("error: --resolve requires --action {accept|reject|modify}", file=sys.stderr)
        return 2
    resolution = _RESOLUTION_BY_ACTION[args.action]
    decision = await store.get(args.resolve_id)
    if decision is None:
        print(f"error: no pending decision with id {args.resolve_id!r}", file=sys.stderr)
        return 2

    # Apply the KG mutation that the resolution implies. The store records
    # the resolution either way; if the KG mutation fails the user sees the
    # error and can retry.
    if resolution == "accepted" and decision["suggested_action"] == "invalidate_old_add_new":
        from .knowledge_graph import TemporalKnowledgeGraph
        kg = TemporalKnowledgeGraph(db_path=kg_path)
        await kg.init()
        try:
            for old_id in decision["old_triple_ids"]:
                await kg.invalidate(old_id)
            await kg.add_triple(
                subject=decision["subject"],
                predicate=decision["predicate"],
                obj=decision["new_object"],
                confidence=decision["new_triple_confidence"],
                source=decision["source"],
            )
        finally:
            await kg.close()

    ok = await store.resolve(args.resolve_id, resolution=resolution, note=args.note)
    if not ok:
        print(f"error: decision {args.resolve_id} was already resolved", file=sys.stderr)
        return 1
    print(f"Decision {args.resolve_id} -> {resolution}")
    return 0


async def _review_browse(
    store, args: argparse.Namespace, kg_path,
) -> int:
    pending = await store.list_pending(subject=args.subject, limit=args.limit)

    if args.review_json:
        print(json.dumps(pending, indent=2))
        return 0

    if not pending:
        print("No pending decisions. KG is in sync.")
        return 0

    if args.review_list:
        for d in pending:
            print(_format_decision_short(d))
        print(f"\n{len(pending)} pending decision(s). Run `taosmd review` without --list to resolve interactively.")
        return 0

    # Interactive mode
    print(f"{len(pending)} pending decision(s). Press y to accept, n to reject, "
          "s to skip, q to quit, ? for help.\n")
    accepted = rejected = skipped = 0
    for i, decision in enumerate(pending, 1):
        print(f"--- Decision {i}/{len(pending)} (id: {decision['id']}) ---")
        print(_format_decision_full(decision))
        while True:
            resp = input("\n[y]es accept / [n]o reject / [s]kip / [q]uit / [?] help: ").strip().lower()
            if resp in {"y", "n", "s", "q", "?"}:
                break
            print("  Please enter y, n, s, q, or ?")
        if resp == "?":
            print(_review_help())
            continue
        if resp == "q":
            break
        if resp == "s":
            skipped += 1
            continue
        note = input("  Note (optional, ENTER to skip): ").strip()
        action = "accept" if resp == "y" else "reject"
        sub_args = argparse.Namespace(
            data_dir=args.data_dir,
            resolve_id=decision["id"],
            action=action,
            note=note,
        )
        rc = await _review_resolve_single(store, sub_args, kg_path)
        if rc == 0:
            if resp == "y":
                accepted += 1
            else:
                rejected += 1
        print()

    print(f"Done. Accepted: {accepted}, Rejected: {rejected}, Skipped: {skipped}.")
    return 0


def _format_decision_short(d: dict) -> str:
    return (
        f"  {d['id']}  {d['kind']:<25}  "
        f"{d['subject']} {d['predicate']} -> {d['new_object']!r}"
    )


def _format_decision_full(d: dict) -> str:
    created = datetime.fromtimestamp(d["created_at"], tz=timezone.utc).isoformat(timespec="seconds")
    lines = [
        f"  Kind:        {d['kind']}",
        f"  Subject:     {d['subject']}",
        f"  Predicate:   {d['predicate']}",
        f"  New object:  {d['new_object']}",
        f"  Confidence:  {d['new_triple_confidence']:.2f}",
        f"  Detected:    {created}",
        f"  Source:      {d['source'] or '(none)'}",
    ]
    if d.get("evidence"):
        lines.append(f"  Evidence:    {d['evidence']}")
    if d.get("old_triple_ids"):
        lines.append(f"  Conflicts with: {len(d['old_triple_ids'])} existing triple(s)")
    lines.append(f"  Suggested:   {d['suggested_action']}")
    return "\n".join(lines)


def _review_help() -> str:
    return (
        "\n  y (accept)  apply the suggested action: invalidate the old triple(s),\n"
        "              write the new one with the recorded confidence.\n"
        "  n (reject)  leave the KG alone. The new claim is recorded as rejected\n"
        "              so it doesn't re-queue.\n"
        "  s (skip)    decide later; the decision stays in the queue.\n"
        "  q (quit)    stop reviewing. Anything you already accepted/rejected\n"
        "              stays applied.\n"
    )


def _fmt_task_line(t: dict) -> str:
    """Format a single task as one line of output."""
    extra = ""
    if t.get("assignee"):
        extra += f" @{t['assignee']}"
    if t.get("priority"):
        extra += f" p{t['priority']}"
    status = t.get("status", "open")
    return f"[{t['id']}] ({status}) {t['title']}{extra}"


def _tasks_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd tasks`` subcommand group."""
    import asyncio  # noqa: PLC0415

    from . import service  # noqa: PLC0415

    data_dir = args.data_dir

    if args.tasks_cmd == "add":
        task = asyncio.run(
            service.task_create(
                args.title,
                body=args.body,
                project=args.project,
                assignee=args.assignee,
                priority=args.priority,
                depends_on=args.depends_on,
                created_by=args.created_by,
                data_dir=data_dir,
            )
        )
        print(_fmt_task_line(task))
        return 0

    if args.tasks_cmd == "list":
        tasks = asyncio.run(
            service.task_list(
                status=args.status,
                project=args.project,
                assignee=args.assignee,
                limit=args.limit,
                data_dir=data_dir,
            )
        )
        if not tasks:
            print("No tasks found.")
            return 0
        for t in tasks:
            print(_fmt_task_line(t))
        return 0

    if args.tasks_cmd == "ready":
        tasks = asyncio.run(
            service.task_ready(
                project=args.project,
                assignee=args.assignee,
                limit=args.limit,
                data_dir=data_dir,
            )
        )
        if not tasks:
            print("No ready tasks.")
            return 0
        for t in tasks:
            print(_fmt_task_line(t))
        return 0

    if args.tasks_cmd == "prime":
        result = asyncio.run(
            service.task_prime(
                project=args.project,
                assignee=args.assignee,
                data_dir=data_dir,
            )
        )
        print(result["text"])
        return 0

    if args.tasks_cmd == "start":
        opts: dict = {"status": "in_progress"}
        if getattr(args, "assignee", None):
            opts["assignee"] = args.assignee
        try:
            task = asyncio.run(
                service.task_update(args.task_id, data_dir=data_dir, **opts)
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(_fmt_task_line(task))
        return 0

    if args.tasks_cmd == "close":
        try:
            task = asyncio.run(
                service.task_update(args.task_id, status="closed", data_dir=data_dir)
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(_fmt_task_line(task))
        return 0

    if args.tasks_cmd == "block":
        try:
            edge = asyncio.run(
                service.task_add_edge(
                    args.blocker_id, args.task_id, "blocks", "cli",
                    data_dir=data_dir,
                )
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"edge: {edge['from_id']} --[blocks]--> {edge['to_id']}")
        return 0

    return 1


def _projects_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd projects`` and ``taosmd shelves``: project-scoped discovery."""
    import asyncio  # noqa: PLC0415

    from . import service  # noqa: PLC0415

    data_dir = args.data_dir
    if args.cmd == "projects":
        projects = asyncio.run(service.list_projects(data_dir=data_dir))
        if not projects:
            print("No project-tagged memories found.")
            return 0
        for p in projects:
            agents = ", ".join(sorted(p.get("agents", [])))
            print(
                f"{p['project_id']:<14} agents=[{agents}]  "
                f"last_ingest={int(p.get('last_ingest') or 0)}"
            )
        return 0

    # shelves
    shelves = asyncio.run(service.list_shelves(project=args.project, data_dir=data_dir))
    if not shelves:
        print(f"No shelves found for project {args.project!r}.")
        return 0
    for s in shelves:
        print(
            f"{s['agent']:<24} facts={s['facts']}  "
            f"last_ingest={int(s.get('last_ingest') or 0)}"
        )
    return 0


def _collections_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd collections``: collection lifecycle + access control."""
    import asyncio  # noqa: PLC0415

    from . import service  # noqa: PLC0415
    from .collections import CollectionNotFoundError  # noqa: PLC0415

    data_dir = args.data_dir

    def _claims(stats: dict) -> str:
        n = stats.get("claim_failures")
        return f" claim_failures={n}" if n else ""

    def _fmt(col: dict) -> str:
        stats = col.get("stats") or {}
        chunks = stats.get("chunks_ingested", 0)
        return (
            f"{col['id']}  {col['status']:<9} kind={col['kind']:<8} "
            f"name={col['name']!r} files={stats.get('files_total', 0)} "
            f"chunks={chunks}{_claims(stats)} grants={len(col.get('grants') or [])}"
        )

    try:
        if args.collections_cmd == "list":
            cols = asyncio.run(
                service.collections_list(project=args.project, data_dir=data_dir)
            )
            if not cols:
                print("No collections. Create one with `taosmd collections create`.")
                return 0
            for col in cols:
                print(_fmt(col))
            return 0

        if args.collections_cmd == "create":
            col = asyncio.run(
                service.collections_create(
                    name=args.name, kind=args.kind, source_path=args.source,
                    embedder=args.embedder, data_dir=data_dir,
                )
            )
            print(_fmt(col))
            return 0

        if args.collections_cmd == "index":
            # The CLI runs the walk synchronously (unlike the HTTP 202 path)
            # so the caller sees the final stats on exit.
            asyncio.run(
                service.collections_index_start(args.collection_id, data_dir=data_dir)
            )
            stats = asyncio.run(
                service.collections_index_run(args.collection_id, data_dir=data_dir)
            )
            print(
                f"{args.collection_id}: files_indexed={stats['files_indexed']} "
                f"unchanged={stats['files_unchanged']} deleted={stats['files_deleted']} "
                f"emptied={stats['files_emptied']} "
                f"chunks_ingested={stats['chunks_ingested']}{_claims(stats)} "
                f"superseded={stats['chunks_superseded']} errors={len(stats['errors'])}"
            )
            if stats.get("degraded"):
                print(
                    "warning: embedder unavailable for some chunks; content is "
                    "archived but not searchable until reconcile",
                    file=sys.stderr,
                )
            return 0

        if args.collections_cmd in ("link", "unlink"):
            fn = (
                service.collections_link
                if args.collections_cmd == "link"
                else service.collections_unlink
            )
            col = asyncio.run(
                fn(args.collection_id, args.link_type, args.ext_id, data_dir=data_dir)
            )
            links = ", ".join(f"{ln['type']}:{ln['id']}" for ln in col["links"]) or "(none)"
            print(f"{col['id']} links: {links}")
            return 0

        if args.collections_cmd == "grant":
            col = asyncio.run(
                service.collections_grant(args.collection_id, args.agent, data_dir=data_dir)
            )
            print(f"{col['id']} grants: {', '.join(col['grants']) or '(none)'}")
            return 0

        if args.collections_cmd == "revoke":
            col = asyncio.run(
                service.collections_revoke(args.collection_id, args.agent, data_dir=data_dir)
            )
            revoked = col.pop("revoked", False)
            if not revoked:
                print(f"noop: no grant matched for {args.agent}", file=sys.stderr)
                return 1
            print(f"{col['id']} grants: {', '.join(col['grants']) or '(none)'}")
            return 0
    except CollectionNotFoundError as exc:
        # KeyError str() wraps the message in quotes; unwrap for readability.
        print(f"error: {exc.args[0] if exc.args else exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 1


def _supersede_cmd(args) -> int:
    import asyncio  # noqa: PLC0415
    import json as _json  # noqa: PLC0415
    from datetime import datetime  # noqa: PLC0415
    from . import service  # noqa: PLC0415
    from .vector_memory import SupersedeRefused  # noqa: PLC0415

    modes = [bool(args.match), args.list_hidden, args.restore is not None,
             args.restore_all]
    if sum(modes) != 1:
        print("error: give exactly one of --match, --list-hidden, --restore, "
              "--restore-all", file=sys.stderr)
        return 2

    if args.list_hidden:
        rows = asyncio.run(service.list_hidden(agent=args.agent, data_dir=args.data_dir))
        if args.json:
            print(_json.dumps(rows, indent=2))
        else:
            for r in rows:
                when = datetime.fromtimestamp(r["valid_to"]).isoformat(timespec="seconds")
                text = r["text"].replace("\n", " ")
                print(f"{r['id']}\t{r['agent'] or '-'}\t{when}\t{r['reason']}\t{text}")
            if not rows:
                print("no hidden rows")
        return 0

    if args.restore is not None or args.restore_all:
        if args.restore_all and not args.since:
            print("error: --restore-all requires --since <ISO date>", file=sys.stderr)
            return 2
        try:
            result = asyncio.run(service.restore_hidden(
                args.restore, since=None if args.restore else args.since,
                agent=args.agent, data_dir=args.data_dir))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"restored {result['restored']} row(s)")
        if result["same_words_hidden"]:
            print("same words, still hidden: " + " ".join(map(str, result["same_words_hidden"])))
        return 0

    if not args.agent and not args.force:
        print("error: --match needs --agent (or --force for a store-wide match)",
              file=sys.stderr)
        return 2
    try:
        result = asyncio.run(service.supersede(
            args.match, agent=args.agent, force=args.force, data_dir=args.data_dir))
    except SupersedeRefused as exc:
        print(f"error: refused: {exc}", file=sys.stderr)
        return 2
    print(f"superseded {result['superseded']} chunk(s) matching {result['match']!r}")
    return 0


_UNCLEAR_HIDDEN = (
    "{} turn(s) have the same words as a memory hidden by an early version and were "
    "left out of vector search. They are still in the archive. See `taosmd supersede "
    "--list-hidden`; restore the hidden row, then run reindex again."
)

_ADDED_HIDDEN = (
    "{n} missing turn(s) were added as hidden rows, because the same words were hidden "
    "after them. See `taosmd supersede --list-hidden --agent {agent}`; `taosmd supersede "
    "--restore ID` shows one again."
)


def _reconcile_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd reconcile``: compare archive to vector store and repair gaps."""
    import asyncio  # noqa: PLC0415

    from . import service  # noqa: PLC0415
    from .agents import AgentRegistry  # noqa: PLC0415

    repair = not args.check
    data_dir = args.data_dir

    agent_names: list[str]
    if args.agent:
        agent_names = [args.agent]
    else:
        # Reconcile all registered agents.
        registry = AgentRegistry(data_dir)
        agent_names = [a["name"] for a in registry.list_agents()]
        if not agent_names:
            print("No registered agents found.")
            return 0

    any_missing = False
    exit_code = 0
    for agent in agent_names:
        result = asyncio.run(service.reconcile(agent=agent, data_dir=data_dir, repair=repair))
        mode = "check" if not repair else "repair"
        if result["checked_ok"]:
            status = "ok"
        else:
            status = "MISSING" if result["missing"] else "UNCLEAR"
        readded_col = f"  re-added={result['readded']}" if repair else ""
        print(
            f"[{mode}] {result['agent']:<24} "
            f"archive={result['archive_turns']}  "
            f"vector={result['vector_entries']}  "
            f"missing={result['missing']}  "
            f"{status}"
            f"{readded_col}"
            f"  claims_unchecked={'unknown' if result['claims_unchecked'] is None else result['claims_unchecked']}"
            f"  claims_restored={result['claims_restored']}"
        )
        if result.get("claim_failures"):
            print(f"  claim_failures={result['claim_failures']}")
        other_length = result.get("other_length")
        vectors_off = result.get("vectors") == "off"
        if vectors_off:
            print(
                f"  {result['agent']} vectors are off; the vectors of another embedder could not be counted."
            )
        elif result.get("other_length") or result.get("unfinished"):
            print(
                f"  {result['agent']} needs `taosmd reindex --agent {result['agent']}`: "
                + (
                    f"{other_length} vector(s) are from another embedder"
                    if other_length
                    else "an earlier reindex did not finish"
                )
            )
        if result.get("added_hidden"):
            print("  " + _ADDED_HIDDEN.format(n=result["added_hidden"], agent=agent))
        if result["unclear_hidden"]:
            print("  " + _UNCLEAR_HIDDEN.format(result["unclear_hidden"]))
        if result["missing"]:
            any_missing = True
        if not repair:
            # --check: exit 1 when missing > 0, other_length > 0, unfinished,
            # or vectors are off. Only unclear turns: exit 0.
            agent_bad = (
                result["missing"] > 0
                or (other_length is not None and other_length > 0)
                or result.get("unfinished")
                or vectors_off
            )
            if agent_bad:
                exit_code = 1
        else:
            # without --check: exit 1 when readded + added_hidden < missing,
            # or vectors are off. Hidden rows count as repaired.
            came_back = result.get("readded", 0) + result.get("added_hidden", 0)
            if came_back < result["missing"]:
                print(
                    f"  {came_back} of {result['missing']} missing turn(s) came back; run it again."
                )
            if came_back < result["missing"] or vectors_off:
                exit_code = 1

    if any_missing and not repair:
        print(
            "\nhint: run without --check to repair, "
            "or `taosmd reconcile` to re-add missing entries."
        )
    return exit_code


def _migrate_probe(data_dir, as_json: bool) -> int:
    """Print the read-only store format probe; the exit code is its overall state."""
    from . import store_probe  # noqa: PLC0415

    report = store_probe.probe_store(data_dir)
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"data dir: {report.data_dir}")
        print(f"state: {report.state.value} (exit {report.exit_code})")
        width = max((len(d.db) for d in report.databases), default=0)
        for d in report.databases:
            version = "-" if d.user_version is None else str(d.user_version)
            latest = "-" if d.latest is None else str(d.latest)
            line = f"  {d.db:<{width}}  {d.state.value:<11} version {version:>3} of {latest:<3}"
            if d.reason:
                line += f"  {d.reason}"
            print(line)
    return report.exit_code


def _migrate_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd migrate``: report or apply pending schema migrations.

    ``--status`` prints each database's ``user_version`` against the latest
    known version. ``--check`` is the deploy pre-flight: it changes nothing and
    exits non-zero when any database has pending work, so a rollout can refuse
    to start against a store it would silently need to upgrade.

    ``--import-legacy SRC`` copy-verifies a legacy 0.4 ``./data`` tree into
    the data dir. It is a dry run unless ``--apply`` is also given; the source
    is never modified, moved, or deleted.
    """
    from . import migrations  # noqa: PLC0415

    if args.import_legacy:
        if args.probe or args.check:
            bad = "--probe" if args.probe else "--check"
            print(
                f"error: {bad} cannot be combined with --import-legacy; "
                f"import-legacy is a copy-then-verify command (dry run by "
                f"default, or --apply to copy). Use --probe/--check without "
                f"--import-legacy to inspect the data dir.",
                file=sys.stderr,
            )
            return 2
        from .legacy_import import legacy_import  # noqa: PLC0415

        return legacy_import(
            Path(args.import_legacy), Path(args.data_dir), apply=args.apply
        )

    data_dir = args.data_dir
    if getattr(args, "convert_vectors", False):
        return _convert_vectors_cmd(args)
    if args.probe:
        return _migrate_probe(data_dir, args.json)
    rows = migrations.status_all(data_dir)

    if args.status or args.check:
        if args.json:
            print(json.dumps({"data_dir": str(data_dir), "databases": rows}, indent=2))
        else:
            print(f"data dir: {data_dir}")
            width = max(len(r["db"]) for r in rows)
            for r in rows:
                if not r["exists"]:
                    state = "absent"
                    version = "-"
                else:
                    state = "current" if r["current"] else "PENDING"
                    version = str(r["user_version"])
                line = f"  {r['db']:<{width}}  version {version:>3}  of {r['latest']:<3} {state}"
                if r["exists"] and r["pending"]:
                    line += "  apply: " + ", ".join(r["pending"])
                elif r["exists"] and not r["current"]:
                    # Unstamped but the schema is already there: the runner
                    # will stamp it and execute nothing.
                    line += f"  stamp only, schema already at {r['detected_baseline']}"
                if r["exists"] and r.get("conversion"):
                    line += f"  convert: {r['conversion']}"
                print(line)
        if args.check:
            pending = [r for r in rows if r["exists"] and not r["current"]]
            convert = [r for r in pending if r.get("conversion")]
            if pending:
                if not args.json:
                    # The JSON payload already carries the pending state; a
                    # trailing plain-text line would corrupt the stream for
                    # anything piping this into jq.
                    if len(convert) < len(pending):
                        print(
                            f"{len(pending) - len(convert)} database(s) have "
                            "pending migrations; run `taosmd migrate` to apply them."
                        )
                    if convert:
                        print(
                            "the vector store needs the float32 conversion; "
                            "run `taosmd migrate --convert-vectors` "
                            "(`taosmd migrate` does not convert it)."
                        )
                return 1
        return 0

    results = migrations.migrate_all(data_dir)
    if not results:
        print(f"no databases found in {data_dir}; nothing to migrate")
        return 0
    for res in results:
        if res.applied:
            print(
                f"  {res.db}: {res.from_version} -> {res.to_version} "
                f"({', '.join(res.applied)})"
            )
        elif res.stamped_baseline:
            print(
                f"  {res.db}: stamped existing schema at version "
                f"{res.to_version} (nothing re-applied)"
            )
        else:
            print(f"  {res.db}: already at version {res.to_version}")
    return 0


def _convert_vectors_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd migrate --convert-vectors``: guarded float32 conversion.

    Exit codes: 0 converted or already current, 2 refused (nothing touched),
    3 unknown or newer store format, 4 failed and restored, 1 unexpected.
    """
    from pathlib import Path  # noqa: PLC0415

    from .store_convert import convert_dense_store  # noqa: PLC0415

    if args.status or args.check or args.probe:
        print(
            "--convert-vectors cannot be combined with --status, --check or --probe "
            "(they are read-only; nothing was changed)",
            file=sys.stderr,
        )
        return 2
    db_path = Path(args.data_dir) / "vector-memory.db"
    result = convert_dense_store(db_path)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.message)
        if result.backup_path:
            print(f"backup: {result.backup_path}")
        for rid, reason in result.malformed:
            print(f"  left unchanged: row {rid}: {reason}")
    return result.exit_code


def _reindex_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd reindex``: rebuild an agent's vector store from the archive.

    Clears the agent's vector rows and re-adds every archive turn, which
    re-embeds each under the CURRENTLY configured embedder. Used to cut an agent
    over to a new embedder (e.g. arctic-embed-s); the zero-loss archive is the
    source of truth so reindex is safe to re-run.
    """
    import asyncio  # noqa: PLC0415

    from . import service  # noqa: PLC0415
    from .agents import AgentRegistry  # noqa: PLC0415

    check = args.check
    data_dir = args.data_dir

    print(
        "note: reindex clears the agent's vector rows and rebuilds them from the "
        "zero-loss archive under the CURRENTLY configured embedder. Set "
        "vector_memory.embed_model to the target embedder (e.g. arctic-embed-s) "
        "and stop other taOSmd processes BEFORE running. Hidden memories stay "
        "hidden. If it is cut short, run it again."
    )

    agent_names: list[str]
    if args.agent:
        agent_names = [args.agent]
    else:
        # Reindex all registered agents.
        registry = AgentRegistry(data_dir)
        agent_names = [a["name"] for a in registry.list_agents()]
        if not agent_names:
            print("No registered agents found.")
            return 0

    from .vector_memory import StoreModeMismatch  # noqa: PLC0415

    exit_code = 0
    any_mismatch = False
    for agent in agent_names:
        try:
            result = asyncio.run(
                service.reindex(agent=agent, data_dir=data_dir, check=check)
            )
        except StoreModeMismatch as exc:
            print(f"[reindex] {agent:<24} REFUSED: {exc}", file=sys.stderr)
            any_mismatch = True
            continue
        mode = "check" if check else "reindex"
        # Running it again cannot change what is left out as unclear.
        unclear = result["unclear_hidden"]
        overtaken = result.get("overtaken", False)
        only_unclear = bool(unclear) and not result["failed"] and not overtaken and (
            not check or (result["missing"] == 0 and result["unclear_hidden"] > 0)
        )
        status = "ok" if result["reindexed_ok"] else "UNCLEAR" if only_unclear else "MISMATCH"
        missing_col = f"  missing={result['missing']}" if check else ""
        print(
            f"[{mode}] {result['agent']:<24} "
            f"archive={result['archive_turns']}  "
            f"vector={result['vector_before']}  "
            f"cleared={result['cleared']}  "
            f"re-added={result['readded']}  "
            f"hidden={result.get('kept_hidden', 0)}{missing_col}  "
            f"{status}"
        )
        if result.get("claim_failures"):
            print(f"  claim_failures={result['claim_failures']}")
        if result.get("added_hidden"):
            print("  " + _ADDED_HIDDEN.format(n=result["added_hidden"], agent=agent))
        if unclear:
            print("  " + _UNCLEAR_HIDDEN.format(unclear))
        if overtaken:
            print(
                "  another reindex of this agent began meanwhile and is not finished. "
                "When it no longer runs, run this again."
            )
        if not result["reindexed_ok"] and not only_unclear:
            any_mismatch = True
        if check and status == "MISMATCH":
            exit_code = 1

    if check:
        print("\nhint: run without --check to clear and rebuild the vector store.")
        return exit_code
    return 1 if any_mismatch else 0


def _claims_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd claims`` subcommand group."""
    import asyncio  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from .claims.store import ClaimStore  # noqa: PLC0415

    if args.claims_cmd == "status":
        store = ClaimStore(db_path=Path(args.data_dir) / "claims.db")
        rate = asyncio.run(_claims_rate(store))
        checked = sum(
            rate.get(s, 0) for s in ("supported", "partial", "unsupported", "contradicted")
        )
        hall_rate = rate.get("hallucination_rate", 0.0)
        by_ext = rate.get("by_extractor", {})
        ext_part = ""
        if by_ext:
            ext_part = "  by_extractor=[" + ", ".join(
                f"{k}:{v}" for k, v in sorted(by_ext.items())
            ) + "]"
        print(
            f"claims: unverified={rate.get('unverified', 0)}"
            f"  supported={rate.get('supported', 0)}"
            f"  partial={rate.get('partial', 0)}"
            f"  unsupported={rate.get('unsupported', 0)}"
            f"  contradicted={rate.get('contradicted', 0)}"
            f"  checked={checked}"
            f"  hallucination_rate={hall_rate:.3f}"
            f"{ext_part}"
        )
        return 0

    return 1


async def _claims_rate(store) -> dict:
    await store.init()
    try:
        return await store.rate()
    finally:
        await store.close()


def _verify_cmd(args: argparse.Namespace) -> int:
    """Handle ``taosmd verify``: run a verification pass over unverified claims."""
    import asyncio  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import httpx  # noqa: PLC0415

    from .archive import ArchiveStore  # noqa: PLC0415
    from .claims.store import ClaimStore  # noqa: PLC0415
    from .claims.verifier import LocalEntailmentVerifier  # noqa: PLC0415
    from .claims.verify_pass import verify_pass  # noqa: PLC0415
    from .config import get_llm_endpoint  # noqa: PLC0415

    data_dir = Path(args.data_dir)

    from . import generator_profiles as _gp  # noqa: PLC0415

    # The --model default resolves at run time from the config "verify" role so
    # a config override (set_model_role("verify", ...)) wins over the shipped
    # default; an explicit --model still takes precedence.
    if args.model is None:
        args.model = _gp.resolve_model(
            "verify", fallback=_gp.resolve_role_default("verify"), data_dir=args.data_dir,
        )

    async def _run() -> int:
        store = ClaimStore(db_path=data_dir / "claims.db")
        await store.init()
        archive = ArchiveStore(
            archive_dir=data_dir / "archive",
            index_path=data_dir / "archive-index.db",
        )
        await archive.init()
        try:
            fetch_spans = await _fetch_spans(archive)
            endpoint = get_llm_endpoint(data_dir)
            # Explicit --ollama-url overrides the configured endpoint URL
            url = args.ollama_url if getattr(args, "ollama_url_explicit", False) else endpoint["url"]
            with httpx.Client() as client:
                verifier = LocalEntailmentVerifier(
                    client=client,
                    ollama_url=url,
                    model=args.model,
                    backend=endpoint["backend"],
                )
                n = await verify_pass(store, verifier, fetch_spans, batch=args.batch)
            rate = await store.rate()
        finally:
            await store.close()
            await archive.close()
        hall_rate = rate.get("hallucination_rate", 0.0)
        print(
            f"verified {n} claims;"
            f" rate: hallucination_rate={hall_rate:.3f}"
            f"  supported={rate.get('supported', 0)}"
            f"  partial={rate.get('partial', 0)}"
            f"  unsupported={rate.get('unsupported', 0)}"
            f"  contradicted={rate.get('contradicted', 0)}"
            f"  unverified={rate.get('unverified', 0)}"
        )
        return 0

    return asyncio.run(_run())


async def _fetch_spans(archive):
    async def fetch(span_ids: list[int]) -> list[str]:
        out = []
        for sid in span_ids:
            ev = await archive.get_event(sid)
            if not ev:
                continue
            data = ev.get("data") or {}
            txt = (data.get("content") if isinstance(data, dict) else None) or ev.get("summary") or ""
            if txt:
                out.append(txt)
        return out
    return fetch


class _ExplicitStore(argparse.Action):
    """Store the value and record that the flag was typed, so an explicit
    value equal to the default still overrides config."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, self.dest + "_explicit", True)


def _build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level argument parser.

    Extracted from ``main()`` so tests can parse args without executing handlers.
    ``main()`` calls this then dispatches based on the parsed result.
    """
    parser = argparse.ArgumentParser(prog="taosmd")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to the taosmd data directory "
             "(default: $TAOSMD_DATA_DIR, else ~/.taosmd)",
    )
    parser.add_argument(
        "--server",
        default=None,
        metavar="URL",
        help="Remote taOSmd server URL (overrides TAOSMD_SERVER_URL and config.json for this invocation)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    agent = sub.add_parser("agent", help="Manage registered agents")
    agent_sub = agent.add_subparsers(dest="agent_cmd", required=True)

    list_p = agent_sub.add_parser("list", help="List all registered agents")
    list_p.add_argument("--json", action="store_true", help="Output as JSON")

    add_p = agent_sub.add_parser("add", help="Register a new agent")
    add_p.add_argument("name")
    add_p.add_argument("--display-name", default="", help="Human-readable name (defaults to name)")
    add_p.add_argument("--clobber", action="store_true", help="Overwrite an existing record")

    rm_p = agent_sub.add_parser("rm", help="Remove a registered agent")
    rm_p.add_argument("name")
    rm_p.add_argument("--drop-data", action="store_true", help="Also delete the agent's index files")

    # ----- librarian subcommands -------------------------------------------
    lib_p = sub.add_parser("librarian", help="Per-agent librarian (LLM enrichment) controls")
    lib_sub = lib_p.add_subparsers(dest="librarian_cmd", required=True)

    show_p = lib_sub.add_parser("show", help="Show an agent's librarian config")
    show_p.add_argument("name")
    show_p.add_argument("--json", action="store_true")

    set_p = lib_sub.add_parser("set", help="Patch an agent's librarian config")
    set_p.add_argument("name")
    set_p.add_argument(
        "--on", dest="enabled_on", action="store_true",
        help="Master switch ON (LLM enrichment runs)",
    )
    set_p.add_argument(
        "--off", dest="enabled_off", action="store_true",
        help="Master switch OFF (only verbatim archive + vector + keyword)",
    )
    set_p.add_argument(
        "--enable", action="append", default=[], metavar="TASK",
        help=f"Enable a specific task. Repeat for multiple. Tasks: {', '.join(LIBRARIAN_TASKS)}",
    )
    set_p.add_argument(
        "--disable", action="append", default=[], metavar="TASK",
        help="Disable a specific task. Repeat for multiple.",
    )
    set_p.add_argument(
        "--fanout",
        choices=list(FANOUT_LEVELS),
        default=None,
        metavar="LEVEL",
        help=(
            "Fan-out retrieval level: off (K=1), low (K=3), med (K=10), high (K=20). "
            "Low is safe on Pi-class hardware; high suits GPU workers with large context."
        ),
    )
    set_p.add_argument(
        "--auto-scale",
        dest="fanout_auto_scale",
        choices=["on", "off"],
        default=None,
        metavar="on|off",
        help=(
            "Auto-scale fanout tier on workers with GPU + TurboQuant + ≥12 GB VRAM. "
            "When on, low→med and med→high automatically on capable workers."
        ),
    )

    # ----- memory-model subcommand (system-wide model) ------------------
    mm_p = sub.add_parser(
        "memory-model",
        help="Get/set the system-wide memory (Librarian) model",
    )
    mm_sub = mm_p.add_subparsers(dest="memory_model_cmd", required=True)

    mm_sub.add_parser("get", help="Print the current memory model (or '(default)')")

    mm_set_p = mm_sub.add_parser("set", help="Set or clear the memory model")
    mm_set_p.add_argument(
        "--model", default=None,
        help="provider:model string (e.g. ollama:qwen3:4b)",
    )
    mm_set_p.add_argument(
        "--clear", action="store_true",
        help="Unset the memory model (revert to default)",
    )

    # ----- generator-profile subcommand ---------------------------------
    gp_p = sub.add_parser("generator-profile", help="select the answer generator by workload")
    gp_sub = gp_p.add_subparsers(dest="generator_profile_cmd", required=True)
    gp_sub.add_parser("list", help="list profiles and mark the active one")
    gp_show = gp_sub.add_parser("show", help="show a profile's per-tier models")
    gp_show.add_argument("profile_id")
    gp_set = gp_sub.add_parser("set", help="set the active profile")
    gp_set.add_argument("profile_id")
    gp_set.add_argument("--agent", default=None, help="set per-agent instead of global")

    # ----- review subcommand (pending-decisions queue) -------------------
    review_p = sub.add_parser(
        "review",
        help="Review pending KG-update decisions deferred by the nightly librarian",
    )
    review_p.add_argument(
        "--list", dest="review_list", action="store_true",
        help="Print pending decisions and exit (no interactive prompt)",
    )
    review_p.add_argument(
        "--json", dest="review_json", action="store_true",
        help="Output as JSON (implies --list)",
    )
    review_p.add_argument(
        "--limit", type=int, default=20,
        help="Max pending decisions to show / iterate over (default 20)",
    )
    review_p.add_argument(
        "--subject", default=None,
        help="Filter pending decisions to a specific subject entity",
    )
    review_p.add_argument(
        "--resolve", dest="resolve_id", default=None,
        help="Resolve a single decision by ID (non-interactive)",
    )
    review_p.add_argument(
        "--action", choices=["accept", "reject", "modify"], default=None,
        help="Resolution action when using --resolve",
    )
    review_p.add_argument(
        "--note", default="",
        help="Free-form note attached to the resolution",
    )

    # ----- supersede subcommand (retire stale chunks from vector recall) -
    supersede_p = sub.add_parser(
        "supersede",
        help="Soft-hide one agent's vector chunk(s) whose text contains --match "
             "from active recall, or list/restore hidden rows (zero-loss: raw "
             "rows are retained, only excluded from search)",
    )
    supersede_p.add_argument(
        "--agent", default=None,
        help="Agent scope: required with --match; filters --list-hidden and --restore-all",
    )
    supersede_p.add_argument(
        "--match", default=None,
        help="Substring (12+ characters); that agent's active chunks containing it "
             "are superseded. Refused if it matches more than 20 rows",
    )
    supersede_p.add_argument(
        "--force", action="store_true",
        help="Override the guards: allow a short needle, more than 20 matches, "
             "or no --agent (store-wide)",
    )
    supersede_p.add_argument(
        "--list-hidden", action="store_true",
        help="List hidden rows (id, agent, text, valid_to, reason)",
    )
    supersede_p.add_argument(
        "--json", action="store_true", help="With --list-hidden: print JSON",
    )
    supersede_p.add_argument(
        "--restore", type=int, nargs="+", metavar="ID", default=None,
        help="Make the given hidden row id(s) visible again",
    )
    supersede_p.add_argument(
        "--restore-all", action="store_true",
        help="Restore every row hidden since --since (optionally only --agent)",
    )
    supersede_p.add_argument(
        "--since", default=None, help="ISO date for --restore-all (naive = UTC)",
    )

    # ----- config subcommand (server URL + token + show) ----------------
    cfg_p = sub.add_parser(
        "config",
        help="Get/set connection config (remote server URL, bearer token, memory model)",
    )
    cfg_sub = cfg_p.add_subparsers(dest="config_cmd", required=True)

    # config set-server
    ss_p = cfg_sub.add_parser("set-server", help="Set or clear the remote server URL")
    ss_p.add_argument(
        "url", nargs="?", default=None,
        help="Base URL of the remote taOSmd server, e.g. http://pi.local:7900",
    )
    ss_p.add_argument("--clear", action="store_true", help="Unset the server URL (revert to local mode)")

    # config set-token
    st_p = cfg_sub.add_parser("set-token", help="Set or clear the remote server bearer token")
    st_p.add_argument(
        "token", nargs="?", default=None,
        help="Bearer token for the remote server. Stored in config.json; "
             "use TAOSMD_TOKEN env var to avoid on-disk storage.",
    )
    st_p.add_argument("--clear", action="store_true", help="Unset the token")

    # config set-admin-token
    sat_p = cfg_sub.add_parser(
        "set-admin-token",
        help="Set or clear the admin bearer token (gates admin ops only, #154)",
    )
    sat_p.add_argument(
        "token", nargs="?", default=None,
        help="Bearer token for the admin surface. Distinct from the server "
             "token: gating admin with this leaves data/A2A endpoints open. "
             "Stored in config.json; use TAOSMD_ADMIN_TOKEN env var to avoid "
             "on-disk storage.",
    )
    sat_p.add_argument("--clear", action="store_true", help="Unset the admin token")

    # config show
    cfg_sub.add_parser("show", help="Print the resolved server_url and whether a token is set")

    # ----- install-skill subcommand ------------------------------------
    install_skill_p = sub.add_parser(
        "install-skill",
        help="Copy the taosmd-a2a Claude skill into ~/.claude/skills/taosmd-a2a/",
    )
    install_skill_p.add_argument(
        "--force", action="store_true",
        help="Overwrite an existing installation",
    )

    # ----- setup-prompt subcommand ------------------------------------
    setup_prompt_p = sub.add_parser(
        "setup-prompt",
        help="Print a hardware-tailored agent prompt for installing taOSmd",
    )
    setup_prompt_p.add_argument(
        "--device-info", metavar="FILE", default=None,
        help="Read device_info JSON from FILE instead of probing (for tests / "
             "generating a prompt for a different machine)",
    )
    setup_prompt_p.add_argument(
        "--needs", default=None,
        help="A short note on the user's stated needs (e.g. 'audit trail'); "
             "leans the recommended profile",
    )

    # ----- a2a-poll subcommand ----------------------------------------
    a2a_poll_p = sub.add_parser(
        "a2a-poll",
        help="Fetch new A2A messages since the last poll (cron-friendly, updates state file)",
    )
    a2a_poll_p.add_argument(
        "--channel", required=True,
        help="Channel name to poll (e.g. the project channel name)",
    )
    a2a_poll_p.add_argument(
        "--server", default=None,
        help="Override the remote server URL for this poll (e.g. http://pi.local:7900). "
             "Defaults to TAOSMD_SERVER_URL or the configured server_url.",
    )
    a2a_poll_p.add_argument(
        "--state-file",
        dest="state_file",
        default="~/.taosmd/a2a-poll-state.json",
        help="JSON file that stores the last-seen message ID per channel "
             "(default: ~/.taosmd/a2a-poll-state.json)",
    )
    a2a_poll_p.add_argument(
        "--exclude", default=None,
        help="Skip messages from this sender (e.g. your own agent name)",
    )

    # ----- a2a-watch subcommand (realtime SSE stream) -------------------
    a2a_watch_p = sub.add_parser(
        "a2a-watch",
        help="Stream new A2A messages in realtime over SSE (one line each); "
             "wrap in a Monitor for instant in-session pickup",
    )
    a2a_watch_p.add_argument(
        "--channel", default=None,
        help="Channel name to watch. Omit (or pass 'all') to stream EVERY "
             "channel over one connection, auto-including new/renamed ones; "
             "each line is then prefixed with its (thread).",
    )
    a2a_watch_p.add_argument(
        "--server", default=None,
        help="Bus server URL (default: TAOSMD_SERVER_URL, configured server_url, "
             "else http://127.0.0.1:7900). Requires a running `taosmd serve`.",
    )
    a2a_watch_p.add_argument(
        "--exclude", default=None,
        help="Skip messages from this sender (e.g. your own agent name)",
    )
    a2a_watch_p.add_argument(
        "--count", type=int, default=0,
        help="Exit after printing N new messages (default 0 = run forever)",
    )

    # ----- a2a-bridge subcommand (exec-on-message dormant wake) ---------
    a2a_bridge_p = sub.add_parser(
        "a2a-bridge",
        help="Run a trigger command on each new A2A message (the message JSON "
             "is piped to the command's stdin); wakes a dormant local session",
    )
    a2a_bridge_p.add_argument(
        "--channel", default=None,
        help="Channel name to bridge. Omit (or pass 'all') to fire on messages "
             "from EVERY channel over one connection, auto-including new ones.",
    )
    a2a_bridge_p.add_argument(
        "--trigger", required=True,
        help="Shell command to run per new message; the message JSON is written "
             "to its stdin (a coalesced batch is a JSON array)",
    )
    a2a_bridge_p.add_argument(
        "--server", default=None,
        help="Bus server URL (default: TAOSMD_SERVER_URL, configured server_url, "
             "else http://127.0.0.1:7900). Requires a running `taosmd serve`.",
    )
    a2a_bridge_p.add_argument(
        "--exclude", default=None,
        help="Skip messages from this sender (e.g. your own agent name)",
    )
    a2a_bridge_p.add_argument(
        "--debounce", type=float, default=0.0,
        help="Delay and serialize trigger runs: a message within S seconds of "
             "the last spawn waits for the window to pass; each run receives "
             "a single message (default 0 = no delay)",
    )
    a2a_bridge_p.add_argument(
        "--max-concurrency", dest="max_concurrency", type=int, default=1,
        help="Max simultaneous trigger processes (default 1)",
    )
    a2a_bridge_p.add_argument(
        "--count", type=int, default=0,
        help="Exit after firing the trigger N times (default 0 = run forever)",
    )

    # ----- serve subcommand (local HTTP/REST API) -----------------------
    serve_p = sub.add_parser(
        "serve",
        help="Run the local HTTP/REST memory API (stdlib server, zero deps)",
    )
    serve_p.add_argument(
        "--host", default="127.0.0.1",
        help="Bind address (default 127.0.0.1, localhost-only). "
             "Use 0.0.0.0 to expose on the LAN, no auth, so gate it yourself.",
    )
    serve_p.add_argument(
        "--port", type=int, default=7900,
        help="Bind port (default 7900)",
    )
    serve_p.add_argument(
        "--serve-data-dir", dest="serve_data_dir", default=None,
        help="Data dir for served memory (default: $TAOSMD_DATA_DIR or ~/.taosmd)",
    )
    _svc = serve_p.add_mutually_exclusive_group()
    _svc.add_argument(
        "--install-service", action="store_true",
        help="Install taosmd serve as a persistent background service "
             "(systemd user unit on Linux, LaunchAgent on macOS, "
             "PowerShell instructions on Windows) and exit.",
    )
    _svc.add_argument(
        "--uninstall-service", action="store_true",
        help="Stop and remove the background service installed by --install-service.",
    )
    _svc.add_argument(
        "--service-status", action="store_true",
        help="Print the running status of the background service.",
    )

    # ----- reconcile subcommand ----------------------------------------
    reconcile_p = sub.add_parser(
        "reconcile",
        help="Detect (and repair) archive turns missing from the vector store "
             "due to a crash between the two sequential writes in ingest(). "
             "The archive is the source of truth; this re-adds any absent entries "
             "without resurrecting superseded/corrected content.",
    )
    reconcile_p.add_argument(
        "--agent", default=None,
        help="Agent name to reconcile. When omitted, all registered agents are reconciled.",
    )
    reconcile_p.add_argument(
        "--check", action="store_true",
        help="Dry-run: report missing counts without modifying the vector store.",
    )

    # ----- migrate subcommand ------------------------------------------
    migrate_p = sub.add_parser(
        "migrate",
        help="Apply or inspect SQLite schema migrations for the data dir's "
             "databases. Stores migrate themselves on open, so this is for "
             "deploy pre-flight and for upgrading a store without starting it.",
    )
    migrate_p.add_argument(
        "--status", action="store_true",
        help="Print each database's schema version and whether it is current.",
    )
    migrate_p.add_argument(
        "--check", action="store_true",
        help="Dry-run pre-flight: print status, change nothing, and exit "
             "non-zero if any database has pending migrations.",
    )
    migrate_p.add_argument(
        "--probe", action="store_true",
        help="Read-only store format probe: opens every database immutable, "
             "creates no -wal/-shm files, changes nothing. Exit code: "
             "0 current, 10 old (a schema step or the float32 vector "
             "conversion is pending), 11 unknown (unreadable, live writer or "
             "uncheckpointed WAL, or rows contradicting the marker), 12 newer "
             "than this build. The worst state across databases wins.",
    )
    migrate_p.add_argument(
        "--json", action="store_true",
        help="With --status/--check/--probe/--convert-vectors, emit machine-readable JSON.",
    )
    migrate_p.add_argument(
        "--convert-vectors", action="store_true",
        help="Convert the vector store's dense embeddings from JSON text to "
             "float32 after a verified backup, with post-checks and automatic "
             "rollback. One-way: releases that only read JSON vectors cannot "
             "read the store afterwards (the backup is kept). Exit codes: 0 "
             "converted or already current, 2 refused (nothing touched), 3 "
             "unknown or newer format, 4 failed and restored, 1 unexpected.",
    )
    migrate_p.add_argument(
        "--data-dir", default=argparse.SUPPRESS,
        help="Data dir to import into (default: the resolved data dir). "
             "Same as the global --data-dir; it never overrides it with None.",
    )
    migrate_p.add_argument(
        "--import-legacy", metavar="SRC",
        help="Copy-then-verify a legacy 0.4 ./data tree into the data dir. "
             "Dry run unless --apply is also given; the source is never "
             "moved, renamed, or deleted.",
    )
    migrate_p.add_argument(
        "--apply", action="store_true",
        help="With --import-legacy, copy each store into the data dir under "
             "a temp name, verify it, and only then rename it into place. "
             "Without it the run is a dry run that changes nothing.",
    )

    # ----- reindex subcommand ------------------------------------------
    reindex_p = sub.add_parser(
        "reindex",
        help="Re-embed an agent's vector store from the zero-loss archive under "
             "the CURRENTLY configured embedder. Used to cut an agent over to a "
             "new embedder (e.g. arctic-embed-s): clears the agent's vector rows "
             "and re-adds every archive turn. The archive is never touched, so "
             "reindex is per-agent and safe to re-run.",
    )
    reindex_p.add_argument(
        "--agent", default=None,
        help="Agent name to reindex. When omitted, all registered agents are reindexed.",
    )
    reindex_p.add_argument(
        "--check", action="store_true",
        help="Dry-run: report archive/vector counts without modifying the vector store.",
    )

    # ----- project discovery subcommands --------------------------------
    sub.add_parser(
        "projects",
        help="List projects that have stored memories (project id, agents, last activity)",
    )
    shelves_p = sub.add_parser(
        "shelves",
        help="List the agent shelves that have memories within a project",
    )
    shelves_p.add_argument(
        "--project", required=True,
        help="Project id (from `taosmd projects` or taosmd.get_project_id())",
    )

    # ----- collections subcommand group ---------------------------------
    collections_p = sub.add_parser(
        "collections",
        help="Manage collections: indexed folders agents can query (grant-gated)",
    )
    collections_sub = collections_p.add_subparsers(dest="collections_cmd", required=True)
    c_list_p = collections_sub.add_parser("list", help="List collections")
    c_list_p.add_argument("--project", help="Only collections linked to this project id")
    c_create_p = collections_sub.add_parser(
        "create", help="Create a collection (source must be inside an allowed root)"
    )
    c_create_p.add_argument("--name", required=True, help="Human-readable name")
    c_create_p.add_argument(
        "--kind", required=True, choices=["docs", "codebase", "mixed"],
        help="Collection kind (Phase 1 indexes docs-shaped files only)",
    )
    c_create_p.add_argument("--source", required=True, help="Source folder path")
    c_create_p.add_argument(
        "--embedder", help="Per-collection embedder id (stored; Phase 1 indexes with the global default)"
    )
    c_index_p = collections_sub.add_parser(
        "index", help="Index (or re-index) a collection's source folder"
    )
    c_index_p.add_argument("collection_id", help="Collection id (col-...)")
    c_link_p = collections_sub.add_parser("link", help="Link a collection to a project")
    c_link_p.add_argument("collection_id")
    c_link_p.add_argument("--type", required=True, choices=["taos", "git"], dest="link_type")
    c_link_p.add_argument("--id", required=True, dest="ext_id", help="Project id")
    c_unlink_p = collections_sub.add_parser("unlink", help="Remove a project link")
    c_unlink_p.add_argument("collection_id")
    c_unlink_p.add_argument("--type", required=True, choices=["taos", "git"], dest="link_type")
    c_unlink_p.add_argument("--id", required=True, dest="ext_id", help="Project id")
    c_grant_p = collections_sub.add_parser(
        "grant", help="Grant an agent query access to a collection"
    )
    c_grant_p.add_argument("collection_id")
    c_grant_p.add_argument("agent")
    c_revoke_p = collections_sub.add_parser("revoke", help="Revoke an agent's access")
    c_revoke_p.add_argument("collection_id")
    c_revoke_p.add_argument("agent")

    # ----- tasks subcommand group ---------------------------------------
    tasks_p = sub.add_parser(
        "tasks",
        help="Dependency-aware task graph: add, list, ready queue, prime briefing",
    )
    tasks_sub = tasks_p.add_subparsers(dest="tasks_cmd", required=True)

    # tasks add
    t_add_p = tasks_sub.add_parser("add", help="Create a new task")
    t_add_p.add_argument("--title", required=True, help="Task title")
    t_add_p.add_argument("--body", default=None, help="Task description / body")
    t_add_p.add_argument("--project", default=None, help="Project id")
    t_add_p.add_argument("--assignee", default=None, help="Agent handle to assign")
    t_add_p.add_argument("--priority", type=int, default=0, help="Priority (higher = more urgent, default 0)")
    t_add_p.add_argument(
        "--depends-on", dest="depends_on", action="append", default=None,
        metavar="TASK_ID",
        help="Task IDs that must close before this task is ready. Repeat for multiple.",
    )
    t_add_p.add_argument("--by", dest="created_by", default="cli", help="Creator handle (default: cli)")

    # tasks list
    t_list_p = tasks_sub.add_parser("list", help="List tasks with optional filters")
    t_list_p.add_argument("--status", default=None, help="Filter by status (open|in_progress|blocked|closed|superseded)")
    t_list_p.add_argument("--project", default=None, help="Filter by project id")
    t_list_p.add_argument("--assignee", default=None, help="Filter by assignee")
    t_list_p.add_argument("--limit", type=int, default=50, help="Max results (default 50)")

    # tasks ready
    t_ready_p = tasks_sub.add_parser("ready", help="Show tasks that are ready to run (no active blockers)")
    t_ready_p.add_argument("--project", default=None, help="Filter by project id")
    t_ready_p.add_argument("--assignee", default=None, help="Filter by assignee")
    t_ready_p.add_argument("--limit", type=int, default=20, help="Max results (default 20)")

    # tasks prime
    t_prime_p = tasks_sub.add_parser("prime", help="Print the session-bootstrap briefing")
    t_prime_p.add_argument("--project", default=None, help="Filter by project id")
    t_prime_p.add_argument("--assignee", default=None, help="Filter by assignee")

    # tasks start (update status to in_progress)
    t_start_p = tasks_sub.add_parser("start", help="Mark a task as in progress")
    t_start_p.add_argument("task_id", help="Task ID")
    t_start_p.add_argument("--assignee", default=None, help="Assign to this agent handle")

    # tasks close (update status to closed)
    t_close_p = tasks_sub.add_parser("close", help="Mark a task as closed")
    t_close_p.add_argument("task_id", help="Task ID")

    # tasks block (add a blocks edge: blocker -> blocked)
    t_block_p = tasks_sub.add_parser("block", help="Mark one task as blocked by another")
    t_block_p.add_argument("task_id", help="The task to mark as blocked")
    t_block_p.add_argument("--by", dest="blocker_id", required=True, metavar="BLOCKER_ID",
                            help="The task that is blocking it")

    # ----- mcp subcommand (MCP server over stdio) -----------------------
    mcp_p = sub.add_parser(
        "mcp",
        help="Run the MCP memory server over stdio (requires taosmd[mcp])",
    )
    mcp_p.add_argument(
        "--mcp-data-dir", dest="mcp_data_dir", default=None,
        help="Data dir for served memory (default: $TAOSMD_DATA_DIR or ~/.taosmd)",
    )

    # ----- claims subcommand group -------------------------------------
    claims_p = sub.add_parser(
        "claims",
        help="Inspect and manage verifiable claims (hallucination tracking)",
    )
    claims_sub = claims_p.add_subparsers(dest="claims_cmd", required=True)

    claims_sub.add_parser("status", help="Print the live claim rate (hallucination_rate and counts)")

    # ----- verify subcommand ------------------------------------------
    verify_p = sub.add_parser(
        "verify",
        help="Run a verification pass over unverified claims via a local Ollama model",
    )
    verify_p.add_argument(
        "--model", default=None,
        help="Ollama model to use as verifier (default: verify role default from config)",
    )
    verify_p.add_argument(
        "--ollama-url", dest="ollama_url", default="http://localhost:11434",
        action=_ExplicitStore,
        help="LLM base URL. When given, overrides the configured llm_endpoint url "
             "(default: the configured url, else http://localhost:11434)",
    )
    verify_p.add_argument(
        "--batch", type=int, default=100,
        help="Claims to pull per batch (default: 100)",
    )

    # ----- backup subcommand -------------------------------------------
    backup_p = sub.add_parser(
        "backup",
        help="Make a consistent copy of the data folder while the server runs",
    )
    backup_p.add_argument(
        "--to", required=True,
        help="Directory where the backup folder is created",
    )
    backup_p.add_argument(
        "--keep", type=int, default=2,
        help="Keep this many newest backups (default 2, 0 keeps all)",
    )
    backup_p.add_argument(
        "--json", action="store_true", dest="backup_json",
        help="Print one JSON object to stdout and nothing else",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Track whether data_dir was explicitly provided (vs default-resolved)
    explicit_data_dir = args.data_dir is not None

    if args.data_dir is None:
        # Resolve the default through the canonical resolver so the CLI
        # operates on the same data dir as the service layer. The old
        # CWD-relative "data" default split the agent registry (and every
        # other CLI-touched store) away from where serve/ingest write.
        from .config import _resolve_data_dir  # noqa: PLC0415

        args.data_dir = _resolve_data_dir(None)

    # Warn about legacy ./data stores when using the default data dir.
    # Only warn for default-resolved dirs; explicit --data-dir opts out.
    # migrate --import-legacy IS the migration, so the warning must not fire
    # while that command itself is running.
    if not explicit_data_dir and not (
        args.cmd == "migrate" and getattr(args, "import_legacy", False)
    ):
        _warn_if_legacy_data_dir(Path(args.data_dir))

    if args.cmd == "config":
        if args.config_cmd == "set-server":
            return _config_set_server(args.url, args.clear)
        if args.config_cmd == "set-token":
            return _config_set_token(args.token, args.clear)
        if args.config_cmd == "set-admin-token":
            return _config_set_admin_token(args.token, args.clear)
        if args.config_cmd == "show":
            return _config_show()

    if args.cmd == "install-skill":
        return _install_skill_cmd(args)

    if args.cmd == "setup-prompt":
        return _setup_prompt_cmd(args)

    if args.cmd == "a2a-poll":
        return _a2a_poll_cmd(args)

    if args.cmd == "a2a-watch":
        return _a2a_watch_cmd(args)

    if args.cmd == "a2a-bridge":
        return _a2a_bridge_cmd(args)

    if args.cmd == "serve":
        from . import service_install  # noqa: PLC0415
        if args.install_service:
            return service_install.install_service(
                host=args.host, port=args.port, data_dir=args.serve_data_dir,
            )
        if args.uninstall_service:
            return service_install.uninstall_service()
        if args.service_status:
            return service_install.service_status()
        from . import http_server  # noqa: PLC0415
        return http_server.serve(
            host=args.host, port=args.port, data_dir=args.serve_data_dir,
        )

    if args.cmd == "tasks":
        return _tasks_cmd(args)

    if args.cmd == "mcp":
        from . import mcp_server  # noqa: PLC0415
        try:
            return mcp_server.serve_stdio(data_dir=args.mcp_data_dir)
        except mcp_server.MissingMCPDependencyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    if args.cmd == "supersede":
        return _supersede_cmd(args)

    if args.cmd == "reconcile":
        return _reconcile_cmd(args)

    if args.cmd == "reindex":
        return _reindex_cmd(args)

    if args.cmd == "migrate":
        return _migrate_cmd(args)

    if args.cmd == "backup":
        from . import backup as _backup  # noqa: PLC0415
        return _backup.run_backup(
            data_dir=args.data_dir,
            to_dir=args.to,
            keep=args.keep,
            json_output=args.backup_json,
        )

    if args.cmd in ("projects", "shelves"):
        return _projects_cmd(args)

    if args.cmd == "collections":
        return _collections_cmd(args)

    if args.cmd == "claims":
        return _claims_cmd(args)

    if args.cmd == "verify":
        return _verify_cmd(args)

    registry = AgentRegistry(args.data_dir)

    if args.cmd == "review":
        return _review_cmd(args)

    if args.cmd == "agent":
        if args.agent_cmd == "list":
            return _agent_list(registry, args.json)
        if args.agent_cmd == "add":
            return _agent_add(registry, args.name, args.display_name, args.clobber)
        if args.agent_cmd == "rm":
            return _agent_rm(registry, args.name, args.drop_data)

    if args.cmd == "librarian":
        if args.librarian_cmd == "show":
            return _librarian_show(registry, args.name, args.json)
        if args.librarian_cmd == "set":
            if args.enabled_on and args.enabled_off:
                print("error: --on and --off are mutually exclusive", file=sys.stderr)
                return 2
            enabled: bool | None = None
            if args.enabled_on:
                enabled = True
            elif args.enabled_off:
                enabled = False
            fanout_auto_scale: bool | None = None
            if args.fanout_auto_scale == "on":
                fanout_auto_scale = True
            elif args.fanout_auto_scale == "off":
                fanout_auto_scale = False
            return _librarian_set(
                registry,
                args.name,
                enabled,
                args.enable,
                args.disable,
                fanout=args.fanout,
                fanout_auto_scale=fanout_auto_scale,
            )

    if args.cmd == "memory-model":
        if args.memory_model_cmd == "get":
            return _memory_model_get()
        if args.memory_model_cmd == "set":
            return _memory_model_set(args.model, args.clear)

    if args.cmd == "generator-profile":
        if args.generator_profile_cmd == "list":
            return _generator_profile_list(data_dir=args.data_dir)
        if args.generator_profile_cmd == "show":
            return _generator_profile_show(args.profile_id, data_dir=args.data_dir)
        if args.generator_profile_cmd == "set":
            return _generator_profile_set(args.profile_id, agent=args.agent, data_dir=args.data_dir)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
