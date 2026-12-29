# Running multiple agents on one taosmd install

The taosmd service is one process. Agents share embedding compute, the LLM and the cross-encoder, but each one has its own shelf, its own knowledge graph scope, and its own archive rows. Reading another agent's memory is opt-in and explicit.

If you've got one OpenClaw process running five agents, or one LangChain harness running a researcher and a support bot, this is the doc for you.

## The shape

```
~/.taosmd/               ← the data dir ($TAOSMD_DATA_DIR, --data-dir or --serve-data-dir override it)
├── agents.json          ← registry: who's who, per-agent settings and stats
├── agent-memory/
│   ├── alice/           ← registry dir for alice (bookkeeping + delete support)
│   └── bob/             ← registry dir for bob
├── vector-memory.db     ← shared vector store (all agents)
├── knowledge-graph.db   ← shared knowledge graph (all agents)
├── archive/             ← shared zero-loss archive files (all agents)
├── archive-index.db     ← shared archive index (all agents)
├── collections.db       ← collections and their grants (see collections.md)
└── code-index.db        ← source code of collections (made when the first code is indexed)
```

One taosmd process holds the embedding model and the LLM client in memory. There is **one shared set of stores** for the whole data directory: `vector-memory.db`, `knowledge-graph.db`, and `archive-index.db` are used by every agent. Per-agent isolation is enforced by an `agent` field stored in each row's metadata and filtered at query time, not by separate files.

The `agents.json` registry and `agent-memory/{name}/` directories exist for bookkeeping (agent list, display names, stats, per-agent librarian and generator-profile settings) and to support `taosmd agent rm <name> --drop-data` (the `delete_agent(name, drop_data=True)` API), which removes only that agent's `agent-memory/{name}/` directory, never its rows in the shared stores. They do not route reads or writes. Every search and ingest call goes to the same shared stores and is scoped by the `agent` parameter. The registry lives in the served data dir: see "Agent registry and a non-default data dir" in [migrations.md](migrations.md) for how a registry left in the default data dir is carried over.

## Naming convention

Agent names must match `^[a-z][a-z0-9_-]{0,62}$`: lowercase, start with a letter, dashes and underscores allowed, max 63 chars. Pick stable names. They become directory names on disk and they're cited in every search/ingest call.

The convention I'd recommend: `{framework}-{role}` or `{tenant}-{role}`.

| Framework / context | Suggested name |
|---|---|
| Standalone OpenClaw research agent | `openclaw-research` |
| OpenClaw support bot | `openclaw-support` |
| Two LangChain agents on the same harness | `langchain-writer`, `langchain-editor` |
| Multi-tenant SaaS, customer ACME | `acme-assistant` |
| Personal Claude Code project | your handle, e.g. `jay` |

Avoid names that clash with reserved-feeling defaults (`default`, `agent`, `user`). Those are easy to type by accident in another script and end up sharing.

## Registering an agent

Explicit (recommended for any install with more than one agent):

```python
import taosmd

taosmd.register_agent("openclaw-research", display_name="Research Assistant")
```

Or via the CLI:

```bash
taosmd agent add openclaw-research --display-name "Research Assistant"
```

Lazy (back-compat for solo installs):

```python
# The first ingest auto-registers the agent with display_name == name. Fine
# for one agent; risky when you have several because typos become permanent
# new agents. Prefer explicit registration in multi-agent setups.
await taosmd.ingest("hello", agent="openclaw-research")
```

Only writes register agents. A `search()` (also `answer_context`, `GET`/`POST /search` and the MCP search tool) with a name the registry does not know returns nothing for it, and does not create a registry entry or store a recipe, so a typo on the read side leaves no trace in the registry.
A second `register_agent("openclaw-research", ...)` raises `AgentExistsError` unless you pass `clobber=True`. The install agent uses this to detect name clashes and prompt for a different name.

## Cross-agent reads (opt-in)

By default agents only see their own rows. If you need one agent to read another's memory, typically a supervisor reading what its workers logged, use `also_include`. Cross-agent reads require a `project` id: rows tagged with a different project are excluded, and rows written by an agent that is not the caller or in `also_include` are never returned. Rows that carry no project tag at all (written before projects existed, or without `project=`) are not hidden by the project filter, so they stay visible to the agent that wrote them.

```python
import taosmd

# Get the shared project fingerprint (auto-detected from git remote or cwd).
pid = taosmd.get_project_id()

# Supervisor reads its own memory PLUS the worker shelves, all within the same project.
results = await taosmd.search(
    query,
    agent="supervisor",
    project=pid,
    also_include=["worker-1", "worker-2"],  # explicit names, no wildcards
)
```

Rules:

- `also_include` is only honoured when `project` is also set. Without a `project`, the list is ignored and the search returns only the calling agent's own rows.
- The `also_include` list takes explicit names only. No wildcards, no globs, no "all". Name every shelf you want to read.
- The supervisor's own writes still go only to its own rows. `ingest()` ignores `also_include`.
- Cross-agent reads work for `search()`. They don't apply to `KnowledgeGraph.add_triple()` or any other write path.
- The `source` field on returned passages names the store the hit came from (`vector`, `kg` or `archive`); use the agent and project metadata on the hit to attribute "I learned this from worker-1".
- Collections follow a separate rule: a collection's content is visible to an agent only when that agent holds a grant for it. See [collections.md](collections.md).

If you want bidirectional sharing (worker-1 also reads supervisor's memory), each agent declares the other in its own `also_include`. There is no group concept; pairwise opt-in keeps the model simple and the access surface narrow.

## Project-scoped memory

Projects let multiple agents working on the same codebase or task share memory without leaking it to unrelated agents.

```python
import taosmd

# Auto-detect a 12-character project fingerprint from the git remote origin.
# Falls back to <project>/.taosmd/project.toml, then a hash of the cwd.
# get_project_id(explicit_id="...") skips detection and uses your own id.
pid = taosmd.get_project_id()

# Tag memories with a project when ingesting.
await taosmd.ingest(transcript, agent="supervisor", project=pid)

# Scope a search to that project.
hits = await taosmd.search(query, agent="supervisor", project=pid)

# Cross-agent reads within the project (see Cross-agent reads above).
hits = await taosmd.search(query, agent="supervisor", project=pid, also_include=["worker-1"])

# Discover which projects have stored memories.
# -> [{"project_id", "agents": [...], "last_ingest"}]
projects = await taosmd.list_projects()

# List the agent shelves that have memories in a specific project.
# -> [{"agent", "facts", "last_ingest"}]
shelves = await taosmd.list_shelves(project=pid)
```

These work across every surface. The Python API takes `project=`/`also_include=` on `ingest`/`search`; the HTTP server accepts `project` on `POST /ingest` and `project`/`also_include` on `GET` and `POST /search`, plus `GET /projects` and `GET /shelves?project=`; the MCP server adds `project`/`also_include` to `memory_ingest`/`memory_search` and the `memory_list_projects`/`memory_list_shelves` tools; and the CLI has `taosmd projects` and `taosmd shelves --project <id>`.

## Migration scenarios

### Renaming an agent

Because per-agent data lives in shared stores (keyed by the `agent` field, not by directory), renaming is a two-step operation: update the registry, then update the agent name in the instruction file.

```bash
# 1. Update the registry.
taosmd agent rm old-name           # removes the registry entry (does not delete data)
taosmd agent add new-name          # registers the new name

# 2. Update the agent's instruction file: replace the agent name in
# the per-turn rules block. Without this the agent will keep calling
# search(agent="old-name") and ingest(agent="old-name"); the next ingest
# re-registers old-name.
```

Note: existing rows in the shared stores still carry `agent="old-name"` in their metadata. A future `taosmd agent rename` command will handle the in-place metadata migration. For now, you can re-ingest the old agent's archive under the new name using the same split-style script above, or simply accept that old memories will only be found when searching with the old agent name.

### Splitting one agent into two

You've been running everything as `jay` and want to split personal life out into `jay-personal`. Because all agents share the same stores (isolation is by `agent` field, not by file), splitting is done by re-ingesting the relevant rows under the new agent name. There's no built-in mover; write a one-off script:

```python
import asyncio
import os
from datetime import datetime, timezone
import taosmd
from taosmd.archive import ArchiveStore

async def split():
    taosmd.register_agent("jay-personal")
    # Open the shared archive store.
    data = os.path.expanduser("~/.taosmd")  # or your TAOSMD_DATA_DIR
    store = ArchiveStore(
        archive_dir=os.path.join(data, "archive"),
        index_path=os.path.join(data, "archive-index.db"),
    )
    await store.init()

    # Locate the source agent's events through the index. query() filters on
    # agent_name / event_type / time window / FTS search and returns index
    # rows; raise limit (or page with offset) to cover the full history.
    rows = await store.query(agent_name="jay", event_type="conversation", limit=100000)
    days = sorted({
        datetime.fromtimestamp(r["timestamp"], tz=timezone.utc).strftime("%Y-%m-%d")
        for r in rows
    })

    # export_day() returns the full raw events for a day (it reads the JSONL,
    # compressed days included), so the re-ingest uses the verbatim text.
    for day in days:
        for event in await store.export_day(day):
            if event.get("agent_name") != "jay":
                continue
            content = event.get("data", {}).get("content", "")
            if "personal" in content:                    # your filter
                # Re-ingest under the new agent name to create tagged copies.
                await taosmd.ingest(content, agent="jay-personal")

asyncio.run(split())

# Re-index so vector + KG stay in sync with the new agent.
# (Run your normal ingest flow against jay-personal for any turns missed above.)
```

### Merging two agents

Reverse of the split. Append the source's archive into the destination, then re-index. Delete the source registry entry once verified.

## Resource isolation

The job queue is single-process. All agents queue against the same embedding service. There are no per-agent rate limits today; a chatty agent can saturate the queue and slow down its peers. If that becomes a problem, the right fix is a per-agent token budget at the queue layer, tracked under #2-style follow-ups.

Disk: the shared stores grow with every agent's writes. Run `taosmd agent list` (add `--json` for scripts) to see per-agent chunk counts and last ingest, and spot the agents that are running away.

Backups: back up the entire data directory as one unit. The shared stores (`vector-memory.db`, `knowledge-graph.db`, `archive-index.db`), `agents.json` and the `archive/` directory must stay consistent with each other; partial backups risk dangling references. Stop taosmd before you copy, or copy from a file system snapshot: a copy taken while taosmd writes can hold files from different moments.

The `keys/` folder opens the secrets sealed in the archive, so decide which kind of copy you are making:

- **A full restore copy** holds the whole data directory, `keys/` included. It can open every sealed secret after a restore, and so can anyone who gets hold of it: protect it like the keys themselves, also when you move it to another disk or machine. `keys/` and `archive/` must be from the same moment: an older `keys/` does not hold the keys of newer records, and those secrets can then never be opened. Before you delete the original, open the copy and check that a sealed record still opens with `await archive.reveal(line)`.
- **A copy to share or keep off-site** leaves `keys/` out. It shows secret values as redacted text and cannot open them, so it is not enough for a full restore unless you also hold a copy of `keys/` from the same moment somewhere else. Only values are covered: a secret used as a field name in `data` is neither redacted nor sealed and is readable in every copy.

When you restore, put `keys/` back beside `archive-index.db` before you start taosmd. If taosmd already ran without it, stop taosmd and copy the saved files into the current `keys/` folder; do not delete that folder first, because it holds the local keys of the newer secrets. Until then `GET /stats` shows the sealing state `spooled`. If the old `keys/` is gone for good, call `await archive.accept_install_key()` in Python: taosmd then makes a new key, and the secrets sealed with the old one can never be opened.

You can restore a backup to another path or another machine: when the archive index is rebuilt there, records keep their ids. Restore `archive-index.db` with the archive. Without it, ids are still found through the `legacy-id-map` file in the archive folder, except for records from old versions whose map entry holds no hash of the record.

## Per-agent settings

Each registry record also carries that agent's librarian settings (which enrichment tasks run, and the search fan-out level) and an optional generator-profile override. Set them with `taosmd librarian show|set <name>` (`--on`/`--off`, `--enable TASK`, `--disable TASK`, `--fanout off|low|med|high`, `--auto-scale on|off`) and `taosmd generator-profile set <id> --agent <name>`. The fan-out sets how many candidates each retrieval layer returns for that agent. The Librarian does not route queries to the session catalogue or crystals: product search reads the vector store, knowledge graph and archive only.

## Worked example: single OpenClaw, five agents

You're running one OpenClaw process. You want a research agent, a writing agent, a code-review agent, a customer-support agent, and a personal assistant. All five share the same Pi.

```bash
# 1. Install taosmd once.
curl -fsSL https://raw.githubusercontent.com/jaylfc/taosmd/master/scripts/setup.sh | bash

# 2. Register each agent.
taosmd agent add openclaw-research --display-name "Research"
taosmd agent add openclaw-writer   --display-name "Writer"
taosmd agent add openclaw-review   --display-name "Code Review"
taosmd agent add openclaw-support  --display-name "Support"
taosmd agent add openclaw-personal --display-name "Personal Assistant"

taosmd agent list
# NAME                  DISPLAY              CREATED            LAST INGEST  CHUNKS
# openclaw-research     Research             2026-04-14 15:00   (none)            0
# openclaw-writer       Writer               2026-04-14 15:00   (none)            0
# ...
```

In each agent's instruction file (OpenClaw's per-agent system prompt), append the rules block from [`taosmd/docs/agent-rules.md`](../taosmd/docs/agent-rules.md), with `<your-agent-name>` replaced by that agent's name. The writer's prompt cites `openclaw-writer`, the support bot's prompt cites `openclaw-support`, etc.

Optional cross-reads: if the writer should be able to see what the researcher logged, add `also_include=["openclaw-research"]` to the writer's search calls (or wrap the search call in OpenClaw's tool layer so the agent doesn't have to remember).

That's the whole setup. Five shelves, one taosmd process, five differently-instructed agents that never accidentally share a memory.
