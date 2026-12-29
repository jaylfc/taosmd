# Collections: feed folders to your agents

A collection is a named container of content indexed from one folder. Point
it at a repo's `docs/` (or any documentation folder inside an allowed root),
index it, grant agents access, and they can query it alongside their
conversation memory. Every kind indexes docs-shaped files (md, txt, markdown,
rst, plus anything another registered loader claims, such as `*.chat.json`).
The `codebase` and `mixed` kinds also index source code, see
[Source code](#source-code).

## Enable the feature (off by default)

Collections read the server's filesystem, so they are disabled until an
operator opts in by listing the directories collections may be created
under:

```json
// <data dir>/config.json  (default ~/.taosmd/config.json)
{ "collections": { "allowed_roots": ["/srv/docs", "/home/you/repos"] } }
```

Or via the environment: `TAOSMD_COLLECTIONS_ALLOWED_ROOTS=/srv/docs:/home/you/repos`
(separated by `:` on Linux and macOS, `;` on Windows). The environment variable
wins over `config.json` when it is non-empty. There is no CLI or HTTP route to
set the roots: edit the file, export the variable, or call
`taosmd.config.set_collections_allowed_roots([...])` from Python. A
collection's `source_path` must resolve inside one of these roots
(symlink escapes are rejected), checked at create time and again at every
index. An empty list means collections are off.

## Lifecycle

```bash
# create (admin operation over HTTP; local CLI works directly)
taosmd collections create --name "repo docs" --kind docs --source /srv/docs/myrepo

# index (walks the folder, chunks, embeds; re-run any time)
taosmd collections index col-ab12cd34ef56

# give an agent query access
taosmd collections grant col-ab12cd34ef56 my-agent

# attach to a project for discovery (taOS prj-* id or git fingerprint)
taosmd collections link col-ab12cd34ef56 --type git --id abc123def456

# take a link or a grant away again
taosmd collections unlink col-ab12cd34ef56 --type git --id abc123def456
taosmd collections revoke col-ab12cd34ef56 my-agent

taosmd collections list [--project abc123def456]
```

`--kind` is `docs`, `codebase` or `mixed`; `create` also takes an optional
`--embedder`. The CLI runs against the local data dir directly; over HTTP,
create, index and delete need the admin token (see below).

Grant and revoke use the same spelling of the agent id: surrounding whitespace
is trimmed on both, so a padded id that was granted can always be revoked, and
the match is otherwise exact and case-sensitive. `DELETE /collections/{id}/grants/{agent}`
reports `"revoked": true` only when a grant was actually removed.

Statuses: `created -> indexing -> ready | error` (and `archived` after a
delete). Re-indexing is incremental: unchanged files are skipped by content
hash, changed and deleted files have their old rows superseded (hidden from
recall, never destroyed; the archive keeps every version). A file that still
exists but whose content has been emptied is retired the same way, and
reported separately as `files_emptied` rather than `files_deleted`, so a
blanked file is never mistaken for one that vanished from disk.

Stopping the server ends a running index: the status is then `error` with the
text "index again", and the collection can be indexed again.
A server that is killed cannot do this and leaves the status `indexing`.

## Source code

```bash
taosmd collections create --name "my app" --kind codebase --source /srv/repos/my-app
taosmd collections index col-ab12cd34ef56
taosmd collections grant col-ab12cd34ef56 my-agent
```

Code is found by its exact names, which the search for messages and documents
cannot do: there `SHOT_LIMIT` and `SHOT_LIMITS_OLD` are the same word. Ask for a
name (`SHOT_LIMIT`, `makeStreamKey`, `--list-hidden`, `os.path.join`), for a part
of one (`StreamKey`) or in plain words ("which key is a stream stored under?").

- **Files:** Python, shell, PowerShell, JavaScript, TypeScript, Vue, Svelte, CSS,
  HTML, Go, Rust, C, C++, Java, Kotlin, Swift, Ruby, PHP, Lua, SQL, TOML, YAML,
  `Dockerfile` and `Makefile`, by file name. JSON and scripts without an extension
  are not read. A file with a line above 5000 characters counts as generated and is
  left out (`skipped_generated`), as are `*.min.js` and `*.min.css`.
- **Secrets** are replaced with `[REDACTED:...]` before anything is stored. The
  filter knows common token formats, not every password: do not index a folder that
  holds credentials.
- **Hits** have `source: "code"` and carry `file_path`, `line_start`, `line_end`,
  `symbol` (the first name defined there), `symbols`, `language` and `exact_name` (true
  when the piece holds every code name in the query) in their metadata. The text is
  the piece of the file, unchanged except for secrets.
- **Long queries:** only the first 64 words are used to look for code.
- **Order with `collections_only: true`:** documents and code take turns, because their
  scores are different measures. Code goes first when its best hit has `exact_name`.
- **Order next to conversation memory:** a clear code name (`a_b`, `--a`, `a::b`, `a()`,
  or a name that is defined in the hit) puts code first. For any other question the
  best memory keeps the first place, and from the second place on code goes before a
  memory only when it holds more of the question's words.
- At most two pieces of one file come back, and tests rank lower unless the query says
  "test".
- **For a question about code, search the collection alone** (`collections_only: true`).
  Naming a collection next to conversation memory lets its documents compete with the
  memories for the same places.
- **Storage:** `code-index.db` in the data dir. Code is not embedded, makes no claims
  and no facts, and adds nothing to the archive. The older versions of a file stay in
  `code-index.db`, marked and not searched. To destroy them, stop the server and delete
  that file; the next index run reads the code as it is then.
- **During a run** a search finds the code as it was before the run; all of it
  changes in one step at the end. Documents change file by file, so for a moment the
  old and the new version of one can both come up.
- A renamed file is a deleted one plus a new one.

To see whether a server has this, look for `code-search.v1` in `GET /version`.

## Response shapes

Every collection endpoint wraps its payload in an envelope. Read the inner
object, not the top level: a client that parses `GET /collections/{id}` as a
bare collection sees an empty status, so a poll loop never observes `ready`
or `error` and stalls until it times out on a collection that indexed fine.

```text
GET    /collections [?project=]            -> {"collections": [ {...}, ... ]}
GET    /collections/{id}                   -> {"collection": {...}}
POST   /collections                        -> {"collection": {...}, "created": true}
POST   /collections/{id}/index             -> 202, then poll GET /collections/{id}
POST   /collections/{id}/link | /unlink    -> {"collection": {...}}
POST   /collections/{id}/grants            -> {"collection": {...}}
DELETE /collections/{id}/grants/{agent}    -> {"collection": ..., "revoked": ...}
                                         ({agent} is percent-decoded)
DELETE /collections/{id}                   -> {"collection": {...}}  (archived)
```

The collection object carries `id`, `name`, `kind`, `source_path`,
`embedder`, `status`, `created_at`, `last_indexed`, `stats`, `links`,
`grants` and `error`.

One more integration note, because a status code alone will mislead you:
unknown non-API paths fall through to the dashboard single-page app, which
answers `200 text/html`. Probing whether a build supports collections by
requesting `/collections` and checking for `200` therefore succeeds even on
a build with no collections code at all. Check the content type is
`application/json`, or ask `GET /version` and look for `collections.v1` in
its capabilities list.

Index stats (on the collection row, and in the `GET /collections/{id}`
response) always carry the same keys:

```text
files_indexed      files whose content was chunked and ingested this pass
files_unchanged    files skipped because their content hash matched
files_deleted      previously-indexed files no longer present on disk
files_emptied      previously-indexed files still present but now empty
files_total        files currently tracked in the collection's hash state
chunks_ingested    chunks written this pass (documents and code)
chunks_skipped     chunks the batch deduped away
chunks_superseded  active rows retired this pass (never destroyed)
errors             up to 20 per-file failure strings
```

Collections of kind `codebase` and `mixed` also have `code_files_indexed` (part of
`files_indexed`) and `skipped_generated`.

`files_deleted` and `files_emptied` count disjoint sets, and both are
present (as `0`) when nothing was retired.

The walker respects `.gitignore` files (simplified rules), skips VCS and
dependency directories, hidden directories, binaries, and oversized files.
A tree with more than 20000 ingestable files errors the index with a clear
message instead of grinding through it; point the collection at a smaller
folder (a `docs/` directory, not a monorepo root).

One index runs per collection at a time: starting an index while one is
already running returns `409` (poll `GET /collections/{id}` until the
status settles at `ready` or `error`, then retry).

## Querying

Search merges granted collections in with conversation memory:

```bash
curl -s localhost:7900/search -d '{
  "query": "how do I configure the widget?",
  "agent": "my-agent",
  "collections": ["col-ab12cd34ef56"],
  "limit": 5
}'
```

- `collections` (list) or `collection` (single id) adds collection content.
- `collections_only: true` restricts the search to the collections.
- Grants are enforced per requesting agent: a collection the agent holds no
  grant for contributes nothing (and its existence is not revealed).
- Collection hits carry `collection_id`, `file_path` (relative to the
  source root), and `source: "collection"` in their metadata.

Trust model: grants protect collections from ungranted *agents*, not from
holders of the server token. Grant and revoke live on the data plane, so
anyone presenting the server's bearer token can manage grants (and could
grant themselves access); collection access is therefore exactly as strong
as the server token. Treat the token as the security boundary and grants
as the per-agent scoping mechanism inside it. Only create/index/delete sit
behind the admin token, because those touch the server's filesystem. The admin
token is `admin_token` (`taosmd config set-admin-token`, or `TAOSMD_ADMIN_TOKEN`)
when set, otherwise the server token is accepted for them too; with neither
configured they answer `403`.

Over MCP: `memory_list_collections` lists them (optional `project` filter);
`memory_search` takes a single `collection` id. The MCP tools cannot create,
index, grant or revoke: use the CLI or HTTP for those.

## HTTP surface

### Check the server actually speaks collections first

Collections landed after several releases of `taosmd serve`, so an integrator
pointing at an existing deployment cannot assume the routes are there. Do not
check by requesting `/collections` and looking at the status code: the server
answers unknown non-API paths with the dashboard SPA, so `GET /collections`
returns `200 text/html` on a build with no collections code at all. That check
has already sent one integration to the wrong service.

Ask `GET /version` (public, no token needed) and test capability membership:

```bash
curl -s http://127.0.0.1:7900/version | jq -r '.capabilities[]'
# a2a.v1
# collections.v1
# grants.v1
# ...
```

```python
caps = set(httpx.get(f"{base}/version").json()["capabilities"])
if "collections.v1" not in caps:
    raise RuntimeError("server does not speak collections.v1")
if "grants.v1" not in caps:
    raise RuntimeError("server cannot grant collection access")
```

`collections.v1` covers list/get/create/index/link/unlink/archive; `grants.v1`
covers the per-agent grant and revoke routes. The identifiers are derived from
the running build, so a server cannot advertise a capability it lacks, and a
breaking change to the collections wire contract will appear as
`collections.v2` rather than silently redefining `collections.v1`.

Data plane (bearer token when one is configured):

```text
GET    /collections [?project=<id>]
GET    /collections/{id}
POST   /collections/{id}/link      {"type": "taos"|"git", "id": "..."}
POST   /collections/{id}/unlink    same body
POST   /collections/{id}/grants    {"agent": "..."}
DELETE /collections/{id}/grants/{agent}
                                         ({agent} is percent-decoded)
POST   /search                     with collection/collections/collections_only
```

Admin (admin token, falling back to the server token; `403` when neither is
configured, `401` for a wrong token):

```text
POST   /collections                {"name", "kind", "source_path", "embedder"?}
POST   /collections/{id}/index     -> 202; poll GET /collections/{id}
DELETE /collections/{id}           -> archive (reversible)
```

The optional `embedder` field is stored and returned per collection (the
per-collection embedder mechanism); Phase 1 always indexes with the global
default embedder.

## Zero-loss guarantees

Delete archives, it never destroys: the collection row, its vector rows,
its archive entries and its code all stay on disk; archived collections simply stop
contributing to search. Re-index supersedes replaced rows with the same
`valid_to` machinery corrections use. Destruction remains exclusive to the
wipe surface.

## QMD embed route URL

The remote QMD embed URL used by ``embed_mode="qmd"`` is read from the
``TAOSMD_EMBED_ROUTE_URL`` environment variable, falling back to
``embed_route.url`` in ``config.json`` in the data dir, and defaulting to
``http://localhost:7832`` when both are unset:

```json
{ "embed_route": { "url": "http://taos-gateway:7832" } }
```

Nothing changes when the key is unset: the default is today's URL, byte for byte.

## Planned

Not shipped yet: which function calls which (a call graph).
