# Schema migrations

Every SQLite database taOSmd owns carries its own schema version in the
database file itself, via SQLite's native `PRAGMA user_version`. `taosmd/migrations.py`
holds the ordered list of steps per database and the runner that applies them.

Each store runs the migrator on open, before it issues its first query, so an
upgraded install repairs its own schema the next time it starts. `taosmd migrate`
exists for the cases where you want it out of band.

## Why it exists

Before this, there was no version stamp and no upgrade path. Schemas were
created with `CREATE TABLE IF NOT EXISTS` and evolved by hand-rolled
`try/except ALTER TABLE` guards in three store modules. That works only while
every change is a whole new table or a column added behind its own bespoke
guard. `CREATE TABLE IF NOT EXISTS` does nothing to a database that already has
the table, so editing a `CREATE TABLE` statement to add a column reaches new
installs and no existing one, and every query naming the column then fails at
runtime on exactly the stores that hold real data.

## The two rules

Both are enforced by tests in `tests/test_migrations.py`.

**Idempotency rule.** Applying a step to a database that already has the change
must be harmless. Use `CREATE TABLE / INDEX IF NOT EXISTS` and the
`add_column()` helper, which skips the `ALTER` when the column is already
present. The runner relies on this: a database whose schema is ahead of its
version stamp in some places but not others will re-run steps it may already
have.

**Transaction rule.** A step must not commit, roll back, or call
`executescript()`. The runner opens `BEGIN IMMEDIATE` around each step and
stamps `user_version` inside that same transaction, so a failure rolls back the
schema change and the version together, never leaving a half-applied schema or
a version that lies. `executescript()` issues an implicit COMMIT before it
runs, which would silently break that guarantee; use `exec_script()` from the
same module for multi-statement SQL.

## Adding a migration

1. Write the change as a function taking a connection.
2. Write a `detect` probe: a cheap read that answers "is this change already
   present in the schema?", usually via `has_column()`, `table_exists()`, or
   `index_exists()`.
3. Append a `Migration` to that database's tuple in `REGISTRY` with the next
   version number.

```python
def _archive_index_retention_class(conn):
    add_column(conn, "archive_index", "retention_class", "TEXT")


_ARCHIVE_INDEX = (
    ...,
    Migration(
        3, "archive_index_retention_class", _archive_index_retention_class,
        lambda c: has_column(c, "archive_index", "retention_class"),
    ),
)
```

Never renumber, reorder, or edit a step that has shipped. Stores in the field
are already stamped past it, so an edit reaches nobody and a renumber makes
their stamps mean something different. Correct a shipped step by appending a
new one.

The `detect` probe is not optional. It is what lets a database created before
versioning existed be recognised and stamped rather than replayed; see below.

## Where the schema constants fit

Each store module keeps its `SCHEMA` string of `CREATE TABLE IF NOT EXISTS`
statements and still runs it on open, and version 1 of each database is a
"baseline" migration that runs the same constant. That redundancy is
deliberate, and it draws the line you need to remember:

- Adding a **whole new table or index** can go in the schema constant. The
  `IF NOT EXISTS` form genuinely reaches existing databases.
- **Changing an existing table** (adding, renaming, or retyping a column) must
  be a migration. The schema constant cannot deliver it.

## The zero-version problem

Databases created before this framework report `user_version = 0` while already
carrying a fully modern schema, because nothing ever stamped them. A runner
that trusted the zero would replay every step against a live store.

So on an unstamped database the runner does not migrate first, it *looks*
first. It walks the migration list in order asking each step's `detect` probe
whether that change is already in the schema, and the longest leading run of
steps that answer yes becomes the baseline: the version the database is stamped
to with nothing executed. Only the remainder is applied.

That single mechanism covers every case:

| database state | detected | result |
| --- | --- | --- |
| new empty file | nothing | built from step 1 to the latest version |
| created by an older build, modern schema | everything | stamped to latest, zero schema writes |
| created by an older build, mid-era schema | a prefix | stamped to the prefix, the tail applied |
| already stamped and current | not consulted | one PRAGMA read, no-op |

The walk stops at the first step that does not detect itself, rather than
skipping over it. A later step that happens to be present is re-applied, which
is safe under the idempotency rule and is the conservative choice: it never
assumes a step ran.

## Inspecting and applying out of band

```
taosmd migrate --status     # per-database version, latest, pending steps
taosmd migrate --check      # dry run; exits 1 if anything is pending
taosmd migrate              # apply pending migrations to the data dir
taosmd migrate --status --json
taosmd migrate --probe     # read-only store format probe, exit code is the verdict
taosmd migrate --probe --json
taosmd migrate --convert-vectors [--json]   # guarded float32 vector conversion
taosmd migrate --import-legacy SRC [--apply]   # see below
```

`--data-dir` (also accepted before the subcommand) selects the data dir for
every form; it defaults to `$TAOSMD_DATA_DIR`, then `~/.taosmd`.

`--status` runs the same detect walk the runner would, so an unstamped store
whose schema is already complete is reported as needing only a stamp, with an
empty pending list, rather than appearing to face a replay of every step.
A vector store that still holds JSON embeddings (or whose marker contradicts
its rows) shows a `convert:` note and counts as pending for `--check`; plain
`taosmd migrate` neither runs nor stamps that conversion.

`--status` and `--probe` open each database read-only and immutable, so they
create no `-wal` or `-shm` files and do not switch a database's journal mode.
The one exception for `--status`: when a non-empty `-wal` or `-journal` already
exists it falls back to a normal connection so the report reflects that content.

`--probe` is the format check to run before an upgrade. It looks at each
database's `PRAGMA user_version` against the latest known step, and at the
vector store's `store_meta` marker and the real row encoding (JSON `[...]`
vectors versus base64 float32). It never calls a store class, so it converts
nothing, and it changes nothing on disk. Exit codes:

| code | state   | meaning |
|------|---------|---------|
| 0    | current | every database opens as is: at the latest step, or needing only a version stamp (reported as "stamp only"), or not created yet. A missing or empty data dir is a first install and counts |
| 10   | old     | a schema step is pending, or the vector store still holds JSON vectors. Legacy JSON vectors are a supported state served as is, not an error; converting them is optional and never happens on open |
| 11   | unknown | unreadable, a live writer or uncheckpointed `-wal`, an unparseable marker, or rows that contradict the marker |
| 12   | newer   | a `user_version` above this build's latest, or marker keys or a `dense_format` this build does not know |

A 0.4.x `binary_quant` or `late_interaction` store (a marker with no
`dense_format`) is `current`: it opens as is and nothing converts it.

When databases disagree the worst wins: newer, then unknown, then old.
`.db` files that are not in the migration registry are listed as `unversioned`
and do not affect the exit code. From Python, `taosmd.store_probe.probe_store(dir)`
returns the same report (overall state plus per-database path, state,
`user_version`, `latest`, reason).

`--check` is the deploy pre-flight: it writes nothing and exits 1 when
any database in the data directory is behind (a pending schema step, a missing
stamp, or a vector store that needs its float32 conversion), so a rollout can
refuse to start against a store it would silently need to upgrade. Databases that do not exist
yet are reported as absent and are not treated as pending work by `--check`,
since each store builds its own on first open.

## Converting vectors to float32

Dense embeddings are stored as base64 little-endian float32 (about 4x smaller
than JSON text). A store written by an older release holds JSON embeddings:
it is still read as it is, mixed stores are searched row by row, and opening a
store never converts it or rewrites its marker, so releases that only read JSON
can still open it. Conversion is explicit and one-way:

```
taosmd migrate --convert-vectors          # human-readable result
taosmd migrate --convert-vectors --json   # machine-readable result
```

It works on `vector-memory.db` in the data dir and cannot be combined with
`--status`, `--check` or `--probe` (exit 2, nothing changed). The sequence is:

1. detect the store format (already converted: nothing to do; unknown or
   newer: refuse; a marker that conflicts with the rows, for example a
   binary-quant or late-interaction store, is refused before anything changes);
2. take an exclusive lock so no other process is using the store;
3. check free space for the backup and for the conversion;
4. write a verified backup with the sqlite backup API to
   `backups/vector-memory.<UTC time>.pre-f32.db` next to the store;
5. convert in one transaction, in bounded batches;
6. before committing, re-read every row from the backup: the new float32
   values must equal the cast of the originals, every other column must be
   unchanged, and 20 stored vectors used as queries must return identical
   top-10 results;
7. commit, run an integrity check, and keep the backup.

Any failure rolls back and leaves the store byte-identical. **Malformed rows**
(an embedding that is not valid JSON or base64 float32, is empty, has a
non-finite element, or has the wrong length for the store) are left exactly as
they are and listed in the output (and under `malformed` in the JSON). If more
than 1% of rows are unreadable the run is refused. At search time such rows
are skipped with a one-off warning rather than breaking the store; they are
never deleted or rewritten.

| code | meaning |
|------|---------|
| 0 | converted, or already current |
| 2 | refused, nothing touched (conflicting flags, a live writer, not enough free space, too many malformed rows, a mode conflict) |
| 3 | unknown or newer store format, nothing touched |
| 4 | failed and restored, the store is identical to before |
| 1 | unexpected error (the message names the backup path when one exists) |

## Release metadata trailer rule

`scripts/release_meta.py` parses changelog trailer lines with this rule. It normalises each line (NFKC, remove Unicode format/Cf and U+00AD, casefold, strip), then strips leading markup (whitespace, `>`, `#`, `-`, `*`, `+`, `_`, `~`, backticks, `|`, checkboxes, numbered/lettered list markers, `<!--`). A trailer attempt is a remaining line that starts with `migration`/`migrations` or `manual[\W_]*steps?`, optional whitespace, and a colon-like char (`:`, Unicode colon forms after NFKC, or `=`). An exact canonical form parses (`Migration: one-way`, `Migration: reversible`, `Manual-Step: <non-empty text>`); any other trailer attempt refuses with exit 2 naming file, line, and line text. Prose that merely mentions migration (e.g. `migrate`, `migrating`) is ignored. Trailer attempts inside closed ```/~~~ fences are ignored; an unclosed fence refuses. A confusable-key homoglyph followed by a colon-like char refuses. The key must be at the start of the line after list or quote markup is stripped, so `Note: Migration: one-way` is treated as prose and ignored, and a colon or `=` is required after the key, so `Migration - one-way` is ignored.

## Importing a legacy 0.4 `./data` tree

`taosmd migrate --import-legacy SRC [--data-dir DEST] [--apply]` copy-verifies
a legacy 0.4 data directory into the current data dir. It is a dry run unless
`--apply` is given, so it lists what would be copied and changes nothing.
It cannot be combined with `--probe` or `--check` (exit 2); run those without
`--import-legacy` to inspect the data dir.

The stores it recognises are the databases in the migration registry, the
`archive/` and `agent-memory/` directories and `agents.json`.

Every store is copied into DEST under a temp name and verified before anything
is renamed into place: SQLite databases via SQLite's online backup API plus
`PRAGMA integrity_check` and per-table row counts; plain files and directories
by sha256. A `keys/` folder is not copied: the command says so, because secrets sealed in
the archive open only with it. Copy it by hand before the new data dir is first opened.
Only after every item verifies are the temps renamed into place. On
any failure only the temp copies this run made are removed and the command
exits non-zero. The source is never modified, moved, renamed, or deleted.

The import refuses, with exit 2 and nothing written, when: SRC is the same as
DEST; SRC holds none of the recognised stores; DEST already holds one of the
stores being imported (it never overwrites or merges); DEST exists and is not a
directory; a source database has a non-empty `-wal` or a hot journal (stop the
writer first); or there is less than twice the source size free. The free-space
check runs against the nearest existing ancestor of DEST before DEST is created,
so a refusal leaves no empty directory behind.

### The legacy `./data` warning

Version 0.4 wrote CLI stores to `./data` under the current working directory;
the default is now `$TAOSMD_DATA_DIR`, else `~/.taosmd`. When you run the CLI
from a directory that still contains such a `./data` tree and you did not pass
`--data-dir`, it logs one warning per process listing the legacy stores found
(`archive/`, `agent-memory/`, `agents.json` and the databases) together with the
exact `taosmd migrate --import-legacy ./data` command. It never moves anything.
After a successful import the warning stops firing for that source, because the
resolved data dir now holds the stores; it fires only while the data dir lacks
them. It does not fire while `--import-legacy` itself is running.

The agent registry has its own, matching guard: a registry opened through the
default data dir also warns once if it finds a stranded `./data/agents.json`,
and moves nothing.

### Agent registry and a non-default data dir

`agents.json` lives in the served data dir. When you serve a non-default data
dir (`TAOSMD_DATA_DIR` or `--serve-data-dir`) that has no `agents.json` yet but
`~/.taosmd/agents.json` exists, the registry is copied once into the served dir
(never moved) with a `migrated_from` field, so gates, fan-out, stats and
librarian settings carry over. If both files exist the served one wins and a
single warning is logged when they differ; records are never merged. A default
registry that is valid JSON but not an object is skipped with a warning.

## Copy the data before an update

`taosmd [--data-dir DATA] backup --to DIR [--keep N] [--json]` makes one
consistent copy of the whole data folder while the server is running. Each run
creates a new folder named `taosmd-backup-<UTC time>` in `DIR` (mode 0700),
copies every SQLite database with SQLite's online backup API, then copies the
other files. The last line of the output is the path of the copy; `--json`
prints one object with `path`, `files`, `databases`, `bytes`, `seconds` and
`removed`. The copy includes `config.json`, which can hold access tokens, so
keep the backup private.

Exit codes: 0 means the new copy passed its check and has its final name. 1
means the copy failed; only that run's unfinished `.part` folder is removed and
older copies are left as they were. 3 means the command was refused and nothing
changed (missing data folder, no SQLite file in it, `DIR` inside the data folder
or the other way round, or a negative `--keep`). 4 means there is not enough
free space (less than 1.2 times the size of the data folder). Exit code 2 comes
from argument parsing (for example a missing `--to`).

Limits: each database is consistent in itself, but databases are copied one
after another, so the copy is not one single moment across every database.
Unfinished writes (`*.tmp`) are left out. A second run into the same `DIR` at
the same time ends with 1 (Windows has no such lock: do not start two there).
Links are copied as links; the command names each one, because what a link
points to is not in the copy. When the command is killed, a folder ending in
`.part` can stay behind: it is not a finished copy and may be deleted by hand.
`--keep N` (default 2) removes only older backup folders made by this command
for the same data folder after a new copy succeeds; `--keep 0` keeps all of
them.

To put a backup back by hand: stop the server, move the current data folder
aside, copy the backup in its place with its rights (`cp -a COPY DATA`, as the
user the server runs as), then start the server. Without `-a` the new folder and
`config.json` with its tokens can become readable by other users of the machine.
