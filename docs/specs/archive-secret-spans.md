# Encrypted secret spans in the raw archive

Status: D1 and D2 RULED by Jay 2026-11-10 (both as recommended, section 9).
Implements his 2026-11-10 ruling (option 1). No code ships with this document.
Cards: tsk-xk3rux (1), tsk-s4bg4o (2), tsk-v3u74k (3), tsk-un3xer (4, held).

## Goal

The raw archive is the permanent, word-for-word record. Today `Archive.record`
rewrites secrets to `[REDACTED:<kind>]` before the JSONL write, so the raw copy
loses bytes (and false positives, see tsk-ycyw7m, mangle ordinary prose for good).

Jay's ruling: raw stays byte-verbatim; every matched secret span is stored
ENCRYPTED inside the raw record; every readable or derived view (bus reads,
search, vector, claims, exports) shows the redacted form.

## 1. What is wrong today (measured on master 48db90a6)

- `archive.py` `record()` calls `redact_secrets` on `summary` and on the string
  values of `data` under the keys `content`, `text`, `msg`, `query`, `body`, and
  writes the redacted text to JSONL, `archive_index.data_json` and `archive_fts`.
  The original secret bytes are gone.
- It assigns `data[key] = ...` in place, so the caller's dict is mutated.
- The FTS loop indexes `content`, `text`, `msg`, `query`, `tool`, `result`,
  `error`. `tool`, `result` and `error` are never redacted, so a secret in a tool
  result lands in plaintext in the JSONL, in `data_json` and in `archive_fts`.
- `redact_secrets` applies patterns one after another to the already-rewritten
  string. Match offsets are relative to a mutated string, and a later pattern can
  match inside an earlier placeholder. It cannot produce spans of the original.

## 2. Span finder

New pure function in `taosmd/secret_filter.py`:

    find_secret_spans(text: str) -> list[SecretSpan]   # SecretSpan(start, end, kind)

- Runs every pattern against the ORIGINAL string, never a rewritten one.
- Overlaps MERGE, they are never dropped. Sort candidates by (start asc,
  length desc, pattern index asc) and walk them: a candidate whose start is
  before the current span's end extends that span to `max(end, cand.end)`;
  otherwise it opens a new span. A merged span keeps the `kind` and placeholder
  of the candidate that opened it; every contributing kind counts as found.
  Output is sorted and disjoint. Dropping an overlapping candidate is a leak:
  `password=abc-----BEGIN PRIVATE KEY-----\n...` would keep `password_field`
  (ends at the first newline) and drop the key block, leaving the key body in
  the clear (measured on PR #690). Longest-first dropping is no better: it
  keeps the key block and leaves `password=abc` in the clear. Only the union
  covers both, and it matches today's `redact_secrets` output on all 27
  existing `SECRET_CASES`.
- Offsets are Python `str` code point indices (what survives a JSON round trip),
  not byte offsets.
- For patterns with a capture group (`aws_secret`, `generic_api_key`,
  `password_field`) the span is the WHOLE match, the same text `redact_secrets`
  replaces today, so the readable view does not change shape.
- `redact_secrets` is reimplemented on top of it (splice placeholders over the
  spans) so there is exactly one detector. Its return shape is unchanged.

## 3. Scan scope

One scope, used for encryption AND for every derived copy: every string leaf of
`data`, walked recursively through dicts and lists, plus `summary`. A leaf is
addressed by a JSON path list, e.g. `["data", "result"]` or
`["data", "messages", 3, "content"]`. Non-string leaves are untouched.

## 4. On-disk record shape (schema v2)

The stored line carries the event exactly as today, except:

- each string leaf that had spans holds the REDACTED form (placeholders spliced
  over the spans), so every existing reader sees what it sees today;
- a new top-level key `enc_spans`: a list of
  `{"path": [...], "start": int, "end": int, "kind": str, "kid": str,
  "nonce": b64, "ct": b64}`, where `start`/`end` index the ORIGINAL leaf string;
- a new top-level key `"secret_schema": 2`. Rows without it are legacy: their
  redaction is permanent and nothing can recover it.

`reveal(event) -> event` decrypts each span and rebuilds each original leaf by
walking the redacted leaf left to right: copy text up to the placeholder,
emit the plaintext, skip the placeholder. The result must equal the caller's
input byte for byte (leading/trailing whitespace and non-ASCII included).

The existing line `sha256` keeps covering the stored line (placeholders plus
ciphertext). No hash of any plaintext secret is stored anywhere: a plain digest
of a short password is a dictionary oracle. The AEAD tag is the integrity check.

Direct JSONL readers (`session_catalog._read_archive_file`, the catalog line
fallback, `verify_day`, `export_day`, `catalog_pipeline`) parse each line into a
dict and ignore keys they do not use, the same way they ignore `sha256` today
(read 2026-11-10). They see the redacted form with no change.

## 5. Crypto

- AEAD: AES-256-GCM from the `cryptography` package
  (`cryptography.hazmat.primitives.ciphers.aead.AESGCM`), 12-byte random nonce
  per span from `os.urandom`.
- Associated data binds a span to its place:
  `json.dumps([timestamp, event_type, path, start, end, kind, kid])` (compact,
  sorted). A span copied into another record, field or position fails to decrypt.
- No home-made primitives, no Fernet (it is AES-CBC plus HMAC with no AAD).

## 6. Keys

- Every span records its `kid`. Rotation = mint a new key and new kid for new
  writes; old keys stay readable forever. Rows are NEVER re-encrypted or
  rewritten (the archive is append-only).
- Key provider interface, chosen at `Archive.init()`:
  - taOS present: the key lives in taOS Secrets (Jay's ruling).
  - Standalone taosmd: a local key file `~/.taosmd/keys/archive-<kid>.key`,
    mode 0600, directory 0700, created on first init if absent. This is MY
    extension of the ruling, so standalone still works without taOS; it is
    decision D2 below.
- The key never lives under the archive dir, is never written to the index, and
  is excluded from export and backup of the archive itself.
- `Archive.init()` fails LOUD if a key cannot be loaded or created. It never
  falls back silently at `record()` time.

## 7. Read and derive paths

Because the stored leaves are already redacted, every current reader shows the
redacted form with no change: `search_fts`, `query`, `get_event`, `recent`,
`export_day`, `verify_day`, the session catalogue and the bus (which reads the
index). `VectorMemory.add` keeps its own redaction; claims get redacted text via
tsk-oisysv.

The only path that touches a key is an explicit `Archive.reveal(event)` (and a
CLI `taosmd archive export --reveal` built on it). It is NOT exposed by
`http_server.py`, the bus, or MCP. Any future remote route needs its own spec.

## 8. Cards, in order (all labelled security, each PR needs Jay's per-PR word)

1. **Copy-before-transform + derived-copy leak.** `record()` deep-copies `data`
   before any change, so the caller's dict is untouched. Apply the section 3
   scope to `data_json` and `archive_fts` (closes the `tool`/`result`/`error`
   leak). Raw JSONL behaviour unchanged in this card. Pure, no crypto.
2. **`find_secret_spans`** per section 2, with `redact_secrets` rebuilt on it.
   Tests: the three prose strings from tsk-ycyw7m return no span; overlapping
   matches merge per the rule (a key block starting inside a password span is
   fully covered); a mutation that swaps the tie rule goes red.
3. **Codec + key provider + `reveal`** (no wiring into `record()` yet).
   Tests: `reveal(encode(x)) == x` for padded, multi-line and non-ASCII input;
   one flipped byte in `ct`, `nonce` or any AAD field makes decrypt refuse;
   key file is created 0600; init with an unreadable key fails loud.
4. **Wire into `record()`** (schema v2 lines) + `export --reveal`. Positive
   control: after `record()` of a known token, the token's bytes are absent from
   the JSONL file, `data_json` and `archive_fts`, and `reveal` returns it.

## 9. Decisions (ruled 2026-11-10: D1 core, D2 key file)

- **D1 (dependency):** `cryptography` is only in the `registry` and `dev`
  extras today. Recommended: promote it to a core dependency (wheels exist for
  x86_64, aarch64 and macOS), so the only runtime failure left is key I/O.
  Alternative: keep it optional and, without it, write today's permanent
  redaction with no `enc_spans` (raw stays lossy on those installs).
- **D2 (standalone key):** a 0600 key file under `~/.taosmd/keys/` when taOS is
  absent (recommended), versus requiring taOS Secrets and so no encrypted spans
  in standalone.

## 10. Per-record data keys, hybrid wrap and spool (tsk-q6yxdv, rebuilt)

This section replaces the X25519-only wrap first proposed for tsk-q6yxdv. Plan:
the 2026-12-03 hybrid wrap plan (algorithm ids, failure surface, spool option C).

Each record with at least one secret span gets a fresh random 32-byte data key
(DEK) with a 16-hex `dek_id` and a random 32-hex `line_key`. The DEK encrypts the
spans (AES-256-GCM); the stored leaf holds the redacted form. The DEK is never
written to the archive line. Scope is every string leaf of `data` plus `summary`,
found once on the original text; the index and FTS copies are the same redacted
tree, so every readable view shows what the line shows. (This replaces the per-span
`path`/`v`/`alg`/`kid` entries of the first rebuild; nothing of that shape shipped.)

Line shape (`secret_schema: 2`):

- `seal`: `{v: 1, alg: "A256GCM", line_key, dek_id, n, lost, tree, paths}`.
  `n` is the number of entries, `lost` the number of spans that could not be sealed
  (they stay redacted), `tree` the SHA-256 of the redacted tree, `paths` the SHA-256
  of `enc_paths`.
- `enc_paths`: each distinct leaf path once (a list of dict keys and list indexes).
- `enc_spans`: `[{p, start, end, kind, replacement, z, nonce, ct}]`; `p` indexes
  `enc_paths`, `start`/`end` are code point offsets into the original leaf.
- Size is bounded. If the canonical path table would exceed 64 KB or half the size of
  the canonical input, or there are more than `CAP_SPANS` (256) spans, the record
  seals ONE `tree` entry instead (`p: -1`, no path table, `enc_paths: []`): the
  original `{summary, data}` tree as compact JSON, zlib-compressed (`z: 1`) when that
  is smaller, at most 256 MB when inflated (a larger tree is not sealed: that record is
  redacted with `"sealing": "unavailable"`, because reveal could not open it).
  Reveal restores summary and data whole, key order included.
- The honest bound: a line is the redacted record (what master writes) plus the
  sealed copy, and the sealed copy is at most 1.4x the input plus 80 KB (a tree entry
  is the compressed input in base64, at most 1.34x; measured 0.5x to 1.1x). So for
  text with ordinary long secrets the whole line stays under 2x the input (tokens,
  keys, bus messages: 0.5x to 0.9x measured). It is NOT under 2x for short secrets
  with long placeholders: `pwd:` plus 8 random characters (12 characters) becomes
  `[REDACTED:password]` (19), so the redacted record alone is 1.5x the input, as on
  master, and with the sealed copy the line measures 2.33x. That is flat, not
  amplifying; the tests assert `growth over the redacted record <= 1.4x input + 80 KB`
  for these shapes and `line <= 2x input + 80 KB` for the others.

AAD of entry `i` (AES-256-GCM, fresh 12-byte nonce each):

    canonical(["taosmd-seal", v, alg, line_key, dek_id, seq, app_id, agent_name,
               project, event_type, timestamp, n, lost, tree, paths])
    + b"|" + canonical([i, p, start, end, kind, replacement, z])

`canonical(x)` is `json.dumps(x, sort_keys=True, separators=(",", ":"),
ensure_ascii=True)` encoded as ASCII. The values are those stored on the line, so the
AAD is rebuilt from the line itself. `seq` is allocated inside the archive
transaction, so the spans are encrypted after it is known and the wrap (blocking,
off the event loop, before the transaction) is made first. Reveal is all or nothing:
a missing, extra, reordered or altered entry (every field of an entry is bound), an edited line field, a changed
redacted text or path table, or a wrap that does not open raises; there is no partial
result. Lone surrogates are sealed with `surrogatepass`; a span that cannot be
encoded is counted in `lost` and stays redacted while the rest are sealed.

### Wrap, in this order

1. **Hybrid** (normal). HPKE from the `cryptography` package: KEM `MLKEM768_X25519`
   (X-Wing), HKDF-SHA256, AES-256-GCM. Nothing is hand made. HPKE `encrypt` takes
   `info`, not AAD, so `v`, `alg`, `line_key`, `dek_id` and `recipient_kid` are bound
   through `info`: it feeds the key schedule, so a changed value fails to open.
   Entry in `keys/wraps/<recipient_kid>.jsonl`:
   `{v, alg: "HPKE-MLKEM768X25519-HKDFSHA256-A256GCM", line_key, dek_id,
   recipient_kid, wrapped_dek}`. About 1.6 KB per sealed record (base64); only
   records with secrets are sealed. Every new wrap, hybrid or spool, is read back from its log
   and opened before the line is written; one that does not give the same key is cut off
   again and the next way in this list is used. The read can come from the page cache, so
   this catches mistakes of taosmd and of the file system, not a disk that fails later.
2. **Spool** (the hybrid wrap cannot run on this install, or its key fails the
   round trip). One 32-byte key per spool file, `keys/spool/<kid>.key` (0600, dir
   0700, created exclusively, fsynced, read back before first use). Entry in
   `keys/wraps/spool-<kid>.jsonl`:
   `{v, alg: "A256GCM-SPOOL", line_key, dek_id, kid, nonce, wrapped_dek}`, fresh
   random 96-bit nonce, `v`, `alg`, `line_key`, `dek_id`, `kid` in the AAD. After
   2^20 wraps the next wrap starts a new spool key.
3. **Redaction** (neither works): the secret is replaced by its placeholder and the
   line carries `"sealing": "unavailable"`. This is permanent for that line.
   A secret is never written in the clear and never wrapped with a classical-only key.

The wrap entry is fsynced before the archive line is written, so a crash can leave
an orphan wrap but never a sealed line whose DEK cannot be opened. The archive line
is never rewritten: whether a DEK is spooled or hybrid is read from the wrap logs,
not from the line.

### Who can read a sealed secret

Until its re-wrap, anyone who has a copy of both the archive and the `keys/` folder
(the spool key and the spool log) can read a spooled secret. After the re-wrap the same
is true of the archive and the hybrid private key, which is also in `keys/` today. So
sealing protects the archive on its own, for example a copied archive or index; it does
not protect a copy of the whole data directory. What was checked: `taosmd migrate
--import-legacy` copies the archive and not `keys/`, and says so; `export_day` returns the
stored lines (redacted text plus ciphertext) and no key; the sync merge covers the vector
and graph databases, neither the archive nor `keys/`. A copy of the data directory made by
hand or by another program does carry both. That is right for a full restore copy, which
must be protected like the keys themselves; a copy to share or keep off-site leaves `keys/`
out and cannot open the sealed secrets. Old copies count too: someone who kept
the spool key and log from before the re-wrap can still open those secrets.

### Keys

`keys/install_key.json` (0600): `{v, alg: "MLKEM768+X25519", x25519_private,
mlkem768_seed}`. `keys/install_public.json`: both public keys and `kid`, the SHA-256
of `[v, alg, x25519_public, mlkem768_public]`. Created atomically (temp file,
fsync, hard link, never replacing) and only when the first secret needs sealing, so
opening a store, or recording text without secrets, writes no key (the open probe
only looks at writability). An existing key that cannot be read is never replaced and
no key is minted when any listing fails or hybrid wraps already exist: the state
becomes `spooled` and the log says to restore `keys/` from backup. The private key is
authoritative: a damaged public file is reported (`public_key_file`) and rebuilt on
the next write; an intact public file the private key does not reproduce means a
damaged or swapped private key, and sealing falls to the spool. The key file identity
is checked before every wrap, so a deleted or replaced key is never sealed to from
memory. Keys never live inside the archive directory: the default is beside the
index; if that is inside the archive directory sealing is refused
(`keys_dir_in_archive`, the archive still works) and every archive scan skips any
`keys/` directory. Unknown `v` or `alg` is refused with a clear error,
there is no classical fallback. Appends write every byte or raise, and a failed
append is truncated back. keywrap has two cross-process locks (`keys/.keywrap.lock`
for keys and the hybrid log, `keys/.spool.lock` for the spool, always taken in that
order) with a bounded wait (2 s): past it the wrap falls to the spool; a spool lock
that stays busy is tried three times in all (a line is never written before its wrap
is durable, so the key is not queued in memory) and only then is the secret
redacted, counted in `counts.lock_redacted` and reported as `lock_timeout`. Cost: a
secret record can wait about 8 s (2 s for the hybrid lock, three 2 s spool waits) and
is then permanently redacted. The wrap happens before the archive write lock, off the
event loop, so plain records and the loop are not delayed (measured: plain records
42 ms worst while a secret record waited 8.0 s). Seq order is the order records reach
the write lock, so a secret record that waits can get a later seq than a plain record
that started after it. A forked child resets all lock state (`os.register_at_fork`:
key locks, index locks, sealer locks).

### Sealing state

Sealing has its own state: `ready`, `spooled` (with a reason code) or
`unavailable`. Archive init never raises for it, and a failure to seal never loses
a turn. `/health` also says `spooled` while any
spool log is still on disk, even when new secrets get the hybrid wrap again. The state follows the last real outcome (a transient hybrid failure spools,
and hybrid is retried at least every 5 s, so one fault does not demote a process for
its life). Hybrid is `ready` only when a wrap to the public key opens with the private
key at init; an intact public key beside a damaged private key is `spooled`. The
log carries one ERROR per start with the plain-language cause and fix; `/health`
shows the state enum only (`"sealing": "ready" | "spooled" | "unavailable" |
"unknown"`) and `status` stays `ok`; an entry ends with its store (close or garbage
collection). `/health` also has `sealing_redacted`,
true when a secret was blanked since the process started. Reason, counts and fix text are in
`ArchiveStore.sealing_status()` and never go on an unauthenticated route. A blanked secret is
gone for good, so the number of such records and the time of the last one are kept in
`archive_settings` and outlive a restart; `GET /stats` shows them under `sealing`, with the
number of keys waiting for a re-wrap. The count is written after the record is committed: if it
fails, or the process dies in between, the record is safe and the count is one short. Deleting `archive-index.db` resets the total.

### One install key per store

The id of the install key is kept in `archive_settings` (`sealing_install_key_id`) from the
first record sealed with it. While it is set, taosmd makes no other install key and seals to no
other: if `keys/` does not hold that key, the state is `spooled` with the reason `key_replaced`.
So a store that ran for a while without its `keys/` loses nothing when the folder is copied back:
spool files have names of their own and survive the copy, and the re-wrap then moves them. If the
old key is gone for good, `await archive.accept_install_key()` gives it up; secrets sealed with it
can then never be opened. It also works when only the key files are gone: hybrid logs and
unusable key files that are in the way are renamed to `*.given-up`, never deleted. When the key
works it does nothing. The id goes with `archive-index.db`: without that file, a store without
`keys/` cannot know that it had a key, and makes a new one.

### Directory syncs

The parent of every key directory taosmd creates is synced. When a directory sync fails, the
wrap still counts: failing it would blank the secret for good to avoid a possible loss. The
failure is logged and tried again at the next directory sync. Accepted risk: if the power fails
after a sync error and before a retry succeeds, the key folder entry can be lost and that secret
no longer opens; its redacted record stays. The folders of the archive follow the same rule.
`unsynced_key_dirs` in `sealing_status()` and in `GET /stats` is above 0 while a sync is owed. No spool file or key is deleted
until `wraps/`, `keys/` and the folder above it are synced without an error.

### Re-wrap

It runs on open, in the background, on close, and when a hybrid wrap succeeds after this
process had to spool. On open and close it is limited in time, and a step that does not return
(a stalled disk) is left behind after 5 more seconds, so open and close always go on.


When the hybrid wrap is ready, `rewrap_spool()` runs off the event loop in bounded
batches (200 entries) and takes NO archive lock: it only touches key files, under the
keywrap file locks (and one step at a time per Sealer), so records are not stalled by
it and a task left behind on a finished event loop cannot strand a lock. It closes
the active spool file (clears `spool/current`); for each closed spool file opens every
entry, hybrid-wraps it (skipped when a verified hybrid wrap already exists: hybrid
wins), opens the new wrap and compares, appends and fsyncs once per batch; verifies
from what is on disk, in batches and without the spool lock; and only then unlinks the
whole spool file and its key. Before each batch, and again under the spool lock before
any unlink, the install key file is re-read: if it was deleted or replaced since the
pass verified against it, nothing is deleted and `counts.rewrap_aborted` is
incremented. An entry that does not open, a line that does not parse, an entry that
names another spool key, an empty or missing log, or an unfinished final line keeps the
file and key. A directory that cannot be listed aborts the pass. A spool key that no log
names is never deleted: it is counted as `orphan_spool_keys` in `sealing_status()`.
A closed spool file is streamed, 200 entries at a time, never read whole: it is moved
in two phases (wrap every entry, then verify every entry from disk), and what a pass
finished is written to `keys/spool/<kid>.progress` (replaced atomically, not fsynced:
it is a hint, bound to the hybrid key id and the exact file size, and one that does
not match is ignored, which only costs repeated work). The next open continues from
there, so every bounded drain moves entries out of the spool and a file of any size
finishes over several opens. `sealing_status()["spooled_entries"]` counts the entries
not yet moved to the hybrid log. A progress note may skip WRAP work and nothing
else: a spool file and its key are deleted only after a verify that read every spool
entry, from entry 0, against the hybrid log, and after a delete gate that hashes the
whole hybrid log again. While it verifies, a pass hashes the hybrid log in segments
of at most 8 MiB (one segment per step, so a big log is hashed in small steps, and
every byte a batch may read is hashed before it is read) and the note keeps the list
of segment hashes. A verify too long for one drain may be resumed in a later pass,
which trusts the earlier segments without hashing them again, but only when the note
names the same hybrid log (device, inode, size not smaller, a hash of the last 4 KiB,
and a hash of the hybrid entry that matched the last verified spool entry); any
mismatch, or a note without that binding, restarts the verify from entry 0 without
redoing the wrap. The gate runs under the spool lock just before the unlink: it
hashes every segment again, from 0 up to the noted size, and compares. On any
mismatch (wraps zeroed or changed in the verified part of the log, same size and
inode) nothing is deleted, the note is dropped and the next pass wraps what is
missing and verifies again from 0. The gate is the one step that may run past the
drain budget, once per spool file; hashing costs about 4.6 ms per MB, so the other
processes' spool lock (2 s wait) is held for that long: a hybrid log beyond roughly
400 MB would hold it longer than they wait.
A defective file (an entry that does not open, an
unparseable line, an unfinished last line) is kept with its key, and its progress
note is dropped when its pass ends, so the next pass looks at the whole file again
(a restored spool key, say, then lets it finish).
Measured on a 100,001-entry spool file (the fourth review's case; before: init 8.9 s,
close 17.6 s, peak RSS 332 MB, nothing moved): with the default budgets each open
took 1.04 to 1.13 s and each close 5.0 to 5.2 s, about 6,000 entries moved per open and
close, peak RSS 48 MB to 63 MB (the growth is the offset index of the hybrid log, a few
dozen bytes per entry). The rate here is about 1,000 entries a second, mostly fsync
time on this disk, so a spool this size takes about 17 open and close cycles to finish.
The hybrid log is read through the offset index, so peak memory does not grow with the
log (measured: 54 MB log with 30,000 wraps, 600 spooled keys: RSS 46 MB to 57 MB;
before, 57 MB to 309 MB). Every step is crash safe: each `dek_id` opens after a crash
at any point and a re-run finishes the job.

The install key is checked again under the spool lock before the unlink, but there
remains a window of a few syscalls between that final check and the unlink in which
the key files can be deleted from outside: it cannot be locked against an outside
deletion, and such a deletion leaves the spool file already removed.

When it runs: `init()` runs a pass bounded to `INIT_DRAIN_SECONDS` (1 s) so a process
that opens the store, records and exits still makes progress, and leaves any rest to a
background task; `close()` cancels that task and drains for at most
`CLOSE_DRAIN_SECONDS` (5 s). Whatever is not drained stays on disk and is drained at
the next open; nothing is lost. `close()` also waits for records in flight, for at most
`INFLIGHT_WAIT_SECONDS` (5 s): a record abandoned mid-wrap on an event loop that no
longer runs can never finish, so past that `close()` logs a warning and closes anyway
(an unreferenced wrap is harmless, and that record's caller never got an id). The write
lock is per event loop, so a store opened on one loop works from another.

Measured on an Orange Pi 5 Plus (aarch64, 8 cores, 16 GB, Python 3.12.7,
cryptography 51.0.1, warm cache, load about 1; one short run, not a benchmark):

| Step | Result |
|---|---|
| first wrap (mints the key, self-test) | 8 ms; later wraps 1.1 ms |
| `record()` plain, 200 records | p50 0.7 ms, p95 1.2 ms |
| `record()` with a secret, 200 records | p50 3.0 ms, p95 3.3 ms |
| `reveal()`, 200 sealed lines | p50 0.6 ms, p95 0.6 ms |
| 10,000-entry spool, init (1 s budget) | cycle 1 1.04 s, cycle 2 1.09 s |
| 10,000-entry spool, close (5 s budget) | cycle 1 5.14 s, cycle 2 4.31 s |
| 10,000-entry spool, entries left | 1,600 after cycle 1, 0 after cycle 2 |
| delete gate hash rate (50 MB) | about 1,210 MB/s: 2 s at about 2.4 GB of hybrid log, 6 s at about 7.3 GB |
| peak RSS of the run | 80 MB |

The gate stays under the 2 s spool lock wait up to about 2.4 GB of hybrid log on this
board, so the 400 MB figure above is conservative here (it comes from the slower
development box). Not measured: real power loss, other ARM boards, Windows, macOS.

### Reveal and operations

`ArchiveStore.reveal(event)` returns the caller's original input byte for byte. Python
API only: no HTTP, MCP or bus route. Lines without a seal (written before
sealing, or redacted) are unchanged and stay as they are. Rebuild keeps sealed lines
and ids (it re-derives the index from the already redacted leaves). Dependency:
`cryptography>=50.0.0` (OpenSSL 3.5+ for ML-KEM); musl armv7 is unsupported. Anything that
copies the data directory (backup, sync, export of the folder) must treat `keys/` like
the install private key. Deleting a spool key is not a secure erase on SSDs,
copy-on-write file systems or backups.

Argument types are checked before any write, as master did for the summary: a
non-string summary, a non-dict `data` or an `event_type`/`agent_name`/`app_id`/`project`
the index cannot bind raises TypeError. Callers that cut a summary from message text
(`api.py`, `service.py`) detect on the full text first (`safe_summary`), so no
fragment of a secret survives in a truncated summary.

Not wired: the reason, counts and fix text are in `ArchiveStore.sealing_status()` only;
the probe output and dashboard are not changed in this card (they need a design
decision about what an unauthenticated or shared surface may show).

Key identity: a failed round trip is sticky for that key file (until it changes), the
self-test runs once per key identity whoever loads the key first (a reveal included),
and hybrid logs that name a different key than the private key derives mean
`roundtrip_failed`, never a silent new identity; a damaged private key never mints,
and a public file is written only from a key that passed its round trip and agrees
with the existing logs. A spool key is deleted only by the re-wrap of its own closed
file, after this pass verified at least one entry naming it, with the log unchanged
since it was read. The reveal index keeps `dek_id -> (offset, length)` and reads an
entry on demand; a log that vanishes between stat and open reads as empty and the
lookup rescans. Directories: sealing is refused (`keys_dir_in_archive`) when either
the archive or the keys directory contains the other, and scans skip only files named
like wrap logs (`<64 hex>.jsonl`, `spool-<16 hex>.jsonl`) under `<keys_dir>/wraps`,
compared by prefix; any other file there is archive data. Hybrid is retried after
`keys_dir_unwritable`. Reveal copies only the containers on the path of each restored
leaf (iterative), so depth is limited by JSON, not by recursion.

Known limits: the secret detectors are quadratic on some inputs (unchanged from
master); the size bound above; a lone surrogate or an integer beyond 64
bits in an unscanned field breaks `rebuild()` exactly as on master (separate card).
