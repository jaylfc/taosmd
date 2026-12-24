### Fixed

- A turn whose claims or vector write failed gets them back, and a claims failure no longer stops a turn or a batch.

  WHY: `ingest` wrote the archive, then the vector, then the claims. If the vector write raised (for example `database is locked`), a retry with the same `source_id` answered `duplicate` and left the turn without vector and claims. `reconcile` brought back the vector but never the claims. In a batch, a claims store that failed every time stopped the batch at the same item on each resend.

  WHAT: the claims of a turn are written before its vector, all of them or none. A failed claims write stops nothing: the result says how many turns have no claims (`claim_failures`), and they are remembered and restored later. A retry of an archived turn that has no vector now makes its claims and its vector from the archive, without a second archive row. A batch resend and a retry add no vector when an old memory without an archive id has the same words: such a turn gets its facts back but no search entry. A retry through `ingest` also adds none when any hidden memory of the agent has the same words. This also stops a batch sent again from making a hidden memory of an early version searchable.

  A turn sent again by a second process (for example the CLI beside the server), or retried during a `reconcile`, gets one search entry. In a batch it got two before.

  EXAMPLE: claims.db is locked while three items are imported. Before, the batch raised at the first one. Now all three are stored and searchable, the reply has `"claim_failures": 3`, `/stats` shows `"claims_pending": 3`, and the next ingest that works (or the next start) makes the claims.

- A store marker that another process keeps changing no longer ends in `RecursionError`. After 20 checks vectors are turned off (turns are still archived), or `StoreModeMismatch` is raised for a caller that does not degrade. A store that fails to open for any reason closes its database connection.

### Added

- `ingest`, `ingest_batch`, `reconcile`, `reindex` and a collection index report `claim_failures` when it is above 0 (HTTP, the MCP tool, `taosmd collections index` / `list`, `taosmd reconcile` and `taosmd reindex`). It does not set `degraded`.
- `reconcile` restores missing claims and replies with `claims_restored` (claim rows added) and `claims_unchecked` (turns that had not been looked at). `reconcile --check` only counts them (`claims_unchecked` is `null`, printed as `unknown`, when claims.db cannot be read). Like every command that opens the stores, `reconcile --check` and `reindex --check` first restore up to 200 remembered turns. Both are printed; no status or exit code depends on them. `reindex` makes the claims of the turns it adds.
- `GET /stats` has `claims_pending`: turns waiting for their claims, for the scope asked. They come back by themselves: up to 20 after an ingest that wrote claims, up to 200 when the stores open; such a pass ends after about 5 seconds and the rest waits for the next one.

### Upgrade and rollback

- Nothing to switch on and nothing to convert.
- One-time cost: the first `taosmd reconcile` after the upgrade reads every old turn that has no claims, about 19 ms each for a turn without facts. It comes after the repair of the vectors, can be stopped and run again; turns already done are not read again.
- Going back to the previous release works. It ignores the pending keys in `vector-memory.db`, so turns still waiting stay without claims there until you upgrade again.

### Known limitations

- A claims write that fails waits for the SQLite busy timeout once per call, and once more in the call that opens the stores while turns are waiting.
- If the pending note cannot be written either, the turn is found only by `taosmd reconcile`.
- A turn retried through `ingest` while vectors are off is not changed; `reconcile` or `reindex` finishes it. A batch sent again then still makes missing claims and counts the item in `vector_failures`, as before.
- Python clients in remote mode do not send `source_id` for a single turn, as before, so their retry is a new turn.
- A batch item (`/ingest/batch`) without a vector, sent again through `ingest` with its id as `source_id`, is archived a second time, as before.
- Python clients in remote mode do not send `source_id` for a single turn, as before, so their retry is a new turn.
- A batch item (`/ingest/batch`) without a vector, sent again through `ingest` with its id as `source_id`, is archived a second time, as before.
