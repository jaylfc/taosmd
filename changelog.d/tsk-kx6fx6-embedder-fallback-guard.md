### Fixed

- Vector memory: vectors of two different embedders are no longer mixed in one store, and a problem with vectors no longer stops taOSmd from recording.

  WHY: a store built with the ONNX MiniLM embedder, opened where `onnxruntime` could not load, silently fell back to the QMD embedder and could then store 768-dimension vectors beside 384-dimension rows. That damages the store. The other way round, an install that started without the model was refused completely once the model was there: ingest failed, so new turns were not even archived.

  WHAT: the store is checked after the embedder has really loaded. When its vectors do not belong to the embedder in use, no vector is written and nothing stored is changed. `add()` also refuses a vector whose length differs from the ones already stored.

- The HTTP server, MCP, CLI and the `taosmd.api` functions never refuse a turn because of the vectors. The store opens with vector writes and vector search off, logs one warning that says what to do, and archives every turn. Search then uses keywords, the archive and the knowledge graph. Turns taken in meanwhile are counted in `vector_failures`. This covers an embedder that does not load, a broken model file, another configured embedder, another storage format, and a store that does not record its embedder while none of its vectors has the length of the one in use. `VectorMemory.init()` called directly still raises `StoreModeMismatch`.

- `taosmd reindex` keeps hidden memories hidden. Before, a rebuild brought back everything hidden with `taosmd supersede`, the rows of an archived shelf and the retired chunks of a collection. Now they are re-embedded where they are, keep their id and audit history, and can still be restored. An old hidden row without an archive id is matched to its turn by text and project. If it records no project, the visible rows with the same text stay in place too. One old case is left: a memory hidden in an early version, stored without its archive id and its project, can come back if the same words were also archived in another project and have no vector there. `taosmd supersede --list-hidden` shows what is hidden. The output has a new `hidden=` count (`kept_hidden` in Python and HTTP).

- `taosmd reindex` works in the case it is meant for: moving a store to the embedder that is configured now. Before, the store was refused before `reindex` could start.

- A `reindex` that is cut short is remembered. It is reported when the store opens, by `taosmd reconcile` and by `GET /health` until it is run again and finishes. A turn stored by another process during a rebuild is neither lost nor stored twice.

- `reindex` checks the embedder before it clears anything. If the rows cannot be rebuilt it changes nothing, prints `REFUSED` with the reason and exits 1.

- When another process moves the store to another embedder, a process that still runs the old one notices at its next write or search. It logs one warning, turns its vectors off until it is restarted, and keeps archiving. It cannot run `reindex` either.

- Indexing a collection while vectors are off is refused with an error. Old chunks stay visible, the collection shows `error`, and a later run tries again.

- A changed document no longer disappears from search when its new text cannot get a vector. New chunks are stored first and the old ones are hidden only when all of the new ones are in. Otherwise the old text stays, the collection shows `error`, `files_failed` in its stats counts those files, and the next run tries them again.

- A batch sent again with the same ids, texts and project (`POST /ingest/batch`) after its vectors could not be stored is not archived a second time. Only the vector is tried again: the item counts as `ingested` when that works, else as `skipped` and in `vector_failures`. Another text under an id that has no vector yet is archived as a turn of its own. So is every item with a secret in it, because the archive holds it redacted and cannot tell whether it is the same one.

- A batch that stopped halfway, for example on `database is locked`, no longer loses the claims of the item it stopped at: they are extracted when the batch is sent again.

- `taosmd reconcile` restores the right turn when the same text was said more than once, and `readded` counts only vectors that were really added.

### Added

- `GET /health` has a `vectors` field: `on`, `reindex_needed` (some memories have vectors of another embedder), `rebuild_unfinished`, `off` (vectors are disabled, or the last one could not be made or was refused), or `unknown` (no store open yet, or a remote embedder that was not asked yet). `status` is unchanged.
- `taosmd reconcile` reports `other_length` (vectors of the agent that come from another embedder) and `unfinished`, and prints the `reindex` command when it is needed. With repair it also finishes a `reindex` that was cut short, unless a row without an archive id has the same text as a turn that has no row with its id. That includes the turn's own old row, so an agent with old hidden rows always needs `reindex` here. Then it leaves that text alone and keeps reporting `unfinished`, so that a hidden memory never comes back by mistake. Run `taosmd reindex` again to finish; `missing` may not count such a turn.

### What to do when a warning appears

The embedder could not be loaded: install `taosmd[onnx]` (for a sentence-transformers store, install `sentence-transformers`), check the model files (`scripts/setup.sh`) and restart. Turns archived meanwhile get their vectors with `taosmd reconcile --agent NAME`.

The store was built with another embedder, for example because the model was missing at first:

1. Stop taOSmd, and every other process that uses the same data directory.
2. Run `taosmd reindex --agent NAME` for each agent that has memory. `taosmd reindex --check` lists the registered agents and changes nothing. Agents can be done one at a time; the ones left are named at each start.
3. Start taOSmd again.

If the change was not wanted, set the old embedder again instead. Nothing was changed.

### Upgrade and rollback

- Nothing to switch on, and no stored data is converted when a store is opened.
- An install without the model records the embedder really in use (`qmd:qmd`) with its first vector.
- Going back to v0.5.43 works, also after a `reindex`: it opens the store, finds the memories, adds new ones and keeps hidden ones hidden. Finish a started `reindex` first. v0.5.43 does not have the protection above, and it refuses a store whose recorded embedder is not the configured one, so run `reindex` for every agent before going back if the warning about another embedder is showing.

### Known limitations

- Rows are recognised by vector length. Two embedders of the same length cannot be told apart, so `reindex` refuses to move one agent between them while rows of other agents stay in the store. A store with a single agent can be moved.
- A store in another storage format (binary-quant, late-interaction) can be rebuilt only when it holds no rows of other agents.
- Late-interaction stores have no length check, and rows copied in by sync merge are not checked.
- While vectors are off, `taosmd reconcile` shows `other_length` as 0 and does not print the `reindex` command. The warning logged when the store opens does.
- While vectors are off, turns taken in meanwhile are found through the archive and the knowledge graph, not by keyword search over vector rows.
- Until every agent is reindexed, the store holds two vector lengths, and vector search does not find the memories of the agents still to do. If those are the majority, vector search fails for the agents already done; `taosmd.api.search` then answers from its other sources and a direct `VectorMemory.search()` raises `ValueError`, as in earlier versions.
- Rows added directly through `VectorMemory.add()` with no archived turn are removed by `reindex` and not rebuilt, unless they are hidden. Rows with no agent are not touched.
- A process that was already running with the old embedder keeps archiving after the rebuild, but it cannot write or search vectors until it is restarted.
