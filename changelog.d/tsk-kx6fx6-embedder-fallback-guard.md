### Fixed

- Vector memory: vectors of two different embedders are no longer mixed in one store, and a problem with vectors no longer stops taOSmd from recording.

  WHY: a store built with the ONNX MiniLM embedder, opened where `onnxruntime` could not load, silently fell back to the QMD embedder and could then store 768-dimension vectors beside 384-dimension rows. That damages the store. The other way round, an install that started without the model was refused completely once the model was there: ingest failed, so new turns were not even archived.

  WHAT: the store is checked after the embedder has really loaded. When its vectors do not belong to the embedder in use, no vector is written and nothing stored is changed. `add()` also refuses a vector whose length differs from the ones already stored.

- The HTTP server, MCP, CLI and the `taosmd.api` functions never refuse a turn because of the vectors. The store opens with vector writes and vector search off, logs one warning that says what to do, and archives every turn. Search then uses keywords, the archive and the knowledge graph. Turns taken in meanwhile are counted in `vector_failures`. This covers an embedder that does not load, a broken model file, another configured embedder and another storage format. `VectorMemory.init()` called directly still raises `StoreModeMismatch`.

- `taosmd reindex` keeps hidden memories hidden. Before, a rebuild brought back everything hidden with `taosmd supersede`, the rows of an archived shelf and the retired chunks of a collection. Now they are re-embedded where they are, keep their id and audit history, and can still be restored. The output has a new `hidden=` count (`kept_hidden` in Python and HTTP).

- `taosmd reindex` works in the case it is meant for: moving a store to the embedder that is configured now. Before, the store was refused before `reindex` could start.

- A `reindex` that is cut short is remembered. It is reported when the store opens, by `taosmd reconcile` and by `GET /health` until it is run again and finishes. A turn stored by another process during a rebuild is neither lost nor stored twice.

- `reindex` checks the embedder before it clears anything. If the rows cannot be rebuilt it changes nothing, prints `REFUSED` with the reason and exits 1.

- Indexing a collection while vectors are off is refused with an error. Old chunks stay visible, the collection shows `error`, and a later run tries again.

### Added

- `GET /health` has a `vectors` field: `on`, `reindex_needed` (some memories have vectors of another embedder), `rebuild_unfinished`, `off`, or `unknown` (no store open yet). `status` is unchanged.
- `taosmd reconcile` reports `other_length` (vectors of the agent that come from another embedder) and `unfinished`, and prints the `reindex` command when it is needed. With repair it also finishes a `reindex` that was cut short.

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
- While vectors are off, turns taken in meanwhile are found through the archive and the knowledge graph, not by keyword search over vector rows.
- Until every agent is reindexed, the store holds two vector lengths, and vector search does not find the memories of the agents still to do. If those are the majority, vector search fails for the agents already done; `taosmd.api.search` then answers from its other sources and a direct `VectorMemory.search()` raises `ValueError`, as in earlier versions.
- Rows added directly through `VectorMemory.add()` with no archived turn are removed by `reindex` and not rebuilt, unless they are hidden. Rows with no agent are not touched.
- A process that was already running with the old embedder keeps archiving after the rebuild, but it cannot write vectors until it is restarted.
