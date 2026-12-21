### Fixed

- Vector memory: an embedder that failed to load can no longer write into a store built by a different one.

  WHY: a store built with the ONNX MiniLM embedder, opened where `onnxruntime` could not load, silently fell back to the QMD embedder, and `add()` could then store 768-dimension vectors beside 384-dimension rows. That damages the store.

  WHAT: the store is now checked after the embedder has actually loaded, not before. If a fallback changed the embedder from the one a store with vectors records, no vector is written and no row or store marker is changed. `add()` also refuses a vector whose length differs from the vectors already stored.

  WHAT YOU SEE: it depends on how the store is opened.

  - HTTP server, MCP, CLI and the `taosmd.api` functions: the store opens and keeps working, with vector writes and vector search off and one warning naming `taosmd[onnx]`. Every turn is still archived. Search uses keywords, the archive and the knowledge graph. Turns ingested meanwhile are counted in `vector_failures`.
  - `VectorMemory.init()` called directly: raises `StoreModeMismatch`.
  - A real configuration change (another embedder or storage format, with nothing falling back) raises `StoreModeMismatch` everywhere, as before.

- A refused vector during ingest no longer fails the request; the turn is archived and counted in `vector_failures`.

- `reindex` now checks the embedder before it clears anything. If the embedder is unavailable, or its vector length clashes with rows that would stay, it raises and removes nothing.

- Indexing a collection while vectors are off is refused with an error naming `taosmd[onnx]`. Old chunks stay visible, the collection shows `error`, and its file state is kept so a later run retries.

- An empty store is never refused over its embedder under a fallback. Its marker then records the embedder really in use, and the intended one can take it over while it is still empty.

### How to recover

Install `taosmd[onnx]` (for a sentence-transformers store, install `sentence-transformers`), check that the model files are present (`scripts/setup.sh`), then restart. Turns archived while vectors were off can be embedded with `taosmd reconcile` for the agent. Nothing has to be repaired.

### Upgrade notes

- Nothing to switch on, and no stored data is converted.
- Stores whose marker is older or has no embedder name open as before. After a fallback they are not tagged with the fallback's name.
- A store first filled by the fallback records `qmd:qmd`. Installing the ONNX embedder later is refused for it, because its rows belong to the other embedder.
- To go back to an older version, install it. The store format is unchanged, but the older version does not have this protection.

### Known limitations

- While vectors are off, turns ingested meanwhile are found through the archive and knowledge graph, not by keyword search over vector rows.
- Rows that a fallback already wrote into a store are not found or repaired.
- A store with no recorded embedder is protected by vector length only: two embedders with the same length are not told apart.
- The length check does not cover late-interaction stores, or rows copied in by sync merge.
