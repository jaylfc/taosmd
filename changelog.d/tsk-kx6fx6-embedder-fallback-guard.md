### Fixed

- Vector memory: an embedder that failed to load can no longer write into a store built by a different one.

  WHY: a store built with the ONNX MiniLM embedder, opened where `onnxruntime` could not load, silently fell back to the QMD embedder, and `add()` could then store 768-dimension vectors beside 384-dimension rows. That damages the store.

  WHAT: the store is now checked after the embedder has actually loaded, not before. If a fallback changed the embedder from the one a store with vectors records, no vector is written and no row or store marker is changed. `add()` also refuses a vector whose length differs from the vectors already stored.

  STORES THE FALLBACK ALREADY FILLED: on a host where `onnxruntime` never worked, the marker can name `minilm-onnx` while every row is a 768-dimension QMD vector. For the shipped embedders (`minilm-onnx`, `arctic-embed-s`, `all-MiniLM-L6-v2`, all 384-dimension) this is recognised: when no stored row has the recorded embedder's length, the store opens with vectors on, as it did before, the marker is left as it is, and one warning gives the recovery steps. Once the recorded embedder loads, its 384-dimension vectors are accepted by `add()` and `reindex` even though older rows are 768-dimension, so agents can be repaired one at a time.

  WHAT YOU SEE: it depends on how the store is opened.

  - HTTP server, MCP, CLI and the `taosmd.api` functions: the store opens and keeps working, with vector writes and vector search off and one warning naming `taosmd[onnx]`. Every turn is still archived. Search uses keywords, the archive and the knowledge graph. Turns ingested meanwhile are counted in `vector_failures`.
  - `VectorMemory.init()` called directly: raises `StoreModeMismatch`.
  - A real configuration change (another embedder or storage format, with nothing falling back) raises `StoreModeMismatch` everywhere, as before.

- A refused vector during ingest no longer fails the request; the turn is archived and counted in `vector_failures`.

- `reindex` now checks the embedder before it clears anything. If the embedder is unavailable, or its vector length clashes with rows that would stay, it raises and removes nothing.

- Indexing a collection while vectors are off is refused with an error naming `taosmd[onnx]`. Old chunks stay visible, the collection shows `error`, and its file state is kept so a later run retries.

- An empty store is never refused over its embedder under a fallback. Its marker then records the embedder really in use, and the intended one can take it over while it is still empty.

### How to recover

Store built correctly, vectors off because the embedder stopped loading: install `taosmd[onnx]` (for a sentence-transformers store, install `sentence-transformers`), check that the model files are present (`scripts/setup.sh`), then restart. Turns archived while vectors were off can be embedded with `taosmd reconcile --agent NAME`. Nothing has to be repaired.

Store filled by the fallback (the warning says "the fallback embedder wrote them"): its rows have to be re-embedded.

1. Install `taosmd[onnx]` (or `sentence-transformers`), check the model files (`scripts/setup.sh`) and stop running taOSmd processes.
2. Run `taosmd reindex --agent NAME` for each agent that has memory. `taosmd reindex --check` lists the registered agents and their row counts without changing anything.
3. Restart.

Before step 2, know what `reindex` does: it deletes the agent's vector rows and rebuilds them from the archived conversation turns. Rows hidden with `taosmd supersede` come back (list them first with `taosmd supersede --list-hidden`), and rows added directly through `VectorMemory.add()` with no archived turn are not rebuilt. Collections are registered as agents under their collection id, so a bare `taosmd reindex` includes them and also restores chunks that later indexing had retired.

### Upgrade notes

- Nothing to switch on, and no stored data is converted.
- Stores whose marker is older or has no embedder name open as before. After a fallback they are not tagged with the fallback's name.
- A store first filled by the fallback records `qmd:qmd`. Opening it with the ONNX embedder is refused, because its rows belong to the other embedder. The steps above do not apply to it.
- To go back to an older version, install it. The store format is unchanged, but the older version does not have this protection.

### Known limitations

- While vectors are off, turns ingested meanwhile are found through the archive and knowledge graph, not by keyword search over vector rows.
- Rows that a fallback wrote are repaired only by `reindex`, and only the stores described above are recognised. A store holding any row of the recorded embedder's length (both embedders wrote to it, or a repair is part done) stays protected: under a fallback its vectors are off until the embedder loads.
- A store whose marker names no embedder and whose rows are not 384-dimension is not given the name on open, and `add()` and `reindex` keep refusing 384-dimension vectors while other agents' rows stay.
- While a store holds two vector lengths, vector search does not handle the length in the minority, and if the query's length is the minority it fails (as in earlier versions). `taosmd.api.search` logs the failure and answers from its other sources; a direct `VectorMemory.search()` raises `ValueError`. Binary-quant stores with two lengths fail the same way. Finish reindexing every agent to clear it.
- Rows with no agent tag are not touched by `reindex`. Collection chunks of unchanged files are not re-embedded by indexing the collection again.
- A store with no recorded embedder is protected by vector length only: two embedders with the same length are not told apart.
- The length check does not cover late-interaction stores, or rows copied in by sync merge.
