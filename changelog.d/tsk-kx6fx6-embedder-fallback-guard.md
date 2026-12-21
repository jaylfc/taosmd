### Fixed

- Vector memory: an embedder that failed to load can no longer write into a store built by a different one.

  WHY: a store built with the ONNX MiniLM embedder, opened where `onnxruntime` could not load, silently fell back to the QMD embedder, and `add()` could then store 768-dimension vectors beside 384-dimension rows. That damages the store.

  WHAT: the store is now checked after the embedder has actually loaded, not before. If a fallback changed the embedder from the one the store records, opening raises `StoreModeMismatch` and no row or store marker is changed. `add()` also refuses a vector whose length differs from the vectors already stored, and writes nothing.

  WHAT YOU SEE: from Python, the HTTP server, MCP or the CLI, the first operation that opens the store fails with a message naming the recorded embedder and the fallback, instead of carrying on with degraded or wrong vector search.

- A new store that falls back still opens, and its marker now records the embedder really in use. While it is still empty, the intended embedder can take it over once installed.

### How to recover

Install `taosmd[onnx]` (for a sentence-transformers store, install `sentence-transformers`), check that the model files are present (`scripts/setup.sh`), then reopen. Nothing has to be re-embedded or repaired by this change.

### Upgrade notes

- Nothing to switch on, and no stored data is converted.
- Stores whose marker is older or has no embedder name open as before. After a fallback they are not tagged with the fallback's name.
- A store first filled by the fallback records `qmd:qmd`. Installing the ONNX embedder later is refused for it, because its rows belong to the other embedder.
- To go back to an older version, install it. The store format is unchanged, but the older version does not have this protection.

### Known limitations

- A store that records the ONNX embedder is refused while that embedder cannot load, even if it holds no vectors yet.
- Rows that a fallback already wrote into a store are not found or repaired.
- A store with no recorded embedder is protected by vector length only: two embedders with the same length are not told apart.
- The length check does not cover late-interaction stores, or rows copied in by sync merge.
