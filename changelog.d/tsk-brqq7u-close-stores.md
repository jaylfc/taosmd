### Added

- `await taosmd.close_stores(data_dir=None) -> int` releases the SQLite
  handles taOSmd caches in the current process.

  What: closes every cached store (vector memory, knowledge graph, archive,
  claims, A2A mentions, A2A receipts) for one data dir, or for all of them
  when `data_dir` is None, drops them from the cache and returns how many data
  dirs it closed. A second call, or a data dir that was never opened, returns
  0. The next `search` / `ingest` reopens the stores.

  Why: after any recall, a process that embeds taOSmd (taOS does) kept the
  database files open, so a one-way store conversion run in that process was
  refused, and the only way out was to reach into private state.

  How:
  ```python
  import taosmd

  await taosmd.search("green tea", agent="assistant", data_dir=data_dir)
  closed = await taosmd.close_stores(data_dir)   # 1
  # ... convert or move the store files ...
  await taosmd.search("green tea", agent="assistant", data_dir=data_dir)  # reopens
  ```

  `search`, `answer_context`, `ingest` and `ingest_batch` calls that are
  already running are waited for, including ones a running call started in the
  background and including one that opens another data dir while it runs. New
  calls for the same data dir wait and then reopen it; other data dirs are not
  held up. If one store fails to close, the others are still closed, the entry
  is dropped and the first error is raised.

  Upgrade/rollback: additive. Nothing on disk changes; rolling back only
  removes the function.

  Limitations: there is no timeout. Bound it with `asyncio.wait_for` if that
  matters; cancelling while it waits closes nothing. The caller must make sure
  nothing else is using the stores: other taosmd or service calls, background
  collection indexing, or a store object taken from them. Call it on the thread and event loop that use the stores
  (another thread gets `RuntimeError`; under `taosmd.serve` that is the service
  loop). The internal lock is still bound to the first event loop that had two
  callers contend for it, as before. Service calls routed to a remote
  server open nothing local; stores opened by calling `taosmd` functions
  directly still need closing. If a store's own close fails or is interrupted,
  a second call cannot retry it, because the entry is already dropped.
