### Added

- `taosmd.store_stats(stores=..., data_dir=...)` returns the `stores` block of
  `GET /stats` from stores the caller already holds.

  Why: the taOS controller keeps its own knowledge graph and a single archive
  writer. `dashboard_stats()` opens every store itself, so calling it there
  would put a second archive on the same data directory.

  How:

  ```python
  from taosmd import store_stats

  block = await store_stats(stores={"kg": kg, "archive": archive}, data_dir=data_dir)
  # {"kg": {...}, "vector": {"count": 12}, "archive": {...},
  #  "catalog": {...}, "crystals": {...}}
  ```

  `kg`, `vector` and `archive` are all optional. Without `vector`, the count
  is read from `<data_dir>/vector-memory.db`. That file, `session-catalog.db`
  and `crystals.db` are opened read-only and never created. If you already
  have the result of `archive.stats()`, pass it as `arc_stats` to avoid a
  second read.

  A store you leave out, and a file that does not exist, report zeros without
  a warning. A store or file that is there but cannot be read reports zeros
  and logs a warning.

  Upgrade and rollback: additive. Nothing to configure and no data changes;
  `GET /stats` returns the same response as before.

  Limitations: counts cover the whole installation, as in `GET /stats`, and
  include hidden (superseded) vector rows. There is no HTTP, CLI or MCP change.
