### Added

- `GET /stats` (and `service.dashboard_stats` / `taosmd.api.dashboard_stats`)
  now returns a new top-level `stores` block with one tile per store, so the
  taOS Memory app can show non-empty counts for vector, catalog and crystals
  instead of always-empty tiles. Every existing top-level key and value is
  unchanged; `stores` is purely additive.

  What: a `stores` object whose `?scope=` parameter does NOT filter it -- it
  always reports whole-store counts:

  ```
  "stores": {
    "kg": {"entities": int, "triples": int, "active_triples": int},
    "vector": {"count": int},
    "archive": {"total_events": int, "disk_usage_mb": float},
    "catalog": {"total_sessions": int},
    "crystals": {"total_crystals": int, "with_lessons": int}
  }
  ```

  Why: the taOS Memory app controller builds `TaOSmdBackend` with only kg and
  archive, and `get_stats` returns `{}` for any store it was not given, so the
  vector, catalog and crystals tiles were always empty. Reading the taOSmd
  service fixes that once `/stats` exposes per-store counts.

  Sources: kg/vector/archive come from `_ensure_stores(data_dir)`
  (`TemporalKnowledgeGraph.stats`, `VectorMemory.stats`, `Archive.stats`);
  catalog and crystals read `<data_dir>/session-catalog.db` and
  `<data_dir>/crystals.db` read-only (mode=ro). A missing catalog or crystals
  database reports zeros and is never created by this call. Inside the
  `stores` block, a store whose `stats()` raises reports zeros for that
  store and logs a warning instead of failing the whole response. The
  existing archive stats() call that builds the rest of the response is
  unchanged.

  Example GET /stats excerpt:
  ```
  {
    "scope": "all",
    "memories": {"total": 3, "disk_mb": 0.0},
    ...
    "stores": {
      "kg": {"entities": 2, "triples": 1, "active_triples": 1},
      "vector": {"count": 3},
      "archive": {"total_events": 3, "disk_usage_mb": 0.0},
      "catalog": {"total_sessions": 0},
      "crystals": {"total_crystals": 0, "with_lessons": 0}
    }
  }
  ```

  Remote mode needs no change: `RemoteClient.dashboard_stats` passes the
  server's JSON through unchanged, so the `stores` block arrives automatically.

  Upgrade/rollback: additive key only. Older clients ignore `stores`; newer
  clients read it when present. No migration, no manual step.

  Limitations: catalog and crystals counts reflect the last split/crystallize
  run, not a live scan of the archive; `disk_usage_mb` is the archive's
  on-disk byte total rounded to MB.

  Performance: `GET /stats` reads the archive statistics once per request;
  the `stores` block reuses the result that the rest of the response is
  built from.
