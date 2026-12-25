### Fixed

- `CrystalStore.get_session()` now returns the newest summary for a session (`ORDER BY created_at DESC, rowid DESC LIMIT 1`). A session can be summarised more than once, and the older rows remain in the table.
- `CrystalStore.crystallize()` now ignores non-finite timestamps (`inf`, `-inf`, `nan`) when computing `session_start` and `duration_seconds`, and includes `session_start` in the returned result.
