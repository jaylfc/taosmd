### Fixed
- `taosmd migrate --import-legacy`: source databases are now opened with `immutable=1` so WAL-mode sources stay byte-identical (no -wal/-shm created, mtimes preserved) during both dry run and apply.
- Temp database copies in DEST are created with `journal_mode=DELETE` and any -wal/-shm sidecars are removed before the final rename; cleanup on failure removes all temp files including sidecars.
- `agents.json` verification now compares sha256 directly (fixes false-positive accept when `_verify_tree` received a plain file).
- Missing destination directory is created automatically instead of crashing with `FileNotFoundError` from `shutil.disk_usage`.
- Temp removal failures are reported honestly: `shutil.rmtree` no longer uses `ignore_errors` so a directory temp that cannot be removed is reported as kept, a stranded -wal/-shm sidecar is reported under its own path instead of the temp's, and a rollback failure message also lists the cleanup failures instead of hiding them behind an `elif`.
- Removed stray `.playwright-mcp/page-2026-06-07T19-43-34-625Z.yml`.
- `taosmd migrate --probe`: unparseable store-marker text in reasons and reports is capped at 80 characters plus its total length, so a huge BLOB marker never ends up in the output.
