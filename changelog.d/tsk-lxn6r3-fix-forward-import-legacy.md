### Fixed
- `taosmd migrate --import-legacy`: source databases are now opened with `immutable=1` so WAL-mode sources stay byte-identical (no -wal/-shm created, mtimes preserved) during both dry run and apply.
- Temp database copies in DEST are created with `journal_mode=DELETE` and any -wal/-shm sidecars are removed before the final rename; cleanup on failure removes all temp files including sidecars.
- `agents.json` verification now compares sha256 directly (fixes false-positive accept when `_verify_tree` received a plain file).
- Missing destination directory is created automatically instead of crashing with `FileNotFoundError` from `shutil.disk_usage`.
- Removed stray `.playwright-mcp/page-2026-06-07T19-43-34-625Z.yml`.
