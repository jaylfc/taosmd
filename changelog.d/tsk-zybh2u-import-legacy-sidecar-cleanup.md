### Fixed
- `taosmd migrate --import-legacy`: when a temp copy's own `unlink` fails, its `-wal`/`-shm` sidecars are still removed and each remaining path is reported; the temp itself is reported as kept instead of skipping its sidecars entirely.
