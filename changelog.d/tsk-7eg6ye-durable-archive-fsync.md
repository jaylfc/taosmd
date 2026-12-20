### Fixed

- `ArchiveStore.record` (`taosmd/archive.py`) now calls `fsync` on the day's JSONL archive file after every append, instead of stopping at `flush`.

  The JSONL archive is the zero-loss source of truth: the FTS index, vectors and catalogue can all be rebuilt from it, but nothing rebuilds the archive. A line that has been flushed but not synced can still be sitting in the operating system's page cache, so a power cut or kernel crash shortly after a turn was recorded could lose that turn even though `record()` had already returned. On small boards with no battery backup this is a real risk.

  If the filesystem refuses `fsync` with `EINVAL` or `ENOTSUP` (some network, FUSE and special filesystems do), the refusal is logged as a warning saying the archive write is not durable, and recording carries on. Any other `fsync` error propagates out of `record()`, so the caller knows the line may not be on disk. No SQLite PRAGMA in `_db.connect` was changed.

  Expect one extra `fsync` per recorded turn. On SD cards and slow USB storage that adds a little latency to each write; there is no setting to turn it off, because losing archive lines defeats the archive's purpose. Nothing needs doing on upgrade. Directory sync for newly created daily files and the related error handling are covered by the separate archive fsync entries in this release.
