### Fixed

- `ArchiveStore.record` invalidates the in-memory line-count cache when a JSONL fsync
  fails (for example ENOSPC). The raw line is already in the file, so without the
  invalidation the next record on the same day stores a line_number off by one and
  every later provenance offset that day is wrong. The original fsync OSError still
  propagates and the orphan line is still handled by `rebuild()`.
- `ArchiveStore.record` fsyncs the parent directory once when it creates a new daily
  JSONL file, so the file's directory entry survives power loss. Directory fsync is
  skipped quietly where unsupported (EINVAL, EBADF, or ENOTSUP when present).
