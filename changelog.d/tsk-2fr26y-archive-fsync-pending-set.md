### Fixed

- `ArchiveStore.record` retries every pending directory fsync on each record,
  instead of a single slot that was overwritten at month or year boundaries.
  A newly created file's parent is added to the pending set before its first
  fsync attempt; a path is removed only when its fsync succeeds. A failed sync
  stays pending and is retried on later records without failing `record()`.
  Failed retries log a warning naming the directory, at most once per directory
  until it succeeds (no log flood). The O_DIRECTORY guard, unsupported-errno
  skipping, and line-count cache invalidation on file fsync failure are
  preserved.
