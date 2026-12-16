### Fixed

- `ArchiveStore.record` fsyncs the JSONL archive after each append so the raw file (the source of truth) survives power loss; fsync refusals with errno EINVAL or ENOTSUP are logged and swallowed, any other fsync OSError propagates. No SQLite PRAGMA in `_db.connect` is changed.
