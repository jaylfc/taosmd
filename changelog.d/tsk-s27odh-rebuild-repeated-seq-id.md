### Fixed

- `ArchiveStore.rebuild` no longer renames the line that loses a repeated `seq`. A line whose stored `seq` differs from its row id is now recorded in the append-only `legacy-id-map` sidecar, so the next rebuild gives it the id the index had before instead of a fresh one. Rebuilding a store with two lines sharing a seq now returns identical ids and texts on every in-place rebuild, including after closing and reopening the store, and on a `shutil.copytree` copy made while the original exists. A store with no repeated seq still gains no sidecar entries. Raw JSONL files are only read, never rewritten.

### Known limitations

- Restore a backup to the same path it came from. If the data folder has moved and the original is gone, a rebuild can still give older records (those without a `seq`, or with a repeated one) new ids. No text is lost. A fix is planned.
