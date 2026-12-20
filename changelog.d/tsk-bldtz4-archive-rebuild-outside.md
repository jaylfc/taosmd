### Fixed

- `ArchiveStore.rebuild()` no longer drops index rows without saying so when their raw file is outside the archive directory. It now stops, says how many rows are affected, and leaves the index as it was.

  WHY: a rebuild reads only the files under the archive directory. A row that pointed anywhere else was deleted and never put back, so that record could no longer be found although its file still existed.

- Rebuilding a store that was copied, or that is opened through a symlink, keeps the id of every record, including old ones written before records carried their own number (`seq`). Those old records used to get new ids, because they were looked up by the full path of the first location.

### How it works

For each row outside the archive directory, the rebuild looks for the same line in a scanned file: the same file through a symlink, or the file at the same relative path in a copy. `.jsonl` and `.jsonl.gz` count as the same file. After rebuilding, and before saving, it checks that every such record came back with its id. The whole record is compared, not only its number. If one is missing, everything is undone. Raw files are only read.

### How to use

Nothing to set. If a rebuild is refused, copy the files named by the index into the archive directory, keeping the `YYYY/MM/DD.jsonl` layout, and run it again.

### Upgrade notes

No change to the stored format. A store whose index names only files inside the archive directory rebuilds as before.

### Known limitations

A row whose raw file or line no longer exists is still dropped, because there is nothing to rebuild it from. The check reads each outside file once more, so rebuilding a copied store takes longer while the original is still there.
