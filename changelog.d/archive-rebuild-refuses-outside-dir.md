### Fixed

- archive.rebuild no longer silently drops index rows whose raw file lives outside the archive directory. Before anything is deleted it refuses, naming the count of such rows, and leaves the index untouched. The scan is never widened and raw files are only read, never rewritten. Rows are compared by index name (_index_name), so .jsonl and .jsonl.gz are the same file and a store whose days were compressed by compress_old_files still rebuilds unchanged.
