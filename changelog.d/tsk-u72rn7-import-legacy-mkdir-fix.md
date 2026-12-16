### Fixed
- `taosmd migrate --import-legacy`: a `--data-dir` that exists as a regular
  file now exits 2 with a clean message instead of a traceback, and `OSError`
  creating the destination is caught and reported as exit 2. The destination
  directory is only created under `--apply`, so a dry run changes nothing
  (a missing DEST stays missing).
