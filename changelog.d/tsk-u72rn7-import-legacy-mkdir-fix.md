### Fixed

- `taosmd migrate --import-legacy SRC --data-dir DEST` handles its destination more carefully:
  - A dry run (no `--apply`) no longer creates DEST. It used to create the directory before checking free space, so a run that was meant to change nothing could leave an empty data dir behind. DEST is now created only under `--apply`.
  - A DEST that exists but is not a directory is refused with exit 2 and a one-line error instead of a Python traceback. (The wording was later generalised to "not a directory", covering FIFOs, sockets and dangling links too.)
  - If creating DEST fails, for example permission denied or a read-only filesystem, the command prints `cannot create destination` with the reason and exits 2, instead of crashing.
  - The legacy `./data` warning no longer fires while `migrate --import-legacy` itself is running, since that command is the migration it recommends.

  Exit code 2 means the import was refused before anything was written; fix the cause and run the same command again. The source tree is never changed.
