### Added

- The CLI warns when a legacy `./data` directory from a v0.4.0 install is left behind. v0.4.0 wrote all its stores to `data/` under the current directory; the default data dir is now `~/.taosmd` (or `TAOSMD_DATA_DIR`). After an upgrade the CLI therefore started from an empty store and older memories looked lost, with nothing saying where they were.

  When no `--data-dir` is passed and `./data` holds stores that the active data dir lacks, the CLI logs one warning per process. It lists every store found (the SQLite databases such as `vector-memory.db`, `knowledge-graph.db`, `claims.db` and `archive-index.db`, plus `archive/`, `agent-memory/` and `agents.json`), names the active data dir, and gives the command to run: `taosmd migrate --import-legacy ./data`. That command is a dry run until `--apply` is added, and it copies and verifies; it never moves or deletes the originals. The warning itself never touches any data.

  The warning stays quiet when `--data-dir` is given, when `./data` is the active data dir, once the data dir holds the stores, and while `migrate --import-legacy` is running.
