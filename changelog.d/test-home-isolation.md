### Tests no longer touch the developer's real data directory

**What.** Every test now runs with `HOME`, `XDG_DATA_HOME`, `XDG_CONFIG_HOME`,
`TAOSMD_DATA_DIR` and the default data dirs pointing under its own `tmp_path`.
The test session fails, listing each path and test, if the test process writes
under the real `~/.taosmd`.

**Why.** Test runs had registered agents in the real registry and left a
relocation pointer in the real data dir.

**How.** An autouse fixture in `tests/conftest.py` does the redirect. A Python
audit hook does the check, so a running taosmd service writing to the same
directory does not fail the run. Model files and caches are still read from the
real home. No product code, API or keyboard behaviour changes, and there are no
upgrade or rollback steps.

**Limitations.** The check does not see subprocesses, SQLite `ATTACH`, files
opened inside C extensions, or paths that reach the directory through another
symlink.
