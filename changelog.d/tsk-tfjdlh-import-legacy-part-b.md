### Fixed

- `taosmd migrate --import-legacy` rolls back completed renames on failure, reuses the shared store probe for detection, refuses `--probe`/`--check` combinations, and reports which stores are present or missing in a dry run.
