### Fixed

- Agent registry upgrade now runs for installs served via `TAOSMD_DATA_DIR` without an explicit `data_dir`, copies are recorded with a `migrated_from` field so the "both registries exist" warning stays silent after a clean upgrade, and the pytest-only guard was removed from product code.
