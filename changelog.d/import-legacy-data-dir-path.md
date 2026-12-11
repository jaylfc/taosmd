### Fixed
- `taosmd migrate --import-legacy --data-dir DEST`: refusal for a non-directory DEST now prints the ``--data-dir`` value the user passed (instead of the resolved path), so a dangling symlink shows what was typed.
