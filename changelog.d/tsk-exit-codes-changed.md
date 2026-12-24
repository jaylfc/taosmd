### Changed

Breaking: `taosmd reconcile --check` and `taosmd reindex --check` now exit 1 when the store is not clean, so cron jobs that stop on a non-zero exit will start failing. Previously both always exited 0.

- `reconcile --check` exits 1 when `missing > 0`, `other_length > 0`, `unfinished` is true, or vectors are off; otherwise 0, including when only unclear turns remain.
- `reindex --check` exits 1 for MISMATCH (`missing > 0`), and 0 for ok and UNCLEAR (`missing == 0` and `unclear_hidden > 0`); previously it always exited 0.

Upgrade: nothing to convert. The `missing` count is now in the `reindex(check=True)` reply and `vectors` in the `reconcile` reply. Look at cron jobs that stop on a non-zero exit.

Rollback: the old release exits 0 again and its reply has no `missing` and no `vectors`.

Another process may add the missing turns meanwhile, so a second `reconcile` can report ok.
