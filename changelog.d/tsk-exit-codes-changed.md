### Changed

Breaking: `taosmd reconcile --check`, `taosmd reindex --check` and plain `taosmd reconcile` can now exit 1, so cron jobs that stop on a non-zero exit, a nightly repair included, can start failing. Previously all three always exited 0.

- `reconcile --check` exits 1 when `missing > 0`, `other_length > 0`, `unfinished` is true, or vectors are off; otherwise 0, including when only unclear turns remain.
- `reconcile` without `--check` exits 1 when fewer turns came back than were missing, or when vectors are off; otherwise 0. A turn that came back hidden counts as back.
- `reindex --check` exits 1 for MISMATCH (`missing > 0`), and 0 for ok and UNCLEAR (`missing == 0` and `unclear_hidden > 0`); previously it always exited 0.

Upgrade: nothing to convert. The `missing` count is now in the `reindex(check=True)` reply and `vectors` in the `reconcile` reply. Look at cron jobs that stop on a non-zero exit, both the ones that check and the ones that repair with plain `taosmd reconcile`.

Rollback: the old release exits 0 again and its reply has no `missing` and no `vectors`.

Another process may add the missing turns meanwhile, so a second `reconcile` can report ok.
