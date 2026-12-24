### Changed exit codes for `reconcile --check` and `reindex --check`

- The exit code of `taosmd reconcile --check` now correctly returns 1 when `missing > 0`, `other_length > 0`, `unfinished` is true, or vectors are off. Previously it always returned 0.
- The exit code of `taosmd reindex --check` now correctly returns 1 for MISMATCH (when `missing > 0` or status is MISMATCH), 0 for UNCLEAR (when `missing == 0` and `unclear_hidden > 0`), and 0 for ok. Previously it always returned 0.

WHAT: exit codes for both `reconcile --check` and `reindex --check` now reflect the actual state of the vector store, enabling cron jobs to detect and act on missing turns.

WHY: README.md states that `taosmd reconcile --check` exits non-zero when a turn is missing, so that a cron job can use it. However, `_reconcile_cmd` in `taosmd/cli.py` always returned 0, and `reindex --check` always exited 0 too, relying on totals that could mask individual missing turns. The exit codes now report the truth through their exit codes.

HOW: 
- `taosmd reconcile --check` exit 1 when `missing > 0`, `other_length > 0`, `unfinished` is True, or vectors are off (DO 4). Otherwise 0. Only unclear turns: status UNCLEAR and exit 0, because running it again changes nothing.
- `taosmd reindex --check` exit 1 for MISMATCH, 0 for ok and UNCLEAR. UNCLEAR is `missing == 0` with `unclear_hidden > 0`. The `reindex(check=True)` API now decides per-turn instead of by totals, using `_rows_of(agent, "TRUE")` as a separate read and matching turns to rows by text and project.

UPGRADE: run `taosmd reindex` after upgrading to rebuild vector stores under the new embedder. Run `taosmd reconcile --check` to verify the vector store health. If cron jobs were previously relying on exit code 0 always, they should now correctly detect missing turns.

ROLLBACK: downgrading is safe; exit codes return to always-0 behavior. The `missing` count and `reindexed_ok` fields are still present in the API reply for observability.

KNOWN LIMITATIONS:
- `reindex --check` does not look at vectors of another embedder (`reconcile --check` does). This is by design: the reindex dry-run only compares archive turns to the current agent's vector rows.
- The cross-check between `reindex(check=True)` and `reconcile(repair=False)` shows that `missing + unclear_hidden` sums are equal across 350 test stores, so the per-turn matching algorithm is consistent.
