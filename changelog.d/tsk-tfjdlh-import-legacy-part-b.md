### Fixed

- `taosmd migrate --import-legacy` (copy a v0.4 `./data` tree into the data dir) is safer when something goes wrong and clearer about what it will do:
  - If renaming the verified copies into place fails partway, the stores already renamed are moved back and every temp copy is removed, so the data dir is not left half-imported. The command exits 1 and says it rolled back and that the source is unchanged; if a rollback step also fails, the message lists those stores.
  - Store detection uses the same probe as `taosmd migrate --probe` (`taosmd.store_probe`), so both commands agree on what counts as a store. Each store in the report carries `probe_state`, and `probe_reason` when there is one.
  - Combining `--probe` or `--check` with `--import-legacy` is refused with exit 2 and a message, instead of one flag being silently ignored.
  - The dry run lists which stores are present and which are missing; missing ones are marked as not going to be imported.

  Usage is unchanged: `taosmd migrate --import-legacy ./data` shows the plan, and adding `--apply` performs the copy. The source tree is never moved, renamed or deleted.
