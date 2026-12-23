### Fixed

- When two `taosmd reindex` runs of the same agent overlap, the end of the older one no longer marks the newer one as done.

  WHY: a reindex notes in the store that it began and, at the end, that it is done. The note did not say which run it belonged to. When run A was still finishing while run B had cleared the search entries again and was then cut short, A wrote "done". The store then looked complete although turns of B were missing from vector search. `taosmd reconcile` could end a reindex that began after it had looked in the same way.

  WHAT: every reindex has its own id in that note, and only the run with that id, or a `reconcile` that saw it, can end it. If another reindex began meanwhile and is not finished, the reply has `overtaken: true` and `reindexed_ok: false`, and a warning is logged.

  EXAMPLE: two terminals run `taosmd reindex --agent maya`, and the second is stopped with Ctrl+C. Before, the first ended with `ok`. Now it ends with `MISMATCH`, says that another reindex of this agent began meanwhile, and exits with 1. A server started after that says `rebuild_unfinished` in `GET /stats`. It reads this when it opens the store, so when a separate process then finishes the reindex, the server says so only after a restart. One that was already running may keep its older answer until it is restarted.

  HOW: nothing to switch on. When you see the message, wait until no other reindex of that agent runs and run `taosmd reindex --agent NAME` again. Nothing is lost: the archive has every turn.

### Breaking changes

- Only for code that calls the vector store directly: `VectorMemory.begin_reindex` returns three values (`kept, cleared, attempt`) instead of two, and `VectorMemory.finish_reindex` needs that `attempt` as its third argument and returns whether the rebuild is done. `taosmd.reindex()` and `taosmd.reconcile()` are called as before.

### Upgrade and rollback

- Nothing to convert, no new setting. A reindex that was cut short under an earlier version is finished as before by `reindex` or `reconcile`.
- The earlier release reads the new note without error, so going back works. Stop all taOSmd processes first, for an upgrade and for going back: one of the earlier version still marks any reindex as done when its own ends.

### Known limitations

- Two runs at the same time are still allowed and do the work twice. Only the report is fixed.
