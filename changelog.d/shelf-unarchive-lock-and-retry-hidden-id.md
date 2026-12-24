### Fixed

- `taosmd ingest` now reports a vector id only for a row that is actually stored: when another process added a hidden row for the same turn while the retry was writing, the retry used to return that hidden row's id, so the turn was reported as a stored, findable vector that was in fact hidden. It now returns None instead, and the row is left hidden (issue tsk-gaoqdp).
- `taosmd shelf unarchive` now takes one write lock for its read of the hidden rows and its restore, so a row another process hides with the shelf (or a sync hides) between the read and the first write is no longer left hidden after the shelf is open again. A shelf with nothing to restore still commits, so no transaction is left open, and the search index is marked dirty only when a row was actually restored.

Nothing needs to be done after the update; no migration and no re-run of a repair is required.
