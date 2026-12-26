### Fixed

- **A turn sent again no longer reports a hidden row as its vector.** `ingest` of a turn that is archived already, with the same `source_id`, adds its vector when that is missing. When another process added the row of that turn hidden at the same moment, the reply gave the id of the hidden row in `vector_id`, as if a search could find it. Now `vector_id` is `None`, as for a row this call wrote hidden itself. The row stays hidden.
- **Opening an archived shelf again no longer misses a row that is hidden at the same moment.** `shelf_unarchive` read the hidden rows first and took the write lock only with its first change. A row that another process hid with the shelf in between stayed hidden, although the shelf was open. Now the lock is held from the read to the last change, and the other process waits until the rows are back.

### Upgrade and rollback

- Nothing to do after the update, and nothing to convert. Going back to the previous release brings the old behaviour back.
