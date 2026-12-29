### Added

- `POST /ingest/batch` knows entries with versions: decisions, notes and to-do lines that change over time. Search shows only the newest version.
  - **How to send one:** give the item's `metadata` an `entry_key`, a `source_path` and a `version` (a whole number that grows with every change, for example the time in milliseconds). The item's `id` must be `<source_path>#<entry_key>@<version>`. Also in `taosmd.ingest_batch`. There is no command line option for it.
  - **Removing one:** send a newer version with `"removed": true` and the last text. The entry is then gone from search until a newer version without `removed` arrives.
  - **What holds:** the newest version for the same agent, project, path and key counts, in whatever order they arrive. A repeat or an older version changes nothing. Other memories with the same words are not touched.
  - **What is kept:** every version stays in the archive. The older ones are hidden, not deleted; `taosmd supersede --list-hidden` shows them with the reason `newer version`. `reconcile` and `reindex` keep them hidden.
  - **What is refused:** an item with an `entry_key` and a missing or wrong `source_path`, `version`, `removed` or `id` is answered with 400, and nothing of the batch is written.
  - **Upgrade and rollback:** items without an `entry_key` work as before. An older version of taOSmd stores such items too, but does not know entries: its search can show every version.
  - **Limits:** `taosmd supersede --restore` of an older version shows it again only until the entry changes, or until the next `reconcile` or `reindex`. A version number that is far too high hides every later, lower one.
