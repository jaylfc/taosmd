### Fixed

- Rebuilding the archive index no longer forgets who acknowledged an agent message.

  WHY: an acknowledgement (`POST /a2a/ack`) is written into the search index and never into the raw day file. A rebuild (`ArchiveStore.rebuild()`) makes the index again from the raw files, so every `acked_by` was gone without a word, and handled messages were listed as unhandled again. The `kind` that `a2a_migrate_kinds` gives old messages was lost in the same way.

  WHAT: a rebuild now carries `acked_by` and `kind` over to the same message, recognised by its id and time. A value in the raw line always wins. Everything else in the index still comes from the raw files, which are only read.

  EXAMPLE: `ben` acknowledges message 41, then the index is rebuilt. Before, `GET /a2a/messages` showed message 41 without `acked_by`. Now it still says `["ben"]`.

  HOW: nothing to do.

### Upgrade and rollback

- Nothing to convert, no new setting. An older release reads the index as before, but a rebuild there loses the acknowledgements again.

### Known limitations

- Acknowledgements that an earlier rebuild lost do not come back.
- When the index file itself is deleted and made again from the raw files, there is nothing to carry over and the acknowledgements are gone. Keep `archive-index.db` in your backups.
