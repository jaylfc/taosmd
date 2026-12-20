### Fixed

- Archive: records keep their ids when the data folder is restored to another path or another machine.

  WHY: the index and the id map store full paths. When the folder had a new path and the old one was gone, `rebuild()` could not tell which record was which, and gave new ids to records without a `seq` (written by older versions) and to records that share one. Anything that had stored an old id no longer found its record. No text was lost.

  WHAT changed: `rebuild()` now looks at the path below the archive folder and the line number, and keeps the id only if the record is the same. A different archive restored to the same place does not inherit ids.

- Archive: a rebuild repairs an index whose rows point at the wrong lines, now also for records without a `seq`.

  WHY: each process counts the lines of the day file in memory. When two processes write to one archive on the same day, their rows can point at each other's lines. A rebuild put this right for records with a `seq`, but gave the ids of older records to the wrong ones.

  WHAT changed: an index row counts as evidence only for the record it was made from. If it points at another line, the rebuild looks for the one line in the same file that has its content. If no line or more than one fits, the row decides nothing: the id map or the `seq` does, and otherwise the record gets a new id.

- Archive: when `archive-index.db` is lost and two records share a `seq`, a rebuild no longer swaps their ids.

### Changed

- New entries in the `legacy-id-map` file carry a `digest`, a hash of the whole record. Older entries still work. An entry that has no hash at all is written once more, with the digest, at the next rebuild. The file is still only added to, and the raw archive files are never changed.

### Upgrade notes

From a released version: nothing to do. If you plan to move an archive that began on an old version, run one index rebuild before the move (`ArchiveStore.rebuild()`), so that every entry gets its digest. Going back to an older version is safe: it ignores the new field.

If you ran unreleased master between a58332ae (#966) and this change, and rebuilt an index whose rows pointed at the wrong lines, that rebuild may have moved ids to other records and written them to the id map. Nothing marks those entries as wrong. Restore `archive-index.db` and `archive/legacy-id-map` from a backup made before that rebuild. No text is lost either way.

### Known limitations

- If the folder has moved, `archive-index.db` is lost and a map entry from an old version holds no hash, nothing proves which record it belongs to, so that record gets a new id.
- Ids that an earlier rebuild has already changed are not restored.
- Index rows can still drift when two processes write to one day file. The next rebuild repairs them.
