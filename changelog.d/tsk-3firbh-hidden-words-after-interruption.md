### Fixed

- A turn that was archived while a `reindex` was stopped, or between two reads of one `reindex`, no longer comes back visibly when its words were hidden.

  WHY: `reindex` clears the visible rows and adds the archived turns again. It noted only the turns it had read before the clear. A turn archived later, with no row of its own, was not in that note, so the rebuild treated it as one that had a row and added it visibly, even though its words were hidden. The reindex reported success.

  WHAT: the note a reindex writes is now an object: the ids that had no row, the highest archive id it read, and the ids above that which had their own row. A turn archived after that read is checked against it: it is added hidden when its words were hidden after it was archived, unless it has a row of its own. `reconcile` and a repeated `ingest` behave as before. The `Known limitations` of the earlier hidden-words fix now says this.

  EXAMPLE: a `reindex` is interrupted, then "the ferry left at six" is archived while the embedder is down (so it has no row), and "the door code is 4242" is hidden after it. The next `reindex` adds the ferry turn as a hidden row and says `1 missing turn(s) were added as hidden rows`; search finds neither. Before, the ferry turn came back visible.

  NOT AFFECTED: a turn that was archived between two runs and still has its own visible row stays visible, even when another turn's words are hidden. A message said again after the hide stays visible.

  HOW: nothing to switch on. `taosmd reindex` and `taosmd reconcile` pick it up; no setting or data conversion.

- A note written by a build before this change (a plain JSON list) is still read, as the ids without a row alone, and does not raise.

### Upgrade and rollback

- Nothing to convert and no new setting. Notes are rebuilt by the next `reindex`.
- Rolling back to 0.5.152 or older: that release does not read the new note, so the extra `reindex_missing` value in the store is simply ignored, and its own `reindex` does not have this fix (nor the earlier hidden-words fix). Behaviour is the old one there; run the newer release again to repair.
- Going back to the previous release works: the note is a value it ignores, and entries added hidden stay hidden.

### Known limitations

- The time of the hide is compared with the time the turn was archived. If the clock of the computer was set back between the two, the turn can be added visibly.
- An entry that was hidden and lost after the reindex that stopped was cut, and before the next one read the archive, is still not known to that next one.
