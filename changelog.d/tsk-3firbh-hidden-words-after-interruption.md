### Fixed

- A turn that was archived while a `reindex` was stopped, or while one was running, no longer comes back visibly when its words were hidden.

  WHY: `reindex` clears the visible entries and adds the archived turns again. A turn that had no entry before the clear is checked against the hidden words; a turn that had its own visible entry stays visible. Which turns had none was noted once, from the archive as it was read before the clear. A turn archived after that was not in the note, so it was taken for one that had an entry: it was added visibly, although its words were hidden, and the `reindex` reported success.

  WHAT: the note now also says how far the archive was read, and which later turns did have their own entry. A later turn without one is checked like the others.

  EXAMPLE: "the ferry left at six" is in memory and a `reindex` is interrupted. The same sentence is said again while the embedding model is down, so that turn has no entry. Then you hide the sentence. The next `reindex` adds the second turn as a hidden entry and counts it in `added_hidden`. Before, search found the sentence again.

  NOT AFFECTED: a turn with its own visible entry stays visible when only another turn with the same words was hidden, also when it was archived between two runs and also when the second run is interrupted. Words said again after the hide stay visible.

  HOW: nothing to switch on. It works for `taosmd reindex`, the API and the MCP server.

### Upgrade and rollback

- Nothing to convert and no new setting. A note that an earlier build left behind is still read, for the turns it names.
- Rollback: 0.5.152 and older do not read the note and add such turns visibly, as before. A build between 0.5.152 and this one reads the new note as empty, so let an interrupted `reindex` finish before you go back to it. Entries that were added hidden stay hidden.

### Known limitations

- The time of the hide is compared with the time the turn was archived. If the clock of the computer was set back between the two, the turn can be added visibly.
- An entry that was hidden and then lost after a `reindex` was stopped is not known to the next one.
