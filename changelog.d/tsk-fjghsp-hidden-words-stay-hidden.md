### Fixed

- A turn that had lost its search entry no longer brings hidden words back when `taosmd reconcile`, `taosmd reindex` or a repeated `ingest` adds it again.

  WHY: the same words can be in the archive more than once. When you hid one of them and another had no search entry (for example because the embedder was down when it was stored), the repair added the missing one as a normal entry, and the words you had hidden were in search again. `reindex` even reported success.

  WHAT: a missing turn whose words were hidden after it was archived is now added as a hidden entry. Its words count as hidden when another entry of the same agent with the same text is hidden, or when the text you searched for with `taosmd supersede --match` is part of them. The new entry gets a line in the hide log (`same words hidden`) and is counted as `added_hidden` in the reply of `reconcile` and `reindex`; `readded` does not count it. A retry of `ingest` reports `vector_id` null for it, as for every hidden turn.

  EXAMPLE: "the door code is 4242" was said twice and the second one has no search entry. You hide the first. Before, `taosmd reconcile` made the second one searchable. Now it says `1 missing turn(s) were added as hidden rows` and search finds neither.

  NOT AFFECTED: a message you say again after the hide stays visible. So does a batch sent again on purpose, and a turn that had its own visible entry before a `reindex`. Hidden entries of other agents, and changed chunks of other files in a collection, do not count.

  HOW: nothing to switch on. `taosmd supersede --list-hidden --agent NAME` lists such entries and `taosmd supersede --restore ID` shows one again. Restoring the first entry by its id does not restore the others: the command prints `same words, still hidden:` with their ids (`same_words_hidden` in `service.restore_hidden`). `--restore-all --since DATE` brings back all of them. Taking a shelf out of the archive brings back the entries that were hidden because of the shelf; an added entry whose words you had hidden yourself stays hidden until you restore it. Python: `taosmd.reconcile()` and `taosmd.reindex()`.

- An older `reindex` that is still running no longer adds a second, visible entry beside a turn that a newer run already added and that was hidden meanwhile.

- One archived turn that cannot be added again no longer stops `reindex` after the old entries were cleared. It is counted in `failed`, the log names its archive id, the other turns are added, and the reindex counts as unfinished until a later run adds it.

- Sync no longer stops when the other machine has the same words twice in one project, one of them hidden, and this machine has neither. Before, that sync ended with a database error (`NOT NULL constraint failed: supersede_audit.row_id`), nothing was taken over, and every later sync with that machine did the same. Now the words arrive once, hidden. There is nothing to repair: sync again.

### Upgrade and rollback

- Nothing to convert and no new setting. Entries that an earlier release already brought back stay as they are; hide them again with `taosmd supersede`.
- If 0.5.152 or older was stopped in the middle of a `reindex`, it is not known which turns had an entry. The next `reindex` then adds every turn whose words were hidden after it as a hidden entry. Entries you had hidden one by one by their id do not count for that, however many they are, and neither do entries that were themselves added hidden, so turns with the same words can be visible again. After it, check `taosmd supersede --list-hidden` for entries that should be visible, and search for the words you had hidden.
- Going back to the previous release works. Entries added hidden stay hidden there.
- Sync with another machine: an entry added this way does not hide an entry the other machine already has. Where the other machine has no entry for that message, it arrives there hidden. The hide you made yourself travels as before, also through a machine that had added its entry hidden.
- A machine with an older release does not know the difference: when it merges from an updated one, it can hide its own visible entry with the same words in another project. Restore it there with `taosmd supersede --restore ID`, and update all machines.

### Known limitations

- The time of the hide is compared with the time the turn was archived. If the clock of the computer was set back between the two, the turn can be added visibly.
- After a `reindex` was stopped, the next one still knows which turns had no entry before it began. A turn that was archived after that stop is checked too now, so it comes back hidden when its words were hidden. Entries that were hidden and lost after the stop are still not known.
- After you restore the archive from an older copy, run `taosmd reindex` for every agent. Archive ids are then used again, and only a new `reindex` drops the old notes.
