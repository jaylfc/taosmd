### Fixed

- A turn that had lost its search entry no longer brings hidden words back when `taosmd reconcile`, `taosmd reindex` or a repeated `ingest` adds it again.

  WHY: the same words can be in the archive more than once. When you hid one of them and another had no search entry (for example because the embedder was down when it was stored), the repair added the missing one as a normal entry, and the words you had hidden were in search again. `reindex` even reported success.

  WHAT: a missing turn whose words were hidden after it was archived is now added as a hidden entry. Its words count as hidden when another entry of the same agent with the same text is hidden, or when the text you searched for with `taosmd supersede --match` is part of them. The new entry gets a line in the hide log (`same words hidden`) and is counted as `added_hidden` in the reply of `reconcile` and `reindex`; `readded` does not count it. A retry of `ingest` reports `vector_id` null for it, as for every hidden turn.

  EXAMPLE: "the door code is 4242" was said twice and the second one has no search entry. You hide the first. Before, `taosmd reconcile` made the second one searchable. Now it says `1 missing turn(s) were added as hidden rows` and search finds neither.

  NOT AFFECTED: a message you say again after the hide stays visible. So does a batch sent again on purpose, and a turn that had its own visible entry before a `reindex`. Hidden entries of other agents, and changed chunks of other files in a collection, do not count.

  HOW: nothing to switch on. `taosmd supersede --list-hidden --agent NAME` lists such entries and `taosmd supersede --restore ID` shows one again. Restoring the first entry by its id does not restore the others: the command prints `same words, still hidden:` with their ids (`same_words_hidden` in `service.restore_hidden`). `--restore-all --since DATE` and taking a shelf out of the archive bring back all of them. Python: `taosmd.reconcile()` and `taosmd.reindex()`.

- An older `reindex` that is still running no longer adds a second, visible entry beside a turn that a newer run already added and that was hidden meanwhile.

### Upgrade and rollback

- Nothing to convert and no new setting. Entries that an earlier release already brought back stay as they are; hide them again with `taosmd supersede`.
- If 0.5.152 or older was stopped in the middle of a `reindex`, it is not known which turns had an entry. The next `reindex` then adds every turn whose words were hidden after it as a hidden entry, unless you had hidden only one single entry by its id. Check `taosmd supersede --list-hidden` after it.
- Going back to the previous release works. Entries added hidden stay hidden there.
- Sync with another machine: an entry added this way does not hide anything on the other machine. The hide you made yourself travels as before. A machine with an older release does not know the difference, so update all of them.

### Known limitations

- The time of the hide is compared with the time the turn was archived. If the clock of the computer was set back between the two, the turn can be added visibly.
- After a `reindex` was stopped, the next one still knows which turns had no entry before it began. It does not know about entries that were hidden and lost after that.
- After you restore the archive from an older copy, run `taosmd reindex` for every agent. Archive ids are then used again, and only a new `reindex` drops the old notes.
