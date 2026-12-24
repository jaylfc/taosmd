### Fixed

- Sync no longer leaves words hidden on one machine when the other machine has the same words visible and was said again after the hide that made this machine's copy hidden.

  WHY: `reconcile` and `reindex` add a missing turn as a hidden row when its words were hidden after it was archived, and mark that row with a `hidden_with` note naming the row that hid the words. When the two machines merge, a row with such a note is treated as "the words are hidden here" and the peer's row with the same key is dropped, even when the peer has the words visible because the person said them again after the hide. The words then show on one machine and not the other.

  WHAT: when the local row is a copied hide, the peer's row is visible, and the peer's `timestamp` is later than the hide time in that note, the peer's visible row is now added as a new local row beside the copied one. The copied row is not changed. The new row is counted in `added`, not `deduped`, and the next merge of the same two stores adds nothing. In the same function, `metadata_updated` now counts any change to a row's metadata, not only one that came from a newer `created_at`, so a peer's own hide taking over a copied one is counted even when its `created_at` is older.

  EXAMPLE: machine A hid "the door code is 4242" (its second copy has no vector and is added hidden by `reconcile`, with a `hidden_with` note). Machine B has the same words visible, said after that hide. Before, `taosmd sync` from B to A reported the row as duplicate and A still could not search the words. Now A gains a visible row beside its hidden one, and search on A finds the words.

  NOT AFFECTED: a message said again after the hide on the same machine stays visible, and a row with no usable time (no `timestamp`, a bool, or a text) still cannot be told and stays hidden. A peer's own later hide still takes over a copied one, as before.

  HOW: nothing to switch on. `taosmd sync` (or `merge_vectors`) does it. The copied row keeps its own `hidden_with` note, so `taosmd supersede --list-hidden` still shows the hidden copy, and `taosmd supersede --restore` on the new visible row shows the words. Python: `taosmd.merge_vectors(local, peer)`.

### Upgrade and rollback

- Nothing to convert and no new setting. Entries that an earlier release already brought back stay as they are; hide them again with `taosmd supersede`.
- Going back to the previous release works: the extra visible row stays visible there and the hidden copy stays hidden.
- Sync with another machine: a machine with an older release does not know the difference and may still hide its own visible entry when it merges from an updated one. Update all machines, or restore that entry with `taosmd supersede --restore ID`.

### Known limitations

- A message stored with a custom, older time stays hidden, because the merge compares the peer's `timestamp` with the hide time and cannot tell an older stated time from an older word.
- The peer's row is added only when both its `timestamp` and the time the peer stored it (`created_at`) are later than the hide time.
- Known limitations, beside the line about the older time: a message stored before the hide with a time in the future stays hidden. A row whose stored time was made new after the hide (a rebuild with `taosmd reindex`) AND that has a time in the future cannot be told from words said again, and arrives visible.
