### Fixed

- A memory hidden by an early version no longer comes back through `taosmd reindex` or `taosmd reconcile`.

  WHY: rows written by early versions do not record which archived turn they came from, some not even their project. When several turns had the same words, both commands guessed which one had been hidden. A wrong guess made the hidden words searchable again and still reported success. This happened when the words were also said in another project and that turn had no vector (the hidden row recording no project), and when they were said twice in the same project.

  WHAT: the turns that could be the hidden one are counted. If there are rows for all of them, nothing is added. If there are more turns than rows, none of them is added and the surplus is reported as `unclear_hidden`. A turn that has a visible row under its archive id is known not to be the hidden one. The hidden row itself is not changed. Visible rows that may be the twin of such a hidden row are embedded again where they are and are not cleared.

  Early versions also wrote visible rows without their project, and such a row is found from every project. When one has the words of an old hidden row, `reindex` now looks in the archive: if only one project is possible, the row gets it back. If more than one is possible, the row is deleted instead of guessed: turns of a project with nothing hidden are built again from the archive, and the others are reported as `unclear_hidden`. If more than one is possible and the hidden row records no project either, no turn is certain and the visible row stays as it is. `reconcile` does not do this.

  EXAMPLE: "the door code is in the blue folder" was said in project `p1`, which got no vector, and in project `p2`, where you hid it. Before, `reindex` could add a visible copy. Now both stay out of vector search and it prints: "1 turn(s) have the same words as a memory hidden by an early version and were left out of vector search. They are still in the archive. See `taosmd supersede --list-hidden`; restore the hidden row, then run reindex again."

- `reconcile` and `reindex` reply with `unclear_hidden`; `checked_ok` / `reindexed_ok` is false when it is above 0. The `reindex` reply also has `failed`, the turns that could not be embedded. On the command line the status is `UNCLEAR`, and `taosmd reindex` exits 0 for it, because running it again changes nothing.

### Added

- `GET /health` can report `vectors: hidden_unclear`. `GET /stats` has a `vectors` block with the state, the number per agent and what to do. The number is remembered in the store and goes back to 0 when a later `reindex`, or `reconcile` with repair, finds nothing unclear. `--check` never changes it.

### Upgrade and rollback

- Nothing to switch on and nothing to convert. Hidden rows keep their id, text, details, hidden state and history.
- Going back to the previous release works, but it ignores the number and guesses again as it did before. If you have memories hidden by an early version, do not run `reindex` or `reconcile` there, whatever the number says: it is 0 until one of the new commands has run to the end.

### Known limitations

- The turns left out are not found by vector search until the hidden row is restored; they are still in the archive.
- A project that has both a hidden old row and turns that lost their vectors reports them all as unclear, although only one was hidden.
- When the project of an old visible row cannot be told, `reindex` can take a memory out of vector search that was found before. It is reported as unclear and stays in the archive. When the hidden row records no project either, the visible row stays and is still found from every project, as before.
- When the same words were said twice in one project and one of the two was hidden, an old visible row gets no archive id, because which turn it was is not known. Checks that use the archive id, such as the claims filter in search, do not apply to that row, as before.
- `reconcile` can report another number of unclear turns than `reindex`, because it does not look up missing projects.
- When an old row with the words records no project, the turns of every project with those words are counted together, so a turn of another project can be left out too.
- An old row that never had an archived turn (it was written straight to the vector store) cannot be told from one that had. When such a row, hidden or visible, has the same words, `reindex` can in rare cases give a visible old row the name of the wrong project. It is then no longer found from the other projects.
- Restoring and hiding do not change the number by themselves; the next `reindex` or `reconcile` does.
