### Fixed

- A memory hidden by an early version no longer comes back through `taosmd reindex` or `taosmd reconcile`.

  WHY: rows written by early versions do not record which archived turn they came from, some not even their project. When several turns had the same words, both commands guessed which one had been hidden. A wrong guess made the hidden words searchable again and still reported success. This happened when the words were also said in another project and that turn had no vector (the hidden row recording no project), and when they were said twice in the same project.

  WHAT: the turns that could be the hidden one are counted. If there are rows for all of them, nothing is added. If there are more turns than rows, none of them is added and the surplus is reported as `unclear_hidden`. A turn that has a visible row under its archive id is known not to be the hidden one, and when only one turn is left, its archive id is written into the hidden row. Visible rows with the words of such a hidden row are embedded again where they are and are never cleared.

  EXAMPLE: "the door code is in the blue folder" was said in project `p1`, which got no vector, and in project `p2`, where you hid it. Before, `reindex` could add a visible copy. Now both stay out of vector search and it prints: "1 turn(s) have the same words as a memory hidden by an early version and were left out of vector search. They are still in the archive. See `taosmd supersede --list-hidden`; restore the hidden row, then run reindex again."

- `reconcile` and `reindex` reply with `unclear_hidden`; `checked_ok` / `reindexed_ok` is false when it is above 0. The `reindex` reply also has `failed`, the turns that could not be embedded. On the command line the status is `UNCLEAR`, and `taosmd reindex` exits 0 for it, because running it again changes nothing.

### Added

- `GET /health` can report `vectors: hidden_unclear`. `GET /stats` has a `vectors` block with the state, the number per agent and what to do. The number is remembered in the store and goes back to 0 when a later `reindex`, or `reconcile` with repair, finds nothing unclear. `--check` never changes it.

### Upgrade and rollback

- Nothing to switch on and nothing to convert. `reindex` may add `archive_span_id` to a hidden row; its id, text, hidden state and history do not change.
- Going back to the previous release works: it reads that key already, ignores the stored number, and guesses again as it did before. Do not run `reindex` or `reconcile` on the older release if the number is above 0.

### Known limitations

- The turns left out are not found by vector search until the hidden row is restored; they are still in the archive.
- A project that has both a hidden old row and turns that lost their vectors reports them all as unclear, although only one was hidden.
- When an old row with the words records no project, the turns of every project with those words are counted together, so a turn of another project can be left out too.
- Restoring and hiding do not change the number by themselves; the next `reindex` or `reconcile` does.
