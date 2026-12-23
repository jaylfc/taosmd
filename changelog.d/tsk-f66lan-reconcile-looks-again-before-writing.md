### Fixed

- `taosmd reconcile` looks at the store again before each write, so a memory that another process hides, restores or stores while it runs is respected.

  WHY: `reconcile` read the store once, worked out which archived turns have no search entry, and then added them. Adding takes time, because each turn is embedded. When another process (for example the server beside the CLI) changed the store meanwhile, the run went on with what it had read. A memory of an early version that was hidden during the run could become searchable again. Two runs at the same time each counted the same turns in `readded`. The slower run could also replace the newer `unclear_hidden` number with its older one.

  WHAT: right before a turn is written, under the write lock, `reconcile` checks that the turn still has no entry and that no old entry without an archive id and with the same words was added, removed, hidden or restored since the read. If one was, the turn is left for the next run. `readded` counts only entries this run added. `unclear_hidden` (and with it `checked_ok`) is counted again at the end of a repair, in one step with writing it.

  EXAMPLE: the same words were said twice, one turn has an old entry and the other has none. You hide the old entry while `taosmd reconcile` is running. Before, the run added the second turn and the words were searchable again. Now it adds nothing and reports the turn under `unclear_hidden`.

  HOW: nothing to switch on. It applies to `taosmd reconcile`, `taosmd.reconcile()` and every other caller of it. `reconcile --check` writes nothing, as before.

### Upgrade and rollback

- Nothing to convert, no new setting, no change to the stored files. Going back to the previous release works.
- `readded` can now be lower than `missing` when another process was faster or changed the same words. Run `taosmd reconcile` again: turns that got their entry are no longer missing.

### Known limitations

- The archive is read once per run. A turn archived after that read is not part of the run, and `unclear_hidden` does not count it until the next one.
