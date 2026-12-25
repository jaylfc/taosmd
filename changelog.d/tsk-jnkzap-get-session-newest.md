### Fixed

- `CrystalStore.get_session()` returns the newest summary of a session. A
  session can be summarised more than once, every run adds a row, and the old
  order was not fixed, so you could get the old summary. The older rows stay.
- Times that are not finite (`inf`, `-inf`, `nan`) count as missing when a
  session is summarised. Before, one such time could give an endless duration
  or stop the summary from being stored.

### Changed

- The result of `CrystalStore.crystallize()` now also has `session_start`, the
  same value as in the row (None when no turn has a real time).

### Upgrade and rollback

- Nothing to do. The database does not change, and going back needs no step.
  Summaries that are already stored keep the values they have.
