### Fixed

- A session summary never gets a made-up duration. `CrystalStore.crystallize`
  took the time of the first and the last turn and put the present time in for
  a missing one, so a session whose last turn had no time could get a duration
  of months, or a negative one. `duration_seconds` is now the time between the
  earliest and the latest real turn time, also when the turns are out of order.
  - With fewer than two real times it is `0.0`: the duration is not known.
  - The returned value and the stored one are now the same, rounded to a tenth
    of a second.
  - Limits: summaries that are already stored keep the duration they have.
    Making a summary again adds a second one with the right duration; the old
    one stays.

### Upgrade and rollback

- Nothing to do. The database does not change, and going back needs no step.
