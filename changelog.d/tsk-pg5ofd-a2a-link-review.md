### Fixed
- `a2a_link` review follow-up: `claim` now reads the readable set once and passes it to `unfinished`, so a generator is not consumed twice; the pause after five attempts uses the `PAUSE_AFTER_ATTEMPTS` constant instead of a literal; `hand_over` reads `possible_repeat` in the first row SELECT and drops the second one; the test helper `connect` accepts a `row_factory` and the tests run claim, hand_over and report with `sqlite3.Row`; the unused `states_of` helper is gone. New tests cover a generator-readable claim, an in_session report after the time ran out and was counted by `due`, refusals that leave the database byte-identical, twenty queued rows leaving `due` empty, a repeated id in `readable` being handed out once, the unreadable window restarting after a handover, and agent A not touching agent B's handed row or its `next_try_at`.

### Upgrade
- Nothing.

### Rollback
- Nothing.
