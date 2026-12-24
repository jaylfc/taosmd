### Fixed

- `a2a_link` review follow-up: `claim` reads the readable set once and passes it to `unfinished`, so a generator is not consumed twice; the pause after five attempts uses the `PAUSE_AFTER_ATTEMPTS` constant instead of a literal; `hand_over` reads `possible_repeat` in the first row SELECT and drops the second. The test helper `connect` accepts a `row_factory` and the claim, hand_over and report tests run with `sqlite3.Row`; the unused `states_of` helper is gone. `hand_over` no longer deletes the `a2a_retry` row for a message it hands out when that row was a possible repeat, so the next `claim` still sees the repeat state it just reported. New tests cover a generator-readable claim, an `in_session` report after the time ran out and was counted by `due`, every refusal (including `placement_replaced` and `other_placement`) leaving the database byte-identical, twenty queued rows leaving `due` empty while the other waiting rows stay waiting, a repeated id in `readable` being handed out once, the unreadable window restarting after a handover, and agent A not touching agent B's handed row or its `next_try_at`.

  WHY: the review of #1011 left small points and missing tests; nothing calls the module yet, so they are settled before the routes are built on it.

  WHAT changed: nothing user-visible. Nothing calls the module and no route, schema or default behaviour changes.

### How to use

Nothing to install or enable. No route reads or writes these tables yet.

### Upgrade and rollback

Nothing to convert and nothing to upgrade or roll back. Nothing a user can see changes, and no existing data is touched.