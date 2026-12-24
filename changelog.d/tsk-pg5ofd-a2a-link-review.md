### Fixed

- The store side of the coming agent link (`taosmd/a2a_link.py`): small corrections from the review of #1011, and the tests that were missing.

  WHY: nothing calls the module yet, so these points are settled before the routes are built on it.

  WHAT changed: `claim` reads the `readable` ids once, so a generator works and `unfinished` counts correctly. The pause after five attempts has a name, `PAUSE_AFTER_ATTEMPTS`. `hand_over` reads the possible repeat together with the rest of the row. Nothing a user can see changes: no route, schema or default is different.

  TESTS: the limit of 20 open messages is now counted while the messages are out, so that test can fail. New tests cover every refusal of `claim`, a late report, twenty queued messages, a repeated id, the seven days without access starting again, two agents side by side, and `sqlite3.Row` connections.

### How to use

Nothing to install or enable. No route reads or writes these tables yet.

### Upgrade and rollback

Nothing to convert, nothing to upgrade and nothing to roll back. No existing data is touched.
