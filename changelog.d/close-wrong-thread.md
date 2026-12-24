### Fixed

- `close_stores()` refuses a call from the wrong thread at once, also while a close is already running.

  WHY: SQLite connections belong to the thread that opened them, so `close_stores()` has to run there. A call from another thread was refused only when no close was running. During a running close it waited, found nothing left to close and returned 0, which reads as "nothing was open" and not as "you called this from the wrong thread".

  WHAT: such a call now raises `RuntimeError("close_stores() must run on the thread that opened the stores")` without waiting, and closes nothing. With no `data_dir` this counts for every data dir that is being closed, also one that starts closing during the wait. A second call on the right thread still waits until the files are free and then returns 0. The HTTP API, the CLI and the settings do not change.

### Upgrade

- nothing to do, unless your code calls `close_stores()` from a second thread during a close: it now gets the `RuntimeError` in place of 0

### Rollback

- nothing to do, no stored data changes
