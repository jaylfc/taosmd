### Fixed

- `close_stores()`: a call from a thread that did not open the stores now raises `RuntimeError("close_stores() must run on the thread that opened the stores")` straight away, before it waits for a close that is already running on the opening thread. It used to wait, find the stores closed, and return 0 without closing anything from the wrong thread. A call from the opening thread still waits for a running call and returns the number of data dirs closed. Nothing else changed, and there is nothing to roll back.
