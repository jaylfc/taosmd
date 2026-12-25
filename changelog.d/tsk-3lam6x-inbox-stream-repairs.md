### Added

- The A2A inbox stream now exposes HTTP 403 when the `a2a_receive` grant is missing in enforce mode, matching the other read routes.
- `HEAD /a2a/inbox/stream` returns only headers: no entry in the dict, no hand-over, no wake of another stream.
- A write timeout of 30 seconds on the connection: a timed-out write ends the stream quietly, like a client that went away.
- When a batch holds only unreadable messages, the next batch is requested at once instead of waiting for the clock; a batch that handed out nothing and deferred nothing still waits so the loop never spins.
- Before storing the entry under `inbox_streams_lock`, `a2a_link_due` is asked once more so a request with an old generation cannot take the place of a newer stream; it then answers 409 like the first check.
- Right before `a2a_link_hand_over`, the entry is checked to still be mine; this narrows the gap but does not close it.
- The write signal is gotten before the entry goes into `inbox_streams`, so a failed setup never leaves a signal-less entry behind; a `try/finally` removes the entry right after it is stored.

### Changed

- The `a2a_link_due` call inside the stream handler now has a `RuntimeError` handler that lets the stream continue (headers sent) so the loop can end on the next `a2a_link_due` iteration rather than aborting before the 200 response.

### Upgrade

- nothing to do

### Rollback

- nothing to do
