### Added

- `HEAD /a2a/inbox/stream` answers with the headers only. It hands out no message and does not end the stream that is open for that agent. Before, a HEAD request opened a real stream.
- The inbox stream has a write timeout of 30 seconds. A client that stays connected but stops reading no longer keeps its stream open: the stream ends, and a message it did not confirm comes again on the next one.

### Changed

- When a batch held messages the agent may not read, the inbox stream asks for the next batch at once instead of waiting up to 5 seconds, so a readable message behind many unreadable ones arrives without that delay. Keepalives still go by the clock only.

### Fixed

- A request with an old `generation` can no longer take the place of a newer inbox stream that was claimed while the request was being checked. It gets `409 old_generation`.
- A fault while an inbox stream is being set up leaves no entry behind, and the client gets a `500` instead of no answer.

### Documentation

- The `403` for a missing `a2a_receive` grant on `GET /a2a/inbox/stream` (enforce mode) is now named in the A2A guide and the delivery spec. The behaviour itself is not new.

### Upgrade and rollback

- Nothing to do in either direction. No stored data changes.
