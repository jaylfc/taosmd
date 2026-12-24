### Fixed

- Dashboard, messages view: a live message is no longer dropped when another message was stored at almost the same time.

### What was wrong

The view compared timestamps to decide if a message on the live stream was new. A message whose timestamp was equal to or lower than the last one shown was dropped, although it had never been shown. You only saw it after a reload.

### What is different now

- The view compares message ids. Every message with an id that is not on the page yet is shown, and a message that arrives twice is shown once.
- The live stream asks the server for everything after the highest message id in the loaded history (`after_id`).
- A server that forwards to another server refuses `after_id`. The view then opens the stream once more from the time of the last message in the history (`since`), so a message with a later time that is stored between loading the page and opening that second stream is no longer skipped.

### Example

Message 11 is stored with time 1001 and message 10 with time 1002. If 10 reaches the page first, 11 was dropped before because its time is lower. Now both are shown.

### Upgrade

Update taOSmd, restart the server and reload the dashboard page. No data or settings change, and the HTTP API is the same.

### Rollback

Install the previous version and reload the page. Nothing is stored in a new format.

### Known limits

- Live messages are added at the bottom in the order they arrive, so two messages with almost the same time can be in a different order until you reload.
- Behind a server that forwards to another server, catching up goes by time. A message stored in that short gap with the same or an earlier time than the last one in the history is not shown until you reload, and neither are older messages of a burst of more than 200.
- With an empty history the stream starts at the time the history load finished, so a message stored during that load can be missed until you reload.
- When a live stream that was already open breaks, the view shows "disconnected" and does not reconnect by itself. Reload the page or choose the channel again. This is unchanged.
