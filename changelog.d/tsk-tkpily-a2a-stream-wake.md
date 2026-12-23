### Changed

- `GET /a2a/stream` sends a message as soon as it is written, and a client that comes back gets everything it missed.

  WHY: the stream looked for new messages once a second, so a message took about half a second on average. Its position was a timestamp and each look returned only the newest 200 messages. After a gap with 990 messages, 790 were missing without an error, and the second of two messages with the same timestamp could be lost.

  WHAT: a message written by the server wakes every open stream. The position is now the message id, so nothing is capped, skipped or lost to equal timestamps. Every frame has its message id on an `id:` line. To resume, send that id in the `Last-Event-ID` header (a browser `EventSource` does this by itself when it reconnects) or as `after_id=`. The first one present decides: the header, `after_id=`, `since=`, now. `after_id=0` sends everything from the start.

  EXAMPLE: the last frame you read was `id: 4711`. This sends every later message, then stays open for new ones:

      curl -N -H 'Last-Event-ID: 4711' 'http://localhost:7900/a2a/stream?thread=general'

  An id that is not a plain number, or is higher than the newest id in this archive, is a 400.

### Upgrade and rollback

- Nothing to do and nothing to convert. Clients that read only the `data:` lines work as before.
- What an old client sees: an extra `id:` line per frame, all messages since `since=` instead of the newest 200, and a `: keepalive` comment about every 5 seconds instead of every second. A client that gives up after less than 5 seconds of silence needs a longer timeout.
- Going back to the previous release works. It ignores `Last-Event-ID` and answers `after_id=` with a 400.

### Known limitations

- A message that another process writes into the same archive (for example the command line beside the server) can take up to 5 seconds.
- A server that forwards to a remote taOSmd server still looks once a second and sends no `id:` lines. It ignores `Last-Event-ID` and answers `after_id=` with a 400. Connect to the other server directly.
- A stream started with `since=` holds back messages that carry an earlier time, as before. If the clock of the computer was set back, that includes new ones. Resume by id to miss nothing.
- After the archive was replaced by an older copy, ids are given out again and an old id means nothing. Start again with `since=`. Only an id above the newest one is noticed, with a 400.
- The delivered mark is written after the message was sent. A connection that breaks between the two leaves a message that was received but is not marked, and resuming after its id does not add the mark. If the mark cannot be written, the server logs it and the stream goes on.
