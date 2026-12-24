### Added

- The message bus writes down which agent each message is for, once taOS sends it the list of agents and their names.

  WHY: until now every program that reads the bus worked out for itself whether a message was meant for its agent. Short names, renames and replies were missed, and nobody could tell whether an agent had a message.

  WHAT: `POST /a2a/names` takes a list of agents and names that is signed by the taOS registry. From the first list on, every message sent gets one row per agent it is for, in the same transaction as the message. A message is for an agent when `recipient` names it, when its @name is in the first line, when it answers a message of that agent in the same thread, or when the thread is a talk between two. The answer of `POST /a2a/send` then has `delivery` with `to` (permanent ids) and `unresolved` (names nobody has). A name nobody has waits 24 hours for a newer list. An ack, or a reply whose sender was proven by a token, marks the row as handled. A sender who may post in a channel but not read it is not told in `to` who wrote there; a server that forwards to another one leaves out `delivery` for that sender.

  `POST /a2a/send` now reads `recipient`. It was dropped without a word before, also when a client that forwards to another server sent it. Such a client now passes on `kind` as well.

  EXAMPLE: `{"from": "ann", "body": "@ben please look"}` is answered with `"delivery": {"to": ["ben-2026"], "unresolved": []}`.

  HOW: taOS sends the list; nothing to do by hand. Threads that are never a talk between two are named in `a2a_broadcast_threads` in `config.json` (default `["general"]`). The route needs a configured registry and a `bus_id`. There is no button or key for this in the dashboard.

### Upgrade and rollback

- Nothing to convert: the new tables are made at the first start. Without a name list no rows are written and every answer stays as it was, except that `recipient` counts and a `recipient` that is not printable text of at most 200 characters is a `400`. An empty one counts as none.
- An older release ignores the tables. Messages it writes get their rows when this release starts again.

### Known limitations

- The rows are not read by any route yet; `GET /a2a/inbox` works as before. The link that delivers from them is the next part.
- Messages from before the first name list get no rows.
- A reply sent before a newer list gives its sender a row for the message it answers does not mark that row. An ack does.
