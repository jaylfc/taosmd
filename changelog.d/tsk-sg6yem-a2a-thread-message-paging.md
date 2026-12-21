### Changed

`GET /a2a/threads/<thread>/messages` (and `taosmd.service.a2a_thread_messages`)
now pages in the database instead of loading the whole thread into memory.

What: `a2a_thread_messages` used to call
`archive.query(event_type=EVENT_A2A, app_id=thread, limit=100_000)` and then
filter, sort and slice every row of the thread in Python. `Archive.query`
gains id/timestamp cursor bounds (`after_id`, `before_id`, `after_ts`,
`before_ts`) and an `ascending` option, and `a2a_thread_messages` asks SQLite
for only the rows a page needs, walking by archive id (a strict total order)
so pages never skip or repeat a message. `Archive.query` also accepts
`order_by_id` so a thread walk can order by id alone (record order), which is
what paging uses. A page reads at most `max(limit, 50)` rows per batch, plus further
batches only while the page is short of `limit` readable rows; hidden rows
are skipped without a cap, so a page never comes back short while readable
rows remain. Remote (`RemoteClient`) forwarding and `GET /a2a/messages` are
unchanged.

Why: on big threads every page read the whole thread (slow and memory-heavy);
`archive.query` returns newest first, so a thread over 100_000 rows silently
dropped its oldest rows and `after=` paging could never reach them
(zero-loss defect); and `before=N` alone returned the thread's oldest page
instead of the `limit` messages immediately before N. Follow-up: timestamps
can be out of record order (time.time() is taken before the write lock and a
possible seal wrap), so ordering by timestamp could skip rows when the cursor
walked by id; thread paging now follows record order (id).

Behaviour change (`before=` ordering): `before=N` alone now returns the
`limit` messages immediately before N, still listed oldest first by record
order. It used to return the oldest page of the thread. `after=`, `after=` +
`before=` and the response shape (`{"thread", "messages"}` with the 200 cap
on `limit`) are unchanged.

Examples:

  # Page forward: messages after id 42, oldest first, 20 per page.
  GET /a2a/threads/ops/messages?after=42&limit=20

  # Page backward: the 20 messages immediately before id 42, oldest first.
  GET /a2a/threads/ops/messages?before=42&limit=20

  # Rows strictly between two cursors.
  GET /a2a/threads/ops/messages?after=42&before=200&limit=20

Filtered rows: messages with `admin_action`, superseded messages, and rows
of a deleted channel are never returned. Hidden rows are skipped without a
cap; the scan keeps fetching batches until `limit` readable rows are found
or the thread is exhausted. There is no next-cursor field in the response.

Upgrade and rollback: no schema or data change; safe to upgrade or roll back
on any existing archive. Roll back to the previous release at any time.

Limitations: cursors are message ids or float timestamps (a float that is
also an id is treated as a timestamp, as before); timestamp ties are no
longer ambiguous for paging because paging follows id. Int cursors outside
SQLite's 64-bit range are normalised before being bound: an `after` above
the range returns an empty page, an `after` below the range is no bound, a
`before` below the range returns an empty page, and a `before` above the
range is no bound (the paging direction is unchanged).
