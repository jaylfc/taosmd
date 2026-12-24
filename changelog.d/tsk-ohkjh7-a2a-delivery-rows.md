### Added

- The archive store now also creates the three tables an agent's link needs:
  ``a2a_link``, ``a2a_link_replaced`` and ``a2a_retry``. They are made when a
  store is opened, with no migration number, and an older taOSmd ignores them.

  WHY: an agent's link takes over its mail with ``a2a_link.claim``. Three things
  on the table side were missing: the link tables are not created anywhere, an
  agent that wants mail from before the first name list has no rows for it, and
  an ack taken by an older taOSmd did not mark its row.

  WHAT: the first name list now also remembers ``a2a_delivery_rows_from``.
  Every bus message with a higher id gets its delivery rows by itself, and
  ``a2a_delivery.add_old_rows`` back-fills, for one agent, the rows of messages
  from before that mark: one row per message the names list sends that agent,
  at the message's own timestamp, never rewriting a row that exists.
  ``a2a_delivery.use_acks_without_rows`` marks an older row handled when the
  agent's id is in the message's ``acked_by``. No route calls these yet; the
  routes are the next part.

### Upgrade and rollback

- Nothing to convert: the new tables are created at the first start. Without a
  name list nothing is written, and an older release ignores the tables and
  keeps working; messages it writes get their rows when this release starts
  again.

### Known limitations

- The rows are not read by any route yet; ``GET /a2a/inbox`` works as before.
  The link that delivers from them is the next part.
