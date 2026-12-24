### Fixed

- Delivery rows now settle five points that were left open when the rows were first read, so the link that delivers from them can read them.

  WHY: a name can arrive after the message, a reply can be answered before anyone has a row for it, and a message can be hidden or its channel deleted after it was sent. Until now the answer could name an author whose message was gone, or leave a row waiting when the agent had already answered.

  WHAT:

  - A name that is a permanent id in one list and a name of another agent later is resolved with the sender as he was in that thread, so the row is written for the agent the thread shows, not for whoever holds the id now. The sender's own message is never given a row to himself.
  - A verified reply to a message nobody had a row for is remembered in a new `a2a_answered` table. When the name arrives later the row is marked handled, not left waiting. An unverified reply is not remembered. The remembered rows are dropped with the unresolved ones after 24 hours.
  - The answer of a send no longer names the author of a message that can no longer be read: a message that was superseded, or one in a channel that was deleted and is not an old name, is left out of `delivery.to`. In a deleted channel this also holds for a message that is no reply: the one other person who wrote there is not named. The row itself is still written.
  - `a2a_ack` only works on `a2a` bus messages now. The id of any other event gives `None` and the caller answers "not found", and nothing is written.

  EXAMPLE: CAT writes `@newbie please`; BEN answers with a token; later BEN gets the name `newbie`. The row for BEN on CAT's message becomes handled instead of waiting. A second reply after the first message was superseded no longer lists its author in `delivery.to`.

  HOW: no configuration. `MailHook.after` writes the `a2a_answered` line, `_resolve_waiting_names` marks the row from it, and `Threads.is_hidden` reads the superseded messages and the deleted channels from the data dir, only when the answer would name somebody because of what was written in the thread before. Nothing commits here; the caller owns the transaction.

### Upgrade and rollback

- Nothing to convert: `a2a_answered` is made at the first start with the other new tables. An older release ignores it and sees the old behaviour: a late name leaves the row waiting, and a reply after a hidden message can still name the author. Deleting the table is safe: at most the answers of the last 24 hours to a name nobody had yet are forgotten, and such a row then stays waiting.
- To roll back just this fix, the tables are new and unused by any older route, so an older build runs as before.

### Known limitations

- When the only message of the other person in a thread is superseded, a new message there that is no reply still names that person in `delivery.to`.
- A name that became an agent id and later a name again stays nobody for a reply (then the mail has no `reply` row; an @name or `recipient` still reaches him).
