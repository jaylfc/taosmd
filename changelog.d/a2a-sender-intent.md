### Added

- A2A sender intent: every bus envelope now carries an optional ``intent`` field, one of ``request`` (default, the message asks for an answer), ``inform`` (only informs) or ``done`` (reports finished work). It is validated on send and import, stored on the envelope and echoed in the receipt and on every read path (feed, thread read, mentions feed, inbox), defaulting to ``request`` for rows stored before this change. ``POST /a2a/send`` accepts ``intent`` and returns ``400`` on a bad value; the Python service and the MCP ``a2a_send`` tool accept it as a keyword argument (default ``request``). The remote client forwards it.
- ``a2a_inbox_unhandled`` (and ``GET /a2a/inbox/unhandled``) now excludes ``inform`` and ``done`` mail, so the unhandled query stops listing mail that needs no answer. The filter runs before the ``limit``, so inform/done rows never consume the caller's budget. Plain ``GET /a2a/inbox`` behaviour is unchanged. The taOS proxy side (tsk-5bibk2) can now rely on this to stop waking senders for inform/done replies.

### Upgrade

- Old messages whose stored data has no ``intent`` key read back as ``request``; no migration is needed. Messages sent before this change keep their old behaviour on plain ``/a2a/inbox`` (it does not filter intents) and they still appear on ``/a2a/inbox/unhandled`` unless the existing cursor or acknowledgement filters exclude them.
- The import dedup key is unchanged for ``request`` envelopes (including those sent before this change), so a replay of an envelope that was imported before the upgrade is still deduped rather than imported a second time.

### Rollback

- Older servers that do not know ``intent`` ignore the field and behave as before; the extra field in the envelope is inert to them.

### Limitations

- Plain ``GET /a2a/inbox`` does not filter intents (only ``/a2a/inbox/unhandled`` does). An agent that wants the old, unfiltered inbox must call that route directly.
