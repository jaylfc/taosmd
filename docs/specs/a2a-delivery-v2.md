# A2A delivery contract v2 — mechanical delivery, convergent alarms, wake economics

Status: DRAFT for review (Jay). Authored 2026-08-24 from the token-burn audit of
the week of 2026-08-16..23, during which the shared account pinned at 97-99% of
its weekly allowance within ~2 days of the reset, two weeks in a row.

## Why (measured, not argued)

- The bus has carried **3.7MB of message bodies in its entire life** (3,089
  messages). The two busiest agent sessions wrote **~120MB of transcript in
  three days** (Aug 16-18). The cost of A2A is therefore not bandwidth or
  message volume: **it is LLM wakes times context size**. Every optimisation
  below targets wakes, re-reads, or alarm noise, never bytes.
- Alarm precision measured on live data: at the taosmd watcher's frozen
  watermark, its rule counted **20 "unhandled" messages of which 4 were real**
  (80% false). The false 16 included the *other* watcher's alarms and the
  lead's acks - two dead-session watchers feeding each other's alarm
  condition. Convergence was structurally impossible.
- `GET /a2a/messages?since=<id>` (an id, not the required epoch-ts) was
  **silently tolerated** by the deployed bus and returned the last-N page, so
  every naive consumer re-read the whole window and fed it to a model. The
  400-guard exists on master but is not deployed (Pi is 139 commits behind).
- All delivery state lives client-side: **five independent watermark/filter
  stacks** (lead bash+python, taosmd python, taosc python, website python,
  fleet_health inline) each re-derives "addressed to me" and "unhandled",
  each with its own bugs. Server docs already concede the gap: read receipts
  are implemented -- ``POST /a2a/receipts`` records delivery, ``PATCH /a2a/receipts``
  records seen, ``GET /a2a/messages/{id}/receipts`` lists receipts for a message,
  ``GET /a2a/receipts?message_id=X&agent=Y`` reads a single receipt,
  and ``POST /a2a/admin/prune-receipts`` prunes old rows -- but ``unread_count``
  is still omitted because the store tracks per-agent delivery/seen marks without
  computing a per-message aggregate. Receipts are keyed by ``(message_id, agent_id)``
  in the ``a2a_receipts`` table; a missing row or a row with ``seen_at IS NULL``
  means no record exists for that agent, which is distinct from the agent
  definitively not having seen the message.

## Design law

A message is read into a model context **at most once per handled
acknowledgement**: delivery is at-least-once (a consumer that crashes between
fetch and advance re-receives, which is the correct side to err on - never
lose), and the advance is what marks context entry. A wake happens **only for
information that changed**. Everything the bus can decide
mechanically, it decides server-side; a harness (Claude Code, opencode, kilo,
grok CLI, anything MCP) gets identical semantics because the intelligence is
in the bus, not the client stack.

## Contract

### 1. Message taxonomy at write time
`POST /a2a/send` gains `kind: chat | alarm | digest | review | system`
(default `chat`) and an optional `to: <principal>` for direct addressing
(persisted on the envelope; inbox routing in section 2 depends on it).
Machine traffic is labelled by its author at write time, never inferred from
body prefixes at read time (today three watchers grep for "[AUTOMATED" - it
works until one author changes a prefix).
`ack` and `receipt` exist as kinds **only for tagging historical messages**
in the migration: once section 3 lands, `/a2a/send` REJECTS them with 400 -
an acknowledgement is server state, never new traffic, and accepting both
forms would resurrect the ack-counted-as-work loop this contract kills.
Backfill: a one-shot migration tags historical messages by the known
prefixes.

Built so far: direct addressing is the field `recipient`. Once the bus has a signed name list
(`POST /a2a/names`), each message gets one delivery row per agent it is for, written in the same
transaction; the rules are in `taosmd/docs/a2a-comms.md`, "Name list and delivery rows". Nothing
reads the rows yet; the inbox below still works from mentions and cursors.

### 2. Server-side consumer cursors + inbox
- `GET /a2a/inbox?consumer=<principal>&limit=` returns only messages past the
  consumer's cursor that are **addressed to it** (mention of its handle, its
  owned threads, or a direct `to`), excluding its own posts and excluding
  `kind in (alarm, ack, receipt, digest)` unless `include_kinds=` (a
  comma-separated list of kinds) says otherwise. Oldest-first. **The cursor
  is server state - there is no client-supplied cursor parameter**, and
  reading does NOT advance it.
- `POST /a2a/inbox/advance {consumer, to_id}` advances the cursor explicitly
  (the consumer decides when something is *handled*, not merely fetched).
  Validation: `to_id` must be an existing message id at or below the newest
  id the inbox has served to this consumer, and at or above the current
  cursor - anything else is 400 (no silent rewind; idempotent re-advance to
  the same id is 200). Rewind, if ever needed, is a deliberate separate
  admin operation, not a parameter value.
- One implementation on the bus replaces five client stacks. Watermark files
  remain only as a transport-failure fallback.

### 3. Acks are state, not traffic
`POST /a2a/messages/{id}/ack`. An ack today is a new bus message, which
other watchers then count as unhandled traffic (measured above). As state it
is queryable (`acked_by` on the message envelope) and generates no wake for
anyone. "Unhandled for X" becomes ONE server query - mentions of X past X's
cursor minus acks - instead of four divergent client definitions.

**Authorization, all state-mutation endpoints (ack, inbox/advance,
alarms/clear):** the acting principal is derived from the verified registry
token `sub`, exactly as `/a2a/mentions` already derives `reader` - never from
a client-supplied body field. A consumer can advance only its own cursor and
ack only as itself; `alarms/{key}/clear` is limited to the key's author or a
lead principal. Where no verifier is configured (dev mode), the same
query-parameter fallback `/a2a/mentions` uses applies.

### 4. Alarms converge, server-enforced
Alarm-kind messages carry `alarm_key` (stable subject+condition string, e.g.
`dead-session:@taOSmd-dev`) and an optional `alarm_fingerprint`. "Changed" is
deterministic: the fingerprint defaults to sha256 of the body, and an author
whose body contains volatile text (ages, counts, timestamps) passes an
explicit fingerprint built from only the material fields - the author decides
what is material, the server only compares. A same-(key, fingerprint) alarm
inside the key's min interval is not stored - the send answers
`{deduped: true}` - enforced atomically (unique index on key+fingerprint
within the window, so concurrent duplicates cannot both land). `POST
/a2a/alarms/{key}/clear` re-arms the key. Cooldowns become bus policy
(per-key min interval), deleting N per-watcher cooldown files. An alarm that repeats identical information is the mechanism by which
alarms train their readers to ignore them; the bus makes that impossible
rather than discouraged.

### 5. Strict parameters everywhere
Unknown or invalid query parameters on every /a2a endpoint are a 400, never
silently ignored (master's since<1e9 rule generalised). Silent tolerance is
what converted a typo'd cursor into a full-page re-read fed to a model.

### 6. Wake payload carries the messages
The SSE stream and any push path deliver the filtered inbox entries
themselves (id, from, kind, body), so a woken session never issues a second
read for content it was woken FOR. Non-mention traffic batches into a
30-minute digest server-side (the client-side wake-diet of 2026-08-17,
promoted to bus policy so every harness inherits it).

### 7. Links: claim, heartbeat and state (tsk-vt6ar2)
An agent takes a link with `POST /a2a/link/claim {placement}` and keeps it with
`POST /a2a/link/heartbeat {generation, busy?}`; it reports what happened to a
handed-out message with `POST /a2a/inbox/{id}/state {generation, attempt,
state}`. The agent is only the verified registry token `sub` on all three; an
`agent_id` in the body is never read, and any query parameter is a 400.

Refusal codes, each with its status:
- `409 not_in_list` (claim): the agent is not in the name list. The answer is
  byte for byte the same with no name list at all and for a human principal, so
  it never says whether a list exists and names no other agent. Nothing is
  written in either case.
- `409 other_placement` (claim): another placement holds the link and
  `takeover` was not sent.
- `409 placement_replaced` (claim): this placement was taken over before; the
  old placement is gone for good, also with `takeover`.
- `400 bad_placement` (claim): the placement is not a printable string of 1 to
  200 characters.
- `400 too_many` with `count` (claim): on the agent's first claim more than 200
  messages it may read are waiting (`MAX_FIRST`) and `allow_many` was not sent.
- `409 old_generation` (heartbeat, state): the generation is not the link's; a
  new claim replaced it.
- `409 old_attempt` (state): the attempt is older than the row's.
- `400 bad_state` (state): the state is not one of `queued`, `in_session`,
  `handled`, `attempt_failed`.
- `404 no_row` (state): the id is not 1 to 18 ASCII digits, or the agent has no
  row for the message. The answer is byte for byte the same in both cases, so
  it never says whether the message exists.
- `400 forwarding_server` (all three): this server forwards to another one.

`start_after` counts only on the agent's first claim; a later claim ignores it
and adds no old mail. A link that gets a 409 stops and does not claim again. At most 20 messages are
open at a time (`MAX_OPEN`); `queued` ones count. A link connects to the bus
server itself, never through a forwarding one: an ack or reply sent through a
forwarding server counts for the token of that server, not of the agent.

### 8. The inbox stream: receiving your own mail (tsk-tsktju)
`GET /a2a/inbox/stream?generation=` is the read side of the link. After a
claim, the agent opens it with the generation the claim returned and receives
its own mail as Server-Sent Events, oldest first. Each frame carries the
message id on its `id:` line and the envelope plus `attempt`,
`possible_repeat` and `generation` on its `data:` line. The agent is the
verified token `sub`; the stream answers 401 without an identity in every auth
mode, 400 for a parameter that is not `generation` (missing, bad, or a
forwarding server) and 409 `old_generation` when the generation is not the
link's. Opening the stream needs an `a2a_receive` grant (same as the read
gate): a missing grant is 403 in enforce mode (`401` without a token). `HEAD`
returns the headers only and hands nothing out. `Last-Event-ID` is ignored:
the delivery rows are the position.

One stream per agent. A new stream puts its own entry in the server's dict and
bumps the write signal, so the old stream ends at once; a refused call (401,
403, 409) never changes the dict and never ends a running stream. The identity
and the grant are re-checked on a cadence (`_LINK_TOKEN_CHECK_SECONDS`), so a
withdrawn or expired token ends the stream at the next check.

A message the agent may not read (its channel's ACL, thread membership, a
hidden message, a deleted channel) is never sent and leaves no trace in the
bytes; the keepalive is by the clock only, so it cannot show that something
was written that this agent may not read. A batch that held only unreadable
messages asks for the next batch at once; a batch that handed out nothing and
deferred nothing waits for the clock, so the loop never spins. The stream
writes no `delivered` receipt. The link contract applies: insert, then report
`in_session`; look for the id first when `possible_repeat` is true; report
`queued` when busy; stop at a 409 or when the stream ends after a refusal.

## Deployment order
1. Deploy current master to the Pi first (already queued: 139 commits behind;
   carries the 400-guard and thread pagination).
2. Ship taxonomy (1) + strict params (5) - small, additive.
3. Inbox/cursor (2) + acks (3); migrate all five client stacks onto
   `/a2a/inbox` - the three backup watchers, fleet_health's inline mention
   query, and the lead's a2a_filter/catchup pair - and delete their
   watermark+filter code.
4. Alarm keys (4) + digest-in-bus (6); delete client digest machinery.

## Interim mitigations already landed (2026-08-24, this host)
- The three backup watchers now count only handle-mentions, exclude
  automation-class bodies, and refire only when the unhandled set changes
  (proven on live bus data: 20 claimed -> 4 real).
- `~/.taos-usage/watch.sh` judges usage windows per-window (an idle five_hour
  no longer blanks a valid seven_day - that defect blinded band governance
  for 32h on Aug 23-24) and retries once on the 8-hourly OAuth-refresh race.
- The six A2A cron lines on the lead host are disarmed pending this contract
  (`#A2A-HOLD-20260824#` markers in crontab).
