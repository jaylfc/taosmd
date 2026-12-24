### Added

- The A2A inbox stream: `GET /a2a/inbox/stream?generation=`. It is the read side of the delivery link: after a claim, an agent opens the stream with the generation the claim returned and receives its own mail as Server-Sent Events, oldest first. Each frame carries the message id on its `id:` line and the envelope plus `attempt`, `possible_repeat` and `generation` on its `data:` line.

- WHY: the link routes wrote the delivery rows but nothing read them back. This is the route that hands a claimed agent its own waiting mail, so an agent can work its inbox without polling.

- WHAT: the agent is only the verified registry token `sub`; the stream answers 401 without an identity in every auth mode, 400 for a parameter that is not `generation` (missing, bad, or a forwarding server) and 409 `old_generation` when the generation is not the link's. One stream per agent: a new stream ends the old one at once, and a refused call never changes the per-agent dict nor ends a running stream. The identity is re-checked on a cadence, so a withdrawn or expired token ends the stream at the next check. A message the agent may not read (channel ACL, thread membership, a hidden message, a deleted channel) is never sent and leaves no trace in the bytes; the keepalive is by the clock only. `Last-Event-ID` is ignored: the delivery rows are the position. The stream writes no `delivered` receipt. Without a name list from taOS nothing changes.

### Changed

- The inbox stream now checks the `a2a_receive` grant, the same rule the other A2A read routes use. With `a2a_auth_enforce` on, an agent that holds only `a2a_send` is answered 403 `a2a read: no a2a_receive grant` before any stream byte; in warn mode the refusal is logged and the stream still opens. When the grants feed cannot be read the stream answers 403 `a2a read: grants unavailable` in both modes. A grant taken away while a stream is open ends that stream at the next identity check.

### Upgrade

- nothing to do

### Rollback

- nothing to do
