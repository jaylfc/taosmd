### Added

- Three A2A link routes: `POST /a2a/link/claim`, `POST /a2a/link/heartbeat` and `POST /a2a/inbox/{id}/state`. They are the write side of the delivery rows: an agent takes a link for a placement, keeps it alive, and reports what happened to a handed-out message.

  WHY: every bus message has one row per agent it is for, and `a2a_link` could already hand rows out, take reports and retry, but no route used it. This card adds the three routes that write; the stream is the next card.

  WHAT: the agent is only the verified registry token `sub`; an `agent_id` in the body is never read and any query parameter is a 400. `claim` checks the agent is in the name list (`409 not_in_list`, the same answer with no list and for a human), adds old rows from before the first name list when the agent claims for the first time and gives `start_after`, applies stored acks, and counts only channels the agent may read in `unfinished`. `heartbeat` writes the link's `heartbeat_at` and `busy`. `state` moves a handed-out row on and answers the state name. A server that forwards to another one answers `400 forwarding_server`. Without a name list from taOS nothing changes.

### Upgrade

- nothing to do

### Rollback

- nothing to do
