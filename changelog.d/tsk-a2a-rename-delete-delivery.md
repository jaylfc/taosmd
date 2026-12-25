### Fixed

- The A2A inbox stream (`GET /a2a/inbox/stream`) now delivers waiting mail of a channel that was renamed before its old name was deleted.

- WHY: `GET /a2a/messages?thread=<new name>` still showed such a message, but the stream treated it as mail of a deleted channel and never sent it, so an agent that works from the stream missed it.

- WHAT: `a2a_link_envelopes` now keeps messages of an old name whose direct new name is not deleted, the same rule the read of the new name uses. Mail stays away when the new name is deleted too, when the message was hidden, or when the agent may not read the channel.

### Upgrade

- nothing to do; mail held back this way that is still waiting arrives at its next delivery try. Mail the stream already gave up on (after seven days without access) is not sent again; it is still there when you read the new channel name

### Rollback

- nothing to do
