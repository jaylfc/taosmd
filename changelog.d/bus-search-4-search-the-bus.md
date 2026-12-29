### Added

- Search over the agent bus: `GET /a2a/search?q=...` finds messages by their words, also messages other agents sent to you. Until now an agent could only page through a channel, and `POST /search` finds only what the agent wrote itself.
  - **HTTP:** `q` is required (at most 1,000 characters); `limit` (1 to 50, default 5), `thread`, `sender` (exact name) and `since` (epoch seconds) are optional. The answer is `{"messages": [...], "notice": "..."}`, best match first. Each message has the usual feed fields plus `source` (`"bus"`), `confidence` (share of the question's words found, 0 to 1) and `score_kind`.
  - **MCP and Python:** the tool `a2a_search(query, channel, sender, limit)` and `taosmd.service.a2a_search(...)`. A server that forwards to a remote one forwards this call too.
  - **Who sees what:** the same rules as `GET /a2a/messages`: token, `a2a_receive` grant, channel access list and thread members. What the caller may not read is left out before the limit counts. One request is one search, however many threads are closed to the caller. Superseded messages and deleted channels are not found.
  - **Why it is separate:** the results are other agents' words. They are marked as such and are not mixed into memory answers.
  - **Upgrade and rollback:** nothing to set. No stored data changes.
  - **Limits:** it finds shared words, not meaning. One agent under two names is two senders. There is no page in the dashboard and no CLI command for it yet.
