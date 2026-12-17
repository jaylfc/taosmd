### Fixed

- `answer_context` checks its inputs and keeps more of what it found, in Python, over HTTP (`POST /answer-context`) and through the MCP tool `memory_answer_context`:
  - `limit` must be a positive integer no greater than 500 (`taosmd.answer_context.MAX_LIMIT`). Zero, negative, non-integer and larger values are refused (400 over HTTP, `ValueError` in Python and MCP) instead of being passed on. `budget_tokens` is range-checked too; its upper bound was revised by the follow-up answer_context entry in this release (HTTP and MCP accept up to 1,000,000).
  - A matching turn that sat inside a session block later dropped to fit the budget is now kept as a standalone hit when it fits, instead of disappearing with the dropped session.
  - `grow` (on by default: spare budget grows each session to the whole session) is now honoured over HTTP as a boolean `"grow"` field, by the remote client in `taosmd.remote`, and by the MCP tool. Before, only in-process calls could turn it off.
  - Control characters in a turn's role and session fields can no longer disturb the layout of the returned context, and the turn is never dropped because of them. The exact handling was refined by the follow-up entry.

  Why: the limits were unbounded and unchecked, so one call could ask for far more work than any reader can use, and odd metadata could change how the context is laid out for the reader model. Callers that send a positive `limit` up to 500 and a sane budget see no change.
