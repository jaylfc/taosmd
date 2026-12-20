### Added

- `ingest` accepts an event time and a default role on every surface: Python `taosmd.ingest(transcript, agent=..., timestamp=..., role=...)`, HTTP `POST /ingest` (`"timestamp"` and `"role"` in the JSON body) and the MCP tool `memory_ingest` (`timestamp` and `role` arguments).

  Until now the only time stored for a turn was the moment the archive recorded it. Importing an old conversation, or replaying turns from another system, stamped every turn with the import date, so date questions and the dated session blocks from `answer_context` were wrong.

  `timestamp` takes epoch seconds (int or float) or an ISO-8601 string with a UTC offset; a trailing `Z` is accepted. It is converted to epoch seconds UTC and stored on each turn as `timestamp` and `event_timestamp`, next to the archive's own ingestion time, and later searches see it in the hit metadata. A turn that already carries its own `timestamp` keeps it (converted the same way); the call-level value fills in turns that have none. Naive strings (no offset), booleans, negative numbers and non-finite numbers are refused: `ValueError` in Python and MCP, 400 over HTTP. `role` is applied to any turn whose role is missing or `unknown`; a bare text transcript is otherwise stored with role `unknown`. Example body: `{"text": "We moved the launch to May.", "agent": "assistant", "timestamp": "2026-05-08T09:00:00Z", "role": "user"}`.

  Breaking change: a turn's own `timestamp` field is now validated and stored as epoch seconds. Callers that put naive ISO strings, or other free text, in a turn's `timestamp` and relied on it being stored as given now get `ValueError`; add an offset (`+00:00` or `Z`) or send epoch seconds. Calls that pass neither argument and no per-turn timestamp behave as before.
