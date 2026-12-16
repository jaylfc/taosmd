### Fixed

- Hardened `answer_context` boundaries and ingest metadata: `/answer-context` and MCP now reject invalid `limit`/`budget_tokens` and cap them at named maxima, session metadata control characters are sanitised without losing turns, dropped shadow session blocks no longer hide standalone hits, and `grow` is honored over HTTP and remote clients.
