### Added

- ingest (API, HTTP ``POST /ingest`` and MCP ``memory_ingest``) now accepts an event ``timestamp`` and ``role``: the timestamp is coerced to epoch-seconds UTC (ISO-8601 strings must carry an offset; naive strings raise ValueError) and stored on each turn next to the archive's own ingestion time, and role defaults a turn's role when the turn carries none.
