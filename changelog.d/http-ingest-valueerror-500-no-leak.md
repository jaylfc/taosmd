### Fixed

- HTTP server: restore `_dispatch`'s global `ValueError` -> 400 mapping so
  `POST /answer-context`, `POST /collections`, `GET/POST /search` and the
  rest of the service layer return 400 for validation failures instead of
  500. Narrow `POST /ingest` to the timestamp: an uncoercible
  ``timestamp`` is still a 400, but any other `ValueError` raised inside
  `service.ingest` now surfaces as a 500 without leaking its internal
  message.
