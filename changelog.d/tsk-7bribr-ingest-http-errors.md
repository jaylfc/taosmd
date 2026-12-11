### Fixed

- `POST /ingest`: a bad-typed or uncoercible ``timestamp`` (a bool, a list, an object, an unparseable string, a naive ISO string, or a negative epoch) is now coerced in the HTTP handler before calling the service and rejected with 400. A ``ValueError`` raised inside :func:`taosmd.service.ingest` now returns 500 with a generic message instead of leaking the internal error text or collapsing to a 400.
