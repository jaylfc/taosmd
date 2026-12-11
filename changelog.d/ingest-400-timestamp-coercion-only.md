### Fixed

- The fixed `POST /ingest` bad-timestamp 400 body ("invalid timestamp: <type>", raw value omitted) applies to timestamp coercion failures only -- a `bool` timestamp or an uncoercible string -- not to every malformed ingest body.
