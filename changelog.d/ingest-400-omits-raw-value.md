### Fixed

- `POST /ingest` no longer echoes the raw client value in a bad-timestamp 400 body; the message is fixed ("invalid timestamp") and names the type only.
