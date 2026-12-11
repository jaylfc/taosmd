### Fixed

- ``POST /ingest``: an uncoercible event ``timestamp`` is now coerced and
  validated before the ingest call, returning 400 with a short message.
  Other ``ValueError`` failures raised inside ingest return 500 with a
  generic body that does not leak the internal message. No other endpoint
  is changed.
