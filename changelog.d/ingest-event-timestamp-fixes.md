### Fixed

- `ingest` with a non-str/dict/iterable transcript (e.g. `ingest(42,
  agent="a")`) now raises the intended `TypeError`
  ("transcript must be str, dict, or iterable, got ...") before any store is
  created, instead of falling through to a confusing error after the archive
  and vector stores already exist. `_coerce_event_ts` rejects non-finite
  timestamps (+inf, -inf, NaN) so no Infinity token is written to the JSONL
  archive, and HTTP `POST /ingest` maps uncoercible timestamps to 400 instead
  of 500.
