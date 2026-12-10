### Added
- `taosmd.ingest` and `POST /ingest` accept an optional per-turn `source_id` (non-empty string, max 512 chars) that makes a retried turn idempotent on (shelf, project, source_id): a duplicate turn stores nothing new -- no archive row, no vector row -- and reports `duplicate` with the existing row's archive and vector ids, the same contract as `ingest_batch`. A per-(data_dir, shelf) asyncio lock guards the check-then-write so concurrent retries store exactly one row; without `source_id` behaviour is unchanged.

### Fixed
- A retried turn whose only stored row is in the archive (empty turn, or a degraded vector store where `add()` returned -1) is now detected as a duplicate via the archive row's `source_id` instead of being archived a second time; it reports `duplicate` with the existing archive id.
- `POST /ingest` with an invalid `source_id` (empty, not a string, or over 512 characters) now returns `400` with the validation message and writes nothing, instead of `500` from an unhandled `ValueError`.
