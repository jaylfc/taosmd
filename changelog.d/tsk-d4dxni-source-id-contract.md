### Fixed

- `source_id` on KG-adapted hits now carries the row id (or `subject|predicate|object` fallback); the entity identifier is exposed as `metadata.entity` (subject for outgoing, object for incoming), so API callers no longer mistake the per-entity source_id for the fact identity.
