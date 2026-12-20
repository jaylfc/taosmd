### Changed

- Knowledge-graph hits from `taosmd.retrieval.retrieve()` now identify the fact in `source_id` and carry the matched entity in `metadata.entity`.

  Following the one-hit-per-fact fix in this release, a KG hit's `source_id` is the triple's row id, or `subject|predicate|object` when a row has no id. It used to be the id of the entity the query matched. That entity is now in `metadata.entity`: the subject id for an outgoing fact, the object id for an incoming fact, and `null` when the row does not say which way it points (it is never guessed).

  Why: with `source_id` holding the entity, every fact about one entity looked like the same item, which is the bug that collapsed them into one hit. Callers also had no reliable way to tell the fact apart from the entity.

  Breaking change: code that read a KG hit's `source_id` as an entity id, to group hits by entity or look the entity up, must read `metadata.entity` instead. Treat `source_id` as an opaque fact identifier. Vector and archive hits are unchanged. This is not the ingest `source_id` used to make retried turns idempotent; that contract did not change.
