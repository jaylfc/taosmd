### Fixed

- KG retrieval now emits one hit per fact instead of one per anchor entity: _adapt_kg keys results on the row id (falling back to subject|predicate|object) so _rrf_merge no longer collapses every fact about an entity into a single summed score.
