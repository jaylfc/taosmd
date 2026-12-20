### Fixed

- Knowledge-graph retrieval returns one hit per fact instead of one per entity.

  `_adapt_kg` in `taosmd/retrieval.py` used to key every KG hit on its anchor entity, so all the facts about one person or project shared a key and the reciprocal-rank merge (`_rrf_merge`) folded them into a single hit with their scores added together. That merged hit could outrank the correct vector hit while hiding every fact but one. Each KG hit is now keyed on the triple's row id, falling back to `subject|predicate|object` when a row has no id, so each fact is ranked on its own. The same triple matched twice (for example by two words of the query) still merges into one hit. Per-hit ranks and scores are not otherwise changed.

  Expect more, and more specific, KG hits from `retrieve()` and `search()` when several facts about one entity match. The new `source_id` format and the `metadata.entity` field are described in the KG source_id entry in this release.
