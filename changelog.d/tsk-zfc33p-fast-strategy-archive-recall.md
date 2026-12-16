### Fixed

- lite-pi / fast retrieval now always runs a cheap archive full-text pass when the archive is in sources but is not already the primary or secondary intent source, so turns that were archived but never embedded are no longer invisible on CPU-only hosts. The pass is scoped through `_filter_project_scope`, RRF-merged into the results and deduplicated exactly like the existing always-query-vector block; no reranker and no LLM is involved.
