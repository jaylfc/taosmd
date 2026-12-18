### Documentation

- README settings table: `embed_device` now covers the local sentence-transformers embedder (MiniLM / arctic-embed-s, and ColBERT routed through local mode) and the cross-encoder reranker's ONNX execution provider, matching `taosmd/config.py::get_embed_device` and its callers in `taosmd/vector_memory.py` and `taosmd/cross_encoder.py` (config.py:1097).
- README `/ingest` row: `session_id`, `turn_index` and `session_date` now carry type annotations (`str`, `int`, `str`) like the other fields.
- README `/controls` row: GET returns `{"settings", "schema"}`, POST returns `{"settings", "errors"}`, matching `taosmd/http_server.py` (_handle_controls_get / _handle_controls_post).
- README BEAM numbers: state 40.0% at 1M (80/200) as the hardened re-run (E-017) with 37.5% (75/200) as the original (F-014), citing both (research-report.md F-014 / E-017, docs/benchmarks.md BEAM table).
- README: removed the unsourced numbers 0.3ms per embed/query, 72% fact-extraction recall and 17s/turn -- none appears with a results file in docs/research-report.md or docs/benchmarks.md.
