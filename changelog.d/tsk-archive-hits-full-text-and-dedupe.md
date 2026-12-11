### Fixed

- Archive hit text now prefers `data_json` content over `summary`, so full turn content is surface when available; `data_json` may be a string or already-parsed dict, and a None summary never raises.
- Archive hits that duplicate a vector hit's ``archive_span_id`` (compared as strings, e.g. ``123 == '123'``) are dropped during deduplication; KG hits citing the same span are NOT dropped.
- Score-less archive rows keep ``source_score`` ``None`` (confidence stays null); the API reports a scoreless hit as confidence ``0.0`` with ``score_kind`` ``'none'``, removing the previous automatic ``1/(1+rank)`` score fabrication.
