### Fixed
- Clarified the ``ingest`` docstring so an expired duplicate (still present on
  disk) reports its real vector id while a superseded duplicate reports
  ``"vector_id": None`` (key present, value ``None``), and noted that when
  several duplicates exist only the first one found is reported. Reflowed the
  run after ``turns).`` and restored the continuation alignment in the
  ``taosmd/http_server.py`` ``/ingest`` docs row.
