### Fixed
- Clarified in the ``ingest`` docs that a duplicate reports ``vector_id`` only
  when the existing vector row is visible -- a superseded turn's retry carries
  ``vector_id: None``. Removed a stray closing parenthesis from the ``/ingest``
  docs row in ``taosmd/http_server.py``.
