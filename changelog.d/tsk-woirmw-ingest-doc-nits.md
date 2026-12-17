### Documentation

- The `ingest` docs now say that a duplicate result reports `vector_id` only when the existing vector row is still visible: a retry of a turn that has since been superseded reports `vector_id: None`. Without that, a client retrying an ingest could read the `None` as a failed vector write. A stray closing parenthesis was also removed from the `/ingest` row of the endpoint table in `taosmd/http_server.py`. Documentation only: behaviour did not change.
