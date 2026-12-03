### Fixed

- One malformed embedding row no longer hides or breaks a vector store. Search (numpy and pure-Python paths) skips a row whose embedding is not valid JSON or base64 float32, is empty, has a non-numeric or non-finite element, or has a length different from the store's own dimension (the most common row length, not the embedder or token dimension). Each skipped row is warned about once per process and listed in `VectorMemory.skipped_rows`; the row itself is never deleted or rewritten. A clean store of any dimension stays fully searchable.
