### Fixed

- `taosmd migrate --check` and `--status` report a vector store that still needs its float32 conversion as PENDING (exit 1), using the same detection as `taosmd migrate --probe`: JSON rows left behind, or a marker that contradicts the rows. The conversion is not a schema step, so plain `taosmd migrate` neither runs nor stamps it and the store stays pending until `taosmd migrate --convert-vectors` finishes. The check opens the store read-only and changes nothing.

- One malformed embedding row no longer hides or breaks a vector store. Search (numpy and pure-Python paths) skips a row whose embedding is not valid JSON or base64 float32, is empty, has a non-numeric or non-finite element, or has a length different from the store's own dimension (the most common row length, not the embedder or token dimension). Each skipped row is warned about once per process and listed in `VectorMemory.skipped_rows`; the row itself is never deleted or rewritten. A clean store of any dimension stays fully searchable.

- The guarded converter (`taosmd migrate --convert-vectors`) leaves bad rows byte-identical, lists them by id and reason, and converts the rest. A store where more than 1% of rows are bad refuses to convert (exit 2, nothing touched) as a sign of the wrong dimension. Post-checks verify every converted value, the untouched columns, and a recall probe before commit; any failure rolls back to the verified backup.

- Opening a vector store through the library never converts or stamps the store format; legacy JSON stores are served as-is so older releases can still read them.
