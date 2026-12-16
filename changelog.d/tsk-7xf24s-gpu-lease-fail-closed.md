### Fixed
- GPU lease: `GpuLeaseClient._post` now fails closed on empty, non-JSON or non-object 200 responses and on missing or non-true `ok`, so a bad lease reply never permits GPU use.
- Vector memory: `SentenceTransformer` is called without a `device=` keyword for `embed_device="auto"` without `require_lease` (master's call), fixing the pylate sentence-transformers fallback path.
- Vector memory: with `require_lease` on and a lease held, `embed_device="auto"` no longer reaches `SentenceTransformer` as `device="auto"`, which is not a torch device.
- Removed the unused QMD base-url helpers and the commented `taosctl gpu lease run` hook from the benchmark scripts (card items 4 and 5 are separate cards).
