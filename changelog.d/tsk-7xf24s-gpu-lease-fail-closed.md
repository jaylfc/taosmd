### Fixed
- GPU lease: `GpuLeaseClient._post` now fails closed on empty, non-JSON or non-object 200 responses and on missing or non-true `ok`, so a bad lease reply never permits GPU use.
- Vector memory: `SentenceTransformer` is called without a `device=` keyword for `embed_device="auto"` without `require_lease` (master's call), fixing the pylate sentence-transformers fallback path.
- Restored the `STOP4` stop delimiter in `benchmarks/promptx_chain.sh` (used by the G4_combo arm); removed the unused QMD base-url helpers and the commented `taosctl gpu lease run` hook (card items 4 and 5 are separate cards).
