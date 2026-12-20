- Fixed: `StoreModeMismatch` raised by `taosmd/vector_memory.py` no longer
  leaks the full store path into the exception message that MCP and HTTP
  clients can see. Both raise sites in `_check_store_mode` now name only the
  file (for example `vector-memory.db`) in the message, while the full path is
  logged with `logger.error` just before the raise.
- Fixed: `benchmarks/longmemeval_rescore.py` resuming onto an existing `--out`
  file whose `rejudge` block is not a dict, or whose entry or `provenance` is
  not a dict, now stops through `_die` with an ERROR line naming the file and
  telling the caller to pass another `--out`, instead of an AttributeError
  traceback.

Card: tsk-jt7c6h
