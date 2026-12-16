### Changed
- `taosmd agent rm --wipe` now moves the agent directory to ``archived-agents/`` before removing the registry entry, so a failed move leaves the agent registered and retryable
- `taosmd agent rm --drop-data` now logs each deleted path and truly deletes without archiving
- `taosmd agent rm` name validation runs before any filesystem call: ``/tmp/victim``, ``../x`` and empty name are all refused
- `browsing_history` schema changed: ``url`` is no longer the sole ``PRIMARY KEY``; ``(url, viewed_at)`` composite key allows repeated visits after pruning without error
- `taosmd/hooks/parser.py``: `_cap_field` now strips whitespace before the byte-length check; archive records store full text while the indexed copy is capped at 8 KiB with a ``truncated`` flag
- `taosmd/agents.py``: `_archived_agent_dir` defined once; typo ``archived-ames`` removed
