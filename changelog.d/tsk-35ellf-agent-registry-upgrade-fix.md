### Fixed

- AgentRegistry() no longer crashes when the default agents.json contains valid JSON that is not an object (e.g. `[]`, `"x"`, `3`); a warning is logged and the upgrade is skipped.
- Registry upgrade copy now uses the atomic tmp+replace write path; a crash mid-write no longer leaves a truncated served registry.
