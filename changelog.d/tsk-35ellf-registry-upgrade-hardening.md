### Fixed

- a default agents.json that is valid JSON but not an object no longer crashes AgentRegistry() during the registry upgrade (it is skipped with one warning), the upgraded copy is written atomically, and a trailing slash or symlink spelling of the served data dir no longer repeats the upgrade log lines.
