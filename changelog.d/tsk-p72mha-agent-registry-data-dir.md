### Fixed

- Recut #745 carrying #731 and #725 onto master: agent registry data_dir pass-through keeps librarian task gates (crystallise, reflect) reading the agent registry from the served data_dir instead of the default $HOME/.taosmd, so a served install's agent stays visible and its librarian tasks stay enabled.
