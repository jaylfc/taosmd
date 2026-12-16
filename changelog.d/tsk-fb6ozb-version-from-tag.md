### Fixed

- /health and /version no longer report a stale version when run from a git checkout of a release tag. The version is now derived from the v0.5.0 anchor tag by the same rule the release script uses, and falls back to the previous behaviour when git, the tag or a full history is not available.
