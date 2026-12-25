### Added

- `GET /a2a/channels` now includes `member_last_ts`, a per-member map of the newest message timestamp in each channel. This lets clients show which members were active recently without reading every message. For a members-only thread the field is shown to its active members only, everyone else gets the channel without it.

### Upgrade

Nothing to do. Clients must accept a channel without the field: an older server never sends it, and a members-only thread leaves it out for callers who may not read it.

### Rollback

The field is gone. No stored data changes.
