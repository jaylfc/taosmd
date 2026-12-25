### Added

- `GET /a2a/channels` now includes `member_last_ts`, a per-member map of the newest message timestamp in each channel. This lets clients show which members were active recently without reading every message.

### Upgrade

Nothing to do. Clients must accept that an older server leaves the field out.

### Rollback

The field is gone. No stored data changes.
