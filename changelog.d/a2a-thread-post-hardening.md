### Fixed

- a2a thread post hardening: posts to a thread with membership rows now require an active member.
- Creating a thread that already has messages or members now returns 409 "thread already exists" (a caller holding the admin token can still convert an existing thread).
- Renaming a members-only thread now moves its members to the new name, so linked names share one member set; renaming back no longer leaves an alias cycle.
