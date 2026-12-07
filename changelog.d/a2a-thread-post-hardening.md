### Fixed

- a2a thread post hardening: posts to a thread with membership rows now require an active member.
- Creating a thread that already has messages or members now returns 409 "thread already exists" (a caller holding the admin token can still convert an existing thread).
- Renaming a thread that has members, or renaming onto one, now returns 409 "members-only threads cannot be renamed"; a name that older versions aliased to a members-only thread now shares that thread's member set for reads and posts.
