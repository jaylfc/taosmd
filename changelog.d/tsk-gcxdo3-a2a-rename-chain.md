### Fixed
- A2A channel listings, threads, sender census and link-envelope reads now follow a rename chain to its last name, so a channel renamed more than once is listed and read under its final name and keeps its full history.
- What was wrong: after renaming a to b and b to c, the messages of a were listed under b and were missing when you read c, and b was still listed after c was deleted. Now everything is listed and read under c, deleting an old name keeps the history, and deleting c hides all of it, also when you read an old name.
- A read or post restriction on any name of a rename cycle (left by older versions) now holds for the whole cycle. Before, only the restrictions on some of its names counted.
- A read under a middle name (b) gives only the messages stored under b. Before it also gave those of a, which now follow the last name.
- The answer to a sender uses the same rule: for a channel renamed more than once, only deleting its last name counts as deleted.
- Not changed: `GET /a2a/threads/<name>/messages` gives only the messages stored under the name you ask for.

### Upgrade
- Nothing to do. Stored rows and the stored alias map do not change.

### Rollback
- Roll back to the previous version.
