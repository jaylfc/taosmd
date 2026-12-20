### Breaking

- Python callers: `archive.record()` now raises `TypeError` when `event_type` is not a string, or when `agent_name`, `app_id` or `project` is neither a string nor `None`.

  WHY: numbers used to be accepted and stored as text, and a list, an object or a very large integer wrote a raw line that the index then could not store. That one line made every later rebuild fail.

  UPGRADE: pass these four as strings, for example `str(user_id)`. The error comes before anything is written, so code that catches and only logs errors from `record()` would lose that memory: check such callers. HTTP clients are not affected, `/ingest` already asks for strings.

### Fixed

- Archive: one bad raw line no longer stops `rebuild()`.

  WHAT: a line whose values the index cannot store (a list or an object as agent, type, summary or time, an integer beyond 64 bits, data nested about 1,000 levels deep) is skipped. Every other line is indexed, and one warning gives the number of skipped lines. A line that is merely odd (a number as the agent or summary, a `seq` too big to use) is indexed. Raw lines are never changed.

  If a skipped record exists only in an archive folder outside this one, the rebuild still refuses, as before.

- Archive: text with a lone surrogate (half of a broken emoji, for example) in the summary, agent, app, project or event type is now saved and searchable instead of raising `UnicodeEncodeError`. The index holds it escaped, as `\ud800`; the raw line keeps the original.

- Archive: a record whose agent, app or project was saved as a number by an older version keeps its id in a rebuild.

### Known limitations

- A skipped record cannot be searched. It stays in the raw archive file.
