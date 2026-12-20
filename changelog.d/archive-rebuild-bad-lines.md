### Fixed

- `archive.rebuild()` no longer fails for good when one raw archive line holds
  a lone surrogate or an integer too big for SQLite: such a line is skipped,
  every other line is indexed, and a single warning names the count. Raw
  JSONL lines are never rewritten.
- `archive.record()` now refuses values the index cannot store (non-string
  agent, app and project) with TypeError before any write. Text with lone
  surrogates is stored and indexed reversibly (escaped in the derived index,
  verbatim in the raw JSONL) instead of raising UnicodeEncodeError, so a
  record that arrives over HTTP with such text no longer poisons every later
  rebuild.
