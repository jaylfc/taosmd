### Fixed

- Search no longer loses an agent's own messages behind those of other agents. The word search over the archive took the best matches of all agents first and removed the other agents' rows afterwards. On a busy store little or nothing of the asking agent was left, although matching messages were there.
  - **What changes:** the agent and project filter is now part of the archive query, before the limit. It applies to every strategy of `taosmd.search`, `POST /search`, `GET /search` and `answer_context`. Rows without an agent or project are returned as before.
  - **Who sees what:** unchanged. No row is returned that was not allowed before.
- A word match from the archive now has a real `confidence`. It was always `0.0`, which looked like "nothing found". It is the share of the question's different words that the text contains, from 0 to 1 (common words such as "what" and "the" and single letters do not count), and `score_kind` is `bm25-rank` as documented. The number is worked out from the found text alone, so it says nothing about how often a word occurs in the memory of other agents.

### Added

- Python: `Archive.search_fts` and `Archive.query` take the keywords `agents` (a list of names) and `project`. Without them both work as before. Rows from `search_fts` carry a new key `score`.
  - **Own stores:** a store object of your own that you pass to `retrieve()` keeps working without the new keywords; the filter afterwards is still in place.
  - **Upgrade and rollback:** nothing to do. No stored data changes.
  - **Limits:** the order of word matches still uses word counts over the whole archive. `confidence` of a word match and of a vector match are different measures; compare them only within one `score_kind`.
