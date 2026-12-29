### Fixed

- A hidden memory no longer comes back in a search. `taosmd supersede` and the other ways to hide a memory marked its vector only. The word search over the archive still found the same text and returned it. The same happened to a memory whose `forget_after` had passed.
  - **What changes:** `taosmd.search`, `POST /search`, `GET /search`, `answer_context` and `retrieve()` leave hidden and expired memories out of the archive results too, before `limit` counts.
  - **What stays:** the archive keeps every word. `Archive.search_fts`, `taosmd supersede --list-hidden` and the archive views still show it, and `--restore` brings the memory back in every search.
  - **How to use it:** nothing to set. Memories hidden earlier are covered at once.
  - **Upgrade and rollback:** no stored data changes. An older version shows such memories again.
  - **Limits:** a memory hidden by an early version that did not record its archived turn can still be found by its words. A search without vector memory among its sources does not know what is hidden.
