### Fixed

- Search now finds agent messages by any word in them. Until now only the first 200 characters of a message on the agent bus (its summary) went into the search index, so a question about anything further down found nothing, and a hit showed only those 200 characters.
  - **What changes:** the whole message text is indexed, and a hit's `text` is the message itself (up to 2,000 characters). This holds for `taosmd.search`, `POST /search`, `GET /search` and `answer_context`. `Archive.search_fts` finds the same messages; the fields of its rows are unchanged. No new option and no changed call.
  - **Old messages:** they are added the first time the store is opened with this version. The text comes from the index database, no raw file is read or changed, no row is removed, and ids and stored data stay as they are. It is done in steps of 1,000 rows; if it is stopped, the next open goes on from there. A message whose text cannot be made ready is left as it was, and its id is written to the log. 17,000 messages took about 9 seconds on a desktop computer, once; a small board needs longer, and the server answers only after it.
  - **Who sees what:** unchanged. Secrets are removed from the text before it is indexed, as before.
  - **Going back:** an older version opens the same store and keeps working. Messages it writes are added when this version opens the store again.
  - **Limits:** `taosmd.search` still finds only messages an agent sent itself, not those sent to it.
