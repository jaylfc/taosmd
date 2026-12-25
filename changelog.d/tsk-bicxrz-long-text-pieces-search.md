### Added

- Vector search can now score a long message by its later pieces, not only by its first 512 characters. The new store-level control `vector_memory.long_text_pieces` (off by default) stores one embedding per piece of a long message at ingest, and `search` takes, for each message, the highest score of its row and its pieces so every fusion mode uses it.

  WHY: a long message whose only match is far past the start was invisible to semantic search because the whole-text vector is dominated by the rest of the message. Word search already sees the whole text; this brings the same coverage to vector search.

  WHAT: with the control on, each message longer than 512 characters is split into pieces (the same `later_pieces` splits used at ingest) and each piece is embedded and stored in the `vector_pieces` side table. `search` reads all pieces of the active rows in a single query, scores them exactly like rows, and returns each message once with its whole text. When a piece wins, the hit also carries `matched_span: [start, end]`; otherwise the key is absent. Pieces of superseded, scoped-out or forgotten messages are never scored or returned. A piece that cannot be read or has the wrong length is skipped and noted like a bad row, and the message still counts with its other vectors.

  HOW TO SWITCH IT ON: set `vector_memory.long_text_pieces` to `true` in `config.json` (or `POST /controls` with `{"values": {"long_text_pieces": true}}`), then run `taosmd reindex` so existing long messages get their pieces. The control is store-level: it changes how memories are indexed, so it takes effect only after a re-index, not as a live toggle.

  GOING BACK: set it back to `false` and reindex. With it off no query touches `vector_pieces`, results are the same as before, and old messages (rows without pieces) are searched by their own vector with no warning.

  LIMITS: the table may be missing or empty on a store built with the control off; `taosmd reindex` brings the pieces back. Pieces are removed when a row's embedding is rewritten (including `store_convert`) or when the row is deleted or superseded.

### Upgrade and rollback

- Default off: nothing changes for existing stores until you opt in and reindex.
- Old messages, rows that came in through sync_merge, and every row after store_convert have no pieces and are searched by their row vector as before.
