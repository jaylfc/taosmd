### Fixed

- `_S` pattern in `memory_extractor.py` now starts with `(?<![\w\-])`, anchoring matches to word boundaries. This prevents O(N*M) backtracking on long texts without spaces (Chinese characters, hashes, base64, URLs), reducing extraction time from seconds to milliseconds per 3000-character chunk.
- Facts content is unchanged by the anchor adjustment.
