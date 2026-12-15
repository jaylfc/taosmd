### Fixed

- Vector store read paths (numpy and fallback) skip a row whose embedding
  cannot be parsed, holds a non-numeric or non-finite element, is empty, or has
  a length different from the store dimension, warning once per row id per
  process instead of raising or hiding the store. The store dimension is derived
  from the store itself (the most common embedding length among its rows, or a
  dimension recorded in store_meta if present), never from _token_dim or the
  configured embedder.
- `taosmd migrate --check` and `--status` report an unconverted or partly
  converted vector store as PENDING by inspecting the rows AND the mode marker:
  an f32 marker with any JSON-text row is PENDING, a JSON marker with any f32
  row is PENDING. Plain `taosmd migrate` does not convert anything and leaves
  the status PENDING; only `taosmd migrate --convert-vectors` (after its
  post-checks pass) records completion. Opening a store through the library does
  not convert or stamp the f32 marker.
