### Fixed

- `taosmd migrate --check` and `--status` now report a vector store that still
  needs its float32 conversion as PENDING (exit 1), using the same detection
  as `taosmd migrate --probe`: JSON rows left behind, or a marker that
  contradicts the rows. The conversion is not a schema step, so plain
  `taosmd migrate` neither runs nor stamps it and the store stays pending
  until `taosmd migrate --convert-vectors` finishes. The check opens the
  store read-only and changes nothing.
