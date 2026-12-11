### Fixed
- The ONNX embedder loader now treats a `modules.json` that lists any
  non-object entry (e.g. `["Transformer", "Pooling", "Dense"]`) as "no module
  information": exactly one debug log line, then the model loads in onnx mode
  with no fallback, instead of silently skipping every entry. A dict- or
  `null`-shaped `modules.json` already behaved this way; the three shapes are
  now pinned with caplog tests.
