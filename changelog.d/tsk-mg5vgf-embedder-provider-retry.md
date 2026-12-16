### Fixed
- ONNX embedder load failure now emits a single warning that names the configured provider (with the setup.sh remediation guidance and the store-tied-embedders sentence) before retrying with CPUExecutionProvider, instead of two warnings that named neither provider.
- A Git-LFS pointer or other structural `RuntimeError` is re-raised before any CPU retry (retrying cannot fix it), rather than being swallowed into the provider-fallback path.
- The load-time probe check is robust for numpy output (`probe_vec is None or getattr(probe_vec, "size", len(probe_vec)) == 0`) instead of `if not probe_vec`.
