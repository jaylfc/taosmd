### Added
- archive: secrets in raw archive lines are now sealed instead of stripped. Each record with a secret gets its own data key, the spans are AES-256-GCM encrypted into the line (a `seal` header, `enc_paths` and `enc_spans`, `secret_schema: 2`; the format version, algorithm id, line key, seq, agent, app, project, event type, timestamp and a digest of the redacted text are all authenticated, and reveal is all or nothing), and the data key is wrapped to a local hybrid X25519 + ML-KEM-768 key (HPKE X-Wing) kept under `keys/`. Every readable view still shows the redacted form, and `ArchiveStore.reveal()` returns the original text.
- archive: sealing has its own state (`ready`, `spooled`, `unavailable`) that never fails archive init. Where the hybrid wrap cannot run, data keys are spooled under a local key and re-wrapped when it can; only if nothing can seal is the secret redacted, and the line says so. `/health` gains a `sealing` field with that state only.

### Changed
- dependency: `cryptography` is now `>=48` (core, the `registry` extra and the dev group). musl armv7 has no wheel and is unsupported.
- archive: the raw line now seals or redacts secrets in every string leaf of the record, not only `content`, `text`, `msg`, `query`, `body` and `summary`.
