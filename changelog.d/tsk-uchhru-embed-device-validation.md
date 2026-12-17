### Fixed

- An invalid embedder device setting now falls back to `auto` with a warning instead of reaching the model loader. `taosmd.config.get_embed_device()` checks `TAOSMD_EMBED_DEVICE` and the `embed_device` key in `config.json` against the same list that `set_embed_device()` already enforced: `auto`, `cpu`, and `cuda:0` to `cuda:7`. Anything else logs one warning naming the bad value and is treated as `auto`.

  Why: values written through `set_embed_device()` were checked, but an environment variable or a hand-edited config was passed straight to sentence-transformers. A typo then failed only when the model loaded, with an error that did not point at the setting. The device setting is used by sentence-transformers vector embedding and by the cross-encoder reranker.

  Upgrade note: a bare `cuda` is not on the list, so `TAOSMD_EMBED_DEVICE=cuda` now logs a warning and runs as `auto`, which lets torch pick the device and normally still selects the GPU when one is available. Use `cuda:0` (or another index) to pin a card. `cpu` and `cuda:N` behave as before.

  Internal: the test that guards against a duplicate `except` block in `taosmd/reflect.py` now walks the syntax tree instead of scanning source text, so formatting changes cannot fool it.
