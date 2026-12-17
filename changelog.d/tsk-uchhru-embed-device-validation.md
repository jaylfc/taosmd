Embed device validation (tsk-uchhru):

- `get_embed_device` applies the same whitelist as `set_embed_device` (`auto`, `cpu`, `cuda`, `cuda:0` to `cuda:7`) to `TAOSMD_EMBED_DEVICE` and to the config value. An invalid value logs one warning naming it and falls back to `auto`.
- The reflect duplicate-except test walks the AST instead of scanning text.
