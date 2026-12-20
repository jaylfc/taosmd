### Changed

- `embed_device` (config key) and `TAOSMD_EMBED_DEVICE` (environment variable) accept any GPU index, not just 0 to 7.

  WHY: machines with more than eight GPUs could not select the later ones; `cuda:8` was rejected, or ignored with a warning when set through the environment.

  HOW to use it: `TAOSMD_EMBED_DEVICE=cuda:8`, or `taosmd.config.set_embed_device("cuda:8")`. `auto` and `cpu` work as before. Anything else, such as `cuda:x` or `cuda:-1`, is still refused by the setter and still falls back to `auto` with one warning when read. taOSmd does not check that the GPU exists.

- The error raised when a GPU lease is required but no lease URL is set now names the config location that was read, so it is clear which data directory needs `gpu.lease_url`.

### Fixed

- Catalogue model detection no longer hides errors. When looking up the model served by an OpenAI-compatible server fails, the error type and message are logged at debug level by `taosmd.catalog_pipeline`. The result is unchanged: detection still falls back as before.

### Upgrade notes

Nothing to do. Before rolling back to an older version, set `embed_device` to `cuda:7` or lower: older versions treat a higher index as invalid and use `auto`.
