taOStask audit: QMD embeddings route through a configurable embed route:

- New config key `embed_route.url` (getter `get_embed_route`, setter
  `set_embed_route` in taosmd/config.py) supplies the QMD remote embed
  server URL. Resolution order: TAOSMD_EMBED_ROUTE_URL environment variable,
  then `embed_route.url` in ~/.taosmd/config.json, defaulting to
  http://localhost:7832 unchanged when the key is unset.
- `set_embed_route(clear=True)` reverts `embed_route.url` to the default, but
  `TAOSMD_EMBED_ROUTE_URL` still wins over a cleared config key.
- VectorMemory in embed_mode="qmd" posts to the configured route so taOS
  can route QMD embeddings through its gateway. Nothing changes when the
  key is unset.
