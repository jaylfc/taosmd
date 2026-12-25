- `answer_context` can include a session-summaries block when `controls.answer_summaries` is on (default off). The block is placed after the date header and before session turns, uses at most a quarter of the token budget, and never cuts a summary mid-way. Summaries are selected by CrystalStore word search for the same agent scope; project-scoped and collection-only requests do not include summaries. Summaries made by the nightly run carry no agent yet and are therefore not shown. (`tsk-uslfbh`)

Switch on: set `controls.answer_summaries` to `true` in config (`taosmd config` / controls API) or persist it via `taosmd.config.set_control("answer_summaries", True, data_dir=...)`.
Switch off: set `controls.answer_summaries` to `false` (default). When off, `answer_context` does not read `crystals.db` and its result is unchanged (no `summaries_included` key).

Limits: summaries are model-written and may be wrong or stale (turns count more). No summaries for `project` or `collections_only` requests. If summary loading fails, answer context is returned without summaries and a warning is logged.
