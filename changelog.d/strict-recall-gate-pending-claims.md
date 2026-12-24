### Fixed

- The strict recall gate now correctly handles pending claims: a turn whose claims write failed and is marked `claims_pending:<id>` in vector-memory.db is evaluated by `claims_from_text`; if a fact is found in its text, the hit receives `claim_status=unverified` and is excluded from strict search results. A pending turn without any fact in its text remains as-is and stays in strict search.

  WHY: previously, pending turns without a claim in the claims table were always kept in strict search as "raw text", even when their text contained extractable facts. The new behavior checks for facts via `claims_from_text` and gates accordingly.

  HOW: `_attach_and_gate_claims` in `taosmd/api.py` reads the pending span ids from vector-memory.db once per search (strict mode only), then for each pending hit checks `claims_from_text(text, span)`. If facts are found, `claim_status` is set to `unverified`; otherwise the hit is left unchanged.

  WHAT: strict search no longer includes pending turns that have extractable facts in their text; pending turns without such facts are retained. The default `prefer_verified` mode is unaffected.
