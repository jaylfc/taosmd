### Fixed

- Search with the claims gate (on by default) no longer gets slow when an agent has many claims.

  WHY: for every hit, search read and decoded every claim in the store. With 500,000 claims and 10 hits that took about 16 seconds.

  WHAT: search now asks once for all hits, and only for the claims that belong to them. The same lookup takes about a quarter of a second with 500,000 claims. Which hits are shown, their `claim_status` and their order do not change. `taosmd reconcile`, `taosmd reindex` and opening a store with unfinished claims also ask only for the turns they work on.

  HOW: nothing to do. For Python callers, `ClaimStore.statuses_for_spans(ids)` returns the worst status per archive id, and `ClaimStore.claimed_span_ids(ids)` takes an optional list of ids.

  UPGRADE AND ROLLBACK: the stored files do not change, so both directions work.

  KNOWN LIMITATION: the lookup still reads the claims table once per search, so its time grows with the number of claims.
