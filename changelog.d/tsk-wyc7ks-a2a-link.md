### Added

- The store side of the coming agent link: `taosmd/a2a_link.py` works on the `a2a_delivery` rows that #1006 creates. It provides `claim`, `check`, `heartbeat`, `due`, `hand_over`, `report` and `unfinished`, plus the `a2a_link`, `a2a_link_replaced` and `a2a_retry` tables and the `LinkRefused` refusal. A link hands out due messages, counts lost hand-overs as retries, defers messages the agent cannot read, and reports states (`waiting`, `handed`, `in_session`, `handled`, `failed`).

  WHY: nothing hands out the per-agent delivery rows yet; this module builds the table-only part so a later PR can add the HTTP routes, the token check and the read rule on top of it.

  WHAT changed: nothing user-visible yet. The new module is not imported by `__init__.py` and nothing calls it.

### How to use

Nothing to install or enable. No route reads or writes these tables yet.

### Upgrade and rollback

Nothing to convert. The three new tables are only described in the module so far: no installation creates them until the routes arrive. There is no breaking change, and nothing to roll back since nothing uses the new module yet.
