### Fixed

- A2A delivery rows back-filled from before the first name list count only people who wrote before each message for `one_to_one`.

  WHY: `add_old_rows` ran after `_fill_people` had put every writer who ever used a thread into `a2a_thread_people`, so `_decide` saw people who joined later. A message between two got no row when a third joined afterwards, and someone who joined later got a row for a message written before.

  WHAT: `_decide` takes an optional `people` set. `add_old_rows` passes it the writers of the message's thread so far, keyed by the present name of the thread so a renamed channel is one thread. It makes one pass over every bus message up to `a2a_delivery_rows_from`, deciding each message after `start_after` with that set, then adds the sender to the set - also for imported messages and messages at or below `start_after`. No extra query per message. `fill_gap` is unchanged.

  Example: ben, then cat, then ann write without a name in "talk". After the list, `add_old_rows(conn, BEN, 0, threads)` gives cat's message one row, for ben with reason `one_to_one`. If cat wrote before ben ever appeared, ben gets no row.

### Upgrade

- nothing to do

### Rollback

- nothing to do
