### Added

- `answer_context` can offer summaries of earlier sessions to the reader, with
  the new control `answer_summaries` (off by default until it is measured). An
  answer that stands only in a summary could not be found this way before.
  When it is on, a block `Summaries of earlier sessions` stands after the
  current date and before the sessions, one line per summary with the date of
  its session (`date unknown` when it has none). The block takes at most a
  quarter of the budget, a summary is never cut, and the total never exceeds
  the budget. The result lists what was used in `summaries_included`.
  - Switch on: `POST /controls` with `{"answer_summaries": true}`, or
    `taosmd.config.set_control("answer_summaries", True)`. Switch off: the same
    with `false`. Both work from the next question on.
  - Off: `crystals.db` is not read and the result is the same as before, key
    for key.
  - Limits: summaries are written by a model and can be wrong or old. None are
    shown for a request with `project` or `collections_only`. Summaries made by
    the nightly run carry no agent yet and are therefore not shown. When the
    summaries cannot be read, the answer comes without them and a warning is
    logged.

### Fixed

- The nightly run gave a session event without a time the present time. The
  time is now left out, so a summary never gets a made-up session date.
