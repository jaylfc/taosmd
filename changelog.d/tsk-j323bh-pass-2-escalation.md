### Added

- ``answer_context`` new ``pass_=1``/``pass_=2``/``prior=None``/``question_date=None`` parameters for escalation on "I don't know"
- ``searched`` field in result dict: list of dicts per source tried (vector, archive FTS), with ``candidate_count``, ``date_window``, ``sessions_considered``, ``included``, ``dropped``
- ``not_found_message(result)`` helper building one-line "I could not find this. Searched: ...'' message from ``searched``
- Pass 2 (``pass_=2``) escalation: 4× candidate limit, archive full-text search with content-word query, time-expression parsing relative to ``question_date``, prioritization: sessions not in ``prior`` first, coverage before depth, whole sessions when they fit, pass-1 sessions only if budget remains, never cut an item
- ``AGENTS.md``: three-line pattern showing ``if is_abstention`` → call pass 2 with ``prior`` → if still abstaining, reply with ``not_found_message``
- Date expression parsing for ``"last month"``, ``"last week"``, ``"last year"``, ``"in the last X days"``, ``"this month"``, ``"this week"``, ``"next month"``, ``"next week"``
