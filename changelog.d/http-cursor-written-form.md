### Fixed

- Cursor parsing over HTTP keeps the written form. `_parse_cursor` now returns an int when the cursor text is a whole number written as digits (optional leading sign), and a float otherwise. Previously it went through `float()` and turned any whole, small number into an int, so a timestamp written with a decimal point (`after=1700000000.0`) was used as a message id and gave a wrong or empty page, and an id string of `1e15` or more (e.g. `after=9007199254740993`) became a float and lost precision. The Python API always kept the written form, so this aligns HTTP with it.

  Why: a cursor's meaning depends on how it was written. Digits mean a message id; anything else, including a whole number with a decimal point or exponent, means a timestamp.

  How for API callers: `before`/`after` query params and any client that writes cursors should keep the form they want. A plain integer cursor still parses to an int message id, so existing integer paging is unchanged. A timestamp cursor that was written as a whole number with a decimal point (`1700000000.0`) is now a timestamp as intended; if you were relying on that value being treated as an id, send it as a plain integer.

  Breaking change: a whole-number cursor written with a decimal point, such as `1700000000.0`, is now a timestamp over HTTP, as it already was in the Python API. It is no longer converted to an int message id.

  Non-ASCII cursors (e.g. superscripts, Arabic-Indic digits) are rejected with HTTP 400 (`cursor must be a number`); cursors must be written in ASCII.

  Cursor parsing also rejects with HTTP 400: non-ASCII text (including NBSP around a number), integers longer than 4300 digits, and float timestamps below 1e9 (a timestamp cursor is epoch seconds >= 1e9; a whole number is a message id).

  The 4300-digit cap is enforced by taOSmd itself on every supported Python version, including Python 3.10 (which has no int_max_str_digits limit) and any process that disables the limit with sys.set_int_max_str_digits(0).

  Upgrade/rollback: rebuild and restart the HTTP server; no schema or config change. Rollback is reverting this commit, which restores the old conversion.
