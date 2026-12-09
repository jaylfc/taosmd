zero-loss-data-preservation.md
================================

User-visible changes in the taOSmd zero-loss spine (2026-12-09):

--8<--truncate

(a) Hook-captured transcript text is now stored whole in the append-only
    archive. The 8 KB cap is applied only to the copy used for vector
    indexing; the archived record retains the full original text. A
    ``truncated`` flag is set on the indexed copy when capping occurs.

(b) Default browsing‑history retention is keep‑forever. ``prune()`` works
    only when called with an explicit ``retention_days`` value. It moves
    older rows once into a single ``browsing_history_archive`` table that
    ``list_archived`` reads, with no duplicate archive tables.

(c) ``agent rm --wipe`` moves the agent directory to
    ``<data_dir>/archived-agents/<name>-<UTC‑timestamp>/`` before removing
    the registry entry. A failed move leaves the agent registered and the
    same command can retry. ``agent rm --drop-data`` deletes index files.
    An unregistered name on either flag raises and deletes nothing.

(d) Agent names such as ``/tmp/victim`` are rejected at the API level so
    they can never reach the filesystem. The ``--wipe`` and ``--drop-data``
    flags use ``re.fullmatch`` with ``re.escape(name)`` so that wiping
    ``foo`` never touches ``foo-bar-<timestamp>``.
