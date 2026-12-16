"""Lightweight browsing history for platform apps (Reddit, X, etc.).

NOT a KnowledgeItem: no ingest, no embedding, no monitoring.
Just a breadcrumb trail of recently viewed content for quick recovery.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from . import _db

SCHEMA = """
CREATE TABLE IF NOT EXISTS browsing_history (
    url TEXT NOT NULL,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    preview TEXT NOT NULL DEFAULT '',
    extra_json TEXT NOT NULL DEFAULT '{}',
    viewed_at REAL NOT NULL,
    PRIMARY KEY (url, viewed_at)
);
CREATE TABLE IF NOT EXISTS browsing_history_archive (
    url TEXT NOT NULL,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    preview TEXT NOT NULL DEFAULT '',
    extra_json TEXT NOT NULL DEFAULT '{}',
    viewed_at REAL NOT NULL,
    PRIMARY KEY (url, viewed_at)
);
CREATE INDEX IF NOT EXISTS idx_history_source ON browsing_history(source_type);
CREATE INDEX IF NOT EXISTS idx_history_viewed ON browsing_history(viewed_at DESC);
CREATE INDEX IF NOT EXISTS idx_archive_source ON browsing_history_archive(source_type);
CREATE INDEX IF NOT EXISTS idx_archive_viewed ON browsing_history_archive(viewed_at DESC);
"""

DEFAULT_RETENTION_DAYS: int | None = None


class BrowsingHistoryStore:
    def __init__(self, db_path: str | Path = "data/browsing-history.db"):
        self._db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None

    async def init(self) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = _db.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        _db.run_schema(self._conn, SCHEMA)
        self._conn.commit()

    async def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    async def record(
        self,
        url: str,
        source_type: str,
        title: str = "",
        author: str = "",
        preview: str = "",
        extra_json: str = "{}",
    ) -> None:
        """Upsert a viewed item. Updates viewed_at if already exists."""
        now = time.time()
        self._conn.execute(
            """INSERT INTO browsing_history (url, source_type, title, author, preview, extra_json, viewed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(url, viewed_at) DO NOTHING""",
            (url, source_type, title, author, preview[:200], extra_json, now),
        )
        self._conn.commit()

    async def list_recent(
        self,
        source_type: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """List recently viewed items, newest first."""
        if source_type:
            rows = self._conn.execute(
                "SELECT * FROM browsing_history WHERE source_type = ? ORDER BY viewed_at DESC LIMIT ?",
                (source_type, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM browsing_history ORDER BY viewed_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    async def clear(self, source_type: str | None = None) -> int:
        """Clear history. Returns count of deleted rows."""
        if source_type:
            cursor = self._conn.execute(
                "DELETE FROM browsing_history WHERE source_type = ?",
                (source_type,),
            )
        else:
            cursor = self._conn.execute("DELETE FROM browsing_history")
        self._conn.commit()
        return cursor.rowcount

    async def prune(self, retention_days: int | None = None) -> int:
        """Remove/archive entries older than *retention_days*.

        When *retention_days* is ``None`` (the default, keep-forever) no rows
are moved.  When an explicit positive integer is given, each row older than
that many days is moved exactly once into the ``browsing_history_archive``
table in a single ``BEGIN IMMEDIATE`` transaction; ``list_archived`` reads
those rows back.

        Returns the count of rows moved to the archive table.
        """
        if retention_days is None:
            # keep-forever: nothing is moved.
            return 0
        cutoff = time.time() - (retention_days * 86400)
        # Single transaction: begin immediate before selecting rows.
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            rows = self._conn.execute(
                "SELECT url, source_type, title, author, preview, extra_json, viewed_at "
                "FROM browsing_history WHERE viewed_at < ?",
                (cutoff,),
            ).fetchall()
            # Move each row exactly once into the archive table.
            for r in rows:
                self._conn.execute(
                    """INSERT INTO browsing_history_archive
                       (url, source_type, title, author, preview, extra_json, viewed_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    r,
                )
                self._conn.execute(
                    "DELETE FROM browsing_history WHERE url = ? AND viewed_at = ?",
                    (r[0], r[6]),
                )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return len(rows)

    async def list_archived(
        self,
        source_type: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """List archived (pruned) items, newest first."""
        if source_type:
            rows = self._conn.execute(
                "SELECT * FROM browsing_history_archive WHERE source_type = ? "
                "ORDER BY viewed_at DESC LIMIT ?",
                (source_type, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM browsing_history_archive ORDER BY viewed_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
