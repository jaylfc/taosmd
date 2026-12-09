"""Lightweight browsing history for platform apps (Reddit, X, etc.).

NOT a KnowledgeItem: no ingest, no embedding, no monitoring.
Just a breadcrumb trail of recently viewed content for quick recovery.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from . import _db

SCHEMA = """CREATE TABLE IF NOT EXISTS browsing_history (
    url TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    preview TEXT NOT NULL DEFAULT '',
    extra_json TEXT NOT NULL DEFAULT '{}',
    viewed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_source ON browsing_history(source_type);
CREATE INDEX IF NOT EXISTS idx_history_viewed ON browsing_history(viewed_at DESC);

"""

SCHEMA_ARCHIVE = """CREATE TABLE IF NOT EXISTS browsing_history_archive (
    url TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    preview TEXT NOT NULL DEFAULT '',
    extra_json TEXT NOT NULL DEFAULT '{}',
    viewed_at REAL NOT NULL,
    moved_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_archive_source ON browsing_history_archive(source_type);
CREATE INDEX IF NOT EXISTS idx_archive_moved ON browsing_history_archive(moved_at DESC);

"""

DEFAULT_RETENTION_DAYS = 365 * 10  # 10 years: effectively keep-forever


class BrowsingHistoryStore:
    def __init__(self, db_path: str | Path = "data/browsing-history.db"):
        self._db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None

    async def init(self) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = _db.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        _db.run_schema(self._conn, SCHEMA)
        _db.run_schema(self._conn, SCHEMA_ARCHIVE)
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
               ON CONFLICT(url) DO UPDATE SET
                 title = excluded.title,
                 author = excluded.author,
                 preview = excluded.preview,
                 extra_json = excluded.extra_json,
                 viewed_at = excluded.viewed_at""",
            (url, source_type, title, author, preview[:200] if isinstance(preview, str) else "",
             extra_json, now),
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
        """Move entries older than retention_days to the archive table.

        If retention_days is None (default, keep-forever), no rows are moved.
        Returns count of rows moved to archive.

        Runs in one write transaction (BEGIN IMMEDIATE before selecting rows).
        Each row is moved exactly once.
        """
        if retention_days is None:
            # Default: keep-forever, no rows moved
            return 0

        cutoff = time.time() - (retention_days * 86400)
        moved = 0
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            rows = self._conn.execute(
                "SELECT url, source_type, title, author, preview, extra_json, viewed_at "
                "FROM browsing_history WHERE viewed_at < ?",
                (cutoff,),
            ).fetchall()
            for row in rows:
                self._conn.execute(
                    """INSERT INTO browsing_history_archive (url, source_type, title, author, preview, extra_json, viewed_at, moved_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (row[0], row[1], row[2], row[3], row[4][:200] if isinstance(row[4], str) else "",
                     row[5], row[6], time.time()),
                )
                self._conn.execute(
                    "DELETE FROM browsing_history WHERE url = ?",
                    (row[0],),
                )
                moved += 1
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return moved

    async def list_archived(self, source_type: str | None = None) -> list[dict]:
        """List archived browsing history entries."""
        if source_type:
            rows = self._conn.execute(
                "SELECT * FROM browsing_history_archive WHERE source_type = ? ORDER BY moved_at DESC",
                (source_type,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM browsing_history_archive ORDER BY moved_at DESC",
            ).fetchall()
        return [dict(r) for r in rows]
