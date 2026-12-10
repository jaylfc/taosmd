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

# Archive holds pruned rows. url is NOT unique: the same URL can be visited,
# pruned, visited again, and pruned again. Each prune moves the row as its own
# archived record (keyed by rowid) so repeats remain readable via list_archived.
SCHEMA_ARCHIVE = """
CREATE TABLE IF NOT EXISTS browsing_history_archive (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    preview TEXT NOT NULL DEFAULT '',
    extra_json TEXT NOT NULL DEFAULT '{}',
    viewed_at REAL NOT NULL,
    archived_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_archive_url ON browsing_history_archive(url);
CREATE INDEX IF NOT EXISTS idx_history_archive_viewed ON browsing_history_archive(viewed_at DESC);
"""

DEFAULT_RETENTION_DAYS = 30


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

    async def list_archived(
        self,
        source_type: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """List archived (pruned) entries, newest viewed first.

        Repeats of the same URL are separate rows (each prune archives one row),
        so a URL pruned multiple times appears multiple times.
        """
        if source_type:
            rows = self._conn.execute(
                """SELECT url, source_type, title, author, preview, extra_json, viewed_at, archived_at
                   FROM browsing_history_archive
                   WHERE source_type = ?
                   ORDER BY viewed_at DESC, id DESC
                   LIMIT ?""",
                (source_type, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """SELECT url, source_type, title, author, preview, extra_json, viewed_at, archived_at
                   FROM browsing_history_archive
                   ORDER BY viewed_at DESC, id DESC
                   LIMIT ?""",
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
        """Archive entries older than retention_days.

        Default retention is keep-forever: when retention_days is None (or not
        provided), no rows are moved or deleted. Pruning runs only when an
        explicit retention value is passed.

        Runs in one write transaction (BEGIN IMMEDIATE before selecting rows).
        Each selected row is moved exactly once into the single archive table.
        Returns count of moved rows.
        """
        if retention_days is None:
            return 0
        cutoff = time.time() - (retention_days * 86400)
        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            rows = self._conn.execute(
                """SELECT url, source_type, title, author, preview, extra_json, viewed_at
                   FROM browsing_history WHERE viewed_at < ?""",
                (cutoff,),
            ).fetchall()
            moved = 0
            for row in rows:
                self._conn.execute(
                    """INSERT INTO browsing_history_archive
                       (url, source_type, title, author, preview, extra_json, viewed_at, archived_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        row["url"],
                        row["source_type"],
                        row["title"],
                        row["author"],
                        row["preview"],
                        row["extra_json"],
                        row["viewed_at"],
                        now,
                    ),
                )
                self._conn.execute(
                    "DELETE FROM browsing_history WHERE url = ? AND viewed_at = ?",
                    (row["url"], row["viewed_at"]),
                )
                moved += 1
            self._conn.commit()
            return moved
        except Exception:
            self._conn.rollback()
            raise
