"""Exact-name search over the source files of a collection.

Message and document search splits and stems words, so ``SHOT_LIMIT`` and
``SHOT_LIMITS_OLD`` look the same to it. Code is looked up by exact names, so it
gets its own index: ``code-index.db`` in the data dir. No embedder, no claims, no
knowledge graph and no archive rows are involved.

- A file is split between lines (:func:`split_code`); the pieces joined together
  are the file again, so line numbers are right.
- Every piece is stored under its full names (``list_hidden``) and under the
  words in them (``list``, ``hidden``), so a name and a question both find it.
- Each collection has its own word table: what one collection holds never
  changes the order or the score of a hit in another one.
- Zero-loss: a changed or deleted file keeps its old pieces, marked with
  ``valid_to`` and no longer searched.
- One run is one transaction: a search during a run sees the state before it.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from collections.abc import Iterable
from contextlib import closing
from itertools import islice
from pathlib import Path

from . import _db
from .secret_filter import find_secret_spans

DB_FILE = "code-index.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS code_pieces (
    id INTEGER PRIMARY KEY,
    collection_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    piece_index INTEGER NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    symbols TEXT NOT NULL,
    language TEXT NOT NULL,
    text TEXT NOT NULL,
    indexed_at REAL NOT NULL,
    valid_to REAL
);
CREATE INDEX IF NOT EXISTS code_pieces_file
    ON code_pieces(collection_id, file_path, valid_to);
"""

#: Extension -> language. Only files named here are read as code, never "any text".
# upgrade-path: json is left out because it is mostly data; scripts without an
# extension are left out because their name does not say what they are.
LANGUAGES = {
    "py": "python", "pyi": "python", "sh": "shell", "bash": "shell", "zsh": "shell",
    "ps1": "powershell", "js": "javascript", "mjs": "javascript", "cjs": "javascript",
    "jsx": "javascript", "ts": "typescript", "tsx": "typescript", "vue": "vue",
    "svelte": "svelte", "css": "css", "scss": "css", "html": "html", "go": "go",
    "rs": "rust", "c": "c", "h": "c", "cc": "cpp", "cpp": "cpp", "hpp": "cpp",
    "java": "java", "kt": "kotlin", "swift": "swift", "rb": "ruby", "php": "php",
    "lua": "lua", "sql": "sql", "toml": "toml", "yml": "yaml", "yaml": "yaml",
}
_FILE_NAMES = {"dockerfile": "docker", "makefile": "make"}

#: Pieces end before this many characters where a line allows it.
PIECE_CHARS = 2000
#: A line longer than this means a generated or packed file: it is not indexed.
MAX_LINE_CHARS = 5000

# upgrade-path: tree-sitter, if the eval ever shows that piece borders cost recall.
_DEFINITION = re.compile(
    r"""^(?P<indent>[ \t]*)
    (?:(?:export|default|public|private|protected|static|abstract|final|async|pub(?:\([a-z]+\))?|
        unsafe|inline|override|declare|local)\s+)*
    (?:(?:def|class|function|func|fn|interface|type|enum|struct|trait|impl|module|namespace|
          const|let|var|filter)\s+(?:\([^)]*\)\s*)?(?P<name>[A-Za-z_$][\w$-]*)
      |(?P<constant>[A-Z][A-Z0-9_]{2,})\s*(?::[^=\n]+)?=(?!=)
      |(?P<shell>[A-Za-z_][\w-]*)\s*\(\)\s*\{)""",
    re.VERBOSE,
)
#: Lines as editors count them: only a line feed ends one, a form feed does not.
_LINE = re.compile(r"[^\n]*\n|[^\n]+")
#: Stands for ``.``, ``-``, ``/`` and ``::`` inside an indexed name. The index takes it for
#: a letter, so ``pkg.load`` is one word and another one than ``pkg_load``.
_SIGN = "\u01c0"
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_RUN = re.compile(r"[\w$]+(?:(?:[.\-/]|::)[\w$]+)*")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+|[^\W\d_a-zA-Z]+")
#: Of a longer query only the first words count, each as a name and as its parts.
MAX_QUERY_WORDS = 64
_STOP = frozenset(
    "a an and are as at be by can code do does file for from get gets has have how i in into is it "
    "its made make makes of on or that the their then there these they this to up what when where "
    "which who why with without you your".split()
)


def language_of(path: str) -> str | None:
    """The language of a source file by its name, None when it is not code."""
    name = path.rsplit("/", 1)[-1].lower()
    if name in _FILE_NAMES:
        return _FILE_NAMES[name]
    if "." not in name or name.endswith((".min.js", ".min.css")):
        return None
    return LANGUAGES.get(name.rsplit(".", 1)[-1])


def redact_code(text: str) -> str:
    """``text`` with secrets replaced; the number of lines stays the same."""
    out, at = [], 0
    for span in find_secret_spans(text):
        out += [text[at:span.start], span.replacement, "\n" * text.count("\n", span.start, span.end)]
        at = span.end
    return "".join(out) + text[at:]


def split_code(text: str, max_chars: int = PIECE_CHARS) -> list[dict]:
    """Split source text between lines, best before a definition.

    Returns ``{"text", "line_start", "line_end", "symbols"}`` per piece; the texts
    joined together are ``text``. Only a single line longer than ``max_chars``
    makes a piece longer than that.
    """
    lines = _LINE.findall(text)
    pieces: list[dict] = []
    start = 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and (end == start or size + len(lines[end]) <= max_chars):
            size += len(lines[end])
            end += 1
        if end < len(lines):
            end = _best_cut(lines, start, end)
        body = lines[start:end]
        symbols = []
        for line in body:
            m = _DEFINITION.match(line)
            name = m and (m["name"] or m["constant"] or m["shell"])
            if name and name not in symbols:
                symbols.append(name)
        pieces.append({
            "text": "".join(body), "line_start": start + 1, "line_end": end, "symbols": symbols,
        })
        start = end
    return pieces


def _best_cut(lines: list[str], start: int, end: int) -> int:
    """The line to cut before: the least indented definition in the second half,
    else the last blank line there, else ``end``."""
    half = start + max(1, (end - start) // 2)
    best, best_indent = None, None
    for i in range(half, end + 1):
        m = _DEFINITION.match(lines[i])
        if m and (best_indent is None or len(m["indent"]) <= best_indent):
            best, best_indent = i, len(m["indent"])
    if best is not None:
        # Decorators and comments above a definition belong to it.
        while best - 1 > half and lines[best - 1].lstrip().startswith(("@", "#", "//")):
            best -= 1
        return best
    for i in range(end, half, -1):
        if not lines[i - 1].strip():
            return i
    return end


def _is_name(run: str) -> bool:
    """True for a word that only code has: ``a_b``, ``aB``, ``AB1``, ``a.b``, ``a-b``."""
    return bool(re.search(r"[_.$/:-]|[a-z][A-Z]|^[A-Z][A-Z0-9]+$", run))


def _exact(run: str) -> str:
    """One index word for a full name. The closing ``_`` keeps the stemmer off."""
    return re.sub(r"[^\w]+", _SIGN, run).lower() + "_"


def _parts(run: str) -> list[str]:
    return [p.lower() for w in _WORD.findall(run) for p in _PART.findall(w)]


def _index_words(text: str) -> tuple[str, str]:
    """``(names, words)`` columns for a text."""
    names, words = [], []
    for run in _RUN.findall(text):
        words += _parts(run)
        names.append(_exact(run))
        if re.search(r"[.\-/:]", run):  # os.path.join is also found as join
            names += [_exact(w) for w in re.split(r"[.\-/:]+", run) if w]
    return " ".join(names), " ".join(words)


def _match_query(query: str) -> tuple[str | None, list[str]]:
    """The FTS5 expression for a query, and the exact names in it."""
    names, exact, words = [], [], []
    for run in islice(_RUN.findall(query), MAX_QUERY_WORDS):
        if _is_name(run):
            names.append(_exact(run))
        if run.lower() not in _STOP:
            exact.append(_exact(run))
        words += [p for p in _parts(run) if p not in _STOP]
    terms = [f'{{symbols names}} : "{t}"' for t in dict.fromkeys(exact)]
    terms += [f'{{path symbols words}} : "{t}"' for t in dict.fromkeys(words)]
    return (" OR ".join(terms) or None), list(dict.fromkeys(names))


def is_code_name_query(query: str, symbols: Iterable[str]) -> bool:
    """True when the query asks for a name in code, not only for a word like ``GPU``:
    it is written as only code is (``a_b``, ``--a``, ``a::b``, ``a()``), or each name in
    it is one of ``symbols``, the names defined in the piece that was found."""
    if re.search(r"\w_\w|(?:^|\s)--\w|\w::\w|\w\(\)", query):
        return True
    names = _match_query(query)[1]
    return bool(names) and set(names) <= {_exact(s) for s in symbols}


def word_share(query: str, text: str) -> float:
    """The part of the query's words that ``text`` holds, 0 to 1, for any kind of text."""
    def words(value: str) -> set[str]:
        return {re.sub(r"(ing|ed|es|s|e)$", "", p) if len(p) > 4 else p for p in _parts(value)}

    asked = words(" ".join(p for p in _parts(query) if p not in _STOP))
    return len(asked & words(text)) / len(asked) if asked else 0.0


def _table(collection_id: str) -> str:
    return "code_fts_" + re.sub(r"[^A-Za-z0-9]", "_", collection_id)


def _connect(data_dir) -> sqlite3.Connection:
    conn = _db.connect(Path(data_dir) / DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def file_hashes(data_dir, collection_id: str) -> dict[str, str]:
    """The files of a collection that can be found now, with the hash they were stored with.

    This is what an index run compares the folder with, so a run always ends with the
    folder's state, whatever happened to an earlier one. Blocking.
    """
    if not (Path(data_dir) / DB_FILE).is_file():
        return {}
    with closing(_connect(data_dir)) as conn:
        _db.run_schema(conn, _SCHEMA)
        return dict(conn.execute(
            "SELECT DISTINCT file_path, file_hash FROM code_pieces "
            "WHERE collection_id = ? AND valid_to IS NULL", (collection_id,)
        ).fetchall())


def replace_files(
    data_dir, collection_id: str, files: Iterable[tuple[str, str, list[dict]]], gone: Iterable[str] = ()
) -> dict:
    """Store new files, and hide what they replace and the files in ``gone``.

    ``files`` holds ``(file_path, file_hash, pieces)``. Blocking: call it off the
    event loop. All or nothing.
    """
    table, now = _table(collection_id), time.time()
    counts = {"added": 0, "superseded": 0}
    with closing(_connect(data_dir)) as conn:
        _db.run_schema(conn, _SCHEMA)
        conn.commit()
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING fts5("
                "path, symbols, names, words, tokenize=\"porter unicode61 tokenchars '_'\")"
            )

            def hide(path: str) -> None:
                ids = conn.execute(
                    "SELECT id FROM code_pieces WHERE collection_id = ? AND file_path = ? "
                    "AND valid_to IS NULL", (collection_id, path),
                ).fetchall()
                for row in ids:
                    conn.execute("UPDATE code_pieces SET valid_to = ? WHERE id = ?", (now, row["id"]))
                    conn.execute(f"DELETE FROM {table} WHERE rowid = ?", (row["id"],))
                counts["superseded"] += len(ids)

            for path in gone:
                hide(path)
            for path, file_hash, pieces in files:
                hide(path)
                path_words = " ".join(_parts(path)) + " " + _exact(path.rsplit("/", 1)[-1])
                for i, piece in enumerate(pieces):
                    cur = conn.execute(
                        "INSERT INTO code_pieces (collection_id, file_path, file_hash, piece_index, "
                        "line_start, line_end, symbols, language, text, indexed_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (collection_id, path, file_hash, i, piece["line_start"], piece["line_end"],
                         " ".join(piece["symbols"]), language_of(path) or "", piece["text"], now),
                    )
                    names, words = _index_words(piece["text"])
                    symbols = " ".join(_exact(s) + " " + " ".join(_parts(s)) for s in piece["symbols"])
                    conn.execute(
                        f"INSERT INTO {table} (rowid, path, symbols, names, words) VALUES (?, ?, ?, ?, ?)",
                        (cur.lastrowid, path_words, symbols, names, words),
                    )
                    counts["added"] += 1
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    return counts


def _add_share(conn: sqlite3.Connection, match: str, hits: list[dict]) -> None:
    """Set ``share`` on each hit: the part of the query's words it holds."""
    terms = [t for t in match.split(" OR ") if t.startswith("{path")] or match.split(" OR ")
    for hit in hits:
        table = _table(hit["collection_id"])
        sql = f"SELECT COUNT(*) FROM {table} WHERE {table} MATCH ? AND rowid = ?"
        have = sum(conn.execute(sql, (t, hit["id"])).fetchone()[0] for t in terms)
        hit["share"] = have / len(terms)


#: Weight of the columns path, symbols, names, words: the file that is named after a
#: thing or defines it comes before one that uses it.
WEIGHTS = (2.0, 2.0, 1.0, 1.0)
#: At most this many pieces of one file in an answer.
PER_FILE = 2
#: A test mentions what it tests more often than the code itself does.
TEST_FACTOR = 0.7


def search(data_dir, collection_ids: Iterable[str], query: str, limit: int = 5) -> list[dict]:
    """The best current pieces of the given collections, best first.

    The caller has checked that the collections may be read. Blocking.
    """
    match, names = _match_query(query)
    if match is None or limit <= 0 or not (Path(data_dir) / DB_FILE).is_file():
        return []
    weights = ", ".join(map(str, WEIGHTS))
    wants_tests = bool(re.search(r"\btests?\b", query, re.IGNORECASE))
    found: list[dict] = []
    with closing(_connect(data_dir)) as conn:
        conn.execute("BEGIN")  # one state for all reads below, also when a run ends meanwhile
        for cid in dict.fromkeys(collection_ids):
            table = _table(cid)
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (table,)).fetchone():
                continue
            count = max(50, limit * 10)
            while True:
                rows = conn.execute(
                    f"SELECT p.*, -f.score AS score FROM (SELECT rowid, bm25({table}, {weights}) AS score "
                    f"FROM {table} WHERE {table} MATCH ? ORDER BY score LIMIT ?) f "
                    "JOIN code_pieces p ON p.id = f.rowid WHERE p.collection_id = ? AND p.valid_to IS NULL",
                    (match, count, cid),
                ).fetchall()
                # Enough after the limit per file, or nothing more to fetch.
                usable = Counter(row["file_path"] for row in rows)
                if len(rows) < count or sum(min(n, PER_FILE) for n in usable.values()) >= limit:
                    break
                count *= 4
            for row in rows:
                hit = dict(row)
                if not wants_tests and re.search(r"(^|/)tests?/|(^|/)test_|[._]test\.", hit["file_path"]):
                    hit["score"] *= TEST_FACTOR
                found.append(hit)
        found.sort(key=lambda h: (-h["score"], h["file_path"], h["piece_index"]))
        out, per_file = [], Counter()
        for hit in found:
            key = (hit["collection_id"], hit["file_path"])
            per_file[key] += 1
            if per_file[key] <= PER_FILE:
                out.append(hit)
            if len(out) == limit:
                break
        _add_share(conn, match, out)
    for hit in out:
        have = set(_index_words(hit["text"])[0].split()) if names else set()
        hit["exact"] = bool(names) and all(n in have for n in names)
    return out
