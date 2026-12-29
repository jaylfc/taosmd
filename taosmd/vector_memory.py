"""Lightweight vector memory store using QMD embeddings (taOSmd).

Stores text passages with their embeddings for semantic search.
Uses QMD's /embed endpoint for on-device NPU-accelerated embedding.
Vectors stored in SQLite for persistence; no external vector DB needed.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import sqlite3
import threading
import time
import uuid
import weakref
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np

from . import _db, migrations
from .api import _is_lfs_pointer
from .gpu_lease import resolve_device
from .config import get_gpu_lease_url, _config_path
from .text_pieces import later_pieces

logger = logging.getLogger(__name__)

#: (db path, row id) pairs already warned about in this process.
_WARNED_ROWS: set = set()

#: model_dirs already logged as "no module information" this process, so the
#: debug line fires exactly once per dir even though init consults modules.json
#: more than once (the Dense guard and the declared-output-dim probe).
_NO_MODULE_INFO_WARNED: set = set()


# Default token embedding dimension (all-MiniLM-L6-v2 backbone). Kept as a
# module-level constant for backward-compat imports in existing tests.
# Inside VectorMemory, prefer self._token_dim which may differ for pylate models.
_EMBED_DIM = 384

# How often a store that changes while it is being marked is checked again.
_MODE_CHECKS = 20

# Native vector lengths of the embedders we ship by name. Any other embedder is
# judged by the length of the rows already stored.
_NATIVE_DIMS = {
    "minilm-onnx": 384,
    "arctic-embed-s": 384,
    "all-MiniLM-L6-v2": 384,
}

# A stored vector's length in SQL, so checking a whole store decodes nothing:
# components for a JSON row, bytes for a base64 one.
_LENGTH_SQL = (
    "CASE WHEN substr(embedding, 1, 1) = '[' "
    "THEN CASE WHEN json_valid(embedding) THEN json_array_length(embedding) END "
    "ELSE length(embedding) / 4 * 3 "
    "- (length(embedding) - length(rtrim(embedding, '='))) END"
)
_AGENT_SQL = (
    "CASE WHEN json_valid(metadata_json) "
    "THEN json_extract(metadata_json, '$.agent') END"
)

#: Metadata key of a row written hidden because its words were: ``{"row": id of
#: the row hidden first (None on another machine), "at": time of that hide}``.
_COPIED_HIDE = "hidden_with"


def _collection_file(meta: dict) -> tuple:
    """The collection and file path a row was indexed from."""
    user = meta.get("metadata")
    user = user if isinstance(user, dict) else {}
    return user.get("collection_id"), user.get("file_path")


def _time(value) -> float | None:
    """``value`` when it is a usable time. An archive or a row of another machine
    can hold anything."""
    number = isinstance(value, (int, float)) and abs(value) < 1e18  # NaN is not
    return value if number else None


#: Stores open in this process, for :func:`process_vector_state`.
_OPEN_STORES: weakref.WeakSet = weakref.WeakSet()
_OPEN_STORES_LOCK = threading.Lock()
_VECTOR_STATES = (
    "on", "unknown", "hidden_unclear", "reindex_needed", "rebuild_unfinished", "off",
)


def process_vector_state() -> str:
    """Worst vector state of any store open in this process, or ``unknown``.

    One of ``on``, ``unknown`` (a remote embedder that was not asked yet),
    ``hidden_unclear`` (turns were left out because they cannot be told from a
    hidden memory), ``reindex_needed`` (some rows are from another embedder),
    ``rebuild_unfinished`` (a reindex was interrupted) and ``off`` (vectors are
    disabled, or the last one could not be made or was refused). The word
    only, because it feeds the unauthenticated ``GET /health``.
    """
    with _OPEN_STORES_LOCK:
        states = [store.vector_state for store in _OPEN_STORES]
    return max(states, key=_VECTOR_STATES.index, default="unknown")


SCHEMA = """
CREATE TABLE IF NOT EXISTS vector_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    embedding TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    valid_to REAL
);
CREATE INDEX IF NOT EXISTS idx_vm_created ON vector_memory(created_at DESC);
CREATE TABLE IF NOT EXISTS supersede_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    row_id INTEGER NOT NULL,
    at REAL NOT NULL,
    reason TEXT NOT NULL,
    ref TEXT NOT NULL DEFAULT '',
    caller TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_supersede_audit_row ON supersede_audit(row_id);
CREATE TABLE IF NOT EXISTS store_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_PIECES_SCHEMA = """
CREATE TABLE IF NOT EXISTS vector_pieces (
    row_id INTEGER NOT NULL,
    start_at INTEGER NOT NULL,
    end_at INTEGER NOT NULL,
    embedding TEXT NOT NULL,
    PRIMARY KEY (row_id, start_at)
);
CREATE TRIGGER IF NOT EXISTS vector_pieces_delete
AFTER DELETE ON vector_memory
BEGIN
    DELETE FROM vector_pieces WHERE row_id = OLD.id;
END;
CREATE TRIGGER IF NOT EXISTS vector_pieces_embedding_update
AFTER UPDATE OF embedding ON vector_memory
BEGIN
    DELETE FROM vector_pieces WHERE row_id = OLD.id;
END;
"""


class SupersedeRefused(ValueError):
    """Raised when a bulk supersede is refused by a safety guard.

    Nothing is hidden when this is raised. Pass ``force=True`` to override
    the guard on purpose.
    """


# What a similarity means depends on the model: 0.4 is a good match for MiniLM and
# no match at all for arctic-embed-s. Per model, measured on the 1,531 LoCoMo
# questions with evidence: below the first value nothing answered a question (no
# evidence of a vector top 5 is lost, about 9 of 10 passages from other
# conversations are); the second is the median similarity of real evidence.
SIMILARITY_SCALE: dict[str, tuple[float, float]] = {
    "minilm-onnx": (0.25, 0.51),
    "all-MiniLM-L6-v2": (0.25, 0.51),
    "arctic-embed-s": (0.55, 0.68),
}

# A needle shorter than this is too likely to match unrelated text.
MIN_SUPERSEDE_NEEDLE = 12
# More matches than this is almost certainly not one corrected fact.
DEFAULT_SUPERSEDE_MAX_ROWS = 20
UNKNOWN_HIDE_REASON = "unknown (before audit log)"


class StoreModeMismatch(Exception):
    """Raised when a store is reopened in a different storage format than it
    was built in (dense vs late-interaction vs binary-quant).

    The storage formats are mutually incompatible (a single pooled vector, a
    per-token matrix, and packed sign bits cannot be scored against each
    other), so the fix is never to silently serve wrong-mode results. The
    archive is the zero-loss source, so the resolution is always to re-embed
    the store from the archive in the new mode.
    """


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _bm25_python_rank(query: str, texts: list[str]) -> list[tuple[int, float]]:
    """Dependency-free Okapi BM25; best-first (index, score) over ``texts``.

    Fallback for :meth:`VectorMemory.search_bm25` when bm25s is not
    installed. Matches the bm25s defaults the fusion paths were benchmarked
    with: k1=1.5, b=0.75, Lucene IDF, lowercase + non-word-split tokens.
    Tie-breaking for equal scores uses descending index order to match
    bm25s behaviour (which returns zero-score docs in reverse index order).
    """
    import math
    import re

    k1, b = 1.5, 0.75
    docs = [re.findall(r"\w+", t.lower()) for t in texts]
    n = len(docs)
    avgdl = (sum(len(d) for d in docs) / n) if n else 0.0
    avgdl = avgdl or 1.0
    df: dict[str, int] = {}
    for d in docs:
        for term in set(d):
            df[term] = df.get(term, 0) + 1

    q_terms = re.findall(r"\w+", query.lower())
    scored = []
    for i, d in enumerate(docs):
        tf: dict[str, int] = {}
        for term in d:
            tf[term] = tf.get(term, 0) + 1
        score = 0.0
        for term in q_terms:
            f = tf.get(term)
            if not f:
                continue
            idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * len(d) / avgdl))
        scored.append((i, score))
    # Sort by score descending, then by index descending to match bm25s
    # tie-breaking (which returns zero-score docs in reverse index order).
    scored.sort(key=lambda pair: (-pair[1], -pair[0]))
    return scored


def pack_sign_bits(embedding: list[float]) -> str:
    """Pack an embedding into a base64 string of sign bits (1 bit/dim).

    Each dimension becomes a single bit (1 if >= 0, else 0), so a 768-dim
    float32 vector (3072 bytes) stores as 96 bytes, the 32x footprint of the
    binary-quant path. Decode + score with :func:`hamming_similarity`.
    """
    import numpy as np

    bits = np.packbits(np.asarray(embedding, dtype=np.float32) >= 0.0)
    return base64.b64encode(bits.tobytes()).decode("ascii")


# Query-time prefix for arctic-embed (asymmetric: queries only, no doc prefix).
_ARCTIC_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Query-time prefix for mdbr-leaf-ir (asymmetric: queries only, no doc prefix).
_LEAF_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _onnx_apply_prefix(onnx_path, text: str, task: str) -> str:
    """Apply a model-specific input prefix to ONNX embed text.

    Asymmetric embedders need the right prefix or retrieval silently
    degrades. nomic-embed prefixes both queries and documents with the
    task name; arctic-embed and mdbr-leaf-ir prefix only the query.
    MiniLM and anything else gets no prefix. Detection is by model
    directory name.
    """
    # Env override (E-010 bake-off: let any model set its prefixes explicitly,
    # independent of pooling and of directory-name detection). Active when
    # either var is present; empty string means "no prefix on that side".
    if (
        "TAOSMD_ONNX_QUERY_PREFIX" in os.environ
        or "TAOSMD_ONNX_DOC_PREFIX" in os.environ
    ):
        if task == "search_query":
            return f"{os.environ.get('TAOSMD_ONNX_QUERY_PREFIX', '')}{text}"
        return f"{os.environ.get('TAOSMD_ONNX_DOC_PREFIX', '')}{text}"
    path = str(onnx_path).lower() if onnx_path else ""
    if "nomic" in path:
        return f"{task}: {text}"
    if "arctic" in path and task == "search_query":
        return f"{_ARCTIC_QUERY_PREFIX}{text}"
    if "mdbr-leaf-ir" in path:
        if task == "search_query":
            return f"{_LEAF_QUERY_PREFIX}{text}"
        return text
    return text


def _onnx_pooling_mode(onnx_path) -> str:
    """Pooling mode for an ONNX embedder: "cls" or "mean".

    arctic-embed pools the CLS token (its 1_Pooling config sets
    pooling_mode_cls_token true, mean false); mdbr-leaf-ir mean-pools
    (pooling_mode_mean_tokens true); the MiniLM default and everything
    else mean-pool over the attention mask.
    """
    pm = os.environ.get("TAOSMD_ONNX_POOLING")
    if pm in ("cls", "mean"):
        return pm
    path = str(onnx_path).lower() if onnx_path else ""
    if "arctic" in path:
        return "cls"
    if "mdbr-leaf-ir" in path:
        return "mean"
    return "mean"


# ONNX scalar type -> numpy dtype string, for empty-filling declared graph
# inputs we cannot populate (media inputs an encoder exports but a text
# embedder has no values for). Anything outside this map is left unfed so the
# load-time probe can surface it as a driver mismatch instead of being
# silently dropped.
_ONNX_TYPE_TO_NUMPY = {
    "tensor(float)": "float32",
    "tensor(int64)": "int64",
}


def _onnx_feed(session, inputs: dict) -> dict:
    """Build an ONNX Runtime feed dict from tokenizer outputs.

    Feeds ``input_ids`` and ``attention_mask`` as int64, plus
    ``token_type_ids`` when the graph declares it (some legacy exports
    require it). Any other declared input is empty-filled when it looks like a
    media input an encoder exports but a text embedder has no values for: a
    leading symbolic dimension (a ``str`` or ``None``) with every trailing
    dimension a concrete ``int``, at a supported scalar type. The empty array
    keeps the graph runnable (dim 0 along the batch axis) so models such as
    EmbeddingGemma-2, whose ONNX export declares ``image_features``,
    ``video_features`` and ``audio_features`` alongside the text inputs, do
    not raise on a missing feed key and silently return empty vectors.

    Inputs that cannot be empty-filled -- a symbolic trailing dimension, or an
    unsupported element type -- are intentionally left unfed. The load-time
    probe in :meth:`VectorMemory.init` reports those as a driver mismatch.
    """
    import numpy as np

    feed: dict = {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64),
    }
    declared = session.get_inputs()
    if any(inp.name == "token_type_ids" for inp in declared):
        feed["token_type_ids"] = np.zeros_like(inputs["input_ids"], dtype=np.int64)

    for inp in declared:
        name = inp.name
        if name in feed or name == "token_type_ids":
            continue
        shape = inp.shape
        if not shape:
            continue
        leading = shape[0]
        if not (isinstance(leading, str) or leading is None):
            continue
        rest = shape[1:]
        if not rest or any(isinstance(d, str) or d is None for d in rest):
            continue
        np_dtype = _ONNX_TYPE_TO_NUMPY.get(inp.type)
        if np_dtype is None:
            continue
        feed[name] = np.zeros((0, *rest), dtype=np.dtype(np_dtype))
    return feed


class _OnnxEmbedderConfigError(RuntimeError):
    """An ONNX embedder's files/graph are configured so loading it would serve
    a different embedding than the model documents. Never falls back to a
    different embedder or to pooling; the caller must re-export or re-point."""


def _log_no_module_info(modules_file: Path, msg: str, *args) -> None:
    """Log the "no module information" debug line once per model dir.

    init consults modules.json more than once (the Dense guard and the
    declared-output-dim probe), so dedup keeps it to exactly one debug
    record per dir for any shape other than a list of module objects.
    """
    if modules_file in _NO_MODULE_INFO_WARNED:
        return
    _NO_MODULE_INFO_WARNED.add(modules_file)
    logger.debug("modules.json at %s " + msg, modules_file, *args)


def _onnx_dense_head_config(model_dir: str) -> dict | None:
    """Return the Dense module config if modules.json lists a Dense head.

    sentence-transformers lays each module out under its own directory
    (``<model_dir>/<path>/config.json``). Returns None when modules.json is
    absent, unreadable, or lists no ``sentence_transformers.models.Dense``
    module; returns an empty dict when the Dense module is listed but its
    config file is missing or unreadable.
    """
    modules_file = Path(model_dir) / "modules.json"
    if not modules_file.exists():
        return None
    try:
        modules = json.loads(modules_file.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(modules, list):
        # Any shape other than a list of module objects is "no module
        # information": load exactly as before the Dense guard existed, with
        # one debug log line. Never an error, never a reason to change embed
        # mode (that would fall back to a different embedder).
        _log_no_module_info(
            modules_file,
            "holds %s, not a list of module objects; treating as no module "
            "information",
            type(modules).__name__,
        )
        return None
    dense_path = None
    if any(not isinstance(module, dict) for module in modules):
        # A list containing any non-object entry is "no module information":
        # one debug log line, then load exactly as before the Dense guard.
        _log_no_module_info(
            modules_file,
            "holds a non-object entry, not a list of module objects; treating "
            "as no module information",
        )
        return None
    for module in modules:
        if module.get("type") == "sentence_transformers.models.Dense":
            dense_path = module.get("path")
            break
    if not dense_path:
        return None
    config_file = Path(model_dir) / dense_path / "config.json"
    if not config_file.exists():
        return {}
    try:
        return json.loads(config_file.read_text())
    except (OSError, ValueError):
        return {}


def _onnx_require_sentence_embedding(model_dir: str, session) -> None:
    """Refuse an ONNX export that drops a sentence_transformers Dense head.

    A sentence-transformers model whose modules.json lists a Dense module but
    whose ONNX graph exposes no ``sentence_embedding`` output has had its
    projection head stripped. Mean-pooling the backbone output would silently
    produce a different (lower-dimensional) embedding, so raise here and name
    the fix rather than fall back to pooling.
    """
    dense_cfg = _onnx_dense_head_config(model_dir)
    if dense_cfg is None:
        return
    output_names = [o.name for o in session.get_outputs()]
    if "sentence_embedding" in output_names:
        return
    raise _OnnxEmbedderConfigError(
        f"ONNX embedder at {model_dir} exports a sentence_transformers Dense "
        f"head (modules.json lists sentence_transformers.models.Dense) but "
        f"its graph exposes no 'sentence_embedding' output, so the Dense "
        f"projection was dropped from the export. Mean-pooling the backbone "
        f"output would silently produce a different embedding. Re-export with "
        f"the full pipeline so the graph exposes 'sentence_embedding', e.g. "
        f"`sentence-transformers SentenceTransformer.save()` or "
        f"`optimum-cli export onnx` with the complete model, then point "
        f"onnx_path at that dir."
    )


def _onnx_declared_output_dim(model_dir: str) -> int | None:
    """Output dimension declared by config_sentence_transformers.json or the
    Dense module config, else None. The Dense config out_features takes
    precedence since it is the projection head that sets the embedding size.
    """
    dim = None
    st_cfg = Path(model_dir) / "config_sentence_transformers.json"
    if st_cfg.exists():
        try:
            data = json.loads(st_cfg.read_text())
        except (OSError, ValueError):
            data = {}
        if data.get("output_dim"):
            dim = int(data["output_dim"])
    dense_cfg = _onnx_dense_head_config(model_dir)
    if isinstance(dense_cfg, dict):
        # An unreadable out_features skips only the dimension check, never
        # the Dense guard (_onnx_require_sentence_embedding still applies).
        try:
            out_features = int(dense_cfg["out_features"])
        except (KeyError, TypeError, ValueError):
            out_features = None
        if out_features:
            dim = out_features
    return dim or None


class _RowsFromNow:
    """The rows an agent got since this was made, read a few at a time.

    With ``scanned``, all rows of the agent as the caller read them
    (:meth:`VectorMemory.rows_of`), it means since that read, and
    :meth:`changed` tells whether the read still holds for a text.
    """

    def __init__(self, conn, agent: str, scanned: list[dict] | None = None):
        self._conn, self._agent = conn, agent
        self.scanned = scanned is not None
        self._spans: dict[int, int] = {}
        self._new_texts: set[str] = set()  # of new rows without an archive id
        self._old: dict[str, dict[int, bool]] = {}  # text: {row id: hidden}
        if scanned is None:
            self._last = conn.execute("SELECT MAX(id) FROM vector_memory").fetchone()[0] or 0
            return
        self._last = max((r["id"] for r in scanned), default=0)
        for row in scanned:
            if row["span"] is None:
                self._old.setdefault(row["text"], {})[row["id"]] = row["hidden"]

    def _read_new(self) -> None:
        for row_id, new, text in self._conn.execute(
            "SELECT id, json_extract(metadata_json, '$.archive_span_id'), text "
            f"FROM vector_memory WHERE id > ? AND {_AGENT_SQL} = ? ORDER BY id",
            (self._last, self._agent),
        ):
            self._last = row_id
            if new is not None:
                self._spans[new] = row_id
            elif self.scanned:
                self._new_texts.add(text)

    def row_of(self, span: int | None) -> int | None:
        """The new row of the archived turn ``span``, hidden or not."""
        self._read_new()
        row_id = self._spans.get(span)
        if row_id is not None and not self._conn.execute(
            "SELECT 1 FROM vector_memory WHERE id = ?", (row_id,)
        ).fetchone():
            return None  # deleted since
        return row_id

    def changed(self, text: str) -> bool:
        """Whether a row of ``text`` without an archive id was added, removed,
        hidden or restored since the scan. Which archived turns have no row was
        worked out from those rows. ``text`` is as stored, so redacted."""
        self._read_new()
        if text in self._new_texts:
            return True
        old = self._old.get(text)
        if not old:
            return False
        # By id: there is no index on text.
        return old != {
            row_id: bool(hidden)
            for row_id, hidden in self._conn.execute(
                "SELECT id, valid_to IS NOT NULL FROM vector_memory "
                "WHERE id IN (SELECT value FROM json_each(?))",
                (json.dumps(list(old)),),
            )
        }


#: Audit reason of a row hidden because its entry has a newer version.
NEWER_VERSION = "newer version"


class _HiddenWords:
    """What was hidden for an agent, to decide about a turn that lost its row.

    ``rebuild`` is the reindex itself; other callers leave such a turn alone
    while a rebuild is unfinished. ``known`` is False when it is not known
    whether the turn had a visible row: a hide of one single row by its id then
    says nothing about the turn.

    ``added`` has the ids of the rows :meth:`VectorMemory.add` wrote hidden,
    ``left`` counts the turns it left alone. The rows are read at the first add,
    so one of these can be made for a whole call that may not need it.
    """

    #: How often :meth:`VectorMemory.add` reads the rows without the lock.
    TRIES = 3

    def __init__(self, conn, agent: str, caller: str, rebuild: bool, known: bool):
        self._conn, self._agent = conn, agent
        self.caller, self.rebuild, self._known = caller, rebuild, known
        self.added: set[int] = set()
        self.left = 0
        self._state: tuple | None = None

    def _now(self) -> tuple:
        # Answered from the index on valid_to and the primary key.
        return tuple(self._conn.execute(
            "SELECT COUNT(*), TOTAL(id), MAX(valid_to), "
            "(SELECT MAX(id) FROM supersede_audit) "
            "FROM vector_memory WHERE valid_to IS NOT NULL"
        ).fetchone())

    def outdated(self) -> bool:
        """Whether rows were hidden or restored since the last read."""
        return self._now() != self._state

    def refresh(self) -> None:
        self._state = self._now()  # first: a change after it is then seen
        self._texts: dict[str, list[dict]] = {}
        self._needles: dict[str, list[dict]] = {}
        for row in self._conn.execute(
            "SELECT v.id, v.text, v.metadata_json, v.valid_to, a.at, a.reason, a.ref "
            "FROM vector_memory v LEFT JOIN supersede_audit a ON a.id = "
            "(SELECT MAX(id) FROM supersede_audit WHERE row_id = v.id) "
            f"WHERE v.valid_to IS NOT NULL AND {_AGENT_SQL} = ?",
            (self._agent,),
        ):
            reason = row["reason"]
            if reason == NEWER_VERSION:
                continue  # says nothing about other turns with the same words
            # Hidden again by a call that writes no audit; or by a merge, which
            # can be much later than the hide it applied.
            if reason in ("restored", "sync"):
                reason = None
            self._note(
                row["id"], row["text"], json.loads(row["metadata_json"]), row["valid_to"],
                row["at"], reason, row["ref"],
            )

    def _note(
        self, row_id: int, text: str, meta: dict, valid_to: float,
        at: float | None, reason: str | None, ref: str | None,
    ) -> None:
        """Take in a hidden row; the last three are of its latest audit row."""
        copy = meta.get(_COPIED_HIDE)
        times = [copy.get("at")] if isinstance(copy, dict) else [valid_to, reason and at]
        span, project = meta.get("archive_span_id"), meta.get("project") or None
        hide = {
            "row": row_id,
            "text": text,
            "valid_to": valid_to,
            "marker": meta.get("hidden_by"),
            "file": _collection_file(meta),
            "copy": copy is not None,
            "by_id": reason == "explicit",
            "at": max((t for t in times if _time(t) is not None), default=None),
            "not_project": project if span is None else None,
        }
        # A row without an archive id may be the row of the turn itself. That is
        # told by the count of such rows (api._hidden_turns), not here, but only
        # among the turns of its project.
        if span is not None or project is not None:
            self._texts.setdefault(text, []).append(hide)
        if reason == "substring" and ref:
            self._needles.setdefault(ref, []).append(hide)

    def match(self, words: set[str], meta: dict, archived_at: float | None) -> dict | None:
        """The hide that covers a turn with these ``words``, or None.

        A turn archived after the hide was said again and is not covered. When
        one of the two times is not known it cannot be told, so it is.
        """
        archived_at = _time(archived_at)
        project = meta.get("project") or None
        hides = [h for w in words for h in self._texts.get(w, ())]
        for needle, found in self._needles.items():
            if any(needle in w for w in words):
                hides += [h for h in found if h["text"] not in words]
        file = _collection_file(meta)
        hides = [
            h for h in hides
            if (archived_at is None or h["at"] is None or archived_at <= h["at"])
            and (h["not_project"] is None or h["not_project"] != project)
            and (self._known or not (h["by_id"] or h["copy"]))
            and (
                not str(h["marker"] or "").startswith("collection-reindex:")
                or h["file"] == file
            )
        ]
        # A hide by the person wins over an archived shelf: taking the shelf out
        # of the archive must not show what the person hid.
        return max(
            hides,
            key=lambda h: (not h["marker"], not h["copy"], h["at"] or 0, h["row"]),
            default=None,
        )

    def wrote(self, row_id: int, text: str, meta: dict, valid_to: float) -> None:
        """Take in the row ``add`` just wrote hidden, still under the lock."""
        self._note(row_id, text, meta, valid_to, None, None, None)  # it has its time
        self._state = self._now()


#: ``store_meta`` key, set anew by a merge that rewrote the metadata of rows.
#: Whoever rewrites ``archive_span_id`` or ``forget_after`` of an existing row must
#: set it to a new value in the same transaction: :class:`_RowHides` reads the
#: metadata of a row only once, and would go on with the old values.
METADATA_CHANGED = "metadata_changed"


class _RowHides:
    """Which archived turns are hidden, kept in memory between searches.

    A search needs this each time, and reading the metadata of every row takes
    longer than the search may. So each row's metadata is read once, and after
    a write only the new rows and the list of hidden row ids are read. Row ids
    are never used twice. Rows deleted, or metadata rewritten by a merge, by any
    process, make it read all again.
    """

    def __init__(self) -> None:
        self._forget()
        self._stamp: tuple | None = None

    def _forget(self) -> None:
        self._last = 0
        self._span: dict[int, int | None] = {}
        self._ends: dict[int, float] = {}  # row id -> forget_after
        self._hidden: set[int] = set()
        self._epoch: str | None = None
        self._answer: frozenset[int] | None = None
        self._good_until = 0.0
        self._answered_at = 0.0

    def refresh(self, conn) -> None:
        # data_version: commits of other connections. total_changes: our own writes.
        stamp = (id(conn), conn.execute("PRAGMA data_version").fetchone()[0], conn.total_changes)
        if stamp == self._stamp:
            return
        epoch = conn.execute(
            "SELECT value FROM store_meta WHERE key = ?", (METADATA_CHANGED,)
        ).fetchone()
        epoch = epoch and epoch[0]
        if epoch != self._epoch:
            self._forget()
            self._epoch = epoch
        self._read_new(conn)
        if conn.execute("SELECT COUNT(*) FROM vector_memory").fetchone()[0] != len(self._span):
            self._forget()
            self._epoch = epoch
            self._read_new(conn)
        self._hidden = {
            r[0] for r in conn.execute("SELECT id FROM vector_memory WHERE valid_to IS NOT NULL")
        }
        self._answer = None
        self._stamp = stamp

    def _read_new(self, conn) -> None:
        for row_id, text in conn.execute(
            "SELECT id, metadata_json FROM vector_memory WHERE id > ? ORDER BY id", (self._last,)
        ):
            self._last, span = row_id, None
            try:
                meta = json.loads(text)
            except (ValueError, TypeError):
                meta = None
            if isinstance(meta, dict):
                if type(meta.get("archive_span_id")) is int:
                    span = meta["archive_span_id"]
                end = _forget_after(meta, row_id)
                if end is not None:
                    self._ends[row_id] = end
            self._span[row_id] = span

    def at(self, now: float) -> frozenset[int]:
        if self._answer is None or not self._answered_at <= now <= self._good_until:
            gone = self._hidden | {row for row, end in self._ends.items() if end < now}
            shown = {span for row, span in self._span.items() if row not in gone}
            self._answer = frozenset(
                {self._span[row] for row in gone if row in self._span} - shown - {None}
            )
            self._answered_at = now
            self._good_until = min((e for e in self._ends.values() if e >= now), default=float("inf"))
        return self._answer

    def visible_from(self, archive_ids) -> list[tuple[int, int]]:
        return [
            (row, span) for row, span in self._span.items()
            if span in archive_ids and row not in self._hidden
        ]


class _TurnsWithoutRow:
    """Answers ``archive id in ...``: had this turn no row before the clear?

    ``missing``: the turns read before the clear that had none. ``upto``: the highest
    archive id that was read. A turn above it was archived later, so it had no row
    either, unless it is in ``later``. ``upto`` None: nothing is known above ``missing``.
    """

    def __init__(self, missing=(), upto: int | None = None, later=()) -> None:
        self.missing = frozenset(missing)
        self.upto = upto
        self.later = frozenset(later)

    def __contains__(self, span: object) -> bool:
        if span in self.missing:
            return True
        return (
            self.upto is not None and isinstance(span, int)
            and span > self.upto and span not in self.later
        )


def _forget_after(meta: dict, row_id: int) -> float | None:
    """When the row stops being shown, or None. A value that is no number never hides."""
    fa = meta.get("forget_after")
    if fa is None and isinstance(meta.get("metadata"), dict):
        fa = meta["metadata"].get("forget_after")
    if fa is None:
        return None
    try:
        return float(fa)
    except (TypeError, ValueError):
        logger.debug("ignore non-numeric forget_after=%r on row id=%s", fa, row_id)
        return None


def _expired(meta: dict, now: float, row_id: int) -> bool:
    end = _forget_after(meta, row_id)
    return end is not None and end < now


class VectorMemory:
    """SQLite-backed vector store with pluggable embeddings.

    Supports:
    - QMD NPU embeddings (Qwen3-Embed-0.6B on RK3588)
    - sentence-transformers CPU embeddings (all-MiniLM-L6-v2, same as MemPalace)

    The QMD remote route is resolved once in ``__init__`` (env/config, qmd mode
    only; an explicit qmd_url wins). A later ``set_embed_route`` call does not
    change a live instance.
    """

    def _st_device_kwargs(self) -> dict:
        """Device kwarg for SentenceTransformer, or none to let it choose.

        'auto' is not a torch device string, so it is never passed through:
        auto (without a lease requirement, or with a lease held) means no
        device kwarg. Under require_lease with no lease, resolve_device gives
        'cpu'; an explicit device is passed as is.
        """
        if self._embed_device == "auto" and not self._gpu_require_lease:
            return {}
        device = resolve_device(
            self._embed_device, self._gpu_require_lease, self._lease_client
        )
        return {} if device in (None, "auto") else {"device": device}

    def __init__(
        self,
        db_path: str | Path = "data/vector-memory.db",
        qmd_url: str | None = None,
        embed_mode: str = "qmd",  # "qmd", "local", or "onnx"
        local_model: str = "all-MiniLM-L6-v2",
        onnx_path: str = "",
        binary_quant: bool = False,
        late_interaction: bool = False,
        colbert_model: str = "",
        embed_device: str | None = None,  # "auto", "cpu", "cuda:N", None=read from config
        data_dir: str | Path | None = None,
        gpu_require_lease: bool | None = None,  # None=read from config
        lease_client=None,  # injected GpuLeaseClient; None => real client from config URL
        requested_embed_mode: str | None = None,  # set if the caller already fell back
        degrade_on_mismatch: bool = False,
        long_text_pieces: bool = False,
    ):
        self._db_path = str(db_path)
        self._onnx_path = onnx_path
        self._data_dir = str(data_dir) if data_dir is not None else None
        # When a ColBERT model is specified, route through the local (sentence-
        # transformers) embed path and enable late-interaction MaxSim scoring.
        self._colbert_model = colbert_model
        if colbert_model:
            embed_mode = "local"
            local_model = colbert_model
            late_interaction = True
        self._embed_mode = embed_mode
        # What the caller asked for. init() may fall back to another embedder;
        # comparing the two is how that is noticed.
        self._requested_embed_mode = requested_embed_mode or embed_mode
        # With degrade_on_mismatch, a store whose vectors this instance may not
        # use opens anyway, with vector writes and vector search off, instead
        # of raising: whatever is wrong with the vectors, the caller can go on
        # archiving.
        self._degrade_on_mismatch = degrade_on_mismatch
        self.vectors_disabled = False
        # What a repair still has to do; one part of ``vector_state``.
        self._repair_state = "on"
        # Whether the embedder answered when last asked; None before that.
        self._embedder_answers: bool | None = None
        self._write_refused = False
        # Why reindex cannot repair the store now, or "".
        self._reindex_blocked = ""
        # The marker a reindex gives a store built by another embedder.
        self._marker_on_reindex: str | None = None
        # True while the marker waits for the first stored vector.
        self._marker_on_write = False
        # The recorded embedder, when a fallback wrote every row instead of it.
        self._filled_under: str | None = None
        # How the marker differed from this instance when the store was checked.
        self._seen_conflict: dict = {}
        # The store is in another storage format, not only from another embedder.
        self._other_format = False
        self._data_version: int | None = None
        # Another process committed, and the rows were not looked at since.
        self._unchecked = False
        # agent -> (last row id read, {archive span id: row id})
        self._spans: dict[str, tuple[int, dict[int, int]]] = {}
        self._row_hides = _RowHides()
        # Length of the vectors already in the store, read lazily by add().
        self._store_dim: int | None = None
        # Native length of the embedder in use, set when it loaded without a
        # fallback and the marker names it. Vectors of that length are accepted
        # whatever is stored.
        self._writer_length: int | None = None
        # Extra vectors for the later parts of a long message. Off by default:
        # when off the store keeps exactly its current shape.
        self._long_text_pieces = long_text_pieces
        # Resolve the QMD remote embed route from config once, in __init__, and
        # only in qmd mode: a later set_embed_route does not change a live
        # instance, and local/onnx modes never touch the config. Unset keeps
        # today's default (http://localhost:7832) unchanged.
        if self._embed_mode == "qmd" and qmd_url is None:
            from .config import get_embed_route  # noqa: PLC0415

            qmd_url = get_embed_route(data_dir)
        self._qmd_url = qmd_url
        self._local_model_name = local_model
        self._data_dir = data_dir
        self._lease_client = lease_client
        # Resolve embed_device from config if not explicitly provided
        if embed_device is None:
            from .config import get_embed_device
            embed_device = get_embed_device(data_dir)
        self._embed_device = embed_device
        # Resolve the GPU-lease gate from config if not explicitly provided.
        if gpu_require_lease is None:
            from .config import get_gpu_require_lease
            gpu_require_lease = get_gpu_require_lease(data_dir)
        self._gpu_require_lease = bool(gpu_require_lease)
        # An explicitly injected lease_client always wins, even when no lease URL
        # is configured: require_lease alone must not force a hard-coded fallback.
        if lease_client is not None:
            self._lease_client = lease_client
        # Auto-build a GpuLeaseClient when require_lease is set and none was injected,
        # so a held lease is actually checked instead of silently skipped.
        if self._gpu_require_lease and self._lease_client is None:
            from .gpu_lease import GpuLeaseClient
            lease_url = get_gpu_lease_url(data_dir)
            if lease_url is None:
                config_path = _config_path(data_dir)
                raise ValueError(
                    "gpu.require_lease is on but gpu.lease_url is not configured: "
                    f"set gpu.lease_url (or TAOSMD_GPU_LEASE_URL) to the lease URL "
                    f"(config read from {config_path})"
                )
            self._lease_client = GpuLeaseClient(lease_url)
        # Score retrieval by sign-bit Hamming similarity instead of full-precision
        # cosine. Off by default; opt-in footprint/speed option for memory- or
        # CPU-constrained (SBC) deployments: vectors are stored as packed sign
        # bits (1 bit/dim, 32x smaller) and scored by XOR+popcount. Recall-neutral
        # on LoCoMo-1540 (see docs/benchmarks.md). Must be fixed for a store's
        # lifetime; a binary-quant store persists bit blobs, not float vectors,
        # so you cannot flip an existing DB between modes.
        self.binary_quant = binary_quant
        # Score retrieval by token-level MaxSim (ColBERT-style late interaction)
        # instead of full-precision pooled cosine. Off by default; opt-in
        # benchmark lever: the MiniLM ONNX embedder already computes per-token
        # vectors before mean-pooling, so this stores the full token matrix
        # (seq_len x 384 float16) per memory and scores by
        # mean_q(max_t(q_t . d_t)). Far larger footprint than pooled cosine (a
        # whole matrix per row, not one vector). Mutually exclusive with
        # binary_quant. Shipped on LoCoMo-1540 (see docs/benchmarks.md).
        self.late_interaction = late_interaction
        if self.binary_quant and self.late_interaction:
            raise ValueError("binary_quant and late_interaction are mutually exclusive")
        self._conn: sqlite3.Connection | None = None
        self._http = None
        self._owns_http = False
        self._local_model = None
        self._pylate_model = None
        self._onnx_session = None
        self._onnx_tokenizer = None
        # Per-instance token embedding dimension. Default matches the MiniLM
        # backbone (384). Set to the model's actual projected dim at init time
        # when a pylate ColBERT model is loaded (e.g. 128 for colbertv2.0).
        # All token-blob storage and reshape sites use this, not _EMBED_DIM.
        self._token_dim: int = _EMBED_DIM
        #: row id -> reason for rows skipped by search (never deleted or rewritten)
        self.skipped_rows: dict = {}
        # BM25 index cache: rebuilt lazily and invalidated whenever the active
        # corpus changes (add / supersede).  Keyed by fusion mode because
        # bm25_rrf and bm25_lemma_rrf index different text forms.
        # ``_bm25_cache`` maps mode → (retriever, texts, ids) tuple.
        # ``_bm25_dirty`` is set on every write so the next query rebuilds.
        self._bm25_cache: dict[str, tuple] = {}
        self._bm25_dirty: bool = True

    async def init(self, http_client=None) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = _db.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        _db.run_schema(self._conn, SCHEMA)
        self._conn.commit()
        # Schema versioning and upgrades. Runs before any query, so a legacy
        # table has gained `valid_to` (and its index) by the time the first
        # SELECT touches it.
        migrations.migrate(self._conn, "vector_memory")
        self._conn.commit()
        if self._long_text_pieces and self.late_interaction:
            logger.info("long_text_pieces is on but late_interaction is on; no pieces are made")
        if self._long_text_pieces and not self.late_interaction:
            self._conn.executescript(_PIECES_SCHEMA)
            self._conn.commit()
        self._store_dim = None
        # QMD embed mode talks to a remote QMD server over HTTP. When the
        # caller does not hand in a client, create and own one so _embed_qmd
        # has something to POST to; otherwise add() fails for every chunk and
        # search silently falls back to FTS only. A caller-supplied client is
        # reused as-is and is NOT closed by close().
        if http_client is None and self._embed_mode == "qmd":
            import httpx

            self._http = httpx.AsyncClient()
            self._owns_http = True
        else:
            self._http = http_client

        load_error: Exception | None = None
        try:
            self._load_embedder()
        except Exception as exc:
            if not self._degrade_on_mismatch:
                raise
            load_error = exc
        # Only now is the embedder in use known (the load may have fallen back
        # to qmd), so this is where the store is checked.
        try:
            if load_error is not None:
                self._refuse_vectors(
                    f"the embedder for vector store {Path(self._db_path).name} "
                    f"could not be loaded: {load_error}",
                    can_reindex=False,
                )
            else:
                self._check_store_mode()
        except BaseException:  # a locked file too: leave no connection behind
            await self.close()
            raise
        self._conn.commit()
        with _OPEN_STORES_LOCK:
            _OPEN_STORES.add(self)
        # Legacy JSON stores are served as-is: nothing is converted on open.
        if self._store_is_legacy():
            logger.info(
                "vector store %s holds legacy JSON vectors; serving it as-is "
                "(no conversion on open) so older releases can still read it",
                self._db_path,
            )

    def _load_embedder(self) -> None:
        """Load the configured embedder, falling back to qmd if it is missing."""
        # Load local embedding model if requested
        if self._embed_mode == "local":
            if self._colbert_model:
                # Try the pylate path first so the trained projection head is
                # applied. Fall back to sentence-transformers with a warning if
                # pylate is not installed.
                pylate_loaded = False
                try:
                    from pylate import models as pylate_models  # type: ignore[import-untyped]

                    self._pylate_model = pylate_models.ColBERT(
                        model_name_or_path=self._colbert_model
                    )
                    # Determine the projected output dimension by encoding a short
                    # probe string. pylate returns (1, seq, dim); take the last axis.
                    import numpy as np

                    probe_out = self._pylate_model.encode(
                        ["probe"],
                        is_query=False,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
                    # probe_out may be a list of arrays or a 3-D array.
                    probe_arr = np.asarray(probe_out[0])  # (seq, dim)
                    self._token_dim = int(probe_arr.shape[-1])
                    logger.info(
                        "Loaded ColBERT model via pylate: %s (token dim=%d)",
                        self._colbert_model,
                        self._token_dim,
                    )
                    pylate_loaded = True
                except ImportError:
                    logger.warning(
                        "pylate not installed; falling back to sentence-transformers "
                        "for %s. The projection head will NOT be applied and token "
                        "vectors will be backbone-dim. Run: pip install pylate",
                        self._colbert_model,
                    )
                except Exception as exc:
                    logger.warning(
                        "pylate ColBERT load failed (%s); falling back to "
                        "sentence-transformers for %s",
                        exc,
                        self._colbert_model,
                    )

                if not pylate_loaded:
                    try:
                        from sentence_transformers import SentenceTransformer

                        self._local_model = SentenceTransformer(
                            self._colbert_model, **self._st_device_kwargs()
                        )
                        logger.info(
                            "Loaded ColBERT model via sentence-transformers (fallback): %s",
                            self._colbert_model,
                        )
                    except ImportError:
                        logger.warning(
                            "sentence-transformers not installed, falling back to QMD"
                        )
                        self._embed_mode = "qmd"
            else:
                try:
                    from sentence_transformers import SentenceTransformer

                    self._local_model = SentenceTransformer(
                        self._local_model_name, **self._st_device_kwargs()
                    )
                    logger.info(
                        "Loaded local embedding model: %s", self._local_model_name
                    )
                except ImportError:
                    logger.warning(
                        "sentence-transformers not installed, falling back to QMD"
                    )
                    self._embed_mode = "qmd"
        elif self._embed_mode == "onnx":
            model_dir = self._onnx_path or "models/minilm-onnx"
            provider = "CPUExecutionProvider"
            gpu_mem_mb = None
            # Resolve model file once: prefer <model_dir>/onnx/model.onnx if present, else <model_dir>/model.onnx
            root_model = Path(model_dir) / "model.onnx"
            alt_model = Path(model_dir) / "onnx" / "model.onnx"
            if not root_model.exists() and alt_model.exists():
                model_file = str(alt_model)
            else:
                model_file = str(root_model)
            ort_mod = None
            try:
                # Resolve embedder provider and GPU memory limit from config inside
                # the try so a config resolution error degrades through the existing
                # fallback (with one warning) instead of propagating.
                from . import generator_profiles as _gp
                provider = _gp.resolve_model(
                    "embedder_provider", fallback="CPUExecutionProvider", data_dir=self._data_dir
                )
                gpu_mem_mb = _gp.resolve_model(
                    "embedder_gpu_mem_mb", fallback=None, data_dir=self._data_dir
                )
                if gpu_mem_mb is not None:
                    try:
                        gpu_mem_mb = int(gpu_mem_mb)
                    except (TypeError, ValueError):
                        logger.warning(
                            "Invalid embedder_gpu_mem_mb value %r, ignoring", gpu_mem_mb
                        )
                        gpu_mem_mb = None

                if gpu_mem_mb is not None and gpu_mem_mb <= 0:
                    logger.warning(
                        "Invalid embedder_gpu_mem_mb value %r, ignoring", gpu_mem_mb
                    )
                    gpu_mem_mb = None

                import onnxruntime as ort
                from transformers import AutoTokenizer

                ort_mod = ort

                # Reject Git LFS pointer files early with an actionable message.
                if _is_lfs_pointer(Path(model_file)):
                    raise RuntimeError(
                        f"{model_file} is a Git LFS pointer, not an ONNX model: "
                        "re-download the real file (hf download <repo> onnx/model.onnx, without --include)"
                    )
                # Build providers list: if provider is not CPU and is available,
                # use it with GPU memory limit (if set) and fall back to CPU.
                # Otherwise use CPU only. Never raise for unavailable provider.
                if provider != "CPUExecutionProvider":
                    available = ort.get_available_providers()
                    if provider in available:
                        providers = [provider]
                        if gpu_mem_mb is not None:
                            providers[0] = (provider, {"gpu_mem_limit": gpu_mem_mb * 1024 * 1024})
                        providers.append("CPUExecutionProvider")
                    else:
                        logger.warning(
                            "Configured ONNX provider %r not available (available: %s). "
                            "Falling back to CPUExecutionProvider.",
                            provider, available,
                        )
                        providers = ["CPUExecutionProvider"]
                else:
                    providers = ["CPUExecutionProvider"]

                self._onnx_session = ort.InferenceSession(
                    model_file,
                    providers=providers,
                )
                self._onnx_tokenizer = AutoTokenizer.from_pretrained(model_dir)
                # Refuse an export that drops a sentence_transformers Dense
                # head: mean-pooling the backbone would silently serve a
                # different embedding. This raises (propagates out of init)
                # rather than falling back to a different embedder.
                _onnx_require_sentence_embedding(model_dir, self._onnx_session)
                # Load-time probe: drive the graph once with an empty media
                # input. A model we cannot drive (e.g. one whose graph has a
                # declared input this embedder cannot populate) must fail loud
                # here and fall back to QMD via the handler below, rather than
                # silently returning [] for every embed afterwards.
                probe_vec = self._embed_onnx("taosmd embedder probe", "search_document")
                if probe_vec is None or (hasattr(probe_vec, "size") and probe_vec.size == 0) or (not hasattr(probe_vec, "size") and len(probe_vec) == 0):
                    probe_inputs = self._onnx_tokenizer(
                        "taosmd embedder probe",
                        return_tensors="np",
                        padding=True,
                        truncation=True,
                    )
                    probe_feed = _onnx_feed(self._onnx_session, probe_inputs)
                    fed_names = set(probe_feed)
                    unfed = [
                        inp.name
                        for inp in self._onnx_session.get_inputs()
                        if inp.name not in fed_names
                    ]
                    raise RuntimeError(
                        f"ONNX embedder {model_file} cannot be driven; "
                        f"unfed graph inputs: {unfed}"
                    )
                # The Dense/Normalize head declares the embedding size; reject
                # a graph whose first embedding does not match it.
                declared_dim = _onnx_declared_output_dim(model_dir)
                if declared_dim is not None and len(probe_vec) != declared_dim:
                    raise _OnnxEmbedderConfigError(
                        f"ONNX embedder at {model_dir} declares a {declared_dim}-dim "
                        f"output but its first embedding is {len(probe_vec)}-dim. "
                        f"The exported graph does not match the model's Dense/"
                        f"Normalize head; re-export with the full pipeline "
                        f"exposing 'sentence_embedding'."
                    )
                logger.info("Loaded ONNX embedding model from %s", model_file)
            except _OnnxEmbedderConfigError:
                # A misconfigured export must not silently fall back to a
                # different embedder (that would serve wrong vectors); propagate.
                raise
            except Exception as e:
                # A provider-independent structural load error (a corrupt or
                # invalid graph, a directory or unreadable path) cannot be fixed
                # by retrying with a different provider, so re-raise it before
                # any CPU retry. A missing model file or a Git LFS pointer is
                # unavailable, not structural: it degrades as on master. Provider/init failures (for
                # example a CUDA EP init error) still retry on CPU.
                def _is_structural_load_error(err, ort_mod):
                    # A Git LFS pointer is NOT re-raised: master's contract (#634)
                    # is a warning that names the pointer file, then the normal
                    # fallback. The pointer RuntimeError's text reaches that
                    # warning below.
                    model_missing = False
                    try:
                        model_missing = bool(model_file) and not Path(model_file).exists()
                    except Exception:
                        model_missing = False
                    if isinstance(err, (IsADirectoryError, PermissionError)):
                        return True
                    if isinstance(err, FileNotFoundError):
                        # onnxruntime often raises NoSuchFile (not a FileNotFoundError subclass) for
                        # missing model files; a missing model should degrade, not hard-fail.
                        if model_missing and type(err).__name__ == "NoSuchFile":
                            return False
                        # A plain FileNotFoundError for a missing model is also unavailable: degrade.
                        if model_missing:
                            return False
                        return True
                    structural_names = (
                        "NoSuchFile",
                        "InvalidProtobuf",
                        "InvalidGraph",
                    )
                    for name in structural_names:
                        exc_type = getattr(ort_mod, name, None) if ort_mod is not None else None
                        if isinstance(exc_type, type) and isinstance(err, exc_type):
                            return name != "NoSuchFile" or not model_missing
                        if type(err).__name__ == name:
                            return name != "NoSuchFile" or not model_missing
                    msg = str(err)
                    # Defensive: some runtimes surface missing-file text without a specific type.
                    if model_missing and ("NoSuchFile" in msg or "File doesn't exist" in msg or "does not exist" in msg.lower()):
                        return False
                    structural_markers = (
                        "NoSuchFile",
                        "InvalidProtobuf",
                        "INVALID_PROTOBUF",
                        "InvalidGraph",
                        "INVALID_GRAPH",
                        "not a valid ONNX model",
                        "Protobuf parsing failed",
                    )
                    return any(marker in msg for marker in structural_markers)

                resolved_ort = ort_mod
                if resolved_ort is None:
                    try:
                        import onnxruntime as resolved_ort
                    except Exception:
                        resolved_ort = None
                if _is_structural_load_error(e, resolved_ort):
                    raise
                # The configured provider failed. Retry once with CPU only.
                # A single warning names the configured provider, keeps the
                # store-tied-embedders sentence and the setup.sh guidance, and
                # covers both the CPU retry and the QMD fallback below.
                logger.warning(
                    "ONNX embedder failed to load from %s with provider %r (%s). "
                    "Retrying with CPUExecutionProvider only. The store's vectors "
                    "are tied to the embedder that wrote them, so a silent "
                    "embedder swap corrupts retrieval. If a local embedder was "
                    "expected, its ONNX files are missing or unreadable; "
                    "run scripts/setup.sh to fetch them.",
                    model_dir, provider, e,
                )
                # Reset session and tokenizer for retry
                self._onnx_session = None
                self._onnx_tokenizer = None
                # Retry with CPU only
                cpu_providers = ["CPUExecutionProvider"]
                try:
                    # Bind the libraries here: the outer failure may have come
                    # before the imports above (a config resolution error), and
                    # an unbound name would turn the retry into a NameError.
                    import onnxruntime as ort
                    from transformers import AutoTokenizer

                    # Same LFS check as the first attempt: a pointer is not a
                    # model on any provider, so degrade instead of loading it.
                    if _is_lfs_pointer(Path(model_file)):
                        raise RuntimeError(
                            f"{model_file} is a Git LFS pointer, not an ONNX model"
                        )

                    self._onnx_session = ort.InferenceSession(
                        model_file,
                        providers=cpu_providers,
                    )
                    self._onnx_tokenizer = AutoTokenizer.from_pretrained(model_dir)
                    _onnx_require_sentence_embedding(model_dir, self._onnx_session)
                    # Load-time probe: drive the graph once with an empty media
                    # input.
                    probe_vec = self._embed_onnx("taosmd embedder probe", "search_document")
                    if probe_vec is None or (hasattr(probe_vec, "size") and probe_vec.size == 0) or (not hasattr(probe_vec, "size") and len(probe_vec) == 0):
                        probe_inputs = self._onnx_tokenizer(
                            "taosmd embedder probe",
                            return_tensors="np",
                            padding=True,
                            truncation=True,
                        )
                        probe_feed = _onnx_feed(self._onnx_session, probe_inputs)
                        fed_names = set(probe_feed)
                        unfed = [
                            inp.name
                            for inp in self._onnx_session.get_inputs()
                            if inp.name not in fed_names
                        ]
                        raise RuntimeError(
                            f"ONNX embedder {model_file} cannot be driven; "
                            f"unfed graph inputs: {unfed}"
                        )
                    declared_dim = _onnx_declared_output_dim(model_dir)
                    if declared_dim is not None and len(probe_vec) != declared_dim:
                        raise _OnnxEmbedderConfigError(
                            f"ONNX embedder at {model_dir} declares a {declared_dim}-dim "
                            f"output but its first embedding is {len(probe_vec)}-dim. "
                            f"The exported graph does not match the model's Dense/"
                            f"Normalize head; re-export with the full pipeline "
                            f"exposing 'sentence_embedding'."
                        )
                    logger.info("Loaded ONNX embedding model from %s (CPU only)", model_file)
                except Exception as e2:
                    # Even CPU fallback failed; fall back to QMD
                    logger.info(
                        "ONNX embedder failed even with CPU fallback from %s (%s); "
                        "falling back to QMD remote embeddings.",
                        model_dir,
                        e2,
                    )
                    self._embed_mode = "qmd"

    def _store_mode_signature(self, *, new_format: bool = False) -> str:
        """The storage-format and vector-space mode of this instance.

        Format: late_interaction (per-token matrix vs single pooled vector),
        binary_quant (packed bits vs float), and dense_format (JSON vs base64
        float32). Space: the embedder identity, because two embedders (e.g.
        MiniLM vs arctic-embed) produce vectors in incompatible spaces even at
        the same dim, so a stored MiniLM vector is meaningless to an arctic
        query and the store must be re-embedded on a switch. embed_mode
        (qmd/local/onnx) is NOT included: those are transports for the same
        model, interoperable.

        ``dense_format=f32`` is only reported when the recorded marker already
        carries it (a converted store) or the store is fresh. A legacy marker
        (no ``dense_format``) yields the full signature minus ``dense_format``
        so 0.4.x can still open the store. ``new_format`` leaves the recorded
        marker out of it, for a store about to be rebuilt in another format.
        """
        parts = [
            f"late_interaction={int(self.late_interaction)}",
            f"binary_quant={int(self.binary_quant)}",
        ]
        dense_fmt = self._dense_format()
        if new_format:
            dense_fmt = "none" if self.binary_quant or self.late_interaction else "f32"
        if dense_fmt is not None:
            parts.append(f"dense_format={dense_fmt}")
        parts.append(f"embedder={self._embedder_identity()}")
        return ";".join(parts)

    def _dense_format(self) -> str | None:
        """The ``dense_format`` component of this store's signature, or None to
        omit it.

        A recorded marker is echoed: whatever it says about dense_format (f32
        for a converted store, none for a binary_quant or late_interaction store
        written by 0.5.x) is kept, and a marker without the key stays without
        it, so 0.4.x can still open the store. Only a store with no marker
        decides: binary_quant and late_interaction stores are ``none``, a fresh
        dense store is ``f32``, and a dense store that already holds rows (a
        pre-marker legacy store) omits the key and stays JSON.
        """
        row = self._conn.execute(
            "SELECT value FROM store_meta WHERE key = 'mode'"
        ).fetchone()
        if row is not None:
            return self._parse_mode(row["value"]).get("dense_format")
        if self.binary_quant or self.late_interaction:
            return "none"
        has_rows = (
            self._conn.execute("SELECT 1 FROM vector_memory LIMIT 1").fetchone()
            is not None
        )
        return None if has_rows else "f32"

    def _store_is_legacy(self) -> bool:
        """True for a dense store whose recorded marker lacks dense_format, i.e.
        one that holds JSON vectors and is served (and appended to) in that
        format. Never true for binary_quant or late_interaction stores."""
        if self.binary_quant or self.late_interaction:
            return False
        row = self._conn.execute(
            "SELECT value FROM store_meta WHERE key = 'mode'"
        ).fetchone()
        if row is None:
            return False
        return "dense_format" not in self._parse_mode(row["value"])

    # ------------------------------------------------------------------
    # Dense row reading. One unreadable row must never hide the store.
    # ------------------------------------------------------------------

    @staticmethod
    def _read_dense_row(raw, use_numpy: bool = True):
        """Decode one dense embedding. Returns (vector, "") or (None, reason).

        Accepts the legacy JSON float list and base64 little-endian float32.
        Anything else (not text, bad JSON, empty, a non-numeric or non-finite
        element, bad base64, a byte count that is not a multiple of 4) is
        reported as a reason and left for the caller to skip.
        """
        if not isinstance(raw, str):
            return None, "embedding is not text"
        if raw.lstrip().startswith("["):
            try:
                vec = json.loads(raw)
            except (ValueError, RecursionError):
                return None, "invalid JSON"
            if not isinstance(vec, list) or not vec:
                return None, "empty list"
            for x in vec:
                if (
                    type(x) not in (int, float)
                    or x != x
                    or x in (float("inf"), float("-inf"))
                ):
                    return None, "non-numeric or non-finite element"
            return vec, ""
        try:
            blob = base64.b64decode(raw, validate=True)
        except (base64.binascii.Error, ValueError):
            return None, "unrecognised encoding"
        if not blob or len(blob) % 4:
            return None, "unrecognised encoding"
        if use_numpy:
            import numpy as np

            return np.frombuffer(blob, dtype="<f4"), ""
        import struct

        return [v[0] for v in struct.iter_unpack("<f", blob)], ""

    def _note_bad_row(self, row_id, reason: str) -> None:
        """Count a skipped row and warn once per row id per process."""
        self.skipped_rows[row_id] = reason
        key = (self._db_path, row_id)
        if key not in _WARNED_ROWS:
            _WARNED_ROWS.add(key)
            logger.warning("Skipping row %s in search: %s", row_id, reason)

    def _rows_matching_store_dim(self, lengths: list[int], ids: list) -> list[int]:
        """Indices of rows whose length equals the store dimension.

        The store dimension is the most common length among the rows themselves
        (ties go to the smaller length), never the embedder or the token
        dimension, so a clean store of any width stays fully searchable.
        """
        if not lengths:
            return []
        counts: dict[int, int] = {}
        for n in lengths:
            counts[n] = counts.get(n, 0) + 1
        dim = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        keep = []
        for i, n in enumerate(lengths):
            if n == dim:
                keep.append(i)
            else:
                self._note_bad_row(ids[i], f"wrong length {n} (store dimension {dim})")
        return keep

    def _read_pieces(self, ids: list[int]) -> list[tuple[int, int, int, str]]:
        """Read every piece of the given row ids in ONE query (never one per row).

        Returns (row_id, start_at, end_at, embedding) tuples. Only rows the
        caller passes in are read, so a piece of a superseded or scoped-out
        message is never scored or returned.
        """
        if not ids or not self._pieces_enabled():
            return []
        try:
            rows = self._conn.execute(
                "SELECT row_id, start_at, end_at, embedding FROM vector_pieces "
                "WHERE row_id IN (SELECT value FROM json_each(?)) ORDER BY row_id, start_at",
                (json.dumps(ids),),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table: vector_pieces" not in str(exc):
                raise
            return []
        return [(row["row_id"], row["start_at"], row["end_at"], row["embedding"]) for row in rows]

    def _embedder_identity(self) -> str:
        """A stable name for the embedding model, machine-path independent.

        Uses the onnx model directory's basename (e.g. arctic-embed-s,
        minilm-onnx) in onnx mode, else the local model name, else the qmd
        default. Absolute paths are reduced to the dir name so the same model
        compares equal across machines.
        """
        if self._colbert_model:
            return self._colbert_model
        if self._embed_mode == "onnx" and self._onnx_path:
            return Path(self._onnx_path).name
        if self._embed_mode == "local":
            return self._local_model_name
        return f"qmd:{self._embed_mode}"

    def similarity_scale(self) -> tuple[float, float] | None:
        """``(minimum, typical)`` similarity of this store's model, or None when unknown.

        See :data:`SIMILARITY_SCALE`. Late interaction and binary vectors measure
        similarity in another way, so they have no scale.
        """
        if self.late_interaction or self.binary_quant:
            return None
        return SIMILARITY_SCALE.get(self._embedder_identity())

    @staticmethod
    def _parse_mode(sig: str) -> dict:
        """Parse a mode signature string into a key->value dict."""
        out = {}
        for part in sig.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                out[k] = v
        return out

    @staticmethod
    def _without_embedder(sig: str) -> str:
        return ";".join(p for p in sig.split(";") if not p.startswith("embedder="))

    def _read_meta(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM store_meta WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else None

    def _write_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO store_meta (key, value) VALUES (?, ?)", (key, value)
        )

    def set_claims_pending(self, span_id: int, agent: str) -> None:
        """Remember that archive turn ``span_id`` has no claims yet.

        Kept here because claims.db is what failed. Works while vectors are off.
        """
        self._begin()
        try:
            self._write_meta(
                f"claims_pending:{span_id}", json.dumps({"v": 1, "agent": agent})
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def claims_pending(self, agent: str | None = None) -> list[tuple[int, str]]:
        """``(archive span id, agent)`` of the turns still without claims, oldest
        first. A key or value that cannot be read is left out.
        """
        out = []
        for row in self._conn.execute(
            "SELECT key, value FROM store_meta WHERE key GLOB 'claims_pending:*'"
        ):
            try:
                span = int(row["key"].partition(":")[2])
                value = json.loads(row["value"])
                if value["v"] == 1 and 0 <= span < 2**63 and agent in (None, value["agent"]):
                    out.append((span, value["agent"]))
            except (ValueError, KeyError, TypeError):
                continue
        return sorted(out, key=lambda turn: turn[0])

    def clear_claims_pending(self, span_ids) -> None:
        """Forget the pending turns ``span_ids``: their claims are in."""
        if not span_ids:
            return
        self._begin()
        try:
            self._conn.executemany(
                "DELETE FROM store_meta WHERE key = ?",
                [(f"claims_pending:{span}",) for span in span_ids],
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def _mark_checked(self, value: str, recorded: str | None, has_rows: bool) -> bool:
        """Set the marker if the store is still as it was when it was checked.

        Between the check and this, another process may have stored the first
        row or set its own marker. False then, with nothing written.
        """
        self._begin()
        try:
            same = self._read_meta("mode") == recorded and self._has_rows() == has_rows
            if same:
                self._write_meta("mode", value)
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return same

    @property
    def vector_state(self) -> str:
        """Whether vector search can see every memory, one of ``_VECTOR_STATES``."""
        if self.vectors_disabled or self._write_refused or self._embedder_answers is False:
            return "off"
        if self._repair_state != "on":
            return self._repair_state
        if self._embed_mode == "qmd" and self._embedder_answers is None:
            return "unknown"
        return "on"

    def _has_rows(self) -> bool:
        return (
            self._conn.execute("SELECT 1 FROM vector_memory LIMIT 1").fetchone()
            is not None
        )

    def _mode_conflict(self, recorded: str | None) -> dict:
        """The parts of a recorded marker that differ from this instance.

        Only what the marker carries is compared, so an older marker (e.g. one
        written before the embedder component was added) is honoured for what
        it knew and never spuriously rejected.
        """
        cur = self._parse_mode(self._store_mode_signature())
        rec = self._parse_mode(recorded or "")
        return {k: v for k, v in rec.items() if cur.get(k) != v}

    def _refuse_vectors(self, message: str, *, can_reindex: bool) -> None:
        """Turn vectors off with one warning, or raise if the caller wants that."""
        if not self._degrade_on_mismatch:
            logger.error("store mode mismatch: %s", self._db_path)
            raise StoreModeMismatch(message)
        self.vectors_disabled = True
        if not can_reindex:
            self._reindex_blocked = message
        logger.warning(
            "%s Vector writes and vector search are off and the store is left as "
            "it is; every turn is still archived.",
            message if message.endswith(".") else message + ".",
        )

    def _check_store_mode(self, announce: bool = True) -> None:
        """Run :meth:`_check_store_once` until the store holds still.

        It is run again when another process changed the store while it was
        being marked. After ``_MODE_CHECKS`` such runs vectors are refused.
        """
        for _ in range(_MODE_CHECKS):
            if self._check_store_once(announce):
                return
        self._refuse_vectors(
            f"vector store {Path(self._db_path).name}: another process keeps changing "
            f"which embedder it belongs to. Stop the other process that uses this "
            f"data directory, then restart taOSmd.",
            can_reindex=False,
        )

    def _check_store_once(self, announce: bool) -> bool:
        """Decide whether this instance may use the vectors in the store.

        Must run after the embedder is resolved. ``fallback`` below means the
        configured embedder did not load and qmd is used instead.

        ==================================  =======  ==========================
        store                               vectors  reindex
        ==================================  =======  ==========================
        no rows                             on       allowed
        marker names the embedder in use    on       allowed
        fallback, and no row has the        on       refused: it would only
        recorded embedder's length (the              write fallback rows again
        fallback wrote them)
        fallback, any other store           off      refused
        another embedder configured         off      allowed, sets the marker
        another storage format configured   off      allowed if no rows of
                                                     others stay
        marker names no embedder, and no    off      allowed, sets the marker
        row has the length of the one
        in use
        ==================================  =======  ==========================

        "Off" raises StoreModeMismatch unless ``degrade_on_mismatch`` is set.

        False means the store changed during the check: run it again.

        Under a fallback an empty store's marker does not name the fallback
        until the first vector is stored (see :meth:`_claim_store`): an older
        version refuses a marker that names another embedder, before it
        archives anything.
        """
        name = Path(self._db_path).name
        recorded = self._read_meta("mode")
        current = self._store_mode_signature()
        cur = self._parse_mode(current)
        has_rows = self._has_rows()
        fell_back = self._embed_mode != self._requested_embed_mode
        named = self._parse_mode(recorded or "").get("embedder")
        native = self._native_length(cur["embedder"])
        self.vectors_disabled = False
        self._repair_state = "on"
        self._write_refused = False
        self._other_format = False
        self._reindex_blocked = ""
        self._marker_on_reindex = None
        self._marker_on_write = False
        self._filled_under = None
        self._writer_length = (
            native if not fell_back and named == cur["embedder"] else None
        )
        conflict = self._mode_conflict(recorded)
        self._seen_conflict = conflict
        self._changed_elsewhere()
        self._unchecked = False  # the rows are looked at below

        if fell_back and recorded is None and not has_rows:
            # The format is certain already, and rows can arrive without add()
            # (sync merge). No version refuses a marker without an embedder.
            if not self._mark_checked(self._without_embedder(current), None, False):
                return False

        # A fallback to qmd found after the HTTP client was decided has no
        # client, so it can neither store nor search a vector.
        no_embedder = (
            self._embed_mode == "qmd" and self._http is None and self._degrade_on_mismatch
        )
        if no_embedder and not (has_rows and "embedder" in conflict):
            self._refuse_vectors(
                f"no embedder is available for vector store {name}: the configured "
                f"one could not be loaded. To fix, install taosmd[onnx], check the "
                f"model files (scripts/setup.sh), then restart.",
                can_reindex=False,
            )
            return True

        if not has_rows and (
            fell_back or named == "qmd:qmd" or self._degrade_on_mismatch
        ):
            # There are no vectors to protect, so any embedder may take over.
            conflict = {k: v for k, v in conflict.items() if k != "embedder"}
            if fell_back and not conflict:
                self._marker_on_write = True
                return True
        elif has_rows and recorded is None and (
            self.late_interaction or self.binary_quant
        ):
            # Rows older than the marker. Their embedder is unknowable, but no
            # store was built in another format than dense before the marker.
            conflict = {"dense": "assumed"}

        if conflict:
            if fell_back and set(conflict) == {"embedder"}:
                if not no_embedder and self._rows_are_not_from(conflict["embedder"]):
                    self._filled_under = conflict["embedder"]
                    self._repair_state = "reindex_needed"
                    self._reindex_blocked = (
                        f"vector store {name} records embedder {named}, which could "
                        f"not be loaded, so reindex would only write the fallback's "
                        f"vectors again. Install taosmd[onnx] and check the model "
                        f"files (scripts/setup.sh), then run it again."
                    )
                    if announce:
                        logger.warning(
                            "vector store %s records embedder %s, but its rows do "
                            "not have that embedder's vector length: the fallback "
                            "embedder wrote them. Vectors stay on with the fallback "
                            "and the store marker is unchanged. To move to %s, "
                            "install taosmd[onnx] (for a sentence-transformers "
                            "store, sentence-transformers) and check the model "
                            "files (scripts/setup.sh). Then stop taOSmd, run "
                            "`taosmd reindex --agent NAME` for each agent, and "
                            "start taOSmd again.",
                            name, named, named,
                        )
                    return True
            if fell_back and "embedder" in conflict:
                self._refuse_vectors(
                    f"vector store at {name} was built with embedder {named}, but "
                    f"that embedder could not be loaded and the fallback is "
                    f"{cur['embedder']}. To fix, install taosmd[onnx] (for a "
                    f"sentence-transformers store, install sentence-transformers), "
                    f"check the model files (scripts/setup.sh), then restart.",
                    can_reindex=False,
                )
                return True
            self._other_format = set(conflict) != {"embedder"}
            self._marker_on_reindex = self._store_mode_signature(
                new_format=self._other_format
            )
            built = (
                f"was built with {recorded}"
                if recorded is not None
                else "has existing rows and no mode marker, so its format is assumed dense,"
            )
            self._refuse_vectors(
                f"vector store at {name} {built} but is being opened with {current}. "
                f"The storage format or embedding space is incompatible. If the "
                f"change is not wanted, set the old embedder again. To move the "
                f"store to the new one: stop taOSmd, run `taosmd reindex --agent "
                f"NAME` for each agent (it re-embeds from the archive), then start "
                f"taOSmd again.",
                can_reindex=True,
            )
            return True

        if has_rows and named is None:
            if fell_back:
                # Not tagged with an embedder that may not have written them.
                current = self._without_embedder(current)
            elif self._rows_are_not_from(cur["embedder"]):
                self._marker_on_reindex = current
                self._refuse_vectors(
                    f"vector store at {name} does not record its embedder, and none "
                    f"of its vectors has the length of {cur['embedder']}, the one in "
                    f"use, so another embedder wrote them. To move the store to "
                    f"{cur['embedder']}: stop taOSmd, run `taosmd reindex --agent "
                    f"NAME` for each agent (it re-embeds from the archive), then "
                    f"start taOSmd again.",
                    can_reindex=True,
                )
                return True
            else:
                self._writer_length = native
        if recorded != current:  # new, or compatible but older
            if not self._mark_checked(current, recorded, has_rows):
                return False
        # An empty store may have been taken over from another embedder.
        self._seen_conflict = {}
        self._report_unfinished(announce)
        return True

    def _report_unfinished(self, announce: bool) -> None:
        """Say once what is left of a repair: old rows, or a reindex cut short."""
        agents, untagged = self._other_length_agents()
        pending = [
            r["key"].partition(":")[2]
            for r in self._conn.execute(
                "SELECT key, value FROM store_meta WHERE key LIKE 'reindex:%'"
            )
            if json.loads(r["value"])["pending"]
        ]
        if self.unclear_hidden():
            self._repair_state = "hidden_unclear"
        if agents or untagged or self._filled_under is not None:
            self._repair_state = "reindex_needed"
        if pending:
            self._repair_state = "rebuild_unfinished"
        if not announce:
            return
        if pending:
            logger.warning(
                "vector store %s: reindex did not finish for %d agent(s), so some of "
                "their turns are not in vector search (nothing is lost, the archive "
                "has them). Stop taOSmd, run `taosmd reindex --agent NAME` again for "
                "%s, then start taOSmd.",
                Path(self._db_path).name, len(pending), ", ".join(sorted(pending)),
            )
        if agents:
            logger.warning(
                "vector store %s: %d agent(s) still have vectors of another embedder "
                "and need reindex before vector search finds those: %s. Stop taOSmd, "
                "run `taosmd reindex --agent NAME` for each, then start taOSmd.",
                Path(self._db_path).name, len(agents), ", ".join(sorted(agents)),
            )
        if untagged:
            logger.warning(
                "vector store %s: %d row(s) without an agent have vectors of another "
                "embedder; vector search skips them and reindex does not cover them.",
                Path(self._db_path).name, untagged,
            )

    def _changed_elsewhere(self) -> bool:
        """True if another connection committed since the last call."""
        version = self._conn.execute("PRAGMA data_version").fetchone()[0]
        changed = version != self._data_version
        self._data_version = version
        if changed:
            self._unchecked = True
            self._store_dim = None
            self._spans.clear()
        return changed

    def _moved_elsewhere(self) -> bool:
        """True if another process moved the store to another embedder.

        The marker is compared every time. The rows are looked at only when the
        marker cannot tell (the fallback filled the store under another name)
        and something was committed since they last passed.
        """
        self._changed_elsewhere()
        if self._marker_on_write and not self._has_rows():
            return False  # still empty, so still free to take
        expected = {} if self._marker_on_write else self._seen_conflict
        if self._mode_conflict(self._read_meta("mode")) != expected:
            return True
        if (
            self._unchecked
            and self._filled_under is not None
            and not self._rows_are_not_from(self._filled_under)
        ):
            return True
        self._unchecked = False
        return False

    def _refuse_moved(self) -> None:
        """Turn vectors off until a restart, or raise if the caller wants that."""
        self._write_refused = True
        self._refuse_vectors(
            f"another process moved vector store {Path(self._db_path).name} to "
            f"another embedder. Restart this process to use its vectors again.",
            can_reindex=False,
        )

    async def close(self) -> None:
        with _OPEN_STORES_LOCK:
            _OPEN_STORES.discard(self)
        if self._conn:
            self._conn.close()
            self._conn = None
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None
            self._owns_http = False

    async def embed(self, text: str, task: str = "search_document") -> list[float]:
        """Get embedding vector.

        Args:
            text: Text to embed.
            task: Task prefix for models that support it (e.g., nomic-embed).
                  "search_document" for indexing, "search_query" for queries.
                  Ignored by models that don't use prefixes (MiniLM).
        """
        if self._embed_mode == "onnx" and self._onnx_session is not None:
            return self._embed_onnx(text, task)
        if self._embed_mode == "local" and self._local_model is not None:
            return self._embed_local(text)
        return await self._embed_qmd(text)

    def _embed_onnx(self, text: str, task: str = "search_document") -> list[float]:
        """Embed using ONNX Runtime (fast CPU inference, no PyTorch)."""
        import numpy as np

        try:
            # Apply any model-specific input prefix (asymmetric embedders).
            embed_text = _onnx_apply_prefix(self._onnx_path, text[:512], task)

            inputs = self._onnx_tokenizer(
                embed_text, return_tensors="np", padding=True, truncation=True
            )
            feed = _onnx_feed(self._onnx_session, inputs)

            outputs = self._onnx_session.run(None, feed)

            # Pool. A model that exposes a ready sentence_embedding wins; else
            # pool per the model's documented mode (CLS for arctic-embed, mean
            # otherwise). Getting this wrong silently degrades a model, so it
            # is selected explicitly, not guessed.
            output_names = [o.name for o in self._onnx_session.get_outputs()]
            if "sentence_embedding" in output_names:
                idx = output_names.index("sentence_embedding")
                emb = outputs[idx][0]
            elif _onnx_pooling_mode(self._onnx_path) == "cls":
                # CLS-token pooling: the first token of the last hidden state.
                emb = outputs[0][0, 0]
            else:
                # Mean pooling over the attention mask.
                token_embeddings = outputs[0]
                mask = inputs["attention_mask"][..., np.newaxis].astype(np.float32)
                pooled = (token_embeddings * mask).sum(axis=1) / mask.sum(axis=1)
                emb = pooled[0]

            # Normalize
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            return emb.tolist()
        except Exception as e:
            logger.warning(
                "ONNX embedding failed for %s: %s",
                self._onnx_path or "<onnx>",
                e,
            )
            return []

    async def embed_tokens(
        self, text: str, task: str = "search_document"
    ) -> list[list[float]]:
        """Return per-token L2-normalised embeddings (ColBERT-style).

        Supports three backends:
        - pylate ColBERT (preferred when colbert_model is set): applies the
          trained projection head, returning vectors in the model's actual
          trained space (e.g. 128-dim for colbertv2.0).
        - sentence-transformers fallback: uses output_value="token_embeddings"
          which returns the backbone's token output BEFORE any projection.
        - ONNX (MiniLM): extracts per-token hidden states before mean-pooling.
        """
        is_query = task == "search_query"
        if self._embed_mode == "local" and self._colbert_model:
            if self._pylate_model is not None:
                result = self._embed_tokens_pylate(text, is_query=is_query)
            elif self._local_model is not None:
                result = self._embed_tokens_st(text)
            else:
                result = []
            if result:
                got_dim = len(result[0])
                if got_dim != self._token_dim:
                    raise RuntimeError(
                        f"late_interaction token dim {got_dim} does not match "
                        f"store _token_dim {self._token_dim}. Mixed-dim corpora "
                        "are not supported within one store instance."
                    )
            return result
        if not (self._embed_mode == "onnx" and self._onnx_session is not None):
            raise RuntimeError(
                "late_interaction requires embed_mode=onnx or a ColBERT model"
            )

        import numpy as np

        # Add task prefix for models that use it (nomic-embed) -- same convention
        # as _embed_onnx.
        embed_text = text[:512]
        if self._onnx_path and "nomic" in str(self._onnx_path).lower():
            embed_text = f"{task}: {embed_text}"

        inputs = self._onnx_tokenizer(
            embed_text, return_tensors="np", padding=True, truncation=True
        )
        feed = _onnx_feed(self._onnx_session, inputs)

        outputs = self._onnx_session.run(None, feed)

        # outputs[0] is the per-token hidden states (1, seq, dim).
        token_embeddings = np.asarray(outputs[0][0], dtype=np.float32)  # (seq, dim)
        if token_embeddings.shape[-1] != self._token_dim:
            # The stored blobs are reshaped as (-1, self._token_dim) at search
            # time, so a wrong-dim model would silently write garbage and
            # then fail every query (this is exactly how the colbertv2.0
            # probe died: ST drops its 768->128 projection head). Fail at
            # the first embed instead.
            raise RuntimeError(
                f"late_interaction expects {self._token_dim}-dim token output, got "
                f"{token_embeddings.shape[-1]} from {self._onnx_path or self._colbert_model!r}. "
                "ColBERT checkpoints with a projection head (e.g. colbertv2.0) "
                "need a pylate-style loader, not a bare transformer export."
            )
        mask = np.asarray(inputs["attention_mask"][0], dtype=bool)  # (seq,)
        token_embeddings = token_embeddings[mask]  # drop padding
        # L2-normalise each token vector so dot product == cosine for MaxSim.
        norms = np.linalg.norm(token_embeddings, axis=1, keepdims=True)
        token_embeddings = token_embeddings / (norms + 1e-8)
        return token_embeddings.tolist()

    def _embed_local(self, text: str) -> list[float]:
        """Embed using local sentence-transformers model (CPU)."""
        try:
            emb = self._local_model.encode(text[:512], convert_to_numpy=True)
            if hasattr(emb, "tolist"):
                return emb.tolist()
            import numpy as np

            return np.mean(emb, axis=0).tolist() if emb.ndim == 2 else emb.tolist()
        except Exception as e:
            logger.debug("Local embedding failed: %s", e)
            return []

    def _embed_tokens_st(self, text: str) -> list[list[float]]:
        """Per-token embeddings via a sentence-transformers model.

        NOTE: ST's output_value="token_embeddings" returns the TRANSFORMER
        module's token output, BEFORE any Pooling/Dense module -- a ColBERT
        projection head is NOT applied on this path. What you get is
        backbone-token MaxSim, which is empirically strong but is not the
        model's trained ColBERT space; loading via pylate is required for
        the projected space. Vectors are L2-normalised before return.
        """
        import numpy as np

        try:
            token_embs = self._local_model.encode(
                text[:512],
                output_value="token_embeddings",
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            if not isinstance(token_embs, np.ndarray):
                token_embs = np.asarray([np.asarray(v) for v in token_embs])
            if token_embs.ndim != 2 or token_embs.shape[-1] != self._token_dim:
                # Stored blobs are reshaped as (-1, self._token_dim) at search
                # time; a wrong-dim model writes garbage that fails every
                # query later (how the colbertv2.0 probe died). Fail at the
                # first embed with the actionable cause instead.
                raise RuntimeError(
                    f"late_interaction expects {self._token_dim}-dim token output, got "
                    f"shape {token_embs.shape} from {self._colbert_model!r}. "
                    "Models whose backbone hidden size differs (or whose quality "
                    "lives in a projection head, e.g. colbertv2.0) need a "
                    "pylate-style loader."
                )
            return token_embs.tolist()
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning("ColBERT token embedding failed: %s", e)
            return []

    def _embed_tokens_pylate(
        self, text: str, *, is_query: bool = False
    ) -> list[list[float]]:
        """Per-token embeddings via the pylate ColBERT model.

        pylate applies the full model including any Dense/projection head, so
        the returned vectors live in the model's trained ColBERT space (e.g.
        128-dim for colbertv2.0, 128-dim for answerai-colbert-small-v1).

        Vectors are L2-normalised before return (consistent with the ONNX/ST
        paths so MaxSim dot products equal cosine similarities).
        """
        import numpy as np

        try:
            out = self._pylate_model.encode(
                [text[:512]],
                is_query=is_query,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            # pylate returns a list of per-document arrays or a 3-D array.
            # Shape of out[0] is (seq_len, dim).
            token_embs = np.asarray(out[0], dtype=np.float32)
            if token_embs.ndim != 2:
                raise RuntimeError(
                    f"pylate encode returned unexpected shape {token_embs.shape}"
                )
            dim = token_embs.shape[-1]
            if dim != self._token_dim:
                raise RuntimeError(
                    f"pylate token dim {dim} does not match store _token_dim "
                    f"{self._token_dim}. Mixed-dim corpora are not supported."
                )
            # L2-normalise each token vector so dot product == cosine for MaxSim.
            norms = np.linalg.norm(token_embs, axis=1, keepdims=True)
            token_embs = token_embs / (norms + 1e-8)
            return token_embs.tolist()
        except RuntimeError:
            raise
        except Exception as exc:
            logger.warning("pylate token embedding failed: %s", exc)
            return []

    async def _embed_qmd(self, text: str) -> list[float]:
        """Embed using QMD NPU."""
        if not self._http:
            return []
        try:
            resp = await self._http.post(
                f"{self._qmd_url}/embed",
                json={"text": text[:512]},
                timeout=10,
            )
            if resp.status_code == 200:
                return resp.json().get("embedding", [])
        except Exception as e:
            logger.debug("QMD embedding failed: %s", e)
        return []

    def _native_length(self, embedder: str) -> int | None:
        """``embedder``'s vector length, in ``_row_lengths`` units, if known.

        Known for the shipped embedders, and for one a reindex moved this store
        to (its length was measured then).
        """
        dim = _NATIVE_DIMS.get(embedder)
        if dim is None:
            measured = self._read_meta(f"length:{embedder}")
            return int(measured) if measured else None
        return (dim + 7) // 8 if self.binary_quant else dim

    def _length_counts(self) -> list[tuple[str | None, int, int]]:
        """``(agent, vector length, rows)`` over every readable row."""
        out = []
        for agent, is_json, n, rows in self._conn.execute(
            f"SELECT {_AGENT_SQL}, substr(embedding, 1, 1) = '[', {_LENGTH_SQL} AS n, "
            "COUNT(*) FROM vector_memory GROUP BY 1, 2, 3"
        ):
            if not is_json and not self.binary_quant:
                n = n // 4 if n and n % 4 == 0 else 0
            if n:
                out.append((agent, n, rows))
        return out

    def _other_length_agents(self) -> tuple[dict[str, int], int]:
        """Rows that are not of the embedder in use: ``({agent: rows}, untagged)``."""
        agents: dict[str, int] = {}
        untagged = 0
        if self._writer_length is None or self.late_interaction:
            return agents, untagged
        for agent, n, rows in self._length_counts():
            if n == self._writer_length:
                continue
            if agent is None:
                untagged += rows
            else:
                agents[agent] = agents.get(agent, 0) + rows
        return agents, untagged

    def reindex_needed(self, agent: str) -> dict:
        """What :func:`taosmd.api.reindex` would repair for ``agent``.

        ``{"other_length": rows from another embedder, "unfinished": bool,
        "unclear_hidden": turns the last writing run left out as unclear,
        "attempt": id of the last reindex while it is unfinished, or None}``.
        """
        state = json.loads(self._read_meta(f"reindex:{agent}") or '{"pending": false}')
        return {
            "other_length": self._other_length_agents()[0].get(agent, 0),
            "unfinished": state["pending"],
            "unclear_hidden": self.unclear_hidden().get(agent, 0),
            "attempt": state.get("attempt"),
        }

    def unclear_hidden(self) -> dict[str, int]:
        """``{agent: turns left out of vector search as unclear}``."""
        return {
            r["key"].partition(":")[2]: int(r["value"])
            for r in self._conn.execute(
                "SELECT key, value FROM store_meta WHERE key LIKE 'unclear:%'"
            )
        }

    def set_unclear_hidden(self, agent: str, count: int) -> None:
        """Remember how many of ``agent``'s turns are left out as unclear."""
        if count == self.unclear_hidden().get(agent, 0):
            return
        if count:
            self._write_meta(f"unclear:{agent}", str(count))
        else:
            self._conn.execute("DELETE FROM store_meta WHERE key = ?", (f"unclear:{agent}",))
        self._conn.commit()
        if self._repair_state == "hidden_unclear":
            self._repair_state = "on"
        self._report_unfinished(announce=False)

    def recount_unclear_hidden(self, agent: str, count) -> int:
        """Set the number of unclear turns to ``count(rows)`` and return it.

        ``rows`` are all rows of ``agent`` (:meth:`rows_of`), read under the
        write lock: a number worked out from an earlier read could replace the
        newer one of another process.
        """
        self._begin()
        try:
            number = count(self.rows_of(agent, "TRUE"))
            self.set_unclear_hidden(agent, number)
        finally:
            if self._conn.in_transaction:  # the number was right already
                self._conn.rollback()
        return number

    def _row_lengths(self, skip_agent: str | None = None):
        """Yield the length of each readable stored vector, oldest first.

        Components for a dense store, packed bytes for a binary-quant one.
        """
        sql, params = "SELECT embedding FROM vector_memory", ()
        if skip_agent is not None:
            sql += " WHERE json_extract(metadata_json, '$.agent') IS NOT ?"
            params = (skip_agent,)
        cursor = self._conn.execute(sql + " ORDER BY id", params)
        for row in cursor:
            raw = row["embedding"]
            if self.binary_quant:
                try:
                    n = len(base64.b64decode(raw, validate=True))
                except (TypeError, ValueError):
                    continue
            else:
                vec, _ = self._read_dense_row(raw, use_numpy=False)
                n = len(vec) if vec is not None else 0
            if n:
                yield n

    def _read_store_dim(self, skip_agent: str | None = None) -> int | None:
        """Length of the vectors already stored, or None if none can be read.

        The most common length among the oldest 32 readable rows, so one stray
        row cannot decide it and the cost does not grow with the store.
        """
        lengths = list(islice(self._row_lengths(skip_agent), 32))
        return Counter(lengths).most_common(1)[0][0] if lengths else None

    def _rows_are_not_from(self, embedder: str) -> bool:
        """True if the store has vectors and none has ``embedder``'s length.

        Every row counts, not a sample: a part-repaired store has the right
        embedder's rows newest, and they must still keep the fallback out.
        """
        native = self._native_length(embedder)
        if native is None or self.late_interaction:
            return False
        lengths = {n for _, n, _ in self._length_counts()}
        return bool(lengths) and native not in lengths

    def _require_store_dim(self, length: int) -> None:
        """Raise StoreModeMismatch if ``length`` differs from the store's."""
        if length in (self._store_dim, self._writer_length):
            return
        # Nothing cached, or a disagreement: re-read, since another process may
        # have cleared and rebuilt the store.
        self._store_dim = self._read_store_dim()
        if self._store_dim is None or length == self._store_dim:
            return
        scale = 8 if self.binary_quant else 1
        raise StoreModeMismatch(
            f"the embedder returned a {length * scale}-dim vector but vector store "
            f"{Path(self._db_path).name} holds {self._store_dim * scale}-dim vectors. "
            f"Nothing was written. Check that the embedder that built this store is "
            f"the one in use (for ONNX stores, install taosmd[onnx])."
        )

    async def check_can_replace(self, agent: str) -> int:
        """Raise StoreModeMismatch unless ``agent``'s rows can be re-embedded.

        Call before clearing them. The configured embedder must be the one that
        answers, and the rows that stay (other agents', and untagged ones) must
        not end up beside vectors they cannot be told apart from. Returns the
        embedder's vector length (0 for late-interaction).
        """
        name = Path(self._db_path).name
        if self._reindex_blocked:
            raise StoreModeMismatch(f"{self._reindex_blocked} Nothing was cleared.")
        vector = await self._embed_row("taosmd embedder check")
        self._embedder_answers = bool(vector)
        if not vector:
            raise StoreModeMismatch(
                f"the embedder for vector store {name} is not available, so nothing "
                f"was cleared. For ONNX stores, install taosmd[onnx] and check the "
                f"model files (scripts/setup.sh)."
            )
        length = 0 if self.late_interaction else self._encode(vector)[1]
        self._check_kept_rows(agent, length)
        return length

    def _check_kept_rows(self, agent: str, length: int) -> None:
        """Raise unless every row that is not ``agent``'s can stay beside
        vectors of ``length`` from the embedder in use."""
        name = Path(self._db_path).name
        kept = [(a, n) for a, n, _ in self._length_counts() if a != agent]
        if self._marker_on_reindex is not None:
            if self._other_format:
                if self._conn.execute(
                    f"SELECT 1 FROM vector_memory WHERE {_AGENT_SQL} IS NOT ? LIMIT 1",
                    (agent,),
                ).fetchone():
                    raise StoreModeMismatch(
                        f"vector store {name} is in another storage format and holds "
                        f"rows of other agents, which cannot stay beside the new "
                        f"format. Nothing was cleared."
                    )
            elif (self.late_interaction and kept) or any(n == length for _, n in kept):
                raise StoreModeMismatch(
                    f"rows of other agents in vector store {name} come from embedder "
                    f"{self._seen_conflict.get('embedder', 'unknown')} and have the "
                    f"same vector length as the new one, so the two could not be told "
                    f"apart. "
                    f"Nothing was cleared. Set the old embedder again to keep using "
                    f"this store."
                )
            return
        if self.late_interaction or length == self._writer_length:
            return
        kept_dim = self._read_store_dim(skip_agent=agent)
        if kept_dim is not None and length != kept_dim:
            scale = 8 if self.binary_quant else 1
            raise StoreModeMismatch(
                f"the embedder returns {length * scale}-dim vectors but other agents' "
                f"rows in vector store {name} are {kept_dim * scale}-dim, so nothing "
                f"was cleared."
            )

    def _begin(self) -> None:
        """Take the write lock, so a check and the write after it are one step."""
        if self._conn.in_transaction:
            self._conn.commit()
        self._conn.execute("BEGIN IMMEDIATE")

    async def begin_reindex(
        self, agent: str, turns: list[tuple[int, str, str | None]] = ()
    ) -> tuple[list[dict], int, str]:
        """Clear ``agent``'s visible rows and move its hidden ones to the embedder
        in use. Returns the rows that stay as ``{"id", "text", "span", "project",
        "hidden"}`` (see :meth:`_rows_that_stay`), how many were cleared, and the
        id of this attempt for :meth:`finish_reindex`.

        Rows that stay are embedded first and only their vector is replaced: id,
        ``valid_to``, metadata and audit stay, so nothing hidden comes back and
        a restore still works. All changes, including the store marker and the
        note that a rebuild is unfinished, are one transaction: if anything
        fails before it, nothing has changed. The caller then adds the archived
        turns again and calls :meth:`finish_reindex`.

        ``turns`` are the agent's archived turns as :meth:`settle_visible` takes
        them. Which of them had no row before the clear is noted with it, for
        :meth:`turns_without_row`.
        """
        length = await self.check_can_replace(agent)
        attempt = uuid.uuid4().hex
        embedded: dict[int, object] = {}
        embedded_pieces: dict[int, list[tuple[int, int, str]]] = {}
        while True:
            for row in self._rows_that_stay(agent):
                if row["id"] in embedded:
                    continue
                vector = await self._embed_row(row["text"])
                if not vector:
                    raise StoreModeMismatch(
                        f"row {row['id']} could not be embedded, so nothing "
                        f"was cleared. Try again."
                    )
                embedded[row["id"]] = vector
                embedded_pieces[row["id"]] = await self._embed_pieces(row["text"], vector)
            self._begin()
            try:
                kept = self._rows_that_stay(agent)
                if any(row["id"] not in embedded for row in kept):
                    self._conn.rollback()  # one was hidden meanwhile
                    continue
                # Again, now that nothing can change: embedding took its time.
                moved = self._moved_elsewhere()
                if moved:
                    self._conn.rollback()
                    break
                self._check_kept_rows(agent, length)
                if self._marker_on_reindex is not None:
                    self._write_meta("mode", self._marker_on_reindex)
                    if length:
                        self._write_meta(f"length:{self._embedder_identity()}", str(length))
                self._conn.executemany(
                    "UPDATE vector_memory SET embedding = ? WHERE id = ?",
                    [(self._encode(embedded[r["id"]])[0], r["id"]) for r in kept],
                )
                for row in kept:
                    self._insert_pieces(row["id"], embedded_pieces.get(row["id"], []))
                self._note_turns_without_row(agent, turns)
                cleared = self._conn.execute(
                    f"DELETE FROM vector_memory WHERE valid_to IS NULL AND {_AGENT_SQL} = ? "
                    "AND id NOT IN (SELECT value FROM json_each(?))",
                    (agent, json.dumps([r["id"] for r in kept])),
                ).rowcount
                self._write_meta(
                    f"reindex:{agent}", json.dumps({"pending": True, "attempt": attempt})
                )
                self._conn.commit()
                break
            except BaseException:
                self._conn.rollback()
                raise
        if moved:
            self._refuse_moved()
            raise StoreModeMismatch(f"{self._reindex_blocked} Nothing was cleared.")
        self._bm25_dirty = True
        self._store_dim = None
        self._spans.clear()
        self._check_store_mode(announce=False)
        self._conn.commit()
        return kept, cleared, attempt

    def _note_turns_without_row(
        self, agent: str, turns: list[tuple[int, str, str | None]]
    ) -> None:
        """Note which ``turns`` have no row, before a reindex clears the rows.

        Also noted: how far ``turns`` goes, and which later turns have a row now,
        because this clear may take it (see :class:`_TurnsWithoutRow`).

        After an interruption the first note stays, with the turns archived since,
        less the turns that have a row by now: the clear took the rows of all others.
        Without one (an older version was interrupted) null is noted: nobody can tell.
        """
        rows = self.rows_of(agent, "TRUE")
        have = {r["span"] for r in rows if r["span"] is not None}
        upto = max((t[0] for t in turns), default=0)
        later: set[int] = set()
        missing: set[int] | None = set()
        if self._rebuild_pending(agent):
            earlier = self.turns_without_row(agent)
            if earlier is None:
                missing = None
            else:
                missing = (earlier.missing | {t[0] for t in turns if t[0] in earlier}) - have
                upto = max(upto, earlier.upto or 0)
                later = set(earlier.later)
        else:
            # A visible row without an archive id stands for one turn of its
            # words, the oldest: such rows are old ones (as in api.reconcile).
            # When it names a project, only for a turn of that project.
            old = Counter(
                (r["text"], r["project"])
                for r in rows if r["span"] is None and not r["hidden"]
            )
            for span, text, project in sorted(turns, key=lambda t: t[0]):
                if span in have:
                    continue
                key = (text, project) if old[text, project] > 0 else (text, None)
                if old[key] > 0:
                    old[key] -= 1
                else:
                    missing.add(span)
        note = None if missing is None else {
            "missing": sorted(missing),
            "upto": upto,
            "later": sorted(span for span in have | later if isinstance(span, int) and span > upto),
        }
        # Not in the marker: that one is read on every add.
        self._write_meta(f"reindex_missing:{agent}", json.dumps(note))

    def _rebuild_pending(self, agent: str) -> bool:
        state = self._read_meta(f"reindex:{agent}")
        return state is not None and json.loads(state)["pending"]

    def turns_without_row(self, agent: str) -> _TurnsWithoutRow | None:
        """The archived turns that had no row when the unfinished reindex of
        ``agent`` cleared the others. None: that is not known, because an older
        version began it."""
        state = json.loads(self._read_meta(f"reindex:{agent}") or '{"pending": false}')
        note = self._read_meta(f"reindex_missing:{agent}")
        if not state["pending"]:
            return _TurnsWithoutRow()
        if not state.get("attempt") or note is None:
            return None  # a note may be left of a rebuild before that one
        note = json.loads(note)
        if note is None:
            return None
        if isinstance(note, list):  # as a build between two releases wrote it
            return _TurnsWithoutRow(note)
        return _TurnsWithoutRow(**note)

    def hidden_words(
        self, agent: str, *, caller: str, rebuild: bool = False, known: bool = True
    ) -> _HiddenWords:
        """What was hidden for ``agent``, for :meth:`add`; see :class:`_HiddenWords`."""
        return _HiddenWords(self._conn, agent, caller, rebuild, known)

    def finish_reindex(self, agent: str, last_span: int, attempt: str | None) -> bool:
        """Record that ``agent``'s turns up to archive id ``last_span`` are in.

        ``attempt`` is the rebuild that ends here, None for one begun by 0.5.152
        or older. False, and nothing is written, when another rebuild began since
        and is not finished: it cleared the rows again. True when it is finished,
        by this call or by another process. Ending it again only ever raises
        ``last_span``: reconcile may have ended it after reading fewer turns.
        """
        self._begin()
        try:
            state = json.loads(self._read_meta(f"reindex:{agent}") or '{"pending": true}')
            ours = state.get("attempt") == attempt
            if state["pending"] and ours:
                self._conn.execute(
                    "DELETE FROM store_meta WHERE key = ?", (f"reindex_missing:{agent}",)
                )
            if ours or not state["pending"]:
                upto = max(last_span, state.get("upto", last_span))
                self._write_meta(f"reindex:{agent}", json.dumps({"pending": False, "upto": upto}))
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        self._repair_state = "on"
        self._report_unfinished(announce=False)
        return ours or not state["pending"]

    def _rows_that_stay(self, agent: str) -> list[dict]:
        """The rows a reindex embeds where they are: every hidden one, and
        visible ones with the text (and project, when it records one) of a
        hidden row that has no archive id. Which archived turn such a hidden row
        belongs to cannot be told from it, so a visible twin is never cleared.
        When an old row of that text records no project, every visible row with
        the text stays, whatever its project. So does a visible row that records
        none; :meth:`settle_visible` then looks up its project.
        """
        rows = self.rows_of(agent, "valid_to IS NOT NULL")
        old = {(r["text"], r["project"]) for r in rows if r["span"] is None}
        if old:
            visible = self.rows_of(
                agent,
                "valid_to IS NULL AND text IN (SELECT value FROM json_each(?))",
                json.dumps(sorted({text for text, _ in old})),
            )
            any_project = {text for text, project in old if project is None}
            any_project |= {r["text"] for r in visible if r["project"] is None}
            rows += [
                r for r in visible
                if r["text"] in any_project or (r["text"], r["project"]) in old
            ]
        return rows

    def settle_visible(self, agent: str, turns: list[tuple[int, str, str | None]]) -> int:
        """Give visible rows without a project theirs back, after a reindex
        cleared the others. Without one, a row is found from every project.

        ``turns`` are the agent's archived turns as ``(archive id, stored text,
        project)``. A row with an archive id gets the project of that turn. One
        without gets a project only when a single one still has a turn of its
        text that no other row stands for. Otherwise nothing says whose it is
        and it is deleted: the caller adds the turns that were certainly not
        hidden again and reports the others. When the hidden row records no
        project either, no turn is certain, and the row stays as it is.

        With the projects known, a visible row whose turn was certainly not
        hidden need not stay either. It is deleted, and the caller adds the turn
        again with its archive id.

        Returns how many rows were deleted.
        """
        self._begin()
        try:
            label, drop = self._settle(self.rows_of(agent, "TRUE"), turns)
            self._conn.executemany(
                "UPDATE vector_memory SET metadata_json = "
                "json_set(metadata_json, '$.project', ?) WHERE id = ?",
                label,
            )
            self._conn.executemany(
                "DELETE FROM vector_memory WHERE id = ?", [(i,) for i in sorted(drop)]
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        self._bm25_dirty = True
        self._spans.clear()
        return len(drop)

    def rows_after_settling(
        self, agent: str, turns: list[tuple[int, str, str | None]]
    ) -> list[dict]:
        """The rows a reindex would keep, for a dry run. Changes nothing."""
        rows = self._rows_that_stay(agent)
        _, drop = self._settle(rows, turns)
        return [r for r in rows if r["id"] not in drop]

    @staticmethod
    def _settle(
        rows: list[dict], turns: list[tuple[int, str, str | None]]
    ) -> tuple[list[tuple[str, int]], set[int]]:
        """What :meth:`settle_visible` does to ``rows``: ``(project, row id)``
        pairs to write, and the ids to delete. Sets the projects in ``rows``.
        """
        # api._hidden_turns makes the same row-vs-turn count; change one, look at the other.
        old = [r for r in rows if r["span"] is None]
        hidden = {(r["text"], r["project"]) for r in old if r["hidden"]}
        texts = {text for text, _ in hidden}
        known = {r["span"] for r in rows}
        project_of = {span: project for span, _, project in turns}
        # Turns per text and project that no labelled row stands for.
        left: dict[str, Counter] = {text: Counter() for text in texts}
        for span, text, project in turns:
            if text in texts and span not in known:
                left[text][project] += 1
        for r in old:
            if r["text"] in texts and r["project"] is not None:
                left[r["text"]][r["project"]] -= 1
        label: list[tuple[str, int]] = []
        drop: set[int] = set()
        for r in rows:
            if r["hidden"] or r["project"] is not None or r["text"] not in texts:
                continue
            if r["span"] is not None:
                r["project"] = project_of.get(r["span"])
            else:
                possible = list(+left[r["text"]])
                if len(possible) != 1:
                    if (r["text"], None) not in hidden:
                        drop.add(r["id"])
                    continue
                r["project"] = possible[0]
                left[r["text"]][possible[0]] -= 1
            if r["project"] is not None:
                label.append((r["project"], r["id"]))
        # The turns :func:`taosmd.api._hidden_turns` will not hold back.
        old = [r for r in old if r["id"] not in drop]
        together = {r["text"] for r in old if r["project"] is None}
        drop |= {
            r["id"] for r in old
            if not r["hidden"] and r["text"] in texts and r["text"] not in together
            and (r["text"], r["project"]) not in hidden
        }
        return label, drop

    def rows_of(self, agent: str, where: str, *params) -> list[dict]:
        out = []
        for row in self._conn.execute(
            "SELECT id, text, metadata_json, valid_to FROM vector_memory "
            f"WHERE {where} AND {_AGENT_SQL} = ? ORDER BY id",
            (*params, agent),
        ):
            meta = json.loads(row["metadata_json"])
            out.append({
                "id": row["id"],
                "text": row["text"],
                "span": meta.get("archive_span_id"),
                "project": meta.get("project") or None,
                "hidden": row["valid_to"] is not None,
            })
        return out

    def hidden_archive_ids(self, now: float | None = None) -> frozenset[int]:
        """Archive ids of the turns that recall must not show: every row made from
        them is hidden or past its ``forget_after``. A hidden row of an early
        version records no archive id, so its turn is not in here.
        """
        now = time.time() if now is None else now
        return self._read_hides().at(now)

    def visible_rows_from(self, archive_ids) -> list[tuple[int, int]]:
        """``(row id, archive id)`` of every row made from these turns that is not
        hidden. One past its ``forget_after`` is in here: nothing has hidden it yet."""
        return self._read_hides().visible_from(archive_ids)

    def _read_hides(self) -> _RowHides:
        # Rows of an open transaction can still be taken back: never remember them.
        hides = _RowHides() if self._conn.in_transaction else self._row_hides
        hides.refresh(self._conn)
        return hides

    def archived_rows(self, agent: str, *, fresh: bool = False) -> dict[int, int]:
        """``{archive span id: row id}`` for ``agent``, hidden rows included.

        ``fresh`` reads every row again: one deleted on this connection is
        otherwise still listed, because ``data_version`` does not show that.
        """
        self._changed_elsewhere()
        if fresh:
            self._spans.pop(agent, None)
        last, spans = self._spans.get(agent, (0, {}))
        for row_id, span in self._conn.execute(
            "SELECT id, json_extract(metadata_json, '$.archive_span_id') "
            f"FROM vector_memory WHERE id > ? AND {_AGENT_SQL} = ? ORDER BY id",
            (last, agent),
        ):
            last = row_id
            if span is not None:
                spans[span] = row_id
        self._spans[agent] = (last, spans)
        return spans

    def rows_from_now(self, agent: str, scanned: list[dict] | None = None) -> _RowsFromNow:
        """What is added for ``agent`` from now on, or since its rows were read
        as ``scanned``; see :meth:`add`."""
        return _RowsFromNow(self._conn, agent, scanned)

    def _row_of_rebuilt_turn(self, metadata: dict) -> int | None:
        """The row that already holds this archived turn, if a reindex added it.

        A turn is archived first and embedded after. A reindex in between reads
        it from the archive and adds it, and the first writer must then not add
        it a second time.
        """
        agent, span = metadata.get("agent"), metadata.get("archive_span_id")
        if agent is None or not isinstance(span, int):
            return None
        state = self._read_meta(f"reindex:{agent}")
        if state is None:
            return None
        state = json.loads(state)
        if not state["pending"] and span > state["upto"]:
            return None
        row_id = self.archived_rows(agent).get(span)
        if row_id is not None and not self._conn.execute(
            "SELECT 1 FROM vector_memory WHERE id = ?", (row_id,)
        ).fetchone():
            row_id = self.archived_rows(agent, fresh=True).get(span)
        return row_id

    def _claim_store(self, length: int) -> None:
        """Take an empty store for this embedder, and check that a vector of
        ``length`` may be written. Runs inside the write transaction."""
        if self._marker_on_write and not self._has_rows():
            self._write_meta("mode", self._store_mode_signature())
        if not self.late_interaction:
            self._require_store_dim(length)

    async def _embed_row(self, text: str):
        if self.late_interaction:
            return await self.embed_tokens(text, task="search_document")
        return await self.embed(text, task="search_document")

    def _encode(self, vector) -> tuple[str, int]:
        """A vector as this store keeps it, and its length in stored units."""
        if self.late_interaction:
            # The full token matrix (seq_len x dim) as a base64 float16 blob:
            # large (a matrix per memory, not one vector), but that's the point
            # of the MaxSim probe. The shape is recovered on read as
            # nbytes/(self._token_dim*2) tokens x self._token_dim.
            blob = np.asarray(vector, dtype=np.float16).tobytes()
            return base64.b64encode(blob).decode("ascii"), 0
        if self.binary_quant:
            # Only the packed sign bits (1 bit/dim, 32x smaller): the
            # full-precision floats are intentionally discarded, that footprint
            # saving is the point of the mode.
            packed = pack_sign_bits(vector)
            return packed, len(base64.b64decode(packed))
        if self._store_is_legacy():
            # Legacy JSON store: keep writing JSON so 0.4.x can still read it.
            return json.dumps(vector), len(vector)
        arr = np.asarray(vector, dtype="<f4")
        return base64.b64encode(arr.tobytes()).decode("ascii"), len(vector)

    def _pieces_enabled(self) -> bool:
        return self._long_text_pieces and not self.late_interaction

    async def _embed_pieces(self, text: str, row_vector) -> list[tuple[int, int, str]]:
        if not self._pieces_enabled():
            return []
        spans = later_pieces(text)
        if not spans:
            return []
        row_len = self._encode(row_vector)[1]
        pieces: list[tuple[int, int, str]] = []
        for start, end in spans:
            vector = await self.embed(text[start:end], task="search_document")
            if not vector:
                logger.warning(
                    "long_text_pieces: could not embed %d pieces for a message; storing the row without pieces",
                    len(spans),
                )
                return []
            enc, length = self._encode(vector)
            if length != row_len:
                logger.warning(
                    "long_text_pieces: could not embed %d pieces for a message; storing the row without pieces",
                    len(spans),
                )
                return []
            pieces.append((start, end, enc))
        return pieces

    def _insert_pieces(self, row_id: int, pieces: list[tuple[int, int, str]]) -> None:
        if not pieces:
            return
        self._conn.executemany(
            "INSERT INTO vector_pieces (row_id, start_at, end_at, embedding) VALUES (?, ?, ?, ?)",
            [(row_id, start, end, emb) for start, end, emb in pieces],
        )

    async def add(
        self,
        text: str,
        metadata: dict | None = None,
        *,
        since: _RowsFromNow | None = None,
        hides: _HiddenWords | None = None,
        archived_at: float | None = None,
    ) -> int:
        """Add a text passage with its embedding. Returns row ID.

        Raises StoreModeMismatch, writing nothing, if the vector's length
        differs from the vectors already stored and is not the length of the
        recorded embedder (not checked for late-interaction stores), or if
        another process moved the store to another embedder (with
        ``degrade_on_mismatch`` that turns vectors off instead). Returns -1
        while vectors are disabled or the text could not be embedded, and the
        existing row's id for an archived turn that a reindex already added.

        Embedding takes time, and another process may add the same archived turn
        meanwhile. Pass ``since`` (:meth:`rows_from_now`, taken before the turn
        was archived or was found without a row) and that row's id is returned
        instead of adding a second one. When ``since`` was made from a scan, -1
        is returned instead, also when the scan no longer holds for this text:
        any other result is then a row this call added.

        ``hides`` (:meth:`hidden_words`) is for a turn that was archived at
        ``archived_at`` and lost its row. If its words were hidden since, the
        row is written hidden, in the same way, with an audit row, and its id is
        also in ``hides.added``. While a reindex is unfinished only the reindex
        does that: for others nothing is written, ``hides.left`` goes up and -1
        is returned.
        """
        if self.vectors_disabled:
            return -1
        # Redact secrets before storage
        from .secret_filter import redact_secrets

        words = {text}
        text, _ = redact_secrets(text)
        words.add(text)
        metadata = metadata or {}

        vector = await self._embed_row(text)
        self._embedder_answers = bool(vector)
        if not vector:
            return -1
        pieces = await self._embed_pieces(text, vector)

        # What was hidden is read without the lock, because it can be many rows.
        # With hides coming in all the time, the last try reads them under it.
        for _ in range(_HiddenWords.TRIES if hides is not None else 0):
            if not hides.outdated():
                break
            hides.refresh()
        self._begin()
        try:
            if self._moved_elsewhere():
                self._conn.rollback()
                self._refuse_moved()
                return -1
            existing = self._row_of_rebuilt_turn(metadata)
            if existing is None and since is not None:
                existing = since.row_of(metadata.get("archive_span_id"))
                if existing is None and since.scanned and since.changed(text):
                    existing = -1
            if existing is not None:
                self._conn.rollback()
                return -1 if since is not None and since.scanned else existing
            hide = None
            if hides is not None:
                if hides.outdated():
                    hides.refresh()
                hide = hides.match(words, metadata, archived_at)
                if hide is not None and not hides.rebuild and self._rebuild_pending(
                    metadata.get("agent")
                ):
                    self._conn.rollback()
                    hides.left += 1
                    return -1
            if hide is not None:
                metadata = {**metadata, _COPIED_HIDE: {"row": hide["row"], "at": hide["at"]}}
                if hide["marker"]:
                    metadata["hidden_by"] = hide["marker"]
            encoded, encoded_len = self._encode(vector)
            self._claim_store(0 if self.late_interaction else encoded_len)
            cursor = self._conn.execute(
                "INSERT INTO vector_memory (text, embedding, metadata_json, created_at, valid_to) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    text, encoded, json.dumps(metadata), time.time(),
                    hide and hide["valid_to"],
                ),
            )
            row_id = cursor.lastrowid
            self._insert_pieces(row_id, pieces)
            if hide is not None:
                self._audit(
                    row_id, "same words hidden", str(hide["row"]),
                    hides.caller, time.time(),
                )
                hides.wrote(row_id, text, metadata, hide["valid_to"])
            self._conn.commit()
            if hide is not None:
                hides.added.add(row_id)
        except BaseException as exc:
            self._conn.rollback()
            if isinstance(exc, StoreModeMismatch):
                self._write_refused = True
            raise
        self._write_refused = False
        if self._marker_on_write:
            self._marker_on_write = False
            self._seen_conflict = {}  # the marker names this embedder now
        self._bm25_dirty = True  # corpus changed; invalidate BM25 cache
        return row_id

    def _load_active_rows(
        self,
        project: str | None = None,
        search_agents: list[str] | None = None,
        now: float | None = None,
        include_expired: bool = False,
        session_ids: set | None = None,
    ):
        """Fetch active (non-superseded) rows, scoped by project/agent.

        Untagged rows are kept by both filters so pre-project / standalone
        memory is never hidden. Shared by the semantic and BM25-only paths so
        scoping rules cannot drift between them.

        TTL filter: rows whose metadata ``forget_after`` is a number and is
        less than ``now`` are excluded from retrieval exactly like superseded
        rows. The raw row is never deleted (zero-loss); only recall hides it.
        Non-numeric or missing ``forget_after`` values are silently ignored so
        existing memories are never affected. ``now`` defaults to
        ``time.time()``; pass an explicit float in tests to control the clock.

        ``include_expired=True`` skips the TTL filter only: superseded rows
        (``valid_to`` set) stay excluded, but rows hidden purely because their
        ``forget_after`` has passed are returned. Batch dedupe uses this so an
        expired-but-still-present id is not re-ingested (see
        ``existing_source_ids``). Recall paths never pass it.
        """
        if now is None:
            now = time.time()

        rows = self._conn.execute(
            "SELECT id, text, embedding, metadata_json, created_at FROM vector_memory "
            "WHERE valid_to IS NULL"
        ).fetchall()

        filtered = []
        agent_set = set(search_agents) if search_agents else None
        for row in rows:
            try:
                meta = json.loads(row["metadata_json"])
            except (json.JSONDecodeError, TypeError):
                meta = {}

            # TTL filter: if forget_after is a valid number and has passed,
            # exclude the row from active recall. Non-numeric values are
            # ignored (row stays visible) with a debug log so bad metadata
            # never silently hides memories.
            #
            # Read forget_after from both the top level and the nested user
            # metadata dict: single ``ingest`` / low-level ``add`` stamp it
            # flat, while ``ingest_batch`` (and reconcile-repaired batch rows)
            # nest the caller's per-item metadata under ``meta["metadata"]``.
            # Tolerating both shapes makes forget_after expire identically no
            # matter which ingest path wrote the row. Top level wins if set.
            if not include_expired and _expired(meta, now, row["id"]):
                continue

            if session_ids is not None:
                sid = meta.get("session_id")
                if not isinstance(sid, (str, int)) or sid not in session_ids:
                    continue

            if project is not None or search_agents is not None:
                # Project filter: skip rows positively tagged with a different
                # project. Untagged (pre-project) rows are kept so existing
                # standalone memory is never hidden.
                row_project = meta.get("project")
                if (
                    project is not None
                    and row_project is not None
                    and row_project != project
                ):
                    continue
                # Agent filter: skip rows positively tagged with an out-of-scope
                # agent. Untagged rows are kept (preserves standalone behaviour).
                row_agent = meta.get("agent")
                if (
                    agent_set is not None
                    and row_agent is not None
                    and row_agent not in agent_set
                ):
                    continue

            filtered.append(row)
        return filtered

    def get_session_rows(
        self,
        session_ids,
        *,
        project: str | None = None,
        search_agents: list[str] | None = None,
    ) -> list[dict]:
        """Active rows that belong to any of ``session_ids``, scoped like search.

        Goes through :meth:`_load_active_rows`, so project, agent, TTL and
        supersede rules are exactly the ones recall applies. Rows written
        before sessions were recorded carry no ``session_id`` and never match.
        Returns ``{"id", "text", "metadata", "created_at"}`` dicts.
        """
        ids = set(session_ids)
        if not ids:
            return []
        # upgrade-path: this scans every active row (the same full scan search
        # does); index session_id if stores with many sessions make it slow.
        out = []
        for row in self._load_active_rows(
            project=project, search_agents=search_agents, session_ids=ids
        ):
            try:
                meta = json.loads(row["metadata_json"])
            except (json.JSONDecodeError, TypeError):
                continue
            out.append(
                {
                    "id": row["id"],
                    "text": row["text"],
                    "metadata": meta,
                    "created_at": row["created_at"],
                }
            )
        return out

    def existing_source_ids(self, agent: str | None = None) -> set[str]:
        """Return the user-metadata ``source_id`` values already stored.

        Backs idempotent re-imports over ``POST /ingest/batch`` (#25): items
        whose ``id`` is already present are skipped instead of duplicated.
        Rows tagged with a different agent are excluded when ``agent`` is set;
        untagged rows are included, matching the search-scoping rules.

        Dedup must consider every physically-present row, including rows whose
        ``forget_after`` has passed (``include_expired=True``): a TTL-expired
        row is only hidden from recall, it still exists on disk, so re-ingesting
        its id would write a second archive/vector row every re-POST (zero-loss
        violation). Superseded rows (``valid_to`` set) are genuinely removed and
        stay excluded, so re-importing intentionally-cleared content re-adds it.
        """
        out: set[str] = set()
        for row in self._load_active_rows(
            search_agents=[agent] if agent else None, include_expired=True
        ):
            try:
                meta = json.loads(row["metadata_json"])
            except (json.JSONDecodeError, TypeError):
                continue
            inner = meta.get("metadata")
            sid = meta.get("source_id")
            if sid is None:
                sid = inner.get("source_id") if isinstance(inner, dict) else None
            if sid:
                out.add(str(sid))
        return out

    def find_row_by_source_id(
        self,
        source_id: str,
        agent: str | None = None,
        project: str | None = None,
    ) -> dict | None:
        """Find the existing vector row carrying ``source_id`` in its metadata.

        The dedup key is (agent, project, source_id): the same source_id on two
        different shelves (or projects) is two different turns. Rows tagged with
        a different agent are excluded; untagged rows are included when agent is
        None. Every physically-present row is considered (include_expired),
        mirroring existing_source_ids(): a TTL-expired row still exists on disk.

        Returns ``{"id", "text", "metadata", "created_at", "archive_span_id"}``
        for the matching row, or None when nothing is stored under that key.
        The archive_span_id links back to the row's archive index id (single
        ingest and ingest_batch both stamp it on the vector metadata).
        """
        for row in self._load_active_rows(
            search_agents=[agent] if agent else None, include_expired=True
        ):
            try:
                meta = json.loads(row["metadata_json"])
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(meta, dict):
                continue
            sid = meta.get("source_id")
            if sid is None:
                inner = meta.get("metadata")
                sid = inner.get("source_id") if isinstance(inner, dict) else None
            if sid is None or str(sid) != source_id:
                continue
            if meta.get("project") != project:
                continue
            return {
                "id": row["id"],
                "text": row["text"],
                "metadata": meta,
                "created_at": row["created_at"],
                "archive_span_id": meta.get("archive_span_id"),
            }
        return None

    async def search_bm25(
        self,
        query: str,
        limit: int = 5,
        project: str | None = None,
        search_agents: list[str] | None = None,
    ) -> list[dict]:
        """BM25-only retrieval: no query embedding, no semantic scoring.

        The fast path for short-form keyword search (the #25 user-memory
        contract: search-as-you-type, sub-300ms SLA). Uses bm25s when
        installed (same index parameters as the bm25_rrf fusion path, cached
        in ``_bm25_cache``); otherwise falls back to a dependency-free Okapi
        BM25 with identical k1/b. ``similarity`` carries the sigmoid-normalised
        BM25 score so it reads in the same 0-1 confidence range as cosine
        hits. Rows with zero term overlap are dropped rather than padded in.
        """
        if not query:
            return []
        rows = self._load_active_rows(project=project, search_agents=search_agents)
        if not rows:
            return []

        ids = [row["id"] for row in rows]
        texts = [row["text"] for row in rows]
        metas = [row["metadata_json"] for row in rows]
        created = [row["created_at"] for row in rows]

        ranked = self._bm25_rank(query, texts)

        from taosmd.utils.scoring import get_bm25_params, normalize_bm25

        midpoint, steepness = get_bm25_params(query)

        out = []
        for idx, raw in ranked:
            if len(out) >= limit:
                break
            if raw <= 0.0:
                break  # ranked is best-first; everything after has no overlap
            try:
                meta = json.loads(metas[idx])
            except (json.JSONDecodeError, TypeError):
                meta = {}
            out.append(
                {
                    "id": ids[idx],
                    "text": texts[idx],
                    "bm25_score": round(float(raw), 4),
                    "similarity": round(
                        normalize_bm25(float(raw), midpoint, steepness), 4
                    ),
                    "metadata": meta,
                    "created_at": created[idx],
                }
            )
        return out

    def _bm25_rank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        """Rank ``texts`` against ``query`` by BM25; best-first (index, score).

        bm25s path reuses the same cache discipline as the fusion modes:
        keyed entry holding (retriever, texts) so any corpus or scope change
        forces a rebuild.
        """
        try:
            import bm25s

            cache_key = "bm25_only"
            cached = self._bm25_cache.get(cache_key)
            if self._bm25_dirty or cached is None or cached[1] != texts:
                corpus_tokens = bm25s.tokenize(texts, stopwords=None, stemmer=None)
                retriever = bm25s.BM25(k1=1.5, b=0.75)
                retriever.index(corpus_tokens)
                self._bm25_cache[cache_key] = (retriever, texts)
                self._bm25_dirty = False
            else:
                retriever = cached[0]
            query_tokens = bm25s.tokenize([query], stopwords=None, stemmer=None)
            k = len(texts)
            indices, scores = retriever.retrieve(query_tokens, k=k)
            return [(int(indices[0][r]), float(scores[0][r])) for r in range(k)]
        except ImportError:
            logger.warning(
                "bm25s not installed; using pure-Python BM25 fallback "
                "(pip install bm25s for the fast path)"
            )
            return _bm25_python_rank(query, texts)

    async def search(
        self,
        query: str,
        limit: int = 5,
        hybrid: bool = True,
        fusion: str = "boost",
        project: str | None = None,
        search_agents: list[str] | None = None,
    ) -> list[dict]:
        """Semantic search with optional hybrid fusion.

        Fusion modes:
          "rrf":             RRF over (semantic ranks, keyword-presence-
                              heuristic ranks). Legacy "hybrid" path.
          "bm25_rrf":        RRF over (semantic ranks, proper BM25 ranks).
                              Industrial BM25 (IDF + TF saturation + length
                              norm via bm25s) on raw text.
          "bm25_lemma_rrf": Same as bm25_rrf but BM25 indexes and queries
                              run on spaCy-lemmatised text (handles
                              meetings/meeting, attending/attend etc.).
                              ~+50 ms/query for spaCy on top of BM25.
                              Falls back to bm25_rrf if spaCy unavailable.
          "mem0_additive":   Mem0-style additive scoring instead of RRF.
                              (semantic + sigmoid-normalised BM25 lemma) / 2.
                              Adaptive sigmoid params from query length.
                              Keeps signal magnitudes calibrated rather than
                              flattening to ranks.
          "boost":           Legacy additive keyword boost.
          "none":            Pure semantic cosine similarity.

        When hybrid=False, fusion mode is ignored and pure semantic is used.

        Args:
            project: When set, only return memories tagged with this project.
            search_agents: When set (with project), only return memories from
                these agent names within the project. Enables cross-agent reads.
        """
        if self.vectors_disabled:
            return await self.search_bm25(
                query, limit=limit, project=project, search_agents=search_agents
            )
        query_emb = await self.embed(query, task="search_query")
        if query.strip():
            self._embedder_answers = bool(query_emb)
        if not query_emb:
            return []
        if self._moved_elsewhere():
            self._refuse_moved()
            return await self.search_bm25(
                query, limit=limit, project=project, search_agents=search_agents
            )

        # Extract meaningful keywords from query (3+ chars, not stop words)
        stop = {
            "the",
            "what",
            "how",
            "did",
            "does",
            "was",
            "were",
            "are",
            "is",
            "my",
            "your",
            "for",
            "and",
            "but",
            "not",
            "with",
            "this",
            "that",
            "from",
            "have",
            "has",
            "had",
            "been",
            "can",
            "will",
            "would",
            "when",
            "where",
            "which",
            "who",
            "whom",
            "many",
            "much",
            "long",
        }
        keywords = [
            w.lower().strip("?.,!")
            for w in query.split()
            if len(w) > 2 and w.lower() not in stop
        ]

        # Load all *active* embeddings and compute similarity. Superseded rows
        # (valid_to IS NOT NULL) are soft-hidden from recall, mirroring the
        # KG's active-triple filter, but the raw row is never deleted, so
        # zero-loss is preserved. This active filter covers every scoring path
        # below (cosine, binary-quant, and the pure-Python fallback) because
        # they all consume this single row set. No behaviour change when
        # nothing has been superseded.
        rows = self._load_active_rows(project=project, search_agents=search_agents)

        if not rows:
            return []

        try:
            import numpy as np

            # Parse all stored embeddings. In binary-quant mode the column holds
            # base64 packed sign bits; in late-interaction mode it holds a base64
            # float16 token matrix (decoded to a seq_len x _token_dim float32 array); in
            # dense mode it holds base64 little-endian float32 (new) or JSON float list (legacy).
            ids = []
            texts = []
            metas = []
            created = []
            emb_list = []
            for row in rows:
                try:
                    raw = row["embedding"]
                    if self.late_interaction:
                        blob = base64.b64decode(raw)
                        emb = (
                            np.frombuffer(blob, dtype=np.float16)
                            .reshape(-1, self._token_dim)
                            .astype(np.float32)
                        )
                        emb = emb if emb.size else None
                    elif self.binary_quant:
                        emb = base64.b64decode(raw)
                    else:
                        # Dense store: JSON float list (legacy) or base64 float32.
                        # A row that cannot be read is skipped, never raised on.
                        emb, why = self._read_dense_row(raw)
                        if emb is None:
                            self._note_bad_row(row["id"], why)
                            continue
                    if emb is not None and len(emb):
                        ids.append(row["id"])
                        texts.append(row["text"])
                        metas.append(row["metadata_json"])
                        created.append(row["created_at"])
                        emb_list.append(emb)
                except (
                    json.JSONDecodeError,
                    TypeError,
                    ValueError,
                    base64.binascii.Error,
                ):
                    continue

            if not (self.late_interaction or self.binary_quant) and emb_list:
                keep = self._rows_matching_store_dim([len(e) for e in emb_list], ids)
                if len(keep) != len(emb_list):
                    ids = [ids[i] for i in keep]
                    texts = [texts[i] for i in keep]
                    metas = [metas[i] for i in keep]
                    created = [created[i] for i in keep]
                    emb_list = [emb_list[i] for i in keep]

            if not emb_list:
                return []

            if self.binary_quant:
                # Hamming similarity over packed sign bits. similarity =
                # 1 - popcount(query_bits XOR doc_bits) / dim, which is bit-for-bit
                # identical to the sign-agreement score ((eb·qb)/dim + 1)/2 the
                # recall-neutral LoCoMo-1540 result was measured on; packing only
                # changes storage/speed, not ranking (see docs/benchmarks.md).
                dim = len(query_emb)
                query_bits = np.packbits(np.asarray(query_emb, dtype=np.float32) >= 0.0)
                doc_bits = np.frombuffer(b"".join(emb_list), dtype=np.uint8).reshape(
                    len(emb_list), -1
                )
                xor = np.bitwise_xor(doc_bits, query_bits[None, :])
                hamming = np.unpackbits(xor, axis=1).sum(axis=1).astype(np.float32)
                similarities = 1.0 - hamming / dim
            elif self.late_interaction:
                # ColBERT-style MaxSim over MiniLM token vectors. The query is
                # embedded once to its token matrix (Q x 384); each stored doc is
                # a token matrix (M_d x 384). All vectors are L2-normalised so the
                # dot product is cosine. Per doc:
                #   MaxSim_d = mean_q( max_t( q_t . d_t ) )
                # i.e. each query token matches its single best doc token, then
                # average over query tokens. emb_list holds the doc matrices in
                # the same order as ids/texts/metas, so similarities aligns 1:1.
                qmat = np.asarray(
                    await self.embed_tokens(query, task="search_query"),
                    dtype=np.float32,
                )
                maxsims = np.empty(len(emb_list), dtype=np.float32)
                for i, dmat in enumerate(emb_list):
                    sim_matrix = qmat @ dmat.T  # (Q, M_d)
                    maxsims[i] = sim_matrix.max(axis=1).mean()
                similarities = maxsims
            else:
                # Batch cosine similarity with numpy
                query_vec = np.array(query_emb, dtype=np.float32)
                emb_matrix = np.array(emb_list, dtype=np.float32)
                # Normalise
                query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-8)
                emb_norms = emb_matrix / (
                    np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-8
                )
                # Dot product = cosine similarity (both normalised)
                similarities = emb_norms @ query_norm

            # Long-text pieces: score every piece of every active row in one
            # query (never one per row), exactly like its row, and for each
            # message keep the highest of the row score and its piece scores.
            # Only rows from _load_active_rows are in `ids`, so a piece of a
            # superseded or scoped-out message is never scored or returned.
            matched_span_at: dict[int, list[int]] = {}
            pieces = []
            index_of = {row_id: i for i, row_id in enumerate(ids)}
            for row_id, start, end, raw in self._read_pieces(ids):
                why = ""
                if self.binary_quant:
                    try:
                        emb = np.frombuffer(base64.b64decode(raw, validate=True), dtype=np.uint8)
                    except (TypeError, ValueError):
                        emb, why = None, "bad base64"
                    wanted = query_bits.size
                else:
                    emb, why = self._read_dense_row(raw)
                    wanted = len(query_emb)
                if emb is not None and len(emb) != wanted:
                    emb, why = None, f"wrong length {len(emb)}"
                elif emb is not None and not np.isfinite(emb).all():
                    emb, why = None, "a value that is not a number"
                if emb is None:
                    self._note_bad_row(row_id, f"piece {start}-{end}: {why}")
                    continue
                pieces.append((index_of[row_id], start, end, emb))
            if pieces:
                if self.binary_quant:
                    xor = np.bitwise_xor(np.array([p[3] for p in pieces]), query_bits[None, :])
                    piece_sims = 1.0 - np.unpackbits(xor, axis=1).sum(axis=1).astype(np.float32) / dim
                else:
                    mat = np.array([p[3] for p in pieces], dtype=np.float32)
                    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
                    piece_sims = mat @ query_norm
                for (i, start, end, _), sim in zip(pieces, piece_sims):
                    if sim > similarities[i]:
                        similarities[i] = sim
                        matched_span_at[i] = [start, end]

            if (
                hybrid
                and keywords
                and fusion in ("rrf", "bm25_rrf", "bm25_lemma_rrf", "mem0_additive")
            ):
                rrf_k = 60
                n = len(ids)
                semantic_ranks = np.argsort(np.argsort(-similarities))  # rank 0 = best

                if fusion in ("bm25_rrf", "bm25_lemma_rrf", "mem0_additive"):
                    # Proper BM25. bm25s tokenises by lowercasing + splitting
                    # on non-word characters; we skip stemming because spaCy
                    # lemmatisation (when fusion in {bm25_lemma_rrf,
                    # mem0_additive}) does the same job better.
                    # Set up texts/query first; lemmatization import may raise
                    # ImportError which should propagate (not be caught by the
                    # bm25s fallback).
                    if fusion in ("bm25_lemma_rrf", "mem0_additive"):
                        from taosmd.utils.lemmatization import lemmatize_for_bm25

                        bm25_texts = [lemmatize_for_bm25(t) for t in texts]
                        bm25_query = lemmatize_for_bm25(query)
                    else:
                        bm25_texts = texts
                        bm25_query = query
                    # Now try bm25s; on ImportError fall back to pure-Python BM25.
                    try:
                        import bm25s
                    except ImportError:
                        logger.warning(
                            "bm25s not installed; using pure-Python BM25 fallback "
                            "(pip install bm25s for the fast path)"
                        )
                        ranked = _bm25_python_rank(bm25_query, bm25_texts)
                        keyword_ranks = np.empty(n, dtype=np.int64)
                        for rank, (idx, _) in enumerate(ranked):
                            keyword_ranks[idx] = rank
                        bm25_raw_per_idx = np.zeros(n, dtype=np.float32)
                        for idx, score in ranked:
                            bm25_raw_per_idx[idx] = float(score)
                    else:
                        # Build / reuse cached BM25 index for this fusion mode.
                        # The cache is keyed by fusion mode and valid while the
                        # active corpus is unchanged (_bm25_dirty is False).
                        # Each entry is (retriever, bm25_texts_used) so a
                        # corpus change (add / supersede) forces a full rebuild.
                        cache_key = fusion
                        cached = self._bm25_cache.get(cache_key)
                        if (
                            self._bm25_dirty
                            or cached is None
                            or cached[1] != bm25_texts
                        ):
                            corpus_tokens = bm25s.tokenize(
                                bm25_texts, stopwords=None, stemmer=None
                            )
                            retriever = bm25s.BM25(k1=1.5, b=0.75)
                            retriever.index(corpus_tokens)
                            self._bm25_cache[cache_key] = (retriever, bm25_texts)
                            self._bm25_dirty = False
                        else:
                            retriever = cached[0]
                        query_tokens = bm25s.tokenize(
                            [bm25_query], stopwords=None, stemmer=None
                        )
                        bm25_indices, bm25_raw = retriever.retrieve(query_tokens, k=n)
                        # ranks for RRF
                        keyword_ranks = np.empty(n, dtype=np.int64)
                        for rank, idx in enumerate(bm25_indices[0]):
                            keyword_ranks[idx] = rank
                        # raw bm25 score per index, for additive scoring
                        bm25_raw_per_idx = np.zeros(n, dtype=np.float32)
                        for rank, idx in enumerate(bm25_indices[0]):
                            bm25_raw_per_idx[idx] = float(bm25_raw[0, rank])
                else:
                    # Legacy substring-presence heuristic (fusion == "rrf").
                    keyword_scores = np.zeros(n, dtype=np.float32)
                    for i, text in enumerate(texts):
                        text_lower = text.lower()
                        keyword_scores[i] = sum(
                            1 for kw in keywords if kw in text_lower
                        ) / max(len(keywords), 1)
                    keyword_ranks = np.argsort(np.argsort(-keyword_scores))
                    bm25_raw_per_idx = None

                if fusion == "mem0_additive":
                    # Mem0-style additive scoring: sigmoid-normalise BM25 to
                    # [0, 1], add to semantic similarity, divide by 2 for
                    # max_possible=2 (no entity boost in this base impl).
                    # Threshold-gates on semantic >= 0.0 (i.e. always; we
                    # over-fetch and let the reranker handle low-similarity).
                    from taosmd.utils.scoring import get_bm25_params, normalize_bm25

                    midpoint, steepness = get_bm25_params(
                        query,
                        lemmatized=lemmatize_for_bm25(query)
                        if fusion in ("bm25_lemma_rrf", "mem0_additive")
                        else None,
                    )
                    bm25_norm = np.array(
                        [
                            normalize_bm25(float(s), midpoint, steepness)
                            for s in bm25_raw_per_idx
                        ],
                        dtype=np.float32,
                    )
                    additive_scores = (similarities + bm25_norm) / 2.0
                    top_indices = np.argsort(additive_scores)[::-1][:limit]
                    hits = []
                    for i in top_indices:
                        hit = {
                            "id": ids[i],
                            "text": texts[i],
                            "similarity": round(float(similarities[i]), 4),
                            "rrf_score": round(float(additive_scores[i]), 6),
                            "metadata": json.loads(metas[i]),
                            "created_at": created[i],
                        }
                        span = matched_span_at.get(i)
                        if span is not None:
                            hit["matched_span"] = span
                        hits.append(hit)
                    return hits

                # RRF fusion (default for rrf, bm25_rrf, bm25_lemma_rrf)
                rrf_scores = (1.0 / (rrf_k + semantic_ranks)) + (
                    1.0 / (rrf_k + keyword_ranks)
                )
                top_indices = np.argsort(rrf_scores)[::-1][:limit]
                hits = []
                for i in top_indices:
                    hit = {
                        "id": ids[i],
                        "text": texts[i],
                        "similarity": round(float(similarities[i]), 4),
                        "rrf_score": round(float(rrf_scores[i]), 6),
                        "metadata": json.loads(metas[i]),
                        "created_at": created[i],
                    }
                    span = matched_span_at.get(i)
                    if span is not None:
                        hit["matched_span"] = span
                    hits.append(hit)
                return hits

            elif hybrid and keywords and fusion == "boost":
                # Legacy additive keyword boost
                for i, text in enumerate(texts):
                    text_lower = text.lower()
                    keyword_hits = sum(1 for kw in keywords if kw in text_lower)
                    boost = keyword_hits / len(keywords) * 0.3
                    similarities[i] = min(1.0, similarities[i] + boost)

            # Pure semantic or boost mode; sort by similarity
            top_indices = np.argsort(similarities)[::-1][:limit]

            hits = []
            for i in top_indices:
                hit = {
                    "id": ids[i],
                    "text": texts[i],
                    "similarity": round(float(similarities[i]), 4),
                    "metadata": json.loads(metas[i]),
                    "created_at": created[i],
                }
                span = matched_span_at.get(i)
                if span is not None:
                    hit["matched_span"] = span
                hits.append(hit)
            return hits
        except ImportError:
            # Fallback to Python loop if numpy not available. Binary-quant needs
            # numpy (packbits/popcount) and stores non-JSON bit blobs, so it has
            # no meaningful pure-Python path.
            # Check if the ImportError is actually about numpy (not bm25s or
            # lemmatization). If numpy is importable, re-raise the original error.
            try:
                import numpy  # noqa: F401
            except ImportError:
                pass
            else:
                raise
            if self.binary_quant:
                raise RuntimeError(
                    "binary_quant=True requires numpy for packed-bit search"
                )
            if self.late_interaction:
                raise RuntimeError("late_interaction requires numpy")
            parsed = []
            for row in rows:
                emb, why = self._read_dense_row(row["embedding"], use_numpy=False)
                if emb is None:
                    self._note_bad_row(row["id"], why)
                    continue
                parsed.append((row, emb))
            keep = self._rows_matching_store_dim(
                [len(e) for _, e in parsed], [r["id"] for r, _ in parsed]
            )
            keep_ids = {parsed[i][0]["id"] for i in keep}
            row_sim = {}
            for i in keep:
                row, emb = parsed[i]
                row_sim[row["id"]] = cosine_similarity(query_emb, emb)
            matched_span_at: dict[int, list[int]] = {}
            if self._pieces_enabled():
                for row_id, start, end, raw in self._read_pieces(
                    [r["id"] for r, _ in parsed]
                ):
                    if row_id not in keep_ids:
                        continue
                    emb, why = self._read_dense_row(raw, use_numpy=False)
                    if emb is None:
                        self._note_bad_row(row_id, f"piece {start}-{end}: {why}")
                        continue
                    if len(emb) != len(query_emb):
                        self._note_bad_row(
                            row_id, f"piece {start}-{end}: wrong length {len(emb)}"
                        )
                        continue
                    sim = cosine_similarity(query_emb, emb)
                    if not math.isfinite(sim):
                        self._note_bad_row(
                            row_id, f"piece {start}-{end}: a value that is not a number"
                        )
                        continue
                    if sim > row_sim[row_id]:
                        row_sim[row_id] = sim
                        matched_span_at[row_id] = [start, end]
            scored = []
            for i in keep:
                row, emb = parsed[i]
                try:
                    hit = {
                        "id": row["id"],
                        "text": row["text"],
                        "similarity": round(row_sim[row["id"]], 4),
                        "metadata": json.loads(row["metadata_json"]),
                        "created_at": row["created_at"],
                    }
                    span = matched_span_at.get(row["id"])
                    if span is not None:
                        hit["matched_span"] = span
                    scored.append(hit)
                except (json.JSONDecodeError, TypeError):
                    continue
            scored.sort(key=lambda x: x["similarity"], reverse=True)
            return scored[:limit]

    async def get_by_position(
        self,
        position_value: int,
        *,
        position_key: str = "position",
        group_key: str | None = None,
        group_value=None,
    ) -> dict | None:
        """Return the row whose metadata[position_key] equals position_value.

        When group_key and group_value are both supplied, also constrains
        metadata[group_key] == group_value (so neighbours of a hit can be
        confined to the same conversation/session/document).

        Used by retrieve(adjacent_neighbors=N) to inject ±N positional
        neighbours around each hit. Returns None when nothing matches.
        """
        sql = (
            "SELECT id, text, metadata_json, created_at FROM vector_memory "
            "WHERE valid_to IS NULL AND json_extract(metadata_json, ?) = ?"
        )
        params: list = [f"$.{position_key}", position_value]
        if group_key is not None and group_value is not None:
            sql += " AND json_extract(metadata_json, ?) = ?"
            params += [f"$.{group_key}", group_value]
        sql += " LIMIT 1"
        row = self._conn.execute(sql, params).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "text": row["text"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    async def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) as n FROM vector_memory").fetchone()
        return row["n"]

    async def stats(self) -> dict:
        """Overall vector-memory statistics."""
        return {"count": await self.count()}

    def _audit(
        self, row_id: int, reason: str, ref: str, caller: str, at: float
    ) -> None:
        self._conn.execute(
            "INSERT INTO supersede_audit (row_id, at, reason, ref, caller) "
            "VALUES (?, ?, ?, ?, ?)",
            (row_id, at, reason, ref or "", caller or ""),
        )

    @staticmethod
    def _row_agent(metadata_json: str) -> str | None:
        try:
            agent = json.loads(metadata_json).get("agent")
        except (ValueError, AttributeError):
            return None
        return agent if isinstance(agent, str) else None

    async def supersede(
        self,
        row_id: int,
        ended_at: float | None = None,
        *,
        agent: str | None = None,
        reason: str = "explicit",
        ref: str = "",
        caller: str = "",
    ) -> bool:
        """Soft-hide a single vector row from active recall.

        Sets ``valid_to`` on the row so ``search()`` (and the adjacent-neighbour
        lookup) no longer return it, mirroring the KG's
        :meth:`TemporalKnowledgeGraph.invalidate`. The raw row (text, embedding,
        and metadata) is *retained*; it is only excluded from recall, never
        deleted. The append-only archive entry is likewise untouched, so
        zero-loss is preserved.

        ``agent`` (optional) scopes the hide: when given, a row whose metadata
        agent is not that agent is left alone and False is returned. Every hide
        writes a ``supersede_audit`` row (``reason``, ``ref``, ``caller``);
        :meth:`restore` undoes it.

        Already-superseded rows are left as-is (the guard mirrors the KG's
        ``valid_to IS NULL`` condition). Returns True if a row was affected.
        """
        end = ended_at if ended_at is not None else time.time()
        if agent is not None:
            row = self._conn.execute(
                "SELECT metadata_json FROM vector_memory WHERE id = ?", (row_id,)
            ).fetchone()
            if row is None or self._row_agent(row["metadata_json"]) != agent:
                return False
        cursor = self._conn.execute(
            "UPDATE vector_memory SET valid_to = ? WHERE id = ? AND valid_to IS NULL",
            (end, row_id),
        )
        if cursor.rowcount > 0:
            self._audit(row_id, reason, ref, caller, time.time())
            self._bm25_dirty = True  # active corpus changed; invalidate BM25 cache
        self._conn.commit()
        return cursor.rowcount > 0

    async def supersede_matching(
        self,
        text_or_substring: str,
        ended_at: float | None = None,
        *,
        agent: str | None = None,
        force: bool = False,
        max_rows: int = DEFAULT_SUPERSEDE_MAX_ROWS,
        caller: str = "",
    ) -> list[int]:
        """Soft-hide one agent's active rows whose text contains the substring.

        This is an explicit, caller-driven correction; the automatic
        contradiction path never uses it. Guards, all lifted by ``force=True``:

          * ``agent`` is required. Only rows whose metadata agent equals it are
            considered (rows with no agent tag are never matched).
          * the stripped needle must be at least 12 characters;
          * the needle must match no more than ``max_rows`` (default 20) rows.

        A refused call raises :class:`SupersedeRefused` and hides nothing.
        With ``force=True`` and no ``agent`` the match is store-wide. A blank
        needle is always a no-op. Matching is a case-sensitive substring test on
        the stored text. Raw rows are retained (zero-loss) and each hide writes
        a ``substring`` audit row. Returns the ids hidden (empty list if none).
        """
        needle = (text_or_substring or "").strip()
        if not needle:
            return []
        if not force:
            if agent is None:
                raise SupersedeRefused(
                    "supersede_matching needs an agent scope (or force=True)"
                )
            if len(needle) < MIN_SUPERSEDE_NEEDLE:
                raise SupersedeRefused(
                    f"needle is shorter than {MIN_SUPERSEDE_NEEDLE} characters "
                    "(pass force=True to override)"
                )
        sql = (
            "SELECT id FROM vector_memory WHERE valid_to IS NULL AND instr(text, ?) > 0"
        )
        params: list = [text_or_substring]
        if agent is not None:
            sql += " AND json_extract(metadata_json, '$.agent') = ?"
            params.append(agent)
        ids = [r["id"] for r in self._conn.execute(sql, params).fetchall()]
        if not force and len(ids) > max_rows:
            raise SupersedeRefused(
                f"needle matches {len(ids)} rows, more than the cap of {max_rows} "
                "(pass force=True or a larger max_rows to override)"
            )
        if not ids:
            return []
        end = ended_at if ended_at is not None else time.time()
        now = time.time()
        for rid in ids:
            self._conn.execute(
                "UPDATE vector_memory SET valid_to = ? WHERE id = ? AND valid_to IS NULL",
                (end, rid),
            )
            self._audit(rid, "substring", text_or_substring, caller, now)
        self._conn.commit()
        self._bm25_dirty = True  # active corpus changed; invalidate BM25 cache
        return ids

    async def list_hidden(self, agent: str | None = None) -> list[dict]:
        """List soft-hidden rows (``valid_to`` set), oldest id first.

        Each item has ``id``, ``agent``, ``text`` (first 80 characters),
        ``valid_to`` and ``reason``: the latest audit reason, or the row's
        ``hidden_by`` marker (shelf archive, collection reindex), or
        ``"unknown (before audit log)"`` for rows hidden before the audit table
        existed. ``agent`` filters by the row's metadata agent.
        """
        rows = self._conn.execute(
            "SELECT id, text, metadata_json, valid_to FROM vector_memory "
            "WHERE valid_to IS NOT NULL ORDER BY id"
        ).fetchall()
        out = []
        for row in rows:
            row_agent = self._row_agent(row["metadata_json"])
            if agent is not None and row_agent != agent:
                continue
            last = self._conn.execute(
                "SELECT reason FROM supersede_audit WHERE row_id = ? "
                "ORDER BY id DESC LIMIT 1",
                (row["id"],),
            ).fetchone()
            reason = UNKNOWN_HIDE_REASON
            if last is not None and last["reason"] != "restored":
                reason = last["reason"]
            else:
                try:
                    marker = json.loads(row["metadata_json"]).get("hidden_by")
                except (ValueError, AttributeError):
                    marker = None
                if marker:
                    reason = f"hidden_by {marker}"
            out.append(
                {
                    "id": row["id"],
                    "agent": row_agent,
                    "text": row["text"][:80],
                    "valid_to": row["valid_to"],
                    "reason": reason,
                }
            )
        return out

    def _restore_rows(self, rows, caller: str) -> list[int]:
        restored = []
        now = time.time()
        for row in rows:
            try:
                meta = json.loads(row["metadata_json"])
            except ValueError:
                meta = {}
            marker = meta.pop("hidden_by", None) if isinstance(meta, dict) else None
            if isinstance(meta, dict):
                meta.pop(_COPIED_HIDE, None)
            self._conn.execute(
                "UPDATE vector_memory SET valid_to = NULL, metadata_json = ? WHERE id = ?",
                (
                    json.dumps(meta)
                    if isinstance(meta, dict)
                    else row["metadata_json"],
                    row["id"],
                ),
            )
            self._audit(row["id"], "restored", str(marker or ""), caller, now)
            restored.append(row["id"])
        if restored:
            self._conn.commit()
            self._bm25_dirty = True
        return restored

    async def restore(self, row_ids: list[int], *, caller: str = "") -> list[int]:
        """Make hidden rows visible again. Never deletes; always allowed.

        Clears ``valid_to`` (and any ``hidden_by`` marker) and writes a
        ``restored`` audit row. Ids that are unknown or already visible are
        skipped. Returns the ids actually restored.
        """
        rows = []
        for rid in row_ids:
            row = self._conn.execute(
                "SELECT id, metadata_json FROM vector_memory "
                "WHERE id = ? AND valid_to IS NOT NULL",
                (rid,),
            ).fetchone()
            if row is not None:
                rows.append(row)
        return self._restore_rows(rows, caller)

    def still_hidden_with(self, row_ids: list[int]) -> list[int]:
        """Rows that :meth:`add` hid because one of ``row_ids`` was hidden, and
        that are hidden still. A restore of that row does not restore them."""
        return [
            r["id"]
            for r in self._conn.execute(
                "SELECT id FROM vector_memory WHERE valid_to IS NOT NULL AND "
                f"CASE WHEN json_valid(metadata_json) THEN "
                f"json_extract(metadata_json, '$.{_COPIED_HIDE}.row') END "
                "IN (SELECT value FROM json_each(?)) ORDER BY id",
                (json.dumps(list(row_ids)),),
            )
        ]

    async def restore_all(
        self,
        *,
        since: str | float,
        agent: str | None = None,
        caller: str = "",
    ) -> list[int]:
        """Restore every row hidden at or after ``since``.

        ``since`` is an ISO date or datetime (naive values are read as UTC) or a
        float epoch. ``agent`` restricts it to one agent's rows. Returns the ids
        restored.
        """
        if isinstance(since, (int, float)):
            cutoff = float(since)
        else:
            from datetime import datetime, timezone  # noqa: PLC0415

            dt = datetime.fromisoformat(str(since))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            cutoff = dt.timestamp()
        rows = [
            r
            for r in self._conn.execute(
                "SELECT id, metadata_json FROM vector_memory "
                "WHERE valid_to IS NOT NULL AND valid_to >= ? ORDER BY id",
                (cutoff,),
            ).fetchall()
            if agent is None or self._row_agent(r["metadata_json"]) == agent
        ]
        return self._restore_rows(rows, caller)

    async def iter_entries(
        self,
        agent: str | None = None,
        include_superseded: bool = True,
    ):
        """Yield (text, metadata_dict) tuples for stored entries.

        Used by :func:`taosmd.api.reindex` to count the current vector corpus
        (including superseded rows when ``include_superseded=True``).

        When ``agent`` is given, only rows whose stored metadata ``agent`` field
        matches are returned. This mirrors the per-agent scope used by
        :meth:`add` when metadata ``{"agent": ...}`` is attached at ingest time.
        Rows with no ``agent`` field in their metadata are included only when
        ``agent`` is ``None``.

        Yields ``(text: str, metadata: dict)`` in insertion order (ascending id).
        """
        sql = "SELECT text, metadata_json FROM vector_memory"
        if not include_superseded:
            sql += " WHERE valid_to IS NULL"
        sql += " ORDER BY id ASC"

        for row in self._conn.execute(sql).fetchall():
            try:
                meta = json.loads(row["metadata_json"])
            except (json.JSONDecodeError, TypeError):
                meta = {}
            if agent is not None and meta.get("agent") != agent:
                continue
            yield row["text"], meta

    async def clear(self, agent: str | None = None) -> int:
        """Delete vector rows. With no ``agent`` this wipes the whole store.

        When ``agent`` is given, only rows whose stored metadata ``agent`` field
        equals it are deleted, matching the per-agent scope used by :meth:`add`
        (which writes ``{"agent": ...}`` at ingest time) and by
        :meth:`iter_entries`. The append-only archive is never touched, so the
        deleted rows can always be rebuilt by re-adding the archive turns (this
        is what :func:`taosmd.api.reindex` does when an embedder changes).

        Returns the number of rows deleted. Invalidates the BM25 cache when the
        corpus changed so the next query rebuilds it.
        """
        if agent is None:
            cursor = self._conn.execute("DELETE FROM vector_memory")
        else:
            cursor = self._conn.execute(
                "DELETE FROM vector_memory WHERE json_extract(metadata_json, '$.agent') = ?",
                (agent,),
            )
        self._conn.commit()
        if cursor.rowcount > 0:
            self._bm25_dirty = True  # corpus changed; invalidate BM25 cache
            self._store_dim = None
            self._spans.clear()
        return cursor.rowcount
