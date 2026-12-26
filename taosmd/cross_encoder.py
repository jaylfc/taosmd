"""Cross-Encoder Reranker (taOSmd).

Second-stage reranker that scores (query, document) pairs more accurately
than cosine similarity. Uses ms-marco-MiniLM-L-6-v2 via ONNX Runtime.

Retrieve top-N candidates with vector search, rerank to top-K with this.
~1ms per (query, doc) pair on CPU. For 15 candidates: ~15ms total.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


_CACHE = {}
_CACHE_LOCK = threading.Lock()
_INFLIGHT = {}

# Default batch size for pair scoring. Kept as a module-level setting so a
# benchmark can compare batched scoring against batch size 1. The module-level
# name is part of the test surface.
_BATCH_SIZE = 16


def _stat_fingerprint(path: str | Path) -> tuple[str, int, int]:
    """Return (path, size, mtime_ns) for a file.

    Missing or unreadable files are represented with (-1, -1) so a later
    appearance of the file changes the fingerprint.
    """
    p = str(path)
    try:
        st = os.stat(p)
        return (p, st.st_size, st.st_mtime_ns)
    except OSError:
        return (p, -1, -1)


# Tokenizer and config files under the model directory whose size or mtime can
# change the loaded session. Kept in one constant so the fingerprint and any
# reload test cover exactly the same set of files. tokenizer.model is the
# SentencePiece tokenizer file; a change to it must trigger a reload.
_TOKENIZER_CONFIG_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "merges.txt",
    "vocab.json",
    "sentencepiece.bpe.model",
    "spiece.model",
    "config.json",
)


def _model_fingerprint(model_file: str, onnx_path: str | Path) -> tuple:
    """Fingerprint the files that determine a loaded reranker session.

    Covers the resolved ONNX model file, a sibling ``model.onnx_data`` when
    present, and every tokenizer/config file under ``onnx_path`` listed in
    ``_TOKENIZER_CONFIG_FILES``. The graph file alone can stay unchanged when
    weights or tokenizer assets change, so size and mtime_ns for these files are
    included.
    """
    model_path = Path(model_file)
    files = [model_path, model_path.with_name("model.onnx_data")]
    root = Path(onnx_path)
    files.extend(root / name for name in _TOKENIZER_CONFIG_FILES)
    seen = set()
    ordered = []
    for p in files:
        sp = str(p)
        if sp in seen:
            continue
        seen.add(sp)
        ordered.append(sp)
    return tuple(_stat_fingerprint(p) for p in ordered)


class _CacheEntry:
    def __init__(self, fingerprint, session, tokenizer):
        self.fingerprint = fingerprint
        self.session = session
        self.tokenizer = tokenizer
        # Tokenisation must be guarded per cache entry: Hugging Face fast
        # tokenizers can raise "Already borrowed" when used concurrently.
        # Scoring (session.run) may stay unlocked.
        self.tokenize_lock = threading.Lock()


def _get_or_load(model_file: str, onnx_path: str | Path, provider: str, ort):
    """Return the cache entry for (model_file, provider), loading if needed.

    The cache keeps one live session per (model file, provider). When the
    fingerprint changes, the old entry is replaced so the previous session can
    be released. Loading is single-flight per key; a failed load is not cached,
    so only that key is affected and other models are not blocked.
    """
    key = (str(model_file), provider)
    while True:
        fingerprint = _model_fingerprint(model_file, onnx_path)
        with _CACHE_LOCK:
            entry = _CACHE.get(key)
            if entry is not None and entry.fingerprint == fingerprint:
                return entry
            inflight = _INFLIGHT.get(key)
            if inflight is None:
                inflight = {"event": threading.Event(), "result": None, "error": None,
                            "fingerprint": fingerprint}
                _INFLIGHT[key] = inflight
                leader = True
            else:
                leader = False

        if not leader:
            inflight["event"].wait()
            if inflight["error"] is not None:
                raise inflight["error"]
            if inflight["fingerprint"] == fingerprint and inflight["result"] is not None:
                return inflight["result"]
            continue

        try:
            from transformers import AutoTokenizer

            session = ort.InferenceSession(model_file, providers=[provider])
            tokenizer = AutoTokenizer.from_pretrained(os.fspath(onnx_path))
            new_entry = _CacheEntry(fingerprint, session, tokenizer)
        except Exception as e:
            with _CACHE_LOCK:
                _INFLIGHT.pop(key, None)
            inflight["error"] = e
            inflight["event"].set()
            raise

        with _CACHE_LOCK:
            latest_fp = _model_fingerprint(model_file, onnx_path)
            if fingerprint == latest_fp:
                _CACHE[key] = new_entry
                _INFLIGHT.pop(key, None)
                inflight["result"] = new_entry
                inflight["event"].set()
                return new_entry
            # Model changed while loading; discard stale session and retry.
            _INFLIGHT.pop(key, None)
            inflight["result"] = None
            inflight["event"].set()
        # loop and reload for the current fingerprint


class CrossEncoderReranker:
    """ONNX-based cross-encoder for reranking retrieval results."""

    def __init__(
        self,
        onnx_path: str | None = None,
        min_confidence: float | None = None,
        *,
        provider: str | None = None,
        data_dir: str | Path | None = None,
    ):
        from . import generator_profiles as _gp
        from .config import get_embed_device
        self._onnx_path = onnx_path or _gp.resolve_reranker_path(data_dir=data_dir)
        # Resolve provider: explicit > config role > embed_device mapping > CPU default
        if provider is not None:
            self._provider = provider
        else:
            configured_provider = _gp.resolve_model(
                "cross_encoder_provider", fallback=None, data_dir=data_dir
            )
            if configured_provider:
                self._provider = configured_provider
            else:
                # Map embed_device to ONNX Runtime provider
                device = get_embed_device(data_dir)
                if device == "cpu":
                    self._provider = "CPUExecutionProvider"
                elif device.startswith("cuda:"):
                    self._provider = "CUDAExecutionProvider"
                else:  # "auto" - keep today's behaviour (CPU default)
                    self._provider = "CPUExecutionProvider"
        self._session = None
        self._tokenizer = None
        self._tokenize_lock = None
        self._model_file = self._find_model_file()
        self.min_confidence = min_confidence
        # Batch size for pair scoring. Default comes from the module setting so
        # a benchmark can compare batch size 1 against the default.
        self.batch_size = _BATCH_SIZE

    def _find_model_file(self) -> str | None:
        """Find the ONNX model file (handles different download layouts).

        Git LFS pointer files (which are small text files, not real models)
        are explicitly rejected.
        """
        from .api import _is_lfs_pointer
        candidates = [
            Path(self._onnx_path) / "model.onnx",
            Path(self._onnx_path) / "onnx" / "model.onnx",
        ]
        for c in candidates:
            if c.exists() and not _is_lfs_pointer(c):
                return str(c)
        return None

    @property
    def available(self) -> bool:
        """True if the ONNX model files exist."""
        if self._model_file is None:
            self._model_file = self._find_model_file()
        return self._model_file is not None

    def _load(self):
        """Lazy-load the ONNX model and tokenizer."""
        if self._session is not None:
            return
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover - depends on the install
            # onnxruntime is an optional extra: it publishes no musllinux wheel
            # and no sdist, so it cannot be a hard dependency without making
            # taosmd uninstallable on Alpine/postmarketOS.  Name the fix rather
            # than surfacing a bare ImportError from deep in a reranker call.
            raise ImportError(
                "the ONNX cross-encoder needs onnxruntime, which is not installed. "
                "Install it with `pip install taosmd[onnx]` (note: onnxruntime "
                "publishes no musl build, so this extra is unavailable on Alpine "
                "and postmarketOS -- use the qmd embed backend there instead)."
            ) from e
        if not self._model_file:
            raise FileNotFoundError(f"No model.onnx found in {self._onnx_path}")

        entry = _get_or_load(self._model_file, self._onnx_path, self._provider, ort)
        with _CACHE_LOCK:
            self._session = entry.session
            self._tokenizer = entry.tokenizer
            self._tokenize_lock = entry.tokenize_lock

    def _output_name(self) -> str:
        """Name of the session's first output, or a fallback when none exist.

        A session with no outputs must not raise IndexError while the guard is
        building its own error message.
        """
        try:
            return self._session.get_outputs()[0].name
        except (IndexError, AttributeError):
            return "<unknown output>"

    def _extract_logits(self, output: list, model_path: str) -> np.ndarray:
        """Extract and validate logits from ONNX model output.

        Accepts only logits shaped (batch,), (batch, 1), or (batch, 2).
        For (batch, 2), returns the positive-class logit (index 1).
        Raises ValueError with a clear message for any other shape, including
        empty outputs.
        """

        if not output:
            raise ValueError(
                f"Cross-encoder model at {model_path} produced no outputs. "
                f"Expected logits shaped (batch,), (batch, 1), or (batch, 2) "
                f"with at least one row."
            )

        arr = output[0]
        ndim = arr.ndim
        shape = arr.shape

        if ndim == 0:
            raise ValueError(
                f"Cross-encoder model at {model_path} produced scalar output "
                f"(output name: {self._output_name()}). "
                f"Expected logits shaped (batch,), (batch, 1), or (batch, 2). "
                f"A scalar output is not a per-example logit -- ensure the ONNX export "
                f"includes the scoring head."
            )
        if ndim == 1:
            # (batch,) - already logits
            if shape[0] == 0:
                raise ValueError(
                    f"Cross-encoder model at {model_path} produced empty logits (1D) shape {shape} "
                    f"(output name: {self._output_name()}). "
                    f"Expected logits shaped (batch,), (batch, 1), or (batch, 2) "
                    f"with at least one row."
                )
            return arr
        if ndim == 2:
            batch, dim = shape
            # Zero-column output gets its own message, not 'pooled hidden states'
            if dim == 0:
                raise ValueError(
                    f"Cross-encoder model at {model_path} produced zero-column logits output shape {shape} "
                    f"(output name: {self._output_name()}). "
                    f"Expected logits shaped (batch,), (batch, 1), or (batch, 2). "
                    f"Got (batch, 0) -- expected a scoring head."
                )
            # Report an unsupported dim before the empty check so (0, 3) and
            # (0, 5) surface the dim message instead of 'empty logits'.
            if dim not in (1, 2):
                raise ValueError(
                    f"Cross-encoder model at {model_path} produced output shape {shape} "
                    f"(output name: {self._output_name()}). "
                    f"Got (batch, {dim}) -- pooled hidden states, not logits. "
                    f"Expected logits shaped (batch,), (batch, 1), or (batch, 2). "
                    f"Ensure the ONNX export includes the scoring head."
                )
            if batch == 0:
                raise ValueError(
                    f"Cross-encoder model at {model_path} produced empty logits shape {shape} "
                    f"(output name: {self._output_name()}). "
                    f"Expected logits shaped (batch,), (batch, 1), or (batch, 2) "
                    f"with at least one row."
                )
            if dim == 1:
                # (batch, 1) - squeeze to (batch,)
                return arr.reshape(batch)
            # dim == 2 - binary classification, use positive class (index 1)
            return arr[:, 1]
        raise ValueError(
            f"Cross-encoder model at {model_path} produced last_hidden_state output shape {shape} "
            f"(output name: {self._output_name()}). "
            f"Expected logits shaped (batch,), (batch, 1), or (batch, 2). "
            f"This looks like last_hidden_state (batch, seq, hidden) -- "
            f"the ONNX export is missing the scoring head."
        )

    def _score(self, query: str, results: list[dict]) -> list[float]:
        """Score (query, text) pairs and return a list of cross-encoder scores.

        One float per result, in the same order as the input results. Pairs are
        scored in batches (default ``_BATCH_SIZE``, configurable per reranker via
        ``batch_size``; batch size 1 preserves the one-pair-at-a-time path) with
        padding within a batch. Batch padding can change floating-point results
        slightly, so a near-tie score or order may differ from batch size 1.
        """
        if not self.available or not results:
            return []

        try:
            self._load()
        except Exception:
            return []

        session_input_names = [inp.name for inp in self._session.get_inputs()]
        # transformers >= 5 stopped emitting token_type_ids by default; the
        # ONNX export still requires them for sentence pairs, so request
        # them explicitly when the session declares the input.
        needs_token_types = "token_type_ids" in session_input_names

        texts = []
        for r in results:
            text = r.get("text", "")
            # A plain vector hit has it at the top, a hit from retrieval nested.
            span = r.get("matched_span") or (r.get("metadata") or {}).get("matched_span")
            if (
                isinstance(span, (list, tuple))
                and len(span) == 2
                and all(isinstance(x, int) for x in span)
            ):
                start, end = span
                if 0 <= start < end <= len(text):
                    texts.append(text[start:end])
                    continue
            texts.append(text[:512])
        scores = [0.0] * len(texts)
        batch_size = max(1, int(getattr(self, "batch_size", _BATCH_SIZE) or _BATCH_SIZE))
        lock = self._tokenize_lock
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            if lock is None:
                inputs = self._tokenizer(
                    [query] * len(batch), batch, return_tensors="np",
                    padding=True, truncation=True, max_length=512,
                    return_token_type_ids=needs_token_types or None,
                )
            else:
                with lock:
                    inputs = self._tokenizer(
                        [query] * len(batch), batch, return_tensors="np",
                        padding=True, truncation=True, max_length=512,
                        return_token_type_ids=needs_token_types or None,
                    )
            feed = {name: inputs[name].astype(np.int64)
                    for name in session_input_names
                    if name in inputs}
            if needs_token_types and "token_type_ids" not in feed:
                feed["token_type_ids"] = np.zeros_like(
                    inputs["input_ids"], dtype=np.int64)
            # Scoring may proceed without the tokenizer lock.
            output = self._session.run(None, feed)
            if len(output) == 0:
                raise ValueError(
                    f"Cross-encoder model at {self._onnx_path} produced no outputs. "
                    f"Expected logits shaped (batch,), (batch, 1), or (batch, 2) "
                    f"with at least one row."
                )
            # Cross-encoder outputs logits; higher = more relevant
            logits = self._extract_logits(output, self._onnx_path)
            if len(logits) != len(batch):
                raise ValueError(
                    f"Cross-encoder model at {self._onnx_path} returned {len(logits)} "
                    f"logits for a batch of {len(batch)} pairs."
                )
            for i, s in enumerate(logits):
                scores[start + i] = float(s)

        return scores

    def rerank(self, query: str, results: list[dict], limit: int = 5) -> list[dict]:
        """Score (query, text) pairs and re-sort by cross-encoder score.

        If model not available, returns results unchanged (graceful fallback).
        If min_confidence is set and max(scores) < min_confidence, returns the
        input order truncated to limit with rerank_applied=False on each hit.
        Results are dicts with at least a "text" field.
        """
        if not self.available or not results:
            return results[:limit]

        try:
            self._load()
        except Exception:
            return results[:limit]

        scores = self._score(query, results)

        if not scores:
            return results[:limit]

        if self.min_confidence is not None and max(scores) < self.min_confidence:
            return [
                {**r, "cross_encoder_score": round(s, 4), "rerank_applied": False}
                for r, s in zip(results[:limit], scores[:limit])
            ]

        scored = list(zip(scores, results))
        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            {**r, "cross_encoder_score": round(s, 4), "rerank_applied": True}
            for s, r in scored[:limit]
        ]


def get_cached_reranker(
    onnx_path: str | None = None,
    *,
    provider: str | None = None,
    data_dir: str | Path | None = None,
) -> CrossEncoderReranker:
    """CrossEncoderReranker backed by the process-wide session cache.

    The first search for a given (model file, provider) loads the ONNX
    session once; later searches reuse it. When the model file, sidecar data,
    or tokenizer files change, the next search loads a new session and the old
    entry is replaced. A load failure returns an unloaded instance so callers
    keep the degrade-on-missing behaviour; the failure is not cached.
    """
    ce = CrossEncoderReranker(onnx_path=onnx_path, provider=provider, data_dir=data_dir)
    if not ce.available:
        return ce
    try:
        ce._load()
    except Exception:
        # Return the already constructed instance (degrade). Do not cache the
        # failure; keep its batch_size and other settings.
        logger.warning("could not load the reranker model %s", ce._model_file, exc_info=True)
        return ce
    return ce
