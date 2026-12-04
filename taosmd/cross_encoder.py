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

logger = logging.getLogger(__name__)


_SESSION_CACHE = {}
_SESSION_CACHE_LOCK = threading.RLock()
_RERANKER_CACHE = {}

_BATCH_SIZE = 16


def _mtime(path: str) -> float:
    """Return the mtime of ``path``, or -1.0 when it cannot be stated."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return -1.0


def _load_cached(model_file: str, onnx_path: str | Path, provider: str, ort):
    """Return (session, tokenizer) for (model_file, provider, mtime).

    Loaded once per process per key and reused by every reranker resolving to
    the same model file, provider and mtime.
    """
    key = (str(model_file), provider, _mtime(str(model_file)))
    with _SESSION_CACHE_LOCK:
        entry = _SESSION_CACHE.get(key)
        if entry is None:
            from transformers import AutoTokenizer

            entry = (
                ort.InferenceSession(model_file, providers=[provider]),
                AutoTokenizer.from_pretrained(os.fspath(onnx_path)),
            )
            _SESSION_CACHE[key] = entry
        return entry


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
        self._onnx_path = onnx_path or _gp.resolve_model(
            "cross_encoder_path", fallback="models/cross-encoder-onnx", data_dir=data_dir
        )
        self._provider = provider or _gp.resolve_model(
            "cross_encoder_provider", fallback="CPUExecutionProvider", data_dir=data_dir
        )
        self._session = None
        self._tokenizer = None
        self._model_file = self._find_model_file()
        self.min_confidence = min_confidence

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

        self._session, self._tokenizer = _load_cached(
            self._model_file, self._onnx_path, self._provider, ort
        )

    def _score(self, query: str, results: list[dict]) -> list[float]:
        """Score (query, text) pairs and return a list of cross-encoder scores.

        One float per result, in the same order as the input results. Pairs are
        scored in batches of ``_BATCH_SIZE`` with padding within a batch; scores
        match the one-at-a-time scores to within 1e-5 and the resulting order is
        identical.
        """
        if not self.available or not results:
            return []

        try:
            self._load()
        except Exception:
            return []

        import numpy as np

        session_input_names = [inp.name for inp in self._session.get_inputs()]
        # transformers >= 5 stopped emitting token_type_ids by default; the
        # ONNX export still requires them for sentence pairs, so request
        # them explicitly when the session declares the input.
        needs_token_types = "token_type_ids" in session_input_names

        texts = [r.get("text", "")[:512] for r in results]
        scores = [0.0] * len(texts)
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start:start + _BATCH_SIZE]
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
            output = self._session.run(None, feed)
            batch_scores = output[0]
            # Cross-encoder outputs logits; higher = more relevant
            for i, s in enumerate(batch_scores):
                arr = np.asarray(s)
                scores[start + i] = float(arr[0]) if arr.ndim else float(arr)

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

    The first search for a given (model file, provider, mtime) loads the ONNX
    session; later searches reuse it instead of reloading the model. A load
    failure returns an unloaded instance so callers keep the degrade-on-missing
    behaviour.
    """
    ce = CrossEncoderReranker(onnx_path=onnx_path, provider=provider, data_dir=data_dir)
    if not ce.available:
        return ce
    model_file = ce._model_file
    if model_file is None:
        return ce
    key = (model_file, ce._provider, _mtime(model_file))
    with _SESSION_CACHE_LOCK:
        cached = _RERANKER_CACHE.get(key)
        if cached is None:
            try:
                ce._load()
            except Exception:
                return ce
            _RERANKER_CACHE[key] = ce
            cached = ce
        return cached
