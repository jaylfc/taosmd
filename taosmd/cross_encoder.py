"""Cross-Encoder Reranker (taOSmd).

Second-stage reranker that scores (query, document) pairs more accurately
than cosine similarity. Uses ms-marco-MiniLM-L-6-v2 via ONNX Runtime.

Retrieve top-N candidates with vector search, rerank to top-K with this.
~1ms per (query, doc) pair on CPU. For 15 candidates: ~15ms total.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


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
        self._onnx_path = onnx_path or _gp.resolve_model(
            "cross_encoder_path", fallback="models/cross-encoder-onnx", data_dir=data_dir
        )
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
        from transformers import AutoTokenizer

        if not self._model_file:
            raise FileNotFoundError(f"No model.onnx found in {self._onnx_path}")

        self._session = ort.InferenceSession(
            self._model_file,
            providers=[self._provider],
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self._onnx_path)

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

        One float per result, in the same order as the input results.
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

        scores = []
        for r in results:
            text = r.get("text", "")[:512]
            inputs = self._tokenizer(
                query, text, return_tensors="np",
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
            # Cross-encoder outputs logits; higher = more relevant
            logits = self._extract_logits(output, self._onnx_path)
            score = float(logits[0])
            scores.append(score)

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
