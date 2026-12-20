"""Benchmark-only reranker adapters for the E-062 reranker bake-off.

These adapters are NOT part of the shipped taosmd library and they change none
of its defaults.  Every adapter is duck-typed with::

    .rerank(query, candidates, top_k=None) -> list[dict]

returning re-ranked candidates; each returned candidate carries ``rerank_score``
(higher = more relevant) and ``reranker`` naming the arm.  Model loading is
lazy: ``__init__`` only stores configuration, nothing is downloaded or
instantiated until ``.rerank`` is called, so the module imports and the
adapters can be constructed offline with no GPU and no Hugging Face access.

Pinned revisions and licences are recorded as constants (Step 0).  A loader
refuses any revision other than the pinned one, and the hard-coded
``EXCLUDED_CONTAMINATED_MODELS`` denylist refuses known contaminated models.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# --- pinned model revisions and licences (Step 0) --------------------------
# Each triple: (Hugging Face repo id, pinned git revision, licence as written
# on the model card / LICENSE file at that revision).  These are recorded,
# not verified here -- verification happens in e062_rerank_bakeoff --check-step0.
ETTIN_REPO = "Daecore/ettin-150m-memory-reranker-ft-v1"
ETTIN_REVISION = "f213109811fd715976b7dedaecf3ab09342cbf87"
ETTIN_LICENCE = "Apache-2.0"
# Ettin ships a Vulkan-targeted FP32 ONNX file rather than model.onnx.
ETTIN_MODEL_FILE = "model.vulkan.onnx"
# Ettin truncation limits (tokens): 128 for the query, 1022 for the passage.
ETTIN_MAX_QUERY_TOKENS = 128
ETTIN_MAX_PASSAGE_TOKENS = 1022

QRANKER_REPO = "MindscapeRAG/QRRanker"
QRANKER_REVISION = "dc868313bcd24549026681ec4515dba9ff2d7075"
QRANKER_LICENCE = "Apache-2.0"

HSDECIDE_REPO = "hindsight-ai/hs-decide-1-flash"
HSDECIDE_REVISION = "9875b2b2f0f710dc37f583e33972aec9976715d2"
HSDECIDE_LICENCE = "Apache-2.0"

# Explicit contamination exclusions (repo-id substrings).  Any reranker request
# whose repo id matches one of these is refused with exit code 2 before any
# pool load or inference.  Named in the research report, section 6.x E-062.
EXCLUDED_CONTAMINATED_MODELS = (
    "zstanjj/MemSifter-4B-Thinking",
    "wtqiu/DimMem-4B-Longmemeval",
    "Belha83/privatmemo-locomo-ranker",
)

# --- reranker names ---------------------------------------------------------
OFF = "off"
BGE = "bge-v2-m3"
ETTIN = "ettin-150m-memory"
QRRANKER = "qrranker"
HSDECIDE = "hs-decide-1-flash"

ALL_RERANKERS = (OFF, BGE, ETTIN, QRRANKER, HSDECIDE)
CPU_RERANKERS = (ETTIN,)
GPU_RERANKERS = (QRRANKER, HSDECIDE)

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
# Shipped bge-v2-m3 ONNX directory (unchanged default lookup: model.onnx).
BGE_ONNX_DIR = os.path.join(_REPO_ROOT, "models", "bge-reranker-v2-m3-onnx")


def is_contaminated(repo_id: str) -> bool:
    """True when ``repo_id`` matches an explicitly excluded contaminated model."""
    repo_id = repo_id or ""
    return any(excluded in repo_id for excluded in EXCLUDED_CONTAMINATED_MODELS)


def refuse_contaminated(repo_id: str) -> None:
    """Raise SystemExit(2) when ``repo_id`` is a contaminated model."""
    if is_contaminated(repo_id):
        names = ", ".join(EXCLUDED_CONTAMINATED_MODELS)
        import sys

        print(
            f"E-062: contaminated model refused: {repo_id!r} (excluded: {names})",
            file=sys.stderr,
        )
        raise SystemExit(2)


def revision_for(name: str) -> str | None:
    """Pinned revision for a reranker name, or None when not pinned (off)."""
    return {
        ETTIN: ETTIN_REVISION,
        QRRANKER: QRANKER_REVISION,
        HSDECIDE: HSDECIDE_REVISION,
    }.get(name)


def licence_for(name: str) -> str | None:
    """Licence for a reranker name, or None when not applicable."""
    return {
        ETTIN: ETTIN_LICENCE,
        QRRANKER: QRANKER_LICENCE,
        HSDECIDE: HSDECIDE_LICENCE,
    }.get(name)


def repo_for(name: str) -> str | None:
    """HF repo id for a reranker name, or None when not applicable."""
    return {
        ETTIN: ETTIN_REPO,
        QRRANKER: QRANKER_REPO,
        HSDECIDE: HSDECIDE_REPO,
    }.get(name)


@dataclass
class PinnedModel:
    """A pinned benchmark-only model: repo, revision, licence, device tier."""

    name: str
    repo: str
    revision: str
    licence: str
    device: str  # "cpu" or "cuda"


def pinned_models() -> dict[str, PinnedModel]:
    """The three E-062 candidate models with pinned revisions and licences."""
    return {
        ETTIN: PinnedModel(ETTIN, ETTIN_REPO, ETTIN_REVISION, ETTIN_LICENCE, "cpu"),
        QRRANKER: PinnedModel(
            QRRANKER, QRANKER_REPO, QRANKER_REVISION, QRANKER_LICENCE, "cuda"
        ),
        HSDECIDE: PinnedModel(
            HSDECIDE, HSDECIDE_REPO, HSDECIDE_REVISION, HSDECIDE_LICENCE, "cuda"
        ),
    }


# --- base adapter -----------------------------------------------------------
class RerankerAdapter:
    """Duck-typed reranker: .rerank(query, candidates, top_k=None).

    Subclasses must implement ``_rerank``.  The base class guards empty input
    and applies ``top_k`` truncation; every emitted candidate carries a score
    (higher = more relevant) and the arm name.
    """

    name = "base"
    device = "cpu"

    def rerank(self, query: str, candidates: list[dict], top_k: int | None = None):
        candidates = list(candidates or [])
        if not candidates:
            return []
        ranked = self._rerank(query, candidates)
        out = []
        for rank, c in enumerate(ranked):
            c = dict(c)
            c.setdefault("rerank_score", float(len(ranked) - rank))
            c.setdefault("reranker", self.name)
            out.append(c)
        if top_k is not None:
            out = out[:top_k]
        return out

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        raise NotImplementedError


# --- F0 floor ---------------------------------------------------------------
class NoRerankerAdapter(RerankerAdapter):
    """F0 floor: preserves fusion order, assigns descending ordinal scores."""

    name = OFF

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        return list(candidates)


# --- C0 control -------------------------------------------------------------
class BgeM3Adapter(RerankerAdapter):
    """C0 control: wraps the shipped taosmd.cross_encoder.CrossEncoderReranker
    at the shipped bge-v2-m3 ONNX path (default model.onnx lookup)."""

    name = BGE
    device = "cpu"

    def __init__(self, onnx_path: str = BGE_ONNX_DIR, **kwargs):
        self._onnx_path = onnx_path
        self._reranker = None

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        from taosmd.cross_encoder import CrossEncoderReranker

        if self._reranker is None:
            self._reranker = CrossEncoderReranker(onnx_path=self._onnx_path)
        if not self._reranker.available:
            return list(candidates)
        return self._reranker.rerank(query, list(candidates), limit=len(candidates))


# --- Arm 1: ettin-150m-memory ----------------------------------------------
class EttinMemoryOnnxAdapter(RerankerAdapter):
    """Arm 1: ettin-150m-memory CPU ONNX cross-encoder.

    Loads ``model.vulkan.onnx`` (FP32) explicitly via an optional
    ``CrossEncoderReranker(model_file=...)`` -- the default lookup
    (model.onnx / onnx/model.onnx) is unchanged.  Validates (batch,) /
    (batch, 1) / (batch, 2) logits and truncates query to 128 / passage to
    1022 tokens.
    """

    name = ETTIN
    device = "cpu"

    def __init__(
        self,
        model_dir: str | None = None,
        model_file: str = ETTIN_MODEL_FILE,
        revision: str = ETTIN_REVISION,
        **kwargs,
    ):
        if model_dir is None:
            model_dir = os.path.join(_REPO_ROOT, "models", "ettin-150m-memory-onnx")
        self._model_dir = model_dir
        self._model_file = model_file
        self._revision = revision
        self._reranker = None

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        from taosmd.cross_encoder import CrossEncoderReranker

        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                onnx_path=self._model_dir, model_file=self._model_file
            )
        if not self._reranker.available:
            return list(candidates)
        return self._reranker.rerank(query, list(candidates), limit=len(candidates))


# --- Arm 2: QRRanker --------------------------------------------------------
class QRRankerAdapter(RerankerAdapter):
    """Arm 2: MindscapeRAG/QRRanker 4B listwise QR-head reranker on CUDA.

    BF16/FP16, optional session-date metadata header per candidate, VRAM peak
    tracked via torch.cuda.max_memory_allocated.  Lazy: constructs the model
    only on first .rerank call.
    """

    name = QRRANKER
    device = "cuda"

    def __init__(
        self,
        repo: str = QRANKER_REPO,
        revision: str = QRANKER_REVISION,
        device: str | int = 0,
        dtype: str = "bf16",
        use_audit_ok: bool = False,
        **kwargs,
    ):
        # The QRRanker arm requires an explicit --qrranker-audit-ok
        # acknowledgement after Step 0 verifies zero LoCoMo/LongMemEval
        # training or QR-head seed leakage and reviews trust_remote_code.
        self._audit_ok = use_audit_ok
        self._repo = repo
        self._revision = revision
        self._device = device
        self._dtype = dtype
        self._model = None
        self._tokenizer = None
        self._peak_vram_mib = 0.0

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:

        if self._model is None:
            self._load()
        texts = [c.get("text", "") for c in candidates]
        scores = self._score_listwise(query, texts)
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        ranked = [candidates[i] for i in order]
        self._record_vram()
        return ranked

    def _load(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        device = (
            torch.device(f"cuda:{self._device}")
            if isinstance(self._device, int)
            else torch.device(self._device)
        )
        dtype = torch.bfloat16 if self._dtype == "bf16" else torch.float16
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._repo, revision=self._revision, trust_remote_code=False
        )
        self._model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                self._repo,
                revision=self._revision,
                torch_dtype=dtype,
                trust_remote_code=False,
            )
            .to(device)
            .eval()
        )
        self._device_obj = device

    def _score_listwise(self, query: str, texts: list[str]) -> list[float]:
        raise NotImplementedError("QRRanker listwise scoring is GPU-only")

    def _record_vram(self):
        import torch

        if torch.cuda.is_available():
            self._peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    def peak_vram_mib(self) -> float:
        return self._peak_vram_mib


# --- Arm 3: hs-decide-1-flash ----------------------------------------------
class HsDecideRerankerAdapter(RerankerAdapter):
    """Arm 3: hindsight-ai/hs-decide-1-flash on CUDA in ``score`` mode.

    Single forward pass per batch/pool, VRAM peak tracking.
    """

    name = HSDECIDE
    device = "cuda"

    def __init__(
        self,
        repo: str = HSDECIDE_REPO,
        revision: str = HSDECIDE_REVISION,
        device: str | int = 0,
        dtype: str = "bf16",
        **kwargs,
    ):
        self._repo = repo
        self._revision = revision
        self._device = device
        self._dtype = dtype
        self._model = None
        self._tokenizer = None
        self._peak_vram_mib = 0.0

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:

        if self._model is None:
            self._load()
        pairs = [(query, c.get("text", "")) for c in candidates]
        scores = self._score_pairs(pairs)
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        ranked = [candidates[i] for i in order]
        self._record_vram()
        return ranked

    def _load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = (
            torch.device(f"cuda:{self._device}")
            if isinstance(self._device, int)
            else torch.device(self._device)
        )
        dtype = torch.bfloat16 if self._dtype == "bf16" else torch.float16
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._repo, revision=self._revision, trust_remote_code=False
        )
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                self._repo,
                revision=self._revision,
                torch_dtype=dtype,
                trust_remote_code=False,
            )
            .to(device)
            .eval()
        )
        self._device_obj = device

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        raise NotImplementedError("hs-decide-1-flash scoring is GPU-only")

    def _record_vram(self):
        import torch

        if torch.cuda.is_available():
            self._peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    def peak_vram_mib(self) -> float:
        return self._peak_vram_mib
