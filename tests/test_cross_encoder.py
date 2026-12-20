import asyncio
import json
import sys
import re

import pytest

import types

from taosmd.cross_encoder import (
    CrossEncoderReranker,
    get_cached_reranker,
    _TOKENIZER_CONFIG_FILES,
)

_FILENAMES = list(_TOKENIZER_CONFIG_FILES) + ["model.onnx", "model.onnx_data"]


def test_reranker_fallback_no_model():
    reranker = CrossEncoderReranker(onnx_path="/nonexistent/path")
    results = [
        {"text": "alpha", "score": 0.9},
        {"text": "beta", "score": 0.8},
        {"text": "gamma", "score": 0.7},
    ]
    output = reranker.rerank("test query", results, limit=5)
    assert output == results


def test_reranker_available_property():
    reranker = CrossEncoderReranker(onnx_path="/nonexistent/path")
    assert reranker.available is False


# --- absent-onnxruntime degradation -------------------------------------------
# onnxruntime is an optional extra (pyproject `onnx` group): it is genuinely
# absent on musl hosts (Alpine, postmarketOS), where it has no wheel or sdist.
# CI now always installs it (`uv sync --extra onnx`), so these tests SIMULATE
# absence by putting `None` in sys.modules for "onnxruntime" -- the documented
# way to make `import onnxruntime` raise ImportError regardless of what is
# actually installed -- rather than relying on it being missing in the
# environment. This exercises the guard in
# ``CrossEncoderReranker._load()`` (taosmd/cross_encoder.py), which turns a
# bare ImportError into an actionable one, and the fallback in
# ``CrossEncoderReranker.rerank()``, which must degrade to the unranked
# results rather than raise.


def _model_dir(tmp_path):
    onnx_dir = tmp_path / "cross-encoder-onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"placeholder")
    return onnx_dir


def test_load_raises_actionable_error_when_onnxruntime_absent(tmp_path, monkeypatch):
    """``_load()`` turns a bare ImportError into one naming the fix, instead of
    letting a raw "No module named 'onnxruntime'" surface from deep in a
    reranker call."""
    reranker = CrossEncoderReranker(onnx_path=str(_model_dir(tmp_path)))
    assert reranker.available is True  # the model file itself is present

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ImportError, match=r"pip install taosmd\[onnx\]"):
        reranker._load()


def test_rerank_degrades_gracefully_when_onnxruntime_absent(tmp_path, monkeypatch):
    """``rerank()`` must fall back to the unranked results, not raise, when
    onnxruntime is unavailable -- the same graceful-degradation contract
    ``test_reranker_fallback_no_model`` covers for a missing model file."""
    reranker = CrossEncoderReranker(onnx_path=str(_model_dir(tmp_path)))
    assert reranker.available is True

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    results = [
        {"text": "alpha", "score": 0.9},
        {"text": "beta", "score": 0.8},
    ]
    output = reranker.rerank("test query", results, limit=5)
    assert output == results


def test_case_b_red(tmp_path, monkeypatch):
    """RED test: min_confidence=0.0, scores [-6.9, -4.4, -5.9] -> 
    order A,B,C (input order), all rerank_applied False, 
    each cross_encoder_score equals its own score"""
    
    reranker = CrossEncoderReranker(onnx_path=str(_model_dir(tmp_path)), min_confidence=0.0)
    
    # Patch available property
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    # Patch _load to no-op
    monkeypatch.setattr(reranker, "_load", lambda: None)
    # Patch _score to return fixed scores
    monkeypatch.setattr(reranker, "_score", lambda query, results: [-6.9, -4.4, -5.9])
    
    results = [
        {"text": "A", "score": 0.9},
        {"text": "B", "score": 0.8},
        {"text": "C", "score": 0.7},
    ]
    
    output = reranker.rerank("test query", results, limit=5)
    
    # Expected: input order preserved (A, B, C) because max score (-4.4) < min_confidence (0.0)
    # Each should have cross_encoder_score equal to its own score and rerank_applied=False
    assert len(output) == 3
    assert output[0]["text"] == "A"
    assert output[1]["text"] == "B"
    assert output[2]["text"] == "C"
    assert output[0]["cross_encoder_score"] == -6.9
    assert output[1]["cross_encoder_score"] == -4.4
    assert output[2]["cross_encoder_score"] == -5.9
    assert output[0]["rerank_applied"] is False
    assert output[1]["rerank_applied"] is False
    assert output[2]["rerank_applied"] is False


def test_case_a(tmp_path, monkeypatch):
    """New test: min_confidence=None, scores [-6.9, -4.4, -5.9] -> order B,C,A, 
    every hit rerank_applied True"""
    
    reranker = CrossEncoderReranker(onnx_path=str(_model_dir(tmp_path)), min_confidence=None)
    
    # Patch available property
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    # Patch _load to no-op
    monkeypatch.setattr(reranker, "_load", lambda: None)
    # Patch _score to return fixed scores
    monkeypatch.setattr(reranker, "_score", lambda query, results: [-6.9, -4.4, -5.9])
    
    results = [
        {"text": "A", "score": 0.9},
        {"text": "B", "score": 0.8},
        {"text": "C", "score": 0.7},
    ]
    
    output = reranker.rerank("test query", results, limit=5)
    
    # Expected: sorted by score descending (higher is better) -> B (-4.4), C (-5.9), A (-6.9)
    # All should have rerank_applied=True
    assert len(output) == 3
    assert output[0]["text"] == "B"
    assert output[1]["text"] == "C"
    assert output[2]["text"] == "A"
    assert output[0]["cross_encoder_score"] == -4.4
    assert output[1]["cross_encoder_score"] == -5.9
    assert output[2]["cross_encoder_score"] == -6.9
    assert output[0]["rerank_applied"] is True
    assert output[1]["rerank_applied"] is True
    assert output[2]["rerank_applied"] is True


def test_case_c(tmp_path, monkeypatch):
    """New test: min_confidence=0.0, scores [-1.0, 2.1, -3.0] -> order B,A,C, 
    rerank_applied True"""
    
    reranker = CrossEncoderReranker(onnx_path=str(_model_dir(tmp_path)), min_confidence=0.0)
    
    # Patch available property
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    # Patch _load to no-op
    monkeypatch.setattr(reranker, "_load", lambda: None)
    # Patch _score to return fixed scores
    monkeypatch.setattr(reranker, "_score", lambda query, results: [-1.0, 2.1, -3.0])
    
    results = [
        {"text": "A", "score": 0.9},
        {"text": "B", "score": 0.8},
        {"text": "C", "score": 0.7},
    ]
    
    output = reranker.rerank("test query", results, limit=5)
    
    # Expected: max score (2.1) >= min_confidence (0.0), so sort descending -> B (2.1), A (-1.0), C (-3.0)
    # All should have rerank_applied=True
    assert len(output) == 3
    assert output[0]["text"] == "B"
    assert output[1]["text"] == "A"
    assert output[2]["text"] == "C"
    assert output[0]["cross_encoder_score"] == 2.1
    assert output[1]["cross_encoder_score"] == -1.0
    assert output[2]["cross_encoder_score"] == -3.0
    assert output[0]["rerank_applied"] is True
    assert output[1]["rerank_applied"] is True
    assert output[2]["rerank_applied"] is True


def test_case_d(tmp_path, monkeypatch):
    """New test: limit=2 truncates to 2 hits in BOTH the guardrail path (min_confidence=0.0 with all-negative scores)
    and the sorted path"""
    
    # Test guardrail path (all scores negative)
    guardrail_dir = tmp_path / "guardrail"
    guardrail_dir.mkdir()
    onnx_dir = guardrail_dir / "cross-encoder-onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"placeholder")
    
    reranker_guardrail = CrossEncoderReranker(onnx_path=str(onnx_dir), min_confidence=0.0)
    
    # Apply patches for guardrail test using monkeypatch pattern
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    monkeypatch.setattr(reranker_guardrail, "_load", lambda: None)
    monkeypatch.setattr(reranker_guardrail, "_score", lambda query, results: [-1.0, -2.0, -3.0, -4.0])
    
    guardrail_results = [
        {"text": "A", "score": 0.9},
        {"text": "B", "score": 0.8},
        {"text": "C", "score": 0.7},
        {"text": "D", "score": 0.6},
    ]
    
    guardrail_output = reranker_guardrail.rerank("test query", guardrail_results, limit=2)
    
    # Expected: limit=2, so only A and B in input order with rerank_applied=False
    assert len(guardrail_output) == 2
    assert guardrail_output[0]["text"] == "A"
    assert guardrail_output[1]["text"] == "B"
    assert guardrail_output[0]["rerank_applied"] is False
    assert guardrail_output[1]["rerank_applied"] is False
    
    # Test sorted path (mixed scores, above confidence) - separate test function
    sorted_dir = tmp_path / "sorted"
    sorted_dir.mkdir()
    sorted_onnx_dir = sorted_dir / "cross-encoder-onnx"
    sorted_onnx_dir.mkdir()
    (sorted_onnx_dir / "model.onnx").write_bytes(b"placeholder")
    
    reranker_sorted = CrossEncoderReranker(onnx_path=str(sorted_onnx_dir), min_confidence=0.0)
    
    # Apply patches for sorted test using monkeypatch pattern
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    monkeypatch.setattr(reranker_sorted, "_load", lambda: None)
    monkeypatch.setattr(reranker_sorted, "_score", lambda query, results: [1.0, -1.0, 2.0, -2.0])
    
    sorted_results = [
        {"text": "A", "score": 0.9},
        {"text": "B", "score": 0.8},
        {"text": "C", "score": 0.7},
        {"text": "D", "score": 0.6},
    ]
    
    sorted_output = reranker_sorted.rerank("test query", sorted_results, limit=2)
    
    # Expected: sorted by score descending (2.0, 1.0), then C, A
    assert len(sorted_output) == 2
    assert sorted_output[0]["text"] == "C"
    assert sorted_output[1]["text"] == "A"
    assert sorted_output[0]["rerank_applied"] is True
    assert sorted_output[1]["rerank_applied"] is True


def test_cross_encoder_signature_min_confidence_positional(tmp_path):
    """CrossEncoderReranker('path', 0.5) must set min_confidence=0.5 (2nd positional),
    not provider. Provider must be keyword-only."""
    onnx_dir = tmp_path / "cross-encoder-onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"placeholder")

    # Positional: onnx_path, min_confidence
    reranker = CrossEncoderReranker(str(onnx_dir), 0.5)
    assert reranker.min_confidence == 0.5, f"min_confidence should be 0.5, got {reranker.min_confidence}"
    assert reranker._provider == "CPUExecutionProvider", f"provider should be default, got {reranker._provider}"

    # Keyword-only provider
    reranker2 = CrossEncoderReranker(str(onnx_dir), min_confidence=0.3, provider="CUDAExecutionProvider")
    assert reranker2.min_confidence == 0.3
    assert reranker2._provider == "CUDAExecutionProvider"


def test_cross_encoder_provider_config_respected(tmp_path, monkeypatch):
    """When cross_encoder_provider='CUDAExecutionProvider' and CUDA is available,
    the recorded providers passed to InferenceSession must start with CUDA."""
    import sys

    onnx_dir = tmp_path / "cross-encoder-onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"placeholder")

    recorded_providers = {}

    # Create a mock onnxruntime module
    class MockInferenceSession:
        def __init__(self, model_path, providers=None, **kwargs):
            recorded_providers["providers"] = providers
        def get_inputs(self):
            return []
        def run(self, *args, **kwargs):
            import numpy as np
            return [np.array([[0.5]])]

    mock_ort = type(sys)("onnxruntime")
    mock_ort.InferenceSession = MockInferenceSession
    monkeypatch.setitem(sys.modules, "onnxruntime", mock_ort)

    # Patch transformers AutoTokenizer
    import transformers
    def mock_tokenizer(*args, **kwargs):
        class MockTokenizer:
            def __call__(self, *args, **kwargs):
                import numpy as np
                return {"input_ids": np.array([[1, 2, 3]]), "attention_mask": np.array([[1, 1, 1]])}
        return MockTokenizer()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", mock_tokenizer)

    # Patch available and _find_model_file
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    monkeypatch.setattr(CrossEncoderReranker, "_find_model_file", lambda self: str(onnx_dir / "model.onnx"))

    # Create reranker with CUDA provider config
    reranker = CrossEncoderReranker(onnx_path=str(onnx_dir), provider="CUDAExecutionProvider")
    reranker._load()

    assert "providers" in recorded_providers, "providers not recorded"
    providers = recorded_providers["providers"]
    assert providers is not None, "providers is None"
    assert providers[0] == "CUDAExecutionProvider", f"expected CUDAExecutionProvider first, got {providers}"


# --- reranker session cache + batched scoring --------------------------------
# onnxruntime is optional and absent here: a fake module is injected into
# sys.modules so CrossEncoderReranker._load builds a fake ONNX session, and
# transformers.AutoTokenizer.from_pretrained is patched. No model download.


class _CEFakeInput:
    def __init__(self, name):
        self.name = name


class _CEFakeSession:
    def __init__(self, codes):
        self.codes = codes
        self.calls = 0

    def get_inputs(self):
        return [_CEFakeInput("input_ids"), _CEFakeInput("attention_mask")]

    def run(self, output_names, feed):
        self.calls += 1
        import numpy as np
        return [np.asarray(feed["input_ids"], dtype=np.float64)[:, :1]]


class _CEFakeTokenizer:
    def __init__(self, codes):
        self.codes = codes

    def __call__(self, query, texts, **kwargs):
        import numpy as np
        if isinstance(texts, str):
            texts = [texts]
        col = np.array([float(self.codes[t]) for t in texts], dtype=np.int64).reshape(-1, 1)
        return {
            "input_ids": np.hstack([col, np.zeros((len(texts), 7), dtype=np.int64)]),
            "attention_mask": np.ones((len(texts), 8), dtype=np.int64),
        }


def _ce_model_dir(tmp_path, name="cross-encoder-onnx"):
    onnx_dir = tmp_path / name
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"placeholder")
    return onnx_dir


def _install_fake_onnxruntime(monkeypatch, codes):
    """Inject a fake onnxruntime into sys.modules.

    Returns the list of model files passed to InferenceSession (one entry per
    session load).
    """
    fake_ort = types.ModuleType("onnxruntime")
    loaded = []

    class FakeInferenceSession:
        def __init__(self, model_file, providers=None):
            loaded.append(str(model_file))
            self._session = _CEFakeSession(codes)

        def get_inputs(self):
            return self._session.get_inputs()

        def run(self, output_names, feed):
            return self._session.run(output_names, feed)

    fake_ort.InferenceSession = FakeInferenceSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    return loaded


def test_reranker_session_loaded_once_per_process(tmp_path, monkeypatch):
    import transformers

    codes = {"alpha": 1.0, "beta": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    model_dir = _ce_model_dir(tmp_path)
    reranker_a = CrossEncoderReranker(onnx_path=str(model_dir))
    reranker_b = CrossEncoderReranker(onnx_path=str(model_dir))
    out_a = reranker_a.rerank("q", [{"text": "alpha"}, {"text": "beta"}])
    out_b = reranker_b.rerank("q", [{"text": "alpha"}])

    assert len(loaded) == 1
    assert [h["text"] for h in out_a] == ["beta", "alpha"]
    assert [h["text"] for h in out_b] == ["alpha"]


def test_different_model_path_loads_second_session(tmp_path, monkeypatch):
    import transformers

    codes = {"alpha": 1.0, "beta": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    dir_a = _ce_model_dir(tmp_path, "reranker-a")
    dir_b = _ce_model_dir(tmp_path, "reranker-b")
    CrossEncoderReranker(onnx_path=str(dir_a)).rerank("q", [{"text": "alpha"}])
    CrossEncoderReranker(onnx_path=str(dir_b)).rerank("q", [{"text": "beta"}])

    assert len(loaded) == 2


def test_changed_mtime_loads_new_session(tmp_path, monkeypatch):
    import os
    import transformers

    codes = {"alpha": 1.0, "beta": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    model_dir = _ce_model_dir(tmp_path, "mtime")
    model_file = str(model_dir / "model.onnx")
    os.utime(model_file, (1000000, 1000000))
    CrossEncoderReranker(onnx_path=str(model_dir)).rerank("q", [{"text": "alpha"}])
    os.utime(model_file, (2000000, 2000000))
    CrossEncoderReranker(onnx_path=str(model_dir)).rerank("q", [{"text": "beta"}])

    assert len(loaded) == 2


def test_concurrent_reranks_share_one_session(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import transformers

    codes = {"alpha": 1, "beta": 2, "gamma": 3}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    model_dir = _ce_model_dir(tmp_path, "concurrent")
    results = [{"text": t} for t in ("alpha", "beta", "gamma")]
    expected = ["gamma", "beta", "alpha"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        outs = list(pool.map(
            lambda _: CrossEncoderReranker(onnx_path=str(model_dir)).rerank("q", results),
            range(8)))

    assert len(loaded) == 1
    assert all([h["text"] for h in out] == expected for out in outs)


def test_batched_scores_match_unbatched_scores(tmp_path, monkeypatch):
    import numpy as np
    import transformers

    codes = {"alpha": 1.0, "beta": 2.0, "gamma": 1.5}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    reranker = CrossEncoderReranker(onnx_path=str(_ce_model_dir(tmp_path, "batch-scores")))
    texts = ["alpha", "beta", "gamma", "alpha"]
    results = [{"text": t} for t in texts]

    batched = reranker._score("q", results)

    tokenizer = _CEFakeTokenizer(codes)
    session = _CEFakeSession(codes)
    expected = []
    for t in texts:
        inputs = tokenizer("q", t, return_tensors="np", padding=True, truncation=True,
                           max_length=512, return_token_type_ids=None)
        feed = {name: inputs[name].astype(np.int64)
                for name in ("input_ids", "attention_mask")}
        output = session.run(None, feed)
        expected.append(float(output[0][0][0]))

    assert len(loaded) == 1
    assert reranker._session._session.calls == 1  # one batch, not one per pair
    assert batched == pytest.approx(expected, abs=1e-5)


def test_batching_splits_into_batches_of_16(tmp_path, monkeypatch):
    import transformers

    codes = {f"t{i}": float(i) for i in range(25)}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    reranker = CrossEncoderReranker(onnx_path=str(_ce_model_dir(tmp_path, "batch-size")))
    results = [{"text": f"t{i}"} for i in range(25)]

    scores = reranker._score("q", results)

    assert len(loaded) == 1
    assert reranker._session._session.calls == 2
    assert scores == [float(i) for i in range(25)]


def test_rerank_order_identical_with_ties(tmp_path, monkeypatch):
    import transformers

    codes = {"alpha": 1.0, "beta": 3.0, "gamma": 1.0, "delta": 2.0, "eps": 3.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    reranker = CrossEncoderReranker(onnx_path=str(_ce_model_dir(tmp_path, "ties")))
    results = [{"text": t} for t in codes]

    out = reranker.rerank("q", results)
    assert len(loaded) == 1

    assert [h["text"] for h in out] == ["beta", "eps", "delta", "alpha", "gamma"]
    assert [h["cross_encoder_score"] for h in out] == [3.0, 3.0, 2.0, 1.0, 1.0]
    assert all(h["rerank_applied"] is True for h in out)


class _CEReentrantGuardTokenizer:
    """Tokenizer that raises when entered concurrently (simulates HF fast tokenizer)."""

    def __init__(self, codes):
        import threading

        self.codes = codes
        self._in_use = threading.Lock()

    def __call__(self, query, texts, **kwargs):
        import time

        if not self._in_use.acquire(blocking=False):
            raise RuntimeError("Already borrowed")
        try:
            time.sleep(0.01)
            import numpy as np
            if isinstance(texts, str):
                texts = [texts]
            col = np.array([float(self.codes[t]) for t in texts], dtype=np.int64).reshape(-1, 1)
            return {
                "input_ids": np.hstack([col, np.zeros((len(texts), 7), dtype=np.int64)]),
                "attention_mask": np.ones((len(texts), 8), dtype=np.int64),
            }
        finally:
            self._in_use.release()


def test_concurrent_tokenize_does_not_raise_already_borrowed(tmp_path, monkeypatch):
    """Eight threads scoring at once must not hit a tokenizer re-entrancy error."""
    import threading
    import transformers

    codes = {"alpha": 1.0, "beta": 3.0, "gamma": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEReentrantGuardTokenizer(codes))

    model_dir = _ce_model_dir(tmp_path, "tok-lock")
    results = [{"text": t} for t in ("alpha", "beta", "gamma")]
    errors = []
    outs = []
    lock = threading.Lock()

    def work():
        try:
            out = CrossEncoderReranker(onnx_path=str(model_dir)).rerank("q", list(results))
            with lock:
                outs.append(len(out))
        except Exception as e:
            with lock:
                errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert outs == [3] * 8
    assert len(loaded) == 1


@pytest.mark.parametrize("filename", _FILENAMES)
def test_changed_file_reloads_and_releases_old_session(tmp_path, monkeypatch, filename):
    """Changing any fingerprint file (tokenizer, config, model, sidecar) reloads
    and releases the old session. The change is explicit (different size) so the
    size+mtime fingerprint is guaranteed to change."""
    import gc
    import os
    import weakref

    import transformers

    codes = {"alpha": 1.0, "beta": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained",
        lambda *a, **k: _CEFakeTokenizer(codes),
    )

    model_dir = _ce_model_dir(tmp_path, "reload")
    model_file = model_dir / "model.onnx"
    os.utime(model_file, (1000000, 1000000))

    target = model_dir / filename
    if filename == "model.onnx":
        target.write_bytes(b"v1")
    else:
        target.write_text("v1")

    r1 = CrossEncoderReranker(onnx_path=str(model_dir))
    r1.rerank("q", [{"text": "alpha"}])
    ref1 = weakref.ref(r1._session)
    assert len(loaded) == 1

    # explicit change: different size guarantees a fingerprint change
    if filename == "model.onnx":
        target.write_bytes(b"v2-longer-content-here")
    else:
        target.write_text("v2-longer-content-here")
    os.utime(model_file, (1000000, 1000000))

    r2 = CrossEncoderReranker(onnx_path=str(model_dir))
    r2.rerank("q", [{"text": "alpha"}])
    assert len(loaded) == 2
    del r1
    gc.collect()
    assert ref1() is None

    assert [h["text"] for h in r2.rerank("q", [{"text": "alpha"}, {"text": "beta"}])] == ["beta", "alpha"]


def test_load_failure_keeps_non_default_batch_size(tmp_path, monkeypatch):
    """A load failure returns the already constructed instance, keeping its
    non-default batch_size, rather than building a fresh reranker."""
    import transformers

    codes = {"alpha": 1.0}
    _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("load failed")),
    )
    model_dir = _ce_model_dir(tmp_path)
    monkeypatch.setattr("taosmd.cross_encoder._BATCH_SIZE", 4)

    # Capture the instance constructed inside get_cached_reranker
    constructed = {}
    original_init = CrossEncoderReranker.__init__

    def capturing_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        constructed["instance"] = self

    monkeypatch.setattr(CrossEncoderReranker, "__init__", capturing_init)

    returned = get_cached_reranker(onnx_path=str(model_dir))

    assert returned is constructed["instance"]
    assert returned._session is None
    assert returned.batch_size == 4


def test_two_instances_share_cache_entry(tmp_path, monkeypatch):
    """Two instances calling _load concurrently must receive the same cache entry
    (session, tokenizer, lock) by identity, not just equality."""
    import threading
    import transformers

    codes = {"alpha": 1.0, "beta": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    model_dir = _ce_model_dir(tmp_path, "shared-cache")
    barrier = threading.Barrier(2)
    results_a = {}
    results_b = {}

    def load_a():
        r = CrossEncoderReranker(onnx_path=str(model_dir))
        barrier.wait(timeout=10)  # Both threads at the cache lookup
        r._load()
        results_a["session"] = r._session
        results_a["tokenizer"] = r._tokenizer
        results_a["lock"] = r._tokenize_lock

    def load_b():
        r = CrossEncoderReranker(onnx_path=str(model_dir))
        barrier.wait(timeout=10)  # Both threads at the cache lookup
        r._load()
        results_b["session"] = r._session
        results_b["tokenizer"] = r._tokenizer
        results_b["lock"] = r._tokenize_lock

    t1 = threading.Thread(target=load_a)
    t2 = threading.Thread(target=load_b)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # Both instances must share the exact same objects by identity
    assert results_a["session"] is results_b["session"]
    assert results_a["tokenizer"] is results_b["tokenizer"]
    assert results_a["lock"] is results_b["lock"]
    assert len(loaded) == 1


def test_batch_size_one_matches_one_pair_at_a_time(tmp_path, monkeypatch):
    """Batch size 1 matches the one-pair-at-a-time scoring path exactly."""
    import numpy as np
    import transformers

    codes = {"alpha": 1.0, "beta": 3.0, "gamma": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    results = [{"text": t} for t in ("alpha", "beta", "gamma", "alpha")]

    # reference: manual one-pair-at-a-time
    tokenizer = _CEFakeTokenizer(codes)
    session = _CEFakeSession(codes)
    expected = []
    for r in results:
        inputs = tokenizer("q", [r["text"]], return_tensors="np", padding=True, truncation=True,
                           max_length=512, return_token_type_ids=None)
        feed = {name: inputs[name].astype(np.int64)
                for name in ("input_ids", "attention_mask")}
        output = session.run(None, feed)
        expected.append(float(output[0][0][0]))
    assert session.calls == len(results)

    reranker = CrossEncoderReranker(onnx_path=str(_ce_model_dir(tmp_path, "batch-one")))
    reranker.batch_size = 1
    scores = reranker._score("q", results)

    assert len(loaded) == 1
    assert reranker._session._session.calls == len(results)
    assert scores == expected


# --- output shape validation (RED tests for the bug) -----------------------------------

def _make_reranker_with_mock_session(tmp_path, output_shape, monkeypatch):
    """Helper to create a reranker with a mocked session returning output_shape."""
    import numpy as np
    from unittest.mock import MagicMock

    onnx_dir = tmp_path / "cross-encoder-onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"placeholder")

    mock_session = MagicMock()
    mock_session.get_inputs.return_value = [
        MagicMock(name="input_ids"),
        MagicMock(name="attention_mask"),
        MagicMock(name="token_type_ids"),
    ]
    if output_shape is None:
        # an empty output list, not an empty array
        mock_session.run.return_value = []
    else:
        mock_session.run.return_value = [np.asarray(np.random.randn(*output_shape)).astype(np.float32)]

    def mock_tokenizer(*args, **kwargs):
        class MockTokenizer:
            def __call__(self, *args, **kwargs):
                import numpy as np
                return {
                    "input_ids": np.array([[1, 2, 3, 4, 5]]),
                    "attention_mask": np.array([[1, 1, 1, 1, 1]]),
                    "token_type_ids": np.array([[0, 0, 0, 0, 0]]),
                }
        return MockTokenizer()

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", mock_tokenizer)
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    monkeypatch.setattr(CrossEncoderReranker, "_find_model_file", lambda self: str(onnx_dir / "model.onnx"))

    reranker = CrossEncoderReranker(onnx_path=str(onnx_dir))
    reranker._session = mock_session
    reranker._tokenizer = mock_tokenizer()
    return reranker


def test_cross_encoder_rejects_3d_output(tmp_path, monkeypatch):
    """3D output (batch, seq, hidden) like ettin last_hidden_state must raise,
    not silently return a hidden-state float as score."""
    reranker = _make_reranker_with_mock_session(tmp_path, (1, 10, 512), monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=r"unexpected output shape|expected logits|3-D|last_hidden_state"):
        reranker._score("test query", results)


def test_cross_encoder_rejects_2d_pooled_output(tmp_path, monkeypatch):
    """2D output (batch, hidden) like pooled hidden states without scoring head
    must raise, not silently return a hidden-state float as score."""
    reranker = _make_reranker_with_mock_session(tmp_path, (1, 512), monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=r"unexpected output shape|expected logits|2-D|pooled"):
        reranker._score("test query", results)


def test_cross_encoder_accepts_logits_1d(tmp_path, monkeypatch):
    """Logits shaped (batch,) must be accepted and scored correctly."""
    reranker = _make_reranker_with_mock_session(tmp_path, (3,), monkeypatch)
    results = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    scores = reranker._score("test query", results)
    assert len(scores) == 3
    assert all(isinstance(s, float) for s in scores)


def test_cross_encoder_accepts_logits_2d_batch_1(tmp_path, monkeypatch):
    """Logits shaped (batch, 1) must be accepted and scored correctly."""
    reranker = _make_reranker_with_mock_session(tmp_path, (3, 1), monkeypatch)
    results = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    scores = reranker._score("test query", results)
    assert len(scores) == 3
    assert all(isinstance(s, float) for s in scores)


def test_cross_encoder_rejects_empty_output_list(tmp_path, monkeypatch):
    """An empty output list must raise the guard's clear ValueError, not IndexError."""
    reranker = _make_reranker_with_mock_session(tmp_path, None, monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=r"no outputs|expected logits"):
        reranker._score("test query", results)


def test_cross_encoder_rejects_empty_2d_batch_1_logits(tmp_path, monkeypatch):
    """Logits shaped (0, 1) must raise 'empty logits': dim 1 is supported, so the
    empty check (batch == 0) fires, not the unsupported-dim message."""
    reranker = _make_reranker_with_mock_session(tmp_path, (0, 1), monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=re.escape("empty logits shape (0, 1)")):
        reranker._score("test query", results)


def test_cross_encoder_rejects_unsupported_dim_2d_batch_0(tmp_path, monkeypatch):
    """(0, 3): an unsupported dim is reported before the empty check, so it is not
    masked as 'empty logits'."""
    reranker = _make_reranker_with_mock_session(tmp_path, (0, 3), monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=r"pooled hidden states|scoring head"):
        reranker._score("test query", results)


def test_cross_encoder_rejects_unsupported_dim_2d_batch_0_five(tmp_path, monkeypatch):
    """(0, 5): an unsupported dim is reported before the empty check."""
    reranker = _make_reranker_with_mock_session(tmp_path, (0, 5), monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=r"pooled hidden states|scoring head"):
        reranker._score("test query", results)


def test_cross_encoder_rejects_zero_column_2d_logits(tmp_path, monkeypatch):
    """Zero-column 2-D logits shaped (5, 0) must raise their own clear ValueError,
    not 'this looks like pooled hidden states'."""
    reranker = _make_reranker_with_mock_session(tmp_path, (5, 0), monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=re.escape("zero-column logits")):
        reranker._score("test query", results)


def test_cross_encoder_guard_valueerror_not_indexerror_when_session_has_no_outputs(tmp_path, monkeypatch):
    """A session whose get_outputs() returns [] must raise the guard's ValueError
    (with a fallback output name), not an IndexError while building its own message."""
    reranker = _make_reranker_with_mock_session(tmp_path, (0, 3), monkeypatch)
    reranker._session.get_outputs.return_value = []

    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=re.escape("Got (batch, 3)")):
        reranker._score("test query", results)


def test_cross_encoder_rejects_scalar_output(tmp_path, monkeypatch):
    """A scalar (0-D) output must raise its own clear message, not the
    last_hidden_state text meant for 3-D outputs."""
    reranker = _make_reranker_with_mock_session(tmp_path, (), monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=r"scalar output|not a per-example logit"):
        reranker._score("test query", results)


def test_cross_encoder_rejects_empty_1d_logits(tmp_path, monkeypatch):
    """Logits shaped (0,) must raise the guard's clear ValueError, not IndexError."""
    reranker = _make_reranker_with_mock_session(tmp_path, (0,), monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=re.escape("empty logits (1D)")):
        reranker._score("test query", results)


def test_cross_encoder_rejects_empty_2d_logits(tmp_path, monkeypatch):
    """Logits shaped (0, 2) must raise the guard's clear ValueError, not IndexError."""
    reranker = _make_reranker_with_mock_session(tmp_path, (0, 2), monkeypatch)
    results = [{"text": "test document"}]
    with pytest.raises(ValueError, match=re.escape("empty logits shape (0, 2)")):
        reranker._score("test query", results)


def test_cross_encoder_accepts_logits_2d_batch_2_uses_positive_class(tmp_path, monkeypatch):
    """Logits shaped (batch, 2) must use the positive-class logit (index 1) as score."""
    import numpy as np
    from unittest.mock import MagicMock

    onnx_dir = tmp_path / "cross-encoder-onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"placeholder")

    # Batched logits: one call returns (3, 2) for three samples
    batched_logits = np.array([
        [-2.0, 1.0],   # sample 0: positive=1.0
        [-1.0, 3.0],   # sample 1: positive=3.0
        [-3.0, 0.5],   # sample 2: positive=0.5
    ], dtype=np.float32)

    mock_session = MagicMock()
    mock_session.get_inputs.return_value = [
        MagicMock(name="input_ids"),
        MagicMock(name="attention_mask"),
        MagicMock(name="token_type_ids"),
    ]
    mock_session.run.return_value = [batched_logits]

    def mock_tokenizer(*args, **kwargs):
        class MockTokenizer:
            def __call__(self, *args, **kwargs):
                import numpy as np
                return {
                    "input_ids": np.array([[1, 2, 3, 4, 5]]),
                    "attention_mask": np.array([[1, 1, 1, 1, 1]]),
                    "token_type_ids": np.array([[0, 0, 0, 0, 0]]),
                }
        return MockTokenizer()

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", mock_tokenizer)
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    monkeypatch.setattr(CrossEncoderReranker, "_find_model_file", lambda self: str(onnx_dir / "model.onnx"))

    reranker = CrossEncoderReranker(onnx_path=str(onnx_dir))
    reranker._session = mock_session
    reranker._tokenizer = mock_tokenizer()

    results = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    scores = reranker._score("test query", results)
    # Should use positive class (index 1): [1.0, 3.0, 0.5]
    assert scores == [1.0, 3.0, 0.5]


# --- api.search reranker session cache --------------------------------------


def _reranker_recipe():
    from taosmd.recipes import Recipe
    return Recipe(
        id="test-rerank",
        name="test-rerank",
        retrieval={"reranker": "bge-v2-m3", "strategy": "thorough", "limit": 5, "candidate_top_k": 20,
                   "fusion": "boost", "adjacent_neighbors": 0, "graph_expansion": 0, "llm_reranker": False,
                   "late_interaction": False, "colbert_model": "", "embed_model": "minilm-onnx"},
        ingest={},
        generator={},
        librarian={},
    )


def _served_model_data_dir(tmp_path):
    served_data_dir = tmp_path / "served-data"
    served_data_dir.mkdir()
    model_dir = served_data_dir / "models" / "cross-encoder-onnx"
    model_dir.mkdir(parents=True)
    (model_dir / "model.onnx").write_bytes(b"placeholder")
    config_path = served_data_dir / "config.json"
    config_path.write_text(json.dumps({
        "models": {
            "cross_encoder_path": str(model_dir),
            "cross_encoder_provider": "CPUExecutionProvider"
        }
    }))
    return served_data_dir


def test_api_search_shares_reranker_session_across_searches(tmp_path, monkeypatch):
    """Two real api.search() calls in one process load the ONNX session once."""
    from taosmd import api as taosmd_api
    from taosmd import recipes as recipes_module
    import transformers

    codes = {"alpha": 1.0, "beta": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    served_data_dir = _served_model_data_dir(tmp_path)
    monkeypatch.setattr(recipes_module, "resolve_recipe_in_memory",
                        lambda agent, data_dir=None: (_reranker_recipe(), None))
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    asyncio.run(taosmd_api.search("test", agent="test-agent",
                                  data_dir=str(served_data_dir), limit=5))
    asyncio.run(taosmd_api.search("test", agent="test-agent",
                                  data_dir=str(served_data_dir), limit=5))

    assert len(loaded) == 1


def test_api_search_different_model_path_loads_second_session(tmp_path, monkeypatch):
    """A different model path loads a second session."""
    from taosmd import api as taosmd_api
    from taosmd import recipes as recipes_module
    import transformers

    codes = {"alpha": 1.0, "beta": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    first = _served_model_data_dir(tmp_path)
    second = tmp_path / "served-data-2"
    second.mkdir()
    model_dir = second / "models" / "cross-encoder-onnx"
    model_dir.mkdir(parents=True)
    (model_dir / "model.onnx").write_bytes(b"placeholder")
    (second / "config.json").write_text(json.dumps({
        "models": {
            "cross_encoder_path": str(model_dir),
            "cross_encoder_provider": "CPUExecutionProvider"
        }
    }))
    monkeypatch.setattr(recipes_module, "resolve_recipe_in_memory",
                        lambda agent, data_dir=None: (_reranker_recipe(), None))
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    asyncio.run(taosmd_api.search("test", agent="test-agent",
                                  data_dir=str(first), limit=5))
    asyncio.run(taosmd_api.search("test", agent="test-agent",
                                  data_dir=str(second), limit=5))

    assert len(loaded) == 2


def test_api_search_concurrent_searches_load_session_once(tmp_path, monkeypatch):
    """8 concurrent api.search() calls load the ONNX session once."""
    from taosmd import api as taosmd_api
    from taosmd import recipes as recipes_module
    import transformers

    codes = {"alpha": 1.0, "beta": 2.0}
    loaded = _install_fake_onnxruntime(monkeypatch, codes)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: _CEFakeTokenizer(codes))

    served_data_dir = _served_model_data_dir(tmp_path)
    monkeypatch.setattr(recipes_module, "resolve_recipe_in_memory",
                        lambda agent, data_dir=None: (_reranker_recipe(), None))
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    async def run_all():
        return await asyncio.gather(*[
            taosmd_api.search("test", agent="test-agent",
                              data_dir=str(served_data_dir), limit=5)
            for _ in range(8)
        ])

    asyncio.run(run_all())

    assert len(loaded) == 1


@pytest.mark.parametrize("batch_size", [1, 16])
def test_real_tokenizer_pairs_the_query_with_each_text(tmp_path, monkeypatch, batch_size):
    """Every row the model sees is [CLS] query [SEP] its own text [SEP]."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "dog", "beagle", "red", "car"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    model_dir = _ce_model_dir(tmp_path)
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]",
    ).save_pretrained(str(model_dir))

    rows = []
    codes = {}
    _install_fake_onnxruntime(monkeypatch, codes)
    run = _CEFakeSession.run

    def capture(self, output_names, feed):
        for ids, mask in zip(feed["input_ids"], feed["attention_mask"]):
            rows.append(" ".join(words[i] for i, m in zip(ids, mask) if m))
        return run(self, output_names, feed)

    monkeypatch.setattr(_CEFakeSession, "run", capture)
    reranker = CrossEncoderReranker(onnx_path=str(model_dir))
    reranker.batch_size = batch_size
    reranker._score("dog", [{"text": "beagle"}, {"text": "red car"}])
    assert rows == ["[CLS] dog [SEP] beagle [SEP]", "[CLS] dog [SEP] red car [SEP]"]


def test_a_failed_load_is_logged(tmp_path, monkeypatch, caplog):
    import transformers

    _install_fake_onnxruntime(monkeypatch, {})

    def broken(*a, **k):
        raise RuntimeError("tokenizer is damaged")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", broken)
    model_dir = _ce_model_dir(tmp_path)
    with caplog.at_level("WARNING", logger="taosmd.cross_encoder"):
        get_cached_reranker(onnx_path=str(model_dir))
    assert "could not load the reranker model" in caplog.text
    assert "tokenizer is damaged" in caplog.text
