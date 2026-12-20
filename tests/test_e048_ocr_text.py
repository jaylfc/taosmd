from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import types
from benchmarks.e048 import retrieval

@pytest.fixture(autouse=True)
def fake_pytesseract(monkeypatch):
    fake_pkg = types.ModuleType('pytesseract')
    fake_sub = types.ModuleType('pytesseract.pytesseract')
    fake_pkg.pytesseract = fake_sub
    fake_sub.tesseract_cmd = '/usr/bin/fake_tesseract'
    monkeypatch.setitem(sys.modules, 'pytesseract', fake_pkg)

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _write_minilm_files(onnx_dir: Path) -> tuple[str, str]:
    onnx_dir.mkdir(parents=True, exist_ok=True)
    model_path = onnx_dir / "model.onnx"
    tok_path = onnx_dir / "tokenizer.json"
    model_bytes = b"minilm-model-bytes-for-test"
    tok_bytes = b"minilm-tokenizer-bytes-for-test"
    model_path.write_bytes(model_bytes)
    tok_path.write_bytes(tok_bytes)
    return _sha256_bytes(model_bytes), _sha256_bytes(tok_bytes)

def _det_vec_from_text(text: str, task: str) -> np.ndarray:
    h = hashlib.sha256((text + ":" + task).encode("utf-8")).digest()
    arr = np.frombuffer(h * 12, dtype=np.uint8)[:384].astype(np.float32)
    arr = arr / 255.0
    norm = np.linalg.norm(arr)
    if norm == 0:
        arr = np.ones(384, dtype=np.float32)
        norm = np.linalg.norm(arr)
    return (arr / norm).astype(np.float32)

class StubVM:
    instances = []

    def __init__(self, db_path=None, embed_mode=None, onnx_path=None):
        self.db_path = db_path
        self.embed_mode = embed_mode
        self.onnx_path = onnx_path
        self._embed_mode = "onnx"
        self._onnx_session = object()
        self.embed_calls = []
        StubVM.instances.append(self)

    async def init(self):
        return None

    async def embed(self, text, task="search_document"):
        self.embed_calls.append((text, task))
        return _det_vec_from_text(text, task)

def test_import_does_not_import_pytesseract(monkeypatch, tmp_path):
    # Ensure pytesseract is not already imported by this test process in a way
    # that would mask the check; remove it if present.
    sys.modules.pop("pytesseract", None)
    # Also clear any cached ocr_text module so import is fresh.
    sys.modules.pop("benchmarks.e048.ocr_text", None)

    import benchmarks.e048.ocr_text  # noqa: F401

    assert "pytesseract" not in sys.modules

def test_ocr_text_reaches_embedder_unchanged_and_empty_counted(monkeypatch, tmp_path):
    from benchmarks.e048 import ocr_text

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    _write_minilm_files(onnx_dir)

    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "img2.png"
    img3 = tmp_path / "img3.png"
    img1.write_bytes(b"img1")
    img2.write_bytes(b"img2")
    img3.write_bytes(b"img3")

    ocr_outputs = {
        str(img1): "Hello world",
        str(img2): "",
        str(img3): "  ",
    }
    ocr_calls = []

    def fake_ocr(path: str) -> str:
        ocr_calls.append(path)
        return ocr_outputs[path]

    StubVM.instances = []
    from benchmarks.e048 import caption_text
    monkeypatch.setattr(caption_text, "VectorMemory", StubVM)

    embedder = ocr_text.OcrTextImageEmbedder(
        onnx_dir=str(onnx_dir),
        ocr_fn=fake_ocr,
        tesseract_version="tesseract 5.3.0",
    )

    out = embedder.embed_items([str(img1), str(img2), str(img3)])

    # (a) OCR text reaches text embedder unchanged
    vm = StubVM.instances[-1]
    doc_calls = [(t, task) for (t, task) in vm.embed_calls if task == "search_document"]
    assert doc_calls[0][0] == "Hello world"
    # empty/whitespace-only OCR yields the empty-string vector
    assert doc_calls[1][0] == ""
    assert doc_calls[2][0] == ""

    # (b) empty OCR text counted
    prov = embedder.provenance()
    assert prov["empty_ocr_count"] == 2

    # (c) shape and normalisation
    assert out.shape == (3, 384)
    assert out.dtype == np.float32
    norms = np.linalg.norm(out, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # empty OCR images produce the same vector as embedding the empty string
    empty_vec = _det_vec_from_text("", "search_document")
    assert np.allclose(out[1], empty_vec, atol=1e-5)
    assert np.allclose(out[2], empty_vec, atol=1e-5)

def test_embed_queries_uses_same_text_embedder(monkeypatch, tmp_path):
    from benchmarks.e048 import ocr_text

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    _write_minilm_files(onnx_dir)

    StubVM.instances = []
    from benchmarks.e048 import caption_text
    monkeypatch.setattr(caption_text, "VectorMemory", StubVM)

    embedder = ocr_text.OcrTextImageEmbedder(
        onnx_dir=str(onnx_dir),
        ocr_fn=lambda p: "x",
        tesseract_version="tesseract 5.3.0",
    )

    out = embedder.embed_queries(["find the cat", "dog"])
    vm = StubVM.instances[-1]
    q_calls = [(t, task) for (t, task) in vm.embed_calls if task == "search_query"]
    assert [t for t, _ in q_calls] == ["find the cat", "dog"]
    assert out.shape == (2, 384)
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)

def test_provenance_fields(monkeypatch, tmp_path):
    from benchmarks.e048 import ocr_text

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    model_sha, tok_sha = _write_minilm_files(onnx_dir)

    StubVM.instances = []
    from benchmarks.e048 import caption_text
    monkeypatch.setattr(caption_text, "VectorMemory", StubVM)

    embedder = ocr_text.OcrTextImageEmbedder(
        onnx_dir=str(onnx_dir),
        ocr_fn=lambda p: "",
        tesseract_version="tesseract 5.4.1 leptonica-1.84.1",
    )

    prov = embedder.provenance()
    # required by retrieval harness
    for k in retrieval.REQUIRED_PROVENANCE:
        assert k in prov
    # task-specific fields
    assert prov["ocr_tool"] == "tesseract"
    assert prov["ocr_version"] == "tesseract 5.4.1 leptonica-1.84.1"
    assert prov["empty_ocr_count"] == 0
    assert embedder.modality == "image"

    # MiniLM file sha256 present
    model_files = prov["model_files"]
    # values must include the actual sha256s
    vals = set(model_files.values())
    assert model_sha in vals
    assert tok_sha in vals

    # count of empty OCR output is reported (and updates after embed_items)
    _ = embedder.embed_items([])  # no-op
    assert embedder.provenance()["empty_ocr_count"] == 0

def test_empty_ocr_count_cumulative_across_calls(monkeypatch, tmp_path):
    from benchmarks.e048 import ocr_text

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    _write_minilm_files(onnx_dir)

    blank = tmp_path / "blank.png"
    blank.write_bytes(b"blank")

    StubVM.instances = []
    from benchmarks.e048 import caption_text
    monkeypatch.setattr(caption_text, "VectorMemory", StubVM)

    embedder = ocr_text.OcrTextImageEmbedder(
        onnx_dir=str(onnx_dir),
        ocr_fn=lambda p: "",
        tesseract_version="tesseract 5.3.0",
    )

    # one blank image counts as one empty OCR
    embedder.embed_items([str(blank)])
    assert embedder.provenance()["empty_ocr_count"] == 1

    # embed_items([]) must not reset the lifetime count
    embedder.embed_items([])
    assert embedder.provenance()["empty_ocr_count"] == 1

def test_provenance_with_custom_tesseract_cmd(monkeypatch, tmp_path):
    from benchmarks.e048 import ocr_text
    import pytesseract

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    _write_minilm_files(onnx_dir)

    monkeypatch.setattr(
        pytesseract.pytesseract,
        "tesseract_cmd",
        "/opt/custom/tesseract",
    )

    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return _FakeCompletedProcess("tesseract 5.5.0\n")

    monkeypatch.setattr(ocr_text.subprocess, "run", fake_run)

    StubVM.instances = []
    from benchmarks.e048 import caption_text
    monkeypatch.setattr(caption_text, "VectorMemory", StubVM)

    embedder = ocr_text.OcrTextImageEmbedder(onnx_dir=str(onnx_dir))

    prov = embedder.provenance()
    # custom tesseract_cmd is used for version probe
    assert calls and all(c == ["/opt/custom/tesseract", "--version"] for c in calls)
    assert prov["ocr_version"] == "tesseract 5.5.0"
    assert prov["revision"] == "tesseract 5.5.0"

def test_os_error_raises_runtime_error_naming_executable(monkeypatch, tmp_path):
    from benchmarks.e048 import ocr_text
    import pytesseract

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    _write_minilm_files(onnx_dir)

    monkeypatch.setattr(
        pytesseract.pytesseract,
        "tesseract_cmd",
        "/usr/bin/permission_denied_tesseract",
    )

    monkeypatch.setattr(
        ocr_text.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            PermissionError(13, "Permission denied")
        ),
    )

    with pytest.raises(RuntimeError, match="could not be run: /usr/bin/permission_denied_tesseract.*Permission denied"):
        ocr_text.OcrTextImageEmbedder(onnx_dir=str(onnx_dir))

class _FakeCompletedProcess:
    def __init__(self, stdout: str):
        self.stdout = stdout

def test_provenance_records_first_line_of_raw_tesseract_version(
    monkeypatch, tmp_path
):
    from benchmarks.e048 import ocr_text

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    _write_minilm_files(onnx_dir)

    monkeypatch.setattr(
        ocr_text.subprocess,
        "run",
        lambda *args, **kwargs: _FakeCompletedProcess(
            "tesseract 5.4.1\n leptonica-1.84.1\n  libjpeg 8d\n",
        ),
    )

    StubVM.instances = []
    from benchmarks.e048 import caption_text
    monkeypatch.setattr(caption_text, "VectorMemory", StubVM)

    embedder = ocr_text.OcrTextImageEmbedder(onnx_dir=str(onnx_dir))

    prov = embedder.provenance()
    # first line of the raw --version output, not a reformatted string
    assert prov["ocr_version"] == "tesseract 5.4.1"
    assert prov["revision"] == "tesseract 5.4.1"

def test_missing_tesseract_raises_clear_error(monkeypatch, tmp_path):
    from benchmarks.e048 import ocr_text

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    _write_minilm_files(onnx_dir)

    monkeypatch.setattr(
        ocr_text.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            FileNotFoundError("[Errno 2] No such file or directory: 'tesseract'")
        ),
    )

    with pytest.raises(RuntimeError, match="binary not found"):
        ocr_text.OcrTextImageEmbedder(onnx_dir=str(onnx_dir))

def test_broken_tesseract_raises_clear_error(monkeypatch, tmp_path):
    import subprocess

    from benchmarks.e048 import ocr_text

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    _write_minilm_files(onnx_dir)

    monkeypatch.setattr(
        ocr_text.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.CalledProcessError(1, "tesseract --version")
        ),
    )

    with pytest.raises(RuntimeError, match="--version failed"):
        ocr_text.OcrTextImageEmbedder(onnx_dir=str(onnx_dir))

def test_injected_ocr_fn_labeled_injected_ocr_fn(monkeypatch, tmp_path):
    from benchmarks.e048 import ocr_text

    onnx_dir = tmp_path / "models" / "minilm-onnx"
    _write_minilm_files(onnx_dir)

    StubVM.instances = []
    from benchmarks.e048 import caption_text
    monkeypatch.setattr(caption_text, "VectorMemory", StubVM)

    # an injected ocr_fn never probes the system binary
    embedder = ocr_text.OcrTextImageEmbedder(
        onnx_dir=str(onnx_dir), ocr_fn=lambda p: "hi"
    )

    prov = embedder.provenance()
    assert prov["ocr_version"] == "injected ocr_fn"
    assert prov["revision"] == "injected ocr_fn"
