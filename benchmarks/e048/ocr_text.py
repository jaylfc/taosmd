from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.e048.caption_text import embed_texts, init_minilm_vm
from benchmarks.e048.retrieval import MediaEmbedder


def make(**kw):
    return OcrTextImageEmbedder(**kw)


def _sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _default_ocr(path: str) -> str:
    import pytesseract  # imported lazily so module import does not require pytesseract
    from PIL import Image

    with Image.open(path) as img:
        return pytesseract.image_to_string(img)


def _default_tesseract_version() -> str:
    import pytesseract

    tesseract_cmd = pytesseract.pytesseract.tesseract_cmd

    try:
        result = subprocess.run(
            [tesseract_cmd, "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"tesseract binary not found: {tesseract_cmd}"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            f"tesseract binary could not be run: {tesseract_cmd}: {exc}"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"tesseract --version failed (exit {exc.returncode}): "
            f"{(exc.stderr or '').strip()}"
        ) from exc

    lines = result.stdout.splitlines()
    if not lines or not lines[0].strip():
        raise RuntimeError("tesseract --version produced no output")
    return lines[0]


class OcrTextImageEmbedder(MediaEmbedder):
    modality = "image"

    def __init__(
        self,
        onnx_dir: str = "models/minilm-onnx",
        ocr_fn=None,
        tesseract_version: str | None = None,
    ):
        self.onnx_dir = onnx_dir
        self._ocr_fn = ocr_fn if ocr_fn is not None else _default_ocr
        if tesseract_version is not None:
            self._tesseract_version = str(tesseract_version)
        elif ocr_fn is not None:
            # Tests inject a fake OCR function; do not probe the system binary.
            self._tesseract_version = "injected ocr_fn"
        else:
            self._tesseract_version = _default_tesseract_version()

        self._empty_ocr_count = 0
        self._vm, self._tmpdir = init_minilm_vm(self.onnx_dir)

    @property
    def name(self) -> str:
        return "ocr-text-minilm"

    def _ocr_image(self, path: str) -> str:
        text = self._ocr_fn(path)
        if text is None:
            return ""
        return str(text)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return embed_texts(self._vm, texts, task="search_query")

    def embed_items(self, paths: list[str]) -> np.ndarray:
        if not paths:
            return np.zeros((0, 384), dtype=np.float32)
        texts: list[str] = []
        for p in paths:
            text = self._ocr_image(p)
            if text.strip() == "":
                text = ""
                self._empty_ocr_count += 1
            texts.append(text)
        return embed_texts(self._vm, texts, task="search_document")

    def provenance(self) -> dict:
        model_files: dict[str, str] = {}
        onnx_dir_path = Path(self.onnx_dir)
        for fname in ["model.onnx", "tokenizer.json"]:
            fpath = onnx_dir_path / fname
            if fpath.exists():
                sha = _sha256_file(fpath)
                model_files[str(fpath)] = sha
                model_files[fname] = sha
            else:
                raise FileNotFoundError(f"Missing {fname} in ONNX model dir {onnx_dir_path}")

        try:
            import onnxruntime

            ort_version = getattr(onnxruntime, "__version__", "unknown")
        except Exception:
            ort_version = "unknown"

        return {
            "model_id": "ocr-then-text",
            "revision": self._tesseract_version,
            "model_files": model_files,
            "runtime": "onnxruntime+ocr",
            "runtime_version": ort_version,
            "execution_provider": "CPUExecutionProvider",
            "dtype": "float32",
            "ocr_tool": "tesseract",
            "ocr_version": self._tesseract_version,
            "empty_ocr_count": self._empty_ocr_count,
        }
