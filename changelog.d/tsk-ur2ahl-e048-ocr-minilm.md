### Added

- E-048 benchmark: an OCR-plus-MiniLM baseline embedder for text-to-screenshot retrieval, `benchmarks/e048/ocr_text.py`. It reads the on-screen text of each image with local Tesseract OCR and embeds that text with the same MiniLM ONNX path that `benchmarks/e048/caption_text.py` uses; queries go through the same text embedder.

  Why: the E-048 experiment compares image embedders on finding the right screenshot for a text query. A cheap text-only baseline shows how much a vision model actually adds; if OCR text does as well, the lighter path is enough for low-end hardware.

  Run it through the harness like the other embedders:

  ```
  python -m benchmarks.e048.retrieval --embedder benchmarks.e048.ocr_text:make \
    --manifest <manifest.jsonl> --experiment E-048 --arm ocr-minilm \
    --dataset <name> --host-label <host> --out <result.json>
  ```

  Pass `--factory-kwargs '{"onnx_dir": "models/minilm-onnx"}'` to point at another MiniLM directory. It needs the `tesseract` binary plus the `pytesseract` and Pillow packages; `pytesseract` is imported only when OCR runs. An image with no readable text gets the empty-string vector and is counted. Provenance records the OCR tool and version, the sha256 of the MiniLM model and tokenizer files, and the empty-OCR count. Benchmark tooling only: the library is unchanged.
