### Changed

- E-048 image benchmark (`benchmarks/e048/ocr_text.py`): the OCR arm's provenance now describes the tesseract that actually did the OCR.

  WHY: the version was probed with whatever `tesseract` was first on PATH, while pytesseract can be pointed at another binary, so a results file could name the wrong OCR engine.

  WHAT changed:
  - the version probe runs the executable set in `pytesseract.pytesseract.tesseract_cmd`;
  - `ocr_version` and `revision` hold the first line of the raw `tesseract --version` output instead of a reformatted string;
  - a missing binary, one that cannot be run (for example no execute permission), one that exits with an error, and one that prints no version line each stop the run with their own message, the first two naming the executable. Nothing is recorded as "tesseract unknown" any more;
  - `empty_ocr_count` is cumulative across `embed_items` calls, so an empty batch no longer resets it;
  - a caller that injects its own `ocr_fn` is labelled "injected ocr_fn".

### How to use

Nothing to set when tesseract is on PATH. To use another build, set `pytesseract.pytesseract.tesseract_cmd` before constructing `OcrTextImageEmbedder`; the same path is used for OCR and for the provenance.

### Upgrade notes

Earlier E-048 results files keep the version string they were written with. Benchmark tooling only: the library is unchanged, and pytesseract stays an optional dependency.
