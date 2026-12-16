### Fixed

- benchmarks/e048/ocr_text.py: provenance now records the first line of the raw `tesseract --version` output instead of a reformatted string, `empty_ocr_count` is cumulative across `embed_items` calls (an empty batch no longer resets it), and a missing or broken tesseract binary raises a clear error instead of being silently recorded as "tesseract unknown"; an injected ocr_fn is labeled "injected ocr_fn".
