### Fixed

- benchmarks/e048/ocr_text.py: provenance version probe now reads `tesseract_cmd` from `pytesseract.pytesseract` and runs THAT executable for `--version` instead of using `tesseract` from PATH; `OSError` (including `PermissionError`) from the probe is caught and raised as `RuntimeError` naming the executable; the raw first line of `--version` output (`result.stdout.splitlines()[0]`, stripped of trailing newline only) is recorded; error tests match their own messages (`"binary not found"` vs `"--version failed"`) instead of just `"tesseract"`
