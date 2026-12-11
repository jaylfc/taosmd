### Fixed

- Test-suite determinism: every fake embedder in `tests/` now derives its vector from `hashlib.sha256` instead of Python's salted `hash()`, so ranking and trimmed-evidence assertions no longer change per process. `tests/test_locomo_product_mode.py` passes under `PYTHONHASHSEED=0..9` (it failed under seed 4 before the fix).
