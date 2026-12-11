### Fixed
- `taosmd migrate --import-legacy`: the "both-fail" test now patches `Path.unlink` instead of `os.unlink`, which correctly intercepts on Python 3.10 where `pathlib` binds `os.unlink` at import time.
