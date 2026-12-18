### Fixed

- `ArchiveStore._ensure_file` (`taosmd/archive.py`) normalises the archive root to a
  `Path` and stops the ancestor walk at it instead of comparing a `Path` to a `str`,
  so a newly created daily directory no longer walks the directory sync up to the
  filesystem root. The root's parent is still queued when the archive root itself
  was just created; nothing above it is synced.
