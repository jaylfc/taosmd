"""Consistent copy of a taOSmd data folder while the server runs.

Python standard library only. Never opens the data folder through a taOSmd
store class and never migrates, repairs or writes there.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from taosmd import __version__

SQLITE_MAGIC = b"SQLite format 3\x00"
BACKUP_PREFIX = "taosmd-backup-"
MANIFEST_NAME = "taosmd-backup.json"


class BackupError(Exception):
    def __init__(self, message: str, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = exit_code


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _is_sqlite_file(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(len(SQLITE_MAGIC))
    except OSError:
        # unreadable; caller will report
        raise
    return head == SQLITE_MAGIC


def _sidecar_paths(db_path: Path) -> set[Path]:
    # -wal, -shm, -journal belonging to a SQLite file
    return {
        db_path.with_name(db_path.name + "-wal"),
        db_path.with_name(db_path.name + "-shm"),
        db_path.with_name(db_path.name + "-journal"),
    }


def _quote_path(path: Path) -> str:
    # Quote the path for a file: URI. Keep slashes.
    return quote(str(path), safe="/:")


def _copy_sqlite(src: Path, dst: Path) -> tuple[int, str]:
    """Copy a SQLite database using the online backup API. Returns (bytes, sha256)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    # temp target then atomic move not needed (dst is inside .part)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    src_uri = f"file:{_quote_path(src.resolve())}?mode=ro"
    source = sqlite3.connect(src_uri, uri=True, timeout=30)
    try:
        target = sqlite3.connect(str(tmp))
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()
    # verify quick_check on the copy
    check_conn = sqlite3.connect(f"file:{_quote_path(tmp.resolve())}?mode=ro", uri=True)
    try:
        row = check_conn.execute("PRAGMA quick_check").fetchone()
        result = row[0] if row else "error"
    finally:
        check_conn.close()
    if result != "ok":
        try:
            tmp.unlink()
        except OSError:
            pass
        raise BackupError(f"quick_check failed for {src}: {result}")
    os.replace(tmp, dst)
    data = dst.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_file_bytes(path: Path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _copy_regular(src: Path, dst: Path) -> tuple[int, str, bool]:
    """Copy a regular file preserving mode and times.

    Returns (bytes, sha256, grew) where grew is True if a .jsonl grew during read.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    is_jsonl = src.name.endswith(".jsonl")
    last_err = None
    for attempt in range(3):
        try:
            st1 = src.lstat()
        except FileNotFoundError:
            raise
        except OSError as e:
            raise BackupError(f"cannot read {src}: {e}")
        if not stat.S_ISREG(st1.st_mode):
            raise BackupError(f"not a regular file: {src}")
        try:
            data = _read_file_bytes(src)
        except FileNotFoundError:
            raise
        except OSError as e:
            raise BackupError(f"cannot read {src}: {e}")
        try:
            st2 = src.lstat()
        except FileNotFoundError:
            raise
        except OSError as e:
            raise BackupError(f"cannot read {src}: {e}")

        changed = (st1.st_size != st2.st_size
                   or st1.st_mtime_ns != st2.st_mtime_ns
                   or st1.st_mode != st2.st_mode)
        if changed:
            if is_jsonl:
                # .jsonl may have grown; copy must equal beginning of source.
                # If it grew, our data is either a prefix of new source or we got
                # the grown content - either way accept what we read as a snapshot.
                # But the brief says "copy must equal the beginning of the source".
                # The safest is to accept the data we read and ensure it's a prefix
                # of current source.
                try:
                    current = _read_file_bytes(src)
                except OSError:
                    current = None
                if current is not None and not current.startswith(data):
                    # source changed in a non-append way; treat as changed
                    if attempt == 2:
                        raise BackupError(f"file changed during copy: {src}")
                    continue
                # accept
                _write_regular(dst, data, st2.st_mode, st2.st_atime_ns, st2.st_mtime_ns)
                return len(data), _sha256_bytes(data), len(current) > len(data) if current else False
            else:
                last_err = f"file changed during copy: {src}"
                if attempt == 2:
                    raise BackupError(last_err)
                continue
        # unchanged
        _write_regular(dst, data, st2.st_mode, st2.st_atime_ns, st2.st_mtime_ns)
        return len(data), _sha256_bytes(data), False
    raise BackupError(last_err or f"file changed during copy: {src}")


def _write_regular(dst: Path, data: bytes, mode: int, atime_ns: int, mtime_ns: int) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.utime(tmp, ns=(atime_ns, mtime_ns))
    os.chmod(tmp, stat.S_IMODE(mode))
    os.replace(tmp, dst)


def _copy_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    target = os.readlink(src)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    os.symlink(target, tmp)
    os.replace(tmp, dst)


def _collect_entries(data_dir: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Return (sqlite_files, other_files, empty_dirs) relative to data_dir.

    Skips -wal/-shm/-journal belonging to sqlite files. Skips sockets/pipes.
    """
    # first pass: find sqlite files
    all_paths: list[Path] = []
    empty_dirs: list[Path] = []
    for root, dirs, files in os.walk(data_dir, followlinks=False):
        root_path = Path(root)
        # record empty dirs
        entries = list(dirs) + list(files)
        # but also check for special files
        # os.walk gives dirs/files only; sockets/pipes won't appear as files/dirs on some systems
        # use scandir to be precise
        try:
            with os.scandir(root_path) as it:
                names = []
                for entry in it:
                    names.append(entry.name)
                    all_paths.append(root_path / entry.name)
        except OSError as e:
            raise BackupError(f"cannot read directory {root_path}: {e}")
        if not names:
            empty_dirs.append(root_path)
        # do not follow symlink dirs
        dirs[:] = [d for d in dirs if not (root_path / d).is_symlink()]

    # detect sqlite files by magic
    sqlite_files: list[Path] = []
    sidecars: set[Path] = set()
    for p in all_paths:
        try:
            st = p.lstat()
        except OSError as e:
            raise BackupError(f"cannot stat {p}: {e}")
        if stat.S_ISLNK(st.st_mode):
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        try:
            if _is_sqlite_file(p):
                sqlite_files.append(p)
                sidecars |= _sidecar_paths(p)
        except OSError as e:
            raise BackupError(f"cannot read {p}: {e}")

    other_files: list[Path] = []
    for p in all_paths:
        try:
            st = p.lstat()
        except OSError as e:
            raise BackupError(f"cannot stat {p}: {e}")
        if stat.S_ISDIR(st.st_mode):
            continue
        if stat.S_ISLNK(st.st_mode):
            other_files.append(p)
            continue
        if stat.S_ISSOCK(st.st_mode) or stat.S_ISFIFO(st.st_mode):
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        if p in sidecars:
            continue
        if p in sqlite_files:
            continue
        other_files.append(p)

    # stable order
    sqlite_files.sort(key=lambda p: str(p.relative_to(data_dir)))
    other_files.sort(key=lambda p: str(p.relative_to(data_dir)))
    empty_dirs.sort(key=lambda p: str(p.relative_to(data_dir)))
    return sqlite_files, other_files, empty_dirs


def _resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child_r = _resolved(child)
        parent_r = _resolved(parent)
    except OSError:
        child_r = child.absolute()
        parent_r = parent.absolute()
    try:
        child_r.relative_to(parent_r)
        return True
    except ValueError:
        pass
    # also compare the given paths (covers a symlink inside the other path)
    try:
        child.absolute().relative_to(parent.absolute())
        return True
    except ValueError:
        return False


def _dir_size(path: Path) -> int:
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        for name in files:
            p = Path(root) / name
            try:
                st = p.lstat()
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
    return total


def _free_space_for(path: Path) -> int:
    p = path
    while not p.exists():
        parent = p.parent
        if parent == p:
            break
        p = parent
    usage = shutil.disk_usage(p)
    return usage.free


def _validate_args(data_dir: Path, to_dir: Path, keep: int) -> None:
    if keep < 0:
        raise BackupError("--keep must not be negative", exit_code=3)
    if not data_dir.exists():
        raise BackupError(f"data dir not found: {data_dir}", exit_code=3)
    if not data_dir.is_dir():
        raise BackupError(f"data dir is not a directory: {data_dir}", exit_code=3)
    # data dir must hold at least one sqlite file
    has_sqlite = False
    for root, dirs, files in os.walk(data_dir, followlinks=False):
        for name in files:
            p = Path(root) / name
            try:
                st = p.lstat()
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                try:
                    if _is_sqlite_file(p):
                        has_sqlite = True
                        break
                except OSError:
                    continue
        if has_sqlite:
            break
        dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
    if not has_sqlite:
        raise BackupError(f"data dir holds no SQLite file: {data_dir}", exit_code=3)

    data_r = _resolved(data_dir)
    to_r = _resolved(to_dir)
    if data_r == to_r or _is_within(to_dir, data_dir) or _is_within(data_dir, to_dir):
        raise BackupError("backup destination must not be the data dir or inside it (or vice versa)", exit_code=3)
    # also reject when either side resolves into the other
    if _is_within(to_r, data_r) or _is_within(data_r, to_r):
        raise BackupError("backup destination must not be the data dir or inside it (or vice versa)", exit_code=3)

    needed = int(_dir_size(data_dir) * 1.2)
    free = _free_space_for(to_dir)
    if free < needed:
        raise BackupError(
            f"not enough free space: need {needed} bytes, have {free} bytes free",
            exit_code=4,
        )


def _make_part_dir(to_dir: Path) -> tuple[Path, Path, str]:
    to_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(to_dir, 0o700)
    except OSError:
        pass
    for _ in range(5):
        stamp = _utc_stamp()
        name = BACKUP_PREFIX + stamp
        final = to_dir / name
        part = to_dir / (name + ".part")
        if final.exists() or final.is_symlink() or part.exists() or part.is_symlink():
            time.sleep(1)
            continue
        try:
            part.mkdir(mode=0o700)
        except FileExistsError:
            time.sleep(1)
            continue
        return part, final, stamp
    # last attempt: wait until second changes
    stamp = _utc_stamp()
    name = BACKUP_PREFIX + stamp
    final = to_dir / name
    part = to_dir / (name + ".part")
    if final.exists() or part.exists():
        raise BackupError(f"backup name already exists: {name}")
    part.mkdir(mode=0o700)
    return part, final, stamp


def _copy_tree(data_dir: Path, part_dir: Path) -> tuple[int, int, int]:
    sqlite_files, other_files, empty_dirs = _collect_entries(data_dir)

    # recreate empty dirs
    for d in empty_dirs:
        rel = d.relative_to(data_dir)
        dest = part_dir / rel
        dest.mkdir(parents=True, exist_ok=True)
        try:
            st = d.lstat()
            os.chmod(dest, stat.S_IMODE(st.st_mode))
        except OSError:
            pass

    file_count = 0
    db_count = 0
    total_bytes = 0

    # copy all sqlite files first
    for src in sqlite_files:
        rel = src.relative_to(data_dir)
        dst = part_dir / rel
        nbytes, _ = _copy_sqlite(src, dst)
        # preserve mode/times on the copied db file as best effort? brief says
        # "other files keep times and rights" - db files are files too, but
        # copying via backup API creates a new file. Keep reasonable: preserve mode.
        try:
            st = src.lstat()
            os.chmod(dst, stat.S_IMODE(st.st_mode))
            os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
        except OSError:
            pass
        file_count += 1
        db_count += 1
        total_bytes += nbytes

    # then other files
    for src in other_files:
        rel = src.relative_to(data_dir)
        dst = part_dir / rel
        try:
            st = src.lstat()
        except FileNotFoundError:
            # DD.jsonl vanished is fine when DD.jsonl.gz is there
            if src.name.endswith(".jsonl"):
                gz = src.with_suffix(".jsonl.gz")
                gz_rel = gz.relative_to(data_dir)
                gz_dst = part_dir / gz_rel
                if gz.exists():
                    # copy gz instead if not already copied
                    if not gz_dst.exists():
                        nbytes, _, _ = _copy_regular(gz, gz_dst)
                        file_count += 1
                        total_bytes += nbytes
                    continue
            raise BackupError(f"source file vanished: {src}")
        except OSError as e:
            raise BackupError(f"cannot stat {src}: {e}")

        if stat.S_ISLNK(st.st_mode):
            _copy_symlink(src, dst)
            file_count += 1
            continue
        if stat.S_ISSOCK(st.st_mode) or stat.S_ISFIFO(st.st_mode):
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        try:
            nbytes, _, _ = _copy_regular(src, dst)
        except FileNotFoundError:
            if src.name.endswith(".jsonl"):
                gz = src.with_suffix(".jsonl.gz")
                gz_rel = gz.relative_to(data_dir)
                gz_dst = part_dir / gz_rel
                if gz.exists():
                    if not gz_dst.exists():
                        nbytes, _, _ = _copy_regular(gz, gz_dst)
                        file_count += 1
                        total_bytes += nbytes
                    continue
            raise BackupError(f"source file vanished: {src}")
        file_count += 1
        total_bytes += nbytes

    return file_count, db_count, total_bytes


def _verify_part(part_dir: Path, manifest_entries: list[dict]) -> None:
    # quick_check for every copied database
    for entry in manifest_entries:
        if not entry["is_db"]:
            continue
        p = part_dir / entry["rel"]
        conn = sqlite3.connect(f"file:{_quote_path(p.resolve())}?mode=ro", uri=True)
        try:
            row = conn.execute("PRAGMA quick_check").fetchone()
            result = row[0] if row else "error"
        finally:
            conn.close()
        if result != "ok":
            raise BackupError(f"quick_check failed for {p}: {result}")
    # every other file has length and sha256 of what was read
    for entry in manifest_entries:
        if entry["is_db"]:
            continue
        if entry.get("is_symlink"):
            p = part_dir / entry["rel"]
            if not p.is_symlink():
                raise BackupError(f"missing symlink in backup: {p}")
            continue
        p = part_dir / entry["rel"]
        try:
            data = _read_file_bytes(p)
        except OSError as e:
            raise BackupError(f"cannot verify {p}: {e}")
        if len(data) != entry["size"]:
            raise BackupError(f"size mismatch for {p}")
        if _sha256_bytes(data) != entry["sha256"]:
            raise BackupError(f"sha256 mismatch for {p}")


def _manifest_path(part_dir: Path) -> Path:
    return part_dir / MANIFEST_NAME


def _write_manifest(part_dir: Path, *, data_dir: Path, stamp: str,
                    file_count: int, db_count: int, total_bytes: int) -> None:
    manifest = {
        "format": 1,
        "taosmd_version": __version__,
        "created_at_utc": stamp,
        "data_dir": str(_resolved(data_dir)),
        "files": file_count,
        "databases": db_count,
        "bytes": total_bytes,
    }
    path = _manifest_path(part_dir)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)


def _is_backup_name(name: str) -> bool:
    # exact pattern: taosmd-backup-YYYYMMDDTHHMMSSZ
    if not name.startswith(BACKUP_PREFIX):
        return False
    suffix = name[len(BACKUP_PREFIX):]
    if len(suffix) != 16:
        return False
    # YYYYMMDDTHHMMSSZ
    if suffix[8] != "T" or suffix[15] != "Z":
        return False
    digits = suffix[:8] + suffix[9:15]
    return digits.isdigit()


def _load_manifest(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return data


def _prune_old_backups(to_dir: Path, *, keep: int, data_dir: Path) -> list[str]:
    if keep == 0:
        return []
    removed: list[str] = []
    candidates: list[tuple[str, Path]] = []
    try:
        entries = list(to_dir.iterdir())
    except OSError:
        return removed
    for p in entries:
        name = p.name
        if name.endswith(".part"):
            continue
        if not _is_backup_name(name):
            continue
        try:
            st = p.lstat()
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            continue
        # must be directly in DIR (it is) and a real folder
        manifest = _load_manifest(p / MANIFEST_NAME)
        if manifest is None:
            continue
        if manifest.get("format") != 1:
            continue
        if manifest.get("data_dir") != str(_resolved(data_dir)):
            continue
        candidates.append((name, p))
    candidates.sort(key=lambda x: x[0])
    to_remove = candidates[:-keep] if len(candidates) > keep else []
    for name, p in to_remove:
        try:
            shutil.rmtree(p)
            removed.append(str(p))
        except Exception as e:
            print(f"warning: could not remove old backup {p}: {e}", file=__import__('sys').stderr, flush=True)
    return removed


def run_backup(*, data_dir: str | Path, to_dir: str | Path, keep: int = 2,
               json_output: bool = False) -> int:
    data_path = Path(data_dir)
    to_path = Path(to_dir)
    start = time.monotonic()
    part_dir = None
    try:
        _validate_args(data_path, to_path, keep)
        part_dir, final_dir, stamp = _make_part_dir(to_path)

        # collect and copy
        sqlite_files, other_files, empty_dirs = _collect_entries(data_path)

        # recreate empty dirs
        for d in empty_dirs:
            rel = d.relative_to(data_path)
            dest = part_dir / rel
            dest.mkdir(parents=True, exist_ok=True)
            try:
                st = d.lstat()
                os.chmod(dest, stat.S_IMODE(st.st_mode))
            except OSError:
                pass

        manifest_entries: list[dict] = []
        file_count = 0
        db_count = 0
        total_bytes = 0

        # DBs first
        for src in sqlite_files:
            rel = src.relative_to(data_path)
            dst = part_dir / rel
            nbytes, sha = _copy_sqlite(src, dst)
            try:
                st = src.lstat()
                os.chmod(dst, stat.S_IMODE(st.st_mode))
                os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
            except OSError:
                pass
            manifest_entries.append({"rel": str(rel), "is_db": True, "size": nbytes, "sha256": sha})
            file_count += 1
            db_count += 1
            total_bytes += nbytes

        # others
        seen_rels: set[str] = set()
        for entry in manifest_entries:
            seen_rels.add(entry["rel"])
        for src in other_files:
            rel = src.relative_to(data_path)
            rel_s = str(rel)
            if rel_s in seen_rels:
                continue
            dst = part_dir / rel
            try:
                st = src.lstat()
            except FileNotFoundError:
                if src.name.endswith(".jsonl"):
                    gz = src.with_suffix(".jsonl.gz")
                    gz_rel = gz.relative_to(data_path)
                    if str(gz_rel) in seen_rels:
                        continue
                    if gz.exists():
                        nbytes, sha, _ = _copy_regular(gz, part_dir / gz_rel)
                        manifest_entries.append({"rel": str(gz_rel), "is_db": False, "size": nbytes, "sha256": sha})
                        seen_rels.add(str(gz_rel))
                        file_count += 1
                        total_bytes += nbytes
                        continue
                raise BackupError(f"source file vanished: {src}")
            except OSError as e:
                raise BackupError(f"cannot stat {src}: {e}")

            if stat.S_ISLNK(st.st_mode):
                _copy_symlink(src, dst)
                manifest_entries.append({"rel": rel_s, "is_db": False, "is_symlink": True, "size": 0, "sha256": ""})
                seen_rels.add(rel_s)
                file_count += 1
                continue
            if stat.S_ISSOCK(st.st_mode) or stat.S_ISFIFO(st.st_mode):
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            try:
                nbytes, sha, _ = _copy_regular(src, dst)
            except FileNotFoundError:
                if src.name.endswith(".jsonl"):
                    gz = src.with_suffix(".jsonl.gz")
                    gz_rel = gz.relative_to(data_path)
                    if str(gz_rel) in seen_rels:
                        continue
                    if gz.exists():
                        nbytes, sha2, _ = _copy_regular(gz, part_dir / gz_rel)
                        manifest_entries.append({"rel": str(gz_rel), "is_db": False, "size": nbytes, "sha256": sha2})
                        seen_rels.add(str(gz_rel))
                        file_count += 1
                        total_bytes += nbytes
                        continue
                raise BackupError(f"source file vanished: {src}")
            manifest_entries.append({"rel": rel_s, "is_db": False, "size": nbytes, "sha256": sha})
            seen_rels.add(rel_s)
            file_count += 1
            total_bytes += nbytes

        _verify_part(part_dir, manifest_entries)
        _write_manifest(part_dir, data_dir=data_path, stamp=stamp,
                        file_count=file_count, db_count=db_count, total_bytes=total_bytes)
        os.replace(part_dir, final_dir)
        part_dir = None

        removed = _prune_old_backups(to_path, keep=keep, data_dir=data_path)
        seconds = round(time.monotonic() - start, 3)
        if json_output:
            print(json.dumps({
                "path": str(final_dir),
                "files": file_count,
                "databases": db_count,
                "bytes": total_bytes,
                "seconds": seconds,
                "removed": removed,
            }))
        else:
            print(str(final_dir))
        return 0
    except BackupError as e:
        if part_dir is not None and part_dir.exists():
            shutil.rmtree(part_dir, ignore_errors=True)
        print(f"error: {e}", file=__import__("sys").stderr)
        return e.exit_code
    except KeyboardInterrupt:
        if part_dir is not None and part_dir.exists():
            shutil.rmtree(part_dir, ignore_errors=True)
        raise
    except Exception as e:
        if part_dir is not None and part_dir.exists():
            shutil.rmtree(part_dir, ignore_errors=True)
        print(f"error: {e}", file=__import__("sys").stderr)
        return 1
