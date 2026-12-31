"""``taosmd backup``: a consistent copy of the data folder while the server runs.

Every SQLite file is copied with SQLite's online backup, then all other files.
In this order a copied index never points at an archive line the copy lacks.
The data folder is only read, and never through a store class: a newer version
of this command runs while the older server still serves, and must not migrate.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from . import __version__

try:
    import fcntl
except ImportError:
    fcntl = None

SQLITE_MAGIC = b"SQLite format 3\x00"
MANIFEST_NAME = "taosmd-backup.json"
_NAME = re.compile(r"taosmd-backup-[0-9]{8}T[0-9]{6}Z")
_TRIES = 3
_ROUNDS = 10
_CHUNK = 1 << 20

FAILED, REFUSED, NO_ROOM = 1, 3, 4   # 2 belongs to argparse


class BackupError(Exception):
    def __init__(self, message: str, exit_code: int = FAILED):
        super().__init__(message)
        self.exit_code = exit_code


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ----- what is there ---------------------------------------------------------


class _Listing:
    """The content of the data folder; every list is sorted."""

    def __init__(self, data: Path):
        self.folders: list[Path] = []
        self.databases: list[Path] = []
        self.links: list[Path] = []
        self.size = 0
        files: list[Path] = []

        def stop(error: OSError) -> None:
            raise error

        for root, folders, names in os.walk(data, onerror=stop):
            for path in (Path(root) / name for name in folders + names):
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode):
                    self.links.append(path)
                elif stat.S_ISDIR(info.st_mode):
                    self.folders.append(path)
                elif stat.S_ISREG(info.st_mode):   # sockets and pipes are left out
                    self.size += info.st_size
                    with open(path, "rb") as handle:
                        is_database = handle.read(len(SQLITE_MAGIC)) == SQLITE_MAGIC
                    (self.databases if is_database else files).append(path)
        left_out = {Path(f"{db}{end}") for db in self.databases for end in ("-wal", "-shm", "-journal")}
        left_out.add(data / MANIFEST_NAME)   # there when the folder was put back from a copy
        # A .tmp is an unfinished write; the finished file has its own name.
        self.files = sorted(path for path in files if path not in left_out and path.suffix != ".tmp")
        for found in (self.folders, self.databases, self.links):
            found.sort()


def _list(data: Path) -> _Listing:
    """List *data*; begin again when a file goes away meanwhile (a -wal, a temporary file)."""
    for _ in range(_TRIES):
        try:
            return _Listing(data)
        except FileNotFoundError as exc:
            gone = exc.filename
    raise BackupError(f"files keep disappearing while the data folder is listed: {gone}")


# ----- copying ---------------------------------------------------------------


def _copy_sqlite(src: Path, dst: Path) -> int:
    """Copy one database with all committed rows, also those still in its WAL. Returns the bytes."""
    try:
        source = sqlite3.connect(f"file:{quote(str(src))}?mode=ro", uri=True, timeout=30)
        try:
            target = sqlite3.connect(dst)
            try:
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()
        # Nobody writes to the copy, so immutable is right here: it leaves no -wal and -shm behind.
        copy = sqlite3.connect(f"file:{quote(str(dst))}?mode=ro&immutable=1", uri=True)
        try:
            said = copy.execute("PRAGMA quick_check").fetchone()[0]
        finally:
            copy.close()
    except sqlite3.Error as exc:
        raise BackupError(f"cannot copy the database {src}: {exc}") from exc
    if said != "ok":
        raise BackupError(f"the copy of {src} did not pass its check: {said}")
    shutil.copystat(src, dst)
    return dst.stat().st_size


def _digest(path: Path, length: int) -> str | None:
    """sha256 of the first *length* bytes, None when the file is shorter."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while length:
            chunk = handle.read(min(_CHUNK, length))
            if not chunk:
                return None
            digest.update(chunk)
            length -= len(chunk)
    return digest.hexdigest()


def _copy_bytes(src: Path, dst: Path) -> tuple[int, str]:
    size, digest = 0, hashlib.sha256()
    with open(src, "rb") as source, open(dst, "wb") as target:
        while chunk := source.read(_CHUNK):
            target.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def _copy_regular(src: Path, dst: Path) -> int:
    """Copy one file as it was at one moment. Returns the bytes; FileNotFoundError when it is gone.

    A .jsonl may grow meanwhile: the copy is then its beginning. Any other file that changes is read again.
    """
    def state() -> tuple:
        info = src.lstat()
        return info.st_ino, info.st_size, info.st_mtime_ns

    dst.unlink(missing_ok=True)   # from an earlier round, perhaps read-only
    for _ in range(_TRIES):
        before = state()
        size, digest = _copy_bytes(src, dst)
        if state() == before or (src.suffix == ".jsonl" and _digest(src, size) == digest):
            shutil.copystat(src, dst)
            if dst.stat().st_size != size or _digest(dst, size) != digest:
                raise BackupError(f"the copy of {src} differs from what was read")
            return size
    raise BackupError(f"{src} changed each time it was read")


def _copy_all(data: Path, part: Path, found: _Listing) -> dict:
    """Copy, list again, and finish when that listing holds nothing that is not in the copy."""
    def place(path: Path) -> Path:
        return part / path.relative_to(data)

    databases: dict[Path, int] = {}   # path to bytes
    files: dict[Path, int] = {}
    for _ in range(_ROUNDS):
        for folder in found.folders:
            place(folder).mkdir(exist_ok=True)
        new = [path for path in found.databases if path not in databases]
        if new:
            databases.update((path, _copy_sqlite(path, place(path))) for path in new)
            files.clear()   # a new index may name lines written after the files were copied
            found = _list(data)
            continue
        for path in found.files:
            if path in files:
                continue
            try:
                files[path] = _copy_regular(path, place(path))
            except FileNotFoundError:
                place(path).unlink(missing_ok=True)
                # The nightly job packs a day: DD.jsonl goes, DD.jsonl.gz comes. Without it, lines are lost.
                if path.suffix == ".jsonl" and not path.with_name(path.name + ".gz").exists():
                    raise BackupError(f"{path} disappeared during the copy") from None
        found = _list(data)   # files come and get their final names meanwhile
        if files.keys() >= set(found.files) and databases.keys() >= set(found.databases):
            break
    else:
        raise BackupError("the data folder keeps changing, no complete copy was possible")
    for folder in found.folders:   # those of the last listing too
        place(folder).mkdir(exist_ok=True)
    for link in found.links:
        os.symlink(os.readlink(link), place(link))
        _say(f"warning: {link} is a link; the copy holds the link, not what it points to")
    for folder in reversed(found.folders):   # last, or a read-only folder could not be filled
        shutil.copystat(folder, place(folder))
    return {"files": len(databases) + len(files) + len(found.links), "databases": len(databases),
            "bytes": sum(databases.values()) + sum(files.values())}


# ----- the folder of the copies ----------------------------------------------


def _within(path: Path, folder: Path) -> bool:
    return path.resolve().is_relative_to(folder.resolve()) or path.absolute().is_relative_to(folder.absolute())


def _check(data: Path, to: Path, keep: int) -> _Listing:
    if keep < 0:
        raise BackupError("--keep must not be negative", REFUSED)
    if not data.is_dir():
        raise BackupError(f"there is no data folder {data}", REFUSED)
    if _within(to, data) or _within(data, to):
        raise BackupError(f"{to} and the data folder {data} must not lie in each other", REFUSED)
    if to.exists() and not to.is_dir():
        raise BackupError(f"{to} is not a folder", REFUSED)
    found = _list(data)
    if not found.databases:
        raise BackupError(f"the data folder {data} holds no SQLite file", REFUSED)
    there = to.resolve()
    while not there.exists():
        there = there.parent
    needed, free = found.size * 12 // 10, shutil.disk_usage(there).free
    if free < needed:
        raise BackupError(f"not enough room for {to}: {needed} bytes needed, {free} bytes free", NO_ROOM)
    return found


@contextlib.contextmanager
def _alone(to: Path):
    """Hold *to* for one run: two at once could each remove the finished copy of the other."""
    if fcntl is None:   # Windows
        yield
        return
    handle = os.open(to, os.O_RDONLY)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BackupError(f"another backup into {to} is running") from None
        yield
    finally:
        os.close(handle)


def _remove(folder: Path) -> None:
    """Delete a copy, also when it holds read-only folders."""
    for root, folders, _ in os.walk(folder):
        for path in (Path(root) / name for name in folders):
            if not path.is_symlink():
                path.chmod(0o700)
    shutil.rmtree(folder)


def _new_folder(to: Path) -> tuple[Path, Path]:
    """Make the folder to build in. Returns it and the name it gets at the end."""
    for _ in range(5):
        final = to / f"taosmd-backup-{_utc_stamp()}"
        part = to / f"{final.name}.part"
        if not os.path.lexists(final):
            try:
                part.mkdir(mode=0o700)
                return part, final
            except FileExistsError:
                pass
        time.sleep(1)
    raise BackupError(f"no free name for a copy in {to}")


def _is_own_copy(path: Path, data: Path) -> bool:
    if not _NAME.fullmatch(path.name) or path.is_symlink() or not path.is_dir():
        return False
    try:
        manifest = json.loads((path / MANIFEST_NAME).read_text(encoding="utf-8"))
        return manifest["format"] == 1 and manifest["data_dir"] == str(data.resolve())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _remove_old(to: Path, new: Path, data: Path, keep: int) -> list[str]:
    """Keep the new copy and the newest others up to *keep*. The new one stays, whatever the clock says."""
    if keep == 0:
        return []
    others = sorted((p for p in to.iterdir() if p != new and _is_own_copy(p, data)), reverse=True)
    removed = []
    for path in others[keep - 1:]:
        try:
            _remove(path)
            removed.append(str(path))
        except OSError as exc:
            _say(f"warning: the old copy {path} could not be removed: {exc}")
    return removed


def run_backup(*, data_dir: str | Path, to_dir: str | Path, keep: int = 2, json_output: bool = False) -> int:
    """Make one checked copy and print where it is. Returns the exit code."""
    started, stamp = time.monotonic(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    data, to = Path(data_dir).expanduser(), Path(to_dir).expanduser()
    try:
        found = _check(data, to, keep)
        to.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _alone(to):
            part, final = _new_folder(to)
            try:
                counts = _copy_all(data, part, found)
                manifest = {"format": 1, "taosmd_version": __version__, "created_at": stamp,
                            "data_dir": str(data.resolve()), **counts}
                (part / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                part.rename(final)
            finally:
                if part.exists():
                    with contextlib.suppress(OSError):
                        _remove(part)
            removed = _remove_old(to, final, data, keep)
    except (BackupError, OSError) as exc:
        _say(f"error: {exc}")
        return exc.exit_code if isinstance(exc, BackupError) else FAILED
    if json_output:
        print(json.dumps({"path": str(final), **counts, "seconds": round(time.monotonic() - started, 3),
                          "removed": removed}))
    else:
        print(final)
    return 0
