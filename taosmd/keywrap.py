"""Wrapping of per-record data keys for sealed archive secrets.

Every archive record that carries secret spans gets a fresh random 32-byte data
key (DEK). The DEK encrypts the spans (taosmd.secret_spans, AES-256-GCM) and is
itself wrapped, and the wrap is appended to a log under ``keys_dir`` and fsynced
before the archive line is written. The archive line carries the ``dek_id`` and
the ``line_key`` of its wrap.

Two wraps exist, tried in this order:

1. Hybrid (the normal case). HPKE with the X-Wing KEM (X25519 + ML-KEM-768),
   HKDF-SHA256 and AES-256-GCM, from the ``cryptography`` package (50+, OpenSSL
   3.5+). Nothing here invents cryptography: the library does the KEM, the key
   schedule and the AEAD. HPKE takes ``info``, not AAD, so the format version,
   algorithm id, line key, DEK id and recipient key id are bound through
   ``info``: a changed value feeds a different key schedule and fails to open.
   Entry: ``{v, alg, line_key, dek_id, recipient_kid, wrapped_dek}`` in
   ``wraps/<recipient_kid>.jsonl``.
2. Spool (when the hybrid wrap cannot run on this install right now).
   AES-256-GCM under a random local spool key, ``spool/<kid>.key``. Entry:
   ``{v, alg: "A256GCM-SPOOL", line_key, dek_id, kid, nonce, wrapped_dek}`` in
   ``wraps/spool-<kid>.jsonl``, with v, alg, line_key, dek_id and kid in the AAD.
   When the hybrid wrap works again, ``Sealer.rewrap_iter()`` moves every
   spooled DEK to a verified hybrid wrap and then removes the whole closed spool
   file and its key.

Sealing is its own state (``ready`` / ``spooled`` / ``unavailable`` plus a
reason code) that follows the last real outcome and never makes archive init
fail. When the state is ``unavailable`` the archive redacts the secret and says
so on the line.

Key material lives in ``keys_dir`` (directory 0700, files 0600, created
atomically, never replaced once they exist). Nothing is ever deleted on the
strength of a listing: a directory that cannot be listed aborts the step.
Anything that copies the data directory must treat ``keys/`` like the install
private key.

Every on-disk format here carries ``v`` and ``alg`` and refuses unknown values:
there is no fallback to a classical-only wrap.
"""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import itertools
import json
import logging
import os
import re
import secrets
import threading
import time
import weakref
from pathlib import Path

logger = logging.getLogger(__name__)

V = 1
ALG_WRAP = "HPKE-MLKEM768X25519-HKDFSHA256-A256GCM"
ALG_SPOOL = "A256GCM-SPOOL"
ALG_SPAN = "A256GCM"
ALG_KEYFILE = "MLKEM768+X25519"

PRIVATE_KEY_FILE = "install_key.json"
PUBLIC_KEY_FILE = "install_public.json"
WRAPS_DIR = "wraps"
SPOOL_DIR = "spool"
LOCK_FILE = ".keywrap.lock"
SPOOL_LOCK_FILE = ".spool.lock"

# One spool key wraps at most this many DEKs before the next wrap uses a new key.
# Far below the AES-GCM random-nonce limit (2^32); the spool is short-lived anyway.
SPOOL_ROTATE_AT = 1 << 20
# How long a record waits for another process's keywrap lock before it falls to
# the next wrap (hybrid, then spool, then redaction). Never an unbounded wait.
LOCK_TIMEOUT = 2.0
# A spool wrap that times out on its lock is tried this many times in all before
# the secret is redacted (each try waits LOCK_TIMEOUT).
SPOOL_LOCK_TRIES = 3
# After a hybrid failure, hybrid is tried again no sooner than this many seconds.
HYBRID_RETRY_SECONDS = 5.0
# Spool entries moved per lock hold during a re-wrap.
REWRAP_BATCH = 200
HYBRID_TAIL_BYTES = 4096  # the part of the hybrid log a resumed verify must find unchanged
HYBRID_SEGMENT_BYTES = 8 << 20  # one hashed segment of the hybrid log: the size of a hashing step

# Errors that mean "this file system has no directory sync", not "the sync failed".
_DIR_SYNC_SKIP = tuple(
    e for e in (errno.EINVAL, errno.EBADF, getattr(errno, "ENOTSUP", None)) if e is not None
)

_BIN = getattr(os, "O_BINARY", 0)  # Windows: no newline translation of raw key bytes
_os_write = os.write  # a seam: tests make writes short or failing

# Named points where tests make the process "die" (see _crash). A no-op in
# production: _crash_hook is None.
CRASH_POINTS = (
    "key_created",
    "hybrid_appended",
    "spool_key_created",
    "spool_current_written",
    "spool_appended",
    "rewrap_closed",
    "rewrap_hybrid_appended",
    "rewrap_before_unlink_file",
    "rewrap_after_unlink_file",
    "rewrap_after_unlink_key",
)
_crash_hook = None


def _crash(point: str) -> None:
    hook = _crash_hook
    if hook is not None:
        hook(point)


class WrapError(ValueError):
    """A wrap entry did not open (wrong key, altered entry, damaged data)."""


class UnsupportedFormat(WrapError):
    """The entry names a format version or algorithm this build does not know."""


class RevealUnavailable(WrapError):
    """Secrets cannot be opened right now (the install private key is unusable)."""


class LockTimeout(OSError):
    """Another process held a keywrap lock past the deadline."""


class SealingUnavailable(Exception):
    """No wrap, hybrid or spool, could be made. ``reason`` is a REASONS code."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# --------------------------------------------------------------------------
# State texts. No paths and no library error strings.
# --------------------------------------------------------------------------

_LIMITED = "Secret sealing is limited: "
_OFF = "Secret sealing is off: "
_ML = "(needs cryptography 50+ and OpenSSL 3.5+)"
_BACKUP_FIX = "Fix: restore keys/ from backup. Do not delete it: sealed secrets open only with it."
_DISK_FIX = "Fix: check free disk space and that the keys directory is writable, then restart."
_REMOVED = "Secrets in new messages are being removed, not sealed, and cannot be recovered later."

REASONS: dict[str, tuple[str, str]] = {
    "crypto_missing": (
        _OFF + "the cryptography library is not installed. Memory still works. " + _REMOVED,
        "Fix: install cryptography 50 or newer (pip install 'cryptography>=50.0.0') and restart.",
    ),
    "crypto_old": (
        _LIMITED + "this system's cryptography library is too old for ML-KEM " + _ML + ". "
        "Memory still works. Secrets in new messages are sealed under a local spool key and "
        "are re-sealed to the full key once this is fixed.",
        "Fix: upgrade cryptography to 50 or newer (pip install -U 'cryptography>=50.0.0') and restart.",
    ),
    "mlkem_unsupported": (
        _LIMITED + "this system's crypto library has no ML-KEM " + _ML + ". "
        "Memory still works. Secrets in new messages are sealed under a local spool key and "
        "are re-sealed to the full key once ML-KEM is available.",
        "Fix: use a cryptography wheel built with OpenSSL 3.5 or newer (pip install -U 'cryptography>=50.0.0') and restart.",
    ),
    "key_unreadable": (
        _LIMITED + "the install key cannot be read. Memory still works. Secrets in new messages are "
        "sealed under a local spool key; earlier sealed secrets cannot be opened until the key is back.",
        _BACKUP_FIX,
    ),
    "key_replaced": (
        _LIMITED + "the install key is missing or is not the one this store sealed secrets with. Memory still "
        "works. Secrets in new messages are sealed under a local spool key; earlier sealed secrets cannot be "
        "opened until the right key is back.",
        "Fix: copy the saved keys/ folder into place, over the current one without deleting it, and restart. "
        "If the old key is gone for good, see ArchiveStore.accept_install_key().",
    ),
    "roundtrip_failed": (
        _LIMITED + "the install key failed its self-test. Memory still works. Secrets in new messages are "
        "sealed under a local spool key; earlier sealed secrets may not open.",
        _BACKUP_FIX,
    ),
    "wrap_failed": (
        _LIMITED + "wrapping a data key failed at write time. Memory still works. Secrets in new messages "
        "are sealed under a local spool key and re-sealed later.",
        _DISK_FIX,
    ),
    "lock_timeout": (
        _LIMITED + "another process is holding the key lock. Memory still works. Secrets in new "
        "messages are sealed under a local spool key while it lasts, and re-sealed later.",
        "Fix: check for a stuck taosmd process using the same data directory.",
    ),
    "keys_dir_unwritable": (
        _OFF + "the keys directory cannot be written. Memory still works. " + _REMOVED,
        "Fix: make the keys directory writable by this user and restart.",
    ),
    "keys_dir_in_archive": (
        _OFF + "the keys directory would sit inside the archive directory, where the archive "
        "scans and compression would damage it. Memory still works. " + _REMOVED,
        "Fix: keep the index and keys outside the archive directory and restart.",
    ),
    "spool_failed": (
        _OFF + "no key could be written. Memory still works. " + _REMOVED,
        _DISK_FIX,
    ),
    "sealing_error": (
        _OFF + "an unexpected error stopped sealing. Memory still works. " + _REMOVED,
        "Fix: restart; if it persists, report it with the server log.",
    ),
}

_STATE_RANK = {"ready": 0, "spooled": 1, "unavailable": 2}


def describe(reason: str | None) -> tuple[str, str]:
    """(message, fix) for a reason code; ready state for None."""
    if reason is None:
        return "Secret sealing is on.", ""
    return REASONS.get(reason, REASONS["sealing_error"])


# --------------------------------------------------------------------------
# Process-wide state: what /health may show (the enum only) and log-once.
# --------------------------------------------------------------------------

_PROC_LOCK = threading.Lock()
_PROC_STATES: dict[int, str] = {}
_PROC_DIRS: dict[int, Path] = {}
_PROC_REDACTED = False
_LOGGED: set[str] = set()
_TOKENS = itertools.count(1)


def _reset_process_state() -> None:
    global _PROC_REDACTED
    with _PROC_LOCK:
        _PROC_STATES.clear()
        _PROC_DIRS.clear()
        _PROC_REDACTED = False
        _LOGGED.clear()
    _MLKEM_CACHE.clear()


def _drop_state(token: int) -> None:
    with _PROC_LOCK:
        _PROC_STATES.pop(token, None)
        _PROC_DIRS.pop(token, None)


def process_sealing_state() -> str:
    """Worst sealing state of any live Sealer in this process, or ``unknown``.

    The enum only: no reason, count or path (this feeds an unauthenticated route).
    A Sealer that is closed or garbage collected no longer counts. ``ready`` also
    means nothing waits under a local spool key: while a spool log is on disk (or
    the logs cannot be listed) the answer is ``spooled``.
    """
    with _PROC_LOCK:
        states = list(_PROC_STATES.values())
        dirs = set(_PROC_DIRS.values())
    if not states:
        return "unknown"
    worst = max(states, key=lambda s: _STATE_RANK.get(s, 2))
    if worst == "ready" and any(_spool_waiting(d) for d in dirs):
        return "spooled"
    return worst


def note_redaction() -> None:
    """Remember that a secret was blanked for good since this process started."""
    global _PROC_REDACTED
    _PROC_REDACTED = True


def process_redacted() -> bool:
    """True when a secret was blanked instead of sealed since this process started.

    Yes or no only (it feeds an unauthenticated route); it outlives the store.
    """
    return _PROC_REDACTED


def _spool_waiting(keys_dir: Path) -> bool:
    """True when a spool log exists: it is deleted only once every entry has moved."""
    try:
        return any(n.startswith("spool-") and n.endswith(".jsonl") for n in _scan(keys_dir / WRAPS_DIR))
    except OSError:
        return True


def _log_once(reason: str) -> None:
    with _PROC_LOCK:
        if reason in _LOGGED:
            return
        _LOGGED.add(reason)
    text, fix = describe(reason)
    logger.error("%s %s", text, fix)


# --------------------------------------------------------------------------
# Library loading. Lazy and swappable, so a missing or old library is a state.
# --------------------------------------------------------------------------


def _load_aesgcm():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    return AESGCM


def _load_hpke():
    from cryptography.hazmat.primitives import hpke

    return hpke


_MLKEM_CACHE: dict[str, bool] = {}


def _mlkem_supported() -> bool:
    """True when ML-KEM-768 and the X-Wing HPKE KEM work on this install."""
    if "ok" in _MLKEM_CACHE:
        return _MLKEM_CACHE["ok"]
    try:
        hpke = _load_hpke()
        from cryptography.hazmat.primitives.asymmetric import mlkem

        mlkem.MLKEM768PrivateKey.generate()
        hpke.KEM.MLKEM768_X25519  # noqa: B018 - attribute access is the probe
        ok = True
    except Exception:  # ImportError, AttributeError, UnsupportedAlgorithm
        ok = False
    _MLKEM_CACHE["ok"] = ok
    return ok


# --------------------------------------------------------------------------
# Small file helpers
# --------------------------------------------------------------------------


def _b64e(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _b64d(text, what: str = "value") -> bytes:
    if not isinstance(text, str):
        raise WrapError(f"{what} is not text")
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise WrapError(f"{what} is not valid base64") from None


def _exists(path: Path) -> bool:
    """True/False for present/absent; any other OSError is raised, never read as 'absent'."""
    try:
        os.stat(path)
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False


def _scan(path: Path) -> list[str]:
    """Names in a directory. A missing directory is empty; every other error RAISES.

    Path.glob swallows directory errors and returns nothing, which would read as
    'no log names this key'. Nothing here may act on an empty-by-error listing.
    """
    try:
        with os.scandir(path) as it:
            return [e.name for e in it]
    except FileNotFoundError:
        return []


# Directories whose last sync failed, so an entry in them may not survive a power
# loss. A failed sync does not fail a wrap: the only thing left to do then would be
# to blank the secret, a sure loss in place of a possible one. It is logged and
# tried again at the next sync, and no spool file or key is deleted until the
# directories of the hybrid wraps that replace it are synced (``_dirs_durable``).
_DIRS_UNSYNCED: set[Path] = set()
_DIRS_WARNED: set[Path] = set()


def _sync_dir_once(path: Path) -> bool:
    """fsync a directory. True when done, gone, or not a thing this platform can do."""
    if getattr(os, "O_DIRECTORY", None) is None:  # Windows
        return True
    try:
        fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        return True
    except OSError as exc:
        return exc.errno in _DIR_SYNC_SKIP
    try:
        os.fsync(fd)
        return True
    except OSError as exc:
        return exc.errno in _DIR_SYNC_SKIP
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> bool:
    """Sync ``path``, and every directory whose sync failed before. False when ``path`` failed."""
    for d in {path, *tuple(_DIRS_UNSYNCED)}:
        if _sync_dir_once(d):
            _DIRS_UNSYNCED.discard(d)
            _DIRS_WARNED.discard(d)
        else:
            _DIRS_UNSYNCED.add(d)
            if d not in _DIRS_WARNED:
                _DIRS_WARNED.add(d)
                logger.warning("a sync of a key directory failed; it is tried again at the next key write")
    return path not in _DIRS_UNSYNCED


def _dirs_durable(keys_dir: Path) -> bool:
    """Are the directories that lead to the hybrid log and the install key on disk?

    Synced here without conditions, so a sync that failed in an earlier process
    counts too.
    """
    ok = [_fsync_dir(d) for d in (keys_dir / WRAPS_DIR, keys_dir, keys_dir.parent)]
    return all(ok) and not any(d in _DIRS_UNSYNCED for d in keys_dir.parents)


def _unsynced_dirs(keys_dir: Path) -> int:
    """How many directories of this key folder, or above it, still wait for a sync."""
    return sum(1 for d in tuple(_DIRS_UNSYNCED)
               if d == keys_dir or keys_dir in d.parents or d in keys_dir.parents)


def _ensure_dir(path: Path) -> None:
    """Make ``path`` (0700) and sync the parent of every directory this created."""
    parents = []
    d = path
    while d != d.parent and not _exists(d):
        d = d.parent
        parents.append(d)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    for p in reversed(parents):
        _fsync_dir(p)
    if os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


def _write_all(fd: int, data: bytes) -> None:
    """Write every byte or raise. A short write is retried; no progress is an error."""
    view = memoryview(data)
    off = 0
    while off < len(view):
        n = _os_write(fd, view[off:])
        if not n or n < 0:
            raise OSError("write made no progress")
        off += n


def _create_new(path: Path, data: bytes) -> bool:
    """Create ``path`` with ``data`` mode 0600, atomically, never replacing.

    Writes a temp file, fsyncs it, reads it back and compares, then hard-links it
    into place: the final path either does not exist or holds the complete,
    verified content, and a second creator gets False instead of overwriting.
    Returns True when this call created it.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BIN, 0o600)
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        with open(tmp, "rb") as f:
            if f.read() != data:
                raise OSError("file did not read back")
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        except OSError:
            # No hard links here: the keywrap lock makes check-then-rename safe.
            if _exists(path):
                return False
            os.replace(tmp, path)
        _fsync_dir(path.parent)
        return True
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _replace_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BIN, 0o600)
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(path.parent)


def _append_lines(path: Path, entries: list[dict]) -> None:
    """Append JSON lines and fsync (file, and its directory when new). Caller holds the lock.

    Every byte is written or this raises, and a failed append is truncated back
    to its starting size, so a half-written entry never stays. A crash can still
    leave a torn last line with no newline; the next append starts a new line
    instead of gluing onto it. Readers skip lines that do not parse.
    """
    data = b"".join((json.dumps(e, separators=(",", ":")) + "\n").encode("utf-8") for e in entries)
    new = not _exists(path)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND | _BIN, 0o600)
    try:
        size = os.fstat(fd).st_size
        try:
            if size:
                os.lseek(fd, size - 1, os.SEEK_SET)
                if os.read(fd, 1) != b"\n":
                    data = b"\n" + data
            _write_all(fd, data)
            os.fsync(fd)
        except BaseException:
            try:
                os.ftruncate(fd, size)
                os.fsync(fd)
            except OSError:
                pass
            raise
    finally:
        os.close(fd)
    if new:
        _fsync_dir(path.parent)


def _set_aside(path: Path) -> None:
    """Rename ``path`` to a free ``*.given-up`` name. Nothing is deleted or replaced."""
    to, i = path.with_name(path.name + ".given-up"), 1
    while _exists(to):
        i += 1
        to = path.with_name(f"{path.name}.given-up-{i}")
    os.rename(path, to)
    _fsync_dir(path.parent)


def _append_checked(path: Path, entry: dict, opens) -> None:
    """Append one wrap, read it back from the log and open it. Caller holds the lock.

    ``opens(entry)`` says whether the entry as read gives the key that was wrapped.
    A wrap that does not is cut off again and WrapError is raised, so no line is ever
    written for it. The read may come from the page cache: this catches mistakes of
    ours and of the file system, not a disk that loses data later.
    """
    new = not _exists(path)
    start = 0 if new else os.stat(path).st_size
    _append_lines(path, [entry])
    try:
        with open(path, "rb") as f:
            f.seek(start)
            got, bad, torn = _parse_lines(f.read())
        if len(got) == 1 and not bad and not torn and opens(got[0]):
            return
    except (WrapError, OSError):
        pass
    if new:
        os.unlink(path)
    else:
        os.truncate(path, start)
    raise WrapError("a new wrap did not read back")


def _parse_lines(raw: bytes) -> tuple[list[dict], int, bool]:
    """(entries, unparseable_count, torn_tail). A final line with no newline is 'torn'."""
    torn = bool(raw) and not raw.endswith(b"\n")
    lines = raw.split(b"\n")
    if torn:
        lines = lines[:-1]  # the unfinished last line is not judged
    out: list[dict] = []
    bad = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            bad += 1
            continue
        if isinstance(obj, dict):
            out.append(obj)
        else:
            bad += 1
    return out, bad, torn


def _read_log(path: Path) -> tuple[list[dict], int, bool]:
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        return [], 0, False
    return _parse_lines(raw)


def _read_entries(path: Path) -> list[dict]:
    return _read_log(path)[0]


def _segments_valid(segs, size) -> bool:
    """``[[end, sha256-hex], ...]`` with strictly rising ends, the last equal to ``size``."""
    if not isinstance(segs, list):
        return False
    prev = 0
    for seg in segs:
        if not (isinstance(seg, list) and len(seg) == 2 and isinstance(seg[0], int) and not isinstance(seg[0], bool)
                and isinstance(seg[1], str) and len(seg[1]) == 64 and seg[0] > prev):
            return False
        prev = seg[0]
    return prev == size


def _hash_range(path: Path, start: int, end: int) -> str | None:
    """sha256 of ``path[start:end]``, or None if the file is shorter or unreadable."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start
            while left > 0:
                block = f.read(min(1 << 20, left))
                if not block:
                    return None
                h.update(block)
                left -= len(block)
    except OSError:
        return None
    return h.hexdigest()


def _count_entries(path: Path) -> int:
    """How many entries ``_read_entries`` would return, one line at a time (flat memory)."""
    n = 0
    try:
        with open(path, "rb") as f:
            for line in f:
                if not line.endswith(b"\n") or not line.strip():
                    continue  # an unfinished last line, or a blank one
                try:
                    obj = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(obj, dict):
                    n += 1
    except FileNotFoundError:
        return 0
    return n


# --------------------------------------------------------------------------
# Cross-process lock (keywrap's own: not the archive's), with a deadline
# --------------------------------------------------------------------------

try:  # pragma: no cover - platform split
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None
    import msvcrt as _msvcrt  # type: ignore[import-not-found]


class _LockState:
    def __init__(self) -> None:
        self.rlock = threading.RLock()
        self.depth = 0
        self.fd: int | None = None


_INDEXES: "weakref.WeakSet" = weakref.WeakSet()
_SEALERS: "weakref.WeakSet" = weakref.WeakSet()
_LOCKS: dict[tuple[str, str], _LockState] = {}
_LOCKS_GUARD = threading.Lock()


def _after_fork_in_child() -> None:
    """A forked child starts with every keywrap lock free.

    A thread that held a lock at fork time does not exist in the child, so its
    thread lock would stay held forever and every wrap in the child would time out.
    The inherited flock descriptors are closed here (closing a duplicate does not
    release the parent's lock; the parent's thread does, when it finishes).
    """
    global _LOCKS_GUARD, _PROC_LOCK
    for idx in list(_INDEXES):
        idx._lock = threading.Lock()
    for sealer in list(_SEALERS):
        sealer._mu = threading.RLock()
    old = list(_LOCKS.values())
    _LOCKS.clear()
    _LOCKS_GUARD = threading.Lock()
    _PROC_LOCK = threading.Lock()
    for st in old:
        if st.fd is not None:
            try:
                os.close(st.fd)
            except OSError:
                pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


class _KeysLock:
    """Thread lock plus an flock on ``keys_dir/<lock file>``; re-entrant per thread.

    The wait is bounded (``timeout`` seconds, default LOCK_TIMEOUT): past it
    LockTimeout is raised, so a stuck holder never wedges a caller. ``which`` is
    ``"keys"`` (key creation and the hybrid log) or ``"spool"`` (spool keys and
    logs); a re-wrap takes both, always in that order.
    """

    def __init__(self, keys_dir: Path, which: str = "keys", timeout: float | None = None):
        self._dir = Path(keys_dir)
        self._file = LOCK_FILE if which == "keys" else SPOOL_LOCK_FILE
        self._timeout = LOCK_TIMEOUT if timeout is None else timeout
        key = (str(self._dir.absolute()), self._file)
        with _LOCKS_GUARD:
            self._state = _LOCKS.setdefault(key, _LockState())

    def __enter__(self):
        st = self._state
        deadline = time.monotonic() + self._timeout
        if not st.rlock.acquire(timeout=max(self._timeout, 0)):
            raise LockTimeout("keywrap lock is busy")
        try:
            if st.depth == 0:
                _ensure_dir(self._dir)
                fd = os.open(self._dir / self._file, os.O_RDWR | os.O_CREAT | _BIN, 0o600)
                try:
                    while True:
                        try:
                            if _fcntl is not None:
                                _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                            else:  # pragma: no cover
                                _msvcrt.locking(fd, _msvcrt.LK_NBLCK, 1)
                            break
                        except OSError as exc:
                            if _fcntl is not None and exc.errno not in (11, 35):  # EAGAIN / EWOULDBLOCK
                                raise
                            if time.monotonic() >= deadline:
                                raise LockTimeout("keywrap lock is busy") from None
                            time.sleep(0.01)
                except BaseException:
                    os.close(fd)
                    raise
                st.fd = fd
            st.depth += 1
        except BaseException:
            st.rlock.release()
            raise
        return self

    def __exit__(self, *exc):
        st = self._state
        st.depth -= 1
        if st.depth == 0 and st.fd is not None:
            try:
                if _fcntl is not None:
                    _fcntl.flock(st.fd, _fcntl.LOCK_UN)
                else:  # pragma: no cover
                    _msvcrt.locking(st.fd, _msvcrt.LK_UNLCK, 1)
            finally:
                os.close(st.fd)
                st.fd = None
        st.rlock.release()
        return False


# --------------------------------------------------------------------------
# Wrap formats
# --------------------------------------------------------------------------


def _wrap_info(*, v, alg, line_key, dek_id, kid) -> bytes:
    """The HPKE ``info`` string. Every bound field feeds the key schedule."""
    body = json.dumps([v, alg, line_key, dek_id, kid], separators=(",", ":")).encode("utf-8")
    return b"taosmd/dek-wrap\x00" + body


def _spool_aad(v, alg, line_key, dek_id, kid) -> bytes:
    body = json.dumps([v, alg, line_key, dek_id, kid], separators=(",", ":")).encode("utf-8")
    return b"taosmd/dek-spool\x00" + body


def _check_format(entry: dict, alg: str) -> None:
    v = entry.get("v")
    if isinstance(v, bool) or v != V:
        raise UnsupportedFormat(f"unsupported wrap format version {v!r}; this build reads version {V}")
    if entry.get("alg") != alg:
        raise UnsupportedFormat(f"unsupported wrap algorithm {entry.get('alg')!r}")


def _need_str(entry: dict, *names: str) -> None:
    for n in names:
        if not isinstance(entry.get(n), str):
            raise WrapError(f"wrap entry field {n} is missing or not text")


_HEX16 = re.compile(r"[0-9a-f]{16}")


class _Keys:
    """The install key pair (``private`` is None when only the public key is usable)."""

    def __init__(self, kid: str, public, private=None, ident=None, public_file="ok"):
        self.kid = kid
        self.public = public
        self.private = private
        self.ident = ident  # (dev, ino, mtime_ns, size) of the private key file when loaded
        self.public_file = public_file  # "ok", "missing", "mismatch" or "damaged"
        self.bad: str | None = None  # sticky failure reason for THIS key identity
        self.tested = False  # the self-test (wrap and open) passed for this identity


def _ident(path: Path):
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


def _kid_of(v, alg, x_pub_b64: str, m_pub_b64: str) -> str:
    body = json.dumps([v, alg, x_pub_b64, m_pub_b64], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _public_doc(x_pub: bytes, m_pub: bytes) -> dict:
    xb, mb = _b64e(x_pub), _b64e(m_pub)
    return {
        "v": V,
        "alg": ALG_KEYFILE,
        "x25519_public": xb,
        "mlkem768_public": mb,
        "kid": _kid_of(V, ALG_KEYFILE, xb, mb),
    }


def _hybrid_public(x_pub: bytes, m_pub: bytes):
    from cryptography.hazmat.primitives.asymmetric import mlkem, x25519

    hpke = _load_hpke()
    return hpke.MLKEM768X25519PublicKey(
        mlkem.MLKEM768PublicKey.from_public_bytes(m_pub),
        x25519.X25519PublicKey.from_public_bytes(x_pub),
    )


def _suite():
    hpke = _load_hpke()
    return hpke.Suite(hpke.KEM.MLKEM768_X25519, hpke.KDF.HKDF_SHA256, hpke.AEAD.AES_256_GCM)


def _parse_public(path: Path) -> tuple[dict, bytes, bytes]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise WrapError("public key file is not an object")
    if doc.get("v") != V or doc.get("alg") != ALG_KEYFILE:
        raise UnsupportedFormat("public key file has an unknown version or algorithm")
    xb, mb = doc.get("x25519_public"), doc.get("mlkem768_public")
    x_pub, m_pub = _b64d(xb, "x25519_public"), _b64d(mb, "mlkem768_public")
    if len(x_pub) != 32 or len(m_pub) != 1184:
        raise WrapError("public key has the wrong size")
    if doc.get("kid") != _kid_of(V, ALG_KEYFILE, xb, mb):
        raise WrapError("public key id does not match its content")
    return doc, x_pub, m_pub


def _parse_private(path: Path):
    from cryptography.hazmat.primitives.asymmetric import mlkem, x25519

    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise WrapError("key file is not an object")
    if doc.get("v") != V or doc.get("alg") != ALG_KEYFILE:
        raise UnsupportedFormat("key file has an unknown version or algorithm")
    x_raw = _b64d(doc.get("x25519_private"), "x25519_private")
    seed = _b64d(doc.get("mlkem768_seed"), "mlkem768_seed")
    if len(x_raw) != 32 or len(seed) != 64:
        raise WrapError("private key has the wrong size")
    return (
        x25519.X25519PrivateKey.from_private_bytes(x_raw),
        mlkem.MLKEM768PrivateKey.from_seed_bytes(seed),
    )


def _load_keys(keys_dir: Path, *, mint: bool, repair: bool = False) -> tuple[_Keys | None, str | None]:
    """Open the install key. Never raises for a bad key.

    Returns ``(keys, reason)``. ``(None, None)``: no key files exist (and ``mint``
    is False). ``reason`` set: the key exists but is not usable; ``keys`` may
    still hold a usable public half. A key that exists is NEVER replaced, and
    none is minted when any listing fails or hybrid wraps already exist (the key
    was lost, not never made).
    """
    priv_p, pub_p = keys_dir / PRIVATE_KEY_FILE, keys_dir / PUBLIC_KEY_FILE
    try:
        have_priv, have_pub = _exists(priv_p), _exists(pub_p)
        if not have_priv and not have_pub:
            names = _scan(keys_dir / WRAPS_DIR)
            if any(n.endswith(".jsonl") and not n.startswith("spool-") for n in names):
                return None, "key_unreadable"
    except OSError:
        return None, "key_unreadable"
    if not have_priv and not have_pub:
        if not mint:
            return None, None
        return _mint(keys_dir)
    try:
        if have_priv:
            if os.name == "posix":
                try:
                    st = os.stat(priv_p)
                    if (st.st_mode & 0o077) and st.st_uid == os.getuid():
                        os.chmod(priv_p, 0o600)
                except OSError:
                    pass
            ident = _ident(priv_p)
            x_priv, m_priv = _parse_private(priv_p)
            x_pub = x_priv.public_key().public_bytes_raw()
            m_pub = m_priv.public_key().public_bytes_raw()
            doc = _public_doc(x_pub, m_pub)
            pub_state = "ok"
            if have_pub:
                # The private half is authoritative: a damaged public file is
                # reported, an intact one that the private half does not
                # reproduce means the private key is damaged or swapped.
                try:
                    _, fx, fm = _parse_public(pub_p)
                    if (fx, fm) != (x_pub, m_pub):
                        pub_state = "mismatch"
                except Exception:
                    pub_state = "damaged"
            else:
                pub_state = "missing"
            if pub_state != "mismatch":
                # Hybrid logs that exist but name another key mean this private
                # key is not the one earlier wraps were made to (a damaged seed
                # still derives *a* key). Never accept a silent new identity.
                logs = {n[:-len(".jsonl")] for n in _scan(keys_dir / WRAPS_DIR)
                        if n.endswith(".jsonl") and not n.startswith("spool-")}
                if logs and doc["kid"] not in logs:
                    pub_state = "mismatch"
            if pub_state == "mismatch":
                # Earlier wraps name the public key's id and would not open.
                # Never seal to the new identity, and never publish a public file
                # for it; keep the key for reveal only.
                hpke = _load_hpke()
                hp = hpke.MLKEM768X25519PrivateKey(m_priv, x_priv)
                bad = _Keys(doc["kid"], hp.public_key(), hp, ident, pub_state)
                bad.bad = "roundtrip_failed"
                return bad, "roundtrip_failed"
            if pub_state == "missing" and repair:
                # Only a key that passes its round trip may publish a public file.
                hp = _load_hpke().MLKEM768X25519PrivateKey(m_priv, x_priv)
                if _roundtrip(_Keys(doc["kid"], hp.public_key(), hp)):
                    try:
                        with _KeysLock(keys_dir):
                            if _create_new(pub_p, json.dumps(doc, separators=(",", ":")).encode()):
                                pub_state = "ok"
                    except OSError:
                        pass  # a read-only keys dir can still use the key in memory
            hpke = _load_hpke()
            hybrid_priv = hpke.MLKEM768X25519PrivateKey(m_priv, x_priv)
            return _Keys(doc["kid"], hybrid_priv.public_key(), hybrid_priv, ident, pub_state), None
        doc, x_pub, m_pub = _parse_public(pub_p)
        return _Keys(doc["kid"], _hybrid_public(x_pub, m_pub), None), "key_unreadable"
    except Exception:
        return None, "key_unreadable"


def _mint(keys_dir: Path) -> tuple[_Keys | None, str | None]:
    from cryptography.hazmat.primitives.asymmetric import mlkem, x25519

    try:
        with _KeysLock(keys_dir):
            # Another process may have created the pair while we waited, and the
            # guard against minting over a lost key must be re-checked under the lock.
            priv_p, pub_p = keys_dir / PRIVATE_KEY_FILE, keys_dir / PUBLIC_KEY_FILE
            if _exists(priv_p) or _exists(pub_p):
                return _load_keys(keys_dir, mint=False, repair=True)
            names = _scan(keys_dir / WRAPS_DIR)
            if any(n.endswith(".jsonl") and not n.startswith("spool-") for n in names):
                return None, "key_unreadable"
            x = x25519.X25519PrivateKey.generate()
            m = mlkem.MLKEM768PrivateKey.generate()
            doc = {
                "v": V,
                "alg": ALG_KEYFILE,
                "x25519_private": _b64e(x.private_bytes_raw()),
                "mlkem768_seed": _b64e(m.private_bytes_raw()),
            }
            if not _create_new(priv_p, json.dumps(doc, separators=(",", ":")).encode()):
                return _load_keys(keys_dir, mint=False, repair=True)
            _crash("key_created")
            return _load_keys(keys_dir, mint=False, repair=True)
    except LockTimeout:
        return None, "lock_timeout"
    except OSError:
        return None, "keys_dir_unwritable"


def _roundtrip(keys: _Keys) -> bool:
    """Wrap a random key to the public half and open it with the private half."""
    if keys.private is None:
        return False
    try:
        probe = os.urandom(32)
        info = _wrap_info(v=V, alg=ALG_WRAP, line_key="selftest", dek_id="selftest", kid=keys.kid)
        suite = _suite()
        return suite.decrypt(suite.encrypt(probe, keys.public, info=info), keys.private, info=info) == probe
    except Exception:
        return False


def _probe_writable(keys_dir: Path) -> bool:
    """Could keys be written here? Looks only; creates nothing (reads must not write)."""
    p = keys_dir
    try:
        if _exists(p):
            return p.is_dir() and os.access(p, os.W_OK | os.X_OK)
        while True:
            p = p.parent
            if _exists(p):
                return p.is_dir() and os.access(p, os.W_OK | os.X_OK)
            if p == p.parent:
                return False
    except OSError:
        return False


class _LogIndex:
    """Incremental ``dek_id -> (offset, length)`` index of append-only wrap logs.

    Holds two small ints per entry, never the entry: the entry is read from the
    file on demand, so memory grows by a few dozen bytes per wrap, not by the
    size of the wrap (about 1.6 KB).
    """

    def __init__(self) -> None:
        self._files: dict[str, list] = {}  # path -> [ino, scanned_to, {dek_id: [(offset, length), ...]}]
        self._lock = threading.Lock()
        _INDEXES.add(self)

    def clear(self) -> None:
        with self._lock:
            self._files.clear()

    def entries_held(self) -> int:
        with self._lock:
            return sum(len(v) for rec in self._files.values() for v in rec[2].values())

    def lookup(self, path: Path, dek_id: str) -> list[dict]:
        key = str(path)
        with self._lock:
            try:
                st = os.stat(path)
            except FileNotFoundError:
                self._files.pop(key, None)
                return []
            rec = self._files.get(key)
            if rec is None or rec[0] != st.st_ino or st.st_size < rec[1]:
                rec = [st.st_ino, 0, {}]
                self._files[key] = rec
            try:
                f = open(path, "rb")
            except FileNotFoundError:  # re-wrapped away between the stat and the open
                self._files.pop(key, None)
                return []
            with f:
                if st.st_size > rec[1]:
                    f.seek(rec[1])
                    pos = rec[1]
                    for line in f:  # buffered, one line at a time
                        if not line.endswith(b"\n"):
                            break  # a torn tail waits for its newline
                        try:
                            obj = json.loads(line)
                        except (ValueError, UnicodeDecodeError):
                            obj = None
                        d = obj.get("dek_id") if isinstance(obj, dict) else None
                        if isinstance(d, str):
                            rec[2].setdefault(d, []).append((pos, len(line)))
                        pos += len(line)
                    rec[1] = pos
                out: list[dict] = []
                for off, length in rec[2].get(dek_id, ()):
                    f.seek(off)
                    try:
                        obj = json.loads(f.read(length))
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if isinstance(obj, dict) and obj.get("dek_id") == dek_id:
                        out.append(obj)  # an entry that names another DEK is never returned
                return out


class _HybridView:
    """``get(dek_id, default)`` over a wrap log through the offset index."""

    def __init__(self, index: _LogIndex, path: Path):
        self._index, self._path = index, path

    def get(self, dek_id, default=()):
        return self._index.lookup(self._path, dek_id) or default


class Sealer:
    """Wraps data keys for one ``keys_dir`` and owns the sealing state.

    ``open()`` never raises. It looks at the library and at any existing key
    (read-only: no key is created until the first secret needs sealing) and sets
    ``state``; afterwards ``state`` follows the last real outcome:

    ``ready``        the last wrap was hybrid (or none yet and hybrid looks usable)
    ``spooled``      the last wrap was a spool wrap; ``reason`` says why hybrid was not used
    ``unavailable``  the last wrap failed completely; the archive redacts and says so

    Hybrid is retried (no sooner than HYBRID_RETRY_SECONDS after a failure), so a
    transient fault does not demote a process for its whole life.
    """

    def __init__(self, keys_dir, refuse: str | None = None):
        self.keys_dir = Path(keys_dir)
        self.refuse = refuse
        self.state = "unavailable"
        self.reason: str | None = "sealing_error"
        self.kid: str | None = None
        self._keys: _Keys | None = None
        # The id of the install key this store sealed with, from the store itself (set by
        # the archive). While it is set, no other key is minted or sealed to.
        self.known_kid: str | None = None
        self._had_key = False
        self._capable = False  # hybrid can work on this install (library + ML-KEM)
        self._aes_ok = False
        self._open_reason: str | None = "sealing_error"
        self._hybrid_retry_at = 0.0
        self.counts = {"hybrid": 0, "spooled": 0, "redacted": 0, "lock_waits": 0, "lock_redacted": 0, "rewrap_aborted": 0}
        self._spool_counts: dict[str, int] = {}
        self._index = _LogIndex()
        self._mu = threading.RLock()  # one wrap or re-wrap step at a time per Sealer
        self._spooled_here = False  # this process wrote a spool wrap that no drain has looked at
        self.drain_due = False  # ... and hybrid has worked since: the spool can be drained now
        _SEALERS.add(self)
        self._token = next(_TOKENS)
        self._finalizer = weakref.finalize(self, _drop_state, self._token)

    # ---------------------------------------------------------------- state

    def _set(self, state: str, reason: str | None) -> None:
        self.state, self.reason = state, reason
        with _PROC_LOCK:
            _PROC_STATES[self._token] = state
            _PROC_DIRS[self._token] = self.keys_dir
        if reason is not None:
            _log_once(reason)

    def close(self) -> None:
        self._finalizer()

    def give_up_key(self) -> bool:
        """Clear the way for another install key. False: the known key works, nothing is done.

        Files that would block a new key are renamed to ``*.given-up``, never deleted, so
        a key that turns up later can be put back: first the hybrid logs (they name the
        old key), then, only if the key files still do not work, those too. Raises when
        this install cannot judge a key (no ML-KEM) or the locks are busy.
        """
        with self._mu:
            if not (self._capable and self._aes_ok):
                raise RuntimeError("the hybrid wrap does not work on this install, so a key cannot be judged; "
                                   "see sealing_status()")
            with _KeysLock(self.keys_dir), _KeysLock(self.keys_dir, "spool"):
                keys, reason = _load_keys(self.keys_dir, mint=False)
                if reason is None:
                    return keys is None or bool(self.known_kid) and keys.kid != self.known_kid
                wdir = self.keys_dir / WRAPS_DIR
                for n in _scan(wdir):
                    if n.endswith(".jsonl") and not n.startswith("spool-"):
                        _set_aside(wdir / n)
                if _load_keys(self.keys_dir, mint=False)[1] is not None:
                    for n in (PRIVATE_KEY_FILE, PUBLIC_KEY_FILE):
                        if _exists(self.keys_dir / n):
                            _set_aside(self.keys_dir / n)
                return True

    def reopen(self) -> None:
        """Look at the key files again, as on open."""
        with self._mu:
            self._hybrid_retry_at = 0.0
            self.open()
            # Spooled records wait for the key that is now accepted.
            self.drain_due = False
            self._spooled_here = True

    def open(self) -> None:
        try:
            self._open()
        except Exception:
            self._set("unavailable", "sealing_error")

    def _open(self) -> None:
        self._keys, self.kid, self._had_key = None, None, False
        self._capable = self._aes_ok = False
        if self.refuse:
            self._open_reason = self.refuse
            self._set("unavailable", self.refuse)
            return
        try:
            _load_aesgcm()
            self._aes_ok = True
        except ImportError:
            self._open_reason = "crypto_missing"
            self._set("unavailable", "crypto_missing")
            return
        try:
            _load_hpke()
        except ImportError:
            self._open_reason = "crypto_old"
            self._set("spooled", "crypto_old")
            return
        if not _mlkem_supported():
            self._open_reason = "mlkem_unsupported"
            self._set("spooled", "mlkem_unsupported")
            return
        self._capable = True  # hybrid can work here; a fixed directory is picked up on retry
        if not _probe_writable(self.keys_dir):
            # Sealing is not possible yet, but opening for reading and reveal still
            # is, and every wrap retries (a directory fixed later works again).
            self._open_reason = "keys_dir_unwritable"
            self._set("unavailable", "keys_dir_unwritable")
            return
        keys, reason = _load_keys(self.keys_dir, mint=False)
        if keys is not None:
            self._keys, self.kid, self._had_key = keys, keys.kid, True
        if reason is not None:
            if keys is not None:
                keys.bad = reason
            self._open_reason = reason
            self._set("spooled", reason)
            return
        if self.known_kid and (keys is None or keys.kid != self.known_kid):
            self._open_reason = "key_replaced"
            self._set("spooled", "key_replaced")
            return
        if keys is not None and not _roundtrip(keys):
            keys.bad = "roundtrip_failed"  # sticky until the key file changes
            self._open_reason = "roundtrip_failed"
            self._set("spooled", "roundtrip_failed")
            return
        if keys is not None:
            keys.tested = True
        self._open_reason = None
        self._set("ready", None)  # no key yet is fine: minted when a secret first needs it

    def _orphan_spool_keys(self) -> int | None:
        try:
            logs = {n[len("spool-"):-len(".jsonl")] for n in _scan(self.keys_dir / WRAPS_DIR)
                    if n.startswith("spool-") and n.endswith(".jsonl")}
            return sum(1 for n in _scan(self.keys_dir / SPOOL_DIR) if n.endswith(".key") and n[:-4] not in logs)
        except OSError:
            return None

    def _spool_remaining(self, name: str) -> int:
        """Entries in a spool file not yet moved to the hybrid log (a finished
        prefix, noted in the progress file, no longer counts)."""
        path = self.keys_dir / WRAPS_DIR / name
        total = _count_entries(path)
        keys = self._keys
        if keys is not None:
            try:
                prog = self._read_progress(name[len("spool-"):-len(".jsonl")], keys.kid, path.stat().st_size)
            except OSError:
                prog = None
            if prog is not None:
                return max(0, total - prog["entries"])
        return total

    def status(self) -> dict:
        text, fix = describe(self.reason)
        spooled: int | None = 0
        try:
            for n in _scan(self.keys_dir / WRAPS_DIR):
                if n.startswith("spool-") and n.endswith(".jsonl"):
                    spooled += self._spool_remaining(n)
        except OSError:
            spooled = None
        return {
            "state": self.state,
            "reason": self.reason,
            "message": text,
            "fix": fix,
            "counts": dict(self.counts),
            "spooled_entries": spooled,
            "unsynced_key_dirs": _unsynced_dirs(self.keys_dir),
            "orphan_spool_keys": self._orphan_spool_keys(),
            "public_key_file": self._keys.public_file if self._keys else None,
            "reveal": bool(self._keys and self._keys.private is not None and not self._keys.bad),
        }

    # ---------------------------------------------------------------- hybrid

    def sealing_kid(self) -> str | None:
        """The id of the tested install key, once hybrid wraps to it exist. Else None."""
        keys = self._keys
        if keys is None or not keys.tested or keys.bad or keys.public_file == "mismatch":
            return None
        try:
            return keys.kid if _exists(self._hybrid_log(keys.kid)) else None
        except OSError:
            return None

    def _ensure_hybrid(self) -> _Keys:
        """The usable install key, and only the one this store is known to seal with."""
        keys = self._usable_key()
        if self.known_kid and keys.kid != self.known_kid:
            raise SealingUnavailable("key_replaced")
        return keys

    def _usable_key(self) -> _Keys:
        """The usable install key, re-checked against the file on disk each time.

        A key file that changed or vanished since it was loaded is reloaded, never
        trusted from memory: sealing to a key whose file is gone would write wraps
        nothing can open. A key is minted only when none was ever seen.
        """
        keys = self._keys
        if keys is not None and keys.private is not None:
            try:
                same = keys.ident == _ident(self.keys_dir / PRIVATE_KEY_FILE)
            except OSError:
                same = False
            if same:
                if keys.bad or keys.public_file == "mismatch":
                    raise SealingUnavailable(keys.bad or "roundtrip_failed")
                if keys.public_file == "missing":
                    again, _r = _load_keys(self.keys_dir, mint=False, repair=True)
                    if again is not None and again.private is not None and _r is None:
                        again.tested = keys.tested
                        self._keys = keys = again
                if not keys.tested:
                    # A key cached by a reveal has not been tested yet: the gate
                    # is per key identity, whoever loaded it first.
                    if not _roundtrip(keys):
                        keys.bad = "roundtrip_failed"
                        raise SealingUnavailable("roundtrip_failed")
                    keys.tested = True
                return keys
            keys, reason = _load_keys(self.keys_dir, mint=False, repair=True)
            if keys is not None and keys.private is not None:
                self._keys = keys  # remember the failure for this identity
            if keys is None or keys.private is None or reason is not None:
                raise SealingUnavailable(reason or "key_unreadable")
        else:
            mint = not self._had_key and not self.known_kid
            keys, reason = _load_keys(self.keys_dir, mint=mint, repair=True)
            if reason is not None or keys is None:
                if keys is None and reason is None:
                    reason = "key_replaced" if self.known_kid else "key_unreadable"
                raise SealingUnavailable(reason or "wrap_failed")
        self._keys, self.kid, self._had_key = keys, keys.kid, True
        if not _roundtrip(keys):
            keys.bad = "roundtrip_failed"
            raise SealingUnavailable("roundtrip_failed")
        keys.tested = True
        return keys

    def _hybrid_log(self, kid: str) -> Path:
        return self.keys_dir / WRAPS_DIR / f"{kid}.jsonl"

    def _hybrid_entry(self, keys: _Keys, dek: bytes, dek_id: str, line_key: str) -> dict:
        info = _wrap_info(v=V, alg=ALG_WRAP, line_key=line_key, dek_id=dek_id, kid=keys.kid)
        wrapped = _suite().encrypt(dek, keys.public, info=info)
        return {
            "v": V,
            "alg": ALG_WRAP,
            "line_key": line_key,
            "dek_id": dek_id,
            "recipient_kid": keys.kid,
            "wrapped_dek": _b64e(wrapped),
        }

    def _hybrid_wrap(self, dek: bytes, dek_id: str, line_key: str) -> None:
        keys = self._ensure_hybrid()
        entry = self._hybrid_entry(keys, dek, dek_id, line_key)
        with _KeysLock(self.keys_dir):
            _ensure_dir(self.keys_dir / WRAPS_DIR)
            _append_checked(self._hybrid_log(keys.kid), entry, lambda e: self._open_hybrid(e) == dek)
        _crash("hybrid_appended")

    def _open_raw(self, wrapped: bytes, info: bytes) -> bytes:
        keys = self._keys
        if keys is None or keys.private is None:
            raise RevealUnavailable("the install key is not available")
        return _suite().decrypt(wrapped, keys.private, info=info)

    # ----------------------------------------------------------------- spool

    def _spool_log(self, skid: str) -> Path:
        return self.keys_dir / WRAPS_DIR / f"spool-{skid}.jsonl"

    def _spool_key_path(self, skid: str) -> Path:
        return self.keys_dir / SPOOL_DIR / f"{skid}.key"

    def _read_spool_key(self, skid: str) -> bytes:
        if not _HEX16.fullmatch(skid):
            raise WrapError("bad spool key id")
        try:
            key = self._spool_key_path(skid).read_bytes()
        except OSError:
            raise WrapError("spool key is not available") from None
        if len(key) != 32:
            raise WrapError("spool key is damaged")
        return key

    def _spool_count(self, skid: str) -> int:
        if skid not in self._spool_counts:
            self._spool_counts[skid] = _count_entries(self._spool_log(skid))
        return self._spool_counts[skid]

    def _spool_key_locked(self) -> tuple[str, bytes]:
        sdir = self.keys_dir / SPOOL_DIR
        _ensure_dir(sdir)
        _ensure_dir(self.keys_dir / WRAPS_DIR)
        cur = sdir / "current"
        try:
            skid = cur.read_text(encoding="ascii").strip()
        except OSError:
            skid = ""
        if _HEX16.fullmatch(skid):
            try:
                key = self._read_spool_key(skid)
            except WrapError:
                key = None
            if key is not None and self._spool_count(skid) < SPOOL_ROTATE_AT:
                return skid, key
        # A new spool key. An existing, damaged one is left alone, never replaced.
        skid = secrets.token_hex(8)
        key = os.urandom(32)
        path = self._spool_key_path(skid)
        if not _create_new(path, key):
            raise WrapError("spool key id collision")
        _fsync_dir(sdir)
        _crash("spool_key_created")
        if path.read_bytes() != key:  # read back before first use
            raise WrapError("spool key did not read back")
        _replace_atomic(cur, skid.encode("ascii"))
        _crash("spool_current_written")
        self._spool_counts[skid] = 0
        return skid, key

    def _spool_wrap(self, dek: bytes, dek_id: str, line_key: str) -> None:
        AESGCM = _load_aesgcm()
        with _KeysLock(self.keys_dir, "spool"):
            skid, key = self._spool_key_locked()
            nonce = os.urandom(12)
            ct = AESGCM(key).encrypt(nonce, dek, _spool_aad(V, ALG_SPOOL, line_key, dek_id, skid))
            _append_checked(
                self._spool_log(skid),
                {
                    "v": V,
                    "alg": ALG_SPOOL,
                    "line_key": line_key,
                    "dek_id": dek_id,
                    "kid": skid,
                    "nonce": _b64e(nonce),
                    "wrapped_dek": _b64e(ct),
                },
                lambda e: self._open_spool(e) == dek,
            )
            self._spool_counts[skid] = self._spool_count(skid) + 1
            _crash("spool_appended")

    # ------------------------------------------------------------------ API

    def wrap(self, dek: bytes, dek_id: str, line_key: str | None = None) -> str:
        with self._mu:
            return self._wrap(dek, dek_id, line_key)

    def rewrap_step(self, it, timeout: float | None = None):
        """The next step of a ``rewrap_iter`` generator, or None when it is done.

        One step at a time per Sealer, so a re-wrap running in a worker thread never
        interleaves with a wrap's changes to the in-memory key and counters. With
        ``timeout`` it raises LockTimeout, and takes no step, when another wrap or
        step is still busy after that many seconds.
        """
        if not self._mu.acquire(timeout=-1 if timeout is None else max(timeout, 0)):
            raise LockTimeout("another key operation is still running")
        try:
            return next(it, None)
        finally:
            self._mu.release()

    def take_drain_due(self) -> bool:
        """True once after hybrid wraps work again and this process left spool wraps behind."""
        with self._mu:
            due, self.drain_due = self.drain_due, False
            if due:
                self._spooled_here = False
            return due

    def _wrap(self, dek: bytes, dek_id: str, line_key: str | None = None) -> str:
        """Wrap ``dek`` and persist the wrap (fsynced). Returns ``"hybrid"`` or ``"spool"``.

        Raises SealingUnavailable when neither works. Never returns plaintext
        or a classical-only wrap. Blocking (locks, fsync): callers on an event
        loop run it in a thread. Only Exception is caught: a simulated crash
        (BaseException) passes straight through. The state is set from this
        call's outcome.
        """
        line_key = line_key or secrets.token_hex(16)
        if self.refuse or not self._aes_ok and self._open_reason in ("crypto_missing", "keys_dir_in_archive"):
            raise SealingUnavailable(self.refuse or "crypto_missing")
        why = self._open_reason
        if self._capable and time.monotonic() >= self._hybrid_retry_at:
            try:
                self._hybrid_wrap(dek, dek_id, line_key)
                self.counts["hybrid"] += 1
                self._open_reason = None
                self._set("ready", None)
                self.drain_due = self._spooled_here
                return "hybrid"
            except SealingUnavailable as exc:
                why = exc.reason
            except LockTimeout:
                why = "lock_timeout"
            except Exception:
                why = "wrap_failed"
            self._hybrid_retry_at = time.monotonic() + HYBRID_RETRY_SECONDS
            self._open_reason = why
        elif self._capable:
            why = self._open_reason or "wrap_failed"
        try:
            for attempt in range(SPOOL_LOCK_TRIES):
                try:
                    self._spool_wrap(dek, dek_id, line_key)
                    break
                except LockTimeout:
                    # A line must not be written before its wrap is durable, so
                    # the record waits (bounded) rather than queueing the key in
                    # memory; only after every try is the secret redacted.
                    self.counts["lock_waits"] += 1
                    if attempt == SPOOL_LOCK_TRIES - 1:
                        raise
        except LockTimeout:
            self.counts["lock_redacted"] += 1
            self._set("unavailable", "lock_timeout")
            raise SealingUnavailable("lock_timeout") from None
        except Exception:
            reason = "keys_dir_unwritable" if not _probe_writable(self.keys_dir) else "spool_failed"
            self._set("unavailable", reason)
            raise SealingUnavailable(reason) from None
        self.counts["spooled"] += 1
        self._spooled_here = True
        self._set("spooled", why or "wrap_failed")
        return "spool"

    def get_dek(self, dek_id: str, line_key: str | None = None) -> bytes:
        """Open the DEK for ``dek_id`` from the wrap logs. KeyError if none names it.

        With ``line_key`` only wraps carrying that line key count: a wrap moved
        onto another record does not open it. One rescan on a miss covers a
        re-wrap in another process that moved the entry while we looked.
        """
        try:
            return self._get_dek(dek_id, line_key)
        except (KeyError, WrapError) as first:
            if isinstance(first, (UnsupportedFormat, RevealUnavailable)):
                raise
            self._index.clear()
            return self._get_dek(dek_id, line_key)

    def _get_dek(self, dek_id: str, line_key: str | None) -> bytes:
        wdir = self.keys_dir / WRAPS_DIR
        try:
            names = sorted(_scan(wdir), key=lambda n: (n.startswith("spool-"), n))
        except OSError:
            raise RevealUnavailable("the wrap logs cannot be listed right now") from None
        candidates: list[tuple[str, dict]] = []
        for n in names:
            if not n.endswith(".jsonl"):
                continue
            kind = "spool" if n.startswith("spool-") else "hybrid"
            for e in self._index.lookup(wdir / n, dek_id):
                if line_key is None or e.get("line_key") == line_key:
                    candidates.append((kind, e))
        if not candidates:
            raise KeyError(dek_id)
        first: Exception | None = None
        for kind, entry in candidates:
            try:
                return self._open_hybrid(entry) if kind == "hybrid" else self._open_spool(entry)
            except WrapError as exc:
                first = first or exc
        assert first is not None
        raise first

    def _open_hybrid(self, entry: dict) -> bytes:
        _check_format(entry, ALG_WRAP)
        _need_str(entry, "line_key", "dek_id", "recipient_kid", "wrapped_dek")
        wrapped = _b64d(entry["wrapped_dek"], "wrapped_dek")
        if self._keys is None or self._keys.private is None:
            keys, _reason = _load_keys(self.keys_dir, mint=False)
            if keys is None or keys.private is None:
                raise RevealUnavailable("the install key is not available")
            self._keys = keys
            self.kid = keys.kid
            self._had_key = True
        info = _wrap_info(
            v=entry["v"], alg=entry["alg"], line_key=entry["line_key"],
            dek_id=entry["dek_id"], kid=entry["recipient_kid"],
        )
        try:
            dek = self._open_raw(wrapped, info)
        except RevealUnavailable:
            raise
        except Exception:
            raise WrapError("a wrap did not open: wrong key or the entry was altered") from None
        if len(dek) != 32:
            raise WrapError("a wrap opened to the wrong size")
        return dek

    def _open_spool(self, entry: dict) -> bytes:
        _check_format(entry, ALG_SPOOL)
        _need_str(entry, "line_key", "dek_id", "kid", "nonce", "wrapped_dek")
        nonce = _b64d(entry["nonce"], "nonce")
        ct = _b64d(entry["wrapped_dek"], "wrapped_dek")
        if len(nonce) != 12:
            raise WrapError("spool nonce has the wrong size")
        key = self._read_spool_key(entry["kid"])
        aad = _spool_aad(entry["v"], entry["alg"], entry["line_key"], entry["dek_id"], entry["kid"])
        try:
            dek = _load_aesgcm()(key).decrypt(nonce, ct, aad)
        except Exception:
            raise WrapError("a spool wrap did not open: wrong key or the entry was altered") from None
        if len(dek) != 32:
            raise WrapError("a spool wrap opened to the wrong size")
        return dek

    # --------------------------------------------------------------- rewrap

    def rewrap_spool(self, batch: int | None = None) -> dict:
        """Run a whole re-wrap (see rewrap_iter) and return the merged report."""
        report = {"rewrapped": 0, "kept": 0, "failed": 0, "files_removed": 0}
        for step in self.rewrap_iter(batch):
            for k in report:
                report[k] += step.get(k, 0)
        return report

    def rewrap_iter(self, batch: int | None = None):
        """Move spooled DEKs to verified hybrid wraps, then drop closed spool files.

        A generator: it yields a partial report after each batch of at most
        ``batch`` entries and holds no lock between batches, so records and other
        processes are never stalled for long. Steps (each is crash safe: every DEK
        opens at every point, and a re-run finishes the job):

        1. close the active spool file (clear ``spool/current``);
        2. per closed spool file: open each entry, hybrid-wrap it (skipped when a
           verified hybrid wrap already exists: hybrid wins), open the new wrap
           and compare, append + fsync once per batch;
        3. read the hybrid log back and check every DEK of the file opens;
        4. only then unlink the whole spool file, then its key.

        Anything unparseable in a spool file is a FAILURE that keeps the file and
        key (only an unfinished final line is tolerated, and the file is still
        kept). A directory that cannot be listed aborts the pass. Spool keys that
        no log names are left alone and reported, never deleted.
        """
        batch = batch or REWRAP_BATCH
        if not (self._capable and self._aes_ok):
            return
        wdir, sdir = self.keys_dir / WRAPS_DIR, self.keys_dir / SPOOL_DIR
        try:
            if not any(n.startswith("spool-") for n in _scan(wdir)) and not _scan(sdir):
                return
            keys = self._ensure_hybrid()
        except (OSError, SealingUnavailable):
            return
        try:
            with _KeysLock(self.keys_dir), _KeysLock(self.keys_dir, "spool"):
                cur = sdir / "current"
                if _exists(cur):
                    cur.unlink()
                    _fsync_dir(sdir)
                _crash("rewrap_closed")
                closed = sorted(n for n in _scan(wdir) if n.startswith("spool-") and n.endswith(".jsonl"))
        except (OSError, LockTimeout):
            yield {"failed": 1}
            return
        for name in closed:
            yield from self._rewrap_file(keys, wdir / name, batch)

    def _hybrid_index(self, keys: _Keys):
        """The hybrid log as an on-demand view (offsets in memory, entries read when asked)."""
        return _HybridView(self._index, self._hybrid_log(keys.kid))

    def _matching_entry(self, idx: dict, dek_id: str, dek: bytes) -> dict | None:
        for e in idx.get(dek_id, ()):
            try:
                if self._open_hybrid(e) == dek:
                    return e
            except WrapError:
                continue
        return None

    def _opens_to(self, idx: dict, dek_id: str, dek: bytes) -> bool:
        return self._matching_entry(idx, dek_id, dek) is not None

    def _install_key_unchanged(self, keys: _Keys, deep: bool = False) -> bool:
        """The key this pass verified against is still the one on disk."""
        try:
            if _ident(self.keys_dir / PRIVATE_KEY_FILE) != keys.ident:
                return False
        except OSError:
            return False
        if deep:
            again, reason = _load_keys(self.keys_dir, mint=False)
            return again is not None and reason is None and again.kid == keys.kid
        return True

    def _abort_rewrap(self, kept: int) -> dict:
        self.counts["rewrap_aborted"] += 1
        logger.error("a re-wrap stopped: the install key changed or vanished while it ran; "
                     "spool keys were kept")
        return {"kept": kept}

    # -- progress of one closed spool file ---------------------------------
    #
    # A big spool file is moved in steps of ``batch`` entries, and what a pass
    # finished is written down (``spool/<skid>.progress``, replaced atomically,
    # monotonic) so the next open continues instead of starting over: every
    # bounded drain moves entries out of the spool. The note is only a hint. It is
    # bound to the hybrid key id and to the exact size of the file, and a note
    # that does not match is ignored (the whole file is done again, which is
    # safe: a DEK that already has a verified hybrid wrap is skipped).

    def _progress_path(self, skid: str) -> Path:
        return self.keys_dir / SPOOL_DIR / f"{skid}.progress"

    def _read_progress(self, skid: str, kid: str, size: int) -> dict | None:
        try:
            doc = json.loads(self._progress_path(skid).read_bytes())
        except (OSError, ValueError):
            return None
        if not isinstance(doc, dict) or doc.get("v") != 1 or doc.get("kid") != kid or doc.get("size") != size:
            return None
        if doc.get("phase") not in ("wrap", "verify") or not isinstance(doc.get("torn"), bool):
            return None
        for k in ("offset", "entries", "opened", "failed", "bad"):
            v = doc.get(k)
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                return None
        if doc["offset"] > size:
            return None
        h = doc.get("h")
        if not (isinstance(h, dict) and isinstance(h.get("dev"), int) and isinstance(h.get("ino"), int)
                and isinstance(h.get("size"), int) and isinstance(h.get("tail"), str)
                and isinstance(h.get("last_id"), str) and isinstance(h.get("last"), str)
                and _segments_valid(h.get("segs"), h.get("size"))):
            doc["h"] = None
        return doc

    @staticmethod
    def _progress_rank(doc: dict) -> tuple[int, int]:
        return (1 if doc["phase"] == "verify" else 0, doc["offset"])

    def _save_progress(self, skid: str, keys: _Keys, size: int, doc: dict) -> None:
        doc = {"v": 1, "kid": keys.kid, "size": size, **doc}
        try:
            with _KeysLock(self.keys_dir, "spool"):
                old = self._read_progress(skid, keys.kid, size)
                if old is not None and self._progress_rank(old) > self._progress_rank(doc):
                    return  # another process got further
                # No fsync: the note is a hint, a lost or torn one is ignored, and the
                # hybrid wraps it speaks of were fsynced before it was written.
                path = self._progress_path(skid)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
                try:
                    tmp.write_bytes(json.dumps(doc, separators=(",", ":")).encode())
                    os.replace(tmp, path)
                except BaseException:
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    raise
        except (OSError, LockTimeout):
            pass  # only a hint: the next pass does a little more work

    def _drop_progress(self, skid: str) -> None:
        try:
            self._progress_path(skid).unlink()
        except OSError:
            pass

    # -- what a verify rests on ------------------------------------------------
    #
    # Only the wrap phase may be skipped from a note. A spool file and its key are
    # deleted only after a verify that read every spool entry, from entry 0, against
    # the hybrid log as it is on disk. A verify too long for one drain may be resumed
    # in a later pass, but only if the hybrid log is demonstrably the same file it
    # was read from: same device and inode, not shorter, the same last 4 KiB before
    # the noted size, and the hybrid entry that matched the last verified spool entry
    # unchanged. In any doubt the verify starts again from entry 0.

    @staticmethod
    def _canon_hash(entry: dict) -> str:
        return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def _hybrid_binding(self, keys: _Keys, segs: list, last: tuple[str, str]) -> dict | None:
        """What a resumed verify may trust: the hashed segments of the hybrid log and where it was read."""
        path = self._hybrid_log(keys.kid)
        size = segs[-1][0] if segs else 0
        try:
            st = os.stat(path)
            n = min(size, HYBRID_TAIL_BYTES)
            with open(path, "rb") as f:
                f.seek(size - n)
                tail = f.read(n)
        except OSError:
            return None
        if len(tail) != n:
            return None
        return {"dev": st.st_dev, "ino": st.st_ino, "size": size, "tail": hashlib.sha256(tail).hexdigest(),
                "last_id": last[0], "last": last[1], "segs": [list(x) for x in segs]}

    def _binding_holds(self, keys: _Keys, h: dict | None) -> bool:
        """Cheap check for a resume: the same file, not shorter, the same tail and last entry.

        The segments before it are trusted here without being hashed again; the delete
        gate (``_segments_hold``) hashes every one of them.
        """
        if not h:
            return False
        path = self._hybrid_log(keys.kid)
        try:
            st = os.stat(path)
            if st.st_dev != h["dev"] or st.st_ino != h["ino"] or st.st_size < h["size"]:
                return False
            n = min(h["size"], HYBRID_TAIL_BYTES)
            with open(path, "rb") as f:
                f.seek(h["size"] - n)
                if hashlib.sha256(f.read(n)).hexdigest() != h["tail"]:
                    return False
        except OSError:
            return False
        if not h["last_id"]:
            return True
        return any(self._canon_hash(e) == h["last"] for e in self._index.lookup(path, h["last_id"]))

    def _segments_hold(self, keys: _Keys, segs: list) -> bool:
        """The delete gate: hash the hybrid log again, from 0, segment by segment, and compare."""
        if not segs:
            return False
        path = self._hybrid_log(keys.kid)
        prev = 0
        for end, digest in segs:
            if _hash_range(path, prev, end) != digest:
                return False
            prev = end
        return True

    @staticmethod
    def _spool_chunks(log: Path, start: int, batch: int):
        """``(entries, unparseable, torn, end_offset)`` for ``batch`` lines at a time from ``start``."""
        with open(log, "rb") as f:
            f.seek(start)
            pos = start
            while True:
                lines = []
                for _ in range(batch):
                    ln = f.readline()
                    if not ln:
                        break
                    lines.append(ln)
                if not lines:
                    return
                raw = b"".join(lines)
                pos += len(raw)
                entries, bad, torn = _parse_lines(raw)
                yield entries, bad, torn, pos

    @staticmethod
    def _at_line_start(log: Path, offset: int) -> bool:
        if offset == 0:
            return True
        try:
            with open(log, "rb") as f:
                f.seek(offset - 1)
                return f.read(1) == b"\n"
        except OSError:
            return False

    def _rewrap_file(self, keys: _Keys, log: Path, batch: int):
        skid = log.name[len("spool-"):-len(".jsonl")]
        try:
            size0 = log.stat().st_size
        except FileNotFoundError:
            yield {"kept": 0}  # nothing to verify: nothing is deleted
            return
        except OSError:
            yield {"failed": 1}
            return
        prog = self._read_progress(skid, keys.kid, size0)
        if prog is not None and not self._at_line_start(log, prog["offset"]):
            prog = None
        if prog is None:
            prog = {"phase": "wrap", "offset": 0, "entries": 0, "opened": 0, "failed": 0, "bad": 0, "torn": False}
        if prog["phase"] == "verify" and (prog["offset"] > 0 or prog.get("h")):
            if self._binding_holds(keys, prog.get("h")):
                binding = prog["h"]
            else:
                # The note cannot show that the hybrid log is the one it was verified
                # against: the verify starts again from entry 0 (the wrap is not redone).
                prog["offset"] = 0
                self._drop_progress(skid)
                binding = None
        else:
            binding = None
        failed, bad, torn = prog["failed"], prog["bad"], prog["torn"]
        n_entries, n_opened = prog["entries"], prog["opened"]
        try:
            if prog["phase"] == "wrap":
                for ents, nbad, ctorn, end in self._spool_chunks(log, prog["offset"], batch):
                    if not self._install_key_unchanged(keys):
                        yield self._abort_rewrap(n_entries + len(ents))
                        return
                    opened: list[tuple[str, bytes, dict]] = []
                    for e in ents:
                        try:
                            if e.get("kid") != skid:
                                raise WrapError("entry names another spool key")
                            opened.append((e["dek_id"], self._open_spool(e), e))
                        except (WrapError, KeyError):
                            failed += 1
                    try:
                        with _KeysLock(self.keys_dir):
                            _ensure_dir(self.keys_dir / WRAPS_DIR)
                            idx = self._hybrid_index(keys)  # once per batch, not once per DEK
                            fresh: list[dict] = []
                            for dek_id, dek, e in opened:
                                if self._opens_to(idx, dek_id, dek):
                                    continue
                                entry = self._hybrid_entry(keys, dek, dek_id, e["line_key"])
                                info = _wrap_info(v=V, alg=ALG_WRAP, line_key=e["line_key"], dek_id=dek_id, kid=keys.kid)
                                if self._open_raw(_b64d(entry["wrapped_dek"]), info) != dek:  # open the new wrap and compare
                                    failed += 1
                                    continue
                                fresh.append(entry)
                            if fresh:
                                _append_lines(self._hybrid_log(keys.kid), fresh)
                                for _ in fresh:
                                    _crash("rewrap_hybrid_appended")
                    except LockTimeout:
                        yield {"kept": n_entries + len(ents)}
                        return
                    n_entries += len(ents)
                    n_opened += len(opened)
                    bad += nbad
                    torn = torn or ctorn
                    self._save_progress(skid, keys, size0, {
                        "phase": "wrap", "offset": end, "entries": n_entries, "opened": n_opened,
                        "failed": failed, "bad": bad, "torn": torn})
                    yield {}
                prog["phase"], prog["offset"] = "verify", 0
                if not (failed or bad or torn or not n_opened):
                    self._save_progress(skid, keys, size0, {
                        "phase": "verify", "offset": 0, "entries": n_entries, "opened": n_opened,
                        "failed": 0, "bad": 0, "torn": False})
            if failed or bad or torn or not n_opened:
                # Defective or empty: kept, with its key. The note is dropped so the
                # next pass looks at the whole file again (a restored key may help).
                self._drop_progress(skid)
                yield {"failed": failed + bad, "kept": n_entries + bad}
                return
            # Verify from what is on disk, in batches and WITHOUT the spool lock: the
            # hybrid log is append-only and a closed spool file takes no new entries,
            # so a long verify must not make other processes time out and redact.
            hpath = self._hybrid_log(keys.kid)
            segs = [list(x) for x in binding["segs"]] if binding else []
            last = (binding["last_id"], binding["last"]) if binding else ("", "")
            offset = prog["offset"] if binding else 0
            chunks = self._spool_chunks(log, offset, batch)
            note = {"phase": "verify", "entries": n_entries, "opened": n_opened,
                    "failed": 0, "bad": 0, "torn": False}

            def hash_to(limit_bytes):
                """Hash the unhashed part of the hybrid log, at most ``limit_bytes``; True when it is all hashed."""
                try:
                    now = os.stat(hpath).st_size
                except OSError:
                    return None
                done = segs[-1][0] if segs else 0
                while done < now and limit_bytes > 0:
                    stop = min(now, done + min(limit_bytes, HYBRID_SEGMENT_BYTES))
                    digest = _hash_range(hpath, done, stop)
                    if digest is None:
                        return None
                    segs.append([stop, digest])
                    limit_bytes -= stop - done
                    done = stop
                return done >= now

            while True:
                if not self._install_key_unchanged(keys):
                    yield self._abort_rewrap(n_entries)
                    return
                # Every byte of the hybrid log a chunk may read is hashed before it is read.
                # One segment per step, so a big log is hashed in small steps.
                pending = hash_to(HYBRID_SEGMENT_BYTES)
                if pending is None:
                    self._drop_progress(skid)
                    yield {"failed": 1, "kept": n_entries + bad}
                    return
                if not pending:
                    binding = self._hybrid_binding(keys, segs, last)
                    if binding is None:
                        self._drop_progress(skid)
                        yield {"failed": 1, "kept": n_entries + bad}
                        return
                    self._save_progress(skid, keys, size0, {**note, "offset": offset, "h": binding})
                    yield {}
                    continue
                nxt = next(chunks, None)
                if nxt is None:
                    break
                ents, _nbad, _ctorn, end = nxt
                idx = self._hybrid_index(keys)
                last_entry = None
                try:
                    for e in ents:
                        m = self._matching_entry(idx, e["dek_id"], self._open_spool(e))
                        if m is None:
                            raise WrapError("a spool entry has no verified hybrid wrap")
                        last_entry = (e["dek_id"], m)
                except (WrapError, KeyError):
                    self._drop_progress(skid)
                    yield {"failed": 1, "kept": n_entries + bad}
                    return
                if last_entry is not None:
                    last = (last_entry[0], self._canon_hash(last_entry[1]))
                if hash_to(1 << 62) is None:  # what other writers appended meanwhile
                    self._drop_progress(skid)
                    yield {"failed": 1, "kept": n_entries + bad}
                    return
                offset = end
                binding = self._hybrid_binding(keys, segs, last)
                if binding is None:
                    self._drop_progress(skid)
                    yield {"failed": 1, "kept": n_entries + bad}
                    return
                self._save_progress(skid, keys, size0, {**note, "offset": offset, "h": binding})
                yield {}
        except FileNotFoundError:
            yield {"kept": n_entries}  # re-wrapped away by another process
            return
        except OSError:
            yield {"failed": 1}
            return
        keep = False
        aborted = False
        try:
            with _KeysLock(self.keys_dir, "spool"):
                # Only a file that is exactly what was verified is removed, and
                # only while the install key is still the one it was verified to.
                if not self._install_key_unchanged(keys, deep=True):
                    aborted = True
                elif log.stat().st_size != size0:
                    keep = True
                elif (binding is None or not self._binding_holds(keys, binding)
                      or not self._segments_hold(keys, binding["segs"])):
                    # The hybrid log is not what the verify read (hashed again, from 0, every
                    # segment): nothing is deleted and the next pass verifies again.
                    keep = True
                elif not _dirs_durable(self.keys_dir):
                    # The hybrid wraps were read back, but a power loss could still
                    # take the directory entry of their log: the spool stays.
                    keep = True
                else:
                    _crash("rewrap_before_unlink_file")
                    log.unlink()
                    _fsync_dir(log.parent)
                    _crash("rewrap_after_unlink_file")
                    try:
                        self._spool_key_path(skid).unlink()
                    except FileNotFoundError:
                        pass
                    _fsync_dir(self.keys_dir / SPOOL_DIR)
                    _crash("rewrap_after_unlink_key")
                    self._drop_progress(skid)
        except (LockTimeout, FileNotFoundError):
            yield {"kept": n_entries}
            return
        if aborted:
            yield self._abort_rewrap(n_entries)
            return
        if keep:
            self._drop_progress(skid)
            yield {"failed": 0, "kept": n_entries + bad}
            return
        self._spool_counts.pop(skid, None)
        yield {"rewrapped": n_opened, "files_removed": 1}
