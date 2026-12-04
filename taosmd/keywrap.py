"""Wrapping of per-record data keys for sealed archive secrets.

Every archive record that carries secret spans gets a fresh random 32-byte data
key (DEK). The DEK encrypts the spans (taosmd.secret_spans, AES-256-GCM) and is
itself wrapped, and the wrap is appended to a log under ``keys_dir`` and fsynced
before the archive line is written. The archive line carries only the ``dek_id``.

Two wraps exist, tried in this order:

1. Hybrid (the normal case). HPKE with the X-Wing KEM (X25519 + ML-KEM-768),
   HKDF-SHA256 and AES-256-GCM, from the ``cryptography`` package (48+, OpenSSL
   3.5+). Nothing here invents cryptography: the library does the KEM, the key
   schedule and the AEAD. HPKE takes ``info``, not AAD, so the format version,
   algorithm id, line key, DEK id and recipient key id are bound through
   ``info``: a changed value feeds a different key schedule and fails to open.
   Entry: ``{v, alg, line_key, dek_id, recipient_kid, wrapped_dek}`` in
   ``wraps/<recipient_kid>.jsonl``.
2. Spool (when the hybrid wrap cannot run on this install). AES-256-GCM under a
   random local spool key, ``spool/<kid>.key``. Entry:
   ``{v, alg: "A256GCM-SPOOL", line_key, dek_id, kid, nonce, wrapped_dek}`` in
   ``wraps/spool-<kid>.jsonl``, with v, alg, line_key, dek_id and kid in the AAD.
   When the hybrid wrap is ready again, ``Sealer.rewrap_spool()`` moves every
   spooled DEK to a verified hybrid wrap and then removes the whole closed spool
   file and its key.

Sealing is its own state (``ready`` / ``spooled`` / ``unavailable`` plus a
reason code) and never makes archive init fail: see ``Sealer``. When the state
is ``unavailable`` the archive redacts the secret and says so on the line.

Key material lives in ``keys_dir`` (directory 0700, files 0600, created
atomically, never replaced once they exist). Anything that copies the data
directory must treat ``keys/`` like the install private key.

Every on-disk format here carries ``v`` and ``alg`` and refuses unknown values:
there is no fallback to a classical-only wrap.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import re
import secrets
import threading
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

# One spool key wraps at most this many DEKs before the next wrap uses a new key.
# Far below the AES-GCM random-nonce limit (2^32); the spool is short-lived anyway.
SPOOL_ROTATE_AT = 1 << 20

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


class SealingUnavailable(Exception):
    """No wrap, hybrid or spool, could be made. ``reason`` is a REASONS code."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# --------------------------------------------------------------------------
# State texts. No paths and no library error strings: these reach /health
# callers only as the state enum, but the log and probe text must be safe too.
# --------------------------------------------------------------------------

_LIMITED = "Secret sealing is limited: "
_OFF = "Secret sealing is off: "
_ML = "(needs cryptography 48+ and OpenSSL 3.5+)"

REASONS: dict[str, tuple[str, str]] = {
    "crypto_missing": (
        _OFF + "the cryptography library is not installed. Memory still works. "
        "Secrets in new messages are being removed, not sealed, and cannot be recovered later.",
        "Fix: install cryptography 48 or newer (pip install 'cryptography>=48') and restart.",
    ),
    "crypto_old": (
        _LIMITED + "this system's cryptography library is too old for ML-KEM " + _ML + ". "
        "Memory still works. Secrets in new messages are sealed under a local spool key and "
        "are re-sealed to the full key once this is fixed.",
        "Fix: upgrade cryptography to 48 or newer (pip install -U 'cryptography>=48') and restart.",
    ),
    "mlkem_unsupported": (
        _LIMITED + "this system's crypto library has no ML-KEM " + _ML + ". "
        "Memory still works. Secrets in new messages are sealed under a local spool key and "
        "are re-sealed to the full key once ML-KEM is available.",
        "Fix: use a cryptography wheel built with OpenSSL 3.5 or newer (pip install -U 'cryptography>=48') and restart.",
    ),
    "key_unreadable": (
        _LIMITED + "the install key cannot be read. Memory still works. Secrets in new messages are "
        "sealed under a local spool key; earlier sealed secrets cannot be opened until the key is back.",
        "Fix: restore keys/ from backup. Do not delete it: sealed secrets open only with it.",
    ),
    "roundtrip_failed": (
        _LIMITED + "the install key failed its self-test. Memory still works. Secrets in new messages are "
        "sealed under a local spool key; earlier sealed secrets may not open.",
        "Fix: restore keys/ from backup. Do not delete it: sealed secrets open only with it.",
    ),
    "wrap_failed": (
        _LIMITED + "wrapping a data key failed at write time. Memory still works. Secrets in new messages "
        "are sealed under a local spool key and re-sealed later.",
        "Fix: check free disk space and that the keys directory is writable, then restart.",
    ),
    "keys_dir_unwritable": (
        _OFF + "the keys directory cannot be written. Memory still works. "
        "Secrets in new messages are being removed, not sealed, and cannot be recovered later.",
        "Fix: make the keys directory writable by this user and restart.",
    ),
    "spool_failed": (
        _OFF + "no key could be written. Memory still works. "
        "Secrets in new messages are being removed, not sealed, and cannot be recovered later.",
        "Fix: check free disk space and that the keys directory is writable, then restart.",
    ),
    "sealing_error": (
        _OFF + "an unexpected error stopped sealing. Memory still works. "
        "Secrets in new messages are being removed, not sealed, and cannot be recovered later.",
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
_LOGGED: set[str] = set()


def _reset_process_state() -> None:
    with _PROC_LOCK:
        _PROC_STATES.clear()
        _LOGGED.clear()
    _MLKEM_CACHE.clear()


def process_sealing_state() -> str:
    """Worst sealing state of any open Sealer in this process, or ``unknown``.

    The enum only: no reason, count or path (this feeds an unauthenticated route).
    """
    with _PROC_LOCK:
        states = list(_PROC_STATES.values())
    if not states:
        return "unknown"
    return max(states, key=lambda s: _STATE_RANK.get(s, 2))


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


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


def _create_new(path: Path, data: bytes) -> bool:
    """Create ``path`` with ``data`` mode 0600, atomically, never replacing.

    Writes a temp file, fsyncs it, then hard-links it into place: the final path
    either does not exist or holds the complete content, and a second creator
    gets False instead of overwriting. Returns True when this call created it.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        except OSError:
            # No hard links here: the keywrap lock makes check-then-rename safe.
            if path.exists():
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
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _append_line(path: Path, entry: dict) -> None:
    """Append one JSON line and fsync (file, and its directory when new).

    A crash can leave a torn last line with no newline; the next append starts a
    new line instead of gluing onto it. Readers skip lines that do not parse.
    """
    data = (json.dumps(entry, separators=(",", ":")) + "\n").encode("utf-8")
    new = not path.exists()
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        size = os.fstat(fd).st_size
        if size:
            os.lseek(fd, size - 1, os.SEEK_SET)
            if os.read(fd, 1) != b"\n":
                data = b"\n" + data
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    if new:
        _fsync_dir(path.parent)


def _read_entries(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue  # a torn line from a crash
        if isinstance(obj, dict):
            out.append(obj)
    return out


# --------------------------------------------------------------------------
# Cross-process lock (keywrap's own: not the archive's)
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


_LOCKS: dict[str, _LockState] = {}
_LOCKS_GUARD = threading.Lock()


class _KeysLock:
    """Thread lock plus an flock on ``keys_dir/.keywrap.lock``; re-entrant per thread."""

    def __init__(self, keys_dir: Path):
        self._dir = Path(keys_dir)
        key = str(self._dir.absolute())
        with _LOCKS_GUARD:
            self._state = _LOCKS.setdefault(key, _LockState())

    def __enter__(self):
        st = self._state
        st.rlock.acquire()
        try:
            if st.depth == 0:
                _ensure_dir(self._dir)
                fd = os.open(self._dir / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    if _fcntl is not None:
                        _fcntl.flock(fd, _fcntl.LOCK_EX)
                    else:  # pragma: no cover
                        _msvcrt.locking(fd, _msvcrt.LK_LOCK, 1)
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

    def __init__(self, kid: str, public, private=None):
        self.kid = kid
        self.public = public
        self.private = private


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


def _load_keys(keys_dir: Path, *, mint: bool) -> tuple[_Keys | None, str | None]:
    """Open the install key. Never raises for a bad key.

    Returns ``(keys, reason)``. ``(None, None)``: no key files exist (and ``mint``
    is False). ``reason`` set: the key exists but is not usable; ``keys`` may
    still hold a usable public half. A key that exists is NEVER replaced.
    """
    priv_p, pub_p = keys_dir / PRIVATE_KEY_FILE, keys_dir / PUBLIC_KEY_FILE
    try:
        have_priv, have_pub = priv_p.exists(), pub_p.exists()
    except OSError:
        return None, "key_unreadable"
    if not have_priv and not have_pub:
        # Hybrid wraps on disk but no key at all: the key was lost, not never made.
        # A fresh key could not open them and would hide the loss, so never mint.
        try:
            if any(not p.name.startswith("spool-") for p in (keys_dir / WRAPS_DIR).glob("*.jsonl")):
                return None, "key_unreadable"
        except OSError:
            pass
        if not mint:
            return None, None
        return _mint(keys_dir)
    try:
        if have_priv:
            if os.name == "posix":
                try:
                    if (priv_p.stat().st_mode & 0o077) and priv_p.stat().st_uid == os.getuid():
                        os.chmod(priv_p, 0o600)
                except OSError:
                    pass
            x_priv, m_priv = _parse_private(priv_p)
            x_pub = x_priv.public_key().public_bytes_raw()
            m_pub = m_priv.public_key().public_bytes_raw()
            doc = _public_doc(x_pub, m_pub)
            if have_pub:
                _, fx, fm = _parse_public(pub_p)
                if (fx, fm) != (x_pub, m_pub):
                    return None, "key_unreadable"
            else:
                try:
                    with _KeysLock(keys_dir):
                        _create_new(pub_p, json.dumps(doc, separators=(",", ":")).encode())
                except OSError:
                    pass  # a read-only keys dir can still use the key in memory
            hpke = _load_hpke()
            hybrid_priv = hpke.MLKEM768X25519PrivateKey(m_priv, x_priv)
            return _Keys(doc["kid"], hybrid_priv.public_key(), hybrid_priv), None
        doc, x_pub, m_pub = _parse_public(pub_p)
        return _Keys(doc["kid"], _hybrid_public(x_pub, m_pub), None), "key_unreadable"
    except Exception:
        return None, "key_unreadable"


def _mint(keys_dir: Path) -> tuple[_Keys | None, str | None]:
    from cryptography.hazmat.primitives.asymmetric import mlkem, x25519

    try:
        with _KeysLock(keys_dir):
            # Another process may have created the pair while we waited.
            priv_p, pub_p = keys_dir / PRIVATE_KEY_FILE, keys_dir / PUBLIC_KEY_FILE
            if priv_p.exists() or pub_p.exists():
                return _load_keys(keys_dir, mint=False)
            x = x25519.X25519PrivateKey.generate()
            m = mlkem.MLKEM768PrivateKey.generate()
            doc = {
                "v": V,
                "alg": ALG_KEYFILE,
                "x25519_private": _b64e(x.private_bytes_raw()),
                "mlkem768_seed": _b64e(m.private_bytes_raw()),
            }
            if not _create_new(priv_p, json.dumps(doc, separators=(",", ":")).encode()):
                return _load_keys(keys_dir, mint=False)
            _crash("key_created")
            return _load_keys(keys_dir, mint=False)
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


class RecordProvider:
    """Key provider for one record being sealed: ``current()`` is its own DEK."""

    def __init__(self, dek_id: str, dek: bytes):
        self._id, self._dek = dek_id, dek

    def current(self) -> tuple[str, bytes]:
        return self._id, self._dek

    def get(self, kid: str) -> bytes:
        if kid == self._id:
            return self._dek
        raise KeyError(kid)


class RevealProvider:
    """Key provider for reveal: any ``dek_id`` is unwrapped from the logs."""

    def __init__(self, sealer: "Sealer"):
        self._sealer = sealer

    def current(self) -> tuple[str, bytes]:
        raise KeyError("reveal provider has no current key")

    def get(self, kid: str) -> bytes:
        return self._sealer.get_dek(kid)


class Sealer:
    """Wraps data keys for one ``keys_dir`` and owns the sealing state.

    ``open()`` never raises. It looks at the library and at any existing key
    (read-only: no key is created until the first secret needs sealing) and sets
    ``state``:

    ``ready``        hybrid wrap works (the key, if it exists, passed a round trip)
    ``spooled``      hybrid is not usable; DEKs are wrapped under the local spool key
    ``unavailable``  nothing can wrap; the archive redacts and says so on the line
    """

    def __init__(self, keys_dir):
        self.keys_dir = Path(keys_dir)
        self.state = "unavailable"
        self.reason: str | None = "sealing_error"
        self.kid: str | None = None
        self._keys: _Keys | None = None
        self.counts = {"hybrid": 0, "spooled": 0, "redacted": 0}
        self._spool_counts: dict[str, int] = {}
        self._spool_verified: set[str] = set()

    # ---------------------------------------------------------------- state

    def _set(self, state: str, reason: str | None) -> None:
        self.state, self.reason = state, reason
        with _PROC_LOCK:
            _PROC_STATES[id(self)] = state
        if reason is not None:
            _log_once(reason)

    def close(self) -> None:
        with _PROC_LOCK:
            _PROC_STATES.pop(id(self), None)

    def open(self) -> None:
        try:
            self._open()
        except Exception:
            self._set("unavailable", "sealing_error")

    def _open(self) -> None:
        self._keys, self.kid = None, None
        try:
            _load_aesgcm()
        except ImportError:
            self._set("unavailable", "crypto_missing")
            return
        try:
            _load_hpke()
        except ImportError:
            self._set("spooled", "crypto_old")
            return
        if not _mlkem_supported():
            self._set("spooled", "mlkem_unsupported")
            return
        keys, reason = _load_keys(self.keys_dir, mint=False)
        if reason is not None:
            self._keys = keys
            self.kid = keys.kid if keys else None
            self._set("spooled", reason)
            return
        if keys is None:
            self._set("ready", None)  # no key yet: minted when a secret first needs it
            return
        if not _roundtrip(keys):
            self._keys, self.kid = keys, keys.kid
            self._set("spooled", "roundtrip_failed")
            return
        self._keys, self.kid = keys, keys.kid
        self._set("ready", None)

    def status(self) -> dict:
        text, fix = describe(self.reason)
        spooled = 0
        try:
            for p in (self.keys_dir / WRAPS_DIR).glob("spool-*.jsonl"):
                spooled += len(_read_entries(p))
        except OSError:
            pass
        return {
            "state": self.state,
            "reason": self.reason,
            "message": text,
            "fix": fix,
            "counts": dict(self.counts),
            "spooled_entries": spooled,
            "reveal": bool(self._keys and self._keys.private is not None),
        }

    # ---------------------------------------------------------------- hybrid

    def _ensure_hybrid(self) -> _Keys:
        keys = self._keys
        if keys is not None and keys.private is not None and self.state == "ready":
            return keys
        keys, reason = _load_keys(self.keys_dir, mint=True)
        if reason is not None or keys is None:
            raise SealingUnavailable(reason or "wrap_failed")
        if not _roundtrip(keys):
            raise SealingUnavailable("roundtrip_failed")
        self._keys, self.kid = keys, keys.kid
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
            _append_line(self._hybrid_log(keys.kid), entry)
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
            self._spool_counts[skid] = len(_read_entries(self._spool_log(skid)))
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
        self._spool_verified.add(skid)
        _replace_atomic(cur, skid.encode("ascii"))
        _crash("spool_current_written")
        self._spool_counts[skid] = 0
        return skid, key

    def _spool_wrap(self, dek: bytes, dek_id: str, line_key: str) -> None:
        AESGCM = _load_aesgcm()
        with _KeysLock(self.keys_dir):
            skid, key = self._spool_key_locked()
            nonce = os.urandom(12)
            ct = AESGCM(key).encrypt(nonce, dek, _spool_aad(V, ALG_SPOOL, line_key, dek_id, skid))
            _append_line(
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
            )
            self._spool_counts[skid] = self._spool_count(skid) + 1
            _crash("spool_appended")

    # ------------------------------------------------------------------ API

    def wrap(self, dek: bytes, dek_id: str) -> str:
        """Wrap ``dek`` and persist the wrap (fsynced). Returns ``"hybrid"`` or ``"spool"``.

        Raises SealingUnavailable when neither works. Never returns plaintext
        or a classical-only wrap. Only Exception is caught: a simulated crash
        (BaseException) passes straight through.
        """
        line_key = secrets.token_hex(16)
        if self.state == "ready":
            try:
                self._hybrid_wrap(dek, dek_id, line_key)
                self.counts["hybrid"] += 1
                return "hybrid"
            except SealingUnavailable as exc:
                self._set("spooled", exc.reason)
            except Exception:
                self._set("spooled", "wrap_failed")
        if self.reason == "crypto_missing":
            raise SealingUnavailable("crypto_missing")
        try:
            self._spool_wrap(dek, dek_id, line_key)
        except Exception:
            reason = "keys_dir_unwritable" if not self.keys_dir.is_dir() else "spool_failed"
            self._set("unavailable", reason)
            raise SealingUnavailable(reason) from None
        self.counts["spooled"] += 1
        return "spool"

    def get_dek(self, dek_id: str) -> bytes:
        """Open the DEK for ``dek_id`` from the wrap logs. KeyError if none names it."""
        candidates: list[tuple[str, dict]] = []
        wdir = self.keys_dir / WRAPS_DIR
        try:
            logs = sorted(wdir.glob("*.jsonl"))
        except OSError:
            logs = []
        for p in sorted(logs, key=lambda q: q.name.startswith("spool-")):
            kind = "spool" if p.name.startswith("spool-") else "hybrid"
            for e in _read_entries(p):
                if e.get("dek_id") == dek_id:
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

    def rewrap_spool(self) -> dict:
        """Move spooled DEKs to verified hybrid wraps, then drop closed spool files.

        Runs only when the hybrid wrap is ready, under the keywrap lock. Steps
        (each is crash safe: every DEK opens at every point, and a re-run
        finishes the job):

        1. close the active spool file (clear ``spool/current``);
        2. per closed spool file: open each entry, hybrid-wrap it (skipped when a
           verified hybrid wrap already exists: hybrid wins), append + fsync;
        3. read the hybrid log back and check every DEK opens to the same value;
        4. only then unlink the whole spool file, then its key.

        Any entry that fails to open keeps its file and key, and is reported.
        Returns ``{"rewrapped", "kept", "failed", "files_removed"}``.
        """
        report = {"rewrapped": 0, "kept": 0, "failed": 0, "files_removed": 0}
        if self.state != "ready":
            return report
        wdir, sdir = self.keys_dir / WRAPS_DIR, self.keys_dir / SPOOL_DIR
        try:
            have_logs = bool(list(wdir.glob("spool-*.jsonl")))
            have_keys = bool(list(sdir.glob("*.key")))
        except OSError:
            return report
        if not have_logs and not have_keys:
            return report
        try:
            keys = self._ensure_hybrid()
        except SealingUnavailable:
            return report
        with _KeysLock(self.keys_dir):
            cur = sdir / "current"
            if cur.exists():
                cur.unlink()
                _fsync_dir(sdir)
            _crash("rewrap_closed")
            for log in sorted(wdir.glob("spool-*.jsonl")):
                self._rewrap_one(keys, log, report)
            # keys no entry names (left by a crash after the file was removed)
            names = {p.name[len("spool-"):-len(".jsonl")] for p in wdir.glob("spool-*.jsonl")}
            for kf in sdir.glob("*.key"):
                if kf.stem not in names:
                    try:
                        kf.unlink()
                    except OSError:
                        pass
            _fsync_dir(sdir)
        return report

    def _hybrid_index(self, keys: _Keys) -> dict[str, list[dict]]:
        idx: dict[str, list[dict]] = {}
        for e in _read_entries(self._hybrid_log(keys.kid)):
            d = e.get("dek_id")
            if isinstance(d, str):
                idx.setdefault(d, []).append(e)
        return idx

    def _opens_to(self, idx: dict, dek_id: str, dek: bytes) -> bool:
        for e in idx.get(dek_id, ()):
            try:
                if self._open_hybrid(e) == dek:
                    return True
            except WrapError:
                continue
        return False

    def _rewrap_one(self, keys: _Keys, log: Path, report: dict) -> None:
        skid = log.name[len("spool-"):-len(".jsonl")]
        entries = _read_entries(log)
        opened: list[tuple[str, bytes, dict]] = []
        failed = 0
        for e in entries:
            try:
                opened.append((e["dek_id"], self._open_spool(e), e))
            except (WrapError, KeyError):
                failed += 1
        _ensure_dir(self.keys_dir / WRAPS_DIR)
        idx = self._hybrid_index(keys)  # once per file, not once per DEK
        for dek_id, dek, e in opened:
            if self._opens_to(idx, dek_id, dek):
                continue
            entry = self._hybrid_entry(keys, dek, dek_id, e["line_key"])
            wrapped = _b64d(entry["wrapped_dek"])
            info = _wrap_info(v=V, alg=ALG_WRAP, line_key=e["line_key"], dek_id=dek_id, kid=keys.kid)
            if self._open_raw(wrapped, info) != dek:  # open the new wrap and compare
                failed += 1
                continue
            _append_line(self._hybrid_log(keys.kid), entry)
            _crash("rewrap_hybrid_appended")
        # Read the log back from disk: every DEK must open from what was written.
        idx = self._hybrid_index(keys)
        verified = all(self._opens_to(idx, i, d) for i, d, _ in opened)
        if failed or not verified:
            report["failed"] += failed + (0 if verified else 1)
            report["kept"] += len(entries)
            return
        _crash("rewrap_before_unlink_file")
        try:
            log.unlink()
        except FileNotFoundError:
            pass
        _fsync_dir(log.parent)
        _crash("rewrap_after_unlink_file")
        try:
            self._spool_key_path(skid).unlink()
        except FileNotFoundError:
            pass
        _fsync_dir(self.keys_dir / SPOOL_DIR)
        _crash("rewrap_after_unlink_key")
        self._spool_counts.pop(skid, None)
        report["rewrapped"] += len(opened)
        report["files_removed"] += 1
