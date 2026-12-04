"""AES-GCM encrypted raw-archive secret spans (spec 4/5/6)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import zlib
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .keywrap import ALG_SPAN, V, UnsupportedFormat, WrapError


class FileKeyProvider:
    def __init__(self, key_dir: str | Path):
        self.key_dir = Path(key_dir)

    def current(self) -> tuple[str, bytes]:
        current_path = self.key_dir / "current"
        if self.key_dir.exists() and current_path.exists():
            kid = current_path.read_text(encoding="utf-8").strip()
            return kid, self.get(kid)

        os.makedirs(self.key_dir, exist_ok=True)
        os.chmod(self.key_dir, 0o700)

        kid = secrets.token_hex(8)
        key = os.urandom(32)

        key_path = self.key_dir / f"archive-{kid}.key"
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, key)
        finally:
            os.close(fd)

        try:
            fd = os.open(current_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            try:
                key_path.unlink()
            except FileNotFoundError:
                pass
            existing_kid = current_path.read_text(encoding="utf-8").strip()
            return existing_kid, self.get(existing_kid)
        try:
            os.write(fd, kid.encode("utf-8"))
        finally:
            os.close(fd)

        return kid, key

    def get(self, kid: str) -> bytes:
        if not re.fullmatch(r"[0-9a-f]{16}", kid):
            raise KeyError(kid)
        key_path = self.key_dir / f"archive-{kid}.key"
        if not key_path.exists():
            raise KeyError(kid)
        key = key_path.read_bytes()
        if len(key) != 32:
            raise ValueError("key must be exactly 32 bytes")
        return key


def _aad(ts, event_type, path, start, end, kind, kid, v=V, alg=ALG_SPAN) -> bytes:
    """Associated data for one span. The format version and algorithm id are in it."""
    return json.dumps([ts, event_type, path, start, end, kind, kid, v, alg], separators=(",", ":")).encode()


def encode_leaf(text: str, spans, *, ts: float, event_type: str, path: list, provider) -> tuple[str, list[dict]]:
    spans = sorted(spans, key=lambda s: (s.start, s.end))
    redacted_text = text
    enc: list[dict] = []
    shift = 0
    for span in spans:
        plaintext = text[span.start:span.end]
        kid, key = provider.current()
        nonce = os.urandom(12)
        ct = AESGCM(key).encrypt(
            nonce,
            plaintext.encode("utf-8"),
            _aad(ts, event_type, path, span.start, span.end, span.kind, kid, V, ALG_SPAN),
        )
        enc.append(
            {
                "v": V,
                "alg": ALG_SPAN,
                "path": path,
                "start": span.start,
                "end": span.end,
                "kind": span.kind,
                "kid": kid,
                "nonce": base64.b64encode(nonce).decode(),
                "ct": base64.b64encode(ct).decode(),
                "replacement": span.replacement,
            }
        )
        pos = span.start + shift
        redacted_text = redacted_text[:pos] + span.replacement + redacted_text[pos + (span.end - span.start):]
        shift += len(span.replacement) - (span.end - span.start)
    return redacted_text, enc


def reveal_leaf(redacted: str, enc: list[dict], *, ts, event_type, provider) -> str:
    parts: list[str] = []
    cursor = 0
    delta = 0
    for entry in sorted(enc, key=lambda e: e["start"]):
        start = entry["start"]
        end = entry["end"]
        v = entry.get("v")
        alg = entry.get("alg")
        if isinstance(v, bool) or v != V:
            raise UnsupportedFormat(f"unsupported sealed-span version {v!r}; this build reads version {V}")
        if alg != ALG_SPAN:
            raise UnsupportedFormat(f"unsupported sealed-span algorithm {alg!r}")
        kind = entry["kind"]
        kid = entry["kid"]
        replacement = entry["replacement"]
        path = entry["path"]
        nonce = base64.b64decode(entry["nonce"])
        ct = base64.b64decode(entry["ct"])
        pos = start + delta
        if redacted[pos : pos + len(replacement)] != replacement:
            raise ValueError("placeholder mismatch")
        plaintext_bytes = AESGCM(provider.get(kid)).decrypt(
            nonce,
            ct,
            _aad(ts, event_type, path, start, end, kind, kid, v, alg),
        )
        plaintext = plaintext_bytes.decode("utf-8")
        if len(plaintext) != end - start:
            raise ValueError("plaintext length mismatch")
        parts.append(redacted[cursor:pos])
        parts.append(plaintext)
        cursor = pos + len(replacement)
        delta += len(replacement) - (end - start)
    parts.append(redacted[cursor:])
    return "".join(parts)


# --------------------------------------------------------------------------
# Record-level sealing (schema 2): what ArchiveStore writes on a raw line.
#
# One data key seals a whole record. The line carries, besides the redacted
# summary and data:
#
#   "secret_schema": 2
#   "seal":      {v, alg, line_key, dek_id, n, lost, tree, paths}
#   "enc_paths": [path, ...]        each distinct leaf path ONCE (a path is a list
#                                   of dict keys and list indexes from the record)
#   "enc_spans": [{p, start, end, kind, replacement, z, nonce, ct}, ...]
#
# ``p`` indexes enc_paths; start/end index the ORIGINAL leaf (code points).
#
# Size is bounded. When the canonical path table would exceed 64 KB or half the
# size of the canonical input, or there are more than CAP_SPANS spans, the record
# seals ONE "tree" entry instead: p = -1, no path table, the canonical original
# {"summary", "data"} tree (zlib-compressed, z = 1, when that is smaller). Reveal
# then restores summary and data whole. A line is the redacted record (what master
# writes) plus the sealed copy, which is at most 1.4x the input plus a fixed overhead
# (at most CAP_SPANS entries and the header); a tree larger than MAX_PLAIN is not
# sealed. For ordinary long secrets the whole line stays under 2x the input; for short
# secrets with long placeholders the redacted record alone is already 1.5x.
#
# Every entry is AES-256-GCM under the record's data key with this AAD, so a
# missing, extra, reordered or altered entry, or an edited line, fails to open:
#
#   canonical(["taosmd-seal", v, alg, line_key, dek_id, seq, app_id, agent_name,
#              project, event_type, timestamp, n, lost, tree, paths]) + b"|"
#   + canonical([index, p, start, end, kind, replacement, z])
#
# ``tree`` is the SHA-256 of canonical({"summary": <redacted summary>,
# "data": <redacted data>}) and ``paths`` the SHA-256 of canonical(enc_paths).
# canonical(x) = json.dumps(x, sort_keys=True, separators=(",", ":"),
# ensure_ascii=True).encode("ascii"). Values are the ones stored on the line
# (seq, timestamp, agent_name, app_id, project, event_type), so the AAD is
# rebuilt from the line itself. ``lost`` counts spans that could not be sealed
# (they stay redacted). Reveal is all or nothing.
# --------------------------------------------------------------------------

CAP_SPANS = 256
PATH_TABLE_CAP = 64 * 1024
ENTRY_OVERHEAD = 256  # generous JSON size of one entry without its ciphertext
MAX_PLAIN = 256 * 1024 * 1024  # decompression bound for a tree entry
SEAL_SCHEMA = 2


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def tree_digest(summary, data) -> str:
    return hashlib.sha256(canonical({"summary": summary, "data": data})).hexdigest()


def _header(seal: dict, seq, app_id, agent_name, project, event_type, ts) -> bytes:
    return canonical(
        [
            "taosmd-seal", seal["v"], seal["alg"], seal["line_key"], seal["dek_id"], seq, app_id,
            agent_name, project, event_type, ts, seal["n"], seal["lost"], seal["tree"], seal["paths"],
        ]
    )


def _entry_aad(header: bytes, index: int, p, start, end, kind, replacement, z) -> bytes:
    return header + b"|" + canonical([index, p, start, end, kind, replacement, z])


def _plain(x):
    return json.loads(json.dumps(x, default=str))


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def seal_record(*, hits, summary, data, original_summary, original_data, dek: bytes, dek_id: str,
                line_key: str, seq, app_id, agent_name, project, event_type, ts) -> dict:
    """The extra line keys that seal ``hits`` (see the block comment above).

    ``hits`` is ``[(path, original_text, spans)]``; ``summary`` and ``data`` are
    the REDACTED forms that go on the line, ``original_*`` the JSON-plain input.
    Work is linear in the input.
    """
    paths: list = [list(h[0]) for h in hits]
    n_spans = sum(len(h[2]) for h in hits)
    table = len(canonical(paths))
    # json.dumps, not canonical: no sort, so reveal restores the original key order.
    plain_tree = json.dumps({"summary": original_summary, "data": original_data},
                            separators=(",", ":"), ensure_ascii=True).encode("ascii")
    # A path table over half the input (or 64 KB) is the growth that blows a line up
    # (many leaves under a long key): seal the whole tree instead.
    bulk = n_spans > CAP_SPANS or table > min(PATH_TABLE_CAP, len(plain_tree) // 2)
    if bulk and len(plain_tree) > MAX_PLAIN:
        # Reveal inflates at most MAX_PLAIN: never seal what could not be opened.
        raise ValueError("record too large to seal")
    items: list[tuple] = []  # (p, start, end, kind, replacement, z, plaintext bytes)
    lost = 0
    if bulk:
        paths = []
        z = 0
        body = plain_tree
        packed = zlib.compress(plain_tree, 6)
        if len(packed) < len(plain_tree):
            body, z = packed, 1
        items.append((-1, 0, len(plain_tree), "tree", "", z, body))
    else:
        for pi, (_path, text, spans) in enumerate(hits):
            for sp in spans:
                try:
                    pt = text[sp.start:sp.end].encode("utf-8", "surrogatepass")
                except Exception:
                    lost += 1  # that span stays redacted, the rest are still sealed
                    continue
                items.append((pi, sp.start, sp.end, sp.kind, sp.replacement, 0, pt))
    seal = {
        "v": V, "alg": ALG_SPAN, "line_key": line_key, "dek_id": dek_id, "n": len(items), "lost": lost,
        "tree": tree_digest(summary, data), "paths": hashlib.sha256(canonical(paths)).hexdigest(),
    }
    header = _header(seal, seq, _plain(app_id), _plain(agent_name), _plain(project), _plain(event_type), ts)
    aead = AESGCM(dek)
    entries = []
    for i, (p, start, end, kind, repl, z, pt) in enumerate(items):
        nonce = os.urandom(12)
        ct = aead.encrypt(nonce, pt, _entry_aad(header, i, p, start, end, kind, repl, z))
        entries.append(
            {"p": p, "start": start, "end": end, "kind": kind, "replacement": repl, "z": z,
             "nonce": _b64(nonce), "ct": _b64(ct)}
        )
    return {"secret_schema": SEAL_SCHEMA, "seal": seal, "enc_paths": paths, "enc_spans": entries}


def _cow_set(root: dict, path: list, value, copied: set) -> None:
    """Set ``root[path] = value`` copying every container on the way once (iterative).

    ``root`` is already a private shallow copy; containers below it are shared
    with the caller's event until copied here, so the caller's data never changes.
    """
    node = root
    for part in path[:-1]:
        try:
            child = node[part]
        except (KeyError, IndexError, TypeError):
            raise WrapError("a sealed path does not exist in the record") from None
        if id(child) not in copied:
            if isinstance(child, dict):
                child = dict(child)
            elif isinstance(child, list):
                child = list(child)
            else:
                raise WrapError("a sealed path does not exist in the record")
            copied.add(id(child))
            node[part] = child
        node = child
    try:
        node[path[-1]]
    except (KeyError, IndexError, TypeError):
        raise WrapError("a sealed path does not exist in the record") from None
    node[path[-1]] = value


def _leaf(root, path):
    if not isinstance(path, list) or not path:
        raise WrapError("sealed path is malformed")
    node = root
    try:
        for part in path:
            node = node[part]
    except (KeyError, IndexError, TypeError):
        raise WrapError("a sealed path does not exist in the record") from None
    if not isinstance(node, str):
        raise WrapError("a sealed path is not a text leaf")
    return node


def open_record(event: dict, get_dek) -> dict:
    """Decrypt every sealed entry of ``event`` or raise: never a partial result.

    ``get_dek(dek_id, line_key)`` returns the data key. Checks, in order: schema,
    that the seal block, entries and path table are all present and consistent,
    the format version and algorithm, the digests of the redacted text and of the
    path table, then every entry's AEAD tag (which binds the line's own seq,
    agent, app, project, type and timestamp, and every field of the entry). The
    caller's dict is not changed; the work is iterative, so depth is not limited
    here.
    """
    if event.get("secret_schema") != SEAL_SCHEMA:
        raise UnsupportedFormat(f"unsupported secret_schema {event.get('secret_schema')!r}; this build reads {SEAL_SCHEMA}")
    seal, spans, paths = event.get("seal"), event.get("enc_spans"), event.get("enc_paths")
    if not (isinstance(seal, dict) and isinstance(spans, list) and isinstance(paths, list)):
        raise WrapError("sealed record is incomplete")
    for key in ("v", "alg", "line_key", "dek_id", "n", "lost", "tree", "paths"):
        if key not in seal:
            raise WrapError("sealed record is incomplete")
    if isinstance(seal["v"], bool) or seal["v"] != V:
        raise UnsupportedFormat(f"unsupported sealed-record version {seal['v']!r}; this build reads version {V}")
    if seal["alg"] != ALG_SPAN:
        raise UnsupportedFormat(f"unsupported sealed-record algorithm {seal['alg']!r}")
    if len(spans) != seal["n"]:
        raise WrapError("sealed record has missing or extra entries")
    if tree_digest(event.get("summary"), event.get("data")) != seal["tree"]:
        raise WrapError("the record text does not match what was sealed")
    if hashlib.sha256(canonical(paths)).hexdigest() != seal["paths"]:
        raise WrapError("the sealed path table was altered")
    dek = get_dek(seal["dek_id"], seal["line_key"])
    header = _header(seal, event.get("seq"), event.get("app_id"), event.get("agent_name"),
                     event.get("project"), event.get("event_type"), event.get("timestamp"))
    aead = AESGCM(dek)
    by_path: dict[int, list[tuple[dict, str]]] = {}
    tree = None
    for i, e in enumerate(spans):
        if not isinstance(e, dict):
            raise WrapError("a sealed entry is malformed")
        try:
            p, start, end, kind = e["p"], e["start"], e["end"], e["kind"]
            repl, z = e["replacement"], e["z"]
            nonce = base64.b64decode(e["nonce"], validate=True)
            ct = base64.b64decode(e["ct"], validate=True)
        except (KeyError, TypeError, ValueError):
            raise WrapError("a sealed entry is malformed") from None
        plain = aead.decrypt(nonce, ct, _entry_aad(header, i, p, start, end, kind, repl, z))
        if kind == "tree":
            if tree is not None or p != -1 or z not in (0, 1):
                raise WrapError("a sealed tree entry is malformed")
            if z:
                d = zlib.decompressobj()
                plain = d.decompress(plain, MAX_PLAIN)
                if d.unconsumed_tail:
                    raise WrapError("a sealed tree entry is too large")
            if len(plain) != end:
                raise WrapError("a sealed tree entry has the wrong length")
            try:
                tree = json.loads(plain.decode("ascii"))
            except ValueError:
                raise WrapError("a sealed tree entry is malformed") from None
            if not (isinstance(tree, dict) and set(tree) == {"summary", "data"}):
                raise WrapError("a sealed tree entry is malformed")
            continue
        if not isinstance(p, int) or isinstance(p, bool) or not 0 <= p < len(paths):
            raise WrapError("a sealed entry names no path")
        if not isinstance(repl, str) or z != 0:
            raise WrapError("a sealed entry is malformed")
        text = plain.decode("utf-8", "surrogatepass")
        if len(text) != end - start:
            raise WrapError("a sealed span has the wrong length")
        by_path.setdefault(p, []).append((e, text))
    out = dict(event)
    if tree is not None:
        if by_path:
            raise WrapError("a sealed record mixes entry kinds")
        out["summary"], out["data"] = tree["summary"], tree["data"]
    copied: set = set()
    for p, items in by_path.items():
        redacted = _leaf(out, paths[p])
        parts: list[str] = []
        cursor = delta = last_end = 0
        for e, text in sorted(items, key=lambda it: it[0]["start"]):
            start, end, repl = e["start"], e["end"], e["replacement"]
            if start < last_end:
                raise WrapError("sealed spans overlap")
            pos = start + delta
            if redacted[pos:pos + len(repl)] != repl:
                raise WrapError("placeholder mismatch")
            parts.append(redacted[cursor:pos])
            parts.append(text)
            cursor = pos + len(repl)
            delta += len(repl) - (end - start)
            last_end = end
        parts.append(redacted[cursor:])
        _cow_set(out, list(paths[p]), "".join(parts), copied)
    for k in ("enc_spans", "enc_paths", "seal", "secret_schema"):
        out.pop(k, None)
    return out
