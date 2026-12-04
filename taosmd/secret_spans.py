"""AES-GCM encrypted raw-archive secret spans (spec 4/5/6)."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import secrets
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
#   "enc_spans": [{p, start, end, kind, replacement, nonce, ct}, ...]
#
# ``p`` indexes enc_paths; start/end index the ORIGINAL leaf (code points). A
# record with more than CAP_SPANS spans seals ONE "bulk" entry instead (p = -1):
# the canonical JSON of [[path, original_leaf_text], ...] for every leaf that had
# a secret. That bounds both the work and the growth of the line, whatever the
# input. Detection is unchanged; only the sealed copy is coarser.
#
# Every entry is AES-256-GCM under the record's data key with this AAD, so a
# missing, extra, reordered or altered entry, or an edited line, fails to open:
#
#   canonical(["taosmd-seal", v, alg, line_key, dek_id, seq, app_id, agent_name,
#              project, event_type, timestamp, n, lost, tree, paths]) + b"|"
#   + canonical([index, p, start, end, kind])
#
# ``tree`` is the SHA-256 of canonical({"summary": <redacted summary>,
# "data": <redacted data>}) and ``paths`` the SHA-256 of canonical(enc_paths).
# canonical(x) = json.dumps(x, sort_keys=True, separators=(",", ":"),
# ensure_ascii=True, allow_nan=True).encode("ascii"). Values are the ones stored
# on the line (seq, timestamp, agent_name, app_id, project, event_type), so the
# AAD is rebuilt from the line itself. ``lost`` counts spans that could not be
# sealed (they stay redacted). Reveal is all or nothing.
# --------------------------------------------------------------------------

CAP_SPANS = 256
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


def _entry_aad(header: bytes, index: int, p, start, end, kind) -> bytes:
    return header + b"|" + canonical([index, p, start, end, kind])


def _plain(x):
    return json.loads(json.dumps(x, default=str))


def seal_record(*, hits, summary, data, dek: bytes, dek_id: str, line_key: str, seq, app_id,
                agent_name, project, event_type, ts) -> dict:
    """The extra line keys that seal ``hits`` (see the block comment above).

    ``hits`` is ``[(path, original_text, spans)]``; ``summary`` and ``data`` are
    the REDACTED forms that go on the line. Work is linear in the input.
    """
    paths: list = []
    items: list[tuple] = []  # (p, start, end, kind, replacement, plaintext bytes)
    lost = 0
    if sum(len(h[2]) for h in hits) <= CAP_SPANS:
        for path, text, spans in hits:
            p = len(paths)
            paths.append(list(path))
            for sp in spans:
                try:
                    pt = text[sp.start:sp.end].encode("utf-8", "surrogatepass")
                except Exception:
                    lost += 1  # that span stays redacted, the rest are still sealed
                    continue
                items.append((p, sp.start, sp.end, sp.kind, sp.replacement, pt))
    else:
        pt = canonical([[list(path), text] for path, text, _ in hits])
        items.append((-1, 0, len(pt), "bulk", "", pt))
    seal = {
        "v": V, "alg": ALG_SPAN, "line_key": line_key, "dek_id": dek_id, "n": len(items), "lost": lost,
        "tree": tree_digest(summary, data), "paths": hashlib.sha256(canonical(paths)).hexdigest(),
    }
    header = _header(seal, seq, _plain(app_id), _plain(agent_name), _plain(project), _plain(event_type), ts)
    aead = AESGCM(dek)
    entries = []
    for i, (p, start, end, kind, repl, pt) in enumerate(items):
        nonce = os.urandom(12)
        ct = aead.encrypt(nonce, pt, _entry_aad(header, i, p, start, end, kind))
        entries.append(
            {
                "p": p, "start": start, "end": end, "kind": kind, "replacement": repl,
                "nonce": base64.b64encode(nonce).decode(), "ct": base64.b64encode(ct).decode(),
            }
        )
    return {"secret_schema": SEAL_SCHEMA, "seal": seal, "enc_paths": paths, "enc_spans": entries}


def _leaf_ref(root, path):
    """(container, key) of the leaf at ``path``, or WrapError."""
    if not isinstance(path, list) or not path:
        raise WrapError("sealed path is malformed")
    node = root
    try:
        for part in path[:-1]:
            node = node[part]
        node[path[-1]]
    except (KeyError, IndexError, TypeError):
        raise WrapError("a sealed path does not exist in the record") from None
    if not isinstance(node[path[-1]], str):
        raise WrapError("a sealed path is not a text leaf")
    return node, path[-1]


def open_record(event: dict, get_dek) -> dict:
    """Decrypt every sealed span of ``event`` or raise: never a partial result.

    ``get_dek(dek_id, line_key)`` returns the data key. Checks, in order: schema,
    that the seal block, entries and path table are all present and consistent,
    the format version and algorithm, the digests of the redacted text and of the
    path table, then every entry's AEAD tag (which binds the line's own seq,
    agent, app, project, type and timestamp). The caller's dict is not changed.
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
    out = copy.deepcopy(event)
    by_path: dict[int, list[tuple[dict, str]]] = {}
    bulk: list = []
    for i, e in enumerate(spans):
        if not isinstance(e, dict):
            raise WrapError("a sealed entry is malformed")
        try:
            p, start, end, kind = e["p"], e["start"], e["end"], e["kind"]
            nonce = base64.b64decode(e["nonce"], validate=True)
            ct = base64.b64decode(e["ct"], validate=True)
        except (KeyError, TypeError, ValueError):
            raise WrapError("a sealed entry is malformed") from None
        plain = aead.decrypt(nonce, ct, _entry_aad(header, i, p, start, end, kind))
        if kind == "bulk":
            bulk.append(plain)
            continue
        if not isinstance(p, int) or isinstance(p, bool) or not 0 <= p < len(paths):
            raise WrapError("a sealed entry names no path")
        text = plain.decode("utf-8", "surrogatepass")
        if len(text) != end - start:
            raise WrapError("a sealed span has the wrong length")
        by_path.setdefault(p, []).append((e, text))
    for p, items in by_path.items():
        node, key = _leaf_ref(out, paths[p])
        redacted = node[key]
        parts: list[str] = []
        cursor = delta = last_end = 0
        for e, text in sorted(items, key=lambda it: it[0]["start"]):
            start, end, repl = e["start"], e["end"], e["replacement"]
            if start < last_end or not isinstance(repl, str):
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
        node[key] = "".join(parts)
    for plain in bulk:
        try:
            pairs = json.loads(plain.decode("ascii"))
        except ValueError:
            raise WrapError("a sealed bulk entry is malformed") from None
        for path, text in pairs:
            node, key = _leaf_ref(out, path)
            node[key] = text
    for k in ("enc_spans", "enc_paths", "seal", "secret_schema"):
        out.pop(k, None)
    return out
