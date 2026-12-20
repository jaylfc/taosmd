"""Hybrid (X25519 + ML-KEM-768, HPKE X-Wing) wrap of per-record data keys.

Covers the key file, the wrap entry format, tamper detection on every bound
field, the spool fallback (A256GCM-SPOOL), re-wrap with crash injection at
every step, and two processes sharing one keys directory.

Hardware, ranking and hash() play no part: only files and cryptography.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import stat
import time

import pytest

from ._seal_support import Crash, crash_at, keywrap_module, run_py


@pytest.fixture
def kw(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    mod = keywrap_module()
    getattr(mod, "_reset_process_state", lambda: None)()
    return mod


@pytest.fixture
def hybrid_ok(kw):
    if not getattr(kw, "_mlkem_supported", lambda: True)():
        pytest.skip("this platform's crypto library has no ML-KEM (spool path covers it)")


def _dek(n: int = 0) -> bytes:
    return hashlib.sha256(b"dek-%d" % n).digest()


def _read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _hybrid_log(kw, keys_dir, sealer):
    return keys_dir / "wraps" / f"{sealer.kid}.jsonl"


def _spool_logs(keys_dir):
    return sorted((keys_dir / "wraps").glob("spool-*.jsonl"))


def _force_spool(monkeypatch, kw):
    monkeypatch.setattr(kw, "_mlkem_supported", lambda: False)


# ---------------------------------------------------------------- key file


def test_key_file_is_versioned_json_0600_dir_0700(kw, hybrid_ok, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    assert s.wrap(_dek(), "d1") == "hybrid"
    priv = json.loads((keys / kw.PRIVATE_KEY_FILE).read_text())
    assert priv["v"] == 1
    assert priv["alg"] == kw.ALG_KEYFILE
    assert set(priv) == {"v", "alg", "x25519_private", "mlkem768_seed"}
    assert len(base64.b64decode(priv["x25519_private"])) == 32
    assert len(base64.b64decode(priv["mlkem768_seed"])) == 64
    pub = json.loads((keys / kw.PUBLIC_KEY_FILE).read_text())
    assert set(pub) == {"v", "alg", "x25519_public", "mlkem768_public", "kid"}
    assert "private" not in json.dumps(pub)
    expect = hashlib.sha256(
        json.dumps(
            [pub["v"], pub["alg"], pub["x25519_public"], pub["mlkem768_public"]],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    assert pub["kid"] == expect == s.kid
    if os.name == "posix":
        assert stat.S_IMODE((keys / kw.PRIVATE_KEY_FILE).stat().st_mode) == 0o600
        assert stat.S_IMODE(keys.stat().st_mode) == 0o700
        assert stat.S_IMODE((keys / "wraps").stat().st_mode) == 0o700
        assert stat.S_IMODE(_hybrid_log(kw, keys, s).stat().st_mode) == 0o600


def test_loose_key_file_mode_is_tightened(kw, hybrid_ok, tmp_path):
    if os.name != "posix":
        pytest.skip("posix modes")
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(), "d1")
    os.chmod(keys / kw.PRIVATE_KEY_FILE, 0o644)
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "ready"
    assert stat.S_IMODE((keys / kw.PRIVATE_KEY_FILE).stat().st_mode) == 0o600


def test_second_open_loads_the_same_key(kw, hybrid_ok, tmp_path):
    keys = tmp_path / "keys"
    a = kw.Sealer(keys)
    a.open()
    a.wrap(_dek(1), "d1")
    b = kw.Sealer(keys)
    b.open()
    assert b.kid == a.kid
    assert b.get_dek("d1") == _dek(1)


def test_open_on_empty_dir_writes_nothing(kw, hybrid_ok, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    assert s.state == "ready"
    assert not keys.exists()


def test_unreadable_private_key_is_never_replaced(kw, hybrid_ok, tmp_path, caplog):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    priv = keys / kw.PRIVATE_KEY_FILE
    priv.write_text("not json at all {{{")
    before = {p.name: p.read_bytes() for p in keys.iterdir() if p.is_file() and not p.name.startswith(".")}
    s2 = kw.Sealer(keys)
    with caplog.at_level(logging.ERROR):
        s2.open()
        assert s2.state == "spooled"
        assert s2.reason == "key_unreadable"
        assert s2.wrap(_dek(2), "d2") == "spool"
    after = {p.name: p.read_bytes() for p in keys.iterdir() if p.is_file() and not p.name.startswith(".")}
    assert after == before
    assert not list(keys.glob("*.tmp")) and sorted(after) == sorted(before)
    assert "restore keys/ from backup" in (s2.status()["fix"])
    # the earlier hybrid wrap is still on disk, untouched
    assert _hybrid_log(kw, keys, s).exists()


def test_missing_private_with_public_present_is_not_minted(kw, hybrid_ok, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    (keys / kw.PRIVATE_KEY_FILE).unlink()
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "spooled" and s2.reason == "key_unreadable"
    assert s2.wrap(_dek(2), "d2") == "spool"
    assert not (keys / kw.PRIVATE_KEY_FILE).exists()


def test_missing_public_is_rebuilt_from_private(kw, hybrid_ok, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    pub = (keys / kw.PUBLIC_KEY_FILE).read_bytes()
    (keys / kw.PUBLIC_KEY_FILE).unlink()
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "ready"
    assert not (keys / kw.PUBLIC_KEY_FILE).exists()  # opening writes nothing
    s2.wrap(_dek(5), "d5")
    assert json.loads((keys / kw.PUBLIC_KEY_FILE).read_bytes()) == json.loads(pub)
    assert s2.get_dek("d1") == _dek(1)


def test_public_file_that_disagrees_with_private_is_not_trusted(kw, hybrid_ok, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    other = kw.Sealer(tmp_path / "other")
    other.open()
    other.wrap(_dek(9), "x")
    (keys / kw.PUBLIC_KEY_FILE).write_bytes((tmp_path / "other" / kw.PUBLIC_KEY_FILE).read_bytes())
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "spooled" and s2.reason == "roundtrip_failed"
    assert s2.status()["public_key_file"] == "mismatch"
    assert s2.wrap(_dek(2), "d2") == "spool"


def test_corrupt_private_intact_public_spools_and_reveals(kw, hybrid_ok, tmp_path):
    """Plan binding 1: hybrid-ready is a round trip, not 'a public key exists'."""
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    priv = json.loads((keys / kw.PRIVATE_KEY_FILE).read_text())
    seed = bytearray(base64.b64decode(priv["mlkem768_seed"]))
    seed[0] ^= 0xFF
    good = (keys / kw.PRIVATE_KEY_FILE).read_text()
    priv["mlkem768_seed"] = base64.b64encode(bytes(seed)).decode()
    (keys / kw.PRIVATE_KEY_FILE).write_text(json.dumps(priv))
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "spooled" and s2.reason in ("roundtrip_failed", "key_unreadable")
    assert s2.wrap(_dek(2), "d2") == "spool"
    assert s2.rewrap_spool()["rewrapped"] == 0  # no spool key deleted while not ready
    assert list((keys / "spool").glob("*.key"))
    assert s2.wrap(_dek(3), "d3") == "spool"  # still spools: never seals to the wrong identity
    # restore the key: reveal works, and rewrap now moves d2 to hybrid
    (keys / kw.PRIVATE_KEY_FILE).write_text(good)
    s3 = kw.Sealer(keys)
    s3.open()
    assert s3.state == "ready"
    assert s3.get_dek("d2") == _dek(2)
    rep = s3.rewrap_spool()
    assert rep["rewrapped"] == 2 and rep["failed"] == 0
    assert not list((keys / "spool").glob("*.key"))
    assert s3.get_dek("d2") == _dek(2) and s3.get_dek("d1") == _dek(1)


# ------------------------------------------------------------ wrap entries


def _entry(kw, tmp_path, dek_id="d1"):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    assert s.wrap(_dek(1), dek_id) == "hybrid"
    log = _hybrid_log(kw, keys, s)
    return keys, s, log, _read_jsonl(log)[0]


def test_wrap_entry_shape(kw, hybrid_ok, tmp_path):
    keys, s, log, e = _entry(kw, tmp_path)
    assert set(e) == {"v", "alg", "line_key", "dek_id", "recipient_kid", "wrapped_dek"}
    assert e["v"] == 1
    assert e["alg"] == "HPKE-MLKEM768X25519-HKDFSHA256-A256GCM" == kw.ALG_WRAP
    assert e["dek_id"] == "d1" and e["recipient_kid"] == s.kid
    assert "eph_pub" not in e
    raw = base64.b64decode(e["wrapped_dek"])
    assert len(raw) == 1168  # X-Wing enc (1120) + 32-byte key + 16-byte tag
    assert 1500 < len(json.dumps(e)) < 1800  # about 1.6 KB per sealed record


def _rewrite(log, entry):
    log.write_text(json.dumps(entry, separators=(",", ":")) + "\n")


@pytest.mark.parametrize("field", ["line_key", "dek_id", "recipient_kid"])
def test_tampered_bound_field_fails_to_open(kw, hybrid_ok, tmp_path, field):
    keys, s, log, e = _entry(kw, tmp_path)
    original = e["dek_id"]
    e[field] = e[field][:-1] + ("0" if e[field][-1] != "0" else "1")
    _rewrite(log, e)
    with pytest.raises(kw.WrapError):
        s.get_dek(e["dek_id"] if field == "dek_id" else original)


@pytest.mark.parametrize("field,value", [("v", 2), ("v", 0), ("v", True), ("alg", "HPKE-X25519-HKDFSHA256-A256GCM"), ("alg", "none")])
def test_unknown_version_or_alg_refused_with_clear_error(kw, hybrid_ok, tmp_path, field, value):
    keys, s, log, e = _entry(kw, tmp_path)
    e[field] = value
    _rewrite(log, e)
    with pytest.raises(kw.UnsupportedFormat) as err:
        s.get_dek("d1")
    assert field in str(err.value) or "version" in str(err.value) or "algorithm" in str(err.value)


def test_every_field_is_bound_through_info(kw, hybrid_ok, tmp_path):
    """The bound values feed the HPKE key schedule: open with any one changed fails."""
    keys, s, log, e = _entry(kw, tmp_path)
    ct = base64.b64decode(e["wrapped_dek"])
    base = dict(v=e["v"], alg=e["alg"], line_key=e["line_key"], dek_id=e["dek_id"], kid=e["recipient_kid"])
    assert s._open_raw(ct, kw._wrap_info(**base)) == _dek(1)
    for name, other in (("v", 2), ("alg", "x"), ("line_key", "y"), ("dek_id", "z"), ("kid", "k")):
        info = kw._wrap_info(**{**base, name: other})
        assert info != kw._wrap_info(**base), name
        with pytest.raises(Exception):
            s._open_raw(ct, info)


def test_flipped_byte_and_truncation_fail(kw, hybrid_ok, tmp_path):
    keys, s, log, e = _entry(kw, tmp_path)
    ct = bytearray(base64.b64decode(e["wrapped_dek"]))
    for mutate in (
        lambda b: b[:-1],
        lambda b: b[:600],
        lambda b: b"",
        lambda b: bytes([b[0] ^ 1]) + b[1:],
        lambda b: b[:-1] + bytes([b[-1] ^ 1]),
        lambda b: b[:1100] + bytes([b[1100] ^ 1]) + b[1101:],
    ):
        bad = dict(e, wrapped_dek=base64.b64encode(mutate(bytes(ct))).decode())
        _rewrite(log, bad)
        with pytest.raises(kw.WrapError):
            s.get_dek("d1")
    _rewrite(log, dict(e, wrapped_dek="@@not base64@@"))
    with pytest.raises(kw.WrapError):
        s.get_dek("d1")


def test_wrong_key_cannot_open(kw, hybrid_ok, tmp_path):
    keys, s, log, e = _entry(kw, tmp_path)
    other_keys = tmp_path / "other"
    o = kw.Sealer(other_keys)
    o.open()
    o.wrap(_dek(5), "zz")
    # place the entry where the other key looks for it, claiming the other kid
    ol = _hybrid_log(kw, other_keys, o)
    ol.write_text(json.dumps(dict(e, recipient_kid=o.kid), separators=(",", ":")) + "\n")
    with pytest.raises(kw.WrapError):
        o.get_dek("d1")
    ol.write_text(json.dumps(e, separators=(",", ":")) + "\n")
    with pytest.raises(kw.WrapError):
        o.get_dek("d1")


def test_unknown_dek_id_is_keyerror(kw, hybrid_ok, tmp_path):
    keys, s, log, e = _entry(kw, tmp_path)
    with pytest.raises(KeyError):
        s.get_dek("nope")


def test_torn_trailing_line_does_not_poison_the_next_append(kw, hybrid_ok, tmp_path):
    keys, s, log, e = _entry(kw, tmp_path)
    with open(log, "ab") as f:
        f.write(b'{"v":1,"alg":"HPKE-MLK')  # a crash mid-append, no newline
    assert s.wrap(_dek(2), "d2") == "hybrid"
    assert s.get_dek("d1") == _dek(1)
    assert s.get_dek("d2") == _dek(2)


# ------------------------------------------------------------ capability


def test_missing_crypto_library_is_its_own_state_not_an_error(kw, monkeypatch, tmp_path, caplog):
    def boom():
        raise ImportError("no cryptography")

    monkeypatch.setattr(kw, "_load_aesgcm", boom)
    monkeypatch.setattr(kw, "_load_hpke", boom)
    s = kw.Sealer(tmp_path / "keys")
    with caplog.at_level(logging.ERROR):
        s.open()
    assert s.state == "unavailable" and s.reason == "crypto_missing"
    with pytest.raises(kw.SealingUnavailable):
        s.wrap(_dek(), "d1")
    assert not (tmp_path / "keys").exists()
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    msg = errors[0].getMessage()
    assert "Secret sealing is off" in msg
    assert str(tmp_path) not in msg and "OpenSSL" not in msg.replace("OpenSSL 3.5+", "")


def test_old_cryptography_without_hpke_spools(kw, monkeypatch, tmp_path):
    def boom():
        raise ImportError("no hpke")

    monkeypatch.setattr(kw, "_load_hpke", boom)
    s = kw.Sealer(tmp_path / "keys")
    s.open()
    assert s.state == "spooled" and s.reason == "crypto_old"
    assert s.wrap(_dek(), "d1") == "spool"


def test_mlkem_unsupported_text_and_spool(kw, monkeypatch, tmp_path, caplog):
    _force_spool(monkeypatch, kw)
    s = kw.Sealer(tmp_path / "keys")
    with caplog.at_level(logging.ERROR):
        s.open()
        s.open()  # once per start, not once per open
    assert s.state == "spooled" and s.reason == "mlkem_unsupported"
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "needs cryptography 50+ and OpenSSL 3.5+" in errors[0]
    assert "Memory still works" in errors[0]
    st = s.status()
    assert set(st) >= {"state", "reason", "message", "fix"}
    assert str(tmp_path) not in json.dumps(st)


# ----------------------------------------------------------------- spool


def test_spool_entry_shape_key_modes_and_no_plaintext(kw, monkeypatch, tmp_path):
    _force_spool(monkeypatch, kw)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    dek = _dek(7)
    assert s.wrap(dek, "d1") == "spool"
    (log,) = _spool_logs(keys)
    e = _read_jsonl(log)[0]
    assert set(e) == {"v", "alg", "line_key", "dek_id", "kid", "nonce", "wrapped_dek"}
    assert e["v"] == 1 and e["alg"] == "A256GCM-SPOOL" == kw.ALG_SPOOL
    assert len(base64.b64decode(e["nonce"])) == 12
    assert base64.b64decode(e["wrapped_dek"]) != dek and dek not in log.read_bytes()
    keyfile = keys / "spool" / f"{e['kid']}.key"
    assert len(keyfile.read_bytes()) == 32
    if os.name == "posix":
        assert stat.S_IMODE(keyfile.stat().st_mode) == 0o600
        assert stat.S_IMODE((keys / "spool").stat().st_mode) == 0o700
        assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert s.get_dek("d1") == dek
    # a fresh process opens it too
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.get_dek("d1") == dek


def test_spool_nonces_are_fresh(kw, monkeypatch, tmp_path):
    _force_spool(monkeypatch, kw)
    s = kw.Sealer(tmp_path / "keys")
    s.open()
    for i in range(20):
        s.wrap(_dek(i), f"d{i}")
    (log,) = _spool_logs(tmp_path / "keys")
    nonces = [e["nonce"] for e in _read_jsonl(log)]
    assert len(set(nonces)) == 20


@pytest.mark.parametrize("field", ["line_key", "dek_id", "kid", "v", "alg"])
def test_spool_tamper_each_bound_field_fails(kw, monkeypatch, tmp_path, field):
    _force_spool(monkeypatch, kw)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    (log,) = _spool_logs(keys)
    e = _read_jsonl(log)[0]
    if field == "v":
        e["v"] = 2
    elif field == "alg":
        e["alg"] = "A256GCM"
    else:
        e[field] = e[field][:-1] + ("0" if e[field][-1] != "0" else "1")
    _rewrite(log, e)
    z = kw.Sealer(keys)
    z.open()
    with pytest.raises((kw.WrapError, KeyError)):
        z.get_dek(e["dek_id"] if field == "dek_id" else "d1")


def test_spool_flipped_and_truncated_fail(kw, monkeypatch, tmp_path):
    _force_spool(monkeypatch, kw)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    (log,) = _spool_logs(keys)
    e = _read_jsonl(log)[0]
    ct = base64.b64decode(e["wrapped_dek"])
    for bad in (ct[:-1], ct[1:], bytes([ct[0] ^ 1]) + ct[1:], b""):
        _rewrite(log, dict(e, wrapped_dek=base64.b64encode(bad).decode()))
        with pytest.raises(kw.WrapError):
            s.get_dek("d1")
    nonce = base64.b64decode(e["nonce"])
    _rewrite(log, dict(e, nonce=base64.b64encode(nonce[:-1]).decode()))
    with pytest.raises(kw.WrapError):
        s.get_dek("d1")


def test_spool_key_that_is_corrupt_is_never_replaced(kw, monkeypatch, tmp_path):
    _force_spool(monkeypatch, kw)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    (kf,) = list((keys / "spool").glob("*.key"))
    kf.write_bytes(b"short")
    s2 = kw.Sealer(keys)
    s2.open()
    # the damaged key is left alone; new spool entries use a new key
    assert kf.read_bytes() == b"short"
    assert s2.wrap(_dek(2), "d2") == "spool"
    assert kf.read_bytes() == b"short"
    with pytest.raises(kw.WrapError):
        s2.get_dek("d1")
    assert s2.get_dek("d2") == _dek(2)


def test_spool_rotates_to_a_new_kid(kw, monkeypatch, tmp_path):
    _force_spool(monkeypatch, kw)
    monkeypatch.setattr(kw, "SPOOL_ROTATE_AT", 3)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    for i in range(7):
        s.wrap(_dek(i), f"d{i}")
    logs = _spool_logs(keys)
    assert len(logs) == 3
    assert sorted(len(_read_jsonl(p)) for p in logs) == [1, 3, 3]
    assert len(list((keys / "spool").glob("*.key"))) == 3
    for i in range(7):
        assert s.get_dek(f"d{i}") == _dek(i)


def test_spool_dir_unwritable_means_unavailable_for_that_record(kw, monkeypatch, tmp_path):
    _force_spool(monkeypatch, kw)
    keys = tmp_path / "keys"
    keys.write_text("a file where the directory should be")
    s = kw.Sealer(keys)
    s.open()
    with pytest.raises(kw.SealingUnavailable):
        s.wrap(_dek(1), "d1")
    assert s.state == "unavailable"


# --------------------------------------------------------------- rewrap


def _spool_some(kw, monkeypatch, keys, n=4, rotate_at=2):
    """Spool n DEKs across several spool files, then restore a working hybrid."""
    monkeypatch.setattr(kw, "SPOOL_ROTATE_AT", rotate_at)
    with monkeypatch.context() as m:
        m.setattr(kw, "_mlkem_supported", lambda: False)
        s = kw.Sealer(keys)
        s.open()
        for i in range(n):
            assert s.wrap(_dek(i), f"d{i}") == "spool"
    # now bring up keys for the hybrid side
    h = kw.Sealer(keys)
    h.open()
    h._ensure_hybrid()
    assert h.state == "ready"
    return h


def test_rewrap_moves_spool_to_hybrid_and_removes_files_and_keys(kw, hybrid_ok, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=5, rotate_at=2)
    assert len(_spool_logs(keys)) == 3
    rep = h.rewrap_spool()
    assert rep["rewrapped"] == 5 and rep["failed"] == 0 and rep["kept"] == 0
    assert _spool_logs(keys) == []
    assert not list((keys / "spool").glob("*.key"))
    assert not (keys / "spool" / "current").exists() or not (keys / "spool" / "current").read_text().strip()
    log = _hybrid_log(kw, keys, h)
    ids = [e["dek_id"] for e in _read_jsonl(log)]
    assert sorted(ids) == [f"d{i}" for i in range(5)]
    fresh = kw.Sealer(keys)
    fresh.open()
    for i in range(5):
        assert fresh.get_dek(f"d{i}") == _dek(i)
    again = h.rewrap_spool()
    assert again["rewrapped"] == 0


def test_rewrap_is_idempotent_when_a_hybrid_wrap_already_exists(kw, hybrid_ok, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=2, rotate_at=10)
    # first run crashes right after the hybrid append, before the spool is removed
    crash_at(monkeypatch, kw, "rewrap_before_unlink_file")
    with pytest.raises(Crash):
        h.rewrap_spool()
    monkeypatch.setattr(kw, "_crash_hook", lambda name: None)
    n_before = len(_read_jsonl(_hybrid_log(kw, keys, h)))
    h2 = kw.Sealer(keys)
    h2.open()
    h2.rewrap_spool()
    assert len(_read_jsonl(_hybrid_log(kw, keys, h2))) == n_before  # not wrapped twice
    assert _spool_logs(keys) == []
    assert h2.get_dek("d0") == _dek(0) and h2.get_dek("d1") == _dek(1)


def test_crash_points_are_declared(kw):
    pts = set(kw.CRASH_POINTS)
    assert {
        "hybrid_appended",
        "spool_key_created",
        "spool_current_written",
        "spool_appended",
        "rewrap_hybrid_appended",
        "rewrap_before_unlink_file",
        "rewrap_after_unlink_file",
        "rewrap_after_unlink_key",
    } <= pts


@pytest.mark.parametrize("nth", [1, 2])
def test_rewrap_crash_at_every_point_keeps_every_dek_openable(kw, hybrid_ok, monkeypatch, tmp_path, nth):
    points = [p for p in kw.CRASH_POINTS if p.startswith("rewrap_")]
    assert points
    for point in points:
        keys = tmp_path / f"keys-{point}-{nth}"
        h = _spool_some(kw, monkeypatch, keys, n=4, rotate_at=2)
        seen = crash_at(monkeypatch, kw, point, nth=nth)
        try:
            h.rewrap_spool()
            crashed = False
        except Crash:
            crashed = True
        monkeypatch.setattr(kw, "_crash_hook", lambda name: None)
        assert seen["n"] >= 1, f"{point} was never reached"
        # a new process sees every DEK
        mid = kw.Sealer(keys)
        mid.open()
        for i in range(4):
            assert mid.get_dek(f"d{i}") == _dek(i), (point, nth, crashed, i)
        # and finishing the job leaves hybrid only
        done = kw.Sealer(keys)
        done.open()
        rep = done.rewrap_spool()
        assert rep["failed"] == 0, (point, rep)
        assert _spool_logs(keys) == [], point
        if point == "rewrap_after_unlink_file":
            # the log is gone but its key was left: never auto-deleted, reported
            assert done.status()["orphan_spool_keys"] == 1
        else:
            assert not list((keys / "spool").glob("*.key")), point
        final = kw.Sealer(keys)
        final.open()
        for i in range(4):
            assert final.get_dek(f"d{i}") == _dek(i)
        ids = [e["dek_id"] for e in _read_jsonl(_hybrid_log(kw, keys, final))]
        assert sorted(set(ids)) == [f"d{i}" for i in range(4)], point


@pytest.mark.parametrize("point", ["spool_key_created", "spool_current_written", "spool_appended", "hybrid_appended"])
def test_write_side_crash_never_loses_earlier_deks(kw, monkeypatch, tmp_path, point):
    keys = tmp_path / "keys"
    if point == "hybrid_appended" and not getattr(kw, "_mlkem_supported", lambda: True)():
        pytest.skip("no ML-KEM here")
    if point.startswith("spool"):
        _force_spool(monkeypatch, kw)
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(0), "d0")
    seen = crash_at(monkeypatch, kw, point, nth=1 if point != "spool_key_created" else 1)
    if point in ("spool_key_created", "spool_current_written"):
        # these only fire when a new spool key is made: force a rotation
        monkeypatch.setattr(kw, "SPOOL_ROTATE_AT", 1)
    try:
        s.wrap(_dek(1), "d1")
    except Crash:
        pass
    monkeypatch.setattr(kw, "_crash_hook", lambda name: None)
    assert seen["n"] >= 1
    after = kw.Sealer(keys)
    after.open()
    assert after.get_dek("d0") == _dek(0)
    assert after.wrap(_dek(2), "d2") in ("hybrid", "spool")
    assert after.get_dek("d2") == _dek(2)


def test_failed_unwrap_keeps_entry_and_key_and_reports(kw, hybrid_ok, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=2, rotate_at=10)
    (log,) = _spool_logs(keys)
    entries = _read_jsonl(log)
    ct = bytearray(base64.b64decode(entries[0]["wrapped_dek"]))
    ct[0] ^= 1
    entries[0]["wrapped_dek"] = base64.b64encode(bytes(ct)).decode()
    log.write_text("".join(json.dumps(e, separators=(",", ":")) + "\n" for e in entries))
    rep = h.rewrap_spool()
    assert rep["failed"] == 1
    assert log.exists() and list((keys / "spool").glob("*.key"))
    # the good one got its hybrid wrap, the bad one is reported, nothing deleted
    assert h.get_dek("d1") == _dek(1)
    assert any(e["dek_id"] == "d1" for e in _read_jsonl(_hybrid_log(kw, keys, h)))


def test_rewrap_does_nothing_when_hybrid_is_not_ready(kw, monkeypatch, tmp_path):
    _force_spool(monkeypatch, kw)
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    rep = s.rewrap_spool()
    assert rep["rewrapped"] == 0
    assert _spool_logs(keys) and list((keys / "spool").glob("*.key"))
    assert s.get_dek("d1") == _dek(1)


def test_orphan_spool_key_with_no_entries_is_left_alone_and_reported(kw, hybrid_ok, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=2, rotate_at=10)
    crash_at(monkeypatch, kw, "rewrap_after_unlink_file")
    with pytest.raises(Crash):
        h.rewrap_spool()
    monkeypatch.setattr(kw, "_crash_hook", lambda name: None)
    assert list((keys / "spool").glob("*.key"))  # key left behind by the crash
    h2 = kw.Sealer(keys)
    h2.open()
    h2.rewrap_spool()
    assert list((keys / "spool").glob("*.key"))  # ruling: never delete on an inferred orphan
    assert h2.status()["orphan_spool_keys"] == 1


# ------------------------------------------------------------ two processes

_WORKER = r"""
import hashlib, os, sys, time
from taosmd import keywrap
keys, w, n, go = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
mode = sys.argv[5]
if mode == "spool":
    keywrap._mlkem_supported = lambda: False
while not os.path.exists(go):
    time.sleep(0.005)
s = keywrap.Sealer(keys)
s.open()
for i in range(n):
    dek = hashlib.sha256(("w%d-%d" % (w, i)).encode()).digest()
    s.wrap(dek, "w%di%d" % (w, i))
print(s.kid or "")
"""


def _two_procs(kw, tmp_path, mode, workers=4, n=12):
    keys = tmp_path / "keys"
    go = tmp_path / "go"
    home = tmp_path / "home"
    procs = [run_py(_WORKER, str(keys), str(w), str(n), str(go), mode, home=home) for w in range(workers)]
    time.sleep(0.5)
    go.write_text("go")
    outs = []
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err
        outs.append(out.strip())
    return keys, outs


def test_four_processes_race_key_creation_and_wraps(kw, hybrid_ok, tmp_path):
    keys, outs = _two_procs(kw, tmp_path, "hybrid")
    assert len(set(outs)) == 1 and outs[0]  # one key, everyone agrees
    s = kw.Sealer(keys)
    s.open()
    assert s.kid == outs[0]
    log = _hybrid_log(kw, keys, s)
    entries = _read_jsonl(log)  # every line parses: no interleaving
    assert len(entries) == 48
    for w in range(4):
        for i in range(12):
            assert s.get_dek(f"w{w}i{i}") == hashlib.sha256(f"w{w}-{i}".encode()).digest()


def test_four_processes_race_the_spool(kw, tmp_path):
    keys, _ = _two_procs(kw, tmp_path, "spool")
    s = kw.Sealer(keys)
    s.open()
    logs = _spool_logs(keys)
    total = sum(len(_read_jsonl(p)) for p in logs)
    assert total == 48
    assert len(logs) == 1  # one spool key, created once
    for w in range(4):
        for i in range(12):
            assert s.get_dek(f"w{w}i{i}") == hashlib.sha256(f"w{w}-{i}".encode()).digest()


def test_process_state_registry_is_enum_only(kw, tmp_path):
    kw._reset_process_state()
    assert kw.process_sealing_state() == "unknown"
    s = kw.Sealer(tmp_path / "keys")
    s.open()
    assert kw.process_sealing_state() in ("ready", "spooled", "unavailable")
    s.close()
    assert kw.process_sealing_state() == "unknown"


def test_describe_texts_carry_no_paths_or_openssl_strings(kw):
    for code in kw.REASONS:
        text, fix = kw.describe(code)
        blob = text + " " + fix
        assert "/" not in blob.replace("keys/", "") and "OpenSSL error" not in blob
        assert text.startswith("Secret sealing is") or text.startswith("Secret sealing")


# ------------------------------------------------------ guards added in review


def test_failed_self_test_round_trip_means_spooled_not_ready(kw, hybrid_ok, tmp_path, monkeypatch):
    """Binding 1: ready is a round trip, not 'a public key exists'. Files all look fine here."""
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")

    class Broken:
        def encrypt(self, *a, **k):
            return b"x" * 1168

        def decrypt(self, *a, **k):
            return b"not the key"

    monkeypatch.setattr(kw, "_suite", lambda: Broken())
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "spooled" and s2.reason == "roundtrip_failed"
    monkeypatch.undo()
    # a failed round trip is sticky for this key identity: hybrid is not used again
    assert s2.wrap(_dek(2), "d2") == "spool" and s2.reason == "roundtrip_failed"
    # until the key file changes (restored from backup): then it is checked afresh
    priv = keys / kw.PRIVATE_KEY_FILE
    priv.write_bytes(priv.read_bytes() + b"\n")
    s2._hybrid_retry_at = 0.0  # (the 5 s retry gate)
    assert s2.wrap(_dek(3), "d3") == "hybrid" and s2.state == "ready"


def test_rewrap_keeps_the_spool_when_the_hybrid_append_is_lost(kw, hybrid_ok, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=3, rotate_at=10)
    real = kw._append_lines

    def lossy(path, entries):
        if not path.name.startswith("spool-"):
            return  # the hybrid append silently went nowhere
        return real(path, entries)

    monkeypatch.setattr(kw, "_append_lines", lossy)
    rep = h.rewrap_spool()
    assert rep["failed"] >= 1 and rep["rewrapped"] == 0
    assert _spool_logs(keys) and list((keys / "spool").glob("*.key"))
    monkeypatch.undo()
    for i in range(3):
        assert kw.Sealer(keys).get_dek(f"d{i}") == _dek(i)


def test_rewrap_keeps_the_spool_when_the_new_wrap_does_not_open(kw, hybrid_ok, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=2, rotate_at=10)
    monkeypatch.setattr(h, "_open_raw", lambda wrapped, info: b"\x00" * 32)
    rep = h.rewrap_spool()
    assert rep["failed"] >= 2 and rep["rewrapped"] == 0
    assert _spool_logs(keys) and list((keys / "spool").glob("*.key"))


def test_crash_after_private_key_written_before_public(kw, hybrid_ok, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    crash_at(monkeypatch, kw, "key_created")
    with pytest.raises(Crash):
        s.wrap(_dek(1), "d1")
    monkeypatch.setattr(kw, "_crash_hook", lambda name: None)
    assert (keys / kw.PRIVATE_KEY_FILE).exists() and not (keys / kw.PUBLIC_KEY_FILE).exists()
    priv = (keys / kw.PRIVATE_KEY_FILE).read_bytes()
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "ready"
    assert s2.wrap(_dek(2), "d2") == "hybrid"
    assert (keys / kw.PRIVATE_KEY_FILE).read_bytes() == priv  # same key, public rebuilt
    assert s2.get_dek("d2") == _dek(2)


def test_both_key_files_gone_with_wraps_present_is_never_replaced(kw, hybrid_ok, tmp_path):
    keys = tmp_path / "keys"
    s = kw.Sealer(keys)
    s.open()
    s.wrap(_dek(1), "d1")
    (keys / kw.PRIVATE_KEY_FILE).unlink()
    (keys / kw.PUBLIC_KEY_FILE).unlink()
    s2 = kw.Sealer(keys)
    s2.open()
    assert s2.state == "spooled" and s2.reason == "key_unreadable"
    assert s2.wrap(_dek(2), "d2") == "spool"
    assert not (keys / kw.PRIVATE_KEY_FILE).exists() and not (keys / kw.PUBLIC_KEY_FILE).exists()


def test_rewrap_of_thousands_of_entries_is_not_quadratic(kw, hybrid_ok, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spool_some(kw, monkeypatch, keys, n=0, rotate_at=10**6)
    with monkeypatch.context() as m:
        m.setattr(kw, "_mlkem_supported", lambda: False)
        s = kw.Sealer(keys)
        s.open()
        for i in range(1500):
            s.wrap(_dek(i), f"d{i}")
    t0 = time.time()
    rep = h.rewrap_spool()
    took = time.time() - t0
    assert rep["rewrapped"] == 1500 and rep["failed"] == 0
    assert took < 60  # about a second on a laptop; a per-entry re-read of the log would not finish


def test_spool_aad_binds_each_field(kw):
    ref = kw._spool_aad(1, kw.ALG_SPOOL, "l", "d", "k")
    others = [
        kw._spool_aad(2, kw.ALG_SPOOL, "l", "d", "k"),
        kw._spool_aad(1, "x", "l", "d", "k"),
        kw._spool_aad(1, kw.ALG_SPOOL, "m", "d", "k"),
        kw._spool_aad(1, kw.ALG_SPOOL, "l", "e", "k"),
        kw._spool_aad(1, kw.ALG_SPOOL, "l", "d", "j"),
    ]
    assert all(o != ref for o in others) and len(set(others)) == 5


def test_create_new_never_replaces_an_existing_file(kw, tmp_path):
    d = tmp_path / "files"
    d.mkdir()
    p = d / "k"
    assert kw._create_new(p, b"first") is True
    assert kw._create_new(p, b"second") is False
    assert p.read_bytes() == b"first"
    assert [x.name for x in d.iterdir()] == ["k"]


def test_spool_key_that_does_not_read_back_is_not_used(kw, monkeypatch, tmp_path):
    _force_spool(monkeypatch, kw)
    real = kw._create_new
    monkeypatch.setattr(kw, "_create_new", lambda path, data: real(path, data[::-1]))
    s = kw.Sealer(tmp_path / "keys")
    s.open()
    with pytest.raises(kw.SealingUnavailable):
        s.wrap(_dek(1), "d1")
    assert _spool_logs(tmp_path / "keys") == []


_HOLD = r"""
import sys, time
from taosmd import keywrap
keywrap._mlkem_supported = lambda: False
s = keywrap.Sealer(sys.argv[1]); s.open()
print("started", flush=True)
s.wrap(b"k" * 32, "held")
print("wrapped", flush=True)
"""


def test_keywrap_lock_is_held_across_processes(kw, tmp_path):
    keys = tmp_path / "keys"
    with kw._KeysLock(keys, "spool"):
        p = run_py(_HOLD, str(keys), home=tmp_path / "home")
        assert p.stdout.readline().strip() == "started"
        time.sleep(1.0)
        assert p.poll() is None  # still blocked on our lock: not wrapped yet
        assert not _spool_logs(keys)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 0, err
    assert "wrapped" in out and len(_spool_logs(keys)) == 1
