"""ML-KEM must really run here. These tests never skip.

The other sealing tests skip when the crypto library has no ML-KEM, so on their
own they would stay green on a machine that never used the hybrid wrap.
cryptography 47 imports the ML-KEM classes and fails only when one is used, so
this does a real round trip.
"""

from __future__ import annotations

import pytest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hpke
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from taosmd import keywrap
from taosmd.archive import ArchiveStore
from tests._seal_support import TOKEN


def test_mlkem768_round_trip():
    key = MLKEM768PrivateKey.generate()
    secret, ciphertext = key.public_key().encapsulate()
    assert key.decapsulate(ciphertext) == secret
    assert keywrap._mlkem_supported() is True


def test_hybrid_hpke_opens_only_with_both_keys_and_the_same_info():
    suite = hpke.Suite(hpke.KEM.MLKEM768_X25519, hpke.KDF.HKDF_SHA256, hpke.AEAD.AES_256_GCM)
    ml, x = MLKEM768PrivateKey.generate(), X25519PrivateKey.generate()
    key = hpke.MLKEM768X25519PrivateKey(ml, x)
    sealed = suite.encrypt(b"d" * 32, key.public_key(), info=b"record 1")
    assert suite.decrypt(sealed, key, info=b"record 1") == b"d" * 32
    wrong = [
        (hpke.MLKEM768X25519PrivateKey(MLKEM768PrivateKey.generate(), x), b"record 1"),
        (hpke.MLKEM768X25519PrivateKey(ml, X25519PrivateKey.generate()), b"record 1"),
        (key, b"record 2"),
    ]
    for other, info in wrong:
        with pytest.raises(InvalidTag):
            suite.decrypt(sealed, other, info=info)


@pytest.mark.asyncio
async def test_a_secret_is_sealed_with_the_hybrid_wrap(tmp_path):
    """The store uses the hybrid wrap, not the local spool key."""
    store = ArchiveStore(archive_dir=tmp_path / "archive", index_path=tmp_path / "index.db")
    await store.init()
    try:
        await store.record("conversation", {"content": "key " + TOKEN})
        assert store.sealing_status()["state"] == "ready"
    finally:
        await store.close()
    logs = [p.name for p in (tmp_path / "keys" / "wraps").glob("*.jsonl")]
    assert logs and not [n for n in logs if n.startswith("spool-")]
