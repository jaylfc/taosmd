"""Tests for the strict recall gate with pending claims.

These tests verify that turns whose claims write failed (marked
`claims_pending:<id>` in vector-memory.db) are correctly handled by
the strict recall gate: a pending turn with extractable facts gets
``claim_status=unverified`` and is excluded from strict search results,
while a pending turn without such facts stays as-is and remains in
strict search.
"""
import asyncio
import pytest

from taosmd.claims.store import ClaimStore
from taosmd import api as a


def _store(tmp_path):
    s = ClaimStore(db_path=str(tmp_path / "claims.db"))
    asyncio.run(s.init())
    return s


def _claim(cs, spans, status):
    cid = asyncio.run(cs.add_claim("fact " + str(spans), list(spans),
                                   source_extractor="regex"))
    asyncio.run(cs.set_status(cid, status, verifier_model="m", now=1.0))
    return cid


class MockVectorPendingFact:
    """Vector memory that reports one span as claims_pending."""
    def claims_pending(self, agent=None):
        return [(1, {"v": 1, "agent": "a"})]


class MockVectorNoPending:
    """Vector memory that reports no pending spans."""
    def claims_pending(self, agent=None):
        return []


class MockStores:
    """Minimal stores dict used by _attach_and_gate_claims."""
    def __getitem__(self, key):
        if key == "vector":
            return MockVectorPendingFact()
        if key == "claims":
            return self.cs
        raise KeyError(key)
    def get(self, key):
        return self[key]


class MockStoresNoPending:
    """Minimal stores dict with no pending claims."""
    def __getitem__(self, key):
        if key == "vector":
            return MockVectorNoPending()
        if key == "claims":
            return self.cs
        raise KeyError(key)
    def get(self, key):
        return self[key]


@pytest.fixture
def cs_and_stores(tmp_path):
    cs = _store(tmp_path)
    _claim(cs, [1], "supported")
    return cs, MockStores()


@pytest.fixture
def cs_and_stores_no_pending(tmp_path):
    cs = _store(tmp_path)
    _claim(cs, [1], "supported")
    return cs, MockStoresNoPending()


class TestStrictGatePending:
    """Strict mode with pending claims."""

    def test_pending_turn_with_fact_is_excluded_from_strict(self, cs_and_stores):
        """A pending turn whose text contains an extractable fact gets
        claim_status=unverified and is dropped by the strict gate."""
        cs, stores = cs_and_stores
        hits = [
            {
                "text": "user prefers dark mode",
                "confidence": 0.5,
                "metadata": {"archive_span_id": 1},
            }
        ]
        result = asyncio.run(a._attach_and_gate_claims(hits, cs, "strict", stores))
        # The strict gate drops unverified hits, so count should be 0
        assert len(result) == 0

    def test_pending_turn_without_fact_stays_in_strict(self, cs_and_stores_no_pending):
        """A pending turn without an extractable fact stays as-is and
        remains in strict search results."""
        cs, stores = cs_and_stores_no_pending
        hits = [
            {"text": "some random text", "confidence": 0.5,
             "metadata": {"archive_span_id": 1}},
        ]
        result = asyncio.run(a._attach_and_gate_claims(hits, cs, "strict", stores))
        # The hit is kept because claim_status is not unverified
        assert len(result) == 1

    def test_default_mode_keeps_unverified(self, cs_and_stores):
        """prefer_verified mode keeps unverified hits (gate is unaffected)."""
        cs, stores = cs_and_stores
        hits = [
            {"text": "user prefers dark mode", "confidence": 0.5,
             "metadata": {"archive_span_id": 1}},
        ]
        result = asyncio.run(a._attach_and_gate_claims(hits, cs, "prefer_verified", stores))
        assert len(result) == 1

    def test_off_mode_passthrough(self, cs_and_stores):
        """off mode is a passthrough (gate is unaffected)."""
        cs, stores = cs_and_stores
        hits = [
            {"text": "user prefers dark mode", "confidence": 0.5,
             "metadata": {"archive_span_id": 1}},
        ]
        result = asyncio.run(a._attach_and_gate_claims(hits, cs, "off", stores))
        assert len(result) == 1


class TestStrictGateDefaultBehavior:
    """Verify default/prefer_verified modes are unaffected."""

    def test_prefer_verified_with_pending_no_fact(self, cs_and_stores_no_pending):
        cs, stores = cs_and_stores_no_pending
        hits = [
            {"text": "some random text", "confidence": 0.5,
             "metadata": {"archive_span_id": 1}},
        ]
        result = asyncio.run(a._attach_and_gate_claims(hits, cs, "prefer_verified", stores))
        assert len(result) == 1

    def test_strict_with_supported_no_pending(self, cs_and_stores_no_pending):
        """strict mode with a supported claim (no pending) keeps the hit."""
        cs, stores = cs_and_stores_no_pending
        hits = [
            {"text": "test", "confidence": 0.5, "metadata": {"archive_span_id": 1}},
        ]
        result = asyncio.run(a._attach_and_gate_claims(hits, cs, "strict", stores))
        assert len(result) == 1