"""Long-text performance tests for the regex fact extractor.

Verifies that `_S` anchored to word boundaries prevents O(N*M) backtracking
on long texts without spaces (e.g. Chinese, hashes, base64, URLs).
"""
import time
import pytest

from taosmd.memory_extractor import extract_facts_from_text


def test_long_chinese_no_space_performance():
    """3000 Chinese characters without a space should take < 1s."""
    # CJK Unified Ideographs block: a long string with no whitespace
    chinese = "經" * 3000
    start = time.perf_counter()
    facts = extract_facts_from_text(chinese)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"Took {elapsed:.2f}s for 3000 Chinese chars, expected < 1s"
    assert len(facts) == 0


def test_many_a_no_space_performance():
    """3000 'a' characters without spaces should take < 1s."""
    a_text = "a" * 3000
    start = time.perf_counter()
    facts = extract_facts_from_text(a_text)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"Took {elapsed:.2f}s for 3000 'a' chars, expected < 1s"
    assert len(facts) == 0


def test_alice_bob_same_facts():
    """"Alice uses Python. Bob-2 works on taOS." gives the same two facts as before."""
    text = "Alice uses Python. Bob-2 works on taOS."
    facts = extract_facts_from_text(text)
    # Should extract exactly two facts: Alice uses Python, Bob-2 works on taOS
    assert len(facts) == 2, f"Expected 2 facts, got {len(facts)}: {facts}"
    facts_texts = {f["subject"] + " " + f["predicate"] + " " + f["object"] for f in facts}
    assert "Alice uses Python" in facts_texts
    assert "Bob-2 works_on taOS" in facts_texts
