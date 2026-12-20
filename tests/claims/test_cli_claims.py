"""CLI parser tests for ``taosmd claims status`` and ``taosmd verify``.

Tests build the parser via the exported ``_build_parser()`` helper (refactored
out of ``main()`` in cli.py with identical behaviour) and assert that the two
new subcommands parse and route to the right handler.
"""
from __future__ import annotations

import asyncio
import sys
from io import StringIO

import pytest

from taosmd.claims.store import ClaimStore
from taosmd.cli import _build_parser, _claims_cmd


def test_claims_status_parses():
    parser = _build_parser()
    args = parser.parse_args(["--data-dir", "/tmp/td", "claims", "status"])
    assert args.cmd == "claims"
    assert args.claims_cmd == "status"
    assert args.data_dir == "/tmp/td"


def test_claims_requires_subcommand():
    parser = _build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["claims"])


def test_verify_parses_defaults():
    parser = _build_parser()
    args = parser.parse_args(["verify"])
    assert args.cmd == "verify"
    # --model resolves at run time from the "verify" role (shipped default
    # qwen3:4b-instruct-2507), so the parser leaves it unset.
    assert args.model is None
    assert args.ollama_url == "http://localhost:11434"
    assert args.batch == 100


def test_verify_parses_overrides():
    parser = _build_parser()
    args = parser.parse_args([
        "verify",
        "--model", "llama3:8b",
        "--ollama-url", "http://192.168.1.2:11434",
        "--batch", "50",
    ])
    assert args.cmd == "verify"
    assert args.model == "llama3:8b"
    assert args.ollama_url == "http://192.168.1.2:11434"
    assert args.batch == 50


def test_verify_parses_with_data_dir():
    parser = _build_parser()
    args = parser.parse_args(["--data-dir", "/custom/dir", "verify"])
    assert args.data_dir == "/custom/dir"
    assert args.cmd == "verify"


def test_claims_status_output_includes_by_extractor(tmp_path):
    """CLI claims status output includes the by_extractor suffix."""
    # Create a claims.db with some claims
    claims_db = tmp_path / "claims.db"
    store = ClaimStore(db_path=str(claims_db))
    asyncio.run(store.init())
    asyncio.run(store.add_claim("a b", [1], source_extractor="regex"))
    asyncio.run(store.add_claim("c d", [2], source_extractor="llm"))
    asyncio.run(store.add_claim("e f", [3], source_extractor=""))
    asyncio.run(store.close())

    # Capture stdout from _claims_cmd
    parser = _build_parser()
    args = parser.parse_args(["--data-dir", str(tmp_path), "claims", "status"])
    old_stdout = sys.stdout
    sys.stdout = captured = StringIO()
    try:
        rc = _claims_cmd(args)
    finally:
        sys.stdout = old_stdout

    output = captured.getvalue()
    assert rc == 0
    assert "by_extractor=" in output
    # Should show all three extractor labels
    assert "regex:1" in output
    assert "llm:1" in output
    assert "unknown:1" in output


def test_verify_uses_configured_llm_endpoint(tmp_path, monkeypatch):
    """A configured llm_endpoint url/backend reaches the verify cli path."""
    import json
    import os

    import taosmd.cli as cli
    from taosmd.claims import verifier as verifier_mod

    data_dir = str(tmp_path)
    with open(os.path.join(data_dir, "config.json"), "w") as f:
        json.dump({"llm_endpoint": {"url": "http://custom-gateway:9000", "backend": "openai"}}, f)

    captured = {}

    class FakeVerifier:
        def __init__(self, client, ollama_url, model, timeout=60.0, backend="ollama"):
            captured["url"] = ollama_url
            captured["backend"] = backend
            captured["model"] = model

        def verify(self, claim_text, span_texts):
            return ("unverified", "fake")

    monkeypatch.setattr(verifier_mod, "LocalEntailmentVerifier", FakeVerifier)

    rc = cli.main(["--data-dir", data_dir, "verify"])
    assert rc == 0
    assert captured["url"] == "http://custom-gateway:9000"
    assert captured["backend"] == "openai"
    assert captured["model"] == "qwen3:4b-instruct-2507"


def test_verify_ollama_url_overrides_config(tmp_path, monkeypatch):
    """Explicit --ollama-url must override the configured llm_endpoint url."""
    import json
    import os

    import taosmd.cli as cli
    from taosmd.claims import verifier as verifier_mod

    data_dir = str(tmp_path)
    with open(os.path.join(data_dir, "config.json"), "w") as f:
        json.dump({"llm_endpoint": {"url": "http://custom-gateway:9000", "backend": "openai"}}, f)

    captured = {}

    class FakeVerifier:
        def __init__(self, client, ollama_url, model, timeout=60.0, backend="ollama"):
            captured["url"] = ollama_url
            captured["backend"] = backend
            captured["model"] = model

        def verify(self, claim_text, span_texts):
            return ("unverified", "fake")

    monkeypatch.setattr(verifier_mod, "LocalEntailmentVerifier", FakeVerifier)

    # Pass explicit --ollama-url, it should override the config
    rc = cli.main([
        "--data-dir", data_dir,
        "verify",
        "--ollama-url", "http://override-url:11434",
    ])
    assert rc == 0
    assert captured["url"] == "http://override-url:11434", f"Expected override URL, got {captured['url']}"
    assert captured["backend"] == "openai"  # backend from config should still be used
    assert captured["model"] == "qwen3:4b-instruct-2507"


def test_verify_explicit_default_ollama_url_still_overrides_config(tmp_path, monkeypatch):
    """--ollama-url typed with the default value still beats the configured url."""
    import json
    import os

    import taosmd.cli as cli
    from taosmd.claims import verifier as verifier_mod

    data_dir = str(tmp_path)
    with open(os.path.join(data_dir, "config.json"), "w") as f:
        json.dump({"llm_endpoint": {"url": "http://custom-gateway:9000", "backend": "openai"}}, f)
    captured = {}

    class FakeVerifier:
        def __init__(self, client, ollama_url, model, timeout=60.0, backend="ollama"):
            captured["url"] = ollama_url

        def verify(self, claim_text, span_texts):
            return ("unverified", "fake")

    monkeypatch.setattr(verifier_mod, "LocalEntailmentVerifier", FakeVerifier)
    rc = cli.main(["--data-dir", data_dir, "verify", "--ollama-url", "http://localhost:11434"])
    assert rc == 0
    assert captured["url"] == "http://localhost:11434"
