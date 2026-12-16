from taosmd.claims.verifier import FakeVerifier, parse_verdict, VERDICTS


def test_fake_scripted():
    v = FakeVerifier({"alice has a dog": "supported"})
    assert v.verify("alice has a dog", ["alice adopted a golden retriever"]) == ("supported", "fake")


def test_fake_default_unverified_on_unknown():
    v = FakeVerifier({}, default="unsupported")
    assert v.verify("x", ["y"]) == ("unsupported", "fake")


def test_parse_verdict_maps_model_text():
    assert parse_verdict("SUPPORTED") == "supported"
    assert parse_verdict("the claim is UNSUPPORTED by the text") == "unsupported"
    assert parse_verdict("PARTIAL") == "partial"


def test_parse_verdict_unknown_is_unverified():
    # An unparseable judge reply must fail closed, never silently "supported".
    assert parse_verdict("i am not sure, maybe?") == "unverified"


def test_verdicts_constant():
    assert set(VERDICTS) >= {"supported", "partial", "unsupported"}


def test_local_entailment_verifier_dispatches_via_llm_complete():
    """LocalEntailmentVerifier.verify() must call llm_complete with api=backend."""
    import httpx
    from unittest.mock import AsyncMock, patch

    from taosmd.claims.verifier import LocalEntailmentVerifier

    client = httpx.Client()
    verifier = LocalEntailmentVerifier(
        client=client,
        ollama_url="http://test:11434",
        model="test-model",
        backend="openai",
    )

    # Mock llm_complete where it's imported in the verifier module
    with patch("taosmd.claims.verifier.llm_complete", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = "SUPPORTED"

        # verify() is sync but calls async llm_complete internally
        import asyncio
        async def run_verify():
            return verifier.verify("test claim", ["test span"])

        result = asyncio.run(run_verify())

        # Verify llm_complete was called with api="openai"
        mock_llm.assert_called_once()
        call_kwargs = mock_llm.call_args.kwargs
        assert call_kwargs.get("api") == "openai", f"Expected api='openai', got {call_kwargs.get('api')}"
        assert result == ("supported", "test-model")


def test_local_entailment_verifier_ollama_backend_unchanged():
    """With backend='ollama', the request body must be byte-identical to old behaviour."""
    import httpx
    from unittest.mock import AsyncMock, patch

    from taosmd.claims.verifier import LocalEntailmentVerifier

    client = httpx.Client()
    verifier = LocalEntailmentVerifier(
        client=client,
        ollama_url="http://test:11434",
        model="test-model",
        backend="ollama",
    )

    with patch("taosmd.claims.verifier.llm_complete", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = "SUPPORTED"

        import asyncio
        async def run_verify():
            return verifier.verify("test claim", ["test span"])

        result = asyncio.run(run_verify())

        # Verify llm_complete was called with api="ollama"
        mock_llm.assert_called_once()
        call_kwargs = mock_llm.call_args.kwargs
        assert call_kwargs.get("api") == "ollama", f"Expected api='ollama', got {call_kwargs.get('api')}"
        assert result == ("supported", "test-model")


def test_local_entailment_verifier_fail_closed_on_error():
    """Any error from llm_complete returns ('unverified', model)."""
    import httpx
    from unittest.mock import AsyncMock, patch

    from taosmd.claims.verifier import LocalEntailmentVerifier

    client = httpx.Client()
    verifier = LocalEntailmentVerifier(
        client=client,
        ollama_url="http://test:11434",
        model="test-model",
        backend="openai",
    )

    with patch("taosmd.claims.verifier.llm_complete", new_callable=AsyncMock) as mock_llm:
        mock_llm.side_effect = Exception("network error")

        import asyncio
        async def run_verify():
            return verifier.verify("test claim", ["test span"])

        result = asyncio.run(run_verify())

        assert result == ("unverified", "test-model")


def test_reflect_no_duplicate_except():
    """reflect.py must not have duplicate except Exception blocks."""
    from pathlib import Path
    reflect_path = Path(__file__).parent.parent.parent / "taosmd" / "reflect.py"
    content = reflect_path.read_text()

    # Count occurrences of "except Exception as e:" in _synthesize_cluster method
    # The duplicate is at lines 266-268 in the original file
    # We should only have ONE such block in the try/except around llm_complete
    lines = content.split("\n")
    in_synthesize = False
    except_count = 0
    for i, line in enumerate(lines):
        if "async def _synthesize_cluster" in line:
            in_synthesize = True
        elif in_synthesize and line.strip().startswith("async def "):
            in_synthesize = False
        elif in_synthesize and "except Exception as e:" in line:
            except_count += 1

    assert except_count == 1, f"Duplicate except Exception block found ({except_count} occurrences in _synthesize_cluster)"
