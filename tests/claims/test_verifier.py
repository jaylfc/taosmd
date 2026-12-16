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


def _recording_client(reply_json, calls, fail=False):
    """A real httpx.Client on a mock transport that records each request."""
    import json

    import httpx

    def handler(request):
        calls.append((str(request.url), json.loads(request.content), dict(request.headers)))
        if fail:
            raise httpx.ConnectError("network error")
        return httpx.Response(200, json=reply_json)

    return httpx.Client(transport=httpx.MockTransport(handler), headers={"X-Caller": "kept"})


def test_local_entailment_verifier_openai_backend_uses_chat_completions():
    """backend='openai' posts a chat-completions request through the caller's client."""
    from taosmd.claims.verifier import LocalEntailmentVerifier

    calls = []
    client = _recording_client({"choices": [{"message": {"content": "SUPPORTED"}}]}, calls)
    v = LocalEntailmentVerifier(client=client, ollama_url="http://gw:9000/", model="m", backend="openai")
    assert v.verify("claim", ["span"]) == ("supported", "m")
    url, body, headers = calls[0]
    assert url == "http://gw:9000/v1/chat/completions"
    assert body["model"] == "m" and body["messages"][0]["role"] == "user"
    assert "claim" in body["messages"][0]["content"]
    assert headers.get("x-caller") == "kept"  # the injected client was used


def test_local_entailment_verifier_ollama_backend_unchanged():
    """backend='ollama' sends exactly the body this verifier always sent."""
    from taosmd.claims.verifier import _PROMPT, LocalEntailmentVerifier

    calls = []
    client = _recording_client({"response": "SUPPORTED"}, calls)
    v = LocalEntailmentVerifier(client=client, ollama_url="http://test:11434", model="m", backend="ollama")
    assert v.verify("claim", ["span"]) == ("supported", "m")
    url, body, headers = calls[0]
    assert url == "http://test:11434/api/generate"
    assert body == {"model": "m", "prompt": _PROMPT.format(spans="span", claim="claim"), "stream": False}
    assert headers.get("x-caller") == "kept"


def test_local_entailment_verifier_fail_closed_on_error():
    """A network error returns ('unverified', model) on both backends."""
    from taosmd.claims.verifier import LocalEntailmentVerifier

    for backend in ("openai", "ollama"):
        client = _recording_client({}, [], fail=True)
        v = LocalEntailmentVerifier(client=client, ollama_url="http://x", model="m", backend=backend)
        assert v.verify("claim", ["span"]) == ("unverified", "m")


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
