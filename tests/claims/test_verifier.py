import ast
import pytest

from taosmd.claims.verifier import FakeVerifier, parse_verdict, VERDICTS


def _except_signature(exc) -> object:
    """Signature of one except handler's caught expression.

    Tuple handlers are normalised with sorted names so
    ``except (ValueError, TypeError)`` and ``except (TypeError, ValueError)``
    produce the same signature and count as duplicates within one Try.
    """
    if exc is None:
        return "<bare except>"
    if isinstance(exc, ast.Name):
        return exc.id
    if isinstance(exc, ast.Tuple):
        return tuple(
            sorted(
                elt.id if isinstance(elt, ast.Name) else ast.dump(elt)
                for elt in exc.elts
            )
        )
    return ast.dump(exc)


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
    """reflect.py must not have two except handlers catching the same type.

    Walks every Try node in taosmd/reflect.py and asserts that within a single
    try statement no two handlers catch the same exception type (e.g. two
    ``except Exception`` blocks, which would shadow the first).
    """
    from pathlib import Path

    reflect_path = Path(__file__).parent.parent.parent / "taosmd" / "reflect.py"
    tree = ast.parse(reflect_path.read_text())

    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        seen = []
        for handler in node.handlers:
            sig = _except_signature(handler.type)
            assert sig not in seen, (
                f"reflect.py try at line {node.lineno} catches {sig!r} more than once"
            )
            seen.append(sig)


def test_duplicate_except_tuple_order_normalised():
    """except (ValueError, TypeError) and except (TypeError, ValueError) in one
    Try count as duplicates once tuple handler names are normalised (sorted).
    Tested on a tiny inline source string rather than reflect.py itself."""
    source = (
        "try:\n"
        "    pass\n"
        "except (ValueError, TypeError):\n"
        "    pass\n"
        "except (TypeError, ValueError):\n"
        "    pass\n"
    )
    tree = ast.parse(source)
    try_node = next(node for node in ast.walk(tree) if isinstance(node, ast.Try))

    seen = []
    with pytest.raises(AssertionError, match="more than once"):
        for handler in try_node.handlers:
            sig = _except_signature(handler.type)
            assert sig not in seen, f"try catches {sig!r} more than once"
            seen.append(sig)
