"""Claim verifiers. A verifier is shown ONLY the cited spans and judges whether
the claim is supported. Cross-family from the extractor (the F-009 method).
Fail-closed: anything unparseable maps to 'unverified', never 'supported'.
"""
from __future__ import annotations

import re
from typing import Protocol

from ..llm_complete import llm_complete  # noqa: PLC0415 - used in sync verify()

VERDICTS = ("supported", "partial", "unsupported", "contradicted")

_PROMPT = (
    "You are checking whether a CLAIM is supported by the SOURCE text. "
    "Use only the SOURCE. Answer with exactly one word: SUPPORTED, PARTIAL, "
    "UNSUPPORTED, or CONTRADICTED.\n\nSOURCE:\n{spans}\n\nCLAIM: {claim}\n\nVerdict:"
)


def parse_verdict(text: str) -> str:
    """Map a judge reply to a status; unparseable -> 'unverified' (fail-closed)."""
    t = text.upper()
    for v in ("CONTRADICTED", "UNSUPPORTED", "PARTIAL", "SUPPORTED"):
        if re.search(rf"\b{v}\b", t):
            return v.lower()
    return "unverified"


class Verifier(Protocol):
    def verify(self, claim_text: str, span_texts: list[str]) -> tuple[str, str]:
        """Return (status, model_id). status in VERDICTS or 'unverified'."""
        ...


class FakeVerifier:
    """Scripted verifier for offline tests."""

    def __init__(self, scripted: dict[str, str], default: str = "unverified"):
        self._scripted = dict(scripted)
        self._default = default

    def verify(self, claim_text: str, span_texts: list[str]) -> tuple[str, str]:
        return (self._scripted.get(claim_text, self._default), "fake")


class LocalEntailmentVerifier:
    """Cross-family local-LLM entailment over an Ollama-compatible endpoint.

    Constructed with an httpx client, base url, and model tag. verify() is sync
    over a blocking call for simplicity inside the (already async, batched)
    verify-pass; a model or network error returns ('unverified', model) so the
    claim is never promoted on failure.
    """

    def __init__(self, client, ollama_url: str, model: str, timeout: float = 60.0, backend: str = "ollama"):
        self._client = client
        self._url = ollama_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._backend = backend

    def verify(self, claim_text: str, span_texts: list[str]) -> tuple[str, str]:
        prompt = _PROMPT.format(spans="\n".join(span_texts), claim=claim_text)
        try:
            import asyncio
            import httpx

            async def _call_llm():
                async with httpx.AsyncClient(timeout=self._timeout) as async_client:
                    return await llm_complete(
                        async_client,
                        self._url,
                        self._model,
                        prompt,
                        api=self._backend,
                    )

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                # We're in an async context; run in a new thread with its own loop
                import concurrent.futures

                def run_in_new_loop():
                    new_loop = asyncio.new_event_loop()
                    try:
                        return new_loop.run_until_complete(_call_llm())
                    finally:
                        new_loop.close()

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(run_in_new_loop)
                    response = future.result(timeout=self._timeout)
            else:
                response = asyncio.run(_call_llm())

            return parse_verdict(response), self._model
        except Exception:  # noqa: BLE001 - fail closed
            return "unverified", self._model
