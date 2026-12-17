### Fixed

- `taosmd verify` and the claims verifier now honour the configured LLM endpoint backend, and a typed `--ollama-url` overrides the configured URL.

  PR #900 made the CLI's LLM callers read `llm_endpoint`, but `LocalEntailmentVerifier` (`taosmd/claims/verifier.py`) still always posted to Ollama's native `/api/generate`. It now sends its entailment prompt through the shared `llm_complete` helper with the configured backend: with `llm_endpoint.backend` set to `openai` (or `TAOSMD_LLM_BACKEND=openai`) it calls `/v1/chat/completions` on the configured URL, so claim verification works against an OpenAI-compatible gateway as well as Ollama. With the default `ollama` backend the request is the same as before. Verification stays fail-closed: any error or unparseable reply leaves the claim `unverified`, never `supported`.

  `taosmd verify` takes its endpoint from `TAOSMD_LLM_URL` and `TAOSMD_LLM_BACKEND`, then the `llm_endpoint` section of `config.json`, then `http://localhost:11434` with the `ollama` backend. Passing `--ollama-url URL` now overrides the URL for that run; before this fix the configured URL always won and the flag had no effect. The backend still comes from configuration, so to verify against a gateway for one run set both, for example `TAOSMD_LLM_BACKEND=openai taosmd verify --ollama-url http://gateway:8000`.

  A duplicate, unreachable `except Exception` block in `_synthesize_cluster` (`taosmd/reflect.py`) was also removed; that has no effect on behaviour.
