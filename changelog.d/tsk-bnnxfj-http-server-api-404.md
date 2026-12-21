### Fixed
- `GET` to an unknown path under an HTTP API root (for example `/a2a/does-not-exist`, `/search/does-not-exist`, `/tasks/does-not-exist`) now returns HTTP 404 with JSON body `{"error": "unknown route: GET <path>"}` and `Content-Type: application/json` instead of the dashboard SPA index.html (200 `text/html`).
- `generator-profile` added to `_API_ROOTS` in `taosmd/http_server.py` so unknown paths under `/generator-profile/` (e.g. `/generator-profile/does-not-exist`) return JSON 404 instead of the SPA index.html.
- Drift guard test added: `test_drift_guard_api_roots_subset` asserts that every first-path-segment from the dispatcher is a subset of `_API_ROOTS`, preventing future route drift.
- Why: the SPA fallback ran for every unknown GET when the dashboard was served, API roots included, so taOS chat (`/api/chat/v2/unread`) received HTML it could not parse and fell into a 502 "bus unavailable" instead of its local fallback, which only triggers on a 404.
- Behaviour: unknown paths under an API root return the JSON 404, unknown non-API paths (such as `/` and `/some/dashboard/view`) still return the SPA index.html with 200, and existing static assets and existing routes are unchanged.
- Example request: `GET /a2a/does-not-exist` -> `404 {"error": "unknown route: GET /a2a/does-not-exist"}`, `Content-Type: application/json`.
- Upgrade: no config or client change required; clients that rely on a 404 under an API root now receive one.
- Rollback: revert the final GET branch and the `_API_ROOTS` set in `taosmd/http_server.py`.
- Limitations: a newly added top-level API route must also be added to the `_API_ROOTS` frozenset, or its unknown subpaths will incorrectly serve the SPA.
