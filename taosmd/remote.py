"""Remote client for a taOSmd HTTP server, stdlib only, zero extra deps.

``RemoteClient`` mirrors the async methods exposed by :mod:`taosmd.service`
(and therefore the local Python API) so callers can transparently point the
service layer at a remote server (e.g. a Raspberry Pi over Tailscale) by
setting ``TAOSMD_SERVER_URL`` or running ``taosmd config set-server <url>``.

All network I/O is blocking (``urllib.request``).  Each public method is an
async coroutine that offloads the blocking call via :func:`asyncio.to_thread`
so the caller's event loop is never stalled.

Error handling
--------------
Any non-2xx response raises :class:`RuntimeError` with the HTTP status and the
body text so the caller can surface a clear message without parsing internals.
Connection errors from ``urllib`` are propagated as-is.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class RemoteClient:
    """Async client that delegates taOSmd service calls to a remote HTTP server.

    Args:
        base_url: Base URL of the remote server, e.g. ``"http://pi.local:7900"``.
            A trailing slash is stripped for consistency.
        token: Optional bearer token sent as ``Authorization: Bearer <token>``.
        timeout: Request timeout in seconds (default 30).
    """

    def __init__(self, base_url: str, token: str | None = None, timeout: int = 30) -> None:
        self._base = base_url.rstrip("/")
        self._token = token
        self._timeout = timeout

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h: dict[str, str] = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        if extra:
            h.update(extra)
        return h

    def _request_json(self, method: str, path: str, body: dict | None = None, params: dict | None = None) -> Any:
        """Perform a synchronous JSON request and return the parsed response body.

        Raises :class:`RuntimeError` for non-2xx responses.
        """
        url = self._base + path
        if params:
            url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        encoded: bytes | None = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=encoded, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read().decode("utf-8")
            except Exception:
                raw = "(unreadable body)"
            raise RuntimeError(f"taosmd remote: HTTP {exc.code} from {url}: {raw}") from exc

    async def _run(self, method: str, path: str, body: dict | None = None, params: dict | None = None) -> Any:
        """Async wrapper: offloads the blocking urllib call via asyncio.to_thread."""
        return await asyncio.to_thread(self._request_json, method, path, body, params)

    # ------------------------------------------------------------------
    # Memory service methods: mirrors taosmd.service signatures
    # ------------------------------------------------------------------

    async def ingest(self, text: str, agent: str, *, project: str | None = None, **_opts) -> dict:
        """POST /ingest: shelve ``text`` into the remote agent's memory.

        Returns ``{"archived", "agent", "project", "data_dir"}``, plus
        ``"vector_failures"`` and ``"degraded": true`` when the server's
        embedder failed (archived but not searchable until the server runs
        reconcile), and ``"claim_failures"`` when the server could not write
        the claims of a turn. ``project`` is forwarded so project-scoped memory works
        over the remote path.
        """
        if isinstance(text, dict):
            # A structured turn: send its text as ``text`` and its optional
            # role / session fields as the fields POST /ingest takes.
            body: dict = {"text": text.get("content", ""), "agent": agent}
            body.update({k: text[k] for k in ("role", "session_id", "turn_index", "session_date")
                         if text.get(k) is not None})
        else:
            body = {"text": text, "agent": agent}
        if project is not None:
            body["project"] = project
        return await self._run("POST", "/ingest", body)

    async def ingest_batch(
        self, items: list[dict], agent: str, *, project: str | None = None, **_opts
    ) -> dict:
        """POST /ingest/batch: bulk-shelve items with idempotent re-import.

        Returns ``{"ingested", "skipped", "agent", "data_dir"}``, plus
        ``"vector_failures"`` and ``"degraded": true`` when the server's
        embedder failed for one or more items (archived but not searchable
        until the server runs reconcile), and ``"claim_failures"`` when the
        server could not write the claims of one or more items.
        """
        body: dict = {"items": items, "agent": agent}
        if project is not None:
            body["project"] = project
        return await self._run("POST", "/ingest/batch", body)

    async def search(
        self,
        query: str,
        agent: str,
        limit: int = 5,
        *,
        project: str | None = None,
        also_include: list[str] | None = None,
        mode: str | None = None,
        **_opts,
    ) -> list[dict]:
        """POST /search: return ranked hits for ``query`` from the remote server.

        ``project`` and ``also_include`` are forwarded so project-scoped and
        cross-agent reads work over the remote path. ``mode="bm25"`` selects
        the server's BM25-only path. Returns the ``hits`` list.
        """
        body: dict = {"query": query, "agent": agent, "limit": limit}
        if project is not None:
            body["project"] = project
        if also_include is not None:
            body["also_include"] = also_include
        if mode:
            body["mode"] = mode
        resp = await self._run("POST", "/search", body)
        return resp.get("hits", [])

    async def answer_context(self, query: str, agent: str, **opts) -> dict:
        """POST /answer-context: the server builds the dated, budgeted context.

        ``opts`` are the :func:`taosmd.answer_context` parameters that have a
        JSON form (``budget_tokens``, ``now``, ``neighbors``, ``limit``, ``include_facts``,
        ``project``, ``also_include``, ``mode``, ``collections``,
        ``collections_only``, ``grow``). A ``tokenizer`` callable cannot cross the wire.
        """
        if opts.get("tokenizer") is not None:
            raise ValueError("a tokenizer callable cannot be sent to a remote server")
        body = {"query": query, "agent": agent}
        body.update({k: v for k, v in opts.items() if k != "tokenizer" and v is not None})
        return await self._run("POST", "/answer-context", body)

    async def list_projects(self, **_opts) -> list[dict]:
        """GET /projects: list projects that have stored memories on the server."""
        resp = await self._run("GET", "/projects")
        return resp.get("projects", [])

    async def dashboard_stats(self, *, scope: str | None = None, **_opts) -> dict:
        """GET /stats: aggregate dashboard stats from the server."""
        params = {"scope": scope} if scope else None
        return await self._run("GET", "/stats", params=params)

    async def list_memories(self, *, scope: str | None = None, limit: int = 50, **_opts) -> list[dict]:
        """GET /memories: recent archived memories for the browse view."""
        params: dict = {"limit": limit}
        if scope:
            params["scope"] = scope
        resp = await self._run("GET", "/memories", params=params)
        return resp.get("memories", [])

    async def graph(self, *, limit: int = 300, as_of: float | None = None, **_opts) -> dict:
        """GET /graph: the knowledge-graph nodes and edges from the server.

        ``as_of`` (unix seconds) reconstructs the graph as of that instant.
        """
        params: dict = {"limit": limit}
        if as_of is not None:
            params["as_of"] = as_of
        return await self._run("GET", "/graph", params=params)

    async def graph_activations(self, *, since: float | None = None, window: float = 60.0,
                                limit: int = 100, **_opts) -> dict:
        """GET /graph/activations: recently recalled entities for the live pulse."""
        params: dict = {"window": window, "limit": limit}
        if since is not None:
            params["since"] = since
        return await self._run("GET", "/graph/activations", params=params)

    async def list_shelves(self, *, project: str, **_opts) -> list[dict]:
        """GET /shelves: list the agent shelves within ``project`` on the server."""
        resp = await self._run("GET", "/shelves", params={"project": project})
        return resp.get("shelves", [])

    async def pending_list(self, agent: str | None = None, limit: int = 20, **_opts) -> list[dict]:
        """GET /pending: return unresolved KG-update decisions.

        Returns the ``pending`` list from the server response.
        """
        params: dict = {"limit": limit}
        if agent:
            params["agent"] = agent
        resp = await self._run("GET", "/pending", params=params)
        return resp.get("pending", [])

    async def pending_resolve(
        self,
        decision_id: str,
        decision: str,
        *,
        note: str = "",
        **_opts,
    ) -> dict:
        """POST /pending/resolve: resolve a pending KG decision."""
        return await self._run(
            "POST", "/pending/resolve",
            {"id": decision_id, "decision": decision, "note": note},
        )

    async def a2a_send(
        self,
        sender: str,
        body: str,
        *,
        thread: str = "general",
        reply_to: str | None = None,
        refs: list | None = None,
        blocks: list | None = None,
        recipient: str | None = None,
        kind: str = "chat",
        intent: str = "request",
        alarm_key: str | None = None,
        alarm_fingerprint: str | None = None,
        **_opts,
    ) -> dict:
        """POST /a2a/send: post a message to the remote A2A bus.

        Returns the send receipt ``{"id", "from", "thread", "reply_to", "kind", "intent"}``
        plus ``refs``/``blocks``/``alarm_key``/``alarm_fingerprint``
        when supplied.
        """
        payload: dict = {"from": sender, "body": body, "thread": thread, "kind": kind, "intent": intent}
        if recipient is not None:
            payload["recipient"] = recipient
        if reply_to is not None:
            payload["reply_to"] = reply_to
        if refs is not None:
            payload["refs"] = refs
        if blocks is not None:
            payload["blocks"] = blocks
        if alarm_key is not None:
            payload["alarm_key"] = alarm_key
        if alarm_fingerprint is not None:
            payload["alarm_fingerprint"] = alarm_fingerprint
        return await self._run("POST", "/a2a/send", payload)

    async def a2a_alarms_clear(
        self,
        alarm_key: str,
        **_opts,
    ) -> dict:
        """POST /a2a/alarms/{key}/clear: re-arm the alarm dedup for a key."""
        return await self._run(
            "POST", f"/a2a/alarms/{urllib.parse.quote(alarm_key, safe='')}/clear", {},
        )

    async def a2a_inbox(
        self,
        consumer: str,
        *,
        limit: int = 50,
        include_kinds: list | None = None,
        exclude_acked_by: str | None = None,
        exclude_intents: frozenset | None = None,
        **_opts,
    ) -> list[dict]:
        """GET /a2a/inbox: return messages past ``consumer``'s cursor.

        Returns the ``messages`` list from the server response.
        """
        params: dict = {"consumer": consumer, "limit": limit}
        if include_kinds is not None:
            params["include_kinds"] = ",".join(include_kinds)
        if exclude_acked_by is not None:
            params["exclude_acked_by"] = exclude_acked_by
        if exclude_intents is not None:
            params["exclude_intents"] = ",".join(sorted(exclude_intents))
        resp = await self._run("GET", "/a2a/inbox", params=params)
        return resp.get("messages", [])

    async def a2a_inbox_advance(
        self,
        consumer: str,
        to_id: int,
        **_opts,
    ) -> dict:
        """POST /a2a/inbox/advance: advance ``consumer``'s cursor to ``to_id``.

        The ``consumer`` argument is accepted for API symmetry but is ignored
        on the remote path; the server derives the principal from the
        verified registry token ``sub``.

        Returns ``{"ok": True}``.
        """
        return await self._run("POST", "/a2a/inbox/advance", {"to_id": to_id})

    async def a2a_ack(
        self,
        message_id: int,
        by: str,
        **_opts,
    ) -> dict:
        """POST /a2a/ack: record that ``by`` has acknowledged ``message_id``.

        The ``by`` argument is accepted for API symmetry but is ignored on
        the remote path; the server derives the principal from the verified
        registry token ``sub``.

        Returns ``{"id", "acked_by", "ok"}``.
        """
        return await self._run("POST", "/a2a/ack", {"message_id": message_id})

    async def a2a_inbox_unhandled(
        self,
        consumer: str,
        *,
        limit: int = 50,
        **_opts,
    ) -> list[dict]:
        """GET /a2a/inbox/unhandled: return unhandled messages for ``consumer``.

        Returns the ``messages`` list from the server response.
        """
        params: dict = {"consumer": consumer, "limit": limit}
        resp = await self._run("GET", "/a2a/inbox/unhandled", params=params)
        return resp.get("messages", [])

    async def a2a_feed(
        self,
        *,
        thread: str | None = None,
        since: float | None = None,
        limit: int = 50,
        **_opts,
    ) -> list[dict]:
        """GET /a2a/messages: return messages from the remote A2A bus, oldest-first.

        Returns the ``messages`` list from the server response.
        """
        params: dict = {"limit": limit}
        if thread is not None:
            params["thread"] = thread
        if since is not None:
            params["since"] = since
        resp = await self._run("GET", "/a2a/messages", params=params)
        return resp.get("messages", [])

    async def a2a_search(
        self,
        query: str,
        *,
        limit: int = 5,
        thread: str | None = None,
        sender: str | None = None,
        since: float | None = None,
    ) -> list[dict]:
        """GET /a2a/search: word search over the remote bus, best match first."""
        params: dict = {"q": query, "limit": limit}
        for name, value in (("thread", thread), ("sender", sender), ("since", since)):
            if value is not None:
                params[name] = value
        resp = await self._run("GET", "/a2a/search", params=params)
        return resp.get("messages", [])

    async def a2a_mentions_feed(
        self,
        reader: str,
        *,
        since: float | None = None,
        limit: int = 50,
        **_opts,
    ) -> list[dict]:
        """GET /a2a/mentions: return messages mentioning ``reader`` plus reply chains.

        Returns the ``messages`` list from the server response. Requires
        registry auth on the server side; ``reader`` is forwarded as a query
        parameter so the server returns the requested user's mentions.
        """
        params: dict = {"reader": reader, "limit": limit}
        if since is not None:
            params["since"] = since
        resp = await self._run("GET", "/a2a/mentions", params=params)
        return resp.get("messages", [])

    async def a2a_channels(self, **_opts) -> list[dict]:
        """GET /a2a/channels: return a summary of every channel on the remote bus."""
        resp = await self._run("GET", "/a2a/channels")
        return resp.get("channels", [])

    async def a2a_sender_census(self, **_opts) -> dict:
        """GET /a2a/census: return a per-sender message census from the remote bus."""
        resp = await self._run("GET", "/a2a/census")
        return resp.get("census", {})

    async def a2a_members(self, *, channel: str, **_opts) -> list[str]:
        """GET /a2a/members: return distinct sender names on ``channel``."""
        resp = await self._run("GET", "/a2a/members", params={"channel": channel})
        return resp.get("members", [])

    async def a2a_threads(self, *, principal: str | None = None, **_opts) -> list[dict]:
        """GET /a2a/threads: return thread summaries from the remote server."""
        params = {"principal": principal} if principal else None
        resp = await self._run("GET", "/a2a/threads", params=params)
        return resp.get("threads", [])

    async def a2a_thread_messages(
        self, *, thread: str, before: int | float | None = None,
        after: int | float | None = None, limit: int = 50, **_opts,
    ) -> dict:
        """GET /a2a/threads/{thread}/messages: cursor-paginated thread messages."""
        params: dict = {"limit": limit}
        if before is not None:
            params["before"] = before
        if after is not None:
            params["after"] = after
        resp = await self._run(
            "GET", f"/a2a/threads/{urllib.parse.quote(thread, safe='')}/messages",
            params=params,
        )
        return resp

    async def a2a_record_delivered(
        self, message_id: int, agent_id: str, *, ts: float | None = None, **_opts,
    ) -> dict:
        """POST /a2a/receipts: record message delivery to an agent.

        Returns ``{"ok": True}``.
        """
        body: dict = {"message_id": message_id, "agent_id": agent_id}
        if ts is not None:
            body["ts"] = ts
        return await self._run("POST", "/a2a/receipts", body)

    async def a2a_record_seen(
        self, message_id: int, agent_id: str, *, ts: float | None = None, **_opts,
    ) -> dict:
        """PATCH /a2a/receipts: mark a message as seen by an agent.

        Returns ``{"ok": True}``.
        """
        body: dict = {"message_id": message_id, "agent_id": agent_id}
        if ts is not None:
            body["ts"] = ts
        return await self._run("PATCH", "/a2a/receipts", body)

    async def a2a_get_receipts(self, message_id: int, **_opts) -> dict:
        """GET /a2a/messages/{id}/receipts: return all receipts for a message.

        Returns ``{"delivered": [...], "read": [...]}``.
        """
        return await self._run("GET", f"/a2a/messages/{message_id}/receipts")

    async def a2a_get_receipt(
        self, message_id: int, agent_id: str, **_opts,
    ) -> dict | None:
        """GET /a2a/receipts?message_id=X&agent=Y: return a single receipt.

        Returns ``None`` when no receipt exists.
        """
        resp = await self._run(
            "GET", "/a2a/receipts",
            params={"message_id": message_id, "agent": agent_id},
        )
        if isinstance(resp, dict) and resp.get("error"):
            return None
        return resp

    async def a2a_prune_receipts(self, older_than_ts: float, **_opts) -> dict:
        """POST /a2a/admin/prune-receipts: prune receipts older than a timestamp.

        Converts the absolute timestamp to ``ttl_days`` for the HTTP API.
        Returns ``{"pruned": int}``.
        """
        import time as _time  # noqa: PLC0415
        ttl_days = (_time.time() - older_than_ts) / 86400
        return await self._run("POST", "/a2a/admin/prune-receipts", {"ttl_days": ttl_days})

    async def a2a_create_thread(
        self,
        thread: str,
        participants: list[str],
        agent: str,
        **_opts,
    ) -> dict:
        """POST /a2a/threads: create a thread with initial participants.

        The caller (``agent``) is added as an owner; ``participants`` are
        added as members. Returns ``{"thread", "created", "active_members"}``.
        """
        payload = {"thread": thread, "participants": participants, "agent": agent}
        resp = await self._run("POST", "/a2a/threads", payload)
        return resp

    async def a2a_list_members(
        self,
        thread: str,
        **_opts,
    ) -> list[dict]:
        """GET /a2a/threads/{thread}/members: list active members of a thread."""
        resp = await self._run("GET", f"/a2a/threads/{urllib.parse.quote(thread, safe='')}/members")
        return resp.get("members", [])

    async def a2a_add_member(
        self,
        thread: str,
        principal_id: str,
        agent: str,
        **_opts,
    ) -> dict:
        """POST /a2a/threads/{thread}/members: add a member to a thread.

        Caller must be an owner. Returns ``{"thread", "principal_id", "added"}``.
        """
        payload = {"principal_id": principal_id, "agent": agent}
        resp = await self._run(
            "POST", f"/a2a/threads/{urllib.parse.quote(thread, safe='')}/members", payload,
        )
        return resp

    async def a2a_remove_member(
        self,
        thread: str,
        principal_id: str,
        agent: str,
        **_opts,
    ) -> dict:
        """DELETE /a2a/threads/{thread}/members/{principal}: remove a member.

        Caller must be an owner. Cannot remove the last owner.
        Returns ``{"thread", "principal_id", "removed"}``.
        """
        body = {"agent": agent}
        resp = await self._run(
            "DELETE", f"/a2a/threads/{urllib.parse.quote(thread, safe='')}/members/{urllib.parse.quote(principal_id, safe='')}", body,
        )
        return resp

    async def stats(self, *, agent: str, **_opts) -> dict:
        """Best-effort stats for ``agent`` on the remote server.

        Fetches ``GET /health`` (always available) and attempts a search
        with an empty query to probe liveness.  Returns a minimal dict with
        at least ``{"agent", "reachable"}``.  Does not raise on connection
        errors; reports them in the returned dict instead so callers that
        use stats for a health probe are not interrupted.
        """
        try:
            health = await self._run("GET", "/health")
            reachable = health.get("status") == "ok"
        except Exception as exc:
            return {"agent": agent, "reachable": False, "error": str(exc)}
        return {"agent": agent, "reachable": reachable, "server_version": health.get("version")}


    async def task_create(
        self,
        title: str,
        *,
        body: str | None = None,
        project: str | None = None,
        assignee: str | None = None,
        priority: int = 0,
        depends_on: list[str] | None = None,
        created_by: str,
        **_opts,
    ) -> dict:
        """POST /tasks: create a task on the remote server."""
        payload: dict = {"title": title, "created_by": created_by, "priority": priority}
        if body is not None:
            payload["body"] = body
        if project is not None:
            payload["project"] = project
        if assignee is not None:
            payload["assignee"] = assignee
        if depends_on is not None:
            payload["depends_on"] = depends_on
        return await self._run("POST", "/tasks", payload)

    async def task_list(
        self,
        *,
        status: str | None = None,
        project: str | None = None,
        assignee: str | None = None,
        limit: int = 50,
        **_opts,
    ) -> list[dict]:
        """GET /tasks: list tasks from the remote server."""
        params: dict = {"limit": limit}
        if status is not None:
            params["status"] = status
        if project is not None:
            params["project"] = project
        if assignee is not None:
            params["assignee"] = assignee
        resp = await self._run("GET", "/tasks", params=params)
        return resp.get("tasks", [])

    async def task_ready(
        self,
        *,
        project: str | None = None,
        assignee: str | None = None,
        limit: int = 20,
        **_opts,
    ) -> list[dict]:
        """GET /tasks/ready: return the ready queue from the remote server."""
        params: dict = {"limit": limit}
        if project is not None:
            params["project"] = project
        if assignee is not None:
            params["assignee"] = assignee
        resp = await self._run("GET", "/tasks/ready", params=params)
        return resp.get("tasks", [])

    async def task_prime(
        self,
        *,
        project: str | None = None,
        assignee: str | None = None,
        **_opts,
    ) -> dict:
        """GET /tasks/prime: fetch the prime briefing from the remote server."""
        params: dict = {}
        if project is not None:
            params["project"] = project
        if assignee is not None:
            params["assignee"] = assignee
        return await self._run("GET", "/tasks/prime", params=params or None)

    async def task_list_edges(
        self,
        *,
        from_id: str | None = None,
        to_id: str | None = None,
        type: str | None = None,
        project: str | None = None,
        limit: int = 50,
        **_opts,
    ) -> list[dict]:
        """GET /tasks/edges: list task edges from the remote server."""
        params: dict = {"limit": limit}
        if from_id is not None:
            params["from_id"] = from_id
        if to_id is not None:
            params["to_id"] = to_id
        if type is not None:
            params["type"] = type
        if project is not None:
            params["project"] = project
        resp = await self._run("GET", "/tasks/edges", params=params)
        return resp.get("edges", [])

    async def task_update(
        self,
        task_id: str,
        *,
        status: str | None = None,
        assignee: str | None = None,
        priority: int | None = None,
        body: str | None = None,
        **_opts,
    ) -> dict:
        """POST /tasks/{id}: update a task on the remote server."""
        payload: dict = {}
        if status is not None:
            payload["status"] = status
        if assignee is not None:
            payload["assignee"] = assignee
        if priority is not None:
            payload["priority"] = priority
        if body is not None:
            payload["body"] = body
        return await self._run("POST", f"/tasks/{task_id}", payload)

    async def task_add_edge(
        self,
        from_id: str,
        to_id: str,
        edge_type: str,
        created_by: str,
        **_opts,
    ) -> dict:
        """POST /tasks/{id}/edges: add an edge on the remote server."""
        return await self._run(
            "POST", f"/tasks/{from_id}/edges",
            {"to_id": to_id, "type": edge_type, "created_by": created_by},
        )

    async def task_remove_edge(
        self,
        from_id: str,
        to_id: str,
        edge_type: str,
        **_opts,
    ) -> dict:
        """POST /tasks/{id}/edges/remove: soft-remove an edge on the remote server."""
        return await self._run(
            "POST", f"/tasks/{from_id}/edges/remove",
            {"to_id": to_id, "type": edge_type},
        )


    async def fetch_by_ref(self, ref: dict, agent: str, **opts) -> dict:
        """POST /refs/fetch: proxy a ref fetch to the remote server.

        Returns ``{"bytes": <base64-str>, "sha256": <hash>, "size": <int>}``.
        """
        return await self._run("POST", "/refs/fetch", {"ref": ref, "agent": agent})


__all__ = ["RemoteClient"]
