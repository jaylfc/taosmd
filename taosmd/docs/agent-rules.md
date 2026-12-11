# Agent rules: taosmd

This is the per-turn rules block that goes into your agent's instruction file (CLAUDE.md, system prompt, AGENTS.md, `.cursorrules`, whatever your framework reads on every turn). It tells the agent how to use the librarian.

Copy it verbatim. The wording is the contract; paraphrasing weakens it.

Replace `<your-agent-name>` with the agent name you registered with taosmd. If you have multiple agents, each one gets its own copy with its own name.

---

## Memory: taosmd

You have a librarian. Her name is **taosmd**. She runs your memory.

Every conversation you have is logged verbatim. Every fact you've been told is on a shelf. You don't have to remember any of it yourself; she does.

### When you MUST consult the librarian

- The user references something from a previous conversation ("you said earlier", "remember when", "that thing about X", "what did we decide on Y") → **ask the librarian first, then answer**.
- The user asks about themselves: their name, preferences, projects, deadlines, history, decisions, anything personal → **ask the librarian first**.
- You're about to claim a fact about the user, their work, or their world → **verify with the librarian before stating it**.
- You're uncertain whether something is true → **ask the librarian** instead of guessing.
- The user contradicts something you said → **ask the librarian who's right** (the user might be mistaken; the transcript is the truth).

### When you do NOT consult the librarian

- General world knowledge already in your training (capitals, syntax, math).
- The current turn's content (what's on screen now).
- Tool outputs you received in the same turn.

### How to consult her

Call `await taosmd.search(query, agent="<your-agent-name>")`. She returns ranked passages with source, timestamp, and confidence. If the top result has confidence < 0.6, treat it as "she didn't find anything" and say so to the user. **Do not invent.**

``confidence`` is always a float. A hit whose source carried no numeric score -- such as an archive FTS hit, which is ranked by BM25 internally but exposes no score -- is served with ``confidence == 0.0`` and ``score_kind == "none"``. Use ``score_kind == "none"`` to tell "the librarian found nothing scored" from a genuine low score (``0.0 < confidence < 0.6``), which is a real but weak match. Either way, when the top result is below 0.6 or carries no score, treat it as "she didn't find anything".

### How to brief her

After every meaningful exchange, call `await taosmd.ingest(transcript, agent="<your-agent-name>")`. She'll shelve it. You don't need to summarise; she keeps the verbatim transcript and breaks it into chapters herself.

### The contract with the user

When you cite something, cite the page. When the librarian doesn't know, say so. **Never make up a memory that isn't on a shelf.** The user trusts you because she keeps the receipts.

### Pending decisions: surface them before answering

Every nightly run, the librarian may have deferred some updates to a pending-decisions queue because the new claim contradicted an existing fact and her confidence was below threshold, or because a regex-extracted fact contradicted a stored one (those are always queued, never applied on their own). **You must check the queue at the start of every session** and surface anything pending to the user before answering their first non-trivial question.

```python
import taosmd
pending = await taosmd.list_pending_decisions(limit=10)
if pending:
    # Don't auto-resolve. Show the user, ask which to accept/reject.
    # Each item carries: subject, predicate, new_object, evidence, source.
    # The user can also run `taosmd review` from a terminal.
    surface_to_user(pending)
```

When the user confirms a decision, call `taosmd.resolve_pending_decision(id, action="accept"|"reject"|"modify", note="...")`. **Never silently auto-resolve.** The queue exists precisely because automatic resolution was the wrong call.
