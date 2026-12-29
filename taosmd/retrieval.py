"""Source adapters and result normalisation for taOSmd retrieval pipeline.

Normalises results from vector memory, knowledge graph, session catalog,
archive, and crystals into a common format for ranking and fusion.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

ARCHIVE_TEXT_MAX_CHARS = 2000

from taosmd.agents import is_task_enabled  # noqa: E402

# ---------------------------------------------------------------------------
# Normalised result schema (for reference):
# {
#     "text": str,           # searchable content
#     "source": str,         # "vector" / "kg" / "catalog" / "archive" / "crystals"
#     "source_id": str,      # original ID from that source
#     "rank": int,           # rank within that source (0-based)
#     "source_score": float, # original score (cosine sim, FTS rank, etc)
#     "metadata": dict,      # source-specific data (full original result)
# }
# ---------------------------------------------------------------------------


def _adapt_vector(results: list[dict]) -> list[dict]:
    """Adapt vector search results to the normalised format.

    Input fields: id, text, similarity, metadata, created_at.
    """
    adapted = []
    for rank, r in enumerate(results):
        adapted.append(
            {
                "text": r["text"],
                "source": "vector",
                "source_id": str(r["id"]),
                "rank": rank,
                "source_score": float(r["similarity"]),
                "metadata": r,
            }
        )
    return adapted


def _weigh_vector(hits: list[dict], source: object) -> list[dict]:
    """Drop vector hits below the model's minimum similarity, weigh the others.

    ``strength`` goes from 0 at the minimum to 1 at the similarity real evidence
    typically has; :func:`_rrf_merge` uses it for hits nothing else confirms.
    A model without a known scale changes nothing.

    ``source_score`` is the store's ``similarity``, the plain cosine for every
    fusion (merged scores travel as ``rrf_score``), plus a word bonus with
    "boost". Only a store that cannot use its vectors answers with a word score
    there; it marks those hits with ``bm25_score`` and they are left as they are.
    """
    scale = getattr(source, "similarity_scale", None)
    scale = scale() if callable(scale) else None
    if not isinstance(scale, tuple) or any("bm25_score" in h["metadata"] for h in hits):
        return hits
    low, typical = scale
    kept = [h for h in hits if h["source_score"] >= low]
    for rank, hit in enumerate(kept):
        hit["rank"] = rank
        hit["strength"] = min(1.0, (hit["source_score"] - low) / (typical - low)) if typical > low else 1.0
    return kept


def _adapt_kg(results: list[dict]) -> list[dict]:
    """Adapt knowledge graph query results to the normalised format.

    Input fields: subject_id, predicate, object_id, object_name / subject_name,
    direction, confidence.

    Text format: "{subject} {predicate} {object}".
    For outgoing edges the subject is subject_name; for incoming the object is
    the anchor and subject is the far node.
    """
    adapted = []
    for rank, r in enumerate(results):
        direction = r.get("direction")
        if direction == "outgoing":
            # Anchor is the subject; predicate points toward the object.
            # query_entity() for outgoing joins on object_id -> object_name.
            subject = r.get("subject_name", r.get("subject_id", ""))
            obj = r.get("object_name", r.get("object_id", ""))
            entity = r.get("subject_id", "")
        elif direction == "incoming":
            # Anchor is the object side of the triple; the far node is the
            # subject.  query_entity() for incoming joins on subject_id ->
            # subject_name, so object_name is absent; use object_id (the
            # normalised anchor key) as a readable fallback.
            subject = r.get("subject_name", r.get("subject_id", ""))
            obj = r.get("object_name") or r.get("object_id", "")
            entity = r.get("object_id", "")
        else:
            # Unknown or absent direction: never guess which side is the
            # anchor. entity is None; never the direction string, never guessed.
            subject = r.get("subject_name", r.get("subject_id", ""))
            obj = r.get("object_name") or r.get("object_id", "")
            entity = None

        predicate = r.get("predicate", "")
        text = f"{subject} {predicate} {obj}"
        row_id = r.get("id")
        if row_id is not None:
            source_id = str(row_id)
        else:
            source_id = f"{r.get('subject_id', '')}|{predicate}|{r.get('object_id', '')}"

        confidence = r.get("confidence")
        adapted.append(
            {
                "text": text,
                "source": "kg",
                "source_id": source_id,
                "rank": rank,
                "source_score": float(confidence) if confidence is not None else None,
                "metadata": {**r, "entity": entity},
            }
        )
    return adapted


def _adapt_catalog(results: list[dict]) -> list[dict]:
    """Adapt session catalog search results to the normalised format.

    Input fields: id, topic, description, date, start_str, end_str, category.

    Text format: "[{date} {start_str}-{end_str}] {topic}: {description}".
    """
    adapted = []
    for rank, r in enumerate(results):
        date = r.get("date", "")
        start_str = r.get("start_str", "")
        end_str = r.get("end_str", "")
        topic = r.get("topic", "")
        description = r.get("description", "")
        text = f"[{date} {start_str}-{end_str}] {topic}: {description}"

        score = r.get("score")
        adapted.append(
            {
                "text": text,
                "source": "catalog",
                "source_id": str(r["id"]),
                "rank": rank,
                "source_score": float(score) if score is not None else None,
                "metadata": r,
            }
        )
    return adapted


def _message_body(raw) -> str:
    """The body in an agent message's data, "" when there is none."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (json.JSONDecodeError, RecursionError):
            return ""
    body = raw.get("body") if isinstance(raw, dict) else None
    return body if isinstance(body, str) else ""


def _adapt_archive(results: list[dict]) -> list[dict]:
    """Adapt archive FTS results to the normalised format.

    Input fields: id, summary, data_json, event_type, timestamp.

    Precedence for text: data_json content > data_json text > the body of an agent
    message (event_type "a2a") > summary > empty string.
    data_json may be a str or an already-parsed dict. A None summary never raises.
    Text is truncated to ARCHIVE_TEXT_MAX_CHARS.
    Score-less archive rows keep source_score None (confidence stays null).
    """
    adapted = []
    for rank, r in enumerate(results):
        text = ""
        raw = r.get("data_json", "")
        if raw is not None:
            if isinstance(raw, dict):
                # data_json is an already-parsed dict
                content = raw.get("content")
                if isinstance(content, str) and content:
                    text = content
                else:
                    text_val = raw.get("text")
                    if isinstance(text_val, str) and text_val:
                        text = text_val
                    # If neither content nor text is a non-empty str, fall
                    # through to summary below (data_json not usable for text).
            elif isinstance(raw, str):
                # data_json is a string; try parsing as JSON first.
                try:
                    data = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    data = None
                if data is not None and isinstance(data, dict):
                    content = data.get("content")
                    if isinstance(content, str) and content:
                        text = content
                    else:
                        text_val = data.get("text")
                        if isinstance(text_val, str) and text_val:
                            text = text_val
                    # If data is a dict without useable content, fall through
                    # to summary below.
                elif data is not None:
                    # Parsed as non-dict JSON (e.g. a number or literal); use
                    # the parsed value's string form.
                    text = str(data)
                else:
                    # Not valid JSON; use the raw string as content.
                    text = raw
            else:
                text = str(raw)
        if not text and r.get("event_type") == "a2a":
            text = _message_body(raw)
        # Fall back to summary only if data_json produced no text
        if not text:
            summary = r.get("summary")
            if summary:
                text = summary

        if not isinstance(text, str):
            text = "" if text is None else str(text)

        if len(text) > ARCHIVE_TEXT_MAX_CHARS:
            text = text[:ARCHIVE_TEXT_MAX_CHARS]

        score = r.get("score")
        adapted.append(
            {
                "text": text,
                "source": "archive",
                "source_id": str(r["id"]),
                "rank": rank,
                "source_score": float(score) if score is not None else None,
                "metadata": r,
            }
        )
    return adapted


def _adapt_crystals(results: list[dict]) -> list[dict]:
    """Adapt crystal search results to the normalised format.

    Input fields: id, narrative, session_id, outcomes, lessons.

    Text is the narrative.
    """
    adapted = []
    for rank, r in enumerate(results):
        text = r.get("narrative", "")

        adapted.append(
            {
                "text": text,
                "source": "crystals",
                "source_id": str(r["id"]),
                "rank": rank,
                "source_score": float(r["score"]) if r.get("score") is not None else None,
                "metadata": r,
            }
        )
    return adapted


def _rrf_merge(
    ranked_lists: list[list[dict]],
    intent_primary: str | None = None,
    k: int = 60,
    intent_boost: float = 1.5,
) -> list[dict]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion.

    A place in a list says nothing about how good the hit is: the only vector
    an agent has is always first. So when archive word matches are present, a
    vector hit whose own archive row is not among them gets no intent boost, and
    of equal scores a hit found both ways comes first, a vector hit alone last.
    Such a lone hit also counts only as much as its similarity says
    (``strength``, see :func:`_weigh_vector`).

    Each input list contains normalised result dicts with "text", "source",
    "source_id", "rank", "source_score", and "metadata" fields.

    Args:
        ranked_lists: List of ranked result lists to merge.
        intent_primary: Source name to boost (e.g. "vector"). If set, results
            from that source have their RRF score multiplied by intent_boost.
        k: RRF constant (default 60).
        intent_boost: Multiplier applied to the primary source's scores.

    Returns:
        Single merged list sorted by rrf_score descending, with an added
        "rrf_score" field on each result dict.
    """
    rrf_scores: dict[str, float] = {}
    result_by_key: dict[str, dict] = {}
    # Ids of the archive rows found by the word search.
    word_hits = {
        str(r["source_id"])
        for ranked_list in ranked_lists for r in ranked_list if r["source"] == "archive"
    }

    for ranked_list in ranked_lists:
        for result in ranked_list:
            key = f"{result['source']}:{result['source_id']}"
            score = 1.0 / (k + result["rank"])
            if word_hits and result["source"] == "vector" and (
                str(_user_metadata(result).get("archive_span_id")) not in word_hits
            ):
                score *= result.get("strength", 1.0)
            if intent_primary is not None and result["source"] == intent_primary:
                lone = (
                    bool(word_hits)
                    and result["source"] == "vector"
                    and str(_user_metadata(result).get("archive_span_id")) not in word_hits
                )
                if not lone:
                    score *= intent_boost
            rrf_scores[key] = rrf_scores.get(key, 0.0) + score
            if key not in result_by_key:
                result_by_key[key] = result

    merged = []
    for key, score in rrf_scores.items():
        entry = dict(result_by_key[key])
        entry["rrf_score"] = score
        merged.append(entry)

    # Equal scores are common (first of one list against first of another).
    # Similarity and the share of matched words are different measures, so they
    # are never compared: a hit found both ways goes first, a vector hit alone last.
    if word_hits:
        def evidence(x: dict) -> int:
            if x["source"] != "vector":
                return 1
            return 2 if str(_user_metadata(x).get("archive_span_id")) in word_hits else 0

        merged.sort(key=lambda x: (x["rrf_score"], evidence(x)), reverse=True)
    else:
        merged.sort(key=lambda x: x["rrf_score"], reverse=True)
    logger.debug("_rrf_merge: %d results from %d lists", len(merged), len(ranked_lists))
    return merged


def _deduplicate(results: list[dict], threshold: float = 0.8) -> list[dict]:
    """Remove archive hits that duplicate a vector hit's archive span.

    Drops an archive hit only when a VECTOR hit's ``metadata.archive_span_id``
    equals the archive hit's ``source_id``, compared as strings (so ``123 == '123'``).
    A KG hit citing the same span does NOT drop it.

    The previous Jaccard‑similarity near‑duplicate removal has been replaced
    with this source‑specific span-based dedup.

    Args:
        results: List of normalised result dicts.
        threshold: Reserved for API compatibility; not used in the new
            span‑based dedup.

    Returns:
        Filtered list with archive hits that match a vector span removed.
    """
    # Collect archive_span_ids from vector hits only.
    # KG hits also carry an archive_span_id for provenance, but the full
    # archive row is still the primary evidence and must not be dropped just
    # because KG facts cite it.
    archive_span_ids: set[str] = set()
    for hit in results:
        if hit.get("source") == "vector":
            um = _user_metadata(hit)
            span_id = um.get("archive_span_id")
            if isinstance(span_id, (str, int)):
                archive_span_ids.add(str(span_id))

    # Drop archive hits that match a vector hit's archive_span_id
    if archive_span_ids:
        results = [
            r for r in results
            if not (r.get("source") == "archive" and str(r.get("source_id")) in archive_span_ids)
        ]

    return results


# ---------------------------------------------------------------------------
# Source query helpers
# ---------------------------------------------------------------------------


def _takes_kw(fn, name: str) -> bool:
    """True when ``fn`` accepts the keyword ``name`` (a caller's own store may not)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is p.VAR_KEYWORD
        or (p.name == name and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
        for p in params.values()
    )


class _VisibleArchive:
    """The archive as recall may show it: without the turns hidden in vector memory.

    Hiding a memory marks its vector row only; the archive keeps every word.
    """

    def __init__(self, archive, hidden: set[int]):
        self._archive, self._hidden = archive, hidden

    def __getattr__(self, name):
        return getattr(self._archive, name)

    async def search_fts(self, query, limit=20, *, agents=None, project=None):
        search = self._archive.search_fts
        given = {"agents": agents or None, "project": project, "without_ids": self._hidden}
        kw = {k: v for k, v in given.items() if v is not None and _takes_kw(search, k)}
        rows = await search(query, limit=limit, **kw)
        return [row for row in rows if row.get("id") not in self._hidden]


def _visible_sources(sources: dict) -> dict:
    """``sources`` with hidden and expired memories, and older versions of an
    entry, left out of the archive too."""
    archive, vmem = sources.get("archive"), sources.get("vector")
    hidden: set[int] = set()
    if archive is not None and callable(getattr(type(vmem), "hidden_archive_ids", None)):
        hidden |= vmem.hidden_archive_ids()
    if callable(getattr(type(archive), "outdated_entries", None)):
        hidden |= archive.outdated_entries().keys()
    return {**sources, "archive": _VisibleArchive(archive, hidden)} if hidden else sources


async def _query_source(
    name: str,
    source: object,
    query: str,
    limit: int,
    project: str | None = None,
    search_agents: list[str] | None = None,
    fusion: str = "boost",
    candidate_limit: int | None = None,
) -> list[dict]:
    """Query a single source and return adapted results.

    Returns an empty list if the query raises an exception.
    """
    try:
        if name == "vector":
            raw = await source.search(
                query,
                limit=candidate_limit or limit,
                hybrid=True,
                fusion=fusion,
                project=project,
                search_agents=search_agents,
            )
            return _weigh_vector(_adapt_vector(raw), source)
        elif name == "kg":
            words = [w for w in query.split() if len(w) > 2]
            kg_results: list[dict] = []
            for word in words:
                try:
                    rows = await source.query_entity(word)
                    kg_results.extend(rows)
                    if len(kg_results) >= limit:
                        break
                except Exception:
                    pass
            return _adapt_kg(kg_results[:limit])
        elif name == "catalog":
            raw = await source.search_topic(query, limit=limit)
            return _adapt_catalog(raw)
        elif name == "archive":
            scope = {}
            if search_agents and _takes_kw(source.search_fts, "agents"):
                scope["agents"] = search_agents
            if project is not None and _takes_kw(source.search_fts, "project"):
                scope["project"] = project
            raw = await source.search_fts(query, limit=limit, **scope)
            return _adapt_archive(raw)
        elif name == "crystals":
            raw = await source.search(query, limit=limit)
            return _adapt_crystals(raw)
        else:
            logger.warning("_query_source: unknown source name %r", name)
            return []
    except Exception as exc:
        logger.warning("_query_source: error querying %r: %s", name, exc)
        return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plan_retrieval(
    query: str,
    agent_name: str = "",
    llm_route_fn=None,
    data_dir: Path | str | None = None,
) -> dict:
    """Choose which holdings to search and in what order.

    Hot path: regex intent_classifier decides in microseconds. LLM routing
    fires only when the classifier returns EXPLORATORY, multiple intents tie,
    or ``llm_route_fn`` is provided and the ``query_expansion`` task is enabled.

    Returns a strategy dict compatible with retrieve():
    ``{primary: str, secondary: str | None, extra_holdings: list[str]}``
    """
    from taosmd.intent_classifier import classify_intent, get_search_strategy  # noqa
    from taosmd.intent_classifier import EXPLORATORY  # noqa

    strategy = get_search_strategy(query)
    intent = classify_intent(query)

    use_llm = (
        intent == EXPLORATORY
        or llm_route_fn is not None
    ) and is_task_enabled(agent_name, "query_expansion", data_dir=data_dir)

    if use_llm and llm_route_fn is not None:
        try:
            llm_strategy = llm_route_fn(query, agent_name)
            if llm_strategy:
                logger.debug(
                    "plan_retrieval: LLM routing overrides regex for %r", query[:60]
                )
                return llm_strategy
        except Exception as exc:
            logger.warning("plan_retrieval: LLM route failed (%s), using regex", exc)

    return strategy


async def _apply_verification(
    query: str,
    results: list[dict],
    agent_name: str,
    top_k: int = 3,
) -> list[dict]:
    """Adjust top-K result confidences using the verification prompt.

    Fires inside retrieve() after cross-encoder rerank when the agent's
    'verification' task is enabled. Supports/contradicts verdicts shift the
    rrf_score. Results are re-sorted after adjustment.

    Hall-of-records quote for each candidate is taken from metadata.summary
    or metadata.data_json when available.
    """
    if not results:
        return results

    try:
        from taosmd.prompts import verification_prompt  # noqa
    except ImportError:
        return results

    adjusted = list(results)
    for i, hit in enumerate(adjusted[:top_k]):
        hall_quote = (
            hit.get("metadata", {}).get("summary", "")
            or str(hit.get("metadata", {}).get("data_json", ""))[:400]
        )
        if not hall_quote:
            continue
        # Build prompt; actual LLM call is caller's responsibility;
        # we attach the prompt so callers with an llm client can call it.
        hit["_verification_prompt"] = verification_prompt(
            query,
            hit.get("text", ""),
            hall_quote,
            agent_name=agent_name,
        )
        # Optimistic path: callers that pass a verdict back can call
        # apply_verification_verdicts() to adjust scores.

    logger.debug(
        "_apply_verification: tagged %d/%d results with verification prompts",
        min(top_k, len(results)), len(results)
    )
    return adjusted


def apply_verification_verdicts(
    results: list[dict],
    verdicts: list[dict],
) -> list[dict]:
    """Apply pre-computed verification verdicts to result scores.

    Call this after running verification_prompt LLM calls outside retrieval.
    verdicts is a list of {verdict: 'supports|contradicts|silent', index: int}.
    Returns results re-sorted by adjusted rrf_score.
    """
    adjusted = list(results)
    for v in verdicts:
        idx = v.get("index", -1)
        if not (0 <= idx < len(adjusted)):
            continue
        verdict = v.get("verdict", "silent")
        score = adjusted[idx].get("rrf_score", 0.0)
        if verdict == "supports":
            adjusted[idx]["rrf_score"] = score + 0.1
            adjusted[idx]["verification"] = "supports"
        elif verdict == "contradicts":
            adjusted[idx]["rrf_score"] = score - 0.4
            adjusted[idx]["conflict"] = True
            adjusted[idx]["verification"] = "contradicts"
    adjusted.sort(key=lambda x: x.get("rrf_score", 0.0), reverse=True)
    return adjusted


def _user_metadata(hit: dict) -> dict:
    """Return the user-supplied metadata for a hit.

    Normalised hits wrap the underlying source row under "metadata", and the
    vector source row in turn carries its user-supplied metadata under a
    nested "metadata" key. This helper unwraps that case so callers see the
    user dict directly. Falls back to the top-level metadata when there is no
    nesting (non-vector sources).
    """
    meta = hit.get("metadata", {}) or {}
    inner = meta.get("metadata") if isinstance(meta, dict) else None
    return inner if isinstance(inner, dict) else meta


async def _apply_llm_rerank(
    query: str,
    results: list[dict],
    llm_reranker: dict,
    top_k: int,
    data_dir: str | Path | None = None,
) -> list[dict]:
    """Apply the LLM listwise reranker if configured.

    ``llm_reranker`` must be a dict with at least ``client``,
    ``ollama_url``, and ``model`` keys (see :func:`retrieve` docstring).
    On any failure the input list is returned truncated to ``top_k``.
    """
    if not llm_reranker or not results:
        return results
    try:
        from taosmd.llm_rerank import llm_listwise_rerank  # noqa: PLC0415
    except ImportError:
        return results

    client = llm_reranker.get("client")
    ollama_url = llm_reranker.get("ollama_url", "")
    model = llm_reranker.get("model", "")
    if not client or not ollama_url or not model:
        logger.debug("_apply_llm_rerank: missing required keys, skipping")
        return results

    no_think = llm_reranker.get("no_think_prefix", False)
    timeout = float(llm_reranker.get("timeout", 60.0))

    try:
        return await llm_listwise_rerank(
            client=client,
            ollama_url=ollama_url,
            rerank_model=model,
            query=query,
            candidates=results,
            top_k=top_k,
            timeout=timeout,
            no_think_prefix=no_think,
            data_dir=data_dir,
        )
    except Exception as exc:
        logger.debug("_apply_llm_rerank: failed (%s); using upstream order", exc)
        return results[:top_k]


async def _attach_neighbors(
    hits: list[dict],
    sources: dict,
    n: int,
    position_key: str,
    group_key: str | None,
) -> list[dict]:
    """Attach ±n positional neighbours to each hit as a "neighbors" field.

    For each hit, reads ``user_metadata[position_key]`` (and optionally
    ``[group_key]``) and asks the vector source for the rows at
    ``position ± offset`` for offset in 1..n. A row that already appears as a
    primary hit is skipped, and the same row is attached to at most one host
    so the same neighbour is never duplicated across hits.

    Mutates each hit in place. Returns the list. Hits without a
    position-key entry are left unchanged. When the vector source does not
    expose ``get_by_position`` (e.g. an older mock or alternative backend),
    this is a silent no-op.
    """
    if n <= 0:
        return hits
    vmem = sources.get("vector") if sources else None
    if vmem is None or not hasattr(vmem, "get_by_position"):
        return hits

    primary_keys: set[tuple] = set()
    for hit in hits:
        um = _user_metadata(hit)
        pos = um.get(position_key)
        if pos is None:
            continue
        if group_key is not None:
            group = um.get(group_key)
            if group is None:
                # Refuse to populate primary_keys with (None, pos) when the
                # caller requested group filtering; otherwise hits missing
                # the group key would mask same-position neighbours from
                # other groups during dedupe.
                continue
        else:
            group = None
        try:
            primary_keys.add((group, int(pos)))
        except (TypeError, ValueError):
            continue

    seen: set[tuple] = set()
    for hit in hits:
        um = _user_metadata(hit)
        pos = um.get(position_key)
        if pos is None:
            continue
        try:
            pos_int = int(pos)
        except (TypeError, ValueError):
            continue
        if group_key is not None:
            group = um.get(group_key)
            if group is None:
                # Group filtering is requested but this hit has no group;
                # skip rather than silently widening to cross-group lookup
                # (get_by_position drops the group filter when group_value
                # is None).
                continue
        else:
            group = None
        neighbours: list[dict] = []
        for offset in range(-n, n + 1):
            if offset == 0:
                continue
            target = pos_int + offset
            key = (group, target)
            if key in primary_keys or key in seen:
                continue
            try:
                row = await vmem.get_by_position(
                    target,
                    position_key=position_key,
                    group_key=group_key,
                    group_value=group,
                )
            except Exception as exc:
                logger.debug(
                    "_attach_neighbors: get_by_position(%s=%s) failed: %s",
                    position_key, target, exc,
                )
                continue
            if row is None:
                continue
            seen.add(key)
            neighbours.append(row)
        if neighbours:
            hit["neighbors"] = neighbours
    return hits


async def _append_graph_expansion(
    results: list[dict],
    kg: object | None,
    max_tokens: int,
) -> list[dict]:
    """Append a derived knowledge-graph fact block to *results* (fail-open).

    Bi-temporal fact readback (Phase 1). Reads the already-populated fact store
    back into the answer context: entities are extracted from the served hits,
    the KG is queried for their currently-valid facts (valid-time only;
    ``query_entity`` defaults to ``as_of=now``), and the formatted triples are
    appended as ONE synthetic result. The block is labelled derived
    (``source == "kg_expansion"``, ``derived == True``) so provenance stays
    honest: the underlying turns remain the primary evidence, and the block is
    additional context, not one of the ``limit`` served turns.

    Fail-open: a missing/None KG, an empty budget, no entities, an empty KG, or
    any error is a silent no-op returning *results* unchanged. No ``as_of`` query
    surface is exposed here (that is Phase 2).

    Args:
        results: The served (post-truncation) hits to read entities from.
        kg: The knowledge graph source (``sources["kg"]``), or None.
        max_tokens: Token budget for the derived block (also the enable flag;
            <= 0 is off).
    """
    if kg is None or max_tokens <= 0 or not results:
        return results
    try:
        from taosmd.graph_expansion import (  # noqa: PLC0415
            expand_from_results,
            format_expanded_context,
        )
        expanded = await expand_from_results(kg, results, as_of=None)
        block = format_expanded_context(expanded, max_tokens=max_tokens)
    except Exception as exc:
        logger.debug("graph_expansion stage skipped: %s", exc)
        return results
    if not block:
        return results
    # Keep confidence: surface the strongest currently-valid triple's score.
    # ``or 0.0`` also coerces an explicit ``confidence: None`` (which
    # ``float(None)`` would raise on) so the fail-open contract holds.
    top_confidence = max(
        (float(e.get("confidence") or 0.0) for e in expanded), default=0.0
    )
    derived = {
        "text": block,
        "source": "kg_expansion",
        "source_id": "kg_expansion",
        "rank": len(results),
        "source_score": top_confidence,
        "derived": True,
        "metadata": {"derived": True, "kind": "kg_facts", "triples": expanded},
    }
    return [*results, derived]


def _filter_project_scope(
    results: list[dict],
    project: str | None = None,
    search_agents: list[str] | None = None,
) -> list[dict]:
    """Post-filter results by project and agent scope.

    Applied after all sources return results. Handles the different metadata
    shapes from each source (archive uses ``agent_name`` and stores project
    inside ``data_json``, vector uses ``agent``/``project`` in metadata,
    KG has no agent field).
    """
    if project is None and search_agents is None:
        return results

    agent_set = set(search_agents) if search_agents else None
    filtered = []
    for hit in results:
        md = hit.get("metadata", {}) or {}
        # Unwrap nested metadata (archive wraps in inner dict)
        inner = md.get("metadata") if isinstance(md, dict) else None
        user_md = inner if isinstance(inner, dict) else md

        # Project filter: check all metadata layers
        if project is not None:
            hit_project = (
                (user_md.get("project") if isinstance(user_md, dict) else None)
                or (md.get("project") if isinstance(md, dict) else None)
            )
            if hit_project is not None and hit_project != project:
                continue

        # Agent filter: check top-level, then archive agent_name
        if agent_set is not None:
            hit_agent = (
                (user_md.get("agent") if isinstance(user_md, dict) else None)
                or (md.get("agent") if isinstance(md, dict) else None)
                or (md.get("agent_name") if isinstance(md, dict) else None)
            )
            if hit_agent is not None and hit_agent not in agent_set:
                continue

        filtered.append(hit)
    return filtered


async def retrieve(
    query: str,
    strategy: str = "thorough",
    memory_layers: list[str] | None = None,
    sources: dict | None = None,
    limit: int = 5,
    reranker: object | None = None,
    llm_reranker: object | None = None,
    agent: str | None = None,
    worker_capabilities: dict | None = None,
    agent_name: str = "",
    verify: bool = False,
    adjacent_neighbors: int = 0,
    fusion: str = "boost",
    candidate_top_k: int | None = None,
    position_key: str = "position",
    group_key: str | None = None,
    project: str | None = None,
    search_agents: list[str] | None = None,
    temporal: dict | None = None,
    graph_expansion: int = 0,
    data_dir: Path | str | None = None,
    fanout_k: int | None = None,
) -> list[dict]:
    """Retrieve relevant results from available memory sources.

    Args:
        query: The search query.
        strategy: One of "thorough", "fast", "minimal", or "custom".
        memory_layers: Source names to use in "custom" mode (e.g. ["vector", "kg"]).
        sources: Dict of initialised store objects keyed by source name.
            Recognised keys: "vector", "kg", "catalog", "archive", "crystals".
            Missing keys mean that source is unavailable.
        limit: Maximum number of results to return. When *agent* is supplied,
            ``effective_fanout(agent, worker_capabilities)`` controls retrieval
            breadth without overriding the caller's result limit.
        reranker: Optional CrossEncoderReranker instance. When provided and
            ``reranker.available`` is True, used for thorough/custom reranking.
        llm_reranker: Optional dict enabling the LLM listwise reranker as an
            opt-in second-pass stage.  Default ``None`` (off).

            When supplied it must be a dict with the following keys:

            * ``client``: an ``httpx.AsyncClient`` already open for the
              session lifetime.
            * ``ollama_url``: base URL of the Ollama server.
            * ``model``: Ollama model tag to use for reranking (e.g.
              ``"qwen3:4b"``).

            Optional keys:

            * ``no_think_prefix`` (bool, default False): prepend ``/no_think``
              to suppress chain-of-thought tokens on models that support it.
            * ``timeout`` (float, default 60.0): per-call timeout in seconds.

            The reranker is applied after the cross-encoder stage (when
            ``reranker`` is also set) in "thorough" and "custom" strategies.
            On any network or parse failure the stage is skipped silently and
            the upstream ordering is preserved.

            **Default is off**: full-scale validation on LoCoMo-1540 is still
            pending.  Enabling this without benchmarking on your data is
            discouraged.
        agent: Registered agent name. When given, ``effective_fanout`` is
            called to resolve the per-layer K from the agent's librarian
            fanout config and the supplied worker capabilities.
        worker_capabilities: Dict describing the runtime worker, passed through
            to ``effective_fanout``. Recognised keys: ``gpu_vram_gb`` (float)
            and ``turboquant`` (bool). Pass ``None`` for Pi-class workers.
        adjacent_neighbors: When > 0, attach ±N positional neighbours to each
            surviving hit as a ``neighbors`` field. Looks up the vector source
            via ``get_by_position`` using the hit's
            ``metadata[position_key]`` (and optional ``[group_key]``).
            Default 0 (off). Worth +0.089 on LoCoMo same-tier at adj=2; see
            ``docs/benchmarks.md``.
        fusion: Hybrid fusion mode passed through to the vector source search
            (e.g. "boost", "rrf", "mem0_additive"). Default "boost".
        candidate_top_k: Per-source candidate pool size fetched before
            rerank/final-limit. Default None means use ``limit``.
        position_key: Metadata key holding the integer position used for
            neighbour lookup (default ``"position"``).
        group_key: Optional metadata key constraining neighbours to share the
            same group as their host hit (e.g. ``"session"``). When ``None``
            (default), neighbours can cross group boundaries, matching the
            LoCoMo benchmark's behaviour where ``turn_idx`` is global.
        temporal: Optional dict enabling natural-language date-range filtering
            or score boosting as a retrieval post-stage.  Default ``None``
            (off).

            When supplied it must be a dict with the following keys:

            * ``window`` (str, optional): explicit temporal expression, e.g.
              ``"in May 2023"`` or ``"last week"``.  Takes precedence over
              auto-scan.
            * ``auto`` (bool, default False): when True and no ``window`` is
              given, scan the query for an embedded expression automatically.
            * ``mode`` (str, default ``"boost"``): ``"boost"`` multiplies
              in-range hit scores by ``(1 + boost)`` and re-sorts; ``"filter"``
              drops out-of-range hits.
            * ``boost`` (float, default 0.25): boost multiplier (boost mode
              only).
            * ``reference``: reference "now" for relative expressions such as
              ``"last month"``.  Accepts epoch float, ISO string, LoCoMo
              conversation format (``"8:56 pm on 20 July, 2023"``), or a
              datetime instance.  Defaults to the real clock.
            * ``datetime_keys`` (list[str], default ``["datetime",
              "created_at"]``): metadata keys checked in order per hit for
              its timestamp.

            Both modes are fail-open: hits with no parseable timestamp are
            kept unchanged, and if filtering would leave zero hits the
            original list is returned intact.

            **Default is off**: full-scale validation on LoCoMo-1540 is
            still pending.  Enabling this without benchmarking on your data
            is discouraged.
        graph_expansion: Bi-temporal fact readback (Phase 1). When > 0, read
            the already-populated knowledge graph back into the served context:
            the currently-valid facts (``query_entity`` defaults to
            ``as_of=now``) connected to entities in the served hits are formatted
            into ONE additional derived-facts block and appended to the results.
            The int value is the block's token budget (``max_tokens`` passed to
            ``graph_expansion.format_expanded_context``). Requires a ``"kg"``
            source; a missing, empty, or erroring KG is a silent no-op
            (fail-open). The appended block is labelled derived
            (``source == "kg_expansion"``, ``derived == True``) so provenance
            stays honest: the underlying turns remain the primary evidence and
            the block is additional, not counted against ``limit``.

            Phase 1 is valid-time only; no ``as_of`` query surface is exposed
            (that is Phase 2). Default 0 (off): EventQA validation (E-025) is
            pending, so enabling it without benchmarking is discouraged.
        fanout_k: Fan-out K to use instead of the registry lookup for ``agent``.
            Read paths pass the K of a recipe's librarian block that is not
            stored; None keeps the stored per-agent value.

    Returns:
        List of normalised result dicts, sorted by relevance, length <= limit.
    """
    from taosmd.intent_classifier import get_search_strategy  # noqa: PLC0415

    sources = _visible_sources(sources or {})
    result_limit = limit
    # Resolve effective K from per-agent fanout config when an agent is given.
    if agent is not None:
        from taosmd.agents import effective_fanout as _effective_fanout  # noqa: PLC0415
        limit = (
            fanout_k if fanout_k is not None
            else _effective_fanout(agent, worker_capabilities, data_dir=data_dir)
        )

    fetch_limit = max(limit * 3, result_limit)

    if strategy == "thorough":
        strategy_info = get_search_strategy(query)
        available = {k: v for k, v in sources.items()}

        tasks = [
            asyncio.create_task(_query_source(
                name, src, query, fetch_limit,
                project=project if name in ("vector", "archive") else None,
                search_agents=search_agents if name in ("vector", "archive") else None,
                fusion=fusion, candidate_limit=candidate_top_k,
            ))
            for name, src in available.items()
        ]
        results_per_source = await asyncio.gather(*tasks, return_exceptions=True)

        ranked_lists: list[list[dict]] = []
        for res in results_per_source:
            if isinstance(res, Exception):
                ranked_lists.append([])
            elif isinstance(res, BaseException):
                raise res
            else:
                ranked_lists.append(_filter_project_scope(res, project, search_agents))

        merged = _rrf_merge(ranked_lists, intent_primary=strategy_info.get("primary"))
        results = _deduplicate(merged)
        results = _filter_project_scope(results, project, search_agents)

        if reranker is not None and getattr(reranker, "available", False):
            results = reranker.rerank(query, results, result_limit)

        if llm_reranker is not None:
            try:
                results = await _apply_llm_rerank(query, results, llm_reranker, result_limit, data_dir=data_dir)
            except TypeError as exc:
                if "data_dir" not in str(exc):
                    raise
                results = await _apply_llm_rerank(query, results, llm_reranker, result_limit)

        if verify and is_task_enabled(agent_name, "verification", data_dir=data_dir):
            results = await _apply_verification(query, results, agent_name)

        if temporal:
            from taosmd.temporal import apply_temporal_stage  # noqa: PLC0415
            results = apply_temporal_stage(results, temporal, query, logger=logger)

        results = results[:result_limit]
        if adjacent_neighbors > 0:
            results = await _attach_neighbors(
                results, sources, adjacent_neighbors, position_key, group_key,
            )
        if graph_expansion:
            results = await _append_graph_expansion(
                results, sources.get("kg"), graph_expansion,
            )
        return _filter_project_scope(results, project, search_agents)

    elif strategy == "fast":
        strategy_info = get_search_strategy(query)
        primary = strategy_info.get("primary")
        secondary = strategy_info.get("secondary")

        results: list[dict] = []

        if primary and primary in sources:
            results = await _query_source(primary, sources[primary], query, fetch_limit,
                                          project=project, search_agents=search_agents,
                                          fusion=fusion, candidate_limit=candidate_top_k)
        elif sources:
            # Fall back to first available source
            first_name, first_src = next(iter(sources.items()))
            results = await _query_source(first_name, first_src, query, fetch_limit,
                                          project=project, search_agents=search_agents,
                                          fusion=fusion, candidate_limit=candidate_top_k)

        results = _filter_project_scope(results, project, search_agents)
        if len(results) < result_limit and secondary and secondary in sources:
            secondary_results = await _query_source(secondary, sources[secondary], query, fetch_limit,
                                                    project=project, search_agents=search_agents,
                                                    fusion=fusion, candidate_limit=candidate_top_k)
            secondary_results = _filter_project_scope(secondary_results, project, search_agents)
            merged = _rrf_merge([results, secondary_results])
            results = _filter_project_scope(_deduplicate(merged), project, search_agents)
        # Always query vector if it's in sources but neither primary nor secondary
        if "vector" in sources and (primary != "vector" and secondary != "vector"):
            vector_results = await _query_source("vector", sources["vector"], query, fetch_limit,
                                               project=project, search_agents=search_agents,
                                               fusion=fusion, candidate_limit=candidate_top_k)
            vector_results = _filter_project_scope(vector_results, project, search_agents)
            merged = _rrf_merge([results, vector_results])
            results = _filter_project_scope(_deduplicate(merged), project, search_agents)

        # Always query archive if it's in sources but neither primary nor
        # secondary: archive-only turns (never embedded) are otherwise invisible
        # on the lite-pi / fast path. One cheap lexical call, no reranker,
        # no LLM. Scoped and merged the same way as the vector block above.
        if "archive" in sources and (primary != "archive" and secondary != "archive"):
            archive_results = await _query_source("archive", sources["archive"], query, fetch_limit,
                                                  project=project, search_agents=search_agents,
                                                  fusion=fusion, candidate_limit=candidate_top_k)
            archive_results = _filter_project_scope(archive_results, project, search_agents)
            merged = _rrf_merge([results, archive_results])
            results = _filter_project_scope(_deduplicate(merged), project, search_agents)

        if temporal:
            from taosmd.temporal import apply_temporal_stage  # noqa: PLC0415
            results = apply_temporal_stage(results, temporal, query, logger=logger)

        results = results[:result_limit]
        if adjacent_neighbors > 0:
            results = await _attach_neighbors(
                results, sources, adjacent_neighbors, position_key, group_key,
            )
        if graph_expansion:
            results = await _append_graph_expansion(
                results, sources.get("kg"), graph_expansion,
            )
        return _filter_project_scope(results, project, search_agents)

    elif strategy == "minimal":
        strategy_info = get_search_strategy(query)
        primary = strategy_info.get("primary")

        results: list[dict] = []

        if primary and primary in sources:
            results = await _query_source(primary, sources[primary], query, fetch_limit,
                                          project=project, search_agents=search_agents,
                                          fusion=fusion, candidate_limit=candidate_top_k)
        elif sources:
            first_name, first_src = next(iter(sources.items()))
            results = await _query_source(first_name, first_src, query, fetch_limit,
                                          project=project, search_agents=search_agents,
                                          fusion=fusion, candidate_limit=candidate_top_k)

        results = _filter_project_scope(results, project, search_agents)
        # Fall back to vector only when primary returned no results after filtering
        if not results and "vector" in sources and primary != "vector":
            results = await _query_source("vector", sources["vector"], query, fetch_limit,
                                          project=project, search_agents=search_agents,
                                          fusion=fusion, candidate_limit=candidate_top_k)
            results = _filter_project_scope(results, project, search_agents)

        if temporal:
            from taosmd.temporal import apply_temporal_stage  # noqa: PLC0415
            results = apply_temporal_stage(results, temporal, query, logger=logger)

        results = results[:result_limit]
        if adjacent_neighbors > 0:
            results = await _attach_neighbors(
                results, sources, adjacent_neighbors, position_key, group_key,
            )
        if graph_expansion:
            results = await _append_graph_expansion(
                results, sources.get("kg"), graph_expansion,
            )
        return _filter_project_scope(results, project, search_agents)

    elif strategy == "custom":
        if memory_layers is None:
            memory_layers = list(sources.keys())

        filtered_sources = {k: v for k, v in sources.items() if k in memory_layers}
        strategy_info = get_search_strategy(query)

        tasks = [
            asyncio.create_task(_query_source(name, src, query, fetch_limit,
                                              project=project, search_agents=search_agents,
                                              fusion=fusion, candidate_limit=candidate_top_k))
            for name, src in filtered_sources.items()
        ]
        results_per_source = await asyncio.gather(*tasks, return_exceptions=True)

        ranked_lists: list[list[dict]] = []
        for res in results_per_source:
            if isinstance(res, Exception):
                ranked_lists.append([])
            elif isinstance(res, BaseException):
                raise res
            else:
                ranked_lists.append(_filter_project_scope(res, project, search_agents))

        merged = _rrf_merge(ranked_lists, intent_primary=strategy_info.get("primary"))
        results = _deduplicate(merged)
        results = _filter_project_scope(results, project, search_agents)

        if reranker is not None and getattr(reranker, "available", False):
            results = reranker.rerank(query, results, result_limit)

        if llm_reranker is not None:
            try:
                results = await _apply_llm_rerank(query, results, llm_reranker, result_limit, data_dir=data_dir)
            except TypeError as exc:
                if "data_dir" not in str(exc):
                    raise
                results = await _apply_llm_rerank(query, results, llm_reranker, result_limit)

        if temporal:
            from taosmd.temporal import apply_temporal_stage  # noqa: PLC0415
            results = apply_temporal_stage(results, temporal, query, logger=logger)

        results = results[:result_limit]
        if adjacent_neighbors > 0:
            results = await _attach_neighbors(
                results, sources, adjacent_neighbors, position_key, group_key,
            )
        if graph_expansion:
            results = await _append_graph_expansion(
                results, sources.get("kg"), graph_expansion,
            )
        return _filter_project_scope(results, project, search_agents)

    else:
        raise ValueError(f"Unknown strategy {strategy!r}. Must be one of: thorough, fast, minimal, custom.")


__all__ = [
    "retrieve",
    "plan_retrieval",
    "apply_verification_verdicts",
]
