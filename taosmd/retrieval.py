"""Source adapters and result normalisation for taOSmd retrieval pipeline.

Normalises results from vector memory, knowledge graph, session catalog,
archive, and crystals into a common format for ranking and fusion.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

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


def _adapt_archive(results: list[dict]) -> list[dict]:
    """Adapt archive FTS results to the normalised format.

    Input fields: id, summary, data_json, event_type, timestamp.

    Text is the summary if present; otherwise falls back to parsed data_json
    content (stringified).
    """
    adapted = []
    for rank, r in enumerate(results):
        summary = r.get("summary", "")
        if summary:
            text = summary
        else:
            raw = r.get("data_json", "")
            if raw:
                try:
                    data = json.loads(raw)
                    text = str(data)
                except (json.JSONDecodeError, TypeError):
                    text = raw
            else:
                text = ""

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

    for ranked_list in ranked_lists:
        for result in ranked_list:
            key = f"{result['source']}:{result['source_id']}"
            score = 1.0 / (k + result["rank"])
            if intent_primary is not None and result["source"] == intent_primary:
                score *= intent_boost
            rrf_scores[key] = rrf_scores.get(key, 0.0) + score
            if key not in result_by_key:
                result_by_key[key] = result

    merged = []
    for key, score in rrf_scores.items():
        entry = dict(result_by_key[key])
        entry["rrf_score"] = score
        merged.append(entry)

    merged.sort(key=lambda x: x["rrf_score"], reverse=True)
    logger.debug("_rrf_merge: %d results from %d lists", len(merged), len(ranked_lists))
    return merged


def _deduplicate(results: list[dict], threshold: float = 0.8) -> list[dict]:
    """Remove near-duplicate results by Jaccard word-set similarity.

    Compares each pair of results on the "text" field. When similarity
    >= threshold, the result with the lower rrf_score is dropped. Uses an
    O(n^2) approach; n is expected to be small (<100 results).

    Args:
        results: List of normalised result dicts (should have "rrf_score").
        threshold: Jaccard similarity threshold above which results are
            considered duplicates (default 0.8).

    Returns:
        Filtered list with near-duplicates removed.
    """
    to_remove: set[int] = set()

    for i in range(len(results)):
        if i in to_remove:
            continue
        words_i = set(results[i]["text"].lower().split())
        for j in range(i + 1, len(results)):
            if j in to_remove:
                continue
            words_j = set(results[j]["text"].lower().split())
            union = words_i | words_j
            if not union:
                continue
            jaccard = len(words_i & words_j) / len(union)
            if jaccard >= threshold:
                score_i = results[i].get("rrf_score", 0.0)
                score_j = results[j].get("rrf_score", 0.0)
                to_remove.add(j if score_i >= score_j else i)

    filtered = [r for idx, r in enumerate(results) if idx not in to_remove]
    logger.debug(
        "_deduplicate: kept %d/%d results (threshold=%.2f)",
        len(filtered),
        len(results),
        threshold,
    )
    return filtered


# ---------------------------------------------------------------------------
# Source query helpers
# ---------------------------------------------------------------------------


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
            return _adapt_vector(raw)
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
            raw = await source.search_fts(query, limit=limit)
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


def _resolve_hit_session_date(hit: dict) -> datetime | None:
    """Best-effort parse of a hit's ``session_date`` metadata as a naive datetime.

    Checks the nested user-metadata layer first (LoCoMo session dates are
    stored there), then the outer metadata dict.  Never raises.
    """
    from taosmd.temporal import parse_hit_datetime  # noqa: PLC0415

    meta = hit.get("metadata", {}) or {}
    inner = meta.get("metadata") if isinstance(meta, dict) else None
    candidates = [inner, meta] if isinstance(inner, dict) else [meta]
    for cand in candidates:
        raw = cand.get("session_date")
        if raw is None:
            continue
        dt = parse_hit_datetime(raw)
        if dt is not None:
            return dt
    return None


def _apply_resolver_stage(
    hits: list[dict],
    temporal_resolver: str | None,
    temporal_mode: str,
    temporal_boost: float,
    query: str,
    now: datetime | None,
    logger: logging.Logger | None = None,
) -> list[dict]:
    """Apply an opt-in date-window resolver stage to ranked hits.

    Resolves ``query`` into a window via ``temporal_resolver``; when a window
    resolves, in-window hits (by ``session_date``) receive the temporal boost
    or are kept by a window filter.  ``None``/``"off"`` or an unresolvable
    window leaves hits unchanged (fail-open).  Undated hits are never dropped.
    """
    if temporal_resolver in (None, "off"):
        return hits
    from taosmd.temporal import resolve_query_window  # noqa: PLC0415

    ref = now if now is not None else datetime.now()
    try:
        window = resolve_query_window(query, ref, resolver=temporal_resolver)
    except Exception as exc:  # noqa: BLE001
        if logger:
            logger.debug("temporal_resolver: window resolution failed: %s", exc)
        return hits
    if window is None:
        return hits

    start, end = window
    start_n = start.replace(tzinfo=None) if getattr(start, "tzinfo", None) else start
    end_n = end.replace(tzinfo=None) if getattr(end, "tzinfo", None) else end

    if temporal_mode == "filter":
        filtered = []
        for hit in hits:
            dt = _resolve_hit_session_date(hit)
            if dt is None:
                filtered.append(hit)
                continue
            dtn = dt.replace(tzinfo=None) if getattr(dt, "tzinfo", None) else dt
            if start_n <= dtn <= end_n:
                filtered.append(hit)
        if not filtered:
            if logger:
                logger.debug(
                    "temporal_resolver: filter would leave 0 hits, returning original list"
                )
            return hits
        return filtered

    # Boost mode: multiply in-window scores by (1 + temporal_boost).
    modified = list(hits)
    factor = 1.0 + float(temporal_boost)
    for hit in modified:
        dt = _resolve_hit_session_date(hit)
        if dt is None:
            continue
        dtn = dt.replace(tzinfo=None) if getattr(dt, "tzinfo", None) else dt
        if start_n <= dtn <= end_n:
            if "rrf_score" in hit:
                hit["rrf_score"] = hit["rrf_score"] * factor
            elif "score" in hit:
                hit["score"] = hit["score"] * factor
    modified.sort(key=lambda h: h.get("rrf_score", h.get("score", 0.0)), reverse=True)
    return modified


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
    temporal_resolver: str | None = None,
    temporal_mode: str = "boost",
    temporal_boost: float = 0.25,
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
        temporal_resolver: Optional date-window resolver name.  ``"regex"`` uses
            the existing temporal expression parser; ``"hs-date-1`` calls
            :mod:`text2date` lazily; ``None`` or ``"off"`` disables the stage
            entirely (the default, so shipped behaviour is byte-identical).
            When a resolver is configured and a window resolves for ``query``,
            each candidate whose ``session_date`` falls inside the window
            receives the temporal boost (``temporal_mode="boost"``) or is kept
            by a window filter (``temporal_mode="filter"``).  Hits without a
            parseable ``session_date`` are never dropped.
        temporal_mode: ``"boost"`` (default) multiplies in-window hit scores by
            ``1 + temporal_boost``; ``"filter"`` drops out-of-window hits
            (fail-open: undated hits kept, original list returned if empty).
        temporal_boost: Score multiplier applied in boost mode (default 0.25).

    Returns:
        List of normalised result dicts, sorted by relevance, length <= limit.
    """
    from taosmd.intent_classifier import get_search_strategy  # noqa: PLC0415

    if sources is None:
        sources = {}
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
                project=project if name == "vector" else None,
                search_agents=search_agents if name == "vector" else None,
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
            results = await _apply_llm_rerank(query, results, llm_reranker, result_limit)

        if verify and is_task_enabled(agent_name, "verification", data_dir=data_dir):
            results = await _apply_verification(query, results, agent_name)

        if temporal:
            from taosmd.temporal import apply_temporal_stage  # noqa: PLC0415
            results = apply_temporal_stage(results, temporal, query, logger=logger)

        if temporal_resolver:
            results = _apply_resolver_stage(
                results,
                temporal_resolver,
                temporal_mode,
                temporal_boost,
                query,
                None,
                logger=logger,
            )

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

        if temporal_resolver:
            results = _apply_resolver_stage(
                results,
                temporal_resolver,
                temporal_mode,
                temporal_boost,
                query,
                None,
                logger=logger,
            )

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

        if temporal_resolver:
            results = _apply_resolver_stage(
                results,
                temporal_resolver,
                temporal_mode,
                temporal_boost,
                query,
                None,
                logger=logger,
            )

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
            results = await _apply_llm_rerank(query, results, llm_reranker, result_limit)

        if temporal:
            from taosmd.temporal import apply_temporal_stage  # noqa: PLC0415
            results = apply_temporal_stage(results, temporal, query, logger=logger)

        if temporal_resolver:
            results = _apply_resolver_stage(
                results,
                temporal_resolver,
                temporal_mode,
                temporal_boost,
                query,
                None,
                logger=logger,
            )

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
