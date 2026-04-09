import logging
import sys
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import settings
from app.models.schemas import SourceChunk
from app.rag.city_normalize import filter_city_match_variants, fold_city
from app.rag.embeddings import embed_query, embed_texts
from app.utils.normalization import canonical_city_name

logger = logging.getLogger(__name__)


def _filter_repr(flt: qm.Filter | None) -> str:
    if flt is None:
        return "None"
    try:
        return flt.model_dump_json(exclude_none=True)
    except Exception:
        return repr(flt)


def _log_qdrant_filter(
    context: str,
    *,
    filter_city: str | None,
    filter_cities: list[str] | None,
    filter_country: str | None,
    flt: qm.Filter | None,
) -> None:
    if not settings.qdrant_debug_filter:
        return
    line = (
        f"DEBUG: Qdrant {context} | "
        f"filter_city={filter_city!r} filter_cities={filter_cities!r} filter_country={filter_country!r} | "
        f"filter={_filter_repr(flt)}"
    )
    print(line, file=sys.stderr)
    logger.warning("%s", line)

VECTOR_SIZE = 1536
COLLECTION = settings.qdrant_collection_name
_collection_known: bool = False
_payload_indexes_ensured: bool = False


def get_client() -> QdrantClient:
    kwargs: dict = {
        "url": settings.qdrant_url,
        "check_compatibility": False,
    }
    if settings.qdrant_api_key:
        kwargs["api_key"] = settings.qdrant_api_key
    return QdrantClient(**kwargs)


def ensure_collection(client: QdrantClient | None = None) -> None:
    global _collection_known
    if _collection_known:
        return
    c = client or get_client()
    names = [x.name for x in c.get_collections().collections]
    if COLLECTION not in names:
        c.create_collection(
            collection_name=COLLECTION,
            vectors_config=qm.VectorParams(size=VECTOR_SIZE, distance=qm.Distance.COSINE),
        )
    _collection_known = True


def ensure_payload_indexes(client: QdrantClient | None = None) -> None:
    """Keyword indexes on payload fields used in filters (safe to call repeatedly)."""
    global _payload_indexes_ensured
    if _payload_indexes_ensured:
        return
    c = client or get_client()
    ensure_collection(c)
    for field_name, schema in (
        ("city", qm.PayloadSchemaType.KEYWORD),
        ("country", qm.PayloadSchemaType.KEYWORD),
        ("source", qm.PayloadSchemaType.KEYWORD),
    ):
        try:
            c.create_payload_index(
                collection_name=COLLECTION,
                field_name=field_name,
                field_schema=schema,
            )
        except Exception as e:
            logger.debug("payload index %s: %s", field_name, e)
    _payload_indexes_ensured = True


def _normalize_city_list(
    filter_city: str | None,
    filter_cities: list[str] | None,
) -> list[str]:
    """Build ordered city strings for filters, including :func:`canonical_city_name` for each input."""
    cities: list[str] = []

    def _add(raw: str) -> None:
        s = str(raw).strip() if raw else ""
        if not s:
            return
        canon = canonical_city_name(s)
        for item in (canon, s):
            if item and item not in cities:
                cities.append(item)

    if filter_cities:
        for c in filter_cities:
            _add(c)
    if filter_city and str(filter_city).strip():
        _add(str(filter_city).strip())
    return cities


def build_city_country_filter(
    filter_city: str | None = None,
    filter_cities: list[str] | None = None,
    filter_country: str | None = None,
) -> qm.Filter | None:
    """
    (country = X) AND (city in {c1,c2,...}) when cities non-empty.

    Each allowed city is a **strict** ``FieldCondition`` with ``MatchValue`` on ``payload.city``.
    For a single city (e.g. Seville), Qdrant must match exactly that keyword — never unconstrained vector search.
    """
    cities = _normalize_city_list(filter_city, filter_cities)
    if cities:
        expanded: list[str] = []
        seen: set[str] = set()
        for c in cities:
            for v in filter_city_match_variants(c):
                if v not in seen:
                    seen.add(v)
                    expanded.append(v)
        cities = expanded
    must: list[Any] = []
    if filter_country and str(filter_country).strip():
        must.append(
            qm.FieldCondition(
                key="country",
                match=qm.MatchValue(value=str(filter_country).strip()),
            )
        )
    if not cities:
        if not must:
            return None
        return qm.Filter(must=must)
    if len(cities) == 1:
        must.append(
            qm.FieldCondition(key="city", match=qm.MatchValue(value=cities[0]))
        )
        return qm.Filter(must=must)
    city_or = qm.Filter(
        should=[
            qm.FieldCondition(key="city", match=qm.MatchValue(value=c))
            for c in cities
        ]
    )
    must.append(city_or)
    return qm.Filter(must=must)


def _allowed_payload_city_folds(
    filter_city: str | None,
    filter_cities: list[str] | None,
) -> set[str] | None:
    """Folded city names we expect on payload; None means do not post-filter by city."""
    cities = _normalize_city_list(filter_city, filter_cities)
    if not cities:
        return None
    folds: set[str] = set()
    for c in cities:
        for v in filter_city_match_variants(c):
            folds.add(fold_city(str(v)))
    return folds


def _filter_points_strict_city_payload(
    points: list[Any],
    allowed_folds: set[str] | None,
) -> list[Any]:
    """
    Defense-in-depth: drop any hit whose payload ``city`` is outside the filter (e.g. Granada
    leaking when filtering for Seville due to index/cache bugs or legacy points).
    """
    if allowed_folds is None:
        return list(points)
    out: list[Any] = []
    for hit in points:
        pl = hit.payload or {}
        pc = pl.get("city")
        if pc is None or not str(pc).strip():
            logger.warning("qdrant hit missing payload.city; dropping point id=%s", getattr(hit, "id", "?"))
            continue
        if fold_city(str(pc)) not in allowed_folds:
            logger.warning(
                "qdrant post-filter dropped wrong-city payload: %r not in allowed folds",
                pc,
            )
            continue
        out.append(hit)
    return out


def delete_chunks_for_city(
    city: str,
    source: str = "Wikivoyage",
    client: QdrantClient | None = None,
) -> None:
    """Remove existing vectors for a city (same source) before re-ingesting."""
    c = client or get_client()
    ensure_collection(c)
    flt = qm.Filter(
        must=[
            qm.FieldCondition(key="city", match=qm.MatchValue(value=city)),
            qm.FieldCondition(key="source", match=qm.MatchValue(value=source)),
        ]
    )
    try:
        c.delete(
            collection_name=COLLECTION,
            points_selector=qm.FilterSelector(filter=flt),
        )
    except Exception as e:
        logger.warning("delete_chunks_for_city %s: %s", city, e)


def delete_chunks_for_city_variants(
    city: str,
    source: str = "Wikivoyage",
    client: QdrantClient | None = None,
) -> None:
    """
    Clean upsert: delete all stored spellings/accents for this logical city (OR of name variants),
    so stale rows with a different `city` string cannot survive re-ingest.
    """
    variants = filter_city_match_variants(city)
    seen: set[str] = set()
    for v in variants:
        if v in seen:
            continue
        seen.add(v)
        delete_chunks_for_city(v, source=source, client=client)


def sample_city_chunks_payload(
    city: str,
    *,
    limit: int = 5,
    source: str | None = "Wikivoyage",
    client: QdrantClient | None = None,
) -> list[dict[str, Any]]:
    """
    Diagnostic: return ``payload.city``, ``page_title``, and point id for the first ``limit``
    points matching this logical city (all :func:`~app.rag.city_normalize.filter_city_match_variants`).
    """
    variants = filter_city_match_variants(city)
    if not variants:
        return []
    c = client or get_client()
    ensure_collection(c)
    should: list[Any] = [
        qm.FieldCondition(key="city", match=qm.MatchValue(value=v)) for v in variants
    ]
    must: list[Any] = []
    if source and str(source).strip():
        must.append(
            qm.FieldCondition(key="source", match=qm.MatchValue(value=str(source).strip()))
        )
    flt = qm.Filter(should=should, must=must) if must else qm.Filter(should=should)
    res = c.scroll(
        collection_name=COLLECTION,
        scroll_filter=flt,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )
    out: list[dict[str, Any]] = []
    points, _next = res
    for p in points or []:
        pl = p.payload or {}
        out.append(
            {
                "point_id": str(p.id),
                "city": pl.get("city"),
                "page_title": pl.get("page_title"),
                "chunk_id": pl.get("chunk_id"),
                "source": pl.get("source"),
            }
        )
    return out


def list_distinct_payload_city_values(
    *,
    max_points: int = 20000,
    source: str | None = "Wikivoyage",
    client: QdrantClient | None = None,
) -> list[str]:
    """
    Diagnostic: sorted distinct ``payload.city`` values seen while scanning up to ``max_points``.
    Use to verify how Qdrant stores labels (e.g. ``Seville`` vs ``Sevilla``).
    """
    c = client or get_client()
    ensure_collection(c)
    flt: qm.Filter | None = None
    if source and str(source).strip():
        flt = qm.Filter(
            must=[
                qm.FieldCondition(key="source", match=qm.MatchValue(value=str(source).strip()))
            ]
        )
    seen: set[str] = set()
    offset = None
    scanned = 0
    while scanned < max_points:
        batch = min(512, max_points - scanned)
        res = c.scroll(
            collection_name=COLLECTION,
            scroll_filter=flt,
            limit=batch,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points, next_offset = res
        for p in points or []:
            pl = p.payload or {}
            cv = pl.get("city")
            if cv is not None and str(cv).strip():
                seen.add(str(cv).strip())
        scanned += len(points or [])
        offset = next_offset
        if offset is None:
            break
    return sorted(seen, key=str.lower)


def wipe_collection(
    client: QdrantClient | None = None,
    collection_name: str | None = None,
) -> None:
    """Remove the entire vector collection so a full re-ingest starts clean."""
    global _collection_known, _payload_indexes_ensured
    c = client or get_client()
    name = collection_name or COLLECTION
    try:
        c.delete_collection(collection_name=name)
    except Exception as e:
        logger.warning("delete_collection %s: %s", name, e)
    _collection_known = False
    _payload_indexes_ensured = False
    ensure_collection(c)


def trip_rag_chunk_budget(num_cities: int, min_per_city: int = 6, cap: int = 64) -> int:
    """
    Total RAG chunk budget for a trip: at least ``min_per_city`` per city (default 6, range ~5–7),
    but never below 32 when few cities, and capped for model context limits.
    """
    if num_cities <= 0:
        return 32
    need = num_cities * min_per_city
    return min(cap, max(32, need))


def upsert_chunks(
    texts: list[str],
    metadatas: list[dict[str, Any]],
    ids: list[str] | None = None,
) -> list[str]:
    ensure_collection()
    ensure_payload_indexes()
    client = get_client()
    vectors = embed_texts(texts)
    if ids is None:
        ids = [str(uuid.uuid4()) for _ in texts]
    points: list[qm.PointStruct] = []
    for idx, text in enumerate(texts):
        chunk_id = ids[idx]
        meta = dict(metadatas[idx])
        meta["text"] = text
        meta["chunk_id"] = chunk_id
        points.append(
            qm.PointStruct(
                id=str(uuid.uuid4()),
                vector=vectors[idx],
                payload=meta,
            )
        )
    client.upsert(collection_name=COLLECTION, points=points)
    return ids


def upsert_chunk_batch(
    texts: list[str],
    metadatas: list[dict[str, Any]],
    ids: list[str],
    vectors: list[list[float]],
) -> None:
    """Upsert when embeddings are already computed (e.g. batched ingest)."""
    ensure_collection()
    ensure_payload_indexes()
    client = get_client()
    points: list[qm.PointStruct] = []
    for idx, text in enumerate(texts):
        chunk_id = ids[idx]
        meta = dict(metadatas[idx])
        meta["text"] = text
        meta["chunk_id"] = chunk_id
        points.append(
            qm.PointStruct(
                id=str(uuid.uuid4()),
                vector=vectors[idx],
                payload=meta,
            )
        )
    client.upsert(collection_name=COLLECTION, points=points)


def search(
    query: str,
    top_k: int = 8,
    filter_city: str | None = None,
    filter_cities: list[str] | None = None,
    filter_country: str | None = None,
) -> list[SourceChunk]:
    ensure_collection()
    ensure_payload_indexes()
    client = get_client()
    vec = embed_query(query)
    flt = build_city_country_filter(filter_city, filter_cities, filter_country)
    _log_qdrant_filter(
        "search",
        filter_city=filter_city,
        filter_cities=filter_cities,
        filter_country=filter_country,
        flt=flt,
    )
    allowed_folds = _allowed_payload_city_folds(filter_city, filter_cities)
    res = client.query_points(
        collection_name=COLLECTION,
        query=vec,
        limit=top_k,
        query_filter=flt,
        with_payload=True,
    )
    points = _filter_points_strict_city_payload(res.points or [], allowed_folds)
    chunks: list[SourceChunk] = []
    for hit in points:
        pl = hit.payload or {}
        cid = str(pl.get("chunk_id") or "")
        text = str(pl.get("text", ""))
        md = {k: v for k, v in pl.items() if k not in ("text",)}
        chunks.append(
            SourceChunk(
                id=cid,
                text=text,
                score=float(hit.score or 0),
                metadata=md,
            )
        )
    return chunks


def search_many_queries(
    queries: list[str],
    top_k: int = 4,
    filter_city: str | None = None,
    filter_cities: list[str] | None = None,
    filter_country: str | None = None,
) -> list[SourceChunk]:
    """Batch-embed all queries in one OpenAI call, then query Qdrant per vector."""
    if not queries:
        return []
    ensure_collection()
    ensure_payload_indexes()
    client = get_client()
    vectors = embed_texts(queries)
    flt = build_city_country_filter(filter_city, filter_cities, filter_country)
    _log_qdrant_filter(
        "search_many_queries",
        filter_city=filter_city,
        filter_cities=filter_cities,
        filter_country=filter_country,
        flt=flt,
    )
    allowed_folds = _allowed_payload_city_folds(filter_city, filter_cities)
    seen: set[str] = set()
    chunks: list[SourceChunk] = []
    for vec in vectors:
        res = client.query_points(
            collection_name=COLLECTION,
            query=vec,
            limit=top_k,
            query_filter=flt,
            with_payload=True,
        )
        for hit in _filter_points_strict_city_payload(res.points or [], allowed_folds):
            pl = hit.payload or {}
            cid = str(pl.get("chunk_id") or "")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            text = str(pl.get("text", ""))
            md = {k: v for k, v in pl.items() if k not in ("text",)}
            chunks.append(
                SourceChunk(
                    id=cid,
                    text=text,
                    score=float(hit.score or 0),
                    metadata=md,
                )
            )
    return chunks


def count_chunks_per_trip_city(
    chunks: list[SourceChunk],
    ordered_cities: list[str],
) -> dict[str, int]:
    """Count retrieved chunks whose payload `city` matches each trip city (incl. alias folds)."""
    from collections import defaultdict

    by_fold: dict[str, int] = defaultdict(int)
    for ch in chunks:
        raw = (ch.metadata or {}).get("city")
        if not raw:
            continue
        by_fold[fold_city(str(raw))] += 1
    out: dict[str, int] = {}
    for city in ordered_cities:
        n = 0
        for v in filter_city_match_variants(city):
            n += by_fold.get(fold_city(str(v)), 0)
        out[city] = n
    return out


def ordered_trip_cities(
    cities: list[str],
    city_segments: list[dict[str, Any]] | None,
) -> list[str]:
    """
    Prefer **city_segments** order (Toledo → Ronda → Seville) so retrieval is not dominated
    by a single high-similarity city from ``cities`` list alone.
    """
    if city_segments and isinstance(city_segments, list):
        out: list[str] = []
        seen_fold: set[str] = set()
        for seg in city_segments:
            if not isinstance(seg, dict):
                continue
            c = str(seg.get("city") or "").strip()
            if not c:
                continue
            k = fold_city(c)
            if k in seen_fold:
                continue
            seen_fold.add(k)
            out.append(c)
        if out:
            return out[:8]
    trip: list[str] = []
    seen2: set[str] = set()
    for c in cities[:8]:
        s = str(c).strip()
        if not s:
            continue
        k = fold_city(s)
        if k in seen2:
            continue
        seen2.add(k)
        trip.append(s)
    return trip


def _chunk_quotas_per_city(num_cities: int, max_chunks: int) -> list[int]:
    """
    Split max_chunks fairly across trip cities so every city gets retrieval budget
    (avoids later cities being skipped when early cities fill the global cap).
    """
    if num_cities <= 0 or max_chunks <= 0:
        return []
    base = max_chunks // num_cities
    rem = max_chunks % num_cities
    return [base + (1 if i < rem else 0) for i in range(num_cities)]


def retrieve_trip_rag_chunks(
    cities: list[str],
    themes: list[str],
    country: str,
    max_chunks: int = 32,
    *,
    city_segments: list[dict[str, Any]] | None = None,
    chunks_per_city_floor: int = 5,
    narrow_retry: bool = False,
) -> list[SourceChunk]:
    """
    Retrieve chunks per trip city with strict metadata filters (OR of name variants per city),
    so vectors from other cities are not mixed into another city's query result set.

    Uses **city_segments** order when provided (dedicated search per segment city).
    Uses a **guaranteed per-city quota** (fair split of ``max_chunks``) with at least
    ``chunks_per_city_floor`` chunks per city when the total budget allows.
    """
    trip_cities = ordered_trip_cities(cities, city_segments)
    if not trip_cities:
        return []
    n = len(trip_cities)
    min_total = n * max(1, chunks_per_city_floor)
    max_chunks = min(64, max(max_chunks, min_total))
    quotas = _chunk_quotas_per_city(n, max_chunks)
    seen_global: set[str] = set()
    out: list[SourceChunk] = []
    th = themes[:3] if themes else ["sightseeing"]
    for idx, city in enumerate(trip_cities):
        quota = quotas[idx]
        if quota <= 0:
            continue
        variants = filter_city_match_variants(city)
        if not variants:
            continue
        queries: list[str] = []
        for t in th:
            queries.append(f"{city} {country} travel {t} museums food sights")
        queries.append(f"{city} {country} things to do see eat")
        if narrow_retry:
            queries.append(f"{city} {country} Wikivoyage guide highlights only")
            queries.append(f"{city} {country} sightseeing itinerary")
        qlist = queries[:10]
        # Pull enough candidates per query to rank within-city after merging queries.
        per_q_k = max(6, min(16, quota + 6))
        part = search_many_queries(
            qlist,
            top_k=per_q_k,
            filter_cities=variants,
            filter_country=country,
        )
        if not part and settings.retrieve_fallback_loose_filter:
            logger.warning(
                "RAG_DIAG | city=%r | strict city+country filter returned 0 vector hits; "
                "retrying with country=%r only (no city filter)",
                city,
                country,
            )
            part = search_many_queries(
                qlist,
                top_k=per_q_k,
                filter_cities=None,
                filter_country=country,
            )
        if not part and settings.retrieve_fallback_loose_filter:
            logger.warning(
                "RAG_DIAG | city=%r | country-only filter returned 0 hits; "
                "retrying fully unfiltered (diagnostic — check ingest & collection name)",
                city,
            )
            part = search_many_queries(
                qlist,
                top_k=per_q_k,
                filter_cities=None,
                filter_country=None,
            )
        filtered: list[SourceChunk] = []
        for ch in part:
            pl_city = (ch.metadata or {}).get("city")
            if pl_city and not any(
                fold_city(str(pl_city)) == fold_city(str(v)) for v in variants
            ):
                continue
            filtered.append(ch)
        filtered.sort(key=lambda c: c.score, reverse=True)
        added = 0
        for ch in filtered:
            if ch.id in seen_global:
                continue
            seen_global.add(ch.id)
            out.append(ch)
            added += 1
            if added >= quota:
                break
    return out[:max_chunks]
