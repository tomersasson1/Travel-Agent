"""
RAG metadata and retrieval tests (city isolation, normalization).
"""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient

from app.config import settings
from app.utils.normalization import canonical_city_name
from app.models.schemas import SourceChunk
from app.rag import qdrant_store as qs
from app.rag.city_normalize import (
    citation_city_matches_day,
    expand_city_for_qdrant_filter,
    fold_city,
    verification_chunk_allowed_for_day,
)
from app.rag.qdrant_store import _chunk_quotas_per_city, retrieve_trip_rag_chunks


def test_canonical_city_strips_wikivoyage_disambiguators():
    assert canonical_city_name("Granada (Spain)") == "Granada"
    assert canonical_city_name("Granada (province)") == "Granada"
    assert canonical_city_name("Toledo (city)") == "Toledo"
    assert canonical_city_name("Córdoba (Spain)") == "Cordoba"


def test_sevilla_alias_maps_to_seville_variants():
    v = expand_city_for_qdrant_filter("Sevilla")
    assert "Seville" in v or "Sevilla" in v


def test_hierarchical_andalusia_chunk_for_seville_day():
    ch = SourceChunk(
        id="r1",
        text="Overview of southern Spain.",
        score=1.0,
        metadata={"city": "Andalusia", "country": "Spain"},
    )
    ok, reason = verification_chunk_allowed_for_day(ch, "Seville")
    assert ok and reason == "hierarchical_region"


def test_expand_city_includes_accent_variants():
    v = expand_city_for_qdrant_filter("Cordoba")
    folded = {fold_city(x) for x in v}
    assert "cordoba" in folded
    assert any("cordoba" in fold_city(x) for x in v)


def test_citation_city_matches_accent_aliases():
    assert citation_city_matches_day("Córdoba", "Cordoba")
    assert citation_city_matches_day("Málaga", "Malaga")
    assert citation_city_matches_day("Malaga", "Málaga")
    assert citation_city_matches_day("Málaga", "Málaga")
    assert not citation_city_matches_day("Granada", "Málaga")
    assert not citation_city_matches_day("Granada", "Cordoba")


def test_chunk_quotas_fair_split():
    assert _chunk_quotas_per_city(4, 32) == [8, 8, 8, 8]
    assert _chunk_quotas_per_city(5, 32) == [7, 7, 6, 6, 6]
    assert sum(_chunk_quotas_per_city(5, 32)) == 32


def test_retrieve_trip_allocates_chunks_to_every_city(monkeypatch):
    """Regression: do not fill max_chunks from city 1 only; later cities must get budget."""
    calls: list[list[str] | None] = []

    def fake_search_many_queries(
        queries: list[str],
        top_k: int = 4,
        filter_city: str | None = None,
        filter_cities: list[str] | None = None,
        filter_country: str | None = None,
    ) -> list[SourceChunk]:
        calls.append(filter_cities)
        c0 = (filter_cities or ["?"])[0]
        return [
            SourceChunk(
                id=f"{c0}-{i}",
                text="x",
                score=1.0 - i * 0.01,
                metadata={"city": c0, "country": "Spain", "source": "Wikivoyage"},
            )
            for i in range(40)
        ]

    monkeypatch.setattr(qs, "search_many_queries", fake_search_many_queries)
    out = retrieve_trip_rag_chunks(
        cities=["AlphaTrip", "BetaTrip", "GammaTrip", "DeltaTrip"],
        themes=["sightseeing"],
        country="Spain",
        max_chunks=8,
        chunks_per_city_floor=5,
    )
    assert len(calls) == 4
    # Floor 5 per city → effective budget at least 20 chunks
    assert len(out) == 20
    counts: dict[str, int] = {}
    for ch in out:
        c = str((ch.metadata or {}).get("city", ""))
        counts[c] = counts.get(c, 0) + 1
    assert set(counts.keys()) == {"AlphaTrip", "BetaTrip", "GammaTrip", "DeltaTrip"}
    assert all(n == 5 for n in counts.values())


def test_retrieve_trip_skips_payload_city_mismatch(monkeypatch):
    """If Qdrant ever returns a wrong-city payload, do not merge it into trip context."""
    monkeypatch.setattr(
        qs,
        "search_many_queries",
        lambda *a, **k: [
            SourceChunk(
                id="bad",
                text="wrong",
                score=0.9,
                metadata={"city": "Granada", "country": "Spain", "source": "Wikivoyage"},
            ),
        ],
    )
    out = retrieve_trip_rag_chunks(
        cities=["Córdoba"],
        themes=["sightseeing"],
        country="Spain",
        max_chunks=10,
    )
    assert out == []


@pytest.fixture
def memory_qdrant(monkeypatch):
    """Isolated in-memory Qdrant + fake embeddings (no API key)."""
    name = f"test_rag_{uuid.uuid4().hex[:12]}"
    monkeypatch.setattr(qs, "COLLECTION", name)
    monkeypatch.setattr(settings, "dev_fake_embeddings", True)
    qs._collection_known = False
    qs._payload_indexes_ensured = False
    client = QdrantClient(path=":memory:")
    monkeypatch.setattr(qs, "get_client", lambda: client)
    yield client
    qs._collection_known = False
    qs._payload_indexes_ensured = False


def test_metadata_isolation_upsert_retrieve(memory_qdrant):
    """Two cities ingested; filtered search returns only matching city metadata (no Granada bleed)."""
    texts = ["Córdoba mosque chunk text.", "Málaga Picasso museum chunk text."]
    metas = [
        {
            "city": "Córdoba",
            "country": "Spain",
            "source": "Wikivoyage",
            "page_title": "Córdoba",
        },
        {
            "city": "Málaga",
            "country": "Spain",
            "source": "Wikivoyage",
            "page_title": "Málaga",
        },
    ]
    qs.upsert_chunks(texts, metas)

    cordoba_hits = qs.search(
        "things to see museums",
        top_k=5,
        filter_cities=["Córdoba", "Cordoba"],
        filter_country="Spain",
    )
    malaga_hits = qs.search(
        "beach food sights",
        top_k=5,
        filter_cities=["Málaga", "Malaga"],
        filter_country="Spain",
    )

    assert len(cordoba_hits) >= 1
    assert len(malaga_hits) >= 1
    for h in cordoba_hits:
        city = (h.metadata or {}).get("city", "")
        assert fold_city(str(city)) == "cordoba"
        assert "granada" not in fold_city(str(city))
    for h in malaga_hits:
        city = (h.metadata or {}).get("city", "")
        assert fold_city(str(city)) == "malaga"
        assert "granada" not in fold_city(str(city))


def test_retrieve_trip_rag_chunks_per_city_filters(memory_qdrant):
    """Granada vectors exist in DB but a Córdoba-only trip must not retrieve them."""
    qs.upsert_chunks(
        ["Granada Alhambra text for filter test."],
        [
            {
                "city": "Granada",
                "country": "Spain",
                "source": "Wikivoyage",
            }
        ],
    )
    qs.upsert_chunks(
        ["Córdoba Mezquita only."],
        [{"city": "Córdoba", "country": "Spain", "source": "Wikivoyage"}],
    )
    with patch.object(qs, "search_many_queries", wraps=qs.search_many_queries) as spy:
        chunks = retrieve_trip_rag_chunks(
            cities=["Córdoba"],
            themes=["sightseeing"],
            country="Spain",
            max_chunks=16,
        )
    call_filters = [c.kwargs.get("filter_cities") for c in spy.call_args_list]
    assert call_filters
    assert all("Granada" not in (f or []) for f in call_filters)
    for ch in chunks:
        assert fold_city(str((ch.metadata or {}).get("city", ""))) == "cordoba"
