"""
Dry-run style checks for a Toledo → Andalusia style route (no live OpenAI / Qdrant required).
"""

from __future__ import annotations

from app.agent.graph import node_retrieve, node_verify
from app.models.schemas import Activity, SourceChunk, TripDay, TripPlan, TripPlanRequest
from app.rag import qdrant_store as qs
from app.rag.city_normalize import (
    fallback_granada_citation_chunk_ids,
    verification_chunk_allowed_for_day,
)


def test_trip_chunk_budget_scales_with_city_count():
    assert qs.trip_rag_chunk_budget(1) == 32
    assert qs.trip_rag_chunk_budget(4) == 32  # max(32, 24) -> 32
    assert qs.trip_rag_chunk_budget(6) == 36
    assert qs.trip_rag_chunk_budget(8) == 48


def test_verify_keeps_citation_when_landmark_overrides_bad_metadata():
    """Granada content with wrong `city` metadata (e.g. Ronda) still validates for a Granada day."""
    chunk = SourceChunk(
        id="c-grx",
        text="The Alhambra and Generalife are the highlight of Granada...",
        score=0.95,
        metadata={"city": "Ronda", "country": "Spain", "source": "Wikivoyage"},
    )
    plan = TripPlan(
        title="Andalusia",
        summary="",
        days=[
            TripDay(
                day_number=3,
                city="Granada",
                activities=[
                    Activity(
                        title="Alhambra",
                        description="Visit",
                        source_ids=["c-grx"],
                    )
                ],
            )
        ],
    )
    req = TripPlanRequest(prompt="Toledo then Andalusia", require_citations=True)
    out = node_verify(
        {
            "request": req,
            "plan": plan,
            "chunks": [chunk],
        }
    )
    plan2 = out["plan"]
    assert plan2 and plan2.days[0].activities
    assert plan2.days[0].activities[0].source_ids == ["c-grx"]
    notes = "\n".join(out.get("verification_notes") or [])
    assert "landmark" in notes.lower()


def test_node_retrieve_passes_scaled_max_chunks(monkeypatch):
    """Toledo + Andalusian cities: retrieval budget must scale (≥6 per city target)."""
    captured: dict[str, int] = {}

    def fake_retrieve(*args, **kwargs):
        captured["max_chunks"] = kwargs.get("max_chunks", args[3] if len(args) > 3 else 32)
        return []

    monkeypatch.setattr(qs, "retrieve_trip_rag_chunks", fake_retrieve)
    spec = {
        "cities": ["Toledo", "Córdoba", "Seville", "Granada", "Málaga"],
        "themes": ["culture", "food"],
        "country": "Spain",
    }
    node_retrieve({"spec": spec})
    assert captured["max_chunks"] == qs.trip_rag_chunk_budget(5)


def test_landmark_heuristic_detects_granada():
    ch = SourceChunk(
        id="1",
        text="The Alhambra complex dominates the hill above Granada.",
        score=1.0,
        metadata={"city": "Ronda"},
    )
    ok, reason = verification_chunk_allowed_for_day(ch, "Granada")
    assert ok and reason == "landmark_heuristic"


def test_verify_granada_pool_fallback_when_citations_missing():
    """Nasrid-focused activity + Granada chunks in pool → grounded source_ids without model citations."""
    granada_chunk = SourceChunk(
        id="pool-grx",
        text="The Nasrid Palaces and Generalife gardens are the crown of the Alhambra.",
        score=0.9,
        metadata={"city": "Granada", "country": "Spain", "source": "Wikivoyage"},
    )
    plan = TripPlan(
        title="Andalusia",
        summary="",
        days=[
            TripDay(
                day_number=6,
                city="Granada",
                activities=[
                    Activity(
                        title="Nasrid Palaces and Generalife",
                        description="Morning visit to the monumental complex.",
                        source_ids=[],
                    )
                ],
            )
        ],
    )
    req = TripPlanRequest(prompt="trip", require_citations=True)
    out = node_verify(
        {
            "request": req,
            "plan": plan,
            "chunks": [granada_chunk],
        }
    )
    act = out["plan"].days[0].activities[0]
    assert act.source_ids == ["pool-grx"]
    assert act.is_verified is True
    notes = "\n".join(out.get("verification_notes") or [])
    assert "Granada landmark pool fallback" in notes


def test_fallback_granada_prefers_landmark_text_overlap():
    good = SourceChunk(
        id="a",
        text="The Alhambra overlooks Granada from the Sabika hill.",
        score=1.0,
        metadata={"city": "Granada"},
    )
    filler = SourceChunk(
        id="b",
        text="Tapas bars line the streets.",
        score=0.5,
        metadata={"city": "Granada"},
    )
    ids = fallback_granada_citation_chunk_ids(
        "Granada",
        "Alhambra",
        "visit",
        [filler, good],
        max_ids=1,
    )
    assert ids == ["a"]


def test_nasrid_in_chunk_text_triggers_landmark_heuristic_for_granada_day():
    """Wrong `city` metadata but body names a Granada landmark → verify via chunk text."""
    ch = SourceChunk(
        id="n1",
        text="The Nasrid Palaces require timed tickets; book ahead.",
        score=1.0,
        metadata={"city": "Seville"},
    )
    ok, reason = verification_chunk_allowed_for_day(
        ch,
        "Granada",
        activity_title="Nasrid Palaces interior",
        activity_description="guided tour",
    )
    assert ok and reason == "landmark_heuristic"
