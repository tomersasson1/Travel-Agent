"""Trip length inference and day-cap enforcement."""

from __future__ import annotations

from app.agent.graph import _enforce_plan_day_cap, _infer_trip_length_days
from app.models.schemas import Activity, TripDay, TripPlan


def test_infer_numeric_and_word_days():
    assert _infer_trip_length_days("We want 8 full touring days in Spain") == 8
    assert _infer_trip_length_days("Planning an 8-day Andalusia loop") == 8
    assert _infer_trip_length_days("eight days starting in Toledo") == 8
    assert _infer_trip_length_days("for 14 days in June") == 14
    assert _infer_trip_length_days("no length here, just Madrid") is None


def test_enforce_plan_day_cap_trims_and_renumbers():
    days = [
        TripDay(day_number=i, city="X", activities=[Activity(title="a", description="")])
        for i in range(1, 15)
    ]
    plan = TripPlan(title="t", summary="s", days=days)
    _enforce_plan_day_cap(plan, 8)
    assert len(plan.days) == 8
    assert [d.day_number for d in plan.days] == list(range(1, 9))


def test_preferred_english_sevilla_maps_to_seville():
    from app.utils.normalization import preferred_english_city_label

    assert preferred_english_city_label("Sevilla") == "Seville"
    assert preferred_english_city_label("Seville") == "Seville"


def test_citation_fuzzy_city_near_miss():
    from app.rag.city_normalize import citation_city_matches_day

    assert citation_city_matches_day("Ronda", "Ronda")
    # typo-level: only if ratio >= 90
    assert citation_city_matches_day("Rond", "Ronda") is False
