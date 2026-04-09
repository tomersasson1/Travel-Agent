from qdrant_client.http import models as qm

from app.rag.qdrant_store import build_city_country_filter


def test_filter_single_city_country():
    f = build_city_country_filter(filter_cities=["Madrid"], filter_country="Spain")
    assert f is not None
    assert f.must is not None
    assert len(f.must) == 2


def test_filter_multi_city_or():
    f = build_city_country_filter(
        filter_cities=["Madrid", "Seville", "Granada"],
        filter_country="Spain",
    )
    assert f is not None
    assert f.must is not None
    # country + nested Filter for city OR
    assert len(f.must) == 2
    inner = f.must[1]
    assert isinstance(inner, qm.Filter)
    assert inner.should is not None
    # One FieldCondition per distinct payload.city value (e.g. Seville + Sevilla alias).
    assert len(inner.should) >= 3


def test_filter_country_only():
    f = build_city_country_filter(filter_country="Spain")
    assert f is not None
    assert len(f.must or []) == 1


def test_filter_empty():
    assert build_city_country_filter() is None
