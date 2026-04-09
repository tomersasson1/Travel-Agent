"""
RAG health check: per-city chunk counts + landmark probe using the same filters as the app.

Run from repo root (backend venv):

  python scripts/verify_rag_health.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.config import settings  # noqa: E402
from app.rag import qdrant_store  # noqa: E402
from app.rag.city_normalize import filter_city_match_variants  # noqa: E402

# Canonical probe names align with payload.city after ingestion (ASCII Title Case).
TARGET_CITIES: list[str] = ["Toledo", "Cordoba", "Seville", "Ronda", "Granada"]

# Short queries that should hit real content if the city index is aligned.
LANDMARK_PROBE: dict[str, str] = {
    "Toledo": "Alcazar cathedral historic",
    "Cordoba": "Mezquita mosque cathedral",
    "Seville": "Giralda Alcazar cathedral",
    "Ronda": "Puente Nuevo gorge bridge",
    "Granada": "Alhambra palace Generalife",
}


def _count_city(client, collection: str, variants: list[str]) -> int:
    flt = qdrant_store.build_city_country_filter(
        filter_cities=variants,
        filter_country="Spain",
    )
    try:
        r = client.count(collection_name=collection, count_filter=flt, exact=True)
        return int(r.count)
    except Exception as e:
        print(f"  count() failed: {e}", file=sys.stderr)
        return -1


def main() -> None:
    client = qdrant_store.get_client()
    name = qdrant_store.COLLECTION
    print(f"Collection={name!r}  QDRANT_URL={settings.qdrant_url!r}\n")

    problems: list[str] = []

    for city in TARGET_CITIES:
        variants = filter_city_match_variants(city)
        n = _count_city(client, name, variants)
        print(f"--- {city} (filter variants: {variants[:5]}{'...' if len(variants) > 5 else ''})")
        print(f"    Chunk count (Spain + city OR): {n}")

        probe = LANDMARK_PROBE.get(city, f"{city} sights travel")
        hits = qdrant_store.search(
            probe,
            top_k=5,
            filter_cities=variants,
            filter_country="Spain",
        )
        print(f"    Probe query: {probe!r} -> {len(hits)} hit(s)")
        if hits:
            c0 = (hits[0].metadata or {}).get("city")
            print(f"    Top hit payload.city: {c0!r}")

        if n == 0:
            problems.append(f"{city}: zero chunks for filter (invisible or missing ingest)")
        elif n < 0:
            problems.append(f"{city}: count failed")
        elif not hits:
            problems.append(f"{city}: landmark probe returned 0 hits (filter/embed mismatch?)")

    print()
    if problems:
        print("ISSUES:")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("OK: all target cities have data and respond to landmark probes.")


if __name__ == "__main__":
    main()
