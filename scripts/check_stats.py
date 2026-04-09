"""
Print Qdrant collection point count and payload.city breakdown (diagnostic).

Run from repo root with backend on PYTHONPATH / venv:

  python scripts/check_stats.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.config import settings  # noqa: E402
from app.rag import qdrant_store  # noqa: E402


def main() -> None:
    client = qdrant_store.get_client()
    name = qdrant_store.COLLECTION
    try:
        info = client.get_collection(collection_name=name)
    except Exception as e:
        print(f"ERROR: cannot read collection {name!r}: {e}", file=sys.stderr)
        print(f"  qdrant_url={settings.qdrant_url!r}", file=sys.stderr)
        raise SystemExit(1) from e

    total_reported = getattr(info, "points_count", None) or getattr(info, "vectors_count", None)
    print(f"Collection: {name}")
    print(f"Qdrant URL: {settings.qdrant_url}")
    print(f"Points (reported): {total_reported}")

    counts: Counter[str] = Counter()
    scanned = 0
    offset = None
    while True:
        res = client.scroll(
            collection_name=name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points, next_offset = res
        for p in points or []:
            pl = p.payload or {}
            c = pl.get("city")
            key = str(c) if c is not None else "(missing city)"
            counts[key] += 1
            scanned += 1
        offset = next_offset
        if offset is None:
            break

    print(f"Points (scrolled): {scanned}")
    if counts:
        print("Breakdown by payload.city:")
        for city, n in counts.most_common():
            print(f"  {n:6d}  {city!r}")
    else:
        print("No points in collection (or scroll returned nothing).")


if __name__ == "__main__":
    main()
