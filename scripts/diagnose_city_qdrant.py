"""
Print the first N Qdrant points for a logical city (payload.city + page_title).

Run from repo root (venv activated):

  python scripts/diagnose_city_qdrant.py Granada
  python scripts/diagnose_city_qdrant.py Granada --limit 10 --source Wikivoyage
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.rag.qdrant_store import sample_city_chunks_payload  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Sample Qdrant payloads for a city label.")
    p.add_argument("city", nargs="?", default="Granada", help="Logical city name (e.g. Granada)")
    p.add_argument("--limit", type=int, default=5, help="Max points to print")
    p.add_argument(
        "--source",
        default="Wikivoyage",
        help='Filter by payload.source (use "" for no filter)',
    )
    args = p.parse_args()
    src = args.source.strip() if args.source else None
    rows = sample_city_chunks_payload(args.city, limit=max(1, args.limit), source=src)
    if not rows:
        print(
            json.dumps(
                {
                    "city_query": args.city,
                    "limit": args.limit,
                    "source_filter": src,
                    "rows": [],
                    "hint": "No points matched — check ingest, collection name, or legacy city spellings.",
                },
                indent=2,
            )
        )
        raise SystemExit(1)
    for i, row in enumerate(rows, 1):
        print(f"{i}. city={row.get('city')!r}  page_title={row.get('page_title')!r}")
        print(f"   point_id={row.get('point_id')}  chunk_id={row.get('chunk_id')!r}")


if __name__ == "__main__":
    main()
