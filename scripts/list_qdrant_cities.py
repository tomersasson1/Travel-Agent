"""
Print distinct payload.city values in the Qdrant collection (diagnostic).

  python scripts/list_qdrant_cities.py
  python scripts/list_qdrant_cities.py --limit 5000 --source Wikivoyage
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.rag.qdrant_store import list_distinct_payload_city_values  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--limit",
        type=int,
        default=20000,
        help="Max points to scan while collecting distinct cities",
    )
    p.add_argument(
        "--source",
        default="Wikivoyage",
        help='Filter by payload.source (use "" for all sources)',
    )
    p.add_argument(
        "--head",
        type=int,
        default=30,
        help="How many city names to print (sorted)",
    )
    args = p.parse_args()
    src = args.source.strip() if args.source else None
    cities = list_distinct_payload_city_values(max_points=max(100, args.limit), source=src)
    print(f"Distinct payload.city values ({len(cities)} unique, showing first {args.head}):\n")
    for c in cities[: max(1, args.head)]:
        print(f"  {c}")


if __name__ == "__main__":
    main()
