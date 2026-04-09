"""
Wipe the Qdrant vector collection entirely (destructive), then recreate an empty collection.

Run from the repository root with the backend virtualenv activated:

  python scripts/reset_db.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.rag import qdrant_store  # noqa: E402


def main() -> None:
    qdrant_store.wipe_collection()
    print("Qdrant collection wiped and recreated (empty).")


if __name__ == "__main__":
    main()
