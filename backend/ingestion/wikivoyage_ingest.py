"""
Fetch Wikivoyage pages via MediaWiki API, chunk, embed, and upsert to Qdrant.

Usage from ``backend/`` (venv activated):

  python -m ingestion.wikivoyage_ingest --wipe-collection --preset central-south

From **repo root** (recommended — adds ``backend`` to path automatically):

  python ingest_wikivoyage.py --wipe-collection --preset central-south
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
import time
import uuid
import warnings

import httpx
import tiktoken

from app.config import settings
from app.rag import qdrant_store
from app.rag.embeddings import embed_texts_batched
from app.utils.normalization import canonical_city_name, normalize_city


def _ingest_payload_city_label(requested_title: str, resolved_wikivoyage_title: str) -> str:
    """
    Stable Qdrant ``city`` payload for this ingest.

    Wikivoyage titles may resolve to ``Granada (Spain)``, ``Granada (province)``, etc.
    For known Andalusian hubs we force a single canonical label so filters and
    verification never miss rows due to disambiguation strings.
    """
    label = canonical_city_name(resolved_wikivoyage_title)
    req = normalize_city(requested_title.split("(", 1)[0].strip())
    res = normalize_city(resolved_wikivoyage_title.split("(", 1)[0].strip())
    if req == "granada" or res == "granada":
        return "Granada"
    if res.startswith("granada ") or res.endswith(" granada"):
        return "Granada"
    if "province of granada" in res or res == "province of granada":
        return "Granada"
    return label

logger = logging.getLogger(__name__)

# Stable namespace for uuid5 chunk ids (deterministic re-ingest).
_CHUNK_ID_NAMESPACE = uuid.UUID("a3bbcec6-f9bb-4b8a-9c8d-2e6f1b0d7e2a")

try:
    from ingestion.spain_cities_central_south import CENTRAL_SOUTH_SPAIN_WIKIVOYAGE
except ImportError:
    CENTRAL_SOUTH_SPAIN_WIKIVOYAGE = []

WIKIVOYAGE_API = "https://en.wikivoyage.org/w/api.php"
ENC = tiktoken.get_encoding("cl100k_base")

# OpenAI embedding batch size; Wikivoyage polite delay between page fetches (seconds)
DEFAULT_EMBED_BATCH = 96
PAGE_FETCH_DELAY_SEC = 0.35
# Below this size, try the next title candidate (disambiguation / stub pages).
MIN_WIKIVOYAGE_BODY_CHARS = 400


def clean_wikitext(raw: str) -> str:
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = re.sub(r"\{\{[^}]*\}\}", " ", raw)
    raw = re.sub(r"\[\[([^]|]+)\|([^]]+)\]\]", r"\2", raw)
    raw = re.sub(r"\[\[([^]]+)\]\]", r"\1", raw)
    raw = re.sub(r"'''?([^']+)'''?", r"\1", raw)
    raw = re.sub(r"==+\s*([^=]+)\s*==+", r"\n\1.\n", raw)
    raw = re.sub(r"\s+", " ", raw)
    return raw.strip()


def fetch_page(title: str) -> str | None:
    out = fetch_page_with_canonical_title(title)
    return out[1] if out else None


def fetch_page_with_canonical_title(title: str) -> tuple[str, str] | None:
    """
    Fetch wikitext and the **resolved** page title (after redirects).

    Always use the resolved title for `page_title` (Wikivoyage URL). The stored payload
    `city` is a canonical ASCII label from ``canonical_city_name`` (see ``ingest_city``).
    """
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "revisions",
        "rvprop": "content",
        "rvslots": "main",
        "redirects": "1",
    }
    headers = {
        "User-Agent": settings.wikivoyage_user_agent,
        "Api-User-Agent": settings.wikivoyage_user_agent,
    }
    r = httpx.get(WIKIVOYAGE_API, params=params, headers=headers, timeout=60.0)
    r.raise_for_status()
    data = r.json()
    pages = data.get("query", {}).get("pages", {})
    for _pid, page in pages.items():
        if page.get("missing"):
            continue
        canonical = str(page.get("title") or title).strip()
        revs = page.get("revisions") or []
        if not revs:
            continue
        rev = revs[0]
        if "slots" in rev:
            slot = rev.get("slots", {}).get("main", {})
            content = slot.get("*") if isinstance(slot, dict) else None
        else:
            content = rev.get("*")
        if content:
            return (canonical, content)
    return None


def _candidate_page_titles(primary: str) -> list[str]:
    """Try plain title first, then common Wikivoyage disambiguators (e.g. Toledo (Spain))."""
    p = (primary or "").strip()
    if not p:
        return []
    seen: set[str] = set()
    out: list[str] = []

    def add(t: str) -> None:
        if t and t not in seen:
            seen.add(t)
            out.append(t)

    add(p)
    if "(" not in p:
        for suf in (
            " (Spain)",
            " (Province)",
            " (Castile-La Mancha)",
            " (Castilla-La Mancha)",
            " (Andalusia)",
        ):
            add(f"{p}{suf}")
    return out


def _is_stub_or_disambiguation(raw: str) -> bool:
    if len((raw or "").strip()) < MIN_WIKIVOYAGE_BODY_CHARS:
        return True
    low = raw.lower()
    if "{{disambiguation" in low or "{{disambig" in low:
        return True
    return False


def fetch_page_best_effort(requested_title: str) -> tuple[str, str] | None:
    """
    Walk title candidates until we get non-trivial article content (not a disambiguation stub).
    """
    for title in _candidate_page_titles(requested_title):
        got = fetch_page_with_canonical_title(title)
        if not got:
            continue
        canonical, raw = got
        if _is_stub_or_disambiguation(raw):
            print(
                f"SKIP | thin/disambig | tried={title!r} resolved={canonical!r} chars={len(raw)}",
                file=sys.stderr,
            )
            continue
        return (canonical, raw)
    return None


def deterministic_chunk_ids(city_label: str, parts: list[str]) -> list[str]:
    """One id per chunk: uuid5 over normalized city + index + sha256(text)."""
    out: list[str] = []
    ck = normalize_city(city_label)
    for i, text in enumerate(parts):
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        out.append(str(uuid.uuid5(_CHUNK_ID_NAMESPACE, f"{ck}|{i}|{h}")))
    return out


def chunk_text(text: str, max_tokens: int = 512, overlap: int = 64) -> list[str]:
    tokens = ENC.encode(text)
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(ENC.decode(chunk_tokens))
        if end >= len(tokens):
            break
        start = end - overlap
    return [c for c in chunks if c.strip()]


def ingest_city(
    city: str,
    country: str = "Spain",
    topic: str = "travel",
    *,
    replace_existing: bool = True,
    embed_batch_size: int = DEFAULT_EMBED_BATCH,
    strict_landmarks: bool = False,
) -> int:
    """
    Ingest one Wikivoyage page title. If replace_existing, delete prior vectors for this city+source.
    """
    time.sleep(PAGE_FETCH_DELAY_SEC)
    fetched = fetch_page_best_effort(city)
    if not fetched:
        msg = f"No Wikivoyage content for requested title={city!r}"
        print(msg, file=sys.stderr)
        if strict_landmarks:
            raise RuntimeError(msg)
        return 0
    canonical_title, raw = fetched
    city_label = _ingest_payload_city_label(city, canonical_title)
    logger.info(
        "INGEST | requested=%r | resolved_title=%r | city_payload=%r | raw_chars=%d",
        city,
        canonical_title,
        city_label,
        len(raw or ""),
    )
    print(
        f"FETCH | title_requested={city!r} | wikivoyage_title={canonical_title!r} | "
        f"city_field={city_label!r}",
        file=sys.stderr,
    )
    cleaned = clean_wikitext(raw)
    parts = chunk_text(cleaned)
    if not parts:
        msg = f"No chunks after tokenize for {city!r} (title={canonical_title!r})"
        print(msg, file=sys.stderr)
        if strict_landmarks:
            raise RuntimeError(msg)
        return 0
    if replace_existing:
        qdrant_store.delete_chunks_for_city_variants(city, source="Wikivoyage")
        qdrant_store.delete_chunks_for_city_variants(canonical_title, source="Wikivoyage")
        qdrant_store.delete_chunks_for_city_variants(city_label, source="Wikivoyage")
    # `city`: canonical label for filters; `page_title`: exact Wikivoyage title for URLs/citations.
    metadatas = [
        {
            "city": city_label,
            "country": country,
            "topic": topic,
            "license": "CC BY-SA 4.0",
            "source": "Wikivoyage",
            "page_title": canonical_title,
        }
        for _ in parts
    ]
    ids = deterministic_chunk_ids(city_label, parts)
    for i, m in enumerate(metadatas):
        if m.get("city") != city_label or m.get("page_title") != canonical_title:
            raise ValueError(
                f"Ingest metadata mismatch for {city!r}: city={city_label!r} page_title={canonical_title!r} "
                f"got {m!r}"
            )
        if m.get("country") != country:
            raise ValueError(f"Ingest country mismatch chunk {i}: {m.get('country')!r} vs {country!r}")
    vectors = embed_texts_batched(parts, batch_size=embed_batch_size)
    qdrant_store.upsert_chunk_batch(parts, metadatas, ids, vectors)
    return len(parts)


def main() -> None:
    if settings.dev_fake_embeddings:
        print(
            "WARNING: DEV_FAKE_EMBEDDINGS=true — embeddings are not semantic; use only to test the pipeline.",
            file=sys.stderr,
        )
    p = argparse.ArgumentParser()
    p.add_argument(
        "--cities",
        nargs="*",
        default=None,
        help="Wikivoyage page titles to ingest",
    )
    p.add_argument(
        "--preset",
        choices=["central-south"],
        default=None,
        help="Use bundled city list (Central/Southern Spain)",
    )
    p.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a text file with one city (page title) per line",
    )
    p.add_argument(
        "--limit-cities",
        type=int,
        default=None,
        help="Only process the first N cities (debug)",
    )
    p.add_argument(
        "--no-replace",
        action="store_true",
        help="Do not delete existing vectors for each city before upsert (may duplicate)",
    )
    p.add_argument(
        "--embed-batch",
        type=int,
        default=DEFAULT_EMBED_BATCH,
        help="Max chunk batch size per OpenAI embeddings call",
    )
    p.add_argument(
        "--wipe-collection",
        action="store_true",
        help="Delete the entire Qdrant collection before ingesting (full resync; destructive)",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Fail the run if any city yields zero chunks or missing page (audits landmark ingest)",
    )
    args = p.parse_args()

    if args.wipe_collection:
        print("Wiping Qdrant collection (all vectors removed)...", file=sys.stderr)
        qdrant_store.wipe_collection()

    cities: list[str] = []
    if args.file:
        from pathlib import Path

        raw_lines = Path(args.file).read_text(encoding="utf-8").splitlines()
        cities.extend(line.strip() for line in raw_lines if line.strip())
    if args.preset == "central-south":
        cities.extend(CENTRAL_SOUTH_SPAIN_WIKIVOYAGE)
    if args.cities:
        cities.extend(args.cities)
    if not cities:
        cities = ["Barcelona", "Madrid", "Seville", "Granada"]

    # Dedupe preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for c in cities:
        if c not in seen:
            seen.add(c)
            deduped.append(c)
    cities = deduped

    if args.limit_cities is not None:
        cities = cities[: max(0, args.limit_cities)]

    replace = not args.no_replace
    total = 0
    for city in cities:
        n = ingest_city(
            city,
            replace_existing=replace,
            embed_batch_size=args.embed_batch,
            strict_landmarks=args.strict,
        )
        display = canonical_city_name(city) or city.strip()
        print(f"Successfully ingested {n} chunks for {display}")
        if n == 0:
            warnings.warn(
                f"No chunks ingested for city {city!r} — check Wikivoyage title and API response.",
                UserWarning,
                stacklevel=1,
            )
        total += n
        if args.strict and n == 0:
            raise RuntimeError(f"--strict: no chunks ingested for {city!r}")
    print(f"Total chunks: {total}")


if __name__ == "__main__":
    main()
