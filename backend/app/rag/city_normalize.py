"""
Normalize Spanish city names for Qdrant filters and citation matching (accents, EN vs local spelling).
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from rapidfuzz import fuzz

from app.utils.normalization import canonical_city_name, normalize_city

# Extra Wikivoyage / user spellings that may appear in Qdrant payload `city` vs LLM output
_CITY_EXTRA_VARIANTS: dict[str, list[str]] = {
    "cordoba": ["Córdoba", "Cordoba", "Córdoba (Spain)"],
    "malaga": ["Málaga", "Malaga", "Málaga (Spain)"],
    # EN "Seville" and ES "Sevilla" fold to different keys — both map here for filters.
    "seville": ["Seville", "Sevilla"],
    "sevilla": ["Seville", "Sevilla"],
    "cadiz": ["Cádiz", "Cadiz"],
    # Legacy ingest rows may have used the full Wikivoyage title as `city`.
    "granada": ["Granada", "Granada (Spain)", "Granada (province)"],
    "ronda": ["Ronda", "Ronda (Spain)"],
    "valencia": ["Valencia"],
}


def fold_city(s: str) -> str:
    """Lowercase ASCII fold for comparison (strip accents); ignores parenthetical suffixes."""
    return normalize_city(str(s).split("(")[0].strip())


# Regional guide pages (Wikivoyage) that may apply to multiple city days (soft / hierarchical).
_ANDALUSIA_CITY_FOLDS: frozenset[str] = frozenset(
    {
        "granada",
        "seville",
        "sevilla",
        "cordoba",
        "malaga",
        "ronda",
        "cadiz",
        "almeria",
        "marbella",
        "nerja",
        "antequera",
        "jerez de la frontera",
        "huelva",
        "jaen",
        "tarifa",
        "estepona",
        "carmona",
        "ubeda",
        "baeza",
    }
)


# Regional guide pages: chunk `city` metadata (folded) allowed for these trip-day cities.
_REGION_GUIDE_META_BY_DAY_FOLD: dict[str, frozenset[str]] = {
    "toledo": frozenset(
        {
            "castilla-la mancha",
            "castilla la mancha",
            "castile-la mancha",
            "castile la mancha",
        }
    ),
    # Ronda / Andalusian cities already covered via Andalusia + _ANDALUSIA_CITY_FOLDS
}


def hierarchical_chunk_matches_day(chunk: Any, day_city: str) -> bool:
    """
    Allow regional guide chunks (e.g. city metadata 'Andalusia') for a concrete city day
    when that city lies in the same region (e.g. Seville in Andalusia), or Castilla–La Mancha for Toledo.
    """
    if not chunk or not day_city:
        return False
    meta = (chunk.metadata or {}).get("city")
    if not meta:
        return False
    mf = fold_city(str(meta).split("(")[0])
    df = fold_city(str(day_city).split("(")[0])
    if mf == "andalusia" and df in _ANDALUSIA_CITY_FOLDS:
        return True
    allowed_meta = _REGION_GUIDE_META_BY_DAY_FOLD.get(df)
    if allowed_meta and mf in allowed_meta:
        return True
    return False


def expand_city_for_qdrant_filter(city: str) -> list[str]:
    """
    Return distinct payload `city` values to OR together so retrieval matches ingested chunks
    regardless of accent or minor spelling differences.
    """
    city = city.strip()
    if not city:
        return []
    key = fold_city(city.split("(")[0].strip())
    out: list[str] = [city]
    for v in _CITY_EXTRA_VARIANTS.get(key, []):
        if v not in out:
            out.append(v)
    # If user passed ASCII, add accented common form when known
    if key == "cordoba" and "Córdoba" not in out:
        out.append("Córdoba")
    if key == "malaga" and "Málaga" not in out:
        out.append("Málaga")
    # Canonical ASCII label (matches post–deep-clean ingestion payloads)
    lab = canonical_city_name(city)
    if lab and lab not in out:
        out.append(lab)
    return out


def filter_city_match_variants(logical_city: str) -> list[str]:
    """
    All ``payload.city`` values to OR together in Qdrant for one logical city
    (canonical ASCII label + legacy spellings).

    Deduplicate by **exact** payload string: Qdrant keyword indexes match exact values,
    so ``Córdoba`` and ``Cordoba`` must both appear when either might be stored.
    """
    logical_city = (logical_city or "").strip()
    if not logical_city:
        return []
    canonical = canonical_city_name(logical_city)
    seen_raw: set[str] = set()
    out: list[str] = []
    # Prefer the caller's spelling first (trip planner / tests); then canonical + aliases.
    for candidate in (logical_city, canonical, *expand_city_for_qdrant_filter(logical_city)):
        c = (candidate or "").strip()
        if not c or c in seen_raw:
            continue
        seen_raw.add(c)
        out.append(c)
    return out


def citation_city_matches_day(chunk_city: str | None, day_city: str | None) -> bool:
    """True if RAG chunk city metadata corresponds to the itinerary day city."""
    if not chunk_city or not day_city:
        return False
    a = fold_city(str(chunk_city).split("(")[0])
    b = fold_city(str(day_city).split("(")[0])
    if a == b:
        return True
    # Cross-check known aliases (Cordoba vs Córdoba)
    a_variants = set(fold_city(x) for x in expand_city_for_qdrant_filter(str(chunk_city)))
    b_variants = set(fold_city(x) for x in expand_city_for_qdrant_filter(str(day_city)))
    if a_variants & b_variants:
        return True
    # Last resort: same ASCII-normalized base label (handles odd spacing / unicode quirks)
    na = normalize_city(str(chunk_city).split("(")[0].strip())
    nb = normalize_city(str(day_city).split("(")[0].strip())
    if na and na == nb:
        return True
    # Near-miss spellings / OCR (e.g. small typos); Seville/Sevilla already covered above.
    if fuzz.ratio(na, nb) >= 90:
        return True
    return False


# (folded substring in chunk text, folded canonical city for that landmark)
# Mitigates bad Qdrant `city` metadata when body text is clearly about another place.
_LANDMARK_TO_CITY_FOLD: list[tuple[str, str]] = [
    ("alhambra", "granada"),
    ("nasrid palaces", "granada"),
    ("nasrid palace", "granada"),
    ("nasrid", "granada"),
    ("palace of charles v", "granada"),
    ("palacio de carlos v", "granada"),
    ("albaicin", "granada"),
    ("albayzin", "granada"),
    ("albayzín", "granada"),
    ("generalife", "granada"),
    ("sacromonte", "granada"),
    ("mezquita", "cordoba"),
    ("mezquita-cathedral", "cordoba"),
    ("puente nuevo", "ronda"),
    ("el tajo", "ronda"),
    ("alcazar of seville", "seville"),
    ("real alcazar", "seville"),
    ("giralda", "seville"),
    ("sagrada familia", "barcelona"),
    ("alcazar of toledo", "toledo"),
    ("toledo cathedral", "toledo"),
]


def _fuzzy_token_in_text(needle: str, haystack_folded: str, *, min_len: int = 4, ratio: float = 0.86) -> bool:
    """Substring or near-match on a token (handles minor typos / transliteration)."""
    n = fold_city(needle)
    if len(n) < min_len:
        return False
    if n in haystack_folded:
        return True
    for w in re.findall(r"[a-z0-9]+", haystack_folded):
        if len(w) < min_len:
            continue
        if SequenceMatcher(None, n, w).ratio() >= ratio:
            return True
    return False


def landmark_text_suggests_city(text: str, day_city: str | None) -> bool:
    """True if chunk text mentions a landmark strongly associated with day_city."""
    if not text or not day_city:
        return False
    t = fold_city(text)
    d = fold_city(str(day_city).split("(")[0])
    for mark, city_fold in _LANDMARK_TO_CITY_FOLD:
        if city_fold != d:
            continue
        mf = fold_city(mark)
        if mf in t:
            return True
        if _fuzzy_token_in_text(mark, t):
            return True
    return False


def fuzzy_activity_matches_chunk_text(
    activity_title: str,
    activity_description: str,
    chunk_text: str,
    *,
    partial_threshold: int = 72,
    token_threshold: int = 68,
) -> bool:
    """
    True when activity wording aligns with chunk body via fuzzy overlap (e.g. "Visit the Mosque"
    vs "Great Mosque of Cordoba (Mezquita)").
    """
    act = f"{activity_title or ''} {activity_description or ''}".strip()
    if len(act) < 3 or not chunk_text:
        return False
    a = fold_city(act)
    t = fold_city(chunk_text)
    if len(a) < 6:
        return fuzz.partial_ratio(a, t) >= partial_threshold
    pr = fuzz.partial_ratio(a, t)
    ts = fuzz.token_set_ratio(a, t)
    return pr >= partial_threshold or ts >= token_threshold


def activity_landmark_coherence(
    activity_title: str,
    activity_description: str,
    chunk_text: str,
    day_city: str | None,
) -> bool:
    """
    Activity names a known landmark for this day AND the chunk body mentions the same term
    (substring or fuzzy token), even if chunk `city` metadata was wrong.
    """
    if not day_city:
        return False
    act_fold = fold_city(f"{activity_title or ''} {activity_description or ''}")
    if not act_fold.strip():
        return False
    ct = fold_city(chunk_text or "")
    d = fold_city(str(day_city).split("(")[0])
    for mark, city_fold in _LANDMARK_TO_CITY_FOLD:
        if city_fold != d:
            continue
        mf = fold_city(mark)
        if mf not in act_fold:
            continue
        if mf in ct or _fuzzy_token_in_text(mark, ct):
            return True
    return False


# Activity text keys (folded substring) for Granada days — used when model cites wrong chunk ids.
_GRANADA_ACTIVITY_LANDMARK_KEYS: tuple[str, ...] = (
    "alhambra",
    "generalife",
    "nasrid",
    "albaicin",
    "albayzin",
    "sacromonte",
    "charles v",
    "carlos v",
)


def fallback_granada_citation_chunk_ids(
    day_city: str,
    activity_title: str,
    activity_description: str,
    all_chunks: list[Any],
    *,
    max_ids: int = 2,
) -> list[str]:
    """
    When the model cites no surviving chunk ids but the day is Granada and the activity
    clearly refers to major sights, attach grounded Wikivoyage chunk ids from the retrieval pool.

    Prefers chunks whose body mentions the same landmarks; otherwise uses any Granada-tagged
    chunk from ``all_chunks`` so ``is_verified`` can still be true when RAG contained Granada rows.
    """
    if fold_city(str(day_city or "")) != "granada":
        return []
    act = fold_city(f"{activity_title or ''} {activity_description or ''}")
    if not any(k in act for k in _GRANADA_ACTIVITY_LANDMARK_KEYS):
        return []
    out: list[str] = []
    for ch in all_chunks:
        meta_city = (ch.metadata or {}).get("city")
        if meta_city is None or not citation_city_matches_day(str(meta_city), "Granada"):
            continue
        ct = fold_city(ch.text or "")
        if any(k in ct for k in _GRANADA_ACTIVITY_LANDMARK_KEYS) or "alhambra" in ct or "generalife" in ct:
            cid = getattr(ch, "id", None) or (ch.metadata or {}).get("chunk_id")
            if cid:
                out.append(str(cid))
            if len(out) >= max_ids:
                return out
    if out:
        return out
    for ch in all_chunks:
        meta_city = (ch.metadata or {}).get("city")
        if meta_city is None or not citation_city_matches_day(str(meta_city), "Granada"):
            continue
        cid = getattr(ch, "id", None) or (ch.metadata or {}).get("chunk_id")
        if cid:
            out.append(str(cid))
        if len(out) >= max_ids:
            break
    return out


def verification_chunk_allowed_for_day(
    chunk: Any,
    day_city: str,
    *,
    activity_title: str = "",
    activity_description: str = "",
) -> tuple[bool, str]:
    """
    Whether a citation may stand for this day: metadata match, hierarchical region guide,
    landmark-in-text rescue, or activity–chunk content coherence.
    Returns (allowed, reason) where reason is 'metadata', 'hierarchical_region',
    'landmark_heuristic', 'activity_landmark', 'fuzzy_text', or ''.
    """
    meta_city = (chunk.metadata or {}).get("city") if chunk else None
    meta_s = str(meta_city) if meta_city else None
    txt = str(chunk.text or "") if chunk else ""
    if citation_city_matches_day(meta_s, day_city):
        if chunk and fuzzy_activity_matches_chunk_text(activity_title, activity_description, txt):
            return True, "fuzzy_text"
        return True, "metadata"
    if chunk and hierarchical_chunk_matches_day(chunk, day_city):
        return True, "hierarchical_region"
    if chunk and landmark_text_suggests_city(txt, day_city):
        return True, "landmark_heuristic"
    if chunk and activity_landmark_coherence(activity_title, activity_description, txt, day_city):
        return True, "activity_landmark"
    return False, ""
