"""
Shared city normalization for ingestion payloads and retrieval filters.

Single source of truth for Qdrant ``city`` payloads: ``canonical_city_name`` produces a
stable ASCII **Title Case** label (accents stripped, disambiguators removed) so filters
and verification align with planner / LLM output.
"""

from __future__ import annotations

import re
import unicodedata

# Optional extra regex passes after trailing-(...) stripping (unusual Wikivoyage spellings).
_CITY_PAREN_SUFFIXES: tuple[str, ...] = (
    r"\s*\(Spain\)",
    r"\s*\(Spain,\s*Europe\)",
    r"\s*\(Europe\)",
    r"\s*\(Province\)",
    r"\s*\(province\)",
    r"\s*\(city\)",
    r"\s*\(City\)",
    r"\s*\(region\)",
    r"\s*\(Region\)",
    r"\s*\(Andalusia\)",
    r"\s*\(Castile-La Mancha\)",
    r"\s*\(Castilla-La Mancha\)",
    r"\s*\(Community of Madrid\)",
    r"\s*\(autonomous community\)",
)


def _strip_trailing_parenthetical_segments(name: str) -> str:
    """
    Remove Wikivoyage-style trailing disambiguators: ``Granada (Spain)``, ``Toledo (city)``.
    Strips repeatedly so stacked suffixes like ``Foo (Spain) (Europe)`` collapse to ``Foo``.
    """
    base = (name or "").strip()
    if not base:
        return ""
    while True:
        stripped = re.sub(r"\s*\([^)]*\)\s*$", "", base).strip()
        if stripped == base:
            break
        base = stripped
    return base


def normalize_city(name: str) -> str:
    """
    Lowercase ASCII fold: strip accents, trim, collapse whitespace.

    Used as a **matching key** (not for display). Examples:
    - 'Córdoba' -> 'cordoba'
    - '  Granada (Spain) ' -> 'granada (spain)'  # parens kept unless you use :func:`canonical_city_name`
    """
    s = unicodedata.normalize("NFKD", (name or "").strip())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def title_case_ascii_words(s: str) -> str:
    """ASCII-fold then title-case each whitespace-delimited token."""
    folded = unicodedata.normalize("NFKD", (s or "").strip())
    ascii_only = "".join(c if not unicodedata.combining(c) else "" for c in folded)
    words = re.split(r"\s+", ascii_only.strip())
    if not words:
        return ""
    return " ".join(w.title() for w in words if w)


def canonical_city_name(name: str) -> str:
    """
    Canonical **display / payload** city string for Qdrant and matching.

    - Strips accents (Córdoba -> Cordoba)
    - Normalizes casing (TOLEDO -> Toledo)
    - Removes trailing parenthetical disambiguators: ``(Spain)``, ``(city)``, ``(Province)``, etc.

    Use this everywhere a city label must align: ingestion, retrieval filters, verification.
    """
    raw = (name or "").strip()
    if not raw:
        return ""
    # Prefer text before first '(' when the title looks like "City (Country)" — avoids odd nested cases.
    if "(" in raw:
        head = raw.split("(", 1)[0].strip()
        if head:
            raw = head
    base = _strip_trailing_parenthetical_segments(raw)
    for pat in _CITY_PAREN_SUFFIXES:
        base = re.sub(pat, "", base, flags=re.IGNORECASE).strip()
    base = re.sub(r"\s+", " ", base).strip()
    return title_case_ascii_words(base)


def preferred_english_city_label(name: str) -> str:
    """
    Map common local spellings to the English Wikivoyage / Qdrant label used in this project.

    Ingestion stores EN page titles (e.g. ``Seville``); the model may output ``Sevilla``.
    """
    raw = (name or "").strip()
    if not raw:
        return ""
    key = normalize_city(raw.split("(", 1)[0].strip())
    _EN_LABEL: dict[str, str] = {
        "sevilla": "Seville",
        "seville": "Seville",
    }
    if key in _EN_LABEL:
        return _EN_LABEL[key]
    return canonical_city_name(raw)


def canonical_city_label(wikivoyage_title: str) -> str:
    """
    Backward-compatible alias for :func:`canonical_city_name` (same behavior).

    Payload value for Qdrant ``city`` when derived from a Wikivoyage page title.
    """
    return canonical_city_name(wikivoyage_title)
