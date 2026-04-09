"""
Parse activity time_window strings for chronological ordering.
"""

from __future__ import annotations

import re

from app.models.schemas import Activity

_BUCKET_START_MIN: dict[str, int] = {
    "early morning": 6 * 60,
    "early-morning": 6 * 60,
    "morning": 9 * 60,
    "midday": 11 * 60,
    "noon": 12 * 60,
    "lunch": 12 * 60,
    "afternoon": 14 * 60,
    "late afternoon": 16 * 60,
    "evening": 18 * 60,
    "night": 20 * 60,
    "late night": 22 * 60,
}

_TIME_RE = re.compile(
    r"(?<!\d)(\d{1,2})(?::(\d{2}))?\s*(?:[–\-—]|to|until|till)\s*(\d{1,2})(?::(\d{2}))?\s*(?:am|pm)?",
    re.I,
)
_SINGLE_RE = re.compile(
    r"(?<!\d)(\d{1,2})(?::(\d{2}))?\s*(am|pm)(?!\w)|(?<!\d)(\d{1,2}):(\d{2})(?!\s*(?:am|pm))",
    re.I,
)


def _clamp_hour(h: int) -> int:
    return max(0, min(h, 23))


def _parse_hm(h: int, m: int, ampm: str | None) -> tuple[int, int]:
    h = _clamp_hour(h)
    m = max(0, min(m, 59))
    if ampm:
        ap = ampm.lower()
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
    return h, m


def parse_start_minutes(time_window: str) -> int | None:
    """Return minutes since midnight for sortable start, or None if unknown."""
    if not time_window or not str(time_window).strip():
        return None
    s = str(time_window).strip().lower()

    for phrase, mins in _BUCKET_START_MIN.items():
        if phrase in s:
            return mins

    m = _TIME_RE.search(s)
    if m:
        h1, m1, _, _ = m.group(1), m.group(2), m.group(3), m.group(4)
        hour = int(h1)
        minute = int(m1) if m1 else 0
        # Heuristic: bare 1–11 without am/pm treated as 24h morning
        if hour <= 23:
            return hour * 60 + minute

    m = _SINGLE_RE.search(s)
    if m:
        if m.group(3):
            hour = int(m.group(1))
            minute = int(m.group(2) or 0)
            ampm = m.group(3)
            h, mm = _parse_hm(hour, minute, ampm)
            return h * 60 + mm
        hour = int(m.group(4))
        minute = int(m.group(5))
        return hour * 60 + minute

    bare = re.search(r"\b(\d{1,2}):(\d{2})\b", s)
    if bare:
        return int(bare.group(1)) * 60 + int(bare.group(2))

    bare_h = re.search(r"(?<!\d)(\d{1,2})\s*(am|pm)\b", s, re.I)
    if bare_h:
        h, mm = _parse_hm(int(bare_h.group(1)), 0, bare_h.group(2))
        return h * 60 + mm

    return None


def count_parseable_times(activities: list[Activity]) -> int:
    return sum(1 for a in activities if parse_start_minutes(a.time_window) is not None)


def sort_activities_chronologically(activities: list[Activity]) -> list[Activity]:
    """Stable sort by parsed start time; unknown times keep relative order (sort key 24*60)."""
    indexed = list(enumerate(activities))
    unknown = 24 * 60 + 1

    def key(item: tuple[int, Activity]) -> tuple[int, int]:
        i, a = item
        p = parse_start_minutes(a.time_window)
        return (p if p is not None else unknown, i)

    indexed.sort(key=key)
    return [a for _, a in indexed]


def all_coords_identical(activities: list[Activity]) -> bool:
    coords = [
        (a.lat, a.lon)
        for a in activities
        if a.lat is not None and a.lon is not None
    ]
    if len(coords) < 2:
        return False
    first = coords[0]
    return all(c == first for c in coords[1:])