"""
Tool implementations: weather (Open-Meteo), distance (haversine), optional Google Places / Search.
"""

from __future__ import annotations

import math
from typing import Any

import httpx

from app.config import settings

# Open-Meteo is outbound HTTPS; WinError 10060 = connection timed out (firewall, proxy, or dead route).
# Qdrant is usually localhost — same symptom is rare unless QDRANT_URL points off-machine.
_OPEN_METEO_TIMEOUT = httpx.Timeout(connect=15.0, read=45.0, write=15.0, pool=10.0)
_OPEN_METEO_RETRIES = 3


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def tool_weather_forecast(lat: float, lon: float) -> dict[str, Any]:
    """
    Open-Meteo current forecast (next N days). Do not pass arbitrary past/future ranges —
    the forecast API returns 400 for invalid date windows and breaks clients that use raise_for_status.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,precipitation_sum",
        "timezone": "auto",
        "forecast_days": 14,
    }
    last_err: str | None = None
    for attempt in range(1, _OPEN_METEO_RETRIES + 1):
        try:
            r = httpx.get(url, params=params, timeout=_OPEN_METEO_TIMEOUT)
            if r.status_code != 200:
                return {"_error": f"open_meteo_{r.status_code}", "daily": {}}
            return r.json()
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError, OSError) as e:
            last_err = str(e)
            if attempt < _OPEN_METEO_RETRIES:
                continue
        except Exception as e:
            return {"_error": str(e), "daily": {}}
    err = last_err or "unknown"
    hint = ""
    if "10060" in err or "timed out" in err.lower() or "timeout" in err.lower():
        hint = (
            " Outbound HTTPS to api.open-meteo.com failed (firewall/VPN/proxy). "
            "This does not indicate Qdrant issues unless QDRANT_URL is remote."
        )
    return {"_error": err + hint, "daily": {}}


def tool_travel_time_estimate(
    lat1: float, lon1: float, lat2: float, lon2: float, mode: str = "walk"
) -> dict[str, Any]:
    """
    Rough travel time using average speeds (no external API).
    `drive` uses an intercity highway-style average (~90 km/h), not urban 25 km/h.
    """
    d_km = haversine_km(lat1, lon1, lat2, lon2)
    # walk ~5 km/h; drive long-distance ~90 km/h; transit ~20 km/h average
    speeds = {"walk": 5.0, "drive": 90.0, "transit": 20.0}
    kmh = speeds.get(mode, 20.0)
    hours = d_km / kmh if kmh else 0.0
    return {"distance_km": round(d_km, 2), "mode": mode, "estimated_minutes": int(hours * 60)}


def tool_places_text_search(query: str, lat: float | None = None, lon: float | None = None) -> dict[str, Any]:
    """Optional Google Places API (New) text search."""
    key = settings.google_places_api_key
    if not key:
        return {"error": "GOOGLE_PLACES_API_KEY not set", "results": []}
    url = "https://places.googleapis.com/v1/places:searchText"
    body: dict[str, Any] = {"textQuery": query}
    if lat is not None and lon is not None:
        body["locationBias"] = {
            "circle": {"center": {"latitude": lat, "longitude": lon}, "radius": 5000.0}
        }
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": key,
        "X-Goog-FieldMask": "places.displayName,places.formattedAddress,places.location",
    }
    r = httpx.post(url, json=body, headers=headers, timeout=30.0)
    r.raise_for_status()
    return r.json()


def tool_google_custom_search(query: str, num: int = 5) -> dict[str, Any]:
    """Optional Programmable Search Engine (JSON API). Returns snippets or error key."""
    key = (settings.google_custom_search_api_key or "").strip()
    cx = (settings.google_custom_search_engine_id or "").strip()
    if not key or not cx:
        return {"_error": "GOOGLE_CUSTOM_SEARCH_API_KEY / GOOGLE_CUSTOM_SEARCH_ENGINE_ID not set", "items": []}
    url = "https://www.googleapis.com/customsearch/v1"
    params = {"key": key, "cx": cx, "q": query, "num": min(max(num, 1), 10)}
    try:
        r = httpx.get(url, params=params, timeout=20.0)
        if r.status_code != 200:
            return {"_error": f"custom_search_{r.status_code}", "items": []}
        return r.json()
    except Exception as e:
        return {"_error": str(e), "items": []}


def tool_sports_events_guidance(
    cities: list[str],
    country: str = "Spain",
    month_hint: str = "",
    user_prompt: str = "",
) -> dict[str, Any]:
    """
    Static + optional web search for live sports schedules. Wikivoyage never has fixtures;
    we always return safe verification steps and a month placeholder (e.g. September 2026).
    """
    month = (month_hint or "").strip() or "your travel month"
    if "2026" in user_prompt.lower() or "september" in user_prompt.lower():
        month = "September 2026"
    summary = (
        f"Verify fixtures for {month} on official sites — La Liga (laliga.com), "
        f"RFEF (rfef.es), UEFA if applicable; basketball: Liga ACB (acb.com). "
        f"Cities: {', '.join(cities[:8])} ({country})."
    )
    web_note = ""
    items: list[dict[str, Any]] = []
    q = f"La Liga schedule {cities[0] if cities else 'Spain'} {month}"
    if "basketball" in user_prompt.lower() or "acb" in user_prompt.lower():
        q = f"Liga ACB schedule {cities[0] if cities else 'Spain'} {month}"
    raw = tool_google_custom_search(q, num=5)
    if raw.get("items"):
        items = raw["items"]
        titles = [it.get("title", "") for it in items[:3]]
        web_note = "Top search results: " + "; ".join(t for t in titles if t)
    elif raw.get("_error"):
        web_note = (
            "Optional Google Search not configured or failed — "
            "check league sites manually. "
            f"({raw.get('_error')})"
        )
    return {
        "summary": summary,
        "month_placeholder": month,
        "web_note": web_note,
        "search_items": items,
    }
