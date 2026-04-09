"""
Resolve city names to lat/lon with caching. Nominatim (default) or Google Places text search.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import unicodedata
from pathlib import Path

import httpx

from app.agent.tools import tool_places_text_search
from app.config import settings

logger = logging.getLogger(__name__)

_BACKEND = Path(__file__).resolve().parents[2]
_CACHE_DIR = _BACKEND / ".cache"
_CACHE_FILE = _CACHE_DIR / "city_coords.json"

FALLBACK_MADRID: tuple[float, float] = (40.4168, -3.7038)

# LLM / user variants → common Wikivoyage spelling (cache keys use normalized raw strings)
_CITY_ALIASES: dict[str, str] = {
    "cordoba": "Córdoba",
    "sevilla": "Seville",
    "cadiz": "Cádiz",
    "malaga": "Málaga",
}

_redis = None
_file_cache: dict[str, tuple[float, float]] | None = None
_nominatim_lock = threading.Lock()
_last_nominatim_ts = 0.0


def _get_redis():
    global _redis
    if not settings.redis_url:
        return None
    if _redis is None:
        import redis as redis_lib

        _redis = redis_lib.from_url(settings.redis_url, decode_responses=True)
    return _redis


def _normalize_key(city: str, country: str) -> str:
    c = city.strip().lower()
    c = unicodedata.normalize("NFKD", c)
    c = "".join(ch for ch in c if not unicodedata.combining(ch))
    if c in _CITY_ALIASES:
        c = _CITY_ALIASES[c].lower()
    return f"{c}|{country.strip().lower()}"


def _load_file_cache() -> dict[str, tuple[float, float]]:
    global _file_cache
    if _file_cache is not None:
        return _file_cache
    _file_cache = {}
    if _CACHE_FILE.is_file():
        try:
            raw = json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    _file_cache[k] = (float(v[0]), float(v[1]))
        except Exception as e:
            logger.warning("geocoding file cache load: %s", e)
    return _file_cache


def _save_file_cache(data: dict[str, tuple[float, float]]) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ser = {k: [lat, lon] for k, (lat, lon) in data.items()}
    _CACHE_FILE.write_text(json.dumps(ser, indent=0), encoding="utf-8")


def _cache_get(key: str) -> tuple[float, float] | None:
    r = _get_redis()
    if r:
        raw = r.get(f"geo:{key}")
        if raw:
            try:
                o = json.loads(raw)
                return float(o["lat"]), float(o["lon"])
            except Exception:
                return None
    return _load_file_cache().get(key)


def _cache_set(key: str, lat: float, lon: float) -> None:
    r = _get_redis()
    payload = json.dumps({"lat": lat, "lon": lon})
    if r:
        r.setex(f"geo:{key}", 60 * 60 * 24 * 30, payload)
        return
    data = _load_file_cache()
    data[key] = (lat, lon)
    _save_file_cache(data)


def _nominatim(city: str, country: str) -> tuple[float, float] | None:
    global _last_nominatim_ts
    q = f"{city}, {country}"
    url = "https://nominatim.openstreetmap.org/search"
    params = {"q": q, "format": "json", "limit": 1}
    headers = {"User-Agent": settings.nominatim_user_agent}
    with _nominatim_lock:
        now = time.time()
        wait = 1.05 - (now - _last_nominatim_ts)
        if wait > 0:
            time.sleep(wait)
        try:
            r = httpx.get(url, params=params, headers=headers, timeout=20.0)
            _last_nominatim_ts = time.time()
            if r.status_code != 200:
                logger.warning("Nominatim HTTP %s for %r", r.status_code, q)
                return None
            data = r.json()
            if not data:
                return None
            lat = float(data[0]["lat"])
            lon = float(data[0]["lon"])
            return lat, lon
        except Exception as e:
            logger.warning("Nominatim error for %r: %s", q, e)
            return None


def _google_places_center(city: str, country: str) -> tuple[float, float] | None:
    if not settings.google_places_api_key:
        return None
    query = f"{city} {country}"
    try:
        data = tool_places_text_search(query, None, None)
        places = data.get("places") if isinstance(data, dict) else None
        if not places:
            return None
        loc = places[0].get("location") or {}
        lat = loc.get("latitude")
        lon = loc.get("longitude")
        if lat is None or lon is None:
            return None
        return float(lat), float(lon)
    except Exception as e:
        logger.warning("Google Places geocode %r: %s", query, e)
        return None


def resolve_city_lat_lon(
    city: str,
    country: str = "Spain",
) -> tuple[float, float] | None:
    """
    Return (lat, lon) for planner tools and activity coords. Cached; respects Nominatim rate limits.
    """
    if not city or not str(city).strip():
        return None
    city = str(city).strip()
    country = (country or "Spain").strip() or "Spain"
    key = _normalize_key(city, country)
    hit = _cache_get(key)
    if hit:
        return hit

    coords: tuple[float, float] | None = None
    provider = (settings.geocoding_provider or "nominatim").lower().strip()
    if provider == "google":
        coords = _google_places_center(city, country)
        if coords is None:
            coords = _nominatim(city, country)
    else:
        coords = _nominatim(city, country)
        if coords is None and settings.google_places_api_key:
            coords = _google_places_center(city, country)

    if coords:
        _cache_set(key, coords[0], coords[1])
        return coords
    return None
