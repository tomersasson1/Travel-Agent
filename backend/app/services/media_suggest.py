"""
Suggest a thumbnail URL for a place/activity query (Unsplash optional, else Wikimedia Commons).

Unsplash Search API: https://api.unsplash.com/search/photos
Auth: send Access Key as query param `client_id` and/or header `Authorization: Client-ID <key>`.
"""

from __future__ import annotations

import logging
import sys

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
UNSPLASH_SEARCH = "https://api.unsplash.com/search/photos"

UA = {"User-Agent": "TravelAgent/0.1 (local dev; image suggestions)"}

_missing_key_logged = False


def _log_media(msg: str) -> None:
    """Visible in the API terminal (uvicorn) without changing log levels."""
    print(f"[UNSPLASH_MEDIA] {msg}", flush=True, file=sys.stderr)


def _commons_thumb(query: str) -> tuple[str | None, str | None]:
    q = query.strip()[:120]
    if not q:
        return None, None
    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": q,
        "srnamespace": "6",
        "srlimit": "1",
    }
    try:
        with httpx.Client(timeout=8.0, headers=UA) as client:
            r = client.get(COMMONS_API, params=params)
            r.raise_for_status()
            data = r.json()
            hits = (data.get("query", {}) or {}).get("search", []) or []
            if not hits:
                logger.debug("commons: no search hits for %r", q)
                return None, None
            title = hits[0].get("title") or ""
            if not title.startswith("File:"):
                title = f"File:{title}"
            r2 = client.get(
                COMMONS_API,
                params={
                    "action": "query",
                    "format": "json",
                    "titles": title,
                    "prop": "imageinfo",
                    "iiprop": "url|thumburl",
                    "iiurlwidth": "640",
                },
            )
            r2.raise_for_status()
            pages = (r2.json().get("query", {}) or {}).get("pages", {})
            for _pid, page in pages.items():
                ii = (page.get("imageinfo") or [{}])[0]
                thumb = ii.get("thumburl") or ii.get("url")
                if thumb:
                    return str(thumb), title
    except Exception as e:
        logger.warning("commons suggest failed: %s", e)
        _log_media(f"Wikimedia Commons error: {e!r}")
    return None, None


def _unsplash_thumb(query: str) -> tuple[str | None, str | None]:
    global _missing_key_logged
    key = (settings.unsplash_access_key or "").strip()
    if not key:
        if not _missing_key_logged:
            _missing_key_logged = True
            _log_media(
                "No API key: set UNSPLASH_ACCESS_KEY (or UNSPLASH_CLIENT_ID) in project root "
                ".env or backend/.env, then restart the FastAPI server."
            )
        return None, None
    q = query.strip()[:100]
    if not q:
        return None, None
    # Unsplash documents both `client_id` query param and Authorization header; send both.
    params: dict[str, str | int] = {
        "query": q,
        "per_page": 1,
        "orientation": "landscape",
        "client_id": key,
    }
    headers = {**UA, "Authorization": f"Client-ID {key}"}
    try:
        with httpx.Client(timeout=12.0, headers=headers) as client:
            r = client.get(UNSPLASH_SEARCH, params=params)
            body_preview = (r.text or "")[:600]
            if r.status_code != 200:
                logger.warning(
                    "Unsplash HTTP %s for query=%r body=%s",
                    r.status_code,
                    q,
                    body_preview,
                )
                _log_media(
                    f"Unsplash search FAILED: HTTP {r.status_code} — {body_preview}"
                )
                return None, None
            data = r.json()
            results = data.get("results") or []
            if not results:
                errs = data.get("errors")
                _log_media(
                    f"Unsplash empty results for query={q!r} errors={errs!r} total={data.get('total')}"
                )
                return None, None
            urls = results[0].get("urls") or {}
            u = urls.get("regular") or urls.get("small") or urls.get("thumb")
            if u:
                logger.debug("Unsplash OK query=%r url=%s", q, str(u)[:96])
                return (
                    str(u),
                    f"Unsplash: {results[0].get('description') or q}"[:200],
                )
            _log_media(f"Unsplash result had no urls for query={q!r}")
    except httpx.HTTPError as e:
        logger.warning("Unsplash request error: %s", e)
        _log_media(f"Unsplash HTTP error: {e!r}")
    except Exception as e:
        logger.warning("Unsplash unexpected error: %s", e)
        _log_media(f"Unsplash error: {e!r}")
    return None, None


def suggest_image_url(query: str) -> dict:
    """
    Return { url, attribution, provider } or url=None if nothing found.
    """
    q = (query or "").strip()
    if not q:
        return {"url": None, "attribution": None, "provider": None}
    url, attr = _unsplash_thumb(q)
    if url:
        return {"url": url, "attribution": attr or "Unsplash", "provider": "unsplash"}
    url, title = _commons_thumb(q)
    if url:
        logger.debug("Wikimedia fallback for query=%r", q)
        attr = f"Wikimedia Commons — {title}" if title else "Wikimedia Commons"
        return {"url": url, "attribution": attr, "provider": "wikimedia"}
    _log_media(f"No image URL for query={q!r} (Unsplash + Commons both empty)")
    return {"url": None, "attribution": None, "provider": None}


def suggest_from_activity(city: str, title: str) -> dict:
    """Build a rich search query for Unsplash Search API (requires UNSPLASH_ACCESS_KEY)."""
    parts = [p for p in (city, title) if p and str(p).strip()]
    q = " ".join(parts).strip()
    if not q:
        return suggest_image_url("")
    if len(q) < 24:
        q = f"{q} travel city"
    return suggest_image_url(q)
