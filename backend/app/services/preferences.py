"""User preference memory: Redis if REDIS_URL set, else in-process dict."""

from __future__ import annotations

import json
from typing import Any

from app.config import settings
from app.models.schemas import UserPreferences

_mem: dict[str, dict[str, Any]] = {}
_redis_client = None


def _get_redis():
    global _redis_client
    if not settings.redis_url:
        return None
    if _redis_client is None:
        import redis

        _redis_client = redis.from_url(settings.redis_url, decode_responses=True)
    return _redis_client


def get_preferences(user_id: str) -> UserPreferences | None:
    r = _get_redis()
    if r:
        raw = r.get(f"prefs:{user_id}")
        if raw:
            return UserPreferences.model_validate_json(raw)
        return None
    data = _mem.get(user_id)
    if not data:
        return None
    return UserPreferences.model_validate(data)


def set_preferences(user_id: str, prefs: UserPreferences) -> None:
    r = _get_redis()
    if r:
        r.set(f"prefs:{user_id}", prefs.model_dump_json())
        return
    _mem[user_id] = json.loads(prefs.model_dump_json())
