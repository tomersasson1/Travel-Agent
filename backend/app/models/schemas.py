from typing import Any

from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    id: str
    text: str
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 8
    filter_city: str | None = None
    filter_cities: list[str] | None = None
    filter_country: str | None = None


class RetrieveResponse(BaseModel):
    chunks: list[SourceChunk]


class Activity(BaseModel):
    time_window: str = ""
    title: str
    description: str = ""
    rationale: str = ""
    source_ids: list[str] = Field(default_factory=list)
    # False when grounded only by model knowledge / unverified retrieval (no Wikivoyage match).
    is_verified: bool = True
    lat: float | None = None
    lon: float | None = None
    estimated_minutes: int = 120


class TripDay(BaseModel):
    day_number: int
    city: str = ""
    theme: str = ""
    activities: list[Activity] = Field(default_factory=list)


class TripPlan(BaseModel):
    title: str = ""
    summary: str = ""
    days: list[TripDay] = Field(default_factory=list)
    sources_used: list[SourceChunk] = Field(default_factory=list)
    # chunk_id -> human-readable label (e.g. "Madrid (Wikivoyage)")
    sources_index: dict[str, str] = Field(default_factory=dict)
    verification_notes: list[str] = Field(default_factory=list)
    tool_trace: list[str] = Field(default_factory=list)


class UserPreferences(BaseModel):
    dietary: str = ""
    mobility: str = ""
    budget_tier: str = "mid"
    pace: str = "moderate"


class TripPlanRequest(BaseModel):
    prompt: str
    user_id: str | None = None
    preferences: UserPreferences | None = None
    use_optimizer: bool = True
    require_citations: bool = True
    max_days: int = 14


class MediaSuggestRequest(BaseModel):
    """Either pass q, or city + title for an activity."""

    q: str | None = None
    city: str | None = None
    title: str | None = None


class MediaSuggestResponse(BaseModel):
    url: str | None = None
    attribution: str | None = None
    provider: str | None = None
