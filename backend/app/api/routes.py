import logging

from fastapi import APIRouter, HTTPException

from app.agent.graph import run_plan

logger = logging.getLogger(__name__)
from app.models.schemas import (
    MediaSuggestRequest,
    MediaSuggestResponse,
    RetrieveRequest,
    RetrieveResponse,
    TripPlan,
    TripPlanRequest,
    UserPreferences,
)
from app.services.media_suggest import suggest_from_activity, suggest_image_url
from app.rag import qdrant_store
from app.services.preferences import get_preferences, set_preferences

router = APIRouter()


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    chunks = qdrant_store.search(
        req.query,
        top_k=req.top_k,
        filter_city=req.filter_city,
        filter_cities=req.filter_cities,
        filter_country=req.filter_country,
    )
    return RetrieveResponse(chunks=chunks)


@router.post("/media/suggest", response_model=MediaSuggestResponse)
def media_suggest(req: MediaSuggestRequest) -> MediaSuggestResponse:
    q = (req.q or "").strip()
    if q:
        data = suggest_image_url(q)
    else:
        data = suggest_from_activity(req.city or "", req.title or "")
    return MediaSuggestResponse(**data)


@router.post("/plan", response_model=TripPlan)
def plan(req: TripPlanRequest) -> TripPlan:
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt required")
    try:
        return run_plan(req)
    except Exception as e:
        # Last resort (e.g. response serialization); graph usually returns a TripPlan with notes instead.
        logger.exception("POST /plan failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/users/{user_id}/preferences", response_model=UserPreferences | None)
def read_prefs(user_id: str):
    return get_preferences(user_id)


@router.put("/users/{user_id}/preferences", response_model=UserPreferences)
def write_prefs(user_id: str, prefs: UserPreferences):
    set_preferences(user_id, prefs)
    return prefs
