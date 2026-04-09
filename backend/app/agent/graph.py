"""
LangGraph workflow: extract -> retrieve -> draft -> verify -> critic -> (draft retry) -> tools -> optimize.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from app.agent import optimizer
from app.agent.time_order import (
    all_coords_identical,
    count_parseable_times,
    sort_activities_chronologically,
)
from app.agent.tools import (
    tool_places_text_search,
    tool_sports_events_guidance,
    tool_travel_time_estimate,
    tool_weather_forecast,
)
from app.config import settings
from app.models.schemas import Activity, SourceChunk, TripDay, TripPlan, TripPlanRequest
from app.rag import qdrant_store
from app.rag.city_normalize import (
    fallback_granada_citation_chunk_ids,
    verification_chunk_allowed_for_day,
)
from app.utils.normalization import canonical_city_name, preferred_english_city_label
from app.services.geocoding import FALLBACK_MADRID, resolve_city_lat_lon
from app.services.planning_errors import trip_plan_message_for_exception

logger = logging.getLogger(__name__)
from app.services.preferences import get_preferences

# Stop sending back to draft after this many critic rejections (initial draft + retries).
MAX_CRITIC_REJECTS = 3

_DAY_WORD_TO_INT: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
}


def _infer_trip_length_days(user_text: str) -> int | None:
    """
    Best-effort parse of explicit trip length from natural language (e.g. "8 full touring days").
    Returns None if no confident match — caller should fall back to the model / defaults.
    """
    t = (user_text or "").lower()
    if not t.strip():
        return None
    # "8 days", "8-day trip", "for 8 days", "8 full days"
    m = re.search(
        r"\b(\d{1,2})\s*(?:full\s+)?(?:touring\s+)?(?:day|days|nights?)\b",
        t,
    )
    if m:
        n = int(m.group(1))
        if 1 <= n <= 14:
            return n
    m = re.search(r"\b(\d{1,2})\s*[- ]\s*day\b", t)
    if m:
        n = int(m.group(1))
        if 1 <= n <= 14:
            return n
    for word, n in _DAY_WORD_TO_INT.items():
        if re.search(rf"\b{re.escape(word)}[- ](?:day|days)\b", t):
            return n
        if re.search(rf"\b{re.escape(word)}\s+(?:full\s+)?(?:touring\s+)?(?:day|days)\b", t):
            return n
        if re.search(rf"\b(?:for\s+)?{re.escape(word)}\s+days\b", t):
            return n
    return None


def _enforce_plan_day_cap(plan: TripPlan, max_days: int) -> None:
    """Drop extra days from the model when it ignored the itinerary length cap."""
    if max_days < 1 or not plan.days:
        return
    if len(plan.days) <= max_days:
        return
    plan.days = plan.days[:max_days]
    for i, day in enumerate(plan.days, start=1):
        day.day_number = i


class GraphState(TypedDict, total=False):
    prompt: str
    request: dict[str, Any]
    spec: dict[str, Any]
    chunks: list[SourceChunk]
    plan: TripPlan | None
    verification_notes: list[str]
    tool_trace: list[str]
    critic_feedback: str | None
    critic_reject_count: int
    critic_ok: bool
    retrieval_errors: list[str]
    retrieval_retry_count: int
    fix_citation_instructions: list[str]


def _get_request(state: GraphState) -> TripPlanRequest:
    r = state["request"]
    if isinstance(r, TripPlanRequest):
        return r
    return TripPlanRequest.model_validate(r)


def _llm(*, json_mode: bool = False) -> ChatOpenAI:
    kw: dict = {
        "api_key": settings.openai_api_key or None,
        "model": settings.openai_chat_model,
        "temperature": 0.3,
    }
    if json_mode:
        kw["model_kwargs"] = {"response_format": {"type": "json_object"}}
    return ChatOpenAI(**kw)


def _normalize_city_segments(spec: dict[str, Any], max_days: int) -> None:
    cities_raw = spec.get("cities")
    if not isinstance(cities_raw, list) or not cities_raw:
        cities = ["Barcelona", "Madrid"]
    else:
        cities = [str(c).strip() for c in cities_raw if c][:8]
    if not cities:
        cities = ["Barcelona"]
    spec["cities"] = cities
    days_total = max(1, min(int(spec.get("days") or 7), max_days))
    spec["days"] = days_total
    raw_seg = spec.get("city_segments")
    segments: list[dict[str, Any]] = []
    if isinstance(raw_seg, list):
        for item in raw_seg:
            if not isinstance(item, dict):
                continue
            c = str(item.get("city") or "").strip()
            try:
                d = int(item.get("days") or 0)
            except (TypeError, ValueError):
                d = 0
            if c and d > 0:
                segments.append({"city": c, "days": d})
    total_seg = sum(s["days"] for s in segments)
    if segments and total_seg == days_total:
        spec["city_segments"] = segments
        return
    n = len(cities)
    base, rem = divmod(days_total, n)
    spec["city_segments"] = []
    for i, c in enumerate(cities):
        d = base + (1 if i < rem else 0)
        if d > 0:
            spec["city_segments"].append({"city": c, "days": d})


def _segment_for_day(spec: dict[str, Any], day_number: int) -> str:
    """Return expected city name for day_number (1-based) from city_segments."""
    segs = spec.get("city_segments") or []
    d = 1
    for seg in segs:
        if not isinstance(seg, dict):
            continue
        city = str(seg.get("city") or "")
        try:
            nd = int(seg.get("days") or 0)
        except (TypeError, ValueError):
            nd = 0
        for _ in range(max(0, nd)):
            if d == day_number:
                return city
            d += 1
    cities = spec.get("cities") or []
    if cities:
        return str(cities[0])
    return ""


def _build_sources_index(chunks: list[SourceChunk]) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in chunks:
        md = c.metadata or {}
        title = str(md.get("page_title") or md.get("title") or "").strip()
        src = str(md.get("source") or "").strip()
        if title and src:
            out[c.id] = f"{title} — {src}"
        elif title:
            out[c.id] = title
        elif src:
            out[c.id] = src
        else:
            out[c.id] = f"{c.id[:12]}…"
    return out


def node_extract(state: GraphState) -> GraphState:
    req = _get_request(state)
    prompt = req.prompt
    extra = ""
    if req.user_id:
        prefs = get_preferences(req.user_id)
        if prefs:
            extra = f"\nStored user preferences: {prefs.model_dump_json()}"
    if req.preferences:
        extra += f"\nRequest preferences: {req.preferences.model_dump_json()}"

    sys = """You extract structured trip constraints from the user message. Output ONLY valid JSON with keys:
- cities: list of city names (strings), in the order the traveler should visit them unless the user specifies otherwise
- country: string (default Spain)
- days: integer — the TOTAL number of itinerary days the user asked for (count full touring days only). If they say "8 days" or "eight-day trip", days MUST be 8. Never invent a longer trip than stated.
- themes: list of strings e.g. food, art, romance
- season_or_month: string if mentioned else ""
- pace: slow|moderate|fast
- city_segments: list of objects {"city": str, "days": int} — contiguous blocks only; sum of "days" MUST equal top-level "days"; each block is consecutive days in that city (no ping-pong between cities)
"""
    msg = _llm(json_mode=True).invoke(
        [
            SystemMessage(content=sys),
            HumanMessage(content=f"User request:{extra}\n\n{prompt}"),
        ]
    )
    raw = (msg.content or "").strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError:
        inferred0 = _infer_trip_length_days(prompt)
        spec = {
            "cities": ["Barcelona", "Madrid"],
            "country": "Spain",
            "days": inferred0 if inferred0 is not None else min(req.max_days, 7),
            "themes": ["food", "art"],
            "season_or_month": "September",
            "pace": "moderate",
        }
    inferred = _infer_trip_length_days(prompt)
    try:
        llm_days = int(spec.get("days") or 0)
    except (TypeError, ValueError):
        llm_days = 0
    if inferred is not None:
        spec["days"] = min(inferred, req.max_days)
        spec["_days_inferred_from_prompt"] = inferred
    elif llm_days > 0:
        spec["days"] = min(llm_days, req.max_days)
    else:
        spec["days"] = min(7, req.max_days)
    _normalize_city_segments(spec, req.max_days)
    return {"spec": spec}


def node_retrieve(state: GraphState) -> GraphState:
    spec = dict(state.get("spec") or {})
    cities = spec.get("cities") or ["Barcelona"]
    themes = spec.get("themes") or []
    country = str(spec.get("country") or "Spain").strip() or "Spain"
    segments = spec.get("city_segments")
    focus: list[str] | None = spec.get("_retrieval_focus_cities")
    narrow = bool(spec.get("_retrieval_narrow_search"))
    spec.pop("_retrieval_focus_cities", None)
    spec.pop("_retrieval_narrow_search", None)

    if focus:
        retrieval_cities = [str(c).strip() for c in focus if c and str(c).strip()][:8]
        n_cities = max(len(retrieval_cities), 1)
        seg_arg = None
        ordered_for_counts = retrieval_cities
    else:
        retrieval_cities = cities
        ordered = qdrant_store.ordered_trip_cities(cities, segments if isinstance(segments, list) else None)
        n_cities = max(len(ordered), 1)
        seg_arg = segments if isinstance(segments, list) else None
        ordered_for_counts = ordered

    max_chunks = qdrant_store.trip_rag_chunk_budget(num_cities=n_cities)
    chunks = qdrant_store.retrieve_trip_rag_chunks(
        cities=retrieval_cities,
        themes=themes,
        country=country,
        max_chunks=max_chunks,
        city_segments=seg_arg,
        chunks_per_city_floor=5,
        narrow_retry=narrow,
    )
    if not chunks:
        logger.warning(
            "RAG_DIAG | node_retrieve: zero chunks after retrieve_trip_rag_chunks "
            "(enable QDRANT_DEBUG_FILTER=true for filter JSON; run scripts/check_stats.py to verify data)"
        )
    spec["_retrieve_pass"] = int(spec.get("_retrieve_pass") or 0) + 1
    counts = qdrant_store.count_chunks_per_trip_city(chunks, ordered_for_counts)
    spec["_rag_chunk_counts"] = counts
    for city, n in counts.items():
        vstatus = "Pass" if n > 0 else "Fail"
        logger.info(
            "RAG_DIAG | City: %s | Chunks Found: %d | Verification Status: %s",
            city,
            n,
            vstatus,
        )
    if spec["_retrieve_pass"] >= 2:
        spec["_knowledge_fallback_cities"] = [c for c, n in counts.items() if n == 0]
    else:
        spec["_knowledge_fallback_cities"] = []

    rrc = int(state.get("retrieval_retry_count") or 0)
    if focus:
        rrc = rrc + 1
    return {"chunks": chunks, "spec": spec, "retrieval_retry_count": rrc}


_SLEEP_SECTION = (
    "sleep",
    "accommodation",
    "hotels",
    "hostels",
    "guesthouse",
    "lodging",
)


def _chunks_context(chunks: list[SourceChunk]) -> str:
    parts = []
    for i, c in enumerate(chunks):
        parts.append(f"[{c.id}] ({c.metadata.get('city','')}) {c.text[:1200]}")
    text = "\n\n".join(parts)
    if len(text) > 16000:
        return text[:16000] + "\n...[context truncated for model limits]"
    return text


def _accommodation_snippets_from_chunks(chunks: list[SourceChunk]) -> str:
    """Pull lines likely from Sleep/Accommodation sections for hotel ideas."""
    lines_out: list[str] = []
    for c in chunks:
        city = str(c.metadata.get("city") or "")
        low = c.text.lower()
        if not any(s in low for s in _SLEEP_SECTION):
            continue
        # First ~600 chars of relevant chunks often list hotel names
        snippet = c.text[:650].replace("\n", " ").strip()
        if snippet:
            lines_out.append(f"- {city}: …{snippet}…")
    if not lines_out:
        return "(No explicit Sleep/Hotels section text in retrieved chunks — infer carefully from context.)"
    return "\n".join(lines_out[:24])


def node_draft(state: GraphState) -> GraphState:
    req = _get_request(state)
    spec = state["spec"]
    chunks = state["chunks"]
    ctx = _chunks_context(chunks)
    acc_lines = _accommodation_snippets_from_chunks(chunks)
    kfb = spec.get("_knowledge_fallback_cities") or []
    kfb_txt = ", ".join(kfb) if kfb else "(none)"
    chunk_counts = spec.get("_rag_chunk_counts") or {}
    cc_txt = json.dumps(chunk_counts, ensure_ascii=False) if chunk_counts else "{}"
    segments = spec.get("city_segments") or []
    seg_txt = json.dumps(segments, ensure_ascii=False)
    expected_cities = "\n".join(
        f"  Day {n}: must be in {_segment_for_day(spec, n)}"
        for n in range(1, int(spec.get("days") or 1) + 1)
    )
    ndays = int(spec.get("days") or 1)
    sys = f"""You are an expert travel planner. Build a detailed day-by-day itinerary as JSON ONLY.
Schema:
{{
  "title": str,
  "summary": str,
  "days": [
    {{
      "day_number": int,
      "city": str,
      "theme": str,
      "activities": [
        {{
          "time_window": str,
          "title": str,
          "description": str,
          "rationale": str,
          "source_ids": [str],
          "is_verified": bool,
          "lat": float|null,
          "lon": float|null,
          "estimated_minutes": int
        }}
      ]
    }}
  ]
}}
Length (strict):
- The "days" array MUST contain EXACTLY {ndays} entries, with day_number from 1 through {ndays} only. Do not add Day {ndays + 1} or beyond.
Geography (strict):
- Follow this contiguous schedule (do not alternate cities day by day): {seg_txt}
- For each day_number, set "city" to EXACTLY the city required:
{expected_cities}
- Long inter-city travel should appear only when moving from one block to the next (optional one "travel" activity).
Chronology (strict):
- Use time_window as start–end in 24h or clear ranges, e.g. "09:30–11:00", "14:00–16:30", or "Morning 09:00–12:00".
- Within EACH day, list activities in strictly ascending start time (breakfast before lunch before dinner).
Rules:
- Prefer source_ids from context headers [id] when chunks exist for that day’s city.
- When a city has **no retrieved chunks** (see chunk counts below) or it is listed under knowledge fallback, you MUST still fill 2-4 activities for those days using careful general world knowledge, set **"is_verified": false**, **"source_ids": []**, and state in rationale that suggestions are not sourced from the guide.
- When chunks exist, set **"is_verified": true** only if every source_id is valid for that day's city; otherwise omit or use unverified mode as above.
- Each day should have 2-4 activities (never leave a day empty).
- Total days (hard cap): {spec.get('days')} — the JSON must not list more days than this.
- Themes: {spec.get('themes')}.
- Hotels: In the "summary" field, include one concrete **boutique hotel** suggestion per city segment (name + area), grounded in Sleep/Accommodation-style hints below when possible; if none, say one plausible style and that the guest should confirm availability.
- Sports: Wikivoyage has no live fixtures. If the user asked for soccer/basketball games, add a short bullet in "summary" with **September 2026** (or the trip month) as the month to verify, and name the official league/club sites to check (e.g. La Liga / Liga ACB) — do not invent match scores or dates.

Sleep / accommodation hints (from retrieved chunks):
{acc_lines}

RAG chunk counts by city (this run): {cc_txt}
Cities allowed to use **internal knowledge only** (no RAG match after 2 retrieval passes): {kfb_txt}
"""
    messages: list = [SystemMessage(content=sys)]
    messages.append(
        HumanMessage(
            content=f"Context chunks:\n{ctx}\n\nUser prompt:\n{req.prompt}"
        )
    )
    fb = (state.get("critic_feedback") or "").strip()
    fix_cit = "\n".join(state.get("fix_citation_instructions") or [])
    if fix_cit:
        messages.append(
            HumanMessage(
                content=(
                    "Verification / retrieval hints (address citations or mark is_verified false):\n"
                    f"{fix_cit}"
                )
            )
        )
    if fb:
        messages.append(
            HumanMessage(
                content=(
                    "The previous itinerary was rejected by the quality checker. "
                    "Fix ONLY the issues below; keep valid source_ids and the same JSON schema. "
                    "Return the full corrected itinerary JSON.\n\nIssues:\n"
                    f"{fb}"
                )
            )
        )
    msg = _llm(json_mode=True).invoke(messages)
    raw = (msg.content or "").strip()
    if "```" in raw:
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {
            "title": "Trip",
            "summary": "Could not parse model output.",
            "days": [],
        }
    days: list[TripDay] = []
    for idx, d in enumerate(data.get("days", [])):
        if not isinstance(d, dict):
            continue
        acts = []
        for a in d.get("activities", []):
            if not isinstance(a, dict):
                continue
            try:
                acts.append(Activity.model_validate(a))
            except Exception:
                acts.append(
                    Activity(
                        title=str(a.get("title") or "Activity"),
                        description=str(a.get("description", "")),
                        rationale=str(a.get("rationale", "")),
                        time_window=str(a.get("time_window", "")),
                        source_ids=[str(x) for x in (a.get("source_ids") or [])],
                        is_verified=bool(a.get("is_verified", True)),
                        lat=a.get("lat"),
                        lon=a.get("lon"),
                        estimated_minutes=int(a.get("estimated_minutes") or 120),
                    )
                )
        try:
            day_num = int(d.get("day_number", idx + 1))
        except (TypeError, ValueError):
            day_num = idx + 1
        days.append(
            TripDay(
                day_number=day_num,
                city=str(d.get("city", "")),
                theme=str(d.get("theme", "")),
                activities=acts,
            )
        )
    plan = TripPlan(
        title=str(data.get("title", "")),
        summary=str(data.get("summary", "")),
        days=days,
        sources_used=chunks,
        sources_index=_build_sources_index(chunks),
    )
    max_d = int(spec.get("days") or req.max_days)
    before = len(plan.days)
    _enforce_plan_day_cap(plan, max_d)
    if before > len(plan.days):
        plan.verification_notes.append(
            f"Itinerary truncated from {before} to {max_d} day(s) to match the requested trip length."
        )
    return {"plan": plan}


def node_verify(state: GraphState) -> GraphState:
    req = _get_request(state)
    plan = state["plan"]
    chunks = state["chunks"]
    if not plan:
        return {"verification_notes": ["No plan produced"], "plan": plan}
    valid_ids = {c.id for c in chunks}
    chunk_by_id = {c.id: c for c in chunks}
    idx = _build_sources_index(chunks)
    plan.sources_index = idx
    notes: list[str] = list(plan.verification_notes or [])
    retrieval_error_cities: list[str] = []
    retrieval_errors: list[str] = []
    fix_citation_instructions: list[str] = []
    spec_base = dict(state.get("spec") or {})

    def _fix_query_for(day_city: str, title: str) -> str:
        return f"{day_city} Spain top sights — {title[:48]}"

    for day in plan.days:
        kept: list[Activity] = []
        for act in day.activities:
            unknown = [sid for sid in act.source_ids if sid not in valid_ids]
            had_unknown = bool(unknown)
            if unknown:
                notes.append(
                    f"Day {day.day_number} '{act.title}': unknown source_ids {unknown}"
                )
                fix_citation_instructions.append(
                    f"FIX_CITATION: day_city={day.city!r} activity={act.title!r} | "
                    f"issue=unknown_chunk_ids | suggested_query={_fix_query_for(str(day.city or ''), act.title)!r}"
                )
                act.source_ids = [sid for sid in act.source_ids if sid in valid_ids]

            had_mismatch = False
            matched: list[str] = []
            for sid in list(act.source_ids):
                if sid not in valid_ids:
                    continue
                ch = chunk_by_id.get(sid)
                if ch is None:
                    continue
                day_for_verify = (
                    preferred_english_city_label(str(day.city or ""))
                    or canonical_city_name(str(day.city or ""))
                    or str(day.city or "").strip()
                )
                allowed, reason = verification_chunk_allowed_for_day(
                    ch,
                    day_for_verify,
                    activity_title=act.title,
                    activity_description=act.description or "",
                )
                if not allowed:
                    had_mismatch = True
                    notes.append(
                        f"Day {day.day_number} '{act.title}': stripped citation {sid} "
                        f"(chunk city {(ch.metadata or {}).get('city')!r} vs day city {day.city!r})"
                    )
                    dc = str(day.city or "").strip()
                    if dc:
                        retrieval_error_cities.append(dc)
                    retrieval_errors.append(
                        "RETRIEVAL_ERROR: citation chunk metadata does not match day city — "
                        f"day={day.city!r} chunk_city={(ch.metadata or {}).get('city')!r} "
                        f"chunk_id={sid!r}; retrieval must supply chunks for this city only."
                    )
                    fix_citation_instructions.append(
                        f"FIX_CITATION: day_city={day.city!r} activity={act.title!r} | "
                        f"issue=metadata_mismatch | suggested_query={_fix_query_for(str(day.city or ''), act.title)!r}"
                    )
                    continue
                if reason == "landmark_heuristic":
                    notes.append(
                        f"Day {day.day_number} '{act.title}': citation {sid} kept — "
                        f"landmark/text match for {day.city!r} "
                        f"(metadata city was {(ch.metadata or {}).get('city')!r})"
                    )
                elif reason == "activity_landmark":
                    notes.append(
                        f"Day {day.day_number} '{act.title}': citation {sid} kept — "
                        f"activity + chunk mention same landmark for {day.city!r} "
                        f"(metadata city was {(ch.metadata or {}).get('city')!r})"
                    )
                elif reason == "fuzzy_text":
                    notes.append(
                        f"Day {day.day_number} '{act.title}': citation {sid} kept — "
                        f"fuzzy text match vs chunk for {day.city!r}"
                    )
                elif reason == "hierarchical_region":
                    notes.append(
                        f"Day {day.day_number} '{act.title}': citation {sid} kept — "
                        f"regional guide match for {day.city!r} "
                        f"(metadata city was {(ch.metadata or {}).get('city')!r})"
                    )
                matched.append(sid)

            if not matched:
                fb = fallback_granada_citation_chunk_ids(
                    str(day.city or ""),
                    act.title,
                    act.description or "",
                    chunks,
                )
                if fb:
                    matched = fb
                    had_unknown = False
                    had_mismatch = False
                    notes.append(
                        f"Day {day.day_number} '{act.title}': Granada landmark pool fallback applied "
                        f"({len(fb)} chunk(s))."
                    )

            act.source_ids = matched
            act.is_verified = bool(matched) and not had_unknown and not had_mismatch
            if not act.source_ids and req.require_citations:
                notes.append(
                    f"Day {day.day_number} '{act.title}': no grounded citations — "
                    f"kept as general suggestion (is_verified=false)."
                )

            kept.append(act)
        day.activities = kept

    plan.verification_notes = notes
    new_spec = spec_base
    if retrieval_error_cities:
        seen: set[str] = set()
        focus: list[str] = []
        for c in retrieval_error_cities:
            if c and c not in seen:
                seen.add(c)
                focus.append(c)
        new_spec["_retrieval_focus_cities"] = focus
        new_spec["_retrieval_narrow_search"] = True
    return {
        "plan": plan,
        "verification_notes": notes,
        "spec": new_spec,
        "retrieval_errors": retrieval_errors,
        "fix_citation_instructions": fix_citation_instructions,
    }


def _plan_summary_for_critic(plan: TripPlan, spec: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"cities_order: {spec.get('cities')}")
    lines.append(f"city_segments: {json.dumps(spec.get('city_segments'), ensure_ascii=False)}")
    for day in plan.days:
        acts = "; ".join(
            f"{a.time_window} {a.title} @ {day.city}" for a in day.activities
        )
        lines.append(f"day {day.day_number} city={day.city}: {acts}")
    return "\n".join(lines)


def route_after_verify(state: GraphState) -> Literal["retrieve", "critic"]:
    """Focused retrieval retries when verification detects cross-city chunk bleed (up to 2)."""
    errs = state.get("retrieval_errors") or []
    rrc = int(state.get("retrieval_retry_count") or 0)
    if errs and rrc < 2:
        return "retrieve"
    return "critic"


def node_critic(state: GraphState) -> GraphState:
    spec = state["spec"]
    plan = state["plan"]
    prev = int(state.get("critic_reject_count") or 0)
    if not plan or not plan.days:
        return {"critic_ok": True, "critic_feedback": None, "critic_reject_count": prev}

    sys = """You validate a travel itinerary for logical consistency. Output ONLY JSON:
{"ok": true|false, "issues": [string], "summary": string}
Check:
1) Geography: days must follow city_segments — no A,B,A,B city alternation; each day's "city" must match the segment for that day number.
2) Chronology: within each day, activity start times in time_window must be strictly non-decreasing (no lunch before morning market if times imply that).
3) Trip length: the itinerary must have exactly the requested number of days (see "Requested trip length" in the message). Too many or too few days is a failure.
4) General: obvious impossibilities (e.g. same hour two cities).
If ok is true, issues must be []. If false, issues must be specific and actionable.
If the user message lists RETRIEVAL_ERROR lines, treat missing/wrong grounded citations as a data issue — set ok to false with issues asking to cite only matching-city chunks unless already fixed."""
    rerr = state.get("retrieval_errors") or []
    ffix = state.get("fix_citation_instructions") or []
    body = (
        f"Requested trip length: {spec.get('days')} day(s).\n\n"
        + _plan_summary_for_critic(plan, spec)
    )
    extra = []
    if rerr:
        extra.append(
            "RETRIEVAL / GROUNDING ISSUES (address in issues if still present):\n"
            + "\n".join(rerr)
        )
    if ffix:
        extra.append(
            "FIX_CITATION INSTRUCTIONS (for critic / draft follow-up):\n" + "\n".join(ffix)
        )
    if extra:
        body = "\n\n".join(extra) + "\n\n" + body
    msg = _llm(json_mode=True).invoke(
        [
            SystemMessage(content=sys),
            HumanMessage(content=body),
        ]
    )
    raw = (msg.content or "").strip()
    if "```" in raw:
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"critic_ok": True, "critic_feedback": None, "critic_reject_count": prev}
    ok = bool(data.get("ok"))
    issues = data.get("issues") or []
    summary = str(data.get("summary") or "")
    if not isinstance(issues, list):
        issues = [str(issues)]
    issues_txt = "\n".join(f"- {i}" for i in issues if i)
    feedback = (summary + "\n" + issues_txt).strip() if not ok else ""
    if ok:
        if issues_txt:
            plan.verification_notes.append(f"Critic note: {summary}")
        return {"critic_ok": True, "critic_feedback": None, "critic_reject_count": prev}
    plan.verification_notes.append(f"Critic rejection: {summary}")
    return {
        "critic_ok": False,
        "critic_feedback": feedback or summary or "Fix geography and chronological order.",
        "critic_reject_count": prev + 1,
    }


def route_after_critic(state: GraphState) -> Literal["draft", "tools_weather"]:
    if state.get("critic_ok"):
        return "tools_weather"
    rc = int(state.get("critic_reject_count") or 0)
    if rc < MAX_CRITIC_REJECTS:
        return "draft"
    plan = state.get("plan")
    if plan and isinstance(plan, TripPlan):
        plan.verification_notes.append(
            "Critic: max revision attempts reached; publishing best effort."
        )
    return "tools_weather"


def _prompt_wants_sports(prompt: str) -> bool:
    p = prompt.lower()
    keys = (
        "soccer",
        "football",
        "basketball",
        "la liga",
        "liga acb",
        "stadium",
        "match",
        "game",
        "fixture",
    )
    return any(k in p for k in keys)


def node_tools_weather(state: GraphState) -> GraphState:
    spec = state["spec"]
    plan = state["plan"]
    trace = list(state.get("tool_trace") or [])
    if not plan:
        return {"tool_trace": trace}
    country = str(spec.get("country") or "Spain").strip() or "Spain"
    cities = spec.get("cities") or ["Madrid"]
    prompt = str(state.get("prompt") or "")
    city = cities[0]
    ll = resolve_city_lat_lon(city, country) or FALLBACK_MADRID
    lat, lon = ll
    w = tool_weather_forecast(lat, lon)
    if w.get("_error"):
        trace.append(f"Weather tool: {w.get('_error')}")
    else:
        daily = w.get("daily") or {}
        tmax = (daily.get("temperature_2m_max") or [None])[0]
        trace.append(f"Weather tool: {city} next days sample max temp {tmax}")
    route = [str(c).strip() for c in cities if str(c).strip()][:12]
    for i in range(len(route) - 1):
        a, b = route[i], route[i + 1]
        ca = resolve_city_lat_lon(a, country)
        cb = resolve_city_lat_lon(b, country)
        if ca and cb:
            est = tool_travel_time_estimate(ca[0], ca[1], cb[0], cb[1], mode="drive")
            trace.append(
                f"Distance tool: {a}->{b} ~{est['distance_km']} km, "
                f"~{est['estimated_minutes']} min drive"
            )
    if settings.google_places_api_key:
        try:
            pl = tool_places_text_search(f"museum {city}", lat, lon)
            places = pl.get("places") if isinstance(pl, dict) else None
            n = len(places) if places else 0
            trace.append(f"Places tool (Google): {n} text results near {city}")
        except Exception as e:
            trace.append(f"Places tool error: {e}")
    if _prompt_wants_sports(prompt):
        sg = tool_sports_events_guidance(
            cities=[str(c) for c in cities[:8]],
            country=country,
            month_hint=str(spec.get("season_or_month") or ""),
            user_prompt=prompt,
        )
        trace.append(f"Sports guidance: {sg.get('summary', '')}")
        if sg.get("web_note"):
            trace.append(f"Sports note: {sg['web_note']}")
    plan.tool_trace = trace
    return {"plan": plan, "tool_trace": trace}


def _fill_coords_for_day(day: TripDay, country: str) -> None:
    center = resolve_city_lat_lon(day.city or "", country) or FALLBACK_MADRID
    for act in day.activities:
        if act.lat is not None and act.lon is not None:
            continue
        act.lat = center[0]
        act.lon = center[1]


def node_optimize(state: GraphState) -> GraphState:
    req = _get_request(state)
    plan = state["plan"]
    spec = state.get("spec") or {}
    country = str(spec.get("country") or "Spain").strip() or "Spain"
    if not plan or not req.use_optimizer:
        return {"plan": plan}
    for day in plan.days:
        _fill_coords_for_day(day, country)
        acts = sort_activities_chronologically(day.activities)
        day.activities = acts
        if len(acts) <= 2:
            continue
        if count_parseable_times(acts) >= 2:
            continue
        if all_coords_identical(acts):
            continue
        try:
            day.activities = optimizer.optimize_day_order(acts)
        except Exception as e:
            logger.warning("optimizer skipped for a day: %s", e)
    return {"plan": plan}


def build_graph():
    g = StateGraph(GraphState)
    g.add_node("extract", node_extract)
    g.add_node("retrieve", node_retrieve)
    g.add_node("draft", node_draft)
    g.add_node("verify", node_verify)
    g.add_node("critic", node_critic)
    g.add_node("tools_weather", node_tools_weather)
    g.add_node("optimize", node_optimize)
    g.add_edge(START, "extract")
    g.add_edge("extract", "retrieve")
    g.add_edge("retrieve", "draft")
    g.add_edge("draft", "verify")
    g.add_conditional_edges(
        "verify",
        route_after_verify,
        {"retrieve": "retrieve", "critic": "critic"},
    )
    g.add_conditional_edges(
        "critic",
        route_after_critic,
        {"draft": "draft", "tools_weather": "tools_weather"},
    )
    g.add_edge("tools_weather", "optimize")
    g.add_edge("optimize", END)
    return g.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_plan(req: TripPlanRequest) -> TripPlan:
    try:
        graph = get_graph()
        out = graph.invoke(
            {
                "prompt": req.prompt,
                "request": req.model_dump(mode="json"),
                "spec": {},
                "chunks": [],
                "plan": None,
                "verification_notes": [],
                "tool_trace": [],
                "critic_feedback": None,
                "critic_reject_count": 0,
                "critic_ok": False,
                "retrieval_errors": [],
                "retrieval_retry_count": 0,
                "fix_citation_instructions": [],
            }
        )
        plan = out.get("plan")
        if plan is None:
            return TripPlan(
                title="No itinerary generated",
                summary="The planner returned no plan. Try again or shorten the request.",
                days=[],
            )
        return plan
    except Exception as e:
        logger.exception("run_plan failed")
        title, summary = trip_plan_message_for_exception(e)
        return TripPlan(
            title=title,
            summary=summary,
            days=[],
            verification_notes=[f"{type(e).__name__}: {str(e)[:400]}"],
        )
