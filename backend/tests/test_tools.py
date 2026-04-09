from app.agent.tools import (
    haversine_km,
    tool_sports_events_guidance,
    tool_travel_time_estimate,
    tool_weather_forecast,
)


def test_haversine_paris_lyon_approx():
    # Rough check: Paris ~ Lyon ~ 400 km
    d = haversine_km(48.8566, 2.3522, 45.7640, 4.8357)
    assert 350 < d < 450


def test_madrid_barcelona_drive_time_reasonable():
    """~500 km leg; highway average ~90 km/h → ~330–370 min, never walking-scale >1000 min."""
    madrid = (40.4168, -3.7038)
    barcelona = (41.3874, 2.1686)
    out = tool_travel_time_estimate(
        madrid[0], madrid[1], barcelona[0], barcelona[1], mode="drive"
    )
    mins = int(out["estimated_minutes"])
    assert 300 < mins < 400, f"expected ~5–6h drive, got {mins} min"
    assert mins < 1000


def test_valencia_cordoba_drive_not_walk_scale():
    """Regression: drive mode must not use ~5 km/h effective speed."""
    valencia = (39.4699, -0.3763)
    cordoba = (37.8882, -4.7794)
    out = tool_travel_time_estimate(
        valencia[0], valencia[1], cordoba[0], cordoba[1], mode="drive"
    )
    assert int(out["estimated_minutes"]) < 600


def test_sports_guidance_returns_summary():
    out = tool_sports_events_guidance(
        ["Granada", "Seville"],
        country="Spain",
        month_hint="September 2026",
        user_prompt="soccer games in September 2026",
    )
    assert "summary" in out and "La Liga" in out["summary"]
    assert isinstance(out.get("web_note"), str)


def test_tools_spanish_city_smoke():
    """Weather + distance return structured data without raising."""
    madrid = (40.4168, -3.7038)
    w = tool_weather_forecast(madrid[0], madrid[1])
    assert isinstance(w, dict)
    seville = (37.3891, -5.9845)
    d = tool_travel_time_estimate(
        madrid[0], madrid[1], seville[0], seville[1], mode="drive"
    )
    assert isinstance(d, dict)
    assert "distance_km" in d and "estimated_minutes" in d
