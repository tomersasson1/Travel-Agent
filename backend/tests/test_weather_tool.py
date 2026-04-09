from app.agent.tools import tool_weather_forecast


def test_weather_tool_never_raises_and_returns_payload():
    out = tool_weather_forecast(40.4168, -3.7038)
    assert isinstance(out, dict)
    assert "daily" in out or "_error" in out
