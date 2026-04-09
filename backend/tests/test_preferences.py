from app.models.schemas import UserPreferences
from app.services.preferences import get_preferences, set_preferences


def test_preferences_roundtrip():
    set_preferences("test-user-1", UserPreferences(dietary="vegetarian", budget_tier="mid"))
    p = get_preferences("test-user-1")
    assert p is not None
    assert p.dietary == "vegetarian"
