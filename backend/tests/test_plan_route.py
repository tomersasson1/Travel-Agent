"""Contract test for POST /plan with mocked planner (no OpenAI/Qdrant)."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import TripPlan

client = TestClient(app)


def test_plan_returns_trip_plan():
    fake = TripPlan(title="Test trip", summary="S", days=[])
    with patch("app.api.routes.run_plan", return_value=fake):
        r = client.post(
            "/plan",
            json={
                "prompt": "3 days in Madrid",
                "use_optimizer": False,
                "require_citations": False,
                "max_days": 5,
            },
        )
    assert r.status_code == 200
    data = r.json()
    assert data["title"] == "Test trip"
    assert data["days"] == []
