from app.agent.time_order import parse_start_minutes, sort_activities_chronologically
from app.models.schemas import Activity


def test_parse_range_24h():
    assert parse_start_minutes("09:30–11:00") == 9 * 60 + 30
    assert parse_start_minutes("14:00-16:30") == 14 * 60


def test_parse_bucket():
    assert parse_start_minutes("Morning market") == 9 * 60


def test_sort_activities():
    acts = [
        Activity(title="Late", time_window="17:00–18:00"),
        Activity(title="Early", time_window="09:00–10:00"),
        Activity(title="Mid", time_window="13:00–14:00"),
    ]
    out = sort_activities_chronologically(acts)
    assert [a.title for a in out] == ["Early", "Mid", "Late"]
