from app.services.planning_errors import is_likely_qdrant_connection_error, trip_plan_message_for_exception


def test_detects_winerror_10061():
    exc = ConnectionError("[WinError 10061] No connection could be made")
    assert is_likely_qdrant_connection_error(exc)


def test_qdrant_message_includes_docker_hint():
    exc = ConnectionError("actively refused it")
    title, summary = trip_plan_message_for_exception(exc)
    assert "Qdrant" in title
    assert "docker compose" in summary.lower()
