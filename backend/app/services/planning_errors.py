"""
Map low-level connection failures to actionable user-facing copy for /plan.
"""

from __future__ import annotations

from app.config import settings


def _walk_exceptions(exc: BaseException | None):
    while exc is not None:
        yield exc
        exc = exc.__cause__ or exc.__context__


def is_likely_qdrant_connection_error(exc: BaseException) -> bool:
    """True when the failure chain looks like 'nothing listening' on Qdrant's URL."""
    for e in _walk_exceptions(exc):
        s = f"{type(e).__name__}: {e}"
        low = s.lower()
        if "10061" in s:
            return True
        if "connection refused" in low or "actively refused" in low:
            return True
        if "failed to establish a new connection" in low:
            return True
        if "connecterror" in low and "qdrant" in low:
            return True
    return False


def trip_plan_message_for_exception(exc: BaseException) -> tuple[str, str]:
    """
    Returns (title, summary) for a failed TripPlan when we cannot run the graph.
    """
    if is_likely_qdrant_connection_error(exc):
        url = settings.qdrant_url
        return (
            "Vector database unreachable (Qdrant)",
            (
                f"The planner could not connect to Qdrant at {url}. "
                "That usually means Qdrant is not running on your machine.\n\n"
                "Fix (local Docker): from the project root, run:\n"
                "  docker compose up -d qdrant\n\n"
                "Then wait a few seconds and try planning again. "
                "If you use Qdrant Cloud, set QDRANT_URL (and QDRANT_API_KEY if required) in your .env file."
            ),
        )
    return (
        "We could not finish this itinerary",
        (
            "Something went wrong while planning. "
            "Please try again. If it persists, check OPENAI_API_KEY, that Qdrant is reachable, "
            "and the API logs for details."
        ),
    )
