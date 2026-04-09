from app.agent import optimizer
from app.models.schemas import Activity


def test_optimize_preserves_small_lists():
    acts = [
        Activity(title="A", lat=41.0, lon=2.0),
        Activity(title="B", lat=41.1, lon=2.1),
    ]
    out = optimizer.optimize_day_order(acts)
    assert len(out) == 2
