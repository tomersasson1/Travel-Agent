from app.models.schemas import Activity, TripDay, TripPlan


def test_trip_plan_roundtrip():
    p = TripPlan(
        title="Test",
        summary="S",
        days=[
            TripDay(
                day_number=1,
                city="Barcelona",
                activities=[
                    Activity(
                        title="Museum",
                        source_ids=["abc"],
                        lat=41.4,
                        lon=2.17,
                    )
                ],
            )
        ],
    )
    d = p.model_dump()
    p2 = TripPlan.model_validate(d)
    assert p2.days[0].activities[0].title == "Museum"
