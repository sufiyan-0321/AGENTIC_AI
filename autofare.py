"""autofare.py - Fictional Ahmedabad Auto-Rickshaw fare tools."""


def estimate_fare(distance_km, waiting_minutes=0, is_night=False):
    if distance_km < 0 or waiting_minutes < 0:
        raise ValueError("distance_km and waiting_minutes must be non-negative")
    extra_km = max(0.0, float(distance_km) - 1.5)
    fare = 30.0 + (extra_km * 14.0) + (float(waiting_minutes) * 2.0)
    if is_night:
        fare *= 1.25
    return int(round(fare))


def split_fare(total, riders):
    if riders <= 0:
        raise ValueError("riders must be at least 1")
    return round(float(total) / int(riders), 2)


def tip_suggestion(total):
    if total < 0:
        raise ValueError("total must be non-negative")
    return int(max(5, round(float(total) * 0.05)))


if __name__ == "__main__":
    assert estimate_fare(1.0, 0, False) == 30
    assert estimate_fare(1.5, 5, False) == 40
    assert estimate_fare(7.2, 6, True) == 152
    assert split_fare(150, 3) == 50.0
    assert tip_suggestion(60) == 5
    assert tip_suggestion(240) == 12
    print("All 6 assert tests passed!")
