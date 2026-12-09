from datetime import datetime
from decimal import Decimal

import polars as pl

from transform import TRIP_COLUMNS, clean_trips


def test_cleaning_keeps_adjustments_nulls_and_unknown_locations():
    start = datetime(2024, 1, 2, 12)
    end = datetime(2024, 1, 2, 12, 15)
    source = pl.DataFrame(
        {
            "VendorID": [1] * 5,
            "tpep_pickup_datetime": [start, start, start, None, start],
            "tpep_dropoff_datetime": [end, end, end, end, start.replace(hour=11)],
            "passenger_count": [None, 1, 1, 1, 1],
            "trip_distance": [0.0, None, -2.0, 2.0, 2.0],
            "PULocationID": [999, 1, 1, 1, 1],
            "DOLocationID": [1] * 5,
            "payment_type": [1] * 5,
            "fare_amount": [-1.23, 2.37, 8.25, 10.0, 9.0],
            "tip_amount": [None, 0.20, 1.0, 1.0, 1.0],
            "total_amount": [-1.23, 2.57, 9.25, 11.0, 10.0],
        }
    )

    trips = clean_trips(source)

    assert tuple(trips.columns) == TRIP_COLUMNS
    assert trips.height == 2
    assert trips["pickup_datetime"].to_list() == [start, start]
    assert trips["pickup_location_id"].to_list() == [999, 1]
    assert trips["passenger_count"].to_list() == [None, 1]
    assert trips["trip_distance"].to_list() == [0.0, None]
    assert trips["fare_amount"].to_list() == [Decimal("-1.23"), Decimal("2.37")]
    assert trips["tip_amount"].to_list() == [None, Decimal("0.20")]


def test_cleaning_parses_local_timestamps_and_rounds_money_to_cents():
    source = pl.DataFrame(
        {
            "VendorID": [1, 2, 1],
            "tpep_pickup_datetime": [
                "2024-01-05 08:00:00",
                "not-a-timestamp",
                "2024-01-05 09:00:00",
            ],
            "tpep_dropoff_datetime": [
                "2024-01-05 08:25:00",
                "2024-01-05 08:30:00",
                "2024-01-05 09:10:00",
            ],
            "passenger_count": [2, 1, None],
            "trip_distance": [3.5, 1.0, 0.0],
            "PULocationID": [132, 132, 265],
            "DOLocationID": [236, 236, 265],
            "payment_type": [1, 1, 2],
            "fare_amount": [12.346, 5.0, -4.564],
            "tip_amount": [2.006, 0.0, None],
            "total_amount": [14.352, 5.0, -4.564],
        }
    )

    trips = clean_trips(source)

    assert trips.height == 2
    assert trips["pickup_datetime"].dtype == pl.Datetime("us")
    assert trips["fare_amount"].to_list() == [Decimal("12.35"), Decimal("-4.56")]
    assert trips["tip_amount"].to_list() == [Decimal("2.01"), None]
    assert trips["total_amount"].to_list() == [Decimal("14.35"), Decimal("-4.56")]
