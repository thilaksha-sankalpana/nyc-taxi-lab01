from datetime import datetime
from decimal import Decimal
from pathlib import Path

import polars as pl
import psycopg

from extract import extract_trips
from load import load_trips, load_zones
from transform import clean_trips


def _build_fixture_parquet(path: Path) -> Path:
    start = datetime(2024, 1, 10, 9, 0)
    end = datetime(2024, 1, 10, 9, 20)
    pl.DataFrame(
        {
            "VendorID": [1, 2, 1, 2, 1],
            "tpep_pickup_datetime": [start, start, start, None, start],
            "tpep_dropoff_datetime": [end, end, end, end, datetime(2024, 1, 10, 8, 45)],
            "passenger_count": [None, 2, 1, 1, 1],
            "trip_distance": [0.0, 4.25, -1.5, 2.0, 1.0],
            "PULocationID": [999, 1, 1, 1, 1],
            "DOLocationID": [2, 2, 2, 2, 2],
            "payment_type": [1, 1, 2, 1, 1],
            "fare_amount": [-3.50, 18.75, 10.0, 9.0, 8.0],
            "tip_amount": [None, 3.25, 0.0, 0.0, 0.0],
            "total_amount": [-3.50, 22.00, 10.0, 9.0, 8.0],
        }
    ).write_parquet(path)
    return path


def test_copy_rollback_leaves_prior_trip_count_intact(tmp_path: Path):
    fixture = _build_fixture_parquet(tmp_path / "fixture.parquet")
    trips = clean_trips(extract_trips(fixture, month="2024-01", download=False))
    assert trips.height == 2

    with psycopg.connect(connect_timeout=5, autocommit=True) as conn:
        before = conn.execute("SELECT count(*) FROM raw.yellow_taxi_trips").fetchone()[0]
        with conn.transaction(force_rollback=True):
            inserted = load_trips(conn, trips)
            assert inserted == 2
            inside = conn.execute("SELECT count(*) FROM raw.yellow_taxi_trips").fetchone()[0]
            assert inside == before + 2

        after = conn.execute("SELECT count(*) FROM raw.yellow_taxi_trips").fetchone()[0]
        assert after == before


def test_load_zones_handles_repeated_keys_safely():
    sample_zones = [
        (1, "EWR", "Newark Airport", "EWR"),
        (2, "Queens", "Jamaica Bay", "Boro Zone"),
    ]
    updated_zones = [
        (1, "EWR", "Newark Airport", "EWR"),
        (2, "Queens", "Jamaica Bay", "Updated Zone"),
    ]

    with psycopg.connect(connect_timeout=5, autocommit=True) as conn:
        with conn.transaction(force_rollback=True):
            assert load_zones(conn, sample_zones) == 2
            count_first = conn.execute(
                "SELECT count(*) FROM raw.taxi_zones WHERE location_id IN (1, 2)"
            ).fetchone()[0]
            assert count_first == 2

            assert load_zones(conn, updated_zones) == 2
            count_second = conn.execute(
                "SELECT count(*) FROM raw.taxi_zones WHERE location_id IN (1, 2)"
            ).fetchone()[0]
            service_zone = conn.execute(
                "SELECT service_zone FROM raw.taxi_zones WHERE location_id = 2"
            ).fetchone()[0]
            assert count_second == 2
            assert service_zone == "Updated Zone"


def test_load_trips_appends_rows_on_repeat_run(tmp_path: Path):
    fixture = _build_fixture_parquet(tmp_path / "fixture_repeat.parquet")
    trips = clean_trips(extract_trips(fixture, month="2024-01", download=False))
    assert trips.height == 2

    with psycopg.connect(connect_timeout=5, autocommit=True) as conn:
        with conn.transaction(force_rollback=True):
            before = conn.execute("SELECT count(*) FROM raw.yellow_taxi_trips").fetchone()[0]
            first = load_trips(conn, trips)
            mid = conn.execute("SELECT count(*) FROM raw.yellow_taxi_trips").fetchone()[0]
            second = load_trips(conn, trips)
            after = conn.execute("SELECT count(*) FROM raw.yellow_taxi_trips").fetchone()[0]
            fare_sum = conn.execute(
                "SELECT sum(fare_amount) FROM raw.yellow_taxi_trips"
            ).fetchone()[0]

            assert first == 2
            assert second == 2
            assert mid == before + 2
            assert after == before + 4
            if before == 0:
                assert fare_sum == Decimal("30.50")
