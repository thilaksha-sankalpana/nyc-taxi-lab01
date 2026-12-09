# NIBM Data Engineering Fundamentals

This repository accompanies the NIBM HND Data Science data engineering module.
The practical branches build a local data platform using NYC Taxi and Limousine
Commission trip and zone data.

This branch contains the starter exercise for [Lecture 02 — ETL](docs/lectures/02-etl.md).
Start with [project and database setup](docs/setup.md), then review the
[dataset and cleaning contract](docs/datasets.md).

Lecture 01 is orientation. Each practical lecture uses a template and a complete
branch. In the course sequence, ETL leads into data modeling, incremental loading,
orchestration, distributed processing, data quality, governance and architecture.
Lecture 07 on streaming is deferred.

## Lab 01 Results

- **Pytest (smoke + acceptance)**: 12 passed (`uv run --locked python -m pytest -q`).
- **Pytest (integration on `nibm_l02_fixture`)**: 4 passed (`test_database.py` and `test_load.py` covering `COPY` rollback, repeated zone loads, and trip append behavior).
- **Official January 2024 load (`nibm_l02`)**:
  - Taxi zones: `265` loaded (`raw.taxi_zones`).
  - Yellow Taxi trips: `2,964,624` source rows, `2,964,568` accepted and inserted (`56` rejected), `0` invalid timestamps or negative distances, meter fare sum `53,880,405.30`.
- **Why negative fares survive**: Negative fare rows represent real billing adjustments, refunds, or disputed fare corrections in the TLC data, so keeping them in raw storage preserves accurate fare totals for downstream analysis.
- **Why a raw trip rerun appends**: TLC trip records have no reliable natural trip ID, so `raw.yellow_taxi_trips` assigns a generated `trip_id` and `load_trips` uses `COPY` to append rows without deduplication.
