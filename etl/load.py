from collections.abc import Sequence

import polars as pl
from psycopg import Connection, sql

from extract import ZoneRow
from transform import TRIP_COLUMNS

COPY_CHUNK_ROWS = 50_000


def load_trips(conn: Connection, trips: pl.DataFrame) -> int:
    """Append accepted trips via PostgreSQL COPY and return the number written.

    The caller owns the transaction so any failure rolls back the entire batch.
    PostgreSQL generates trip_id automatically via its identity column.
    """
    if trips.is_empty():
        return 0

    ordered = trips.select(TRIP_COLUMNS)
    statement = sql.SQL(
        "COPY raw.yellow_taxi_trips ({}) FROM STDIN WITH (FORMAT CSV)"
    ).format(sql.SQL(", ").join(map(sql.Identifier, TRIP_COLUMNS)))

    with conn.cursor() as cur:
        with cur.copy(statement) as copy:
            for chunk in ordered.iter_slices(n_rows=COPY_CHUNK_ROWS):
                copy.write(chunk.write_csv(include_header=False, null_value=""))
        return cur.rowcount if cur.rowcount >= 0 else ordered.height


def load_zones(conn: Connection, zones: Sequence[ZoneRow]) -> int:
    """Upsert taxi zone reference rows so existing location_id keys can safely reload."""
    if not zones:
        return 0

    statement = """
        INSERT INTO raw.taxi_zones (location_id, borough, zone, service_zone)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (location_id) DO UPDATE SET
            borough = EXCLUDED.borough,
            zone = EXCLUDED.zone,
            service_zone = EXCLUDED.service_zone
    """
    with conn.cursor() as cur:
        cur.executemany(statement, zones)
    return len(zones)
