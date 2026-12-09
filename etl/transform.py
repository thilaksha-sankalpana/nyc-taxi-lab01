import polars as pl

COLUMN_MAPPING = {
    "VendorID": "vendor_id",
    "tpep_pickup_datetime": "pickup_datetime",
    "tpep_dropoff_datetime": "dropoff_datetime",
    "passenger_count": "passenger_count",
    "trip_distance": "trip_distance",
    "PULocationID": "pickup_location_id",
    "DOLocationID": "dropoff_location_id",
    "payment_type": "payment_type",
    "fare_amount": "fare_amount",
    "tip_amount": "tip_amount",
    "total_amount": "total_amount",
}

TRIP_COLUMNS = (
    "vendor_id",
    "pickup_datetime",
    "dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "pickup_location_id",
    "dropoff_location_id",
    "payment_type",
    "fare_amount",
    "tip_amount",
    "total_amount",
)

INT_COLUMNS = (
    "vendor_id",
    "passenger_count",
    "pickup_location_id",
    "dropoff_location_id",
    "payment_type",
)

MONEY_COLUMNS = ("fare_amount", "tip_amount", "total_amount")


def _to_local_timestamp(column: str, dtype: pl.DataType) -> pl.Expr:
    """Parse or normalize timestamps as timezone-naive local wall-clock times."""
    expr = pl.col(column)
    if isinstance(dtype, pl.Datetime):
        return expr.dt.replace_time_zone(None).cast(pl.Datetime("us"))
    return (
        expr.cast(pl.String, strict=False)
        .str.to_datetime(strict=False, time_unit="us")
        .dt.replace_time_zone(None)
    )


def _to_money_cents(column: str, dtype: pl.DataType) -> pl.Expr:
    """Cast currency fields to USD cents precision (NUMERIC(14, 2)), keeping NULLs."""
    expr = pl.col(column)
    if isinstance(dtype, pl.Decimal):
        return expr.round(2).cast(pl.Decimal(14, 2))
    return (
        expr.cast(pl.Float64, strict=False)
        .fill_nan(None)
        .round(2)
        .cast(pl.Decimal(14, 2))
    )


def clean_trips(source: pl.DataFrame) -> pl.DataFrame:
    """Apply the cleaning policy and return columns aligned with raw.yellow_taxi_trips.

    Acceptance rules:
    - Reject rows with missing/unparseable pickup or drop-off timestamps.
    - Reject rows with reversed timestamps (dropoff_datetime < pickup_datetime).
    - Reject rows with negative trip_distance (< 0).
    - Keep zero-distance trips, nullable measures (passenger_count, tip_amount, etc.),
      unknown zone IDs, and legitimate negative fare adjustments/refunds.
    """
    missing = [name for name in COLUMN_MAPPING if name not in source.columns]
    if missing:
        raise ValueError(f"Missing required TLC source columns: {', '.join(missing)}")

    renamed = source.select(list(COLUMN_MAPPING)).rename(COLUMN_MAPPING)
    schema = renamed.schema

    typed = renamed.with_columns(
        *(pl.col(col).cast(pl.Int32) for col in INT_COLUMNS),
        _to_local_timestamp("pickup_datetime", schema["pickup_datetime"]).alias("pickup_datetime"),
        _to_local_timestamp("dropoff_datetime", schema["dropoff_datetime"]).alias("dropoff_datetime"),
        pl.col("trip_distance").cast(pl.Float64, strict=False).fill_nan(None).alias("trip_distance"),
        *(_to_money_cents(col, schema[col]).alias(col) for col in MONEY_COLUMNS),
    )

    accepted = typed.filter(
        pl.col("pickup_datetime").is_not_null()
        & pl.col("dropoff_datetime").is_not_null()
        & (pl.col("dropoff_datetime") >= pl.col("pickup_datetime"))
        & (pl.col("trip_distance").is_null() | (pl.col("trip_distance") >= 0))
    )
    return accepted.select(TRIP_COLUMNS)
