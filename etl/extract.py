import csv
import os
import tempfile
import urllib.request
from pathlib import Path

import polars as pl

TRIP_URL_TEMPLATE = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
)
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
DOWNLOAD_TIMEOUT_SECONDS = 60
CHUNK_SIZE = 1024 * 1024

ZoneRow = tuple[int, str, str, str | None]


def _download_atomic(url: str, destination: Path, *, timeout: float = DOWNLOAD_TIMEOUT_SECONDS) -> Path:
    """Download a file to a temporary sibling path and atomically move it on success."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".part",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            with urllib.request.urlopen(url, timeout=timeout) as response:
                while chunk := response.read(CHUNK_SIZE):
                    handle.write(chunk)
        os.replace(tmp_path, destination)
        tmp_path = None
        return destination
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def extract_trips(source: Path, *, month: str, download: bool) -> pl.DataFrame:
    """Read a local Parquet file, downloading the requested month if allowed."""
    if not source.is_file():
        if not download:
            raise FileNotFoundError(f"Source Parquet file not found: {source}")
        _download_atomic(TRIP_URL_TEMPLATE.format(month=month), source)
    return pl.read_parquet(source)


def extract_zones(source: Path, *, download: bool = True) -> list[ZoneRow]:
    """Read taxi zone lookup rows from CSV, downloading the default file if missing."""
    if not source.is_file():
        if not download:
            raise FileNotFoundError(f"Taxi zone CSV file not found: {source}")
        _download_atomic(ZONES_URL, source)

    zones: list[ZoneRow] = []
    seen_ids: set[int] = set()
    with source.open(mode="r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            location_id = int(row["LocationID"])
            if location_id in seen_ids:
                raise ValueError(f"Duplicate LocationID in zone lookup: {location_id}")
            seen_ids.add(location_id)
            borough = (row.get("Borough") or "").strip()
            zone = (row.get("Zone") or "").strip()
            if not borough or not zone:
                raise ValueError(f"Missing borough or zone name for LocationID {location_id}")
            service_zone = (row.get("service_zone") or "").strip() or None
            zones.append((location_id, borough, zone, service_zone))

    if not zones:
        raise ValueError(f"Taxi zone CSV is empty: {source}")
    return zones
