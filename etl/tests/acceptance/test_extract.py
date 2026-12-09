import io
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

import extract
from extract import extract_trips, extract_zones


def test_extract_trips_reads_local_parquet(tmp_path: Path):
    parquet_path = tmp_path / "sample.parquet"
    expected = pl.DataFrame(
        {
            "VendorID": [1, 2],
            "tpep_pickup_datetime": [datetime(2024, 1, 1, 9, 0), datetime(2024, 1, 1, 10, 0)],
            "tpep_dropoff_datetime": [datetime(2024, 1, 1, 9, 15), datetime(2024, 1, 1, 10, 20)],
            "fare_amount": [12.50, 18.00],
        }
    )
    expected.write_parquet(parquet_path)

    result = extract_trips(parquet_path, month="2024-01", download=False)

    assert result.height == 2
    assert result["VendorID"].to_list() == [1, 2]


def test_extract_trips_missing_explicit_source_raises_error(tmp_path: Path):
    missing = tmp_path / "does_not_exist.parquet"
    with pytest.raises(FileNotFoundError):
        extract_trips(missing, month="2024-01", download=False)


def test_extract_trips_downloads_atomically_when_default_missing(monkeypatch, tmp_path: Path):
    buf = io.BytesIO()
    pl.DataFrame({"VendorID": [1], "fare_amount": [15.25]}).write_parquet(buf)
    payload = buf.getvalue()
    seen_urls: list[str] = []

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_urlopen(url: str, timeout: float = 0):
        seen_urls.append(url)
        assert timeout > 0
        return FakeResponse(payload)

    monkeypatch.setattr(extract.urllib.request, "urlopen", fake_urlopen)
    target = tmp_path / "raw" / "yellow_taxi" / "yellow_tripdata_2024-01.parquet"

    df = extract_trips(target, month="2024-01", download=True)

    assert df.height == 1
    assert target.is_file()
    assert seen_urls == [
        "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"
    ]
    assert list(target.parent.glob("*.part")) == []


def test_extract_trips_cleans_up_temp_file_on_download_failure(monkeypatch, tmp_path: Path):
    def broken_urlopen(url: str, timeout: float = 0):
        raise OSError("network interrupted")

    monkeypatch.setattr(extract.urllib.request, "urlopen", broken_urlopen)
    target = tmp_path / "raw" / "yellow_taxi" / "yellow_tripdata_2024-01.parquet"

    with pytest.raises(OSError, match="network interrupted"):
        extract_trips(target, month="2024-01", download=True)

    assert not target.exists()
    assert list(target.parent.glob("*.part")) == []


def test_extract_zones_returns_typed_rows_and_checks_missing(tmp_path: Path):
    csv_path = tmp_path / "taxi_zone_lookup.csv"
    csv_path.write_text(
        "LocationID,Borough,Zone,service_zone\n"
        "1,EWR,Newark Airport,EWR\n"
        "264,Unknown,NV,\n",
        encoding="utf-8",
    )

    rows = extract_zones(csv_path, download=False)
    assert rows == [
        (1, "EWR", "Newark Airport", "EWR"),
        (264, "Unknown", "NV", None),
    ]

    with pytest.raises(FileNotFoundError):
        extract_zones(tmp_path / "missing_zones.csv", download=False)
