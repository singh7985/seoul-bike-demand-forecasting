"""Download the Seoul Bike Sharing Demand dataset (UCI ML Repository id 560).

Downloads the official archive package directly from the University of
California, Irvine Machine Learning Repository and extracts the raw CSV file
unmodified. The original file is encoded as cp1252 (Windows-1252) because
several column headers contain the degree sign; this script preserves the
original bytes rather than re-encoding them.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip"
)
RAW_CSV_NAME_IN_ARCHIVE = "SeoulBikeData.csv"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "SeoulBikeData.csv"

# The archive stores the CSV as cp1252 (Windows-1252). This is required to
# correctly decode the degree sign in column headers such as
# "Temperature(°C)". The encoding is documented here rather than rewriting
# the raw file.
RAW_CSV_ENCODING = "cp1252"


def download_archive(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        return response.read()


def extract_csv_bytes(archive_bytes: bytes, member_name: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        with archive.open(member_name) as member:
            return member.read()


def save_raw_csv(csv_bytes: bytes, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(csv_bytes)


def main() -> None:
    archive_bytes = download_archive(DATASET_URL)
    csv_bytes = extract_csv_bytes(archive_bytes, RAW_CSV_NAME_IN_ARCHIVE)
    save_raw_csv(csv_bytes, RAW_DATA_PATH)
    print(f"Saved raw dataset to: {RAW_DATA_PATH}")
    print(f"Raw file size in bytes: {RAW_DATA_PATH.stat().st_size}")
    print(f"Raw file encoding: {RAW_CSV_ENCODING}")


if __name__ == "__main__":
    main()
