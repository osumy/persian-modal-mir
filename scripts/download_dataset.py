"""Download and extract the NAVA Persian Traditional Music dataset from Google Drive."""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.splitter import scan_nava_dataset, summarize_records


DEFAULT_GDRIVE_URL = (
    "https://drive.google.com/file/d/1-EFTQrF7VxZyMLy5_PtjuHfXBh505l6K/view?usp=drive_link"
)


def extract_gdrive_id(url_or_id: str) -> str:
    """Extract a Google Drive file ID from a share URL, usercontent URL, or raw ID."""
    m = re.search(r"/d/([a-zA-Z0-9_-]+)", url_or_id)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url_or_id)
    if m:
        return m.group(1)
    return url_or_id.strip()


def download_and_extract(
    url_or_id: str, output_dir: str | Path, keep_archive: bool = False
) -> Path:
    import gdown

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    data_dir = out_path / "Data"
    if data_dir.is_dir() and any(data_dir.iterdir()):
        print(f"Dataset already extracted at {out_path}; skipping download.")
        return out_path

    file_id = extract_gdrive_id(url_or_id)
    archive_path = out_path / "nava_dataset.zip"
    print(f"Downloading NAVA dataset (file_id={file_id}) to {archive_path}...")
    gdown.download(id=file_id, output=str(archive_path), quiet=False)

    print(f"Extracting {archive_path} into {out_path}...")
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(out_path)

    if not keep_archive and archive_path.is_file():
        archive_path.unlink()

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and inspect NAVA dataset.")
    parser.add_argument("--url", type=str, default=DEFAULT_GDRIVE_URL)
    parser.add_argument("--output-dir", type=str, default="./data/NAVA")
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    dataset_dir = download_and_extract(
        args.url, args.output_dir, keep_archive=args.keep_archive
    )
    records = scan_nava_dataset(dataset_dir)
    print(summarize_records(records, title="NAVA Dataset"))


if __name__ == "__main__":
    main()
