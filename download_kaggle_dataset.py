from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import requests


def load_token() -> str:
    values: dict[str, str] = {}
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    token = values.get("KAGGLE_API_TOKEN") or values.get("KAAGLE_API_TOKEN")
    if not token:
        raise RuntimeError("Kaggle API token was not found in .env")
    return token


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python download_kaggle_dataset.py <owner/dataset>")

    ref = sys.argv[1].strip()
    owner, slug = ref.split("/", 1)
    dataset_dir = Path("data") / slug
    dataset_dir.mkdir(parents=True, exist_ok=True)

    zip_path = dataset_dir / f"{slug}.zip"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{slug}"
    headers = {"Authorization": f"Bearer {load_token()}"}

    with requests.get(url, headers=headers, stream=True, timeout=120) as response:
        response.raise_for_status()
        with zip_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(dataset_dir)

    print(f"downloaded: {ref}")
    print(f"location: {dataset_dir}")
    for path in sorted(dataset_dir.rglob("*")):
        if path.is_file() and path != zip_path:
            print(f"{path.relative_to(dataset_dir)} ({path.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
