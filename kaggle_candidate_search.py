from __future__ import annotations

import json
import time
from pathlib import Path

import requests


SEARCH_TERMS = [
    "machine predictive maintenance",
    "ai4i predictive maintenance",
    "aps failure scania",
    "pump sensor data",
    "steel plates faults",
    "hydraulic system condition monitoring",
    "manufacturing defect",
    "casting product defect",
    "wafer map defect",
    "steel surface defect",
    "industrial defect detection",
    "quality inspection manufacturing",
]


def load_token() -> str:
    env_path = Path(".env")
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    token = values.get("KAGGLE_API_TOKEN") or values.get("KAAGLE_API_TOKEN")
    if not token:
        raise RuntimeError("Kaggle API token was not found in .env")
    return token


def main() -> None:
    token = load_token()
    headers = {"Authorization": f"Bearer {token}"}
    collected: dict[str, dict] = {}
    output_path = Path("kaggle_candidate_search_results.json")

    for term in SEARCH_TERMS:
        params = {"search": term, "page": 1}
        response = None
        for attempt in range(4):
            response = requests.get(
                "https://www.kaggle.com/api/v1/datasets/list/",
                params=params,
                headers=headers,
                timeout=30,
            )
            print(f"{term}: {response.status_code} (attempt {attempt + 1})", flush=True)
            if response.status_code != 429:
                break
            time.sleep(120)
        if response is None:
            continue
        if response.status_code >= 400:
            print(f"skipping {term}: {response.status_code}", flush=True)
            continue

        for item in response.json():
            ref = item.get("ref")
            if not ref:
                continue
            if item.get("downloadCount", 0) >= 1000:
                collected[ref] = item
        output_path.write_text(
            json.dumps(
                sorted(
                    collected.values(),
                    key=lambda item: item.get("downloadCount", 0),
                    reverse=True,
                ),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        time.sleep(20)

    ranked = sorted(
        collected.values(),
        key=lambda item: (
            item.get("downloadCount", 0),
            item.get("voteCount", 0),
            item.get("kernelCount", 0),
        ),
        reverse=True,
    )

    output_path.write_text(
        json.dumps(ranked, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved {len(ranked)} datasets")
    for item in ranked[:30]:
        size_mb = item.get("totalBytes", 0) / 1024 / 1024
        print(
            f"{item.get('downloadCount', 0):>7} downloads | "
            f"{size_mb:>8.1f} MB | {item.get('ref')} | {item.get('title')}"
        )


if __name__ == "__main__":
    main()
