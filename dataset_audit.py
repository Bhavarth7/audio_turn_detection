"""Fetch lightweight metadata from the Hugging Face datasets-server API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


API = "https://datasets-server.huggingface.co"
DATASETS = {
    "train": "pipecat-ai/smart-turn-data-v3.2-train",
    "test": "pipecat-ai/smart-turn-data-v3.2-test",
}


def fetch_json(url: str) -> dict:
    with urlopen(url, timeout=60) as response:  # noqa: S310 - fixed HF endpoint
        return json.load(response)


def fetch_statistics(dataset: str) -> dict:
    encoded = quote(dataset, safe="")
    url = f"{API}/statistics?dataset={encoded}&config=default&split=train"
    return fetch_json(url)


def summarize(payload: dict) -> dict:
    columns = {
        item["column_name"]: item.get("column_statistics", {})
        for item in payload.get("statistics", [])
    }
    return {
        "num_examples_scanned": payload.get("num_examples"),
        "partial": payload.get("partial", False),
        "audio": columns.get("audio", {}),
        "labels": columns.get("endpoint_bool", {}).get("frequencies", {}),
        "languages": columns.get("language", {}).get("frequencies", {}),
        "sources": columns.get("dataset", {}).get("frequencies", {}),
        "synthetic": columns.get("synthetic", {}).get("frequencies", {}),
        "midfiller": columns.get("midfiller", {}),
        "endfiller": columns.get("endfiller", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("reports/dataset_stats.json"))
    args = parser.parse_args()

    result = {name: summarize(fetch_statistics(repo)) for name, repo in DATASETS.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {args.output}")
    if result["train"]["partial"]:
        print("Warning: Hugging Face returned partial training statistics; do not treat them as full-corpus counts.")


if __name__ == "__main__":
    main()

