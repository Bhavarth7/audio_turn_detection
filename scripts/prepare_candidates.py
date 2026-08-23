"""Create a balanced 200-clip audit manifest from Smart Turn's training split."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import soundfile as sf

from turn_detection.manifest import sha256_file, validate_records, write_jsonl


DATASET = "pipecat-ai/smart-turn-data-v3.2-train"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAGE_CACHE = PROJECT_ROOT / "data" / "metadata_pages"
BASE_QUOTAS = {
    ("hi", 0): 30,
    ("hi", 1): 30,
    ("mar", 0): 20,
    ("mar", 1): 20,
    ("en", 0): 30,
    ("en", 1): 30,
    ("other", 0): 20,
    ("other", 1): 20,
}


def language_mode(code: str) -> str:
    return {"hin": "hi", "mar": "mar", "eng": "en", "ben": "ben"}.get(code, "other")


def filler_type(row: dict) -> str:
    mid, end = row.get("midfiller"), row.get("endfiller")
    if mid is None and end is None:
        return "unknown"
    if mid and end:
        return "mid+end"
    if mid:
        return "mid"
    if end:
        return "end"
    return "none"


def fetch_json_with_retry(url: str, attempts: int = 6) -> dict:
    for attempt in range(attempts):
        try:
            with urlopen(url, timeout=90) as response:  # noqa: S310 - fixed/validated HF URLs
                return json.load(response)
        except HTTPError as exc:
            if exc.code != 429 and not 500 <= exc.code < 600:
                raise
            if attempt == attempts - 1:
                raise
            retry_after = exc.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** (attempt + 1), 20)
            print(f"Hugging Face returned {exc.code}; retrying in {delay:.0f}s")
            time.sleep(delay)
        except (URLError, TimeoutError):
            if attempt == attempts - 1:
                raise
            time.sleep(min(2 ** (attempt + 1), 20))
    raise RuntimeError("Unreachable retry state")


def fetch_bytes_with_retry(url: str, attempts: int = 6) -> bytes:
    for attempt in range(attempts):
        try:
            with urlopen(url, timeout=120) as response:  # noqa: S310 - URL supplied by HF API
                return response.read()
        except HTTPError as exc:
            if exc.code != 429 and not 500 <= exc.code < 600:
                raise
            if attempt == attempts - 1:
                raise
            delay = min(2 ** (attempt + 1), 20)
            print(f"Audio download returned {exc.code}; retrying in {delay}s")
            time.sleep(delay)
        except (URLError, TimeoutError):
            if attempt == attempts - 1:
                raise
            time.sleep(min(2 ** (attempt + 1), 20))
    raise RuntimeError("Unreachable retry state")


def fetch_page(offset: int, length: int = 100) -> list[dict]:
    PAGE_CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = PAGE_CACHE / f"rows_{offset}_{length}.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    encoded = quote(DATASET, safe="")
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset={encoded}&config=default&split=train&offset={offset}&length={length}"
    )
    rows = fetch_json_with_retry(url)["rows"]
    cache_path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def fetch_filtered_page(where: str, offset: int, length: int = 100) -> list[dict]:
    query = urlencode(
        {
            "dataset": DATASET,
            "config": "default",
            "split": "train",
            "where": where,
            "offset": offset,
            "length": length,
        }
    )
    return fetch_json_with_retry(f"https://datasets-server.huggingface.co/filter?{query}")["rows"]


def select_rows_filtered(quotas: dict[tuple[str, int], int]) -> list[dict]:
    conditions = {
        "hi": '"language"=\'hin\'',
        "mar": '"language"=\'mar\'',
        "en": '"language"=\'eng\'',
        "other": '"language" NOT IN (\'hin\',\'mar\',\'eng\')',
    }
    selected: list[dict] = []
    for (group, label), quota in sorted(quotas.items()):
        endpoint = "true" if label == 1 else "false"
        where = f"{conditions[group]} AND \"endpoint_bool\"={endpoint}"
        group_rows: list[dict] = []
        for offset in range(0, quota, 100):
            group_rows.extend(fetch_filtered_page(where, offset, min(100, quota - offset)))
            time.sleep(0.2)
        if len(group_rows) != quota:
            raise RuntimeError(f"Filter returned {len(group_rows)}/{quota} rows for {(group, label)}")
        selected.extend(group_rows)
        print(f"Selected {group}/{label}: {len(group_rows)}")
    return selected


def select_rows(max_scan: int, quotas: dict[tuple[str, int], int], page_size: int = 100) -> list[dict]:
    selected: list[dict] = []
    counts: Counter[tuple[str, int]] = Counter()
    target_total = sum(quotas.values())

    for offset in range(0, max_scan, page_size):
        for item in fetch_page(offset, min(page_size, max_scan - offset)):
            row = item["row"]
            key = (language_mode(row["language"]), int(row["endpoint_bool"]))
            if key in quotas and counts[key] < quotas[key]:
                selected.append(item)
                counts[key] += 1
        if len(selected) == target_total:
            break
        if (offset + page_size) % 500 == 0:
            print(f"Scanned {offset + page_size} rows; selected {len(selected)}/{target_total}")
        time.sleep(0.05)

    missing = {str(key): quota - counts[key] for key, quota in quotas.items() if counts[key] < quota}
    if missing:
        raise RuntimeError(f"Could not fill quotas after scanning {max_scan} rows: {missing}")
    return selected


def download_audio(item: dict, audio_dir: Path) -> tuple[Path, sf.SoundFile]:
    row = item["row"]
    output = audio_dir / f"{row['id']}.flac"
    if not output.exists():
        audio_url = row["audio"][0]["src"]
        output.write_bytes(fetch_bytes_with_retry(audio_url))
    return output, sf.info(output)


def build_record(item: dict, audio_path: Path, info: sf.SoundFile, project_root: Path) -> dict:
    row = item["row"]
    duration_ms = round(info.frames * 1000.0 / info.samplerate, 2)
    return {
        "candidate_id": row["id"],
        "base_utterance_id": row["id"],
        "audio_path": audio_path.relative_to(project_root).as_posix(),
        "audio_sha256": sha256_file(audio_path),
        "candidate_time_ms": duration_ms,
        "turn_start_ms": 0.0,
        "label": int(row["endpoint_bool"]),
        "language_mode": language_mode(row["language"]),
        "language_code": row["language"],
        "speaker_id": None,
        "conversation_id": None,
        "pause_ms": None,
        "filler_type": filler_type(row),
        "midfiller": row.get("midfiller"),
        "endfiller": row.get("endfiller"),
        "synthetic": bool(row["synthetic"]),
        "noise_type": None,
        "noise_asset_id": None,
        "snr_db": None,
        "source": row["dataset"],
        "source_row_idx": item["row_idx"],
        "dataset_repo": DATASET,
        "split": "train",
        "supervision_type": "clip_endpoint",
        "alignment_confidence": None,
        "sample_rate": info.samplerate,
        "duration_ms": duration_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-scan", type=int, default=10_000)
    parser.add_argument("--scale", type=int, default=1, help="Multiply the base 200-clip quotas")
    parser.add_argument("--selection", choices=["filter", "scan"], default="filter")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/audit_200.jsonl"))
    parser.add_argument("--audio-dir", type=Path, default=Path("data/audit_200"))
    parser.add_argument("--report", type=Path, default=Path("reports/audit_200_validation.json"))
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    manifest_path = (project_root / args.manifest).resolve()
    audio_dir = (project_root / args.audio_dir).resolve()
    report_path = (project_root / args.report).resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)

    if args.scale < 1:
        parser.error("--scale must be at least 1")
    quotas = {key: value * args.scale for key, value in BASE_QUOTAS.items()}
    selected = select_rows_filtered(quotas) if args.selection == "filter" else select_rows(args.max_scan, quotas)
    records = []
    for number, item in enumerate(selected, start=1):
        audio_path, info = download_audio(item, audio_dir)
        records.append(build_record(item, audio_path, info, project_root))
        if number % 25 == 0:
            print(f"Prepared {number}/{len(selected)} clips")

    write_jsonl(manifest_path, records)
    report = validate_records(records, root=project_root, require_audio=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["valid"]:
        raise RuntimeError(f"Manifest validation failed: {report['errors'][:5]}")
    print(f"Wrote {manifest_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
