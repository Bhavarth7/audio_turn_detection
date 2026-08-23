"""Canonical candidate-pause manifest schema and validation utilities."""

from __future__ import annotations

import hashlib
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


REQUIRED_FIELDS = {
    "candidate_id",
    "base_utterance_id",
    "audio_path",
    "audio_sha256",
    "candidate_time_ms",
    "turn_start_ms",
    "label",
    "language_mode",
    "synthetic",
    "source",
    "split",
    "supervision_type",
}

ALLOWED_LANGUAGE_MODES = {"hi", "en", "hinglish", "mar", "ben", "other"}
ALLOWED_SPLITS = {"train", "validation", "test"}
ALLOWED_SUPERVISION = {"clip_endpoint", "aligned_candidate", "human_candidate"}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Line {line_number} is not a JSON object.")
            records.append(value)
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _validate_record(record: dict[str, Any], index: int, root: Path, require_audio: bool) -> list[str]:
    errors: list[str] = []
    prefix = f"record[{index}]"
    missing = sorted(REQUIRED_FIELDS - record.keys())
    if missing:
        errors.append(f"{prefix}: missing fields {missing}")
        return errors

    if not isinstance(record["candidate_id"], str) or not record["candidate_id"].strip():
        errors.append(f"{prefix}: candidate_id must be a non-empty string")
    if record["label"] not in (0, 1) or isinstance(record["label"], bool):
        errors.append(f"{prefix}: label must be integer 0 or 1")
    if record["language_mode"] not in ALLOWED_LANGUAGE_MODES:
        errors.append(f"{prefix}: unsupported language_mode={record['language_mode']!r}")
    if record["split"] not in ALLOWED_SPLITS:
        errors.append(f"{prefix}: unsupported split={record['split']!r}")
    if record["supervision_type"] not in ALLOWED_SUPERVISION:
        errors.append(f"{prefix}: unsupported supervision_type={record['supervision_type']!r}")
    if not isinstance(record["synthetic"], bool):
        errors.append(f"{prefix}: synthetic must be boolean")

    for field in ("candidate_time_ms", "turn_start_ms"):
        if not isinstance(record[field], (int, float)) or isinstance(record[field], bool) or record[field] < 0:
            errors.append(f"{prefix}: {field} must be a non-negative number")
    if (
        isinstance(record["candidate_time_ms"], (int, float))
        and isinstance(record["turn_start_ms"], (int, float))
        and record["candidate_time_ms"] < record["turn_start_ms"]
    ):
        errors.append(f"{prefix}: candidate_time_ms precedes turn_start_ms")

    digest = record["audio_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
        errors.append(f"{prefix}: audio_sha256 must be a 64-character hexadecimal digest")

    if require_audio:
        audio_path = root / str(record["audio_path"])
        if not audio_path.is_file():
            errors.append(f"{prefix}: audio file not found: {audio_path}")
        elif isinstance(digest, str) and len(digest) == 64 and sha256_file(audio_path) != digest.lower():
            errors.append(f"{prefix}: audio SHA-256 mismatch")

    if record["supervision_type"] == "aligned_candidate":
        confidence = record.get("alignment_confidence")
        if not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
            errors.append(f"{prefix}: aligned_candidate requires alignment_confidence in [0, 1]")
    return errors


def validate_records(
    records: list[dict[str, Any]],
    root: Path = Path("."),
    require_audio: bool = False,
) -> dict[str, Any]:
    """Validate schema, file integrity and group leakage across splits."""
    errors: list[str] = []
    warnings: list[str] = []
    for index, record in enumerate(records):
        errors.extend(_validate_record(record, index, root, require_audio))

    ids = [record.get("candidate_id") for record in records]
    duplicates = sorted(value for value, count in Counter(ids).items() if value is not None and count > 1)
    if duplicates:
        errors.append(f"duplicate candidate_id values: {duplicates[:10]}")

    for group_field in ("base_utterance_id", "speaker_id", "conversation_id", "noise_asset_id"):
        split_by_group: dict[str, set[str]] = defaultdict(set)
        for record in records:
            group_value = record.get(group_field)
            split = record.get("split")
            if group_value not in (None, "") and split in ALLOWED_SPLITS:
                split_by_group[str(group_value)].add(str(split))
        leaked = sorted(group for group, splits in split_by_group.items() if len(splits) > 1)
        if leaked:
            errors.append(f"{group_field} crosses splits: {leaked[:10]}")

    missing_speakers = sum(record.get("speaker_id") in (None, "") for record in records)
    if records and missing_speakers:
        warnings.append(f"speaker_id missing for {missing_speakers}/{len(records)} records")
    clip_level = sum(record.get("supervision_type") == "clip_endpoint" for record in records)
    if clip_level:
        warnings.append(f"{clip_level} records are clip-level and must not be treated as time-aligned frame supervision")

    return {
        "valid": not errors,
        "num_records": len(records),
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "label": dict(sorted(Counter(str(record.get("label")) for record in records).items())),
            "language_mode": dict(sorted(Counter(str(record.get("language_mode")) for record in records).items())),
            "split": dict(sorted(Counter(str(record.get("split")) for record in records).items())),
            "supervision_type": dict(sorted(Counter(str(record.get("supervision_type")) for record in records).items())),
        },
    }


def validate_manifest(
    path: Path,
    require_audio: bool = False,
    root: Path | None = None,
) -> dict[str, Any]:
    project_root = (root or Path.cwd()).resolve()
    return validate_records(read_jsonl(path), root=project_root, require_audio=require_audio)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--require-audio", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("."), help="Base directory for audio_path values")
    args = parser.parse_args()
    report = validate_manifest(args.manifest.resolve(), require_audio=args.require_audio, root=args.root)
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
