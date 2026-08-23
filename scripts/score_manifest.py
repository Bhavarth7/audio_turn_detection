"""Score a candidate manifest with the backend currently used by Gradio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf

from turn_detection.baseline import predict_turn
from turn_detection.manifest import read_jsonl, write_jsonl
from turn_detection.metrics import endpoint_metrics, slice_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--predictions", type=Path, default=Path("reports/audit_200_predictions.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("reports/audit_200_baseline.json"))
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    records = read_jsonl(args.manifest)
    predictions = []
    failures = []
    for record in records:
        audio_path = project_root / record["audio_path"]
        samples, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
        try:
            prediction = predict_turn((sample_rate, samples), threshold=args.threshold)
        except ValueError as exc:
            failures.append({"candidate_id": record["candidate_id"], "error": str(exc)})
            continue
        predictions.append(
            {
                **record,
                "p_complete": prediction.p_complete,
                "predicted_label": int(prediction.decision == "COMPLETE"),
                "latency_ms": prediction.latency_ms,
                "backend": prediction.backend,
            }
        )

    report = {
        "backend": "acoustic-heuristic-v0",
        "fixed_threshold": args.threshold,
        "failures": failures,
        "overall": endpoint_metrics(predictions, args.threshold),
        "slices": slice_metrics(predictions, args.threshold),
    }
    write_jsonl(args.predictions, predictions)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"Failures: {len(failures)}")


if __name__ == "__main__":
    main()
