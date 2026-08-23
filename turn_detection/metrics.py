"""Endpoint metrics, slice reports and false-completion-constrained threshold search."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Iterable

from turn_detection.manifest import read_jsonl


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def endpoint_metrics(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    if not records:
        raise ValueError("No prediction records supplied.")
    tp = tn = fp = fn = 0
    brier_sum = log_loss_sum = 0.0
    delays: list[float] = []

    for index, record in enumerate(records):
        label = record.get("label")
        probability = record.get("p_complete")
        if label not in (0, 1) or isinstance(label, bool):
            raise ValueError(f"record[{index}] has invalid label")
        if not isinstance(probability, (int, float)) or isinstance(probability, bool) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"record[{index}] has invalid p_complete")

        predicted = int(probability >= threshold)
        if label == 1 and predicted == 1:
            tp += 1
        elif label == 0 and predicted == 0:
            tn += 1
        elif label == 0 and predicted == 1:
            fp += 1
        else:
            fn += 1

        brier_sum += (probability - label) ** 2
        clipped = min(max(float(probability), 1e-7), 1.0 - 1e-7)
        log_loss_sum += -(label * math.log(clipped) + (1 - label) * math.log(1.0 - clipped))

        if label == 1 and predicted == 1 and record.get("decision_time_ms") is not None and record.get("true_eou_time_ms") is not None:
            delays.append(float(record["decision_time_ms"]) - float(record["true_eou_time_ms"]))

    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    incomplete_recall = _ratio(tn, tn + fp)
    false_completion_rate = _ratio(fp, fp + tn)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else 0.0 if precision == 0 or recall == 0 else None
    )
    balanced_accuracy = (
        0.5 * (recall + incomplete_recall)
        if recall is not None and incomplete_recall is not None
        else None
    )
    return {
        "threshold": round(threshold, 6),
        "num_records": len(records),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "false_completion_rate": false_completion_rate,
        "false_completions_per_100_candidates": 100.0 * false_completion_rate if false_completion_rate is not None else None,
        "endpoint_recall": recall,
        "incomplete_recall": incomplete_recall,
        "endpoint_precision": precision,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "brier_score": brier_sum / len(records),
        "log_loss": log_loss_sum / len(records),
        "detection_delay_ms": {
            "count": len(delays),
            "median": median(delays) if delays else None,
            "p95": _percentile(delays, 0.95),
        },
    }


def select_threshold(
    records: list[dict[str, Any]],
    max_false_completion_rate: float = 0.02,
    thresholds: Iterable[float] | None = None,
) -> dict[str, Any]:
    if not 0.0 <= max_false_completion_rate <= 1.0:
        raise ValueError("max_false_completion_rate must be in [0, 1]")
    candidates = list(thresholds) if thresholds is not None else [value / 100 for value in range(50, 100)]
    reports = [endpoint_metrics(records, threshold) for threshold in candidates]
    feasible = [
        report
        for report in reports
        if report["false_completion_rate"] is not None
        and report["false_completion_rate"] <= max_false_completion_rate
    ]
    if not feasible:
        raise ValueError("No threshold satisfies the false-completion constraint.")
    chosen = sorted(
        feasible,
        key=lambda report: (
            -(report["endpoint_recall"] if report["endpoint_recall"] is not None else -1.0),
            -(report["f1"] if report["f1"] is not None else -1.0),
            report["threshold"],
        ),
    )[0]
    return {
        "constraint": {"max_false_completion_rate": max_false_completion_rate},
        "selected": chosen,
        "num_thresholds_evaluated": len(reports),
        "num_feasible": len(feasible),
    }


def slice_metrics(
    records: list[dict[str, Any]],
    threshold: float,
    fields: Iterable[str] = ("language_mode", "synthetic", "filler_type", "source"),
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for field in fields:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            groups[str(record.get(field, "missing"))].append(record)
        result[field] = {
            value: endpoint_metrics(group_records, threshold)
            for value, group_records in sorted(groups.items())
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, help="JSONL with label and p_complete")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--max-fcr", type=float, default=0.02)
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    args = parser.parse_args()

    records = read_jsonl(args.predictions)
    selection = select_threshold(records, args.max_fcr) if args.threshold is None else None
    threshold = args.threshold if args.threshold is not None else selection["selected"]["threshold"]
    report = {
        "overall": endpoint_metrics(records, threshold),
        "threshold_selection": selection,
        "slices": slice_metrics(records, threshold),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
