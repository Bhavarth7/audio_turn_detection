"""Train a frozen-Whisper endpoint head on a local candidate manifest."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch import nn

from turn_detection.baseline import preprocess_audio
from turn_detection.manifest import read_jsonl
from turn_detection.metrics import endpoint_metrics, select_threshold, slice_metrics
from turn_detection.model import BASE_MODEL, EndpointHead, WhisperEmbedder


def stratified_split(records: list[dict[str, Any]], validation_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    strata: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        strata[(record["language_mode"], int(record["label"]))].append(index)

    train_indices: list[int] = []
    validation_indices: list[int] = []
    for key, indices in sorted(strata.items()):
        ordered = sorted(
            indices,
            key=lambda index: hashlib.sha256(f"{seed}:{records[index]['candidate_id']}".encode()).hexdigest(),
        )
        validation_count = max(1, round(len(ordered) * validation_fraction))
        if validation_count >= len(ordered):
            raise ValueError(f"Stratum {key} is too small for the requested split.")
        validation_indices.extend(ordered[:validation_count])
        train_indices.extend(ordered[validation_count:])
    return sorted(train_indices), sorted(validation_indices)


def _manifest_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_waveform(project_root: Path, record: dict[str, Any]) -> np.ndarray:
    samples, sample_rate = sf.read(project_root / record["audio_path"], dtype="float32", always_2d=False)
    processed, _, _ = preprocess_audio((sample_rate, samples))
    return processed


def load_or_create_embeddings(
    records: list[dict[str, Any]],
    manifest_path: Path,
    cache_path: Path,
    model_cache: Path,
    batch_size: int,
) -> torch.Tensor:
    digest = _manifest_digest(manifest_path)
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached.get("manifest_sha256") == digest and cached.get("base_model") == BASE_MODEL:
            print(f"Using cached embeddings: {cache_path}")
            return cached["embeddings"]

    print(f"Loading frozen encoder: {BASE_MODEL}")
    embedder = WhisperEmbedder(cache_dir=model_cache, device="cpu")
    project_root = Path(__file__).resolve().parent.parent
    batches = []
    for start in range(0, len(records), batch_size):
        batch_records = records[start : start + batch_size]
        waveforms = [load_waveform(project_root, record) for record in batch_records]
        batches.append(embedder.encode(waveforms))
        print(f"Encoded {min(start + batch_size, len(records))}/{len(records)}")
    embeddings = torch.cat(batches, dim=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "manifest_sha256": digest,
            "base_model": BASE_MODEL,
            "candidate_ids": [record["candidate_id"] for record in records],
            "embeddings": embeddings,
        },
        cache_path,
    )
    return embeddings


def records_with_probabilities(records: list[dict[str, Any]], probabilities: torch.Tensor, indices: list[int]) -> list[dict[str, Any]]:
    return [
        {**records[index], "p_complete": float(probabilities[position])}
        for position, index in enumerate(indices)
    ]


def train_head(
    embeddings: torch.Tensor,
    records: list[dict[str, Any]],
    train_indices: list[int],
    validation_indices: list[int],
    epochs: int,
    learning_rate: float,
    false_positive_cost: float,
    max_fcr: float,
    seed: int,
) -> tuple[EndpointHead, dict[str, Any]]:
    torch.manual_seed(seed)
    random.seed(seed)
    head = EndpointHead(feature_dim=embeddings.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=1e-3)
    loss_function = nn.BCEWithLogitsLoss(reduction="none")
    train_x = embeddings[train_indices]
    train_y = torch.tensor([records[index]["label"] for index in train_indices], dtype=torch.float32)
    validation_x = embeddings[validation_indices]
    validation_y = torch.tensor([records[index]["label"] for index in validation_indices], dtype=torch.float32)

    best_state = copy.deepcopy(head.state_dict())
    best_score = (-1.0, -1.0)
    best_report: dict[str, Any] | None = None
    patience = 30
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(train_x))
        epoch_losses = []
        for start in range(0, len(order), 32):
            indices = order[start : start + 32]
            logits = head(train_x[indices])
            targets = train_y[indices]
            sample_weights = torch.where(targets == 0, false_positive_cost, 1.0)
            loss = (loss_function(logits, targets) * sample_weights).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))

        head.eval()
        with torch.inference_mode():
            probabilities = torch.sigmoid(head(validation_x))
        validation_records = records_with_probabilities(records, probabilities, validation_indices)
        selection = select_threshold(validation_records, max_false_completion_rate=max_fcr)
        selected = selection["selected"]
        score = (
            selected["endpoint_recall"] if selected["endpoint_recall"] is not None else -1.0,
            selected["f1"] if selected["f1"] is not None else -1.0,
        )
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(head.state_dict())
            best_report = {
                "epoch": epoch,
                "mean_train_loss": sum(epoch_losses) / len(epoch_losses),
                "threshold_selection": selection,
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch} loss={sum(epoch_losses)/len(epoch_losses):.4f} "
                f"threshold={selected['threshold']:.2f} fcr={selected['false_completion_rate']:.3f} "
                f"recall={selected['endpoint_recall']:.3f}"
            )
        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_report is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    head.load_state_dict(best_state)
    head.eval()
    with torch.inference_mode():
        validation_probabilities = torch.sigmoid(head(validation_x))
        train_probabilities = torch.sigmoid(head(train_x))
    threshold = best_report["threshold_selection"]["selected"]["threshold"]
    validation_records = records_with_probabilities(records, validation_probabilities, validation_indices)
    training_records = records_with_probabilities(records, train_probabilities, train_indices)
    final_report = {
        **best_report,
        "selected_threshold": threshold,
        "train_metrics": endpoint_metrics(training_records, threshold),
        "validation_metrics": endpoint_metrics(validation_records, threshold),
        "validation_slices": slice_metrics(validation_records, threshold, fields=["language_mode", "synthetic", "filler_type"]),
    }
    return head, final_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/audit_200.jsonl"))
    parser.add_argument("--embedding-cache", type=Path, default=Path("artifacts/audit_200_whisper_embeddings.pt"))
    parser.add_argument("--model-cache", type=Path, default=Path(".model-cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/whisper_endpoint_head.pt"))
    parser.add_argument("--report", type=Path, default=Path("reports/whisper_teacher_training.json"))
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--false-positive-cost", type=float, default=2.0)
    parser.add_argument("--max-fcr", type=float, default=0.02)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(min(6, max(1, torch.get_num_threads())))
    manifest = args.manifest.resolve()
    records = read_jsonl(manifest)
    train_indices, validation_indices = stratified_split(records, args.validation_fraction, args.seed)
    embeddings = load_or_create_embeddings(
        records,
        manifest,
        args.embedding_cache,
        args.model_cache,
        args.batch_size,
    )
    head, training_report = train_head(
        embeddings,
        records,
        train_indices,
        validation_indices,
        args.epochs,
        args.learning_rate,
        args.false_positive_cost,
        args.max_fcr,
        args.seed,
    )

    artifact = {
        "format_version": 1,
        "backend": "whisper-tiny-frozen-head-v1",
        "base_model": BASE_MODEL,
        "feature_dim": embeddings.shape[1],
        "hidden_dim": 128,
        "threshold": training_report["selected_threshold"],
        "head_state_dict": head.state_dict(),
        "manifest_sha256": _manifest_digest(manifest),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    report = {
        "artifact": str(args.output),
        "base_model": BASE_MODEL,
        "encoder_trainable": False,
        "head_parameters": sum(parameter.numel() for parameter in head.parameters()),
        "train_size": len(train_indices),
        "validation_size": len(validation_indices),
        "seed": args.seed,
        **training_report,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
