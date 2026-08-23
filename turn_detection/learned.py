"""Inference wrapper for the locally trained frozen-Whisper endpoint head."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from turn_detection.baseline import TurnPrediction, extract_acoustic_features, preprocess_audio
from turn_detection.model import EndpointHead, WhisperEmbedder


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACT = PROJECT_ROOT / "artifacts" / "whisper_endpoint_head.pt"
DEFAULT_MODEL_CACHE = PROJECT_ROOT / ".model-cache"


def learned_model_available(artifact_path: Path = DEFAULT_ARTIFACT) -> bool:
    return artifact_path.is_file()


def learned_model_metadata(artifact_path: Path = DEFAULT_ARTIFACT) -> dict:
    sidecar = artifact_path.with_suffix(".json")
    if not sidecar.is_file():
        return {"available": artifact_path.is_file(), "threshold": 0.70}
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    return {
        "available": artifact_path.is_file(),
        "threshold": data.get("selected_threshold", 0.70),
        "backend": "whisper-tiny-frozen-head-v1",
        "validation_metrics": data.get("validation_metrics"),
    }


class LearnedTurnDetector:
    def __init__(self, artifact_path: Path = DEFAULT_ARTIFACT, model_cache: Path = DEFAULT_MODEL_CACHE):
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
        self.threshold = float(artifact["threshold"])
        self.backend = str(artifact["backend"])
        self.embedder = WhisperEmbedder(
            base_model=artifact["base_model"],
            cache_dir=model_cache,
            device="cpu",
            local_files_only=True,
        )
        self.head = EndpointHead(
            feature_dim=int(artifact["feature_dim"]),
            hidden_dim=int(artifact["hidden_dim"]),
        )
        self.head.load_state_dict(artifact["head_state_dict"])
        self.head.eval()

    @torch.inference_mode()
    def predict(self, audio: tuple[int, np.ndarray], threshold: float | None = None) -> TurnPrediction:
        started = perf_counter()
        samples, sample_rate, original_duration = preprocess_audio(audio)
        acoustic_features = extract_acoustic_features(samples, sample_rate)
        if acoustic_features["peak_frame_dbfs"] < -55.0 or acoustic_features["active_speech_ratio"] < 0.01:
            raise ValueError("No clear speech was detected. Please record closer to the microphone.")

        embedding = self.embedder.encode([samples])
        probability = float(torch.sigmoid(self.head(embedding))[0])
        effective_threshold = self.threshold if threshold is None else float(threshold)
        decision = "COMPLETE" if probability >= effective_threshold else "INCOMPLETE"
        return TurnPrediction(
            decision=decision,
            p_complete=round(probability, 4),
            p_incomplete=round(1.0 - probability, 4),
            threshold=round(effective_threshold, 3),
            duration_s=round(original_duration, 3),
            latency_ms=round((perf_counter() - started) * 1000.0, 2),
            backend=self.backend,
            features=acoustic_features,
            warning="Frozen Whisper Tiny teacher with a locally trained endpoint head; not yet the distilled tiny deployment model.",
        )


@lru_cache(maxsize=1)
def get_learned_detector() -> LearnedTurnDetector:
    if not learned_model_available():
        raise FileNotFoundError(f"Learned artifact not found: {DEFAULT_ARTIFACT}")
    return LearnedTurnDetector()


def predict_learned_turn(audio: tuple[int, np.ndarray], threshold: float | None = None) -> TurnPrediction:
    return get_learned_detector().predict(audio, threshold)
