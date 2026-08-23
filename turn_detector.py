"""Audio preprocessing and a transparent demo baseline for turn detection.

The heuristic is intentionally not presented as a trained model.  It provides a
stable inference contract while the learned endpoint classifier is developed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

import numpy as np


TARGET_SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 8.0


@dataclass(frozen=True)
class TurnPrediction:
    decision: str
    p_complete: float
    p_incomplete: float
    threshold: float
    duration_s: float
    latency_ms: float
    backend: str
    features: dict[str, float]
    warning: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mono_float32(samples: np.ndarray) -> np.ndarray:
    array = np.asarray(samples)
    if array.size == 0:
        raise ValueError("The audio is empty.")

    if array.ndim == 2:
        if array.shape[1] <= 8:
            array = array.mean(axis=1)
        elif array.shape[0] <= 8:
            array = array.mean(axis=0)
        else:
            raise ValueError("Unsupported audio shape.")
    elif array.ndim != 1:
        raise ValueError("Audio must be mono or stereo.")

    if np.issubdtype(array.dtype, np.integer):
        scale = float(max(abs(np.iinfo(array.dtype).min), np.iinfo(array.dtype).max))
        array = array.astype(np.float32) / scale
    else:
        array = array.astype(np.float32)

    if not np.isfinite(array).all():
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(array, -1.0, 1.0)


def preprocess_audio(
    audio: tuple[int, np.ndarray],
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    max_seconds: float = MAX_AUDIO_SECONDS,
) -> tuple[np.ndarray, int, float]:
    """Downmix, resample and retain the most recent audio window."""
    if audio is None:
        raise ValueError("Record or upload an audio clip first.")

    sample_rate, raw_samples = audio
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("The audio sample rate is invalid.")

    samples = _mono_float32(raw_samples)
    original_duration = len(samples) / float(sample_rate)

    if sample_rate != target_sample_rate:
        output_length = max(1, round(len(samples) * target_sample_rate / sample_rate))
        old_positions = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        new_positions = np.linspace(0.0, 1.0, num=output_length, endpoint=False)
        samples = np.interp(new_positions, old_positions, samples).astype(np.float32)

    max_samples = int(target_sample_rate * max_seconds)
    if len(samples) > max_samples:
        samples = samples[-max_samples:]
    return samples, target_sample_rate, original_duration


def extract_acoustic_features(samples: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Extract inexpensive end-of-utterance features for the demo baseline."""
    frame_size = max(1, int(0.030 * sample_rate))
    hop_size = max(1, int(0.010 * sample_rate))
    if len(samples) < frame_size:
        samples = np.pad(samples, (0, frame_size - len(samples)))

    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_size)[::hop_size]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    rms_db = 20.0 * np.log10(rms + 1e-8)

    peak_db = float(np.percentile(rms_db, 95))
    noise_db = float(np.percentile(rms_db, 10))
    speech_threshold_db = max(-48.0, noise_db + 10.0, peak_db - 28.0)
    active = rms_db > speech_threshold_db

    trailing_frames = 0
    for is_active in active[::-1]:
        if is_active:
            break
        trailing_frames += 1
    trailing_silence_ms = trailing_frames * hop_size * 1000.0 / sample_rate

    end_count = max(1, round(0.5 * sample_rate / hop_size))
    prior_count = max(1, round(1.0 * sample_rate / hop_size))
    end_energy = float(np.mean(rms_db[-end_count:]))
    prior_slice = rms_db[max(0, len(rms_db) - end_count - prior_count) : max(1, len(rms_db) - end_count)]
    prior_energy = float(np.mean(prior_slice)) if prior_slice.size else end_energy
    energy_drop_db = prior_energy - end_energy

    tail = samples[-min(len(samples), sample_rate) :]
    zero_crossing_rate = float(np.mean(np.signbit(tail[1:]) != np.signbit(tail[:-1]))) if len(tail) > 1 else 0.0

    return {
        "window_duration_s": round(len(samples) / sample_rate, 4),
        "active_speech_ratio": round(float(np.mean(active)), 4),
        "trailing_silence_ms": round(trailing_silence_ms, 1),
        "energy_drop_db": round(energy_drop_db, 3),
        "peak_frame_dbfs": round(peak_db, 3),
        "end_zero_crossing_rate": round(zero_crossing_rate, 5),
    }


def _heuristic_probability(features: dict[str, float]) -> float:
    """Conservative acoustic score used only until learned weights exist."""
    duration = features["window_duration_s"]
    active_ratio = features["active_speech_ratio"]
    trailing_ms = features["trailing_silence_ms"]
    energy_drop = features["energy_drop_db"]

    logit = -0.65
    logit += 0.75 * np.clip((duration - 1.0) / 4.0, -0.5, 1.0)
    logit += 0.90 * np.clip(energy_drop / 12.0, -1.0, 1.0)
    logit += 0.35 * np.clip((trailing_ms - 180.0) / 500.0, -0.5, 1.0)
    logit += 0.35 * np.clip((active_ratio - 0.20) / 0.55, -0.5, 1.0)
    return float(1.0 / (1.0 + np.exp(-logit)))


def predict_turn(audio: tuple[int, np.ndarray], threshold: float = 0.70) -> TurnPrediction:
    """Return a turn decision using the current transparent baseline backend."""
    started = perf_counter()
    samples, sample_rate, original_duration = preprocess_audio(audio)
    features = extract_acoustic_features(samples, sample_rate)

    if features["peak_frame_dbfs"] < -55.0 or features["active_speech_ratio"] < 0.01:
        raise ValueError("No clear speech was detected. Please record closer to the microphone.")

    p_complete = _heuristic_probability(features)
    latency_ms = (perf_counter() - started) * 1000.0
    decision = "COMPLETE" if p_complete >= float(threshold) else "INCOMPLETE"
    warning = "Demo acoustic baseline — not the trained submission model."
    if original_duration > MAX_AUDIO_SECONDS:
        warning += " Only the most recent 8 seconds were analyzed."

    return TurnPrediction(
        decision=decision,
        p_complete=round(p_complete, 4),
        p_incomplete=round(1.0 - p_complete, 4),
        threshold=round(float(threshold), 3),
        duration_s=round(original_duration, 3),
        latency_ms=round(latency_ms, 2),
        backend="acoustic-heuristic-v0",
        features=features,
        warning=warning,
    )

