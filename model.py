"""Frozen Whisper Tiny embeddings and the trainable endpoint classification head."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn


BASE_MODEL = "openai/whisper-tiny"
SAMPLE_RATE = 16_000
WINDOW_SECONDS = 8
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
WHISPER_INPUT_SECONDS = 30
WHISPER_INPUT_SAMPLES = SAMPLE_RATE * WHISPER_INPUT_SECONDS
CONTEXT_ENCODER_FRAMES = 400  # eight seconds after Whisper's 2x time subsampling
TAIL_ENCODER_FRAMES = 100  # approximately the final two seconds after Whisper subsampling


def pool_encoder_states(hidden_states: torch.Tensor) -> torch.Tensor:
    """Combine full-turn statistics with an end-focused representation."""
    if hidden_states.ndim != 3:
        raise ValueError("Expected encoder states with shape [batch, frames, channels].")
    context = hidden_states[:, -min(CONTEXT_ENCODER_FRAMES, hidden_states.shape[1]) :, :]
    global_mean = context.mean(dim=1)
    global_std = context.std(dim=1, unbiased=False)
    tail_mean = context[:, -min(TAIL_ENCODER_FRAMES, context.shape[1]) :, :].mean(dim=1)
    return torch.cat([global_mean, global_std, tail_mean], dim=-1)


class EndpointHead(nn.Module):
    def __init__(self, feature_dim: int = 384 * 3, hidden_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def left_pad_waveform(samples: np.ndarray) -> np.ndarray:
    """Keep the most recent eight seconds and align the turn end to the window end."""
    waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
    waveform = waveform[-WINDOW_SAMPLES:]
    return np.pad(waveform, (WHISPER_INPUT_SAMPLES - len(waveform), 0))


class WhisperEmbedder:
    """CPU/GPU wrapper around a frozen Whisper Tiny encoder."""

    def __init__(
        self,
        base_model: str = BASE_MODEL,
        cache_dir: Path | None = None,
        device: str | torch.device = "cpu",
        local_files_only: bool = False,
    ):
        from transformers import WhisperFeatureExtractor, WhisperModel

        self.device = torch.device(device)
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(
            base_model,
            cache_dir=str(cache_dir) if cache_dir else None,
            local_files_only=local_files_only,
        )
        whisper = WhisperModel.from_pretrained(
            base_model,
            cache_dir=str(cache_dir) if cache_dir else None,
            local_files_only=local_files_only,
        )
        self.encoder = whisper.encoder.to(self.device).eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.base_model = base_model
        self.output_dim = whisper.config.d_model * 3

    @torch.inference_mode()
    def encode(self, waveforms: Iterable[np.ndarray]) -> torch.Tensor:
        prepared = [left_pad_waveform(waveform) for waveform in waveforms]
        inputs = self.feature_extractor(
            prepared,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            max_length=WHISPER_INPUT_SAMPLES,
            truncation=True,
            do_normalize=True,
        )
        input_features = inputs.input_features.to(self.device)
        hidden = self.encoder(input_features=input_features).last_hidden_state
        return pool_encoder_states(hidden).cpu()
