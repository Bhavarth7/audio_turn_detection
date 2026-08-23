"""Run five fixed held-out Smart Turn examples through the Gradio endpoint.

The sample files are downloaded locally and ignored by Git. This script is for
an end-to-end smoke review, not a statistically meaningful model evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import soundfile as sf
from gradio_client import Client, handle_file


DATASET = "pipecat-ai/smart-turn-data-v3.2-test"
SELECTED_ROWS = [0, 2, 3, 87, 96]
SAMPLE_DIR = Path("samples/heldout")
REPORT_PATH = Path("reports/five_sample_results.json")


def fetch_rows() -> list[dict]:
    encoded = quote(DATASET, safe="")
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset={encoded}&config=default&split=train&offset=0&length=100"
    )
    with urlopen(url, timeout=90) as response:  # noqa: S310 - fixed HF host
        return json.load(response)["rows"]


def download_as_wav(item: dict) -> Path:
    row_idx = item["row_idx"]
    wav_path = SAMPLE_DIR / f"row_{row_idx:05d}.wav"
    if wav_path.exists():
        return wav_path

    audio_url = item["row"]["audio"][0]["src"]
    with urlopen(audio_url, timeout=90) as response:  # noqa: S310 - URL from HF API
        encoded_audio = response.read()
    flac_path = SAMPLE_DIR / f"row_{row_idx:05d}.flac"
    flac_path.write_bytes(encoded_audio)
    samples, sample_rate = sf.read(flac_path, dtype="float32", always_2d=False)
    sf.write(wav_path, samples, sample_rate, subtype="PCM_16")
    flac_path.unlink()
    return wav_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--backend", default="Auto", choices=["Heuristic", "Learned Whisper", "Auto"])
    args = parser.parse_args()
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    rows = fetch_rows()
    selected = [rows[index] for index in SELECTED_ROWS]
    client = Client(os.environ.get("GRADIO_URL", "http://127.0.0.1:7860"))
    results = []

    for item in selected:
        metadata = item["row"]
        wav_path = download_as_wav(item)
        _, details = client.predict(
            audio=handle_file(wav_path),
            threshold=args.threshold,
            backend=args.backend,
            api_name="/analyze",
        )
        prediction = details["decision"]
        expected = "COMPLETE" if metadata["endpoint_bool"] else "INCOMPLETE"
        results.append(
            {
                "row_idx": item["row_idx"],
                "id": metadata["id"],
                "language": metadata["language"],
                "expected": expected,
                "predicted": prediction,
                "correct": prediction == expected,
                "p_complete": details["p_complete"],
                "latency_ms": details["latency_ms"],
                "midfiller": metadata["midfiller"],
                "endfiller": metadata["endfiller"],
                "synthetic": metadata["synthetic"],
                "source": metadata["dataset"],
                "audio_file": str(wav_path),
            }
        )

    payload = {
        "threshold": args.threshold,
        "requested_backend": args.backend,
        "sample_selection": "fixed, deliberately diverse smoke set; not random",
        "num_correct": sum(item["correct"] for item in results),
        "num_samples": len(results),
        "results": results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
