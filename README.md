# Shiprocket Audio Turn Detection

Tiny audio endpoint classification for voice agents. At a candidate pause from VAD, the system predicts whether the user has completed their turn or is likely to continue.

## Current status

- Working clip-based Gradio application with learned weights included.
- Frozen `openai/whisper-tiny` encoder plus a 150,017-parameter endpoint head.
- Shared 16 kHz mono, last-8-second preprocessing path.
- Safety-constrained threshold selected on a deterministic held-out validation split.
- Validation (120 clips): 43.3% endpoint recall at 1.67% false-completion rate.
- Five untouched official test clips through Gradio: 4/5 correct and 0/3 false completions.

This is a working teacher baseline, not the final edge model. Warm single-clip CPU inference is roughly 205–308 ms on the development machine, so the proposed sub-50 ms target still requires distillation into the planned Micro-Conformer/CNN-TCN. Every response reports the actual backend and this limitation.

## Run locally

```bash
python -m venv .venv
.venv/Scripts/activate
python -m pip install -r requirements.txt
python app.py
```

On Linux/macOS, activate with `source .venv/bin/activate`.

## Test

```bash
python -m unittest discover -s tests -v
```

## Dataset

- Train: `pipecat-ai/smart-turn-data-v3.2-train`
- Test: `pipecat-ai/smart-turn-data-v3.2-test`
- Label: `endpoint_bool` (`true` means complete endpoint)
- Primary slices: `language`, `midfiller`, `endfiller`, `synthetic`, and `dataset`

Run the lightweight metadata audit without downloading audio:

```bash
python dataset_audit.py
```

See [reports/DATASET_AUDIT.md](reports/DATASET_AUDIT.md) for conclusions and the data strategy.

The reproducible five-clip Gradio smoke review is in [reports/FIVE_SAMPLE_REVIEW.md](reports/FIVE_SAMPLE_REVIEW.md). Run it while `app.py` is serving locally:

```bash
python evaluate_five_samples.py --backend "Learned Whisper" --threshold 0.50
```

The revised learned-model and Hinglish data plan is in [HINGLISH_EOU_PLAN.md](HINGLISH_EOU_PLAN.md).

## Development data gate

Create and validate the balanced 600-clip development set:

```bash
python prepare_candidates.py --scale 3 --selection scan --max-scan 12000 --manifest data/manifests/audit_600.jsonl --audio-dir data/audit_200 --report reports/audit_600_validation.json
python candidate_manifest.py data/manifests/audit_600.jsonl --require-audio
```

Train the frozen-encoder endpoint head (the first run downloads Whisper Tiny):

```bash
python train.py --manifest data/manifests/audit_600.jsonl --embedding-cache artifacts/audit_600_whisper_embeddings.pt --output artifacts/whisper_endpoint_head.pt --report reports/whisper_teacher_600_training.json --batch-size 4 --epochs 250
```

The checked-in `.pt` file contains only the endpoint-head weights and configuration; the standard Whisper Tiny encoder is loaded from Hugging Face.

## Simplified structure

```text
.
├── app.py                    # Gradio/Hugging Face Space entry point
├── turn_detector.py          # preprocessing, features, prediction contract
├── learned_detector.py       # learned-model inference wrapper
├── model.py                  # frozen Whisper pooling + endpoint head
├── train.py                  # deterministic training/calibration pipeline
├── dataset_audit.py          # metadata-only HF audit
├── candidate_manifest.py     # schema, integrity, leakage validation
├── prepare_candidates.py     # balanced training-audit builder
├── evaluate.py               # endpoint metrics and threshold search
├── score_manifest.py         # run current backend over a manifest
├── tests/
├── reports/
├── requirements.txt         # demo dependencies
├── artifacts/               # deployable endpoint-head weights + metadata
├── requirements-train.txt   # training dependencies
├── PLAN.md
└── README.md
```

## What remains before production

- Distill the teacher into a causal Micro-Conformer or CNN-TCN with 200 ms maximum lookahead.
- Evaluate the full official test set and a human-reviewed Hinglish/code-switch challenge set.
- Add streaming state and report time-to-endpoint; clip labels cannot measure frame-level detection delay.
- Add the proposed traffic/fan/TV, filler-splice, and trailing-prosody augmentations only after source audio and splice labels are licensed and verified.
