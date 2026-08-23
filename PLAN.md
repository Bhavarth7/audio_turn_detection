# Shiprocket Audio Turn Detection — Implementation Plan

> The data and model strategy has been refined after the initial dataset audit and failed heuristic baseline. See `HINGLISH_EOU_PLAN.md` for the current execution plan.

## 1. Problem definition

Build a small, fast, audio-native model that is called when a Voice Activity Detector (VAD) observes a pause. Given the audio for the user's current turn, the model must estimate whether the user has finished speaking or is likely to continue.

**Input:** mono speech audio, normalized to 16 kHz, using at most the last 8 seconds of the current user turn.

**Output:**

- `p_complete`: probability that the user's turn is complete.
- `COMPLETE` or `INCOMPLETE` decision at a configurable threshold.
- inference latency for observability.

The costly error is a **false completion**: the assistant starts talking while the user is merely pausing, thinking, or using a filler. The operating threshold will therefore be selected using a false-completion constraint rather than accuracy alone.

## 2. Product objective and success criteria

### Primary objective

At a candidate endpoint detected by VAD, distinguish:

- **Complete:** “Mujhe kal ka order status batao.”
- **Incomplete:** “Mujhe kal ka order status…”, “I was thinking ki…”, “umm… actually…”

### MVP acceptance criteria

- A Gradio app accepts microphone recording and uploaded audio.
- The app displays the decision, `p_complete`, threshold, clip duration, and model latency.
- The same inference path runs locally and on a Hugging Face CPU Space.
- A deterministic fallback baseline keeps the demo runnable before trained weights are available; the UI clearly identifies which backend produced the result.
- Training and evaluation can be reproduced from configuration files and fixed seeds.
- No train/test leakage by speaker, conversation, or source recording.
- Exported ONNX inference is tested against the PyTorch output.

### Target engineering envelope

These are goals to validate, not claims made before measurement:

- CPU inference: p50 below 100 ms for one 8-second clip on a typical cloud CPU.
- Model artifact: below 50 MB initially; target below 15 MB after quantization/distillation.
- Stable memory usage suitable for a free/low-cost CPU Hugging Face Space.
- Evaluation reported overall and separately for Hindi, English, Hinglish, filler-heavy, long-pause, short-utterance, and noisy-audio slices.

## 3. Assumptions

1. “Turn detection” means endpoint classification after VAD, not continuous speech/non-speech detection.
2. The classifier sees only the current user turn, not previous dialogue turns.
3. Audio is the production signal. A Whisper transcript may be shown for debugging or used in an experiment, but the final tiny model should not depend on a full STT round trip.
4. The pasted short URL appears malformed (`You` is attached to the link). Until confirmed, the working assumption is that the intended data is `pipecat-ai/smart-turn-data-v3.2-train` and its official test set.
5. “From scratch” means that the task-specific endpoint classifier, data pipeline, experiments, evaluation, and deployment are built here. The challenge explicitly permits a pretrained Whisper Tiny encoder.
6. The first release is clip-based: record/upload, then analyze. A streaming simulation is added after the inference contract is stable.
7. False completion is more damaging than delayed response. Threshold tuning will reflect that asymmetric cost.
8. Model weights and large datasets will not be committed to Git; weights will be stored as a Hugging Face model artifact or Git LFS asset.

## 4. Delivery strategy

### Phase 0 — runnable demo shell first

Build the complete Gradio and inference contract before training:

1. Record/upload audio.
2. Decode, convert to mono 16 kHz, peak-normalize safely, trim/pad to the model window.
3. Run a transparent baseline backend.
4. Return decision, confidence, duration, latency, and model metadata.
5. Include curated example clips for complete/incomplete/filler cases.

The fallback should be simple and honest: logistic regression over end-of-utterance acoustic features (trailing silence, recent energy slope, pitch slope, voiced-frame ratio, duration), or a marked heuristic until that baseline is fitted. It exists to validate the application—not as the final submission model.

### Phase 1 — data audit and preparation

1. Inspect the actual dataset schema, labels, licenses, languages, speakers, audio duration, sample rate, and source IDs.
2. Standardize a manifest with: `id`, `audio_path`, `label`, `language`, `speaker_id`, `conversation_id`, `source`, `duration_s`, and slice tags.
3. Deduplicate exact audio hashes and near-duplicate acoustic fingerprints.
4. Split by speaker/conversation/source group, never randomly by row.
5. Create a small, manually reviewed “gold” challenge set focused on Indian voice-agent behavior.
6. Cache resampled waveforms or features; preserve raw data unchanged.

### Phase 2 — baselines

Run increasingly capable experiments under the same split and evaluator:

1. Majority class and silence-duration rule.
2. Acoustic features + logistic regression/LightGBM.
3. Frozen Whisper Tiny encoder + attentive/statistical pooling + two-layer classification head.
4. Partial or full Whisper fine-tuning only if the frozen baseline underfits.

The Whisper head consumes encoder states from the end-relevant region plus global pooled context. This lets the model use prosody and linguistic acoustic patterns without decoding text.

### Phase 3 — Hinglish and hard-negative improvement

Construct and tag cases that expose endpoint failures:

- Hindi-English code-switches.
- Fillers: “uh”, “umm”, “matlab”, “haan”, “acha”, “actually”, “like”, “toh”, “basically”.
- Clause-ending pauses that are not turn endings.
- Conjunction endings: “and”, “but”, “because”, “ki”, “lekin”, “toh”.
- Lists, numbers, addresses, order IDs, names, and self-corrections.
- Very short but complete replies: “haan”, “nahi”, “kal”.
- Questions with falling or non-canonical intonation.
- Background speech, fan/traffic noise, codec artifacts, and variable microphone gain.

Use only label-preserving augmentation: gain, background noise, room impulse response, band-limiting, light time-stretch, and codec simulation. Pause insertion must be label-aware: inserting a pause inside an unfinished utterance creates an important incomplete candidate; appending arbitrary silence does not change semantic completion.

### Phase 4 — evaluation and error analysis

Report:

- PR-AUC, ROC-AUC, macro F1, balanced accuracy, and log loss.
- Confusion matrix at the selected operating threshold.
- False Completion Rate: incomplete examples predicted complete.
- Incomplete recall, since it measures avoided interruptions.
- Calibration error/Brier score and reliability plot.
- p50/p95 CPU latency, peak memory, and model size.
- Metrics for every important data slice.

Threshold selection rule: choose the lowest-latency operating policy whose false-completion rate stays below the agreed limit on the validation set. Keep the test set untouched until the design is frozen.

Every experiment logs config, data version/hash, seed, commit, metrics, threshold, artifact path, and notes. Error-analysis CSVs will contain prediction, label, confidence, slice tags, and a review status.

### Phase 5 — compression and deployment

1. Export the best model to ONNX with fixed preprocessing.
2. Validate PyTorch/ONNX numerical parity on a fixture set.
3. Apply dynamic INT8 quantization and measure accuracy/latency trade-offs.
4. If Whisper Tiny remains too large or slow, distill its predictions/embeddings into a small log-mel CNN/CRNN or tiny Conformer.
5. Make ONNX Runtime the default Gradio CPU backend.
6. Publish model card, data statement, limitations, and reproducible commands.

### Phase 6 — realistic turn-taking demo

Add an optional timeline mode:

1. Process recorded audio in chunks.
2. Use lightweight VAD to generate candidate pauses.
3. At each candidate, run endpoint classification on the accumulated current turn.
4. Plot `p_complete` over time and show when the assistant would respond.
5. Apply a small state machine with threshold, minimum speech duration, debounce, and maximum-wait fallback.

This demonstrates the real system behavior without pretending that a browser upload classifier is itself a full duplex voice agent.

## 5. Repository structure

The original design was intentionally reduced for the demo-first phase. Files are added only when they have working behavior and tests.

```text
shiprocket-turn-detection/
├── app.py                         # Gradio/Hugging Face Space entry point
├── turn_detector.py               # preprocessing and prediction contract
├── dataset_audit.py               # metadata-only Hugging Face audit
├── README.md
├── PLAN.md
├── requirements.txt
├── requirements-train.txt
├── tests/
│   └── test_turn_detector.py
├── reports/
│   ├── DATASET_AUDIT.md
│   └── dataset_stats.json
└── .gitignore
```

The learned-model phase will add only `model.py`, `train.py`, `evaluate.py`, and `export_onnx.py`. If those files grow enough to justify a package, they can then move under `src/` without changing the external inference contract.

## 6. Gradio MVP specification

### Inputs

- Microphone or file upload.
- Decision threshold slider, default from calibrated validation results.
- Optional model/backend selector for comparing baseline and trained model.

### Outputs

- Large `COMPLETE` / `INCOMPLETE` status.
- `p_complete` and `p_incomplete`.
- Confidence bar or probability plot.
- Waveform/audio playback.
- Clip duration, preprocessing status, model version, and inference latency.
- Plain-language interpretation: “respond now” or “wait for more speech”.

### Guardrails

- Reject empty, corrupt, excessively large, or unsupported input with a useful message.
- Downmix stereo and resample consistently.
- Do not call a remote API for inference.
- Do not present the Whisper debug transcript as the reason for the decision unless the selected experiment explicitly uses text.
- Label fallback/demo-only predictions prominently.

## 7. Initial experiment matrix

| Experiment | Representation | Trainable component | Purpose |
|---|---|---|---|
| E0 | trailing acoustic features | logistic regression | transparent runnable baseline |
| E1 | Whisper Tiny encoder states | MLP head | fast transfer-learning baseline |
| E2 | Whisper Tiny encoder states | attentive pooling + MLP | emphasize end-of-turn cues |
| E3 | same as E2 | last encoder blocks + head | test limited fine-tuning |
| E4 | log-mel spectrogram | small CNN/CRNN | compact audio-native student |
| E5 | E4 + teacher logits/embeddings | distilled student | target deployment model |

Promote a model only when it improves the constrained false-completion metric on the validation set and passes latency, parity, and slice-regression checks.

## 8. Risks and mitigations

- **Dataset mismatch:** multilingual/TTS data may not represent real Indian microphones or spontaneous Hinglish. Mitigate with a small manually reviewed Hinglish challenge set and slice reporting.
- **Leakage:** synthetic voices or source recordings can appear across splits. Group by speaker/conversation/source and deduplicate before splitting.
- **Misleading accuracy:** class imbalance can hide interruption errors. Use false-completion rate, PR-AUC, calibration, and slice metrics.
- **Whisper is not truly tiny for edge use:** use it to establish a strong teacher, then quantize or distill.
- **VAD conflated with endpointing:** keep VAD candidate generation and completion classification as separate measured components.
- **Demo/training skew:** centralize preprocessing and inference; test ONNX parity.
- **Overconfident probabilities:** calibrate on validation data and surface uncertainty.

## 9. Recommended build order

1. Scaffold repository and stable prediction schema.
2. Implement audio preprocessing with unit tests.
3. Implement E0 and the Gradio clip demo; smoke-test locally.
4. Audit the confirmed dataset and freeze grouped splits/manifests.
5. Train/evaluate E1 and E2; publish first error analysis.
6. Add Hinglish hard examples and augmentation; rerun controlled ablations.
7. Calibrate threshold; export and benchmark ONNX INT8.
8. Add timeline/VAD simulation and polished examples.
9. Publish Hugging Face Space, model card, GitHub repository, and a concise human-reviewed report.

## 10. Decisions needed before training (not before scaffolding)

- Confirm the corrected sample-dataset URL and its license.
- Confirm whether external public data and synthetic/TTS Hinglish examples are allowed.
- Choose the false-completion ceiling for threshold selection (proposed starting point: at most 5% on the validation set, then report stricter 1% and 2% operating points).
- Confirm the intended deployment hardware; default assumption is CPU-only Hugging Face Space.
