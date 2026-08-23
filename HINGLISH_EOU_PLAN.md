# Hinglish End-of-Utterance Model — Execution Plan

## 1. Decision

Build a two-stage streaming endpoint system:

1. A lightweight VAD produces candidate pauses.
2. An audio-native endpoint model predicts `P(turn_complete)` using recent prosody plus a compressed summary of the full current turn.

The deployment model will be a Micro-Conformer with a target of fewer than 2 million parameters, under 10 MB in FP32 and under 3 MB after INT8 quantization. CNN-TCN remains the fallback if single-core latency misses budget.

The current acoustic heuristic is retained only as experiment `E0`; its five-sample result (2/5 with one false completion) establishes that silence/energy features alone are insufficient.

## 2. Corrections to the proposed formulation

### 2.1 The provided dataset cannot directly produce frame labels

`pipecat-ai/smart-turn-data-v3.2-*` provides audio and an utterance-level `endpoint_bool`, but `spoken_text` is null and there are no word timestamps, speaker IDs, or conversation IDs. It can train and evaluate clip-level endpoint classification; it cannot safely identify internal word boundaries or create time-aligned labels.

Frame supervision therefore needs a second dataset containing transcripts and speaker metadata, followed by forced alignment. Candidate sources must pass a license and provenance check before download. IndicVoices-R is CC-BY-4.0 and includes transcripts and speaker IDs, but it is mainly monolingual Indic speech rather than explicit Hinglish. HiACC contains aligned Hinglish transcripts, but its exact data license is reported inconsistently; block training or redistribution until the Zenodo record is verified. IIT Bombay's code-switch data is explicitly non-commercial research only and must not enter a commercial submission artifact.

### 2.2 EOU is an event, not unlimited post-speech silence

Do not label every silent frame after an utterance as class 1. That would let the model solve the task using silence duration and would create arbitrary imbalance.

Use three frame states internally:

- `INSIDE_TURN`: speech, filler, or a pause after which the same speaker continues.
- `EOU_EVENT`: a short supervised window beginning when at least 200 ms of post-completion silence has been observed.
- `IGNORE`: long silence after the EOU event, padding, ambiguous alignments, overlap, or low-confidence annotations.

The deployed API remains binary at candidate pauses: `COMPLETE` or `INCOMPLETE`.

### 2.3 Pause duration does not define the label

The proposed “mid-sentence pause <400 ms” rule conflicts with injected 300–600 ms hesitations. A 600 ms pause can still be inside a turn, while a 220 ms pause can follow a complete intent. Labels must depend on whether the speaker continues the same intent, not only duration.

### 2.4 Separate compute latency from endpoint delay

- Feature/model compute target: p95 below 50 ms on one CPU core.
- Required observed silence/lookahead: 200 ms.
- Decoder confirmation: target 60–100 ms, to be tuned.
- Expected algorithmic endpoint delay: approximately 260–300 ms, excluding downstream network/TTS time.

Fifteen 10 ms frames of hysteresis would make this approximately 350 ms. Keep that as a conservative experiment, not the unmeasured default.

## 3. Data design

### 3.1 Data roles

| Source | Role | Allowed supervision |
|---|---|---|
| Smart Turn v3.2 train | broad multilingual pretraining | clip-level `endpoint_bool` and filler/source slices |
| Smart Turn v3.2 test | final comparable evaluation only | never threshold tuning or training |
| Transcript + speaker dataset | streaming candidate generation | forced-aligned internal/final boundaries |
| New consented Hinglish recordings | primary domain validation | human endpoint, filler, code-switch, pause tags |
| Synthetic/TTS audio | augmentation only | never the only evidence for a test claim |

### 3.2 Canonical training record

Each candidate pause becomes one manifest row:

```text
candidate_id
audio_path
candidate_time_ms
turn_start_ms
label                 # 0 continue, 1 complete
speaker_id
conversation_id
language_mode         # hi, en, hinglish
pause_ms
filler_type
synthetic
noise_type
snr_db
source
alignment_confidence
```

Speaker, conversation, synthetic voice, and noise asset must be disjoint across train/validation/test.

### 3.3 Generating candidates from aligned transcripts

1. Normalize Devanagari, Roman Hindi, English, and common filler spellings without erasing the original transcript.
2. Run multilingual CTC forced alignment.
3. Reject or mask low-confidence alignments instead of guessing timestamps.
4. Create hard negative candidates at internal word/clause/filler boundaries where the same speaker later continues.
5. Create positive candidates only at manually or reliably identified intent completion, after 200 ms observed silence.
6. Preserve an `IGNORE` region after the positive event window.
7. Manually review a stratified audit sample from every source and language mode.

Forced alignment provides word timing, not semantic completion. Final-vs-internal boundary labels still require utterance structure or human annotation.

### 3.4 Hinglish hard-negative set

Create paired examples so the same lexical filler can have different labels:

- `haan... [continues]` → incomplete
- `haan` as a complete yes/no answer → complete
- `matlab... [rephrases]` → incomplete
- `theek hai` closing a request → complete
- `na... [continues explanation]` → incomplete
- `like... [continues in English/Hindi]` → incomplete

Include `yaar/yaaa`, `matlab`, `na`, `like`, `haan`, `acha/accha`, `sunno/suno`, `ek minute`, `actually`, `basically`, `toh`, `lekin`, and elongated vowel variants. Annotation guidelines must describe context, not maintain a blanket “filler = incomplete” rule.

### 3.5 Augmentation policy

#### Filler and hesitation injection

- Prefer same-speaker fillers or a TTS voice matched to the utterance.
- Loudness-match, apply a 10–30 ms crossfade, and preserve room/noise characteristics.
- Insert at plausible clause boundaries, followed by 300–800 ms hesitation and actual continuation.
- Keep a synthetic flag and never place derived versions of the same base utterance across splits.
- Human-audit at least 100 generated examples before scaling.

#### Acoustic noise

- Use licensed traffic, horn, fan, domestic TV, and room noise.
- Mix by measured active-speech RMS at SNR values 5, 10, 15, and 20 dB.
- Include clean controls and noise-only negatives.
- Split noise assets by source recording to prevent memorization.

#### Prosody

- Modify only a forced-aligned final 150–400 ms voiced region.
- Initial safe range: pitch ±1.5 semitones; time stretch 0.85–1.20×.
- Create paired continuation/conclusion contours when label preservation is plausible.
- Reject artifacts with clipping, discontinuity, or alignment drift.

## 4. Model design

### 4.1 Input and streaming features

- 16 kHz mono PCM.
- 80-bin log-mel filterbank.
- 25 ms window, 10 ms hop.
- Streaming normalization using training-set statistics; no per-clip future leakage.
- Depthwise-separable convolutional subsampling to 20 ms model frames.

### 4.2 Micro-Conformer student

- Hidden dimension: 128.
- Layers: 2.
- Attention heads: 4.
- Feed-forward expansion: 4×.
- Depthwise convolution kernel: test 15 and 31.
- Right context/lookahead: 200 ms.
- Local high-resolution history: start at 1.2 seconds, not 600 ms.
- Global context: streaming mean/std or learned attentive summary over up to the last 8 seconds.
- Heads:
  - endpoint probability;
  - optional auxiliary speech/filler-continuation probability during training.

Estimated parameter count is roughly 1–1.5 million depending on subsampling and heads. Verify with an actual parameter-count test; do not state this as a measured artifact size until implemented.

Why global context is necessary: local acoustics can detect falling energy and prosody, but whether “because…”, “matlab…”, or a code-switched clause is complete often depends on more than 600 ms of history.

### 4.3 Teacher and distillation

Train a Whisper Tiny encoder endpoint classifier first as an offline teacher using the official clip labels plus the new aligned candidate data. The student loss can then combine:

- ground-truth endpoint loss;
- teacher-logit KL divergence;
- optional projection loss between pooled teacher and student embeddings.

The teacher is not the deployment path and does not need to meet the CPU latency budget.

### 4.4 CNN-TCN fallback

Use the same log-mel input, global summary, training records, loss, and decoder. Replace attention with causal depthwise-separable dilated TCN blocks. Promote it only if it provides materially better p95 single-core latency without violating the false-completion constraint.

## 5. Loss and sampling

Do not stack weighted BCE and focal loss without an ablation; both alter class weighting and can destabilize calibration.

Start with:

1. Candidate-balanced minibatches stratified by label, language mode, synthetic/real, filler, and pause bucket.
2. Cost-sensitive BCE with a larger penalty for incomplete candidates predicted complete.
3. Compare against asymmetric focal loss as a separate experiment.
4. Calibrate final probabilities after training using validation-only temperature scaling or isotonic regression.

Long speaking regions are downsampled or masked. Training is centered on candidate pauses rather than letting ordinary speech frames dominate the loss.

## 6. Decoder/state machine

At every VAD candidate pause:

1. Wait until 200 ms of silence/context is available.
2. Run the endpoint model on cached streaming state.
3. Accumulate positive evidence while `p_complete >= T_high`.
4. Reset immediately when `p_complete <= T_low` or VAD detects resumed speech.
5. Declare EOU after `N_confirm` consecutive positive frames.
6. Apply a maximum-wait fallback separately and record when it fires.

Initial search space, tuned only on validation:

- `T_high`: 0.75, 0.80, 0.85, 0.90.
- `T_low`: 0.20, 0.30, 0.40.
- `N_confirm`: 3, 5, 8 frames at 20 ms/frame.

Do not select these values using the five official test clips.

## 7. Experiment matrix

| ID | Model | Context | Purpose | Promotion metric |
|---|---|---|---|---|
| E0 | acoustic heuristic | last 8 s summary | failed demo baseline | recorded only |
| E1 | Whisper Tiny endpoint head | last 8 s | strong teacher/accuracy baseline | false completion + PR-AUC |
| E2 | causal CNN-TCN | 1.2 s + global summary | ultra-tiny baseline | CPU latency at fixed FCR |
| E3 | causal Micro-Conformer | 1.2 s, no lookahead | quantify right-context value | incomplete recall |
| E4 | Micro-Conformer | 1.2 s + 200 ms + global summary | primary student | FCR/delay/latency |
| E5 | E4 + teacher distillation | same | recover semantic signal | slice FCR |
| E6 | E5 + filler augmentation | same | filler robustness ablation | filler FCR |
| E7 | E5 + noise/prosody augmentation | same | acoustic robustness ablation | real/noisy FCR |

Every experiment uses the same splits, manifest version, decoder search, seed policy, and evaluation code.

## 8. Evaluation contract

### Primary product metrics

- False Completion Rate: incomplete candidate pauses declared complete.
- False interruptions per 100 user turns.
- Incomplete recall.
- Endpoint recall.
- Detection delay from annotated completion: median and p95.

### Secondary model metrics

- PR-AUC, ROC-AUC, macro F1, log loss, Brier score, and reliability plot.
- Event F1 within a declared timing tolerance.

### Engineering metrics

- Feature + model p50/p95 latency on one pinned CPU core.
- Algorithmic endpoint delay reported separately.
- Peak resident memory.
- FP32 and INT8 artifact sizes.
- PyTorch/ONNX parity.

### Required slices

- Hindi, English, Hinglish/code-switched.
- Real vs synthetic.
- Filler vs no filler and filler family.
- Pause buckets: 200–400, 400–800, and >800 ms.
- Clean and SNR 5/10/15/20 dB.
- Short replies, questions, corrections, numbers/order IDs, and lists.
- Seen-source vs unseen-source and speaker-disjoint splits.

## 9. Promotion gates

### Gate A — data correctness

- Schema and alignment tests pass.
- No source/speaker/conversation/noise leakage.
- 200-example manual audit reaches at least 95% label agreement after adjudication.

### Gate B — learned baseline

- E1 materially outperforms E0 on a validation subset.
- No threshold is selected from the five-sample official smoke set.
- Error report includes real, Hindi/Marathi, and filler slices.

### Gate C — tiny model

- Student is below 5 million parameters.
- p95 compute is below 50 ms on the declared one-core machine.
- At the selected threshold, false completion meets the validation ceiling while endpoint recall remains usable.

Proposed starting ceiling: FCR ≤2% overall and ≤5% on every critical Hinglish/filler slice. Treat these as initial engineering gates, not guaranteed final business requirements.

### Gate D — submission

- Full official test evaluation completed once.
- Separate real Hinglish gold-set results reported.
- ONNX INT8 demo uses the same preprocessing and decoder as evaluation.
- Model card states data licenses, limitations, synthetic proportion, and measured hardware.

## 10. Implementation order and simplified files

Add only these files to the existing project:

```text
model.py               # Micro-Conformer, CNN-TCN, endpoint heads
prepare_candidates.py  # alignment-to-candidate manifests and augmentation
train.py               # teacher/student training selected by config
evaluate.py            # candidate/event/slice metrics and decoder search
export_onnx.py          # export, quantize, parity and latency benchmark
config.yaml            # one explicit experiment configuration
```

Build sequence:

1. Freeze label definitions and manifest schema.
2. Implement candidate/decoder metrics before model training.
3. Verify licenses and obtain a small transcript-capable Hinglish/Indic subset.
4. Create and manually audit 200 candidate pauses.
5. Train E1 Whisper Tiny teacher on a manageable stratified subset.
6. Implement E2 and E4; validate parameter count and CPU latency immediately.
7. Distill E1 into E4 and run controlled augmentation ablations.
8. Tune decoder on validation only.
9. Export INT8 ONNX and replace the Gradio heuristic backend.
10. Run the fixed five-sample smoke test, larger validation, official test, and real Hinglish gold set.

## 11. Immediate next milestone

Completed on 2026-08-24:

- implemented and tested the manifest validator and safety-first evaluator;
- expanded the development sample to 600 balanced clips;
- trained the E1 frozen-Whisper teacher and selected its threshold on validation only;
- integrated the artifact into Gradio and reran the fixed held-out smoke test.

The next milestone is E4/E5: distill the teacher into a causal sub-5M-parameter student, then evaluate full-test, human Hinglish, and streaming-frame gates. Augmentation remains gated on licensed assets and trustworthy time-aligned labels.

## References

- Pipecat Smart Turn v3.2 train/test dataset cards and training code.
- Gulati et al., “Conformer: Convolution-augmented Transformer for Speech Recognition,” 2020.
- PyTorch multilingual CTC forced-alignment documentation.
- AI4Bharat IndicVoices-R dataset and manifest documentation.
- HiACC Hinglish Adult & Children Code-switched Corpus; license must be verified from the source record before use.
- IIT Bombay Hindi-English Code-Switching Dataset; non-commercial research restriction.
