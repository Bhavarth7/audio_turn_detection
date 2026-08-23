# Audio Turn Detection — Submission Summary

## Problem framing

Voice activity detection tells us that speech has paused; it does not tell us whether the speaker has completed their intent. That distinction is especially important for Indian voice interfaces, where Hinglish code-switching, fillers such as “matlab”, “haan”, “na”, and “like”, and long thinking pauses can make a normal hesitation look like the end of a turn.

The system therefore runs at a VAD-proposed pause and predicts:

- `0 — INCOMPLETE`: keep listening;
- `1 — COMPLETE`: the assistant may respond.

False completion is treated as the highest-cost error because it interrupts the user. Threshold selection consequently maximizes useful endpoint recall subject to a false-completion-rate constraint, rather than optimizing raw accuracy.

## Thinking and approach

1. **Establish a transparent baseline.** A duration, energy, and trailing-silence heuristic proved the Gradio and audio-processing contract, but scored only 2/5 on the fixed smoke set and falsely completed one real unfinished utterance. This established that silence alone cannot solve semantic endpointing.
2. **Audit the supplied data before training.** The Pipecat Smart Turn data provides clip-level `endpoint_bool` labels and filler/language metadata, but not trustworthy time-aligned frame labels or speaker IDs. The implementation does not pretend that these clips validate streaming delay or speaker-independent generalization.
3. **Build a balanced, reviewable development set.** We selected 600 clips: 300 complete and 300 incomplete, comprising 180 Hindi, 180 English, 120 Marathi, and 120 other-language examples. Audio checksums, paths, labels, and provenance are validated by a manifest gate.
4. **Train a learned acoustic teacher.** The most recent eight seconds are normalized to mono 16 kHz and end-aligned. A frozen `openai/whisper-tiny` encoder produces acoustic states. Mean, standard-deviation, and end-focused pooled features feed a 150,017-parameter MLP endpoint head.
5. **Bias training and calibration toward safety.** Incomplete examples receive higher loss weight. The split is deterministic and stratified by language and label. The decision threshold is selected only on the 120-clip validation split under a maximum 2% false-completion rate; the five official test clips are never used for tuning.
6. **Test the real application path.** The fixed clips are uploaded through the running Gradio API, exercising download, decoding, resampling, inference, thresholding, and response serialization—not merely an offline model function.

## Metrics

At the validation-selected threshold of `0.50`:

| Metric | Validation result |
|---|---:|
| Validation clips | 120 |
| False-completion rate | 1.67% (1/60 incomplete clips) |
| Endpoint recall | 43.33% (26/60 complete clips) |
| Incomplete recall | 98.33% (59/60) |
| Endpoint precision | 96.30% |
| F1 | 0.598 |
| Balanced accuracy | 70.83% |

The earlier 200-clip teacher reached 25% endpoint recall at its safe operating point. Increasing the development set to 600 improved recall to 43.33% while remaining within the 2% false-completion constraint.

On five fixed, untouched clips from the official test set, run through Gradio:

- 4/5 predictions were correct;
- all 3 incomplete examples were correctly held, including Hindi mid/end-filler and Marathi mid-filler cases;
- 1/2 complete examples was detected;
- there were zero false completions;
- warm CPU inference measured approximately 205–308 ms on the development machine.

The five-clip result is an end-to-end smoke test, not a statistically meaningful accuracy estimate. All 17 automated contract, preprocessing, manifest, metric, model, and artifact tests pass.

## Outcome and limitations

This repository delivers a working learned Gradio baseline, reproducible training and evaluation code, calibrated weights, data-validation tooling, and an honest experiment report. The acoustic heuristic remains available only as a comparison fallback.

The current model is deliberately described as a **teacher baseline**, not the final edge detector. Although the trained head is only about 604 KB, Whisper Tiny makes the full inference stack larger than the requested five-million-parameter budget, and measured CPU latency exceeds the sub-50 ms target. Clip labels also cannot establish frame-level detection delay or a strict 200 ms lookahead guarantee.

The next production experiment is to distill this teacher into a causal Micro-Conformer or CNN-TCN using 80-bin log-mel frames, export INT8 ONNX, and evaluate the full official test set plus a separately human-reviewed spontaneous Hinglish/code-switch set. Promotion should retain the `<=2%` false-completion gate while improving endpoint recall and meeting the target hardware latency.
