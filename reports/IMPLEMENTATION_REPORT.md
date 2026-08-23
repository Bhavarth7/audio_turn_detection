# Implementation Report

Date: 2026-08-24

## Objective

At a pause proposed by VAD, estimate whether an Indian multilingual speaker has finished the turn (`COMPLETE`) or is likely to continue (`INCOMPLETE`). False completion is the primary failure because it causes the assistant to interrupt the user.

## What was built

- A working Gradio microphone/upload demo with Auto, learned, and heuristic backends.
- A deterministic audio path: mono, 16 kHz, most recent eight seconds, end-aligned.
- A frozen Whisper Tiny acoustic encoder with end-focused statistical pooling and a 150,017-parameter binary head.
- A reproducible manifest builder, integrity validator, stratified train/validation split, embedding cache, trainer, constrained threshold search, slice metrics, and five-example Gradio smoke runner.
- A 600-clip balanced development sample from `pipecat-ai/smart-turn-data-v3.2-train`: 300 complete and 300 incomplete; 180 Hindi, 180 English, 120 Marathi, and 120 other-language clips.

The shipped endpoint artifact is approximately 604 KB. It stores the trained head and model configuration; the standard `openai/whisper-tiny` encoder is loaded separately.

## Decisions and assumptions

1. The supplied data is clip-level endpoint supervision, not time-aligned frame supervision. It is valid for a candidate-pause classifier but cannot prove frame-level delay or a 200 ms lookahead guarantee.
2. `endpoint_bool=true` is the positive class. Incomplete examples, particularly filler slices, receive higher loss weight.
3. The split is deterministic and stratified by language mode and label. Speaker grouping is not possible because speaker IDs are absent; this is recorded as a validation warning.
4. The operating threshold is chosen on validation under a maximum 2% false-completion rate. The five official test clips are not used for tuning.
5. No unverified traffic/TV/fan assets or fabricated frame labels were added. Those augmentations require licensed audio and auditable splice/alignment metadata.

## Results

Validation set (120 clips), threshold 0.50:

| Metric | Result |
|---|---:|
| False-completion rate | 1.67% (1/60) |
| Endpoint recall | 43.33% (26/60) |
| Incomplete recall | 98.33% (59/60) |
| Endpoint precision | 96.30% |
| F1 | 0.598 |
| Balanced accuracy | 70.83% |

The earlier 200-clip teacher achieved only 25% endpoint recall at 0% false completion on a 40-clip validation split. The larger set therefore improved useful recall while remaining inside the safety constraint.

Five fixed, untouched official test clips through the actual Gradio API:

- 4/5 correct;
- 1/2 complete clips detected;
- 3/3 incomplete clips correctly held, including Hindi mid/end-filler and Marathi mid-filler examples;
- zero false completions;
- about 205–308 ms warm CPU latency on the development machine.

This tiny smoke set checks the complete application path; it is not a statistically meaningful accuracy estimate.

## Honest verdict

The repository is now a reproducible, learned, working challenge baseline rather than a heuristic UI shell. It demonstrates the core product decision and strongly prioritizes not cutting speakers off.

It does not yet satisfy the full deployment objective. Whisper Tiny is a teacher, the full encoder is larger than five million parameters, and measured CPU latency exceeds 50 ms. One Marathi completion was also missed. Calling this the final tiny streaming detector would overstate the evidence.

## Next experiment

Train the planned causal CNN-TCN or two-layer Micro-Conformer student on 80-bin log-mel frames, using teacher probabilities plus the true label. Constrain future context to 200 ms, export INT8 ONNX, and promote only if it preserves the <=2% false-completion gate while improving endpoint recall and reaching the hardware latency budget. Final evidence must include the full official test set, a separately human-reviewed spontaneous Hinglish/code-switch set, and frame-level endpoint-delay percentiles.
