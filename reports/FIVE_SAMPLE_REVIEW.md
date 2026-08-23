# Five-Sample Gradio Review

Evaluation date: 2026-08-24  
Backend: `whisper-tiny-frozen-head-v1`  
Threshold: 0.50 (selected on validation under FCR <= 2%)

## Purpose

This is an end-to-end smoke review of the current Gradio application using five fixed clips from the official `pipecat-ai/smart-turn-data-v3.2-test` set. It checks download, audio decoding, Gradio upload, preprocessing, endpoint invocation, and response structure. The deliberately selected sample is too small and non-random for a meaningful accuracy estimate.

## Results

| Row | Language | Key slice | Expected | Predicted | P(complete) | Latency |
|---:|---|---|---|---|---:|---:|
| 0 | English | synthetic | Complete | Complete | 0.5116 | 225.21 ms |
| 2 | Hindi | mid + end filler, synthetic | Incomplete | Incomplete | 0.0057 | 233.95 ms |
| 3 | English | real/human | Incomplete | Incomplete | 0.3970 | 209.60 ms |
| 87 | Marathi | no filler, synthetic | Complete | **Incomplete** | 0.2331 | 204.83 ms |
| 96 | Marathi | mid-filler, synthetic | Incomplete | Incomplete | 0.4189 | 308.21 ms |

Observed smoke-set counts:

- Correct: 4/5
- Complete recall: 1/2
- Incomplete recall: 3/3
- False completions: 0/3 incomplete examples
- Warm inference latency: approximately 205–308 ms on the development CPU

## Verdict

### What is working

- The Gradio server launches and exposes a callable endpoint.
- Official FLAC clips can be converted, uploaded, decoded, normalized, and analyzed.
- The response includes decision, probabilities, threshold, backend, duration, features, and latency.
- Auto selects the learned artifact, while the heuristic remains an explicit fallback.
- The learned path rejects invalid/silent audio and preserves the same response contract.

### What is not working yet

- One Marathi complete utterance is still missed.
- The frozen Whisper teacher is roughly 4–6x slower than the sub-50 ms CPU target.
- The available source is clip-level supervision, so this result does not validate frame-level streaming latency or 200 ms lookahead.
- This five-clip set is a smoke test, not an accuracy claim.

Therefore the project now has a **working learned baseline and deployable demo**, with a safe result on this smoke set. It should not be represented as the final tiny streaming model.

## Required next gate

Before production promotion, run:

1. The full official test set for overall and slice metrics.
2. A separate human-reviewed Hinglish/code-switch challenge set.
3. Distillation into the causal sub-5M-parameter deployment network.
4. Streaming frame evaluation with false cutoffs and endpoint-delay percentiles.

The threshold in this review was selected on validation, not adjusted to these five examples. Promotion criteria should retain the <=2% false-completion constraint while improving endpoint recall and meeting the latency budget.
