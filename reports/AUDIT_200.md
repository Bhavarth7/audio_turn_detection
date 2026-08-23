# Balanced 200-Clip Training Audit

Generated: 2026-08-24

## Purpose

This is a small, reproducible data gate for model and pipeline development. All examples come from `pipecat-ai/smart-turn-data-v3.2-train`; no official test examples are included. The set is deliberately balanced by language group and endpoint label, so it is not an estimate of the natural training distribution.

## Composition

| Dimension | Count |
|---|---:|
| Total | 200 |
| Complete | 100 |
| Incomplete | 100 |
| Hindi | 60 |
| Marathi | 40 |
| English | 60 |
| Other languages | 40 |
| Synthetic | 162 |
| Non-synthetic | 38 |

- Audio size: 26.79 MB.
- Total duration: 23.51 minutes.
- Median clip duration: 6.42 seconds.
- Sample rate: 16 kHz for all 200 clips.
- Filler tags: mid 73, end 28, mid+end 15, none 35, unknown/null 49.

## Validation

- Manifest schema: valid.
- Audio files present: 200/200.
- SHA-256 integrity checks: 200/200 passed.
- Duplicate candidate IDs: none.
- Label balance: exact.
- Language quotas: exact.

Expected warnings:

1. Speaker IDs are missing for all rows because the published Smart Turn schema does not provide them.
2. All 200 records are `clip_endpoint` supervision. They must not be used as time-aligned frame labels.

## Data-quality conclusion

This set is suitable for validating loaders, teacher training, metrics, slicing, and model overfit tests. It is not sufficient for the final Hinglish claim:

- no explicit Hinglish/code-switch label;
- no transcript or word timestamps;
- synthetic audio dominates;
- no speaker/conversation grouping is possible.

The next dataset gate remains a separate transcript-capable, speaker-grouped Hinglish candidate set with human endpoint review.

## Heuristic baseline on this set

At the existing fixed 0.70 threshold:

- Balanced accuracy: 62%.
- Endpoint recall: 74%.
- Incomplete recall: 50%.
- False Completion Rate: **50%**.
- Confusion matrix: TP 74, TN 50, FP 50, FN 26.

This decisively fails the proposed FCR ceiling and confirms that the acoustic heuristic must not be tuned or promoted. The learned teacher is required.

When threshold search enforces FCR ≤2%, the best available heuristic operating point is threshold 0.84 with 1% FCR but only **1% endpoint recall**. Thresholding therefore cannot rescue this baseline; it simply predicts almost everything as incomplete.

## Reproduce

```powershell
python prepare_candidates.py --max-scan 10000
python candidate_manifest.py data/manifests/audit_200.jsonl --require-audio
python score_manifest.py data/manifests/audit_200.jsonl --threshold 0.70
```
