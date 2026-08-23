# Smart Turn v3.2 Dataset Audit

Audit date: 2026-08-23

## Executive finding

The Pipecat Smart Turn v3.2 corpus is a strong multilingual starting point, but it is not by itself evidence of Hinglish robustness. It has Hindi and Marathi labels, no Hinglish/code-switch label, no usable transcript, and no speaker or conversation group ID. Most held-out audio is synthetic. We should use the official test set for comparable model metrics and add a small, human-reviewed real Hinglish challenge set for the actual Shiprocket objective.

## Confirmed schema

| Field | Type | Use |
|---|---|---|
| `audio` | audio | model input |
| `id` | UUID string | sample identity only |
| `language` | string | 23-language slice |
| `endpoint_bool` | bool | target; `true` is a complete endpoint |
| `midfiller` | nullable bool | filler slice |
| `endfiller` | nullable bool | filler slice |
| `synthetic` | bool | synthetic/real slice |
| `spoken_text` | null | unavailable for modeling/audit |
| `dataset` | string | source-domain slice |

## Size

| Corpus | Examples | Stored size | Mean duration |
|---|---:|---:|---:|
| Train | 270,946 | 41.4 GB | approximately 7.6 s in the API-scanned subset |
| Official test | 31,527 | 4.84 GB | 7.68 s |

Audio ranges beyond the production model's eight-second window (official test maximum 30.58 s). Preprocessing must retain the **last** eight seconds, matching the endpointing use case.

## Full official-test distribution

### Target balance

- Complete (`endpoint_bool=true`): 15,698 (49.79%)
- Incomplete (`endpoint_bool=false`): 15,829 (50.21%)

The target is essentially balanced, so raw accuracy is interpretable but still insufficient because false completion is more costly.

### Indian-language coverage

- Hindi: 1,284 (4.07%)
- Marathi: 774 (2.46%)
- Bengali: 1,000 (3.17%)
- Combined Hindi + Marathi: 2,058 (6.53%)
- Hinglish/code-switch: not identified

English is the largest language with 7,820 examples (24.80%). Language tags cannot tell us whether an English or Hindi clip contains code-switching.

### Synthetic coverage

- Synthetic: 25,664 (81.40%)
- Non-synthetic: 5,863 (18.60%)

This makes synthetic-vs-real slice reporting mandatory. A strong aggregate metric can hide poor performance on actual customer microphone audio.

### Filler metadata

- `midfiller`: true 12,674; false 12,112; null 6,741
- `endfiller`: true 8,259; false 16,527; null 6,741

Null is not equivalent to false and must remain a separate category during analysis.

### Source domains

There are 12 sources. The largest are `chirp3_1` (16,254), `chirp3_2` (8,428), and `liva_1` (3,831); together they make up about 90.44% of the official test set. Report source-level performance to prevent those domains from hiding regressions on human/filler-focused sources.

## Training-statistics caveat

The Hugging Face statistics endpoint returned a **partial** scan of 35,915 of 270,946 training rows. In that scanned subset the label is balanced (17,907 complete vs 18,008 incomplete), Hindi has 1,633 rows, Marathi 885, and 29,658/35,915 rows are synthetic. These values are directional only and must not be reported as full training-corpus counts.

## Data risks

1. **No Hinglish label or transcript:** code-switch performance cannot be measured from current metadata.
2. **No speaker/conversation IDs:** speaker-disjoint validation cannot be reconstructed from the published columns.
3. **Source overlap:** all 12 source names occur in the official test data, so this measures in-domain generalization more than new-domain robustness.
4. **Synthetic dominance:** model quality may be overstated for real callers.
5. **Long clips:** inconsistent crop direction would create train/serve skew.
6. **Nullable filler flags:** coercing null to false would corrupt slice metrics.

## Recommended data strategy

1. Keep the published train/test boundary intact for official results.
2. During development, sample training data by language × endpoint × synthetic × source instead of taking the first rows.
3. Oversample Hindi/Marathi only in training batches; retain natural and balanced reporting distributions.
4. Build a separate, consented, human-reviewed Hinglish set with at least these tags: complete/incomplete, filler, code-switch, long pause, self-correction, short reply, noise, speaker, and conversation.
5. Deduplicate any new data before splitting and group it by speaker/conversation.
6. Report official-test overall metrics plus Hindi, Marathi, English, synthetic, real, filler, and source slices; report the Hinglish challenge set separately.

## Minimum Hinglish challenge-set design

Target 500–1,000 candidate endpoints from at least 30 speakers, balanced by label and grouped by speaker. Include natural prompts such as order tracking, address correction, COD/refund questions, numbers/order IDs, list-like requests, and hesitant/self-correcting speech. Two annotators should independently label each endpoint, with adjudication for disagreement.

