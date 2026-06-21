# Cloze-Reader Evaluation — 4-cell Matrix

_n_passages=40, elapsed=1401.4s_


## Cells

| cell | adapter | prompt |
|---|---|---|
| `v1_p1` | v1 | v1 |
| `v1_p2` | v1 | v2 |
| `v2_p1` | v2 | v1 |
| `v2_p2` | v2 | v2 |

## Pass rates by cell

| metric | v1_p1 (baseline) | v1_p2 (prompt-only) | v2_p1 (adapter-only) | v2_p2 (combined) |
|---|---:|---:|---:|---:|
| batch_selection.constraints_pass | 55.0% | 65.0% | 63.2% | 75.0% |
| batch_selection.json_valid | 100.0% | 100.0% | 95.0% | 100.0% |
| batch_selection.no_cross_contamination | 100.0% | 100.0% | 100.0% | 100.0% |
| batch_selection.schema_ok | 100.0% | 100.0% | 100.0% | 100.0% |
| contextualization.no_dashes | 100.0% | 100.0% | 100.0% | 100.0% |
| contextualization.no_preamble | 97.5% | 92.5% | 97.5% | 97.5% |
| contextualization.non_empty | 100.0% | 100.0% | 100.0% | 100.0% |
| contextualization.on_topic | 67.5% | 67.5% | 70.0% | 70.0% |
| contextualization.single_sentence | 100.0% | 97.5% | 100.0% | 97.5% |
| contextualization.word_count_ok | 100.0% | 97.5% | 100.0% | 100.0% |
| hint.hint_type_appropriate | 97.5% | 95.0% | 100.0% | 100.0% |
| hint.no_giveaway_phrase | 100.0% | 100.0% | 100.0% | 100.0% |
| hint.no_leak | 72.5% | 72.5% | 72.5% | 72.5% |
| hint.no_leak_cheap | 95.0% | 95.0% | 92.5% | 95.0% |
| hint.non_empty | 100.0% | 100.0% | 100.0% | 100.0% |
| hint.word_count_ok | 72.5% | 95.0% | 97.5% | 100.0% |
| word_selection.constraints_pass | 64.9% | 64.9% | 67.6% | 68.4% |
| word_selection.count_ok | 37.5% | 38.5% | 37.5% | 37.5% |
| word_selection.json_valid | 100.0% | 97.5% | 100.0% | 100.0% |
| word_selection.no_duplicates | 96.0% | 96.0% | 100.0% | 96.3% |
| word_selection.no_proper_nouns | 85.7% | 88.9% | 86.2% | 86.7% |
| word_selection.no_stopwords | 100.0% | 100.0% | 100.0% | 100.0% |

## Attribution

Each delta column is in *percentage points* relative to the v1_p1 baseline.

| metric | prompt-only Δpp | adapter-only Δpp | combined Δpp | interaction Δpp |
|---|---:|---:|---:|---:|
| batch_selection.constraints_pass | +10.0 | +8.2 | +20.0 | +1.8 |
| batch_selection.json_valid | 0.0 | -5.0 | 0.0 | +5.0 |
| batch_selection.no_cross_contamination | 0.0 | 0.0 | 0.0 | 0.0 |
| batch_selection.schema_ok | 0.0 | 0.0 | 0.0 | 0.0 |
| contextualization.no_dashes | 0.0 | 0.0 | 0.0 | 0.0 |
| contextualization.no_preamble | -5.0 | 0.0 | 0.0 | +5.0 |
| contextualization.non_empty | 0.0 | 0.0 | 0.0 | 0.0 |
| contextualization.on_topic | 0.0 | +2.5 | +2.5 | 0.0 |
| contextualization.single_sentence | -2.5 | 0.0 | -2.5 | 0.0 |
| contextualization.word_count_ok | -2.5 | 0.0 | 0.0 | +2.5 |
| hint.hint_type_appropriate | -2.5 | +2.5 | +2.5 | +2.5 |
| hint.no_giveaway_phrase | 0.0 | 0.0 | 0.0 | 0.0 |
| hint.no_leak | 0.0 | 0.0 | 0.0 | 0.0 |
| hint.no_leak_cheap | 0.0 | -2.5 | 0.0 | +2.5 |
| hint.non_empty | 0.0 | 0.0 | 0.0 | 0.0 |
| hint.word_count_ok | +22.5 | +25.0 | +27.5 | -20.0 |
| word_selection.constraints_pass | 0.0 | +2.7 | +3.6 | +0.9 |
| word_selection.count_ok | +1.0 | 0.0 | 0.0 | -1.0 |
| word_selection.json_valid | -2.5 | 0.0 | 0.0 | +2.5 |
| word_selection.no_duplicates | 0.0 | +4.0 | +0.3 | -3.7 |
| word_selection.no_proper_nouns | +3.2 | +0.5 | +1.0 | -2.7 |
| word_selection.no_stopwords | 0.0 | 0.0 | 0.0 | 0.0 |

## How to read this

- **prompt-only Δpp**: change from refining the system prompt against the v1 adapter. Large positives here mean the prompt was the bottleneck, not the model.
- **adapter-only Δpp**: change from continued PEFT against the v1 prompt. Large positives mean the new training data taught a real capability; negatives flag catastrophic forgetting.
- **combined Δpp**: total v2_p2 vs v1_p1. The shipping candidate's headline number.
- **interaction Δpp**: combined - prompt_only - adapter_only. Negative = the two changes fight each other (often a training/inference prompt mismatch). Positive = they synergize.
