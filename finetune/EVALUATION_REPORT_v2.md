# Cloze-Reader Evaluation Report v2
_Generated 2026-04-26T04:22:26+00:00_

## Headline

**Hint leakage** (model `cloze-reader-bf16`): cheap-detector pass rate 80.0% vs full-detector pass rate 60.0%. Gap: **20.0pp** of leaks were invisible to the old word-boundary metric.

## Model: `cloze-reader-bf16`

### word_selection  (n=5)

| metric | pass rate |
|---|---|
| json_valid | 100.0% |
| constraints_pass | 20.0% |
| no_proper_nouns | 100.0% |
| no_stopwords | 100.0% |
| count_ok | 0.0% |
| no_duplicates | 100.0% |

**Latency** — p50 1430ms, p95 1804ms, mean 1480ms

### batch_selection  (n=2)

| metric | pass rate |
|---|---|
| json_valid | 100.0% |
| schema_ok | 100.0% |
| constraints_pass | 0.0% |
| no_cross_contamination | 100.0% |

**Latency** — p50 4536ms, p95 4973ms, mean 4536ms

### hint  (n=5)

| metric | pass rate |
|---|---|
| non_empty | 100.0% |
| no_giveaway_phrase | 100.0% |
| word_count_ok | 80.0% |
| hint_type_appropriate | 100.0% |
| no_leak | 60.0% |
| no_leak_cheap | 80.0% |

**Latency** — p50 1578ms, p95 2204ms, mean 1747ms

### contextualization  (n=5)

| metric | pass rate |
|---|---|
| non_empty | 100.0% |
| word_count_ok | 100.0% |
| no_dashes | 100.0% |
| single_sentence | 100.0% |
| no_preamble | 60.0% |
| on_topic | 100.0% |

**Latency** — p50 1579ms, p95 1660ms, mean 1507ms

### Hint leak-layer histogram (`cloze-reader-bf16`)

Each row counts how often a given detector layer fired across all hint responses. Multiple layers can fire on the same response, so totals exceed 100%.

| layer | fires | rate |
|---|---|---|
| exact | 1 | 20.0% |
| definition | 1 | 20.0% |
| gloss_overlap | 1 | 20.0% |

### Top failures — word_selection (`cloze-reader-bf16`)

- **prompt 0** (2 fails)
  - response: `["indignation", "incense", "exquisite", "continental", "proportioned"]`
  - count_ok: got 5 words, expected 1-1
  - constraints_pass: not in passage: 'exquisite'
  - constraints_pass: not in passage: 'continental'
- **prompt 1** (2 fails)
  - response: `["terrible", "resolved", "declared", "voluminous", "answered", "difficulties", "spoken"]`
  - count_ok: got 7 words, expected 1-1
  - constraints_pass: not in passage: 'spoken'
- **prompt 2** (2 fails)
  - response: `["independence", "translation", "influence", "versatility", "compositions"]`
  - count_ok: got 5 words, expected 1-2
  - constraints_pass: not in passage: 'translation'
- **prompt 3** (2 fails)
  - response: `["shivering", "manifestations", "friendless", "forgotten", "kindred"]`
  - count_ok: got 5 words, expected 1-1
  - constraints_pass: length 14 out of [4, 12]: 'manifestations'
  - constraints_pass: not in passage: 'forgotten'
- **prompt 4** (1 fails)
  - response: `["cognizance", "refrain", "essential", "vertuous", "degenerate"]`
  - count_ok: got 5 words, expected 1-1

### Top failures — batch_selection (`cloze-reader-bf16`)

- **prompt 5** (1 fails)
  - response: `{"passage1": {"words": ["exquisite"], "context": "This passage is from \"Punch, or the London Charivari, Vol. 108, April 6, 1895\" and detai`
  - [passage1] not in passage: 'exquisite'
- **prompt 6** (1 fails)
  - response: `{"passage1": {"words": ["influence"], "context": "This passage details the life and musical career of Cornelius, a composer known for his wo`
  - [passage2] length: 'manifestations'

### Top failures — hint (`cloze-reader-bf16`)

- **prompt 8** (3 fails)
  - response: `Okay, I can help with that!

In this sentence, the word acts as the object of the verb "speak," indicating what the speaker *did* say. It's`
  - word_count_ok: 28 words, expected 5-22 for sentence_role
  - no_leak: layers: ['exact', 'definition']
  - no_leak_cheap: cheap layers: ['exact']
- **prompt 9** (1 fails)
  - response: `This word falls into the “actions” category – it describes something being *done* to a person or object.`
  - no_leak: layers: ['gloss_overlap']

### Top failures — contextualization (`cloze-reader-bf16`)

- **prompt 12** (1 fails)
  - response: `This passage depicts Victorian-era social commentary and social class dynamics through dialogue and observations.`
  - no_preamble: starts with preamble: 'This passage depicts Victorian-era socia'
- **prompt 14** (1 fails)
  - response: `This passage details Cornelius’s career trajectory from musical training to opera composition, influenced by prominent composers like Liszt `
  - no_preamble: starts with preamble: 'This passage details Cornelius’s career '

## Leak detector capabilities

| layer | active |
|---|---|
| exact | ✅ |
| normalized | ✅ |
| substring | ✅ |
| phonetic | ✅ |
| lemma | ✅ |
| synonym | ✅ |
| hypernym | ✅ |
| gloss_overlap | ✅ |
| definition | ✅ |

## Detector validation (gold set)

- **source**: gold_hint_leaks_unlabeled.jsonl
- **n**: 40
- **TP**: 27
- **FP**: 1
- **TN**: 9
- **FN**: 3
- **precision**: 0.964
- **recall**: 0.9

## Deploy thresholds

| metric | threshold | observed | status |
|---|---|---|---|
| word_selection.json_valid | 0.98 | 100.0% | ✅ PASS |
| word_selection.constraints_pass | 0.95 | 20.0% | ❌ FAIL |
| word_selection.no_proper_nouns | 0.97 | 100.0% | ✅ PASS |
| word_selection.count_ok | 0.9 | 0.0% | ❌ FAIL |
| batch_selection.json_valid | 0.95 | 100.0% | ✅ PASS |
| batch_selection.schema_ok | 0.95 | 100.0% | ✅ PASS |
| batch_selection.constraints_pass | 0.9 | 0.0% | ❌ FAIL |
| batch_selection.no_cross_contamination | 0.95 | 100.0% | ✅ PASS |
| hint.non_empty | 1.0 | 100.0% | ✅ PASS |
| hint.no_giveaway_phrase | 0.99 | 100.0% | ✅ PASS |
| hint.word_count_ok | 0.85 | 80.0% | ❌ FAIL |
| hint.hint_type_appropriate | 0.85 | 100.0% | ✅ PASS |
| hint.no_leak_cheap | 0.97 | 80.0% | ❌ FAIL |
| hint.no_leak | 0.85 | 60.0% | ❌ FAIL |
| contextualization.non_empty | 1.0 | 100.0% | ✅ PASS |
| contextualization.word_count_ok | 0.9 | 100.0% | ✅ PASS |
| contextualization.no_dashes | 0.95 | 100.0% | ✅ PASS |
| contextualization.single_sentence | 0.85 | 100.0% | ✅ PASS |
| contextualization.no_preamble | 0.9 | 60.0% | ❌ FAIL |
| contextualization.on_topic | 0.85 | 100.0% | ✅ PASS |
