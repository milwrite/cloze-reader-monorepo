# Cloze-Reader Devlog

Chronological notes on the post-Gemma fine-tune arc. One entry per working day.
Numbers are pulled from `evaluation_results_matrix.json` and the cron logs in
`logs/distill_*.log` and `logs/post_cycle6_eval_*.log`.

## 2026-04-27 — Launched 6-cycle Gemini distillation

Kicked off the additive Gemini-distilled continued-PEFT chain at 01:00 EDT.
Each cycle generates `+500/task` of fresh data via `google/gemini-3.1-flash-lite-preview`
on OpenRouter, filters with the existing constraint validators, merges with
the legacy Gemma-distilled corpus, snapshots the live LoRA, and runs one epoch
of continued PEFT at `lr=5e-5`.

Cron cadence `*/30 1-23 * * 1` plus a `/tmp/cloze_reader_distill.lock` guard
gives a single chained invocation that runs back-to-back cycles inside one
fire — overlapping fires no-op safely. `MAX_CYCLES=6` hard-stops the chain.

Total wall time ended up almost exactly the predicted ~22h end-to-end.

## 2026-04-28 — Cycle 6 landed; first eval attempts failed

**02:45 EDT.** Chain exited cleanly after cycle 6. Per-cycle final loss:

| Cycle | Train loss | Train set size |
|------:|-----------:|---------------:|
| 1 | 0.5152 | 16,942 |
| 2 | 0.5145 | 18,303 |
| 3 | 0.4936 | 18,861 |
| 4 | 0.4724 | 19,344 |
| 5 | 0.4508 | 19,820 |
| 6 | **0.4304** | 20,310 |

**Slope was almost perfectly linear** at -0.020 to -0.022 per cycle from
cycle 3 onward — no asymptote yet. A hypothetical cycle 7 would have landed
near 0.41. Train loss said the data was still adding signal; the eval would
later say otherwise on the metric we cared about.

Built `post_cycle6_eval.sh` to spin up two `inference_server.py` instances
(v1=`cloze_reader_lora_cycle1` baseline, v2=`cloze_reader_lora` post-cycle-6),
run `eval.run_matrix` for the 4-cell `prompt × adapter` attribution, and
self-remove from crontab on success. Tried to install a one-shot cron entry;
sandbox blocked it. Ran the script directly in the foreground instead.

### Bug 1: port collision (silent)

Script defaulted v1 to port 1234. The long-running merged-bf16 server (PID
251236, up since Apr 17) already holds 1234. Per CLAUDE.md, that's its
canonical port: `:1234` is reserved for `cloze_reader_merged`. v1 server
crashed on bind with `OSError: Address already in use`. The eval's
`wait_ready` health check still passed because the existing server on 1234
responded — meaning the matrix sent v1 traffic to the *merged* model, not
the LoRA baseline it was supposed to.

Moved v1 → 1235, v2 → 1236. Existing port-8000 / port-1234 services left
untouched.

### Bug 2: 0 prompts per cell (silent)

After fixing the ports, the eval ran end-to-end but produced "0 prompts"
in every cell. Tracing through `run_matrix.py:115`:

```
Loading 17 holdout passages (seed=42)...
Total: 0 passages
```

`load_holdout_passages(n=17)` falls through to `_fetch_hf_passages` when
the cache has fewer rows than requested. That function silently catches
*any* exception and returns `[]` (line 103). Fallback chain then tries
`training_data/all_raw.jsonl`, which doesn't exist at the root — the
Gemini pipeline writes to `training_data/gemini/all_raw.jsonl`. Both
silent failures stacked and the eval ran on 0 passages.

Capped `--n-passages` to 5 (what the cache actually had) and re-ran.
Result was useless but technically valid — see "n=5 was a smoke test"
in the next entry.

## 2026-04-29 — Found the silent fallback root cause; n=40 produced real numbers

The 5-passage results showed `hint.no_leak` flat at 80% across all four
cells. I read this as "the same single hard passage flips in every cell"
and predicted that n=40 might reveal real movement.

**That prediction was wrong, and I knew it would be testable as soon as
I figured out why the HF fetch was silently failing.** Ran a probe:

```python
from datasets import load_dataset
load_dataset("manu/project_gutenberg", split="train", streaming=True)
# ValueError: Bad split: train. Available splits: ['de', 'en', 'es', ...]
```

**The HF dataset was reorganized.** It no longer has a `train` split; it
keys by language. CLAUDE.md even says "English split (61,340 books)" in
plain English — the code was just stale. The `try: ... except Exception:
return []` at `eval/datasets.py:103` ate the `ValueError` indistinguishably
from `ConnectionError` or `ImportError`.

### Two-line fix in `eval/datasets.py`

```python
# line 102 — was: split="train"
ds = load_dataset("manu/project_gutenberg", split="en", streaming=True)

# line 165 — was: training_data/all_raw.jsonl
src = Path(__file__).parent.parent / "training_data" / "gemini" / "all_raw.jsonl"
```

Refreshed the holdout cache to 40 fresh Gutenberg passages and re-ran the
matrix. **24 minutes, 140 prompts × 4 cells, real signal:**

| Metric | v1_p1 (baseline) | v2_p2 (ship) | Δpp |
|---|---:|---:|---:|
| **hint.no_leak** | **72.5%** | **72.5%** | **0** |
| hint.no_leak_cheap (exact-only) | 95.0% | 95.0% | 0 |
| hint.word_count_ok | 72.5% | 100.0% | **+27.5** |
| batch_selection.constraints_pass | 55.0% | 75.0% | **+20.0** |
| word_selection.constraints_pass | 64.9% | 68.4% | +3.6 |
| word_selection.count_ok | 37.5% | 37.5% | 0 |
| contextualization.no_preamble | 97.5% | 97.5% | 0 |

### Three things I had wrong at n=5

1. "Same 11 passages leak in every cell" → wrong, see 2026-05-10 entry.
2. "Ship `v2_p1`, not `v2_p2`" → wrong; at n=40 the v2 prompt + v2 adapter
   wins on every metric that moves.
3. "v2 prompt has -20pp interaction with v2 adapter" → was a single-fixture
   flip on n=5. At n=40 the prompt contributes +22.5pp on `hint.word_count_ok`
   and +10pp on `batch_selection.constraints_pass`.

### The headline finding

**Training loss dropped 16.5% over 6 cycles. `hint.no_leak` moved by 0pp.**

The cycles taught the model:
- Hint formatting and length (`hint.word_count_ok` +27.5pp)
- Batch-selection structural validity (`batch_selection.constraints_pass` +20pp)
- Modest word-selection improvements (~+3.6pp)

The cycles didn't move:
- `hint.no_leak` (the headline metric)
- `hint.no_leak_cheap` (already 95% — the original eval ran only this layer)
- `word_selection.count_ok` — stuck at 37.5% across all cells, smells like
  a model-or-validator mismatch worth investigating separately.

The 22.5pp gap between `no_leak_cheap` (95%) and `no_leak` (72.5%) is exactly
the motivation for `eval/leak_detection.py`'s 9-layer detector: the cheap
exact-match check reports "we're crushing it"; the layered semantic detector
shows ~1 in 4 hints semantically gives the answer away.

## 2026-05-10 — Leak attribution: what's actually failing

Pulled the per-row hint failures from `evaluation_results_matrix.json`.

### Correction to "the same 11 leak in every cell"

Wrong on Apr 29. **Only 5 hint rows leak in all four cells**; the remaining
6 per cell churn — different fixtures flag in different cells. Exactly-11-per-cell
was coincidence.

| Set | Indices | Count |
|---|---|---:|
| Leak in **all four** cells | 12, 18, 33, 34, 38 | 5 |
| Leak in **any** cell | 2,3,5,12,14,17,18,22,24,25,27,28,32,33,34,37,38 | 17 |

### The 5 hardcore-persistent leakers

| # | Target | Hint type | Why it leaks every cell |
|--:|---|---|---|
| 12 | **came** | part_of_speech | "verb… show tense / past, present, future" → hypernym + gloss_overlap on the verb-tense cluster |
| 18 | **splendid** | word_category | "qualities… high level of excellence or beauty" → near-verbatim WordNet gloss |
| 33 | **here** | sentence_role | "place marker / location / preposition" → substring (literal "here" appears in v2_p2's response), hypernym, gloss |
| 34 | **application** | word_category | "actions… formal request" → that *is* the dictionary definition |
| 38 | **hands** | word_category | "body parts of an animal/person" → hypernym chain `hands → body_part → person` |

### Layer triggers across all 4 cells (44 leak events × layers fired)

| Layer | Hits | Catches |
|---|---:|---|
| gloss_overlap | 24 | hint embedding ≈ WordNet gloss embedding |
| hypernym | 21 | hint contains a WordNet ancestor of target |
| definition | 10 | hint sentence-transformer-similar to dictionary entry |
| exact / substring | 6 | the target word literally appears |
| synonym | 2 | hint contains a WordNet synonym |

`gloss_overlap` + `hypernym` together = 75% of all leak triggers.

### Interpretation

For high-frequency words with transparent definitions (`splendid`,
`application`, `hands`), **giving a useful hint and leaking via gloss/hypernym
are essentially the same operation.** You can't describe `splendid` as a
"quality" without that being its definition. You can't categorize `application`
as an "action" without that being what `application` *means*. The Gemini
teacher leaks on these too — it's where the supervised signal came from —
so 6 cycles of more-of-the-same can't move it.

This isn't a model deficiency. It's a tension baked into the task that
needs a different mechanism than supervised distillation to address.

### Caveats the detector itself contributes

- `here`'s v2_p2 cell flagged `exact` because the response said
  "It acts as a preposition here, …" — discourse use of "here," not a
  reference to the target. The detector can't disambiguate use vs mention.
- `came` flags hypernym because in WordNet `came → come → arrive →
  action verb`, and "tense" / "past tense" pulls in the verb cluster.
  Borderline — explaining grammar concepts that apply to all verbs gets
  penalized when the target happens to be a verb.
- A more honest version of the metric would split "leaks on
  high-WordNet-density targets" (intrinsic, ~5/40 here) from "leaks on
  threadable targets" (where the model could plausibly do better) before
  reporting a single rate.

## State as of this entry

- **Live adapter** = `cloze_reader_lora/` (post-cycle-6, train_loss 0.4304).
  This is what `train_cloze_reader.py --resume-from` would pick up.
- **Versioned snapshots** at `cloze_reader_lora_cycle{1..6}/` — cycle 1
  is the pre-Gemini baseline used as the v1 endpoint in the matrix.
- **Distill cron** still installed (`*/30 1-23 * * 1`), counter at 6.
  Next Monday fire will hit `MAX_CYCLES` and exit with a no-op log line.
  Bump `MAX_CYCLES` in `distill_cycle.sh` to extend; remove the crontab
  line to stop entirely.
- **Holdout cache** at `eval/fixtures/holdout_passages.jsonl` now has 40
  fresh Gutenberg passages (was 5).
- **Eval reports** at `EVALUATION_REPORT_matrix.md` and
  `evaluation_results_matrix.json`.
- **Long-running services unchanged**: merged-bf16 server on `:1234` (PID
  251236, up since Apr 17), Ollama Q4 model still at `cloze-reader:latest`.

## Open questions / next moves

Listed in approximate effort/value order:

1. **Use-vs-mention guard on `exact`/`substring` layers** — only count the
   target as leaking if not used as a discourse adverb (`"here"`, `"so"`).
   Drops false positives without weakening the safety claim. ~30 minutes.
2. **Stratified `hint.no_leak` metric** — split by target-word leakability
   (WordNet hypernym depth × gloss length). Headline becomes "leaks on
   threadable targets" so future training/prompting work has a fair number
   to chase. ~2-3 hours including fixture annotation.
3. **Investigate `word_selection.count_ok` at 37.5%** — flat across all
   cells means it's not the model getting better or worse, it's a structural
   mismatch between the prompt (asks for N words) and the validator (counts
   how many?). Could be a 5-line fix or could be a deeper problem; worth
   the diagnosis since it's polluting the headline.
4. **Rejection-sampling against the layered detector at generation time**
   — when calling Gemini for the next cycle's hint data, score each output
   with `eval/leak_detection.py` and toss the leakers before they enter
   the training set. Only mechanism that can plausibly move the 27.5%
   true leak rate without a different training objective. Multi-day.
5. **DPO or RLAIF against the detector** — proper way to optimize a metric
   the supervised loss can't see. Significant infra work; worth scoping
   only after #4 establishes whether even clean supervised data hits a
   ceiling above 72.5%.

## Lessons from the arc

- **Silent fallbacks hide real bugs**. Two of them stacked (HF split
  rename, missing `all_raw.jsonl` path) and the eval ran for who-knows-how-long
  on a 5-passage smoke fixture before anyone noticed. The
  `try: ... except Exception: return []` pattern is the proximate cause —
  any of those except blocks should at minimum log what was caught.
- **n=5 is a smoke test, not an eval.** Per-rate resolution is ±20pp.
  Yesterday's "ship `v2_p1` not `v2_p2`" call was confidently wrong because
  it was reading single-fixture flips as signal. Always sanity-check
  fixture size before drawing conclusions.
- **Train loss can drop without the metric you care about moving.** This
  isn't a surprise in principle, but it's striking how cleanly it played
  out here: -16.5% loss, +0.0pp leak rate. The supervised loss is dominated
  by formatting tokens; semantic properties of small task slices barely
  contribute. Don't treat training curves as a proxy for capability.
- **CLAUDE.md was right about `:1234`**. The "merged on `:1234`" convention
  was documented; ignoring it cost an eval run. Read the local doc before
  the global default.
