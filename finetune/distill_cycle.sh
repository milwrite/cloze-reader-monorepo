#!/usr/bin/env bash
# Gemini-distilled data + continued-PEFT cycle for cloze-reader.
# Designed for cron: idempotent, lockfile-guarded, additive per run.
#
# Each invocation:
#   1. Adds 500 examples/task via OpenRouter → Gemini 3.1 Flash Lite Preview
#   2. Filters new data through the same constraint validators
#   3. Merges old (Gemma) + all-cumulative new (Gemini) filtered data
#   4. Snapshots current adapter to cloze_reader_lora_YYYYMMDD/
#   5. Continues PEFT for 1 epoch at lr=5e-5
#
# Skips the run with a clear log if:
#   - Another distill is already in progress (lockfile)
#   - OPENROUTER_API_KEY is missing
#   - GPU is unavailable (training step)
#
# Crontab cadence (local ET): Mondays, every 30 min starting 1:00 AM. The
# lockfile guard means overlapping fires no-op safely if a cycle is still
# running (each cycle ≈ 20-25 min wall, so half the fires will be lock-skipped).
# MAX_CYCLES=6 hard-stop triggers regardless of cadence; once hit, every fire
# is an immediate no-op until you bump the cap or remove the cron line.
#   */30 1-23 * * 1 /home/milwrite/cloze-reader-monorepo/finetune/distill_cycle.sh

set -euo pipefail

# ROOT resolves to the directory of this script; VENV_ROOT points to the
# shared unsloth venv (override via VENV_ROOT=… if relocated).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_ROOT="${VENV_ROOT:-/home/milwrite/Desktop/unsloth}"
cd "$ROOT"

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/distill_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1

LOCK="/tmp/cloze_reader_distill.lock"
COUNTER="$ROOT/training_data/gemini/.cycle_count"
PY="$VENV_ROOT/unsloth_env/bin/python"
DELTA=500   # examples added per task per run
MAX_CYCLES=6  # auto-stop after this many cycles; bump to extend

echo "=== Distill chain started $(date -Is) ==="

# Acquire lock for the entire chain. Subsequent cron fires will see the lock
# held and exit cleanly (no "dropped" cycles — this invocation will run every
# remaining cycle back-to-back). Stale-lock handling stays in case a prior run
# was killed.
if [ -e "$LOCK" ]; then
  pid=$(cat "$LOCK" 2>/dev/null || echo "")
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    echo "Another chain is running (pid=$pid). Exiting cleanly."
    exit 0
  fi
  echo "Stale lock found (pid=$pid not alive); reclaiming."
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

# Sanity-check environment before charging the OpenRouter card.
if [ ! -f .env ] || ! grep -q "OPENROUTER_API_KEY=" .env; then
  echo "ERROR: OPENROUTER_API_KEY missing from .env — aborting."
  exit 1
fi
mkdir -p training_data/gemini

# Inner loop: run every remaining cycle back-to-back inside this single
# invocation. Each iteration writes the counter on success, so a crash
# mid-iteration leaves the counter at the last completed cycle and the next
# cron fire (or manual run) picks up cleanly from there.
while :; do
  cycles=$(cat "$COUNTER" 2>/dev/null || echo 0)
  if [ "$cycles" -ge "$MAX_CYCLES" ]; then
    echo "=== Reached MAX_CYCLES=$MAX_CYCLES (counter=$cycles). Chain done. ==="
    echo
    echo "Manual next steps to deploy + eval the final adapter:"
    echo "  pkill -f inference_server.py"
    echo "  nohup $PY inference_server.py >> $LOG_DIR/inference_server.log 2>&1 &"
    echo "  $PY export_model.py --quantization q4_k_m"
    echo "  ollama create cloze-reader -f Modelfile"
    echo "  $PY -m eval.run_q4_vs_bf16 --n 32 --out eval_final.json"
    echo
    echo "To extend: edit MAX_CYCLES at the top of this script."
    echo "To stop entirely: crontab -e and delete the distill_cycle.sh line."
    exit 0
  fi

  cycles=$((cycles + 1))
  target=$((cycles * DELTA))
  echo
  echo "########## Cycle #$cycles of $MAX_CYCLES (target $target/task) $(date -Is) ##########"

  # 1. Generate.
  echo "--- Generation: target $target/task ---"
  "$PY" generate_training_data.py \
    --gemini --task all --count "$target" \
    --output-dir training_data/gemini

  # 2. Filter the new Gemini data.
  echo "--- Filtering ---"
  "$PY" filter_training_data.py \
    --input  training_data/gemini/all_raw.jsonl \
    --output training_data/gemini/all_filtered.jsonl

  # 3. Merge old Gemma-distilled + new Gemini-distilled filtered data.
  echo "--- Merging ---"
  cat training_data/all_filtered.jsonl \
      training_data/gemini/all_filtered.jsonl \
    > training_data/all_merged.jsonl
  echo "Merged total:"
  wc -l training_data/all_merged.jsonl

  # 4. Snapshot current adapter so each cycle keeps a versioned baseline for A/B.
  SNAP="cloze_reader_lora_cycle${cycles}"
  if [ ! -d "$SNAP" ]; then
    echo "--- Snapshotting current adapter to $SNAP/ ---"
    cp -r cloze_reader_lora "$SNAP"
  fi

  # 5. Continue PEFT — fails loud if GPU is unavailable (cron mail-on-failure).
  echo "--- Continuing PEFT (1 epoch, lr=5e-5) ---"
  "$PY" train_cloze_reader.py \
    --resume-from cloze_reader_lora \
    --data training_data/all_merged.jsonl \
    --epochs 1 \
    --lr 5e-5 \
    --output cloze_reader_checkpoints_cycle"$cycles"

  # 6. Mark cycle complete only after training succeeds. A crash before this
  # leaves the counter unchanged so the next run retries the same cycle.
  echo "$cycles" > "$COUNTER"

  echo "=== Cycle #$cycles complete $(date -Is) ==="
  echo "  Adapter saved at cloze_reader_lora/ (overwritten); prior at $SNAP/"
done
