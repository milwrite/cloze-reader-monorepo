#!/usr/bin/env bash
# Chain four more cycles of Gemini data generation after the in-flight cycle 1 finishes.
# Cumulative targets per task: 500 (cycle 1, already running) → 1000 → 1500 → 2000 → 2500.
# Final: 4 tasks × 2500 = 10,000 Gemini-distilled examples in training_data/gemini/.

set -euo pipefail
cd "$(dirname "$0")"
source unsloth_env/bin/activate

# Wait for any currently-running generate_training_data.py to finish.
while pgrep -f generate_training_data.py >/dev/null 2>&1; do
  sleep 30
done

LOG=/tmp/gemini_cycles.log
echo "=== Starting cycles 2-5 at $(date -Is) ===" | tee -a "$LOG"

for target in 1000 1500 2000 2500; do
  echo "--- Cycle target=$target/task started $(date -Is) ---" | tee -a "$LOG"
  python generate_training_data.py \
    --gemini --task all --count "$target" \
    --output-dir training_data/gemini \
    >> "$LOG" 2>&1
  echo "--- Cycle target=$target/task done $(date -Is) ---" | tee -a "$LOG"
done

echo "=== All cycles complete at $(date -Is) ===" | tee -a "$LOG"
echo "Per-task counts:" | tee -a "$LOG"
wc -l training_data/gemini/*_raw.jsonl | tee -a "$LOG"
