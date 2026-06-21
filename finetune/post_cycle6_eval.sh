#!/usr/bin/env bash
# One-shot post-cycle-6 eval: spins up v1 (pre-Gemini baseline) and v2
# (post-cycle-6 final) inference servers, runs the 4-cell prompt x adapter
# matrix, and self-removes its crontab entry.
#
# Cells:
#   v1 = cloze_reader_lora_cycle1/  (snapshot taken before cycle 1 training)
#   v2 = cloze_reader_lora/         (live adapter, post-cycle-6)
#
# Scheduled by adding to crontab:
#   0 3 28 4 *  /home/milwrite/cloze-reader-monorepo/finetune/post_cycle6_eval.sh
# (3:00 AM EDT Tuesday April 28 — gives cycle 6 a ~15min buffer past expected
#  02:45 finish; script then waits up to 4h for the distill lockfile to clear.)

set -euo pipefail

# ROOT resolves to the directory of this script; VENV_ROOT points to the
# shared unsloth venv (override via VENV_ROOT=… if relocated).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_ROOT="${VENV_ROOT:-/home/milwrite/Desktop/unsloth}"
cd "$ROOT"

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/post_cycle6_eval_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1

PY="$VENV_ROOT/unsloth_env/bin/python"
LOCK="/tmp/cloze_reader_distill.lock"
COUNTER="$ROOT/training_data/gemini/.cycle_count"
V1_DIR="$ROOT/cloze_reader_lora_cycle1"
V2_DIR="$ROOT/cloze_reader_lora"
V1_PORT=1235  # 1234 is held by the long-running merged-bf16 server
V2_PORT=1236
N_PASSAGES=40  # full holdout (cache refreshed 2026-04-29 from HF en split)

echo "=== post_cycle6_eval started $(date -Is) ==="

# 1. Wait for cycle 6 to finish: distill lockfile clear AND counter at 6.
WAIT_DEADLINE=$(( $(date +%s) + 4 * 3600 ))
while :; do
  cycles=$(cat "$COUNTER" 2>/dev/null || echo 0)
  if [ ! -e "$LOCK" ] && [ "$cycles" -ge 6 ]; then
    echo "Cycle counter=$cycles, lock clear — proceeding."
    break
  fi
  if [ "$(date +%s)" -ge "$WAIT_DEADLINE" ]; then
    echo "ERROR: 4h wait expired (counter=$cycles, lock=$([ -e $LOCK ] && echo present || echo clear))."
    exit 1
  fi
  echo "Waiting (counter=$cycles, lock=$([ -e $LOCK ] && echo present || echo clear)) — sleeping 60s."
  sleep 60
done

# 2. Sanity check both adapter dirs exist.
for d in "$V1_DIR" "$V2_DIR"; do
  if [ ! -f "$d/adapter_model.safetensors" ]; then
    echo "ERROR: missing adapter at $d"
    exit 1
  fi
done

# 3. Start the two inference servers. Existing port-8000 server is left alone.
echo "--- Starting v1 server (port $V1_PORT) ---"
nohup "$PY" inference_server.py --model "$V1_DIR" --port "$V1_PORT" \
  >> "$LOG_DIR/inference_v1_$(date +%Y%m%d_%H%M).log" 2>&1 &
V1_PID=$!
echo "v1 pid=$V1_PID"

echo "--- Starting v2 server (port $V2_PORT) ---"
nohup "$PY" inference_server.py --model "$V2_DIR" --port "$V2_PORT" \
  >> "$LOG_DIR/inference_v2_$(date +%Y%m%d_%H%M).log" 2>&1 &
V2_PID=$!
echo "v2 pid=$V2_PID"

# Tear down servers on any exit so we don't leak GPU memory.
cleanup_servers() {
  echo "--- Stopping eval inference servers ---"
  kill "$V1_PID" "$V2_PID" 2>/dev/null || true
  wait "$V1_PID" "$V2_PID" 2>/dev/null || true
}
trap cleanup_servers EXIT

# 4. Wait for both endpoints to respond (Unsloth load takes 30-90s each).
wait_ready() {
  local url="$1" deadline=$(( $(date +%s) + 300 ))
  while :; do
    if curl -sf -m 5 -o /dev/null -X POST "$url" \
         -H 'Content-Type: application/json' \
         -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}'; then
      return 0
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      echo "ERROR: $url not ready after 5min."
      return 1
    fi
    sleep 5
  done
}
echo "--- Waiting for v1 endpoint ---"
wait_ready "http://127.0.0.1:$V1_PORT/v1/chat/completions"
echo "--- Waiting for v2 endpoint ---"
wait_ready "http://127.0.0.1:$V2_PORT/v1/chat/completions"

# 5. Run the matrix.
echo "--- Running eval matrix ---"
"$PY" -m eval.run_matrix \
  --v1-url "http://127.0.0.1:$V1_PORT/v1/chat/completions" \
  --v2-url "http://127.0.0.1:$V2_PORT/v1/chat/completions" \
  --n-passages "$N_PASSAGES"

echo "=== Eval complete $(date -Is) ==="
echo "Reports: EVALUATION_REPORT_matrix.md, evaluation_results_matrix.json"

# 6. Self-remove from crontab so this is genuinely one-shot.
echo "--- Removing self from crontab ---"
crontab -l | grep -v "post_cycle6_eval.sh" | crontab -
echo "Crontab updated."

echo "=== post_cycle6_eval done $(date -Is) ==="
