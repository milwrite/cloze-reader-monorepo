#!/usr/bin/env bash
# Three-cycle Gemini distillation + filter + merge + continue PEFT + eval.
# Cumulative per-task targets: 500 (cycle 1, in flight) → 1000 → 1500.
# Final corpus: 4 tasks × 1500 = 6,000 Gemini-distilled examples merged
# with the existing 15,981 Gemma-distilled filtered examples.

set -euo pipefail
cd "$(dirname "$0")"
source ../unsloth_env/bin/activate

LOG=/tmp/gemini_pipeline.log
exec > >(tee -a "$LOG") 2>&1
echo "=== Pipeline started $(date -Is) ==="

# 1. Wait for cycle 1 (already running) to finish.
echo "Waiting for in-flight cycle 1 to finish..."
while pgrep -f generate_training_data.py >/dev/null 2>&1; do
  sleep 30
done
echo "Cycle 1 done. Counts:"
wc -l training_data/gemini/*_raw.jsonl

# 2. Cycles 2 and 3.
for target in 1000 1500; do
  echo "--- Cycle target=$target/task started $(date -Is) ---"
  python generate_training_data.py \
    --gemini --task all --count "$target" \
    --output-dir training_data/gemini
  echo "--- Cycle target=$target/task done $(date -Is) ---"
done

echo "=== Generation complete. Counts: ==="
wc -l training_data/gemini/*_raw.jsonl

# 3. Filter the new Gemini data through the same constraint validators.
echo "=== Filtering Gemini data ==="
python filter_training_data.py \
  --input training_data/gemini/all_raw.jsonl \
  --output training_data/gemini/all_filtered.jsonl

# 4. Merge old (Gemma) + new (Gemini) filtered corpora.
echo "=== Merging old + new filtered data ==="
cat training_data/all_filtered.jsonl \
    training_data/gemini/all_filtered.jsonl \
  > training_data/all_merged.jsonl
echo "Merged total:"
wc -l training_data/all_merged.jsonl

# 5. Snapshot v1 BEFORE training overwrites cloze_reader_lora/. Without this,
# the A/B has nothing to compare against.
if [ ! -d cloze_reader_lora_v1 ]; then
  echo "=== Snapshotting v1 adapter to cloze_reader_lora_v1/ ==="
  cp -r cloze_reader_lora cloze_reader_lora_v1
fi

# Continue PEFT from existing adapter — 1 epoch, lower LR. The adapter has
# already converged on Gemma data; we just expose it to Gemini's distribution
# without forgetting working behaviors.
echo "=== Continuing PEFT from cloze_reader_lora ==="
python train_cloze_reader.py \
  --resume-from cloze_reader_lora \
  --data training_data/all_merged.jsonl \
  --epochs 1 \
  --lr 5e-5 \
  --output cloze_reader_checkpoints_v2

# 6. Evaluate v2 adapter — uses existing inference_server.py setup.
# The merged-model server at :1234 needs to be restarted against the new
# adapter; this script can't safely kill+restart it without user oversight,
# so we stop here and report.
echo "=== Pipeline done $(date -Is). ==="
echo
echo "Next steps (manual):"
echo "  1. Restart inference_server.py against the v2 LoRA so the head-to-head"
echo "     eval can probe both quantization levels:"
echo "       pkill -f inference_server.py"
echo "       python inference_server.py --model cloze_reader_lora &"
echo
echo "  2. Re-export to GGUF + Ollama if you want to play in the game:"
echo "       python export_model.py --quantization q4_k_m"
echo "       ollama create cloze-reader -f Modelfile"
echo
echo "  3. Run the head-to-head eval against the previous run:"
echo "       python -m eval.run_q4_vs_bf16 --n 32 --out eval_v2_vs_v1.json"
