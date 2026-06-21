# Cloze Reader Fine-Tuning Pipeline
# Usage: make <target>
#
# Run the full pipeline:   make all
# Run a single stage:      make generate | filter | train | evaluate | export | deploy

SHELL := /bin/bash
PYTHON := source unsloth_env/bin/activate && python -u
COUNT := 300
DELAY := 2.0
EPOCHS := 3
MODEL := unsloth/Qwen3-4B-unsloth-bnb-4bit
QUANT := q4_k_m

.PHONY: all generate filter gutenberg combine train train-combined evaluate eval-v2 eval-v2-quick eval-v2-compare eval-v2-ollama eval-v2-test export deploy check clean help

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

all: generate filter gutenberg combine train-combined evaluate export ## Run full pipeline (1-2 hours)

check: ## Verify environment (GPU, unsloth, dependencies)
	@echo "=== Environment Check ==="
	@nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
	@$(PYTHON) -c "from unsloth import FastLanguageModel; print('unsloth: OK')"
	@$(PYTHON) -c "import httpx; print('httpx: OK')"
	@echo "=== All checks passed ==="

generate: ## Stage 1: Generate training data (interactive)
	@mkdir -p training_data
	@echo ""; \
	echo "=== Data Generation Setup ==="; \
	echo "  1) Remote API (reader.inference-arcade.com)"; \
	echo "  2) Local Ollama"; \
	echo ""; \
	read -p "Choose mode [1/2]: " mode; \
	read -p "Examples per task [$(COUNT)]: " count; \
	count=$${count:-$(COUNT)}; \
	case $$mode in \
		1) \
			read -p "Delay between requests in seconds [$(DELAY)]: " delay; \
			delay=$${delay:-$(DELAY)}; \
			echo ""; echo "Generating $$count examples/task via remote API..."; \
			$(PYTHON) generate_training_data.py --task all --count $$count --delay $$delay ;; \
		2) \
			read -p "Ollama model name: " model; \
			echo ""; echo "Generating $$count examples/task via local $$model..."; \
			$(PYTHON) generate_training_data.py --task all --count $$count --local --model $$model ;; \
		*) \
			echo "Invalid choice"; exit 1 ;; \
	esac

filter: ## Stage 2: Filter and validate training data
	$(PYTHON) filter_training_data.py

gutenberg: ## Stage 1b: Prepare Gutenberg training data (5k examples)
	@mkdir -p training_data
	$(PYTHON) prepare_gutenberg.py

combine: ## Stage 1c: Combine cloze + gutenberg data
	$(PYTHON) combine_datasets.py

train: ## Stage 3: Fine-tune Qwen3-4B on cloze data only (~1-2 hours)
	$(PYTHON) train_cloze_reader.py --model $(MODEL) --epochs $(EPOCHS)

train-combined: ## Stage 3b: Fine-tune on combined cloze + gutenberg data
	$(PYTHON) train_cloze_reader.py --model $(MODEL) --epochs $(EPOCHS) --combined

evaluate: ## Stage 4: Evaluate fine-tuned model (legacy)
	$(PYTHON) evaluate_model.py --model cloze_reader_lora --holdout 50

eval-v2: ## v2 eval: layered leak detection, threshold-gated, hits inference_server on :1234
	$(PYTHON) -m eval.runner --n-passages 20 --verbose

eval-v2-quick: ## v2 eval, 5 passages/task, no comparison (smoke test)
	$(PYTHON) -m eval.runner --quick --verbose

eval-v2-compare: ## v2 eval with head-to-head vs Gemma-3-27B
	$(PYTHON) -m eval.runner --n-passages 20 --compare gemma --verbose

eval-v2-ollama: ## v2 eval with bf16 vs Q4_K_M (Ollama) head-to-head
	$(PYTHON) -m eval.runner --n-passages 20 --compare ollama --verbose

eval-v2-test: ## Detector unit tests + gold-set precision/recall
	$(PYTHON) -m pytest eval/tests -v

export: ## Stage 5: Export to GGUF
	$(PYTHON) export_model.py --quantization $(QUANT)

deploy: ## Stage 6: Register with Ollama and test
	ollama create cloze-reader -f Modelfile
	@echo "Testing model..."
	@echo 'Select 1 easy word (4-12 letters) from this passage: "The old house stood silent among the trees, its windows dark and empty."' | \
		ollama run cloze-reader
	@echo "\n=== Model deployed as 'cloze-reader' ==="

status: ## Show current progress (data counts, checkpoints)
	@echo "=== Training Data ==="
	@for f in training_data/*_raw.jsonl; do \
		[ -f "$$f" ] && echo "  $$(basename $$f): $$(wc -l < $$f) examples" || true; \
	done 2>/dev/null || echo "  (none yet)"
	@echo ""
	@[ -f training_data/all_filtered.jsonl ] && \
		echo "  all_filtered.jsonl: $$(wc -l < training_data/all_filtered.jsonl) examples" || \
		echo "  (not filtered yet)"
	@echo ""
	@echo "=== Model Artifacts ==="
	@[ -d cloze_reader_lora ] && echo "  LoRA adapter: cloze_reader_lora/" || echo "  LoRA: (not trained yet)"
	@[ -d cloze_reader_gguf ] && echo "  GGUF: cloze_reader_gguf/" || echo "  GGUF: (not exported yet)"
	@[ -f evaluation_results.json ] && echo "  Eval: evaluation_results.json" || echo "  Eval: (not evaluated yet)"

clean: ## Remove all generated data and model artifacts
	@echo "This will delete training_data/, checkpoints, LoRA, GGUF, and merged model."
	@read -p "Are you sure? [y/N] " confirm && [ "$$confirm" = "y" ] || exit 1
	rm -rf training_data/ cloze_reader_lora/ cloze_reader_merged/ cloze_reader_gguf/ cloze_reader_checkpoints/
	rm -f evaluation_results.json Modelfile
	@echo "Cleaned."
