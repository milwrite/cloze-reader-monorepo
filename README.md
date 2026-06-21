# cloze-reader monorepo

Unified working directory for the cloze-reader project — live web app, the RPG inquiry-panel redesign, and the LoRA fine-tuning workbench, all under one tree.

Consolidated from three sources on 2026-05-22:

| Subproject | Origin | Where it lives here |
|---|---|---|
| Live web app (frontend + FastAPI) | `github.com/milwrite/cloze-reader` (commit `ab8ca61`) | [`app/`](app/) |
| RPG inquiry-panel redesign | this Claude Code session | overlaid in [`app/src/`](app/src/) ([plan](docs/rpg-inquiry-redesign-plan.md)) |
| LoRA fine-tuning workbench (Qwen3.5-0.8B) | `~/Desktop/unsloth/cloze-reader/` (origin `github.com/zmuhls/cloze-reader`) | [`finetune/`](finetune/) |

## Layout

```
cloze-reader-monorepo/
├── app/                          # live cloze-reader web app
│   ├── index.html                  # frontend
│   ├── src/                        # JS modules — chatInterface.js has the RPG redesign
│   ├── app.py                      # FastAPI backend with /api/ai/chat proxy
│   ├── redis_*.py                  # leaderboard + analytics
│   ├── Dockerfile / docker-compose.yml
│   └── requirements.txt
├── finetune/                     # LoRA workbench
│   ├── train_cloze_reader.py       # SFT trainer (Unsloth + PEFT + TRL)
│   ├── inference_server.py         # OpenAI-shape server on :1234, serves "cloze-reader"
│   ├── eval/                       # 9-layer leak detector + holdout suite
│   ├── distill_cycle.sh            # weekly Gemini-distill cycle driver
│   ├── cloze_reader_lora/          # current LoRA adapter (44M)         ← hardlinked
│   ├── cloze_reader_merged/        # merged Qwen3.5-0.8B weights (1.7G) ← hardlinked
│   ├── cloze_reader_gguf/          # GGUF exports bf16 + Q4_K_M (3.6G)  ← hardlinked
│   ├── cloze_reader_checkpoints*/  # cycle-0..6 SFT checkpoints         ← hardlinked
│   ├── cloze_reader_lora_cycle*/   # per-cycle LoRA adapters            ← hardlinked
│   └── training_data/                                                 ← hardlinked
└── docs/
    ├── rpg-inquiry-redesign-plan.md   # design brief + change-set
    └── rpg-inquiry-preview.html       # standalone preview (open in any browser)
```

**Hardlink note.** The large binary directories under `finetune/` are hardlinked (`cp -al`) from `~/Desktop/unsloth/cloze-reader/`. Both paths reference the same inodes — no disk doubling. Editing a file in one tree edits both; deleting in one tree leaves the other intact. The `.gitignore` excludes those dirs so git tracks only code.

## Run the live app

```bash
cd app
python -m http.server 8000          # static dev (or: npm run dev)
# OR
python app.py                       # FastAPI on :7860 with /api/ai/chat proxy
```

For local-LLM mode (skip the OpenRouter proxy, talk to the fine-tune directly), open:
```
http://localhost:8000/?local=true
```
This routes `aiService.js` POSTs to `http://localhost:1234/v1/chat/completions` — i.e. the `inference_server.py` under `finetune/`.

## Run the inference server (serves the fine-tuned model)

```bash
cd finetune
source ../../Desktop/unsloth/unsloth_env/bin/activate   # shared venv (CUDA 12.8, Python 3.13)
python inference_server.py                              # binds :1234, OpenAI-shape /v1/chat/completions
```

Server reports its model identity as `"cloze-reader"` regardless of the `model` field in incoming requests — it just serves whatever LoRA/GGUF is configured in `Modelfile` or loaded at startup.

## Train / continue distillation

```bash
cd finetune
./distill_cycle.sh                  # one Gemini-distill cycle (Gemini-3.1-flash-lite teacher)
./run_3_cycles_plus_train.sh        # 3 distill cycles + SFT pass
python evaluate_model.py            # head-to-head eval (Q4 vs bf16 vs Gemma-3-27b)
```

See [`finetune/CLAUDE.md`](finetune/CLAUDE.md) for the full fine-tuning pipeline detail (curriculum stages, leak detector, eval matrix, Hugging Face publishing — `hf.co/milwright/cloze-reader-qwen3.5-0.8b-lora`).

## What's intentionally NOT here

- **TOEFL / Quimbot data-prep pipeline** — separate workload at `~/Quimbot/fine-tuning/`. Different target task (TOEFL augmentation), different teacher routing. Not consolidated.
- **Cloudflare Workers extended draft** — the `cloze-reader/` subdir on `github.com/milwrite/quimbot` is a separate TypeScript/wrangler prototype. Different runtime. Not consolidated.
- **`~/Quimbot/` umbrella tree** — left as-is (still mid-interactive-rebase). Returning to it later is a separate decision.

## Provenance

| Source | Commit / state at consolidation |
|---|---|
| `app/` | clone of `milwrite/cloze-reader@ab8ca61` ("fix redis reconnection…") |
| RPG redesign overlay | working-tree state of `~/Quimbot/src/{chatInterface.js,styles.css,aiService.js}` (this session's edits) |
| `finetune/` | working-tree state of `~/Desktop/unsloth/cloze-reader/` (origin `zmuhls/cloze-reader@b3607c3` + uncommitted distill/eval iterations) |
