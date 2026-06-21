# Cloze Reader · Open Work

## 1. Decide on hosting for the fine-tuned model

The HF model card lives at **[milwright/cloze-reader-qwen3.5-0.8b-lora](https://hf.co/milwright/cloze-reader-qwen3.5-0.8b-lora)**, but it's adapter-only (~25 MB). The cloze-reader app is a Cloudflare Workers deploy (`zmuhls/cloze-reader` → Kale Deploy → `cloze-reader.cuny.qzz.io`); Workers can't run a 0.8B LLM in-process. So the model has to live somewhere else and be called over HTTP.

Pick one of:

- [ ] **(A) Free CPU HF Space + GGUF** — publish a GGUF-only repo (`milwright/cloze-reader-qwen3.5-0.8b-gguf`), run a free CPU Space with `llama-cpp-python` exposing a chat endpoint. Cloudflare Worker calls the Space when not in `?local=true` mode. Latency ~5–10 s for short outputs; OK for word selection + contextualization, marginal for hints.
- [ ] **(B) HF Inference Endpoint (dedicated)** — publish a *merged* model repo (`milwright/cloze-reader-qwen3.5-0.8b`), spin up an Endpoint on a small GPU. ~$15/mo idle, predictable latency. Best for production-grade.
- [ ] **(C) HF Inference Providers (serverless)** — orange "Deploy" button on the model card. Need to verify whether Qwen3.5-0.8B with PEFT adapter is on a supported provider; serverless cold-start may be too slow.
- [ ] **(D) Self-host inference** — keep Ollama running on a server you control, point the app at it.

## 2. Publish a deployable artifact (depends on choice above)

- [ ] If (A): create `milwright/cloze-reader-qwen3.5-0.8b-gguf` and upload `cloze_reader_gguf/cloze_reader_q4_k_m.gguf` (529 MB) and `cloze_reader_bf16.gguf` (1.5 GB)
- [ ] If (B) or (C): create `milwright/cloze-reader-qwen3.5-0.8b` (merged bf16) — `cloze_reader_merged/` is ready, just `huggingface-cli upload`
- [ ] Cross-link the new repo from the existing adapter card

## 3. Update the existing model card to fit `zmuhls/cloze-reader`

Edit `cloze_reader_lora/README.md` and re-push:
- [ ] Header link: `reader.inference-arcade.com` → `https://cloze-reader.cuny.qzz.io`
- [ ] Source link: `github.com/milwrite/cloze-reader` → `github.com/zmuhls/cloze-reader`
- [ ] Verify `aiService.js` / `conversationManager.js` paths in the prompt-template citation are still correct in the new repo
- [ ] Add a "Try it" snippet showing how to call the model from the Workers app's `/api/ai/chat` proxy or directly from a HF Space

## 4. Infrastructure cleanup

- [ ] **CLAUDE.md is stale**: still says "Fine-tune Qwen3-4B"; everything actually shipped is Qwen3.5-0.8B. Fix CLAUDE.md and the `--model` default in `train_cloze_reader.py` together.
- [ ] **Three usernames in play, easy to mix up**: HF `milwright`, GitHub `milwrite` (cloze-reader app) and `zmuhls` (newer repo), Linux `milwrite`. Document the canonical mapping somewhere durable.
- [ ] If `manu/project_gutenberg` is the dataset on the card: confirm training pipeline pulled from this dataset (the multilingual 70 K-book HF set), not direct from gutenberg.org as `CLAUDE.md` initially suggested.

## 5. Local play (current session)

- [x] Retarget `public/src/aiService.js` local mode at Ollama (`localhost:11434`) with `cloze-reader:latest` instead of LM Studio + `gemma-3-12b`
- [x] Verify Ollama OpenAI endpoint responds and emits CORS for `localhost:8787`
- [x] `wrangler dev` running at `http://localhost:8787` — visit `http://localhost:8787/?local=true` to play with the fine-tuned model
- [x] Strip `<think>...</think>` artifacts in `_cleanupAIResponse()` (Qwen3.5 emits empty thinking tags that were leaking into hint UI)
- [x] Replace `milwrite/cloze-reader` GitHub icon URL with local `./icon.png` in `public/index.html` and `public/src/welcomeOverlay.js` (icon doesn't exist at zmuhls/cloze-reader yet — a local-relative path avoids both orgs)
- [ ] If happy with local feel, consider promoting the `aiService.js` change to a query-param switch (`?local=ollama` vs `?local=lmstudio`) before committing

## 6. Hint quality issues observed in live play

- [ ] **Synonym hint leaks near-direct answers** — observed: hidden word likely "prairie" or similar, model returned "You could use 'plains' – it describes a broad, rolling landscape." The literal-word safety rule in `conversationManager.js:108` only forbids exact matches, not inflected/morphological variants or near-synonyms. Two possible mitigations:
  - tighten the safety rule to forbid the target word's stem/lemma and any single-edit variants
  - rethink the "synonym" hint type itself — by definition it asks for a near-replacement, which is structurally close to revealing the answer. Consider replacing with "antonym" or "category" to keep the hint Socratic.
- [ ] **Emoji leakage** in hints (😉 observed). Add emoji stripping to `_cleanupAIResponse()`, OR retighten the system prompt and re-evaluate. Eval reported 98% word-safety; this is in the 2% failure mode but worth quantifying on a fresh held-out set.
- [ ] Run a fresh post-deploy eval of `cloze-reader:latest` (Ollama Q4_K_M) vs the unquantized merged model to verify Q4 didn't degrade hint safety.
