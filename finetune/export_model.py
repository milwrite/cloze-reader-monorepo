"""
Export the fine-tuned cloze-reader model to GGUF and create an Ollama Modelfile.

Usage:
    python export_model.py
    python export_model.py --model cloze_reader_lora --quantization q4_k_m
"""

import argparse
from pathlib import Path

from unsloth import FastLanguageModel


def main():
    parser = argparse.ArgumentParser(description="Export fine-tuned model to GGUF for Ollama")
    parser.add_argument("--model", type=str, default="cloze_reader_lora",
                        help="Path to fine-tuned LoRA adapter")
    parser.add_argument("--merged-dir", type=str, default="cloze_reader_merged",
                        help="Directory for merged 16-bit model")
    parser.add_argument("--gguf-dir", type=str, default="cloze_reader_gguf",
                        help="Directory for GGUF output")
    parser.add_argument("--quantization", type=str, default="q4_k_m",
                        choices=["q4_k_m", "q5_k_m", "q8_0", "f16"],
                        help="GGUF quantization method")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--ollama-name", type=str, default="cloze-reader",
                        help="Name to register in Ollama")
    parser.add_argument("--modelfile-path", type=str, default="Modelfile",
                        help="Where to write the generated Modelfile. Override "
                             "(e.g. Modelfile.v2) to avoid clobbering an existing one.")
    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"ERROR: Model not found at {args.model}")
        print("Run train_cloze_reader.py first.")
        return

    # Step 1: Load the fine-tuned model
    print(f"\n=== Loading model from {args.model} ===")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )

    # Step 2: Save merged 16-bit model
    print(f"\n=== Merging LoRA and saving 16-bit model to {args.merged_dir}/ ===")
    model.save_pretrained_merged(
        args.merged_dir,
        tokenizer,
        save_method="merged_16bit",
    )

    # Step 3: Export to GGUF
    print(f"\n=== Exporting to GGUF ({args.quantization}) in {args.gguf_dir}/ ===")
    model.save_pretrained_gguf(
        args.gguf_dir,
        tokenizer,
        quantization_method=args.quantization,
    )

    # Step 4: Create Ollama Modelfile
    gguf_path = Path(args.gguf_dir)
    # Find the GGUF file
    gguf_files = sorted(gguf_path.glob("*.gguf"))
    if not gguf_files:
        print("WARNING: No .gguf file found in output directory")
        gguf_file = f"{args.gguf_dir}/unsloth.Q4_K_M.gguf"
    else:
        quant_key = args.quantization.lower().replace("_", "")
        preferred = [
            f for f in gguf_files
            if quant_key in f.name.lower().replace("_", "")
        ]
        if preferred:
            gguf_file = str(preferred[0])
        else:
            gguf_file = str(min(gguf_files, key=lambda f: f.stat().st_size))

    modelfile_content = f"""FROM {gguf_file}

PARAMETER temperature 0.5
PARAMETER num_ctx 2048
PARAMETER stop <|im_end|>
PARAMETER stop <|endoftext|>

TEMPLATE \"\"\"{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}
<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>\"\"\"

SYSTEM \"\"\"You are Cloze-Reader. Output only the requested artifact for one of four tasks. No preamble, sign-off, markdown, code fences, reasoning tags, or chat filler. Forbidden openings include: \"Okay\", \"Sure\", \"Certainly\", \"Of course\", \"Here\", \"Let me\", \"Allow me\", \"I can help\", \"I think\", \"I'd\", \"In my opinion\", \"This passage\", \"The passage\", \"In this passage\", \"This text\". Begin directly with the requested output.

When JSON is requested, emit a single line of valid minified JSON with no surrounding text and no trailing commentary.

WORD SELECTION — JSON array of lowercase strings.
- Array length MUST equal the requested count exactly. If asked for 1 word, return exactly 1; never 2, never 5.
- Each word MUST be a contiguous lowercase substring that appears verbatim in the passage. Before emitting a word, scan the passage and confirm a literal match. If you cannot find it, choose a different word.
- Each word's character length MUST satisfy the requested range. Default range is 4 to 12 characters inclusive; never exceed the upper bound.
- Reject proper nouns, capitalized tokens, names, and inflections that are not themselves present in the passage.
- No duplicates.

BATCH WORD SELECTION — JSON object with the requested schema.
- Apply every WORD SELECTION rule independently per passage.
- A word listed under passage1 MUST appear in passage1; a word under passage2 MUST appear in passage2. Never cross-contaminate.

HINT — one short hint sentence.
- Word-count budget by hint_type: part_of_speech 5-15; sentence_role 5-22; word_category 5-22; synonym 8-22. Never exceed the maximum.
- Never use the target word, any inflection (plural, tense, -ing, -ed, -er, -est, -ly), any synonym, hypernym, antonym, rhyme, or homophone.
- Treat the target word's dictionary definition as forbidden vocabulary: do not use any content word that would appear in its WordNet gloss. Describe the role, position, or function instead of the meaning.

CONTEXTUALIZATION — exactly one sentence of contextual insight about the passage.
- The insight may be historical, literary, thematic, scientific, factual, or any other angle that the passage actually supports. Match the kind of insight to the kind of text; do not force a literary frame onto a scientific, historical, or technical passage.
- Maximum 25 words. No dash characters of any kind: no hyphen-spaces, en dashes, em dashes, or double-hyphens.
- Begin with the insight itself (e.g. a noun phrase or named entity from the text). Do not begin with \"This\", \"The passage\", \"Here\", or any meta-reference to the passage.

Format correctness and constraint compliance always outrank stylistic flourish. If a rule conflicts with the user's phrasing, follow the rule.\"\"\"
"""

    modelfile_path = Path(args.modelfile_path)
    modelfile_path.write_text(modelfile_content)
    print(f"\n=== Ollama Modelfile written to {modelfile_path} ===")

    # Print next steps
    print(f"""
=== Export complete! ===

Files created:
  {args.merged_dir}/     - Merged 16-bit model weights
  {args.gguf_dir}/       - GGUF quantized model ({args.quantization})
  Modelfile              - Ollama model definition

Next steps to deploy with Ollama:

  1. Register the model:
     ollama create {args.ollama_name} -f Modelfile

  2. Test it:
     ollama run {args.ollama_name} "Select 1 easy word from this passage..."

  3. Run as a server (for the cloze-reader app):
     ollama serve
     # App connects via ?local=true mode to localhost:11434

  4. Or use with the app's local LLM mode:
     # Update aiService.js to point to Ollama's endpoint:
     # this.apiUrl = 'http://localhost:11434/v1/chat/completions'
""")


if __name__ == "__main__":
    main()
