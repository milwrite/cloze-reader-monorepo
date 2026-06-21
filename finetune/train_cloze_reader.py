"""
Fine-tune Qwen3.5-0.8B on cloze-reader training data using unsloth.

Usage:
    source unsloth_env/bin/activate
    python train_cloze_reader.py
    python train_cloze_reader.py --data training_data/all_filtered.jsonl --epochs 3
"""

import argparse
import json
from pathlib import Path

from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTTrainer, SFTConfig
from datasets import Dataset


def load_training_data(data_path: str) -> Dataset:
    """Load JSONL training data into a HF Dataset."""
    examples = []
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    print(f"Loaded {len(examples)} training examples")
    return Dataset.from_list(examples)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3.5-0.8B for cloze-reader")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to training data JSONL (default: all_filtered.jsonl, falls back to all_raw.jsonl)")
    parser.add_argument("--combined", action="store_true",
                        help="Use combined cloze+Gutenberg data (training_data/combined_train.jsonl)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B",
                        help="Base model to fine-tune (matches cloze_reader_lora/adapter_config.json:base_model_name_or_path)")
    parser.add_argument("--output", type=str, default="cloze_reader_checkpoints",
                        help="Output directory for checkpoints")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Per-device training batch size")
    parser.add_argument("--grad-accum", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--lora-r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--max-seq-length", type=int, default=2048,
                        help="Maximum sequence length")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Path to an existing LoRA adapter to continue training from "
                             "(e.g. cloze_reader_lora). When set, --model and --lora-r are "
                             "ignored — the adapter's saved config wins.")
    args = parser.parse_args()

    # Resolve data path
    if args.combined:
        data_path = Path("training_data/combined_train.jsonl")
    elif args.data:
        data_path = Path(args.data)
    elif Path("training_data/all_filtered.jsonl").exists():
        data_path = Path("training_data/all_filtered.jsonl")
        print(f"Using filtered data: {data_path}")
    elif Path("training_data/all_raw.jsonl").exists():
        data_path = Path("training_data/all_raw.jsonl")
        print(f"WARNING: Filtered data not found, falling back to raw: {data_path}")
    else:
        data_path = Path("training_data/all_filtered.jsonl")  # will fail below with clear message

    if not data_path.exists():
        print(f"ERROR: Training data not found at {data_path}")
        print("Run generate_training_data.py and filter_training_data.py first.")
        if args.combined:
            print("For --combined, also run prepare_gutenberg.py and combine_datasets.py.")
        return

    # Step 1: Load model — resume mode loads the saved adapter on top of its base.
    if args.resume_from:
        adapter_dir = Path(args.resume_from)
        if not adapter_dir.exists():
            print(f"ERROR: --resume-from path does not exist: {adapter_dir}")
            return
        print(f"\n=== Resuming PEFT from {adapter_dir} ===")
        # Pointing FastLanguageModel at an adapter dir loads base + adapter together.
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(adapter_dir),
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
        )
        # Re-enable training on the existing LoRA adapter; trainable params stay
        # bound to the same A/B matrices, so this is a true continuation.
        FastLanguageModel.for_training(model)
    else:
        print(f"\n=== Loading model: {args.model} ===")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
        )

        print(f"\n=== Applying LoRA (r={args.lora_r}) ===")
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_r,  # 1:1 ratio
            lora_dropout=0.05,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )

    # Step 3: Set chat template
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")

    # Step 4: Load and format dataset
    print(f"\n=== Loading training data from {data_path} ===")
    dataset = load_training_data(str(data_path))

    def format_example(example):
        text = tokenizer.apply_chat_template(
            example["conversations"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    dataset = dataset.map(format_example)

    # Print a sample
    print(f"\n--- Sample formatted example ---")
    print(dataset[0]["text"][:500])
    print("...")

    # Step 5: Configure trainer
    print(f"\n=== Configuring trainer ===")
    use_bf16 = is_bfloat16_supported()
    print(f"  bf16: {use_bf16}, fp16: {not use_bf16}")
    print(f"  batch_size: {args.batch_size}, grad_accum: {args.grad_accum}")
    print(f"  effective_batch: {args.batch_size * args.grad_accum}")
    print(f"  epochs: {args.epochs}, lr: {args.lr}")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_ratio=0.05,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            fp16=not use_bf16,
            bf16=use_bf16,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            max_seq_length=args.max_seq_length,
            output_dir=args.output,
            save_strategy="epoch",
            logging_steps=10,
            dataset_text_field="text",
            seed=42,
        ),
    )

    # Step 6: Train on responses only (mask system/user tokens)
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    # Step 7: Train
    print(f"\n=== Starting training ===")
    stats = trainer.train()

    print(f"\n=== Training complete ===")
    print(f"  Total steps: {stats.global_step}")
    print(f"  Training loss: {stats.training_loss:.4f}")

    # Step 8: Save LoRA adapter
    lora_path = "cloze_reader_lora"
    print(f"\n=== Saving LoRA adapter to {lora_path}/ ===")
    model.save_pretrained(lora_path)
    tokenizer.save_pretrained(lora_path)
    print("Done!")


if __name__ == "__main__":
    main()
