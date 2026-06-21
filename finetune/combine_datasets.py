"""
Combine cloze-reader and Gutenberg training data into one shuffled dataset.

Usage:
    python combine_datasets.py
    python combine_datasets.py --cloze training_data/all_filtered.jsonl
"""

import argparse
import json
import random
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def main():
    parser = argparse.ArgumentParser(description="Combine cloze + Gutenberg training data")
    parser.add_argument("--cloze", type=str, default=None,
                        help="Path to cloze data (auto-detects filtered > raw if omitted)")
    parser.add_argument("--gutenberg", type=str, default="training_data/gutenberg_train.jsonl",
                        help="Path to Gutenberg training data")
    parser.add_argument("--output", type=str, default="training_data/combined_train.jsonl",
                        help="Output combined JSONL file")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for shuffling")
    args = parser.parse_args()

    # Auto-detect cloze data: prefer filtered, fall back to raw
    if args.cloze:
        cloze_path = Path(args.cloze)
    elif Path("training_data/all_filtered.jsonl").exists():
        cloze_path = Path("training_data/all_filtered.jsonl")
        print(f"Using filtered cloze data: {cloze_path}")
    elif Path("training_data/all_raw.jsonl").exists():
        cloze_path = Path("training_data/all_raw.jsonl")
        print(f"WARNING: Filtered data not found, falling back to raw: {cloze_path}")
    else:
        print("ERROR: No cloze training data found.")
        print("Run generate_training_data.py and filter_training_data.py first.")
        return

    gutenberg_path = Path(args.gutenberg)
    output_path = Path(args.output)

    if not cloze_path.exists():
        print(f"ERROR: Cloze data not found at {cloze_path}")
        return

    if not gutenberg_path.exists():
        print(f"ERROR: Gutenberg data not found at {gutenberg_path}")
        print("Run prepare_gutenberg.py first.")
        return

    print(f"Loading cloze data from {cloze_path}...")
    cloze_examples = load_jsonl(cloze_path)

    print(f"Loading Gutenberg data from {gutenberg_path}...")
    gutenberg_examples = load_jsonl(gutenberg_path)

    # Report cloze counts by task (filtered data may not have task field)
    cloze_by_task: dict[str, int] = {}
    for ex in cloze_examples:
        task = ex.get("task", "cloze_filtered")
        cloze_by_task[task] = cloze_by_task.get(task, 0) + 1

    print(f"\nCloze examples: {len(cloze_examples)}")
    for task, n in sorted(cloze_by_task.items()):
        print(f"  {task}: {n}")

    # Count gutenberg by format (detect from user message)
    gut_by_fmt: dict[str, int] = {}
    for ex in gutenberg_examples:
        convs = ex.get("conversations", [])
        user_msg = next((c["content"] for c in convs if c.get("role") == "user"), "")
        if "Summarize" in user_msg:
            fmt = "summary"
        elif "literary insight" in user_msg:
            fmt = "contextualization"
        elif "Continue" in user_msg:
            fmt = "continuation"
        else:
            fmt = "other"
        gut_by_fmt[fmt] = gut_by_fmt.get(fmt, 0) + 1

    print(f"\nGutenberg examples: {len(gutenberg_examples)}")
    for fmt, n in sorted(gut_by_fmt.items()):
        print(f"  {fmt}: {n}")

    # Combine and shuffle
    combined = cloze_examples + gutenberg_examples
    random.seed(args.seed)
    random.shuffle(combined)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for ex in combined:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"\n=== Combined Dataset ===")
    print(f"Cloze:     {len(cloze_examples):>6} examples")
    print(f"Gutenberg: {len(gutenberg_examples):>6} examples")
    print(f"Total:     {len(combined):>6} examples")
    print(f"Saved to:  {output_path}")


if __name__ == "__main__":
    main()
