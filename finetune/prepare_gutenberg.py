"""
Prepare Gutenberg continued-pretraining data for fine-tuning.
Pulls from sedthh/gutenberg_english (HuggingFace) via streaming.

Usage:
    python prepare_gutenberg.py
    python prepare_gutenberg.py --count 5000 --output training_data/gutenberg_train.jsonl
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

# Legal/government document header patterns (checked against first 200 chars, uppercased)
LEGAL_HEADERS = [
    "WHEREAS",
    "BE IT RESOLVED",
    "IN WITNESS WHEREOF",
    "UNITED STATES CODE",
    "PUBLIC LAW",
    "CONGRESS OF THE UNITED",
    "GOVERNMENT OF",
    "DEPARTMENT OF",
    "SECTION 1.",
    "ARTICLE I.",
    "ARTICLE 1.",
    "AMENDMENT ",
    "EXHIBIT A",
    "EXHIBIT B",
    "ORDINANCE NO",
    "RESOLUTION NO",
]


def is_legal_doc(text: str) -> bool:
    """Check if text appears to be a legal/government document."""
    first_200 = text[:200].upper()
    return any(h in first_200 for h in LEGAL_HEADERS)


def has_too_much_noise(text: str) -> bool:
    """Check if text has >30% non-alphabetic non-space characters (OCR noise)."""
    if not text:
        return True
    non_alpha_non_space = sum(1 for c in text if not c.isalpha() and c not in ' \t\n\r')
    return non_alpha_non_space / len(text) > 0.30


def get_first_sentence(text: str) -> str | None:
    """Extract the first complete sentence, truncated to 25 words, dashes removed."""
    # Find first sentence: starts with capital, ends with . ! ?
    match = re.search(r'([A-Z][^.!?]{10,}[.!?])', text)
    if not match:
        match = re.search(r'([^.!?]{15,}[.!?])', text)
    if not match:
        return None

    sentence = match.group(1).strip()

    # Remove dashes (no-dash rule from task 4)
    sentence = sentence.replace('\u2014', ' ').replace('\u2013', ' ').replace(' - ', ' ')
    sentence = re.sub(r'\s+', ' ', sentence).strip()

    # Truncate to 25 words
    words = sentence.split()
    if len(words) > 25:
        sentence = ' '.join(words[:24]) + '.'

    if len(sentence) < 15:
        return None

    return sentence


def split_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs of at least 200 chars."""
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text)]
    return [p for p in paragraphs if len(p) >= 200]


def make_example(text: str, fmt: int) -> dict | None:
    """
    Generate one training example from text.
    fmt 1 = passage summary
    fmt 2 = literary contextualization (matches task 4)
    fmt 3 = text continuation
    """
    paragraphs = split_paragraphs(text)
    if not paragraphs:
        return None

    if fmt == 3:
        # Text continuation — needs at least 2 paragraphs
        if len(paragraphs) < 2:
            return None
        idx = random.randint(0, len(paragraphs) - 2)
        context = paragraphs[idx][:500].strip()
        continuation = paragraphs[idx + 1][:400].strip()
        if len(context) < 200 or len(continuation) < 80:
            return None
        return {
            "conversations": [
                {"role": "system", "content": "You are a reading assistant."},
                {"role": "user", "content": f"Continue this passage naturally:\n\n{context}"},
                {"role": "assistant", "content": continuation},
            ]
        }

    # Formats 1 and 2 use a single paragraph as the passage
    para = random.choice(paragraphs)
    passage = para[:600].strip()

    first_sentence = get_first_sentence(passage)
    if not first_sentence:
        return None

    if fmt == 1:
        return {
            "conversations": [
                {"role": "system", "content": "You are a literary reading assistant."},
                {"role": "user", "content": f"Summarize this passage in one sentence (max 25 words):\n\n{passage}"},
                {"role": "assistant", "content": first_sentence},
            ]
        }
    else:  # fmt == 2
        return {
            "conversations": [
                {"role": "system", "content": "You are a literary reading assistant."},
                {"role": "user", "content": f"In one sentence (max 25 words, no dashes), provide a literary insight about this passage:\n\n{passage}"},
                {"role": "assistant", "content": first_sentence},
            ]
        }


def main():
    parser = argparse.ArgumentParser(description="Prepare Gutenberg pretraining data")
    parser.add_argument("--count", type=int, default=5000,
                        help="Number of examples to generate")
    parser.add_argument("--output", type=str, default="training_data/gutenberg_train.jsonl",
                        help="Output JSONL file")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading sedthh/gutenberg_english (streaming)...")
    from datasets import load_dataset
    dataset = load_dataset(
        "sedthh/gutenberg_english",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    count = 0
    skipped = 0
    fmt_counts = {1: 0, 2: 0, 3: 0}

    with open(output_path, "w") as f:
        for record in dataset:
            if count >= args.count:
                break

            text = record.get("TEXT", "") or ""

            # Filter: too short
            if len(text) < 200:
                skipped += 1
                continue

            # Filter: too much OCR noise (>30% non-alpha non-space)
            if has_too_much_noise(text):
                skipped += 1
                continue

            # Filter: legal/government documents
            if is_legal_doc(text):
                skipped += 1
                continue

            # Rotate through formats 1, 2, 3
            fmt = (count % 3) + 1

            example = make_example(text, fmt)
            if example is None:
                # Try other formats before giving up
                for alt_fmt in [1, 2, 3]:
                    if alt_fmt != fmt:
                        example = make_example(text, alt_fmt)
                        if example is not None:
                            fmt = alt_fmt
                            break

            if example is None:
                skipped += 1
                continue

            f.write(json.dumps(example, ensure_ascii=False) + "\n")
            count += 1
            fmt_counts[fmt] += 1

            if count % 500 == 0:
                print(f"  Progress: {count}/{args.count} examples ({skipped} skipped so far)")
                sys.stdout.flush()

    print(f"\n=== Gutenberg Preparation Complete ===")
    print(f"Generated: {count} examples")
    print(f"Skipped:   {skipped} records")
    print(f"Format breakdown:")
    print(f"  Format 1 (passage summary):      {fmt_counts[1]}")
    print(f"  Format 2 (contextualization):    {fmt_counts[2]}")
    print(f"  Format 3 (text continuation):    {fmt_counts[3]}")
    print(f"Saved to:  {output_path}")


if __name__ == "__main__":
    main()
