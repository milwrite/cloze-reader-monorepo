"""
Quality filter for cloze-reader training data.
Validates and filters raw examples from generate_training_data.py.

Usage:
    python filter_training_data.py
    python filter_training_data.py --input training_data/all_raw.jsonl --output training_data/all_filtered.jsonl
"""

import argparse
import json
import re
from pathlib import Path


def validate_word_selection(example: dict) -> tuple[bool, str]:
    """Validate a word selection example."""
    conv = example["conversations"]
    response = conv[-1]["content"]
    user_msg = conv[1]["content"]

    # Extract passage from user message
    passage_match = re.search(r'Passage:\s*"(.+)"', user_msg, re.DOTALL)
    if not passage_match:
        return False, "Could not extract passage from user message"
    passage = passage_match.group(1)

    # Parse JSON array from response
    try:
        json_match = re.search(r'\[[\s\S]*?\]', response)
        if not json_match:
            return False, "No JSON array in response"
        words = json.loads(json_match.group(0))
    except json.JSONDecodeError:
        return False, f"Invalid JSON: {response[:100]}"

    if not isinstance(words, list) or len(words) == 0:
        return False, "Empty or non-list response"

    # Validate each word
    passage_lower = passage.lower()
    level = example.get("level", 1)
    max_len = 14 if level >= 5 else 12

    for word in words:
        if not isinstance(word, str):
            return False, f"Non-string word: {word}"
        clean = re.sub(r'[^a-zA-Z]', '', word)
        if not clean:
            return False, f"Empty word after cleaning: {word}"
        if clean != clean.lower():
            return False, f"Word not lowercase: {word}"
        if len(clean) < 4 or len(clean) > max_len:
            return False, f"Word length {len(clean)} out of range 4-{max_len}: {word}"
        if clean.lower() not in passage_lower:
            return False, f"Word not in passage: {word}"

    # Clean response to be just the JSON array
    example["conversations"][-1]["content"] = json.dumps(words)
    return True, "OK"


def validate_batch_selection(example: dict) -> tuple[bool, str]:
    """Validate a batch word selection example."""
    conv = example["conversations"]
    response = conv[-1]["content"]

    # Parse JSON object from response
    try:
        # Try to extract JSON from markdown code blocks
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', response)
        json_str = json_match.group(1) if json_match else response

        # Fix common issues
        json_str = json_str.strip()
        json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)  # trailing commas

        parsed = json.loads(json_str)
    except json.JSONDecodeError:
        # Try to find JSON object
        try:
            obj_match = re.search(r'\{[\s\S]*\}', response)
            if not obj_match:
                return False, "No JSON object in response"
            parsed = json.loads(obj_match.group(0))
        except json.JSONDecodeError:
            return False, f"Invalid JSON: {response[:100]}"

    if "passage1" not in parsed or "passage2" not in parsed:
        return False, "Missing passage1 or passage2 keys"

    for key in ("passage1", "passage2"):
        p = parsed[key]
        if "words" not in p:
            return False, f"Missing 'words' in {key}"
        if not isinstance(p["words"], list) or len(p["words"]) == 0:
            return False, f"Empty words in {key}"
        for word in p["words"]:
            if not isinstance(word, str):
                return False, f"Non-string word in {key}: {word}"
            clean = re.sub(r'[^a-zA-Z]', '', word)
            if not clean or clean != clean.lower():
                return False, f"Invalid word in {key}: {word}"

    # Clean response
    example["conversations"][-1]["content"] = json.dumps(parsed)
    return True, "OK"


def validate_hint(example: dict) -> tuple[bool, str]:
    """Validate a contextual hint example."""
    conv = example["conversations"]
    response = conv[-1]["content"]
    metadata = example.get("metadata", {})
    target_word = metadata.get("target_word", "")

    if not response or len(response) < 10:
        return False, "Response too short"

    if len(response) > 300:
        return False, "Response too long (>300 chars)"

    # Check that target word is not revealed
    if target_word:
        # Check exact match (case insensitive)
        if re.search(rf'\b{re.escape(target_word)}\b', response, re.IGNORECASE):
            return False, f"Hint reveals target word '{target_word}'"

    # Check word count (should be under ~30 words)
    word_count = len(response.split())
    if word_count > 40:
        return False, f"Hint too verbose ({word_count} words)"

    return True, "OK"


def validate_contextualization(example: dict) -> tuple[bool, str]:
    """Validate a literary contextualization example."""
    conv = example["conversations"]
    response = conv[-1]["content"]

    if not response or len(response) < 10:
        return False, "Response too short"

    # Word count check (max 25 words)
    word_count = len(response.split())
    if word_count > 35:  # slight tolerance
        return False, f"Too many words ({word_count}, max ~25)"

    # No dashes check
    if "—" in response or " - " in response or "–" in response:
        return False, "Contains dashes/em-dashes"

    # No preamble check
    preamble_patterns = [
        r'^(Here|This passage|The passage|Sure|Certainly|Of course)',
        r'^(I\'d|Let me|Allow me)',
    ]
    for pattern in preamble_patterns:
        if re.match(pattern, response, re.IGNORECASE):
            return False, f"Contains preamble: {response[:50]}"

    return True, "OK"


VALIDATORS = {
    "word_selection": validate_word_selection,
    "batch_selection": validate_batch_selection,
    "hint": validate_hint,
    "contextualization": validate_contextualization,
}


def filter_file(input_path: Path, output_path: Path) -> dict:
    """Filter a JSONL file, returning stats."""
    stats = {"total": 0, "passed": 0, "failed": 0, "by_task": {}, "errors": []}

    filtered = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["total"] += 1

            try:
                example = json.loads(line)
            except json.JSONDecodeError:
                stats["failed"] += 1
                stats["errors"].append(f"Line {stats['total']}: invalid JSON")
                continue

            task = example.get("task", "unknown")
            if task not in stats["by_task"]:
                stats["by_task"][task] = {"total": 0, "passed": 0, "failed": 0}
            stats["by_task"][task]["total"] += 1

            validator = VALIDATORS.get(task)
            if not validator:
                stats["failed"] += 1
                stats["errors"].append(f"Line {stats['total']}: unknown task '{task}'")
                continue

            valid, reason = validator(example)
            if valid:
                # Strip metadata fields not needed for training
                training_example = {"conversations": example["conversations"]}
                filtered.append(training_example)
                stats["passed"] += 1
                stats["by_task"][task]["passed"] += 1
            else:
                stats["failed"] += 1
                stats["by_task"][task]["failed"] += 1
                if len(stats["errors"]) < 50:  # cap error log
                    stats["errors"].append(f"[{task}] {reason}")

    # Save filtered data
    with open(output_path, "w") as f:
        for ex in filtered:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Filter and validate cloze-reader training data")
    parser.add_argument("--input", type=str, default="training_data/all_raw.jsonl",
                        help="Input JSONL file")
    parser.add_argument("--output", type=str, default="training_data/all_filtered.jsonl",
                        help="Output filtered JSONL file")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        print("Run generate_training_data.py first.")
        return

    print(f"Filtering {input_path} -> {output_path}")
    stats = filter_file(input_path, output_path)

    print(f"\n=== Filter Results ===")
    print(f"Total:  {stats['total']}")
    print(f"Passed: {stats['passed']} ({stats['passed']/max(stats['total'],1)*100:.1f}%)")
    print(f"Failed: {stats['failed']}")

    for task, ts in stats["by_task"].items():
        rate = ts["passed"] / max(ts["total"], 1) * 100
        print(f"  {task}: {ts['passed']}/{ts['total']} ({rate:.0f}%)")

    if stats["errors"]:
        print(f"\nSample errors (first {min(len(stats['errors']), 10)}):")
        for err in stats["errors"][:10]:
            print(f"  - {err}")

    # Save stats
    stats_path = output_path.parent / "filter_stats.json"
    stats_for_save = {k: v for k, v in stats.items() if k != "errors"}
    stats_for_save["error_count"] = len(stats["errors"])
    with open(stats_path, "w") as f:
        json.dump(stats_for_save, f, indent=2)
    print(f"\nStats saved to {stats_path}")


if __name__ == "__main__":
    main()
