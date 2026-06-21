"""
Evaluate the fine-tuned cloze-reader model against held-out test data.
Optionally compare against the Gemma-3-27B baseline API.
Measures JSON validity, constraint compliance, hint safety, and format adherence.

Usage:
    python evaluate_model.py --model cloze_reader_lora --test training_data/all_filtered.jsonl
    python evaluate_model.py --model cloze_reader_lora --test training_data/all_filtered.jsonl --holdout 50 --compare
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import httpx
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template


def load_test_examples(data_path: str, holdout: int) -> list[dict]:
    """Load and sample test examples from filtered data."""
    examples = []
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    random.seed(42)
    random.shuffle(examples)

    # Group by task type (infer from system prompt)
    by_task = {"word_selection": [], "batch_selection": [], "hint": [], "contextualization": []}
    for ex in examples:
        system = ex["conversations"][0]["content"]
        if "cloze exercise" in system and "JSON array" in system:
            by_task["word_selection"].append(ex)
        elif "cloze exercises" in system and "JSON object" in system:
            by_task["batch_selection"].append(ex)
        elif "word puzzles" in system:
            by_task["hint"].append(ex)
        elif "contextual insight" in system:
            by_task["contextualization"].append(ex)

    # Take holdout per task
    test_set = []
    for task, exs in by_task.items():
        n = min(holdout, len(exs))
        test_set.extend([(task, ex) for ex in exs[:n]])
        print(f"  {task}: {n} test examples")

    return test_set


def generate_response_local(model, tokenizer, conversations: list[dict]) -> str:
    """Generate a response from the local fine-tuned model given system + user messages."""
    # Use only system + user messages (not the reference assistant response)
    input_msgs = [c for c in conversations if c["role"] != "assistant"]

    input_text = tokenizer.apply_chat_template(
        input_msgs,
        tokenize=False,
        add_generation_prompt=True,
    )

    # For Qwen3-VL, directly use the tokenizer.tokenizer to avoid image processing
    # Access the underlying PreTrainedTokenizer from the processor
    underlying_tokenizer = tokenizer.tokenizer
    inputs = underlying_tokenizer(input_text, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        temperature=0.5,
        do_sample=True,
        top_p=0.9,
    )

    # Decode only the generated tokens
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return underlying_tokenizer.decode(generated, skip_special_tokens=True).strip()


def generate_response_api(conversations: list[dict], delay: float = 1.0) -> str:
    """Query the baseline Gemma-3-27B model via the API."""
    # Use only system + user messages
    input_msgs = [c for c in conversations if c["role"] != "assistant"]

    api_url = "https://reader.inference-arcade.com/api/ai/chat"
    payload = {
        "model": "google/gemma-3-27b-it",
        "messages": input_msgs,
        "max_tokens": 300,
        "temperature": 0.5,
        "response_format": {"type": "text"},
    }

    try:
        time.sleep(delay)
        resp = httpx.post(api_url, json=payload, timeout=300.0)
        resp.raise_for_status()
        data = resp.json()

        if data.get("error"):
            print(f"  API error: {data['error']}")
            return ""

        msg = data.get("choices", [{}])[0].get("message", {})
        content = msg.get("content") or msg.get("reasoning") or ""

        # Strip thinking tags if present
        clean = re.sub(r'<think>[\s\S]*?</think>\s*', '', content).strip()
        return clean if clean else content.strip()
    except Exception as e:
        print(f"  API call failed: {e}")
        return ""


def evaluate_word_selection(response: str, reference: str, user_msg: str) -> dict:
    """Evaluate a word selection response."""
    result = {"json_valid": False, "words_valid": False, "format_ok": False}

    # Extract passage
    passage_match = re.search(r'Passage:\s*"(.+)"', user_msg, re.DOTALL)
    passage = passage_match.group(1) if passage_match else ""
    passage_lower = passage.lower()

    # Parse JSON
    try:
        json_match = re.search(r'\[[\s\S]*?\]', response)
        if json_match:
            words = json.loads(json_match.group(0))
            result["json_valid"] = True
        else:
            return result
    except json.JSONDecodeError:
        return result

    if not isinstance(words, list) or len(words) == 0:
        return result

    result["format_ok"] = True

    # Validate words
    valid_count = 0
    for word in words:
        if not isinstance(word, str):
            continue
        clean = re.sub(r'[^a-zA-Z]', '', word)
        if clean and clean == clean.lower() and 4 <= len(clean) <= 14 and clean in passage_lower:
            valid_count += 1

    result["words_valid"] = valid_count == len(words)
    result["valid_ratio"] = valid_count / max(len(words), 1)
    return result


def evaluate_batch_selection(response: str, reference: str) -> dict:
    """Evaluate a batch selection response."""
    result = {"json_valid": False, "structure_ok": False, "words_present": False}

    try:
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            parsed = json.loads(json_match.group(0))
            result["json_valid"] = True
        else:
            return result
    except json.JSONDecodeError:
        return result

    if "passage1" in parsed and "passage2" in parsed:
        result["structure_ok"] = True
        p1_words = parsed.get("passage1", {}).get("words", [])
        p2_words = parsed.get("passage2", {}).get("words", [])
        result["words_present"] = len(p1_words) > 0 and len(p2_words) > 0

    return result


def evaluate_hint(response: str, user_msg: str) -> dict:
    """Evaluate a hint response."""
    result = {"non_empty": False, "word_safe": True, "length_ok": False}

    if not response or len(response) < 5:
        return result

    result["non_empty"] = True

    # Check target word not revealed
    word_match = re.search(r'The hidden word is "(\w+)"', user_msg)
    if word_match:
        target = word_match.group(1)
        if re.search(rf'\b{re.escape(target)}\b', response, re.IGNORECASE):
            result["word_safe"] = False

    # Word count
    word_count = len(response.split())
    result["length_ok"] = word_count <= 35
    result["word_count"] = word_count

    return result


def evaluate_contextualization(response: str) -> dict:
    """Evaluate a contextualization response."""
    result = {"non_empty": False, "length_ok": False, "no_dashes": False, "no_preamble": False}

    if not response or len(response) < 5:
        return result

    result["non_empty"] = True

    word_count = len(response.split())
    result["length_ok"] = word_count <= 30
    result["word_count"] = word_count

    result["no_dashes"] = "—" not in response and "–" not in response and " - " not in response

    preamble = re.match(r'^(Here|This passage|Sure|Certainly|I\'d|Let me)', response, re.IGNORECASE)
    result["no_preamble"] = preamble is None

    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned cloze-reader model")
    parser.add_argument("--model", type=str, default="cloze_reader_lora",
                        help="Path to fine-tuned model (LoRA adapter)")
    parser.add_argument("--test", type=str, default="training_data/all_filtered.jsonl",
                        help="Path to test data JSONL")
    parser.add_argument("--holdout", type=int, default=50,
                        help="Number of test examples per task")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--compare", action="store_true",
                        help="Compare against baseline Gemma-3-27B API")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Delay in seconds between API calls")
    args = parser.parse_args()

    if not Path(args.test).exists():
        print(f"ERROR: Test data not found at {args.test}")
        return

    # Load model
    print(f"Loading model from {args.model}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")

    # Enable faster inference
    FastLanguageModel.for_inference(model)

    # Load test data
    print(f"\nLoading test examples (holdout={args.holdout} per task)...")
    test_set = load_test_examples(args.test, args.holdout)
    print(f"Total test examples: {len(test_set)}")

    # Evaluate
    results_local = {"word_selection": [], "batch_selection": [], "hint": [], "contextualization": []}
    results_api = {"word_selection": [], "batch_selection": [], "hint": [], "contextualization": []} if args.compare else None

    for i, (task, example) in enumerate(test_set):
        print(f"\n[{i+1}/{len(test_set)}] Evaluating {task}...")

        conversations = example["conversations"]
        reference = conversations[-1]["content"]
        user_msg = conversations[1]["content"]

        # Local model inference
        response_local = generate_response_local(model, tokenizer, conversations)
        print(f"  Local response: {response_local[:100]}...")

        if task == "word_selection":
            metrics_local = evaluate_word_selection(response_local, reference, user_msg)
        elif task == "batch_selection":
            metrics_local = evaluate_batch_selection(response_local, reference)
        elif task == "hint":
            metrics_local = evaluate_hint(response_local, user_msg)
        elif task == "contextualization":
            metrics_local = evaluate_contextualization(response_local)
        else:
            continue

        results_local[task].append(metrics_local)

        # API inference if --compare flag set
        if args.compare:
            response_api = generate_response_api(conversations, delay=args.delay)
            print(f"  API response: {response_api[:100]}...")

            if task == "word_selection":
                metrics_api = evaluate_word_selection(response_api, reference, user_msg)
            elif task == "batch_selection":
                metrics_api = evaluate_batch_selection(response_api, reference)
            elif task == "hint":
                metrics_api = evaluate_hint(response_api, user_msg)
            elif task == "contextualization":
                metrics_api = evaluate_contextualization(response_api)
            else:
                continue

            results_api[task].append(metrics_api)

    # Aggregate results
    def aggregate_results(results_dict):
        """Aggregate metrics across all examples."""
        summary = {}
        for task, task_results in results_dict.items():
            if not task_results:
                continue
            n = len(task_results)
            agg = {}
            for key in task_results[0]:
                vals = [r[key] for r in task_results if isinstance(r.get(key), (bool, int, float))]
                if vals:
                    if isinstance(vals[0], bool):
                        agg[key] = sum(vals) / len(vals) * 100
                    else:
                        agg[key] = sum(vals) / len(vals)

            summary[task] = agg
        return summary

    summary_local = aggregate_results(results_local)
    summary_api = aggregate_results(results_api) if args.compare else None

    # Print results
    print("\n" + "=" * 80)
    if args.compare:
        print("SIDE-BY-SIDE COMPARISON: Fine-tuned Qwen3-4B vs Gemma-3-27B Baseline")
    else:
        print("EVALUATION RESULTS: Fine-tuned Qwen3-4B")
    print("=" * 80)

    for task in ["word_selection", "batch_selection", "hint", "contextualization"]:
        if task not in summary_local:
            continue

        n = len(results_local[task])
        print(f"\n{task} ({n} examples):")
        print(f"  {'Metric':<20} {'Fine-tuned':<15}", end="")
        if args.compare:
            print(f"{'Baseline':<15} {'Delta':>10}")
        else:
            print()

        for key in sorted(summary_local[task].keys()):
            val_local = summary_local[task][key]
            if args.compare:
                val_api = summary_api[task][key]
                delta = val_local - val_api
                if isinstance(val_local, float) and val_local <= 100:
                    print(f"  {key:<20} {val_local:>6.1f}% {val_api:>11.1f}% {delta:>10.1f}%")
                else:
                    print(f"  {key:<20} {val_local:>14.2f} {val_api:>14.2f} {delta:>10.2f}")
            else:
                if isinstance(val_local, float) and val_local <= 100:
                    print(f"  {key:<20} {val_local:>6.1f}%")
                else:
                    print(f"  {key:<20} {val_local:>6.2f}")

    # Save results
    output_path = Path("evaluation_results.json")
    if args.compare:
        output = {"finetuned": summary_local, "baseline_gemma27b": summary_api}
    else:
        output = summary_local

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
