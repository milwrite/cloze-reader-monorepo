"""Rewrite the system turn of every example in a training JSONL to match a
named prompt style (default: v2 — the refined prompt from EVALUATION_REPORT_v2.md).

WHY THIS EXISTS
---------------
Continued PEFT teaches the model to respond conditional on whatever system
prompt the training examples carry. If the training data carries the *old*
permissive system prompt and the deployment Modelfile + eval harness use the
*new* strict one, you have a train/inference distribution mismatch — and the
4-cell matrix's `interaction` column will go negative as evidence.

Run this BEFORE step 7 of the pipeline (continued PEFT) to align training
data with the prompt the model will see at inference time.

USAGE
-----
    # Inspect counts only (no writes):
    python rewrite_training_prompts.py training_data/all_merged.jsonl --dry-run

    # Rewrite in place (writes a .v1.bak alongside):
    python rewrite_training_prompts.py training_data/all_merged.jsonl

    # Rewrite to a new file:
    python rewrite_training_prompts.py training_data/all_merged.jsonl \
        --out training_data/all_merged_v2prompt.jsonl

The script auto-detects the task per example by matching the system turn
content against the v1 prompts in eval.datasets.PROMPT_STYLES["v1"], so it
only rewrites examples whose existing system turn is one of the four known
v1 prompts. Anything else is left untouched and surfaced in the summary.

The conversation key is auto-detected: cloze-reader data uses `conversations`
(ShareGPT), TOEFL data uses `messages`. Either is supported.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

# Reuse the canonical prompt definitions so this script and the eval can
# never drift out of sync.
sys.path.insert(0, str(Path(__file__).parent))
from eval.datasets import PROMPT_STYLES  # noqa: E402


CONV_KEYS = ("conversations", "messages")


def _conv_key(record: dict) -> str | None:
    for k in CONV_KEYS:
        if k in record and isinstance(record[k], list):
            return k
    return None


def _classify_v1_system(content: str) -> str | None:
    """Return the task name whose v1 system prompt matches `content`, or None.

    Match is exact (whitespace-stripped) — the v1 prompts in eval/datasets.py
    are short fixed strings and we want zero false positives. If a future v1
    prompt drifts, add it to V1_ALIASES below.
    """
    norm = content.strip()
    for task, v1 in PROMPT_STYLES["v1"].items():
        if norm == v1.strip():
            return task
    # Aliases: prompts that production may have used historically. Keep this
    # small and explicit; an unmatched system turn is reported, not silently
    # rewritten.
    return _V1_ALIASES.get(norm)


# Historical / production prompt strings observed in shipped data. Any string
# here will be rewritten to the corresponding v2 task prompt.
_V1_ALIASES: dict[str, str] = {
    # Fill in as drift is observed; safer to under-match than over-rewrite.
}


def rewrite_record(record: dict, target_style: str) -> tuple[dict, str | None]:
    """Return (new_record, task_or_none). task_or_none is None when the
    example was left unchanged (no recognizable v1 system turn)."""
    key = _conv_key(record)
    if not key:
        return record, None

    turns = record[key]
    if not turns or turns[0].get("role") != "system":
        return record, None

    task = _classify_v1_system(turns[0].get("content", ""))
    if task is None:
        return record, None

    new_system = PROMPT_STYLES[target_style][task]
    new_turns = [{"role": "system", "content": new_system}] + list(turns[1:])
    new_record = dict(record)
    new_record[key] = new_turns
    return new_record, task


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="JSONL file to rewrite")
    ap.add_argument("--style", default="v2", choices=list(PROMPT_STYLES),
                    help="Target prompt style (default: v2)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output path. Default: rewrite in place with a .v1.bak backup.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Report counts only; do not write any files.")
    args = ap.parse_args()

    if not args.input.exists():
        print(f"ERROR: {args.input} not found", file=sys.stderr)
        return 1

    rewritten_by_task: Counter = Counter()
    untouched = 0
    no_system_turn = 0
    unrecognized_system_samples: list[str] = []
    total = 0

    with args.input.open("r") as fh:
        new_lines: list[str] = []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            total += 1
            record = json.loads(line)
            new_record, task = rewrite_record(record, args.style)
            if task is None:
                key = _conv_key(record)
                if not key or not record[key] or record[key][0].get("role") != "system":
                    no_system_turn += 1
                else:
                    untouched += 1
                    if len(unrecognized_system_samples) < 3:
                        unrecognized_system_samples.append(
                            record[key][0].get("content", "")[:120]
                        )
            else:
                rewritten_by_task[task] += 1
            new_lines.append(json.dumps(new_record, ensure_ascii=False))

    summary = {
        "total": total,
        "rewritten_by_task": dict(rewritten_by_task),
        "rewritten_total": sum(rewritten_by_task.values()),
        "untouched_unrecognized_system": untouched,
        "no_system_turn": no_system_turn,
        "target_style": args.style,
    }

    print(json.dumps(summary, indent=2))
    if unrecognized_system_samples:
        print("\nUnrecognized system-turn samples (left untouched):", file=sys.stderr)
        for s in unrecognized_system_samples:
            print(f"  - {s!r}", file=sys.stderr)
        print(
            "\nIf any of these are production prompts that should be rewritten, "
            "add them to _V1_ALIASES in this script and re-run.",
            file=sys.stderr,
        )

    if args.dry_run:
        print("\n[dry-run] no files written.")
        return 0

    if summary["rewritten_total"] == 0:
        print("\nNo rewrites needed; not writing.")
        return 0

    out_path = args.out or args.input
    if out_path == args.input:
        backup = args.input.with_suffix(args.input.suffix + ".v1.bak")
        if not backup.exists():
            shutil.copy2(args.input, backup)
            print(f"\nBackup: {backup}")
        else:
            print(f"\nBackup already exists at {backup}; refusing to overwrite. "
                  f"Move it aside or pass --out.", file=sys.stderr)
            return 2

    out_path.write_text("\n".join(new_lines) + "\n")
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
