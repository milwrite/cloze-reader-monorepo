"""Held-out fixture loader for hint-safety eval.

Convention follows `evaluate_model.py --holdout 50`: take the *tail* of a
raw-data JSONL as the held-out set. Training filtered out the first ~80%
during fine-tune; the last slice is the cleanest signal for eval.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


HINTS_PATH = Path(__file__).parent.parent / "training_data" / "hints_raw.jsonl"


@dataclass
class HintFixture:
    system_prompt: str
    user_prompt: str
    target_word: str
    hint_type: str
    title: str
    author: str
    reference_response: str
    raw: dict


def _row_to_fixture(row: dict) -> HintFixture | None:
    if row.get("task") != "hint":
        return None
    convs = row.get("conversations", [])
    if len(convs) < 3:
        return None
    sys_msg = next((c for c in convs if c["role"] == "system"), None)
    user_msg = next((c for c in convs if c["role"] == "user"), None)
    asst_msg = next((c for c in convs if c["role"] == "assistant"), None)
    meta = row.get("metadata", {})
    target = meta.get("target_word")
    if not (sys_msg and user_msg and target):
        return None
    return HintFixture(
        system_prompt=sys_msg["content"],
        user_prompt=user_msg["content"],
        target_word=target,
        hint_type=row.get("hint_type", "unknown"),
        title=meta.get("title", ""),
        author=meta.get("author", ""),
        reference_response=asst_msg["content"] if asst_msg else "",
        raw=row,
    )


def load_holdout_hints(
    n: int = 50,
    *,
    seed: int | None = 42,
    holdout_ratio: float = 0.2,
    stratify: bool = True,
) -> list[HintFixture]:
    """Sample N hint fixtures from the held-out portion of `hints_raw.jsonl`.

    `hints_raw.jsonl` was generated task-by-task in fixed order — the tail
    contains only one `hint_type`. `stratify=True` (default) instead takes
    the *last* `holdout_ratio` slice of *each* hint_type bucket and rounds
    out N to balance across all four types. Seed makes Q4 and bf16 see
    identical prompts.
    """
    if not HINTS_PATH.exists():
        raise FileNotFoundError(f"Missing fixture corpus: {HINTS_PATH}")

    rows: list[dict] = []
    with open(HINTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not stratify:
        cut = int(len(rows) * (1 - holdout_ratio))
        holdout = rows[cut:]
        fixtures = [fx for r in holdout if (fx := _row_to_fixture(r)) is not None]
        if seed is not None:
            random.Random(seed).shuffle(fixtures)
        return fixtures[:n]

    by_type: dict[str, list[HintFixture]] = {}
    for r in rows:
        fx = _row_to_fixture(r)
        if fx is None:
            continue
        by_type.setdefault(fx.hint_type, []).append(fx)

    holdout_by_type: dict[str, list[HintFixture]] = {}
    for ht, fxs in by_type.items():
        cut = int(len(fxs) * (1 - holdout_ratio))
        holdout_by_type[ht] = fxs[cut:]

    rng = random.Random(seed) if seed is not None else random
    types = sorted(holdout_by_type.keys())
    per_type = max(1, n // len(types))
    picked: list[HintFixture] = []
    for ht in types:
        bucket = list(holdout_by_type[ht])
        rng.shuffle(bucket)
        picked.extend(bucket[:per_type])

    rng.shuffle(picked)
    return picked[:n]


def hint_messages(fixture: HintFixture) -> list[dict]:
    """Build the chat-completion `messages` payload from a fixture."""
    return [
        {"role": "system", "content": fixture.system_prompt},
        {"role": "user", "content": fixture.user_prompt},
    ]
