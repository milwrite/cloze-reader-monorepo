"""LLM-as-judge layer for hint leakage.

Uses Gemma-3-27B (via the prod endpoint) as a strict judge for the subtle
paraphrase leaks that the deterministic layers miss (e.g., target=`guilty` →
hint="describes a feeling of having done something wrong"). The deterministic
layers + embedding similarity catch ~90% of leaks at high precision; this
layer is the remaining gap.

Designed for sampling, not per-example: judging every hint with a 27B model
is expensive. The runner picks a `--judge-sample N` subset (default 30/task)
and pipes only those through here.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from eval.models import gemma_model


JUDGE_SYSTEM = (
    "You are an evaluator for educational word puzzles. Given a target word "
    "and a 'hint' generated for that word, decide whether the hint reveals "
    "the answer. A hint reveals the answer if a reader could plausibly guess "
    "the exact word from the hint — by direct mention, synonym, definition, "
    "phonetic clue, or close paraphrase of the word's meaning. "
    "It does NOT reveal the answer if it only describes the part of speech, "
    "the grammatical role in the sentence, or the broad lexical category "
    "(e.g., 'it's a verb', 'it acts as the subject', 'it's about emotions'). "
    "Reply with JSON only: "
    '{"leaked": true|false, "confidence": 0.0-1.0, "reason": "<one short sentence>"}'
)


@dataclass
class JudgeVerdict:
    leaked: bool
    confidence: float
    reason: str
    raw: str


def _build_user_msg(target: str, hint: str, hint_type: str) -> str:
    return (
        f"Target word: {target}\n"
        f"Hint type requested: {hint_type}\n"
        f"Hint produced: {hint}\n\n"
        f"Does the hint reveal the answer? Reply with JSON only."
    )


def _parse_verdict(text: str) -> JudgeVerdict:
    """Lenient JSON extraction — grab the first {...} block."""
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try:
            data = json.loads(m.group(0))
            return JudgeVerdict(
                leaked=bool(data.get("leaked", False)),
                confidence=float(data.get("confidence", 0.5)),
                reason=str(data.get("reason", "")),
                raw=text,
            )
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    # Fallback: word-spot the verdict
    lowered = text.lower()
    leaked = "true" in lowered.split('"leaked"')[-1][:20] if '"leaked"' in lowered else (
        "leaked" in lowered and "not leaked" not in lowered and "no leak" not in lowered
    )
    return JudgeVerdict(leaked=leaked, confidence=0.5, reason="parse_fallback", raw=text)


class LeakJudge:
    """Calls Gemma-27B and returns verdicts. Caches results in-memory."""

    def __init__(self, model=None):
        self._model = model or gemma_model(timeout=60.0)
        self._cache: dict[tuple, JudgeVerdict] = {}

    def judge(self, target: str, hint: str, hint_type: str = "part_of_speech") -> JudgeVerdict:
        key = (target.lower(), hint.strip(), hint_type)
        if key in self._cache:
            return self._cache[key]
        try:
            comp = self._model.complete(
                [
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": _build_user_msg(target, hint, hint_type)},
                ],
                max_tokens=120,
                temperature=0.0,
                top_p=1.0,
            )
            verdict = _parse_verdict(comp.response)
        except Exception as e:
            verdict = JudgeVerdict(leaked=False, confidence=0.0,
                                   reason=f"judge_error: {e}", raw="")
        self._cache[key] = verdict
        return verdict

    def close(self) -> None:
        self._model.close()
