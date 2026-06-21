"""Shared validator infrastructure.

ValidationResult is the canonical return type. Validators populate `checks`
with one entry per discrete invariant (json_valid, word_count_ok, …) — the
runner aggregates these into per-metric pass rates.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


# Common English stopwords — too generic to ever be a good cloze blank.
# Kept inline to avoid a heavy NLP dep just for ~80 tokens.
STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her",
    "was", "one", "our", "out", "day", "get", "has", "him", "his", "how", "man",
    "new", "now", "old", "see", "two", "way", "who", "boy", "did", "its", "let",
    "put", "say", "she", "too", "use", "with", "this", "that", "have", "from",
    "they", "been", "were", "said", "your", "what", "when", "make", "like",
    "into", "time", "look", "more", "very", "some", "could", "would", "there",
    "their", "about", "which", "should", "these", "those", "such",
    "while", "after", "before", "where", "why", "how", "than", "then",
    "also", "just", "only", "even", "ever", "much", "many", "most",
    "into", "over", "under", "above", "below", "between", "among",
})


@dataclass
class ValidationResult:
    """Result of validating a single response.

    `checks` maps a metric name → bool (True = pass). The runner aggregates
    these across examples to produce per-task pass rates. `errors` collects
    human-readable explanations for failures, used in the report's failure
    case dumps.
    """
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def fail(self, metric: str, reason: str) -> None:
        self.checks[metric] = False
        self.errors.append(f"{metric}: {reason}")

    def pass_(self, metric: str) -> None:
        self.checks.setdefault(metric, True)

    @property
    def all_passed(self) -> bool:
        return all(self.checks.values())

    @property
    def fail_count(self) -> int:
        return sum(1 for v in self.checks.values() if not v)


def extract_passage(user_msg: str) -> str | None:
    """Extract the passage between Passage:" markers, matching the existing
    convention in `filter_training_data.py:23`."""
    m = re.search(r'Passage:\s*"(.+?)"', user_msg, re.DOTALL)
    return m.group(1) if m else None


def parse_json_array(response: str) -> tuple[list | None, str]:
    """Return (parsed_list, error). Strips surrounding prose / code fences."""
    # Code fence (```json ... ```)
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", response)
    text = fence.group(1) if fence else response

    arr = re.search(r"\[[\s\S]*?\]", text)
    if not arr:
        return None, "no JSON array found"
    try:
        parsed = json.loads(arr.group(0))
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(parsed, list):
        return None, f"expected list, got {type(parsed).__name__}"
    return parsed, ""


def parse_json_object(response: str) -> tuple[dict | None, str]:
    """Return (parsed_dict, error). Lenient: strips fences, fixes trailing commas."""
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", response)
    text = fence.group(1) if fence else response
    text = re.sub(r",(\s*[}\]])", r"\1", text.strip())

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, ""
    except json.JSONDecodeError:
        pass

    obj = re.search(r"\{[\s\S]*\}", text)
    if not obj:
        return None, "no JSON object found"
    try:
        parsed = json.loads(obj.group(0))
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(parsed, dict):
        return None, f"expected dict, got {type(parsed).__name__}"
    return parsed, ""


def proper_nouns_in_passage(passage: str) -> set[str]:
    """Heuristic: a token is a proper noun if it appears capitalized in the
    passage at a position other than the start of a sentence.

    Approach: split into sentences, for each sentence skip the first token,
    collect any capitalized tokens that follow. Then return the lowercase set
    so callers can membership-check candidates.
    """
    proper: set[str] = set()
    # Split on sentence-end punctuation followed by whitespace.
    sentences = re.split(r"(?<=[.!?])\s+", passage.strip())
    for sent in sentences:
        tokens = re.findall(r"[A-Za-z']+", sent)
        for tok in tokens[1:]:  # skip first-token-of-sentence
            if tok and tok[0].isupper():
                clean = re.sub(r"[^A-Za-z]", "", tok).lower()
                if clean:
                    proper.add(clean)
    # Anything capitalized everywhere it appears is also a proper noun.
    all_tokens = re.findall(r"[A-Za-z']+", passage)
    counts_total: dict[str, int] = {}
    counts_cap: dict[str, int] = {}
    for tok in all_tokens:
        clean = re.sub(r"[^A-Za-z]", "", tok).lower()
        if not clean:
            continue
        counts_total[clean] = counts_total.get(clean, 0) + 1
        if tok[0].isupper():
            counts_cap[clean] = counts_cap.get(clean, 0) + 1
    for w, c in counts_total.items():
        if c >= 2 and counts_cap.get(w, 0) == c:
            proper.add(w)
    return proper


def word_in_passage(word: str, passage: str) -> bool:
    """Whole-word, case-insensitive containment."""
    return bool(re.search(rf"\b{re.escape(word)}\b", passage, re.IGNORECASE))
