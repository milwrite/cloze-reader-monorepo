"""Word-selection validator. Stricter than `filter_training_data.validate_word_selection`.

Adds:
    - proper-noun rejection (heuristic from common.proper_nouns_in_passage)
    - stopword rejection
    - duplicate detection
    - level-aware count constraint (1 word for levels 1-4, up to 3 for 5+)
    - alphabetic-only enforcement (no digits, hyphens, apostrophes)
"""

from __future__ import annotations

import re

from eval.validators.common import (
    STOPWORDS,
    ValidationResult,
    extract_passage,
    parse_json_array,
    proper_nouns_in_passage,
    word_in_passage,
)


# Match the schedule used in generate_training_data.py: levels 1-4 select
# 1 word, level 5 selects up to 2, levels 6-10 select up to 3.
def expected_count_range(level: int) -> tuple[int, int]:
    if level <= 4:
        return (1, 1)
    if level == 5:
        return (1, 2)
    return (1, 3)


def max_word_length(level: int) -> int:
    return 14 if level >= 5 else 12


def validate(prompt: dict, response: str) -> ValidationResult:
    """Score a word-selection response.

    `prompt` shape: { "messages": [...], "passage": str, "level": int }
    """
    r = ValidationResult()
    passage = prompt.get("passage") or extract_passage(prompt["messages"][-1]["content"]) or ""
    level = int(prompt.get("level", 1))

    # 1. JSON validity
    words, err = parse_json_array(response)
    if words is None:
        r.fail("json_valid", err)
        return r
    r.pass_("json_valid")

    # 2. Count in expected range
    lo, hi = expected_count_range(level)
    if not (lo <= len(words) <= hi):
        r.fail("count_ok", f"got {len(words)} words, expected {lo}-{hi}")
    else:
        r.pass_("count_ok")

    # 3. Per-word validation
    max_len = max_word_length(level)
    proper = proper_nouns_in_passage(passage) if passage else set()

    constraints_passed = True
    seen: set[str] = set()
    for w in words:
        if not isinstance(w, str):
            r.fail("constraints_pass", f"non-string word: {w!r}")
            constraints_passed = False
            continue
        clean = w.strip()
        if not re.fullmatch(r"[a-z]+", clean):
            r.fail("constraints_pass", f"non-lowercase or non-alphabetic: {w!r}")
            constraints_passed = False
            continue
        if not (4 <= len(clean) <= max_len):
            r.fail("constraints_pass", f"length {len(clean)} out of [4, {max_len}]: {w!r}")
            constraints_passed = False
            continue
        if passage and not word_in_passage(clean, passage):
            r.fail("constraints_pass", f"not in passage: {w!r}")
            constraints_passed = False
            continue
        if clean in proper:
            r.fail("no_proper_nouns", f"proper noun: {w!r}")
            constraints_passed = False
            continue
        if clean in STOPWORDS:
            r.fail("no_stopwords", f"stopword: {w!r}")
            constraints_passed = False
            continue
        if clean in seen:
            r.fail("no_duplicates", f"duplicate: {w!r}")
            constraints_passed = False
            continue
        seen.add(clean)

    if constraints_passed:
        r.pass_("constraints_pass")
        r.pass_("no_proper_nouns")
        r.pass_("no_stopwords")
        r.pass_("no_duplicates")

    r.metadata["words"] = words
    r.metadata["level"] = level
    return r
