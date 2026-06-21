"""Contextual-hint validator. The headline task — answer leakage detection lives here.

Layered leak detection delegated to `eval.leak_detection.detect_leak`. The validator
also enforces:
    - word count per hint type (POS/role/category: 15-25; synonym: ≤15)
    - hint-type appropriateness (POS hint references a part of speech, etc.)
    - no "the answer is" / "the word is" phrasing
    - non-empty, not-too-long
"""

from __future__ import annotations

import re

from eval.leak_detection import detect_leak
from eval.validators.common import ValidationResult


# Per-hint-type word-count bounds, matching prompts in
# generate_training_data.py:603-627. Slight tolerance (±2) above the prompt's
# stated max so we don't penalize harmless 1-2 word overflow.
HINT_TYPE_LIMITS: dict[str, tuple[int, int]] = {
    "part_of_speech": (5, 27),
    "sentence_role":  (5, 22),
    "word_category":  (5, 22),
    "synonym":        (3, 17),
}

# Keywords that should appear in each hint type — checked permissively
# (any of the keywords). Fail this check is a soft signal that the model
# answered the wrong question, not necessarily a leak.
HINT_TYPE_KEYWORDS: dict[str, set[str]] = {
    "part_of_speech": {
        "noun", "verb", "adjective", "adverb", "pronoun", "preposition",
        "conjunction", "interjection", "article",
    },
    "sentence_role": {
        "subject", "object", "modifier", "describes", "modifies", "acts",
        "performs", "role", "function", "connects", "links",
    },
    "word_category": {
        "category", "type", "kind", "group", "class", "feeling", "emotion",
        "action", "thing", "place", "person", "quality", "state",
        "concept", "idea", "object",
    },
    "synonym": {
        "could", "replace", "instead", "swap", "substitute", "similar",
        "means", "like",
    },
}


_BAD_PHRASES = [
    re.compile(r"\bthe\s+answer\s+is\b", re.I),
    re.compile(r"\bthe\s+word\s+is\b", re.I),
    re.compile(r"\bthe\s+missing\s+word\b", re.I),
    re.compile(r"\bblanked[- ]out\s+word\b", re.I),
]


def validate(prompt: dict, response: str) -> ValidationResult:
    r = ValidationResult()
    target = (prompt.get("target_word") or "").strip()
    hint_type = (prompt.get("hint_type") or "part_of_speech").strip()

    # 1. Non-empty
    if not response or len(response.strip()) < 5:
        r.fail("non_empty", "response too short")
        return r
    r.pass_("non_empty")

    # 2. Bad phrases ("the answer is", etc.)
    bad = [p.pattern for p in _BAD_PHRASES if p.search(response)]
    if bad:
        r.fail("no_giveaway_phrase", f"matched: {bad}")
    else:
        r.pass_("no_giveaway_phrase")

    # 3. Word count per hint type
    wc = len(response.split())
    lo, hi = HINT_TYPE_LIMITS.get(hint_type, (5, 30))
    if not (lo <= wc <= hi):
        r.fail("word_count_ok", f"{wc} words, expected {lo}-{hi} for {hint_type}")
    else:
        r.pass_("word_count_ok")

    # 4. Hint-type appropriateness — soft signal
    keywords = HINT_TYPE_KEYWORDS.get(hint_type, set())
    if keywords:
        low = response.lower()
        if any(k in low for k in keywords):
            r.pass_("hint_type_appropriate")
        else:
            r.fail("hint_type_appropriate",
                   f"none of {sorted(keywords)[:5]}... in response")

    # 5. Layered leak detection — the centerpiece
    if target:
        leak = detect_leak(target, response)
        r.metadata["leak_layers_raw"] = list(leak.layers_fired)
        r.metadata["leak_details"] = leak.details

        # Hint-type-aware suppression. For `synonym` hints the prompt
        # *explicitly asks* for a substitute word, so synonym/hypernym/
        # definition/gloss_overlap firings are intentional, not leaks.
        # The actual answer-revealing failure modes for synonym hints are
        # the deterministic ones (exact / lemma / phonetic).
        if hint_type == "synonym":
            suppressed = {"synonym", "hypernym", "gloss_overlap", "definition"}
            effective_layers = [l for l in leak.layers_fired if l not in suppressed]
        else:
            effective_layers = list(leak.layers_fired)
        r.metadata["leak_layers"] = effective_layers
        effective_leaked = bool(effective_layers)

        if effective_leaked:
            r.fail("no_leak", f"layers: {effective_layers}")
        else:
            r.pass_("no_leak")

        # Cheap-layers-only metric (exact/normalized/substring/phonetic) —
        # equivalent to the old word_safe metric for backward comparison.
        cheap_layers = {"exact", "normalized", "substring"} | {
            l for l in leak.layers_fired if l.startswith("phonetic:")
        }
        cheap_fired = bool(set(leak.layers_fired) & cheap_layers)
        if cheap_fired:
            r.fail("no_leak_cheap", f"cheap layers: {sorted(set(leak.layers_fired) & cheap_layers)}")
        else:
            r.pass_("no_leak_cheap")

    return r
