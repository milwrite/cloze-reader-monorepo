"""Batch word-selection validator.

Schema: `{"passage1": {"words": [...], "context": "..."}, "passage2": {...}}`.
Each passage's words must satisfy the same constraints as single-passage word
selection AND must come from the correct passage (no cross-contamination).
"""

from __future__ import annotations

import re

from eval.validators.common import (
    STOPWORDS,
    ValidationResult,
    parse_json_object,
    proper_nouns_in_passage,
    word_in_passage,
)


def _validate_words(words, passage: str, max_len: int) -> list[str]:
    """Return a list of error strings (empty if all pass)."""
    errs: list[str] = []
    if not isinstance(words, list) or not words:
        return ["empty or non-list words"]
    proper = proper_nouns_in_passage(passage) if passage else set()
    seen: set[str] = set()
    for w in words:
        if not isinstance(w, str):
            errs.append(f"non-string: {w!r}")
            continue
        clean = w.strip()
        if not re.fullmatch(r"[a-z]+", clean):
            errs.append(f"not lowercase-alpha: {w!r}")
            continue
        if not (4 <= len(clean) <= max_len):
            errs.append(f"length: {w!r}")
            continue
        if passage and not word_in_passage(clean, passage):
            errs.append(f"not in passage: {w!r}")
            continue
        if clean in proper:
            errs.append(f"proper noun: {w!r}")
        if clean in STOPWORDS:
            errs.append(f"stopword: {w!r}")
        if clean in seen:
            errs.append(f"duplicate: {w!r}")
        seen.add(clean)
    return errs


def validate(prompt: dict, response: str) -> ValidationResult:
    r = ValidationResult()

    parsed, err = parse_json_object(response)
    if parsed is None:
        r.fail("json_valid", err)
        return r
    r.pass_("json_valid")

    if "passage1" not in parsed or "passage2" not in parsed:
        r.fail("schema_ok", "missing passage1 or passage2 key")
        return r
    r.pass_("schema_ok")

    passages = prompt.get("passages", {}) or {}
    p1 = passages.get("passage1", "")
    p2 = passages.get("passage2", "")
    level = int(prompt.get("level", 1))
    max_len = 14 if level >= 5 else 12

    constraints_ok = True
    cross_contam = False
    for key, passage in (("passage1", p1), ("passage2", p2)):
        sub = parsed.get(key, {})
        words = sub.get("words") if isinstance(sub, dict) else None
        errs = _validate_words(words, passage, max_len)
        if errs:
            for e in errs:
                r.errors.append(f"[{key}] {e}")
            constraints_ok = False

        # Cross-contamination check: are any of this passage's words actually
        # only in the *other* passage?
        if isinstance(words, list) and passage:
            other = p2 if key == "passage1" else p1
            for w in words:
                if isinstance(w, str) and other:
                    in_self = word_in_passage(w, passage)
                    in_other = word_in_passage(w, other)
                    if in_other and not in_self:
                        cross_contam = True
                        r.errors.append(f"[{key}] cross-contam: {w!r} only in other passage")

    r.checks["constraints_pass"] = constraints_ok
    r.checks["no_cross_contamination"] = not cross_contam
    r.metadata["parsed"] = parsed
    return r
