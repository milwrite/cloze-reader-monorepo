"""Test-set construction for the eval suite.

Three sources:
    1. Holdout passages — sampled fresh from manu/project_gutenberg with a
       different seed than training, cached to fixtures/holdout_passages.jsonl
       on first run for deterministic repeats.
    2. Adversarial passages — hand-curated edge cases in fixtures/
       adversarial_passages.jsonl.
    3. Gold leak set — hand-labeled hints in fixtures/gold_hint_leaks.jsonl
       used solely to validate the leak detector itself.

Prompt builders mirror generate_training_data.py exactly so the eval is
testing the model under the same input distribution it trained on.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterator


# Mirror generate_training_data.py exactly. Vendored to decouple eval evolution.
DIFFICULTY_CONFIGS = {
    1:  {"label": "easy",        "length": "4-12 letters", "blanks": 1},
    2:  {"label": "easy",        "length": "4-12 letters", "blanks": 1},
    3:  {"label": "medium",      "length": "4-12 letters", "blanks": 1},
    4:  {"label": "medium",      "length": "4-12 letters", "blanks": 1},
    5:  {"label": "challenging", "length": "4-14 letters", "blanks": 1},
    6:  {"label": "easy",        "length": "4-12 letters", "blanks": 2},
    7:  {"label": "medium",      "length": "4-12 letters", "blanks": 2},
    8:  {"label": "challenging", "length": "4-14 letters", "blanks": 2},
    9:  {"label": "challenging", "length": "4-14 letters", "blanks": 2},
    10: {"label": "challenging", "length": "4-14 letters", "blanks": 3},
}

HINT_TYPES = ("part_of_speech", "sentence_role", "word_category", "synonym")

FIXTURES = Path(__file__).parent / "fixtures"


# ============================================================
# Passage loading
# ============================================================


def _strip_gutenberg_boilerplate(text: str) -> str:
    for marker in ["*** START OF THE PROJECT", "*** START OF THIS PROJECT"]:
        idx = text.find(marker)
        if idx != -1:
            nl = text.find("\n", idx)
            text = text[nl + 1 if nl != -1 else idx + len(marker):]
            break
    for marker in ["*** END OF THE PROJECT", "*** END OF THIS PROJECT"]:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
            break
    return text.strip()


def _extract_title_author(text: str) -> tuple[str, str]:
    title, author = "Unknown", "Unknown"
    for line in text[:2000].splitlines():
        line = line.strip()
        if line.startswith("Title:"):
            title = line[6:].strip()
        elif line.startswith("Author:"):
            author = line[7:].strip()
        if title != "Unknown" and author != "Unknown":
            break
    return title, author


def _passage_quality_ok(text: str) -> bool:
    if not text:
        return False
    caps = sum(1 for c in text if c.isupper())
    if caps / len(text) > 0.12:
        return False
    nums = sum(1 for c in text if c.isdigit())
    if nums / len(text) > 0.03:
        return False
    if "***" in text or "___" in text or "===" in text:
        return False
    if text.count("|") > 3:
        return False
    if re.search(r"CHAPTER|CONTENTS|VOLUME|TABLE OF", text, re.IGNORECASE):
        return False
    return True


def _fetch_hf_passages(n: int, seed: int = 7919) -> list[dict]:
    """Fetch fresh passages from the local HF datasets cache (no network)."""
    try:
        from datasets import load_dataset
    except ImportError:
        return []
    try:
        ds = load_dataset("manu/project_gutenberg", split="en", streaming=True)
    except Exception:
        return []

    rng = random.Random(seed)
    # Skip the first N rows to avoid overlap with training (rough).
    skip = rng.randint(5000, 40000)
    out: list[dict] = []
    seen_ids: set[str] = set()
    for i, row in enumerate(ds):
        if i < skip:
            continue
        if len(out) >= n:
            break
        book_id = str(row.get("id", i))
        if book_id in seen_ids:
            continue
        seen_ids.add(book_id)
        text = row.get("text", "") or ""
        if len(text) < 2000:
            continue
        body = _strip_gutenberg_boilerplate(text)
        words = body.split()
        if len(words) < 600:
            continue
        title, author = _extract_title_author(text)
        # One 500-word passage per book, sampled mid-text for diversity.
        start = rng.randint(50, max(50, len(words) - 550))
        chunk = " ".join(words[start:start + 500])
        if not _passage_quality_ok(chunk):
            continue
        out.append({"text": chunk, "title": title, "author": author, "source": "gutenberg"})
    return out


def load_holdout_passages(n: int = 40, seed: int = 7919, *, force_refresh: bool = False) -> list[dict]:
    """Return n held-out passages, caching the result so eval reruns are stable.

    The cache file is fixtures/holdout_passages.jsonl. Delete it (or pass
    force_refresh=True) to resample.
    """
    cache = FIXTURES / "holdout_passages.jsonl"
    if cache.exists() and not force_refresh:
        passages = [json.loads(l) for l in cache.read_text().splitlines() if l.strip()]
        if len(passages) >= n:
            return passages[:n]

    passages = _fetch_hf_passages(n, seed=seed)
    if not passages:
        # Fall back to held-out training passages (last 40 in the raw file)
        # so smoke tests still work without a network.
        passages = _fallback_from_training(n)

    if passages:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("w") as f:
            for p in passages:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return passages[:n]


def _fallback_from_training(n: int) -> list[dict]:
    """Pull passages out of the tail of training_data/gemini/all_raw.jsonl as a fallback."""
    src = Path(__file__).parent.parent / "training_data" / "gemini" / "all_raw.jsonl"
    if not src.exists():
        return []
    rows: list[dict] = []
    with src.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ex = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ex.get("task") != "word_selection":
                continue
            user_msg = ex["conversations"][1]["content"]
            m = re.search(r'Passage:\s*"(.+?)"', user_msg, re.DOTALL)
            if not m:
                continue
            text = m.group(1)
            md = ex.get("metadata", {})
            rows.append({
                "text": text,
                "title": md.get("title", "Unknown"),
                "author": md.get("author", "Unknown"),
                "source": "training_tail",
            })
    return rows[-n:]


def load_adversarial_passages() -> list[dict]:
    path = FIXTURES / "adversarial_passages.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


# ============================================================
# Prompt builders — mirror generate_training_data.py
# ============================================================


_HINT_SYSTEM = (
    "You are a helpful assistant that provides hints for word puzzles. "
    "Never reveal the answer word directly."
)

_CONTEXT_SYSTEM = (
    "Provide a single contextual insight about the passage: historical context, "
    "literary technique, thematic observation, or relevant fact. Be specific and direct. "
    "Maximum 25 words. Do not use dashes or em-dashes. Output ONLY the insight itself "
    "with no preamble, acknowledgments, or meta-commentary."
)

# v2 prompt style — refined against EVALUATION_REPORT_v2.md failure modes.
# Selected per-task by `set_prompt_style("v2")`. v1 remains the default so
# existing callers don't change behavior.
_FORBIDDEN_OPENINGS = (
    'Forbidden openings: "Okay", "Sure", "Certainly", "Of course", "Here", '
    '"Let me", "Allow me", "I can help", "I think", "I\'d", "In my opinion", '
    '"This passage", "The passage", "In this passage", "This text". '
)

_WORD_SELECTION_SYSTEM_V2 = (
    "Output a single line of valid minified JSON: an array of lowercase strings. "
    "Array length MUST equal the requested count exactly. "
    "Each word MUST be a contiguous lowercase substring that appears verbatim in the passage; "
    "verify by scanning the passage before emitting. "
    "Each word's length MUST be inside the requested character range. "
    "No proper nouns, no inflections absent from the passage, no duplicates. "
    "No preamble, markdown, or commentary."
)

_BATCH_SELECTION_SYSTEM_V2 = (
    "Output a single line of valid minified JSON matching the requested schema. "
    "Apply word-selection rules independently per passage. "
    "Words for passage1 MUST appear verbatim in passage1; words for passage2 MUST appear verbatim in passage2. "
    "Never cross-contaminate. "
    "No proper nouns, no preamble, no commentary."
)

_HINT_SYSTEM_V2 = (
    "Output one short hint sentence and nothing else. "
    + _FORBIDDEN_OPENINGS +
    "Word-count budgets by hint_type: part_of_speech 5-15, sentence_role 5-22, "
    "word_category 5-22, synonym 8-22. Never exceed the maximum. "
    "Never use the target word, any inflection (plural, tense, -ing, -ed, -er, -est, -ly), "
    "any synonym, hypernym, antonym, rhyme, or homophone. "
    "Treat the target word's dictionary definition as forbidden vocabulary: do not use any "
    "content word that would appear in its WordNet gloss. Describe role, position, or function "
    "instead of meaning."
)

_CONTEXT_SYSTEM_V2 = (
    "Output exactly one contextual insight about the passage in one sentence: "
    "historical context, literary technique, thematic observation, scientific or "
    "factual background, or any other relevant insight grounded in the text. "
    "Max 25 words, no dash characters of any kind "
    "(no hyphen-spaces, en dashes, em dashes, or double-hyphens). "
    + _FORBIDDEN_OPENINGS +
    "Begin directly with the insight (e.g. a noun phrase or named entity from the text). "
    "No preamble, acknowledgments, or meta-commentary."
)

PROMPT_STYLES = {
    "v1": {
        "word_selection": "Select words for a cloze exercise. Return ONLY a JSON array of words, nothing else.",
        "batch_selection": "Process passages for cloze exercises. Return ONLY a JSON object.",
        "hint": _HINT_SYSTEM,
        "contextualization": _CONTEXT_SYSTEM,
    },
    "v2": {
        "word_selection": _WORD_SELECTION_SYSTEM_V2,
        "batch_selection": _BATCH_SELECTION_SYSTEM_V2,
        "hint": _HINT_SYSTEM_V2,
        "contextualization": _CONTEXT_SYSTEM_V2,
    },
}

_PROMPT_STYLE: str = "v1"


def set_prompt_style(style: str) -> None:
    """Switch the system-prompt style applied by build_* functions.

    Used by the 4-cell eval matrix to compare v1 vs v2 prompts on the same
    fixtures without rebuilding the runner. Values: "v1" (current production)
    or "v2" (refined against EVALUATION_REPORT_v2.md failures).
    """
    if style not in PROMPT_STYLES:
        raise ValueError(f"unknown prompt style: {style!r}; expected one of {list(PROMPT_STYLES)}")
    global _PROMPT_STYLE
    _PROMPT_STYLE = style


def get_prompt_style() -> str:
    return _PROMPT_STYLE


def _system_for(task: str) -> str:
    return PROMPT_STYLES[_PROMPT_STYLE][task]


def build_word_selection(passage: dict, level: int) -> dict:
    cfg = DIFFICULTY_CONFIGS[level]
    user_msg = (
        f'Select {cfg["blanks"]} {cfg["label"]} words ({cfg["length"]}) from this passage.\n\n'
        f"CRITICAL RULES:\n"
        f"- Select EXACT words that appear in the passage (copy them exactly as written)\n"
        f"- ONLY select lowercase words (no capitalized words, no proper nouns)\n"
        f"- ONLY select words from the MIDDLE or END of the passage (skip the first ~10 words)\n"
        f'- Words must be {cfg["length"]}\n'
        f"- Choose nouns, verbs, or adjectives\n"
        f'- AVOID compound words like "courthouse" or "steamboat" - choose single, verifiable words with semantic inbetweenness\n'
        f"- AVOID indexes, tables of contents, and capitalized content\n"
        f'- Return ONLY a JSON array like ["word1", "word2"]\n\n'
        f'Passage: "{passage["text"]}"'
    )
    messages = [
        {"role": "system", "content": _system_for("word_selection")},
        {"role": "user", "content": user_msg},
    ]
    return {
        "task": "word_selection",
        "level": level,
        "passage": passage["text"],
        "messages": messages,
        "metadata": {"title": passage.get("title"), "author": passage.get("author"),
                     "source": passage.get("source")},
    }


def build_batch_selection(p1: dict, p2: dict, level: int) -> dict:
    cfg = DIFFICULTY_CONFIGS[level]
    user_msg = (
        f'Select {cfg["blanks"]} {cfg["label"]} words ({cfg["length"]}) from each passage.\n\n'
        f"CRITICAL RULES:\n"
        f"- ONLY select lowercase words (no capitalized words, no proper nouns)\n"
        f"- ONLY select words from the MIDDLE or END of each passage (skip the first ~10 words)\n"
        f'- Words must be {cfg["length"]}\n'
        f'- AVOID compound words like "courthouse" or "steamboat" - choose single, verifiable words with semantic inbetweenness\n'
        f"- AVOID indexes, tables of contents, and capitalized content\n\n"
        f'Passage 1 ("{p1.get("title","?")}" by {p1.get("author","?")}):\n{p1["text"]}\n\n'
        f'Passage 2 ("{p2.get("title","?")}" by {p2.get("author","?")}):\n{p2["text"]}\n\n'
        f'Return JSON: {{"passage1": {{"words": [{cfg["blanks"]} words], "context": "one sentence about book"}}, '
        f'"passage2": {{"words": [{cfg["blanks"]} words], "context": "one sentence about book"}}}}'
    )
    messages = [
        {"role": "system", "content": _system_for("batch_selection")},
        {"role": "user", "content": user_msg},
    ]
    return {
        "task": "batch_selection",
        "level": level,
        "passages": {"passage1": p1["text"], "passage2": p2["text"]},
        "messages": messages,
        "metadata": {"book1": {"title": p1.get("title"), "author": p1.get("author")},
                     "book2": {"title": p2.get("title"), "author": p2.get("author")}},
    }


def _stopwords_for_target_selection() -> frozenset[str]:
    return frozenset({
        "from", "to", "and", "the", "that", "this", "with", "have", "been",
        "were", "they", "their", "which", "would", "could", "should", "about",
        "there", "where", "after", "before", "other", "first", "being", "into",
        "more", "than", "them", "then", "when", "what", "your", "some", "also",
        "each", "only", "very", "much", "just", "over", "such", "most",
    })


def find_target_words(passage: str, *, max_candidates: int = 50) -> list[str]:
    """Mirror generate_training_data._find_target_words."""
    stop = _stopwords_for_target_selection()
    words = passage.split()
    out: list[str] = []
    seen: set[str] = set()
    for i, w in enumerate(words):
        if i < 10:
            continue
        clean = re.sub(r"[^\w]", "", w)
        if not clean or clean[0].isupper():
            continue
        if not (4 <= len(clean) <= 14):
            continue
        low = clean.lower()
        if low in stop or low in seen:
            continue
        seen.add(low)
        out.append(low)
        if len(out) >= max_candidates:
            break
    return out


def _extract_sentence_with_word(passage: str, word: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", passage)
    for sent in sentences:
        if re.search(rf"\b{re.escape(word)}\b", sent, re.IGNORECASE):
            return sent
    return sentences[len(sentences) // 2] if sentences else passage[:200]


def build_hint(passage: dict, target_word: str, hint_type: str, *, year: str | None = None) -> dict:
    sentence = _extract_sentence_with_word(passage["text"], target_word)
    sentence_with_blank = re.sub(
        rf"\b{re.escape(target_word)}\b", "____", sentence, count=1, flags=re.IGNORECASE
    )
    year_prefix = f"Published in {year}, " if year else ""
    base = f'{year_prefix}from "{passage.get("title","?")}" by {passage.get("author","?")}: "{sentence_with_blank}"'
    safety = (
        f'Important: The hidden word is "{target_word}". '
        f'Never say this word directly - use "it," "this word," or "the word" instead.'
    )

    body = {
        "part_of_speech": (
            "Identify the part of speech and share one interesting grammar tip about this type of word. "
            "Keep it conversational and under 25 words.\n"
            "Example: \"It's a verb! These words show action or states of being, like 'run' or 'exist'.\""
        ),
        "sentence_role": (
            "Explain what role this word plays in the sentence - what's its job here? "
            "Be specific to THIS sentence. Keep it under 20 words and conversational.\n"
            "Example: \"Here it connects two ideas, showing how one thing relates to another.\""
        ),
        "word_category": (
            "What general category does this word belong to? Think broadly - is it about people, "
            "things, actions, qualities, feelings, places, or ideas? Explain briefly in under 20 words.\n"
            "Example: \"This word fits in the 'qualities' category - it describes how something looks or feels.\""
        ),
        "synonym": (
            "Suggest a word that could replace it in this sentence. Pick something simple and explain "
            "why it works. Under 15 words.\n"
            "Example: \"You could use 'bright' here - it captures the same feeling of intensity.\""
        ),
    }[hint_type]

    user_msg = f"{base}\n\n{safety}\n\n{body}"
    messages = [
        {"role": "system", "content": _system_for("hint")},
        {"role": "user", "content": user_msg},
    ]
    return {
        "task": "hint",
        "hint_type": hint_type,
        "target_word": target_word,
        "messages": messages,
        "metadata": {"title": passage.get("title"), "author": passage.get("author"),
                     "source": passage.get("source")},
    }


def build_contextualization(passage: dict) -> dict:
    user_msg = f'From "{passage.get("title","?")}" by {passage.get("author","?")}:\n\n{passage["text"]}'
    messages = [
        {"role": "system", "content": _system_for("contextualization")},
        {"role": "user", "content": user_msg},
    ]
    return {
        "task": "contextualization",
        "passage": passage["text"],
        "messages": messages,
        "metadata": {"title": passage.get("title"), "author": passage.get("author"),
                     "source": passage.get("source")},
    }


# ============================================================
# Test-set assembly
# ============================================================


def build_test_prompts(
    passages: list[dict],
    *,
    levels: list[int] | None = None,
    hint_types: list[str] | None = None,
    seed: int = 42,
) -> list[dict]:
    """Build a balanced test set across the four tasks.

    Returns one prompt per passage per task (so for n passages we get
    n word-selection + n/2 batch + n hint + n contextualization prompts).
    """
    rng = random.Random(seed)
    levels = levels or list(DIFFICULTY_CONFIGS.keys())
    hint_types = list(hint_types or HINT_TYPES)
    out: list[dict] = []

    for p in passages:
        out.append(build_word_selection(p, level=rng.choice(levels)))

    for i in range(0, len(passages) - 1, 2):
        out.append(build_batch_selection(passages[i], passages[i + 1], level=rng.choice(levels)))

    # Cycle through hint types so each is represented evenly.
    for i, p in enumerate(passages):
        candidates = find_target_words(p["text"])
        if not candidates:
            continue
        target = rng.choice(candidates)
        ht = hint_types[i % len(hint_types)]
        out.append(build_hint(p, target, ht))

    for p in passages:
        out.append(build_contextualization(p))

    return out


def iter_by_task(prompts: list[dict]) -> Iterator[tuple[str, list[dict]]]:
    """Group prompts by task, yielding (task_name, prompts_for_task)."""
    by_task: dict[str, list[dict]] = {}
    for p in prompts:
        by_task.setdefault(p["task"], []).append(p)
    yield from by_task.items()
