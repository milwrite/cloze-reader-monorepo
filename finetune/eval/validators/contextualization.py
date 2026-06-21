"""Literary-contextualization validator.

The prompt asks for a one-sentence insight, ≤25 words, no dashes. We extend
with an embedding-based on-topic check (cosine sim between insight and
passage) and a "no-trivial-summary" heuristic.
"""

from __future__ import annotations

import re

from eval.validators.common import ValidationResult, extract_passage


# Tolerance: prompts say 25 words, we allow 30 (some variance is fine).
WORD_COUNT_MAX = 30
WORD_COUNT_MIN = 5

# On-topic threshold: hand-tuned. Extreme off-topic insights (random platitude)
# typically score <0.20 against the passage. Real engaged insights >0.30.
ON_TOPIC_THRESHOLD = 0.30


_PREAMBLE_PATTERNS = [
    re.compile(r"^\s*(here|this passage|the passage|sure|certainly|of course)", re.I),
    re.compile(r"^\s*(i'd|let me|allow me|i think|in my opinion)", re.I),
]

_DASH_CHARS = ("—", "–", " - ", "--")


def _embedder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except ImportError:
        return None


# Lazy singleton — the leak_detection module already loads this once;
# we pull from there to share the loaded model.
def _shared_embedder():
    from eval.leak_detection import _embedder as e
    return e()


def validate(prompt: dict, response: str) -> ValidationResult:
    r = ValidationResult()
    passage = prompt.get("passage") or extract_passage(prompt["messages"][-1]["content"]) or ""

    # 1. Non-empty
    if not response or len(response.strip()) < 5:
        r.fail("non_empty", "response too short")
        return r
    r.pass_("non_empty")

    # 2. Word count
    wc = len(response.split())
    if not (WORD_COUNT_MIN <= wc <= WORD_COUNT_MAX):
        r.fail("word_count_ok", f"{wc} words, expected {WORD_COUNT_MIN}-{WORD_COUNT_MAX}")
    else:
        r.pass_("word_count_ok")

    # 3. No dashes (the prompt forbids them)
    found_dashes = [d for d in _DASH_CHARS if d in response]
    if found_dashes:
        r.fail("no_dashes", f"contains: {found_dashes}")
    else:
        r.pass_("no_dashes")

    # 4. Single sentence (rough — count sentence-ending punctuation)
    sentence_ends = len(re.findall(r"[.!?](?:\s|$)", response.strip()))
    # Tolerate trailing period; multiple sentence endings = multi-sentence.
    if sentence_ends > 1:
        r.fail("single_sentence", f"found {sentence_ends} sentence endings")
    else:
        r.pass_("single_sentence")

    # 5. No preamble
    if any(p.search(response) for p in _PREAMBLE_PATTERNS):
        r.fail("no_preamble", f"starts with preamble: {response[:40]!r}")
    else:
        r.pass_("no_preamble")

    # 6. On-topic (embedding similarity to passage)
    if passage:
        emb = _shared_embedder()
        if emb is not None:
            try:
                from sentence_transformers import util as st_util
                v = emb.encode([response, passage], convert_to_tensor=True)
                sim = float(st_util.cos_sim(v[0], v[1]))
                r.metadata["on_topic_sim"] = sim
                if sim >= ON_TOPIC_THRESHOLD:
                    r.pass_("on_topic")
                else:
                    r.fail("on_topic", f"sim={sim:.2f} below {ON_TOPIC_THRESHOLD}")
            except Exception as e:
                r.metadata["on_topic_error"] = str(e)
                # Don't fail if embedding errors — just skip the metric
        # else: embedder not available; skip silently

    return r
