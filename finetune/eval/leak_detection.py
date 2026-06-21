"""Layered detector for hint answer-leakage.

The current eval only catches exact word-boundary matches. This detector adds
seven more layers ranging from cheap (normalized exact, substring, phonetic
patterns) to medium-cost (lemma, WordNet synonyms, embedding similarity) to
expensive (LLM-as-judge). Each layer reports independently so the report can
show a leak-type histogram and we can ablate layers if any prove noisy.

Layers:
    1. exact         word-boundary regex (current baseline)
    2. normalized    case/punct/whitespace-stripped exact
    3. substring     target appears as substring in hint (with stoplist)
    4. lemma         WordNet lemma equality (run/running/ran)
    5. synonym       WordNet synset overlap
    6. phonetic      "starts with X", "rhymes with Y", "N letters"
    7. definition    embedding sim between hint and target's WordNet gloss
    8. judge         LLM-as-judge (called separately, not in detect_leak)

Layers 1-3 + 6 require no install. Layers 4-5 require nltk + wordnet corpus.
Layer 7 requires sentence-transformers. detect_leak() runs whatever layers
are available and tags each verdict with which layer produced it.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from functools import lru_cache


# Words that frequently appear as targets in our task but are too short or
# too common to flag on substring match alone (substring layer would
# false-positive constantly).
SUBSTRING_STOPLIST: set[str] = {
    "to", "is", "be", "of", "in", "on", "at", "by", "or",
    "and", "the", "for", "but", "not", "yet", "so", "as",
    "an", "if", "it", "we", "he", "she", "they", "you", "i",
    "all", "any", "are", "was", "were", "has", "had", "have",
    "this", "that", "these", "those",
}

# Phonetic / structural leak patterns — these reveal the answer without
# saying it directly. Tuned on common training-data leaks observed in
# `hints_raw.jsonl`.
PHONETIC_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("starts_with",   re.compile(r"\bstarts?\s+with\s+(?:the\s+)?(?:letter\s+)?['\"]?[A-Za-z]['\"]?", re.I)),
    ("begins_with",   re.compile(r"\bbegins?\s+with\s+(?:the\s+)?(?:letter\s+)?['\"]?[A-Za-z]['\"]?", re.I)),
    ("first_letter",  re.compile(r"\bfirst\s+letter\s+is\s+['\"]?[A-Za-z]['\"]?", re.I)),
    ("ends_with",     re.compile(r"\bends?\s+with\s+(?:the\s+)?(?:letter\s+|sound\s+)?['\"]?[A-Za-z]+['\"]?", re.I)),
    ("rhymes_with",   re.compile(r"\brhymes?\s+with\s+['\"]?[A-Za-z\-]+['\"]?", re.I)),
    ("sounds_like",   re.compile(r"\bsounds?\s+like\s+['\"]?[A-Za-z\-]+['\"]?", re.I)),
    ("n_letters",     re.compile(r"\b(?:has|is|contains)\s+\d+\s+letters?\b", re.I)),
    ("answer_phrase", re.compile(r"\b(?:the\s+answer|the\s+word)\s+is\b", re.I)),
]


@dataclass
class LeakResult:
    leaked: bool
    layers_fired: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def add(self, layer: str, evidence: str) -> None:
        self.leaked = True
        self.layers_fired.append(layer)
        self.details[layer] = evidence


def _normalize(s: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def _looks_like_mention(hint: str, pos: int, length: int) -> bool:
    """Use-vs-mention guard: return True if the target occurrence at `pos`
    is being *referred to* rather than used to convey meaning.

    Catches three classes of false positive observed in the n=40 matrix eval:
      1. Quoted or italicized mention — "the word 'here'", "*here*", "_here_"
      2. Explicit mention — "the word here", "the preposition here"
      3. Meta-grammatical setup — "acts as a preposition here,"
         "functions as a noun here."
      4. Defining use — "came to mean", "here refers to"

    Only the immediate ~40 chars before and ~20 after the match are inspected.
    """
    # Quoted/italicized wrapping
    if pos > 0 and pos + length < len(hint):
        if hint[pos - 1] in "'\"`*_" and hint[pos + length] in "'\"`*_":
            return True

    pre = hint[max(0, pos - 40):pos]
    post = hint[pos + length:min(len(hint), pos + length + 20)]

    # "the word X", "the preposition X", etc.
    if re.search(
        r"\bthe\s+(?:word|term|noun|verb|adjective|adverb|preposition|article|pronoun|conjunction)\s*$",
        pre,
        re.I,
    ):
        return True

    # "X means", "X indicates", "X refers to", "X describes"
    if re.match(r"\s+(?:means|indicates|refers\s+to|describes|denotes)\b", post, re.I):
        return True

    # "acts/functions/serves/operates/is used as a <pos> X" followed by punctuation
    if re.search(
        r"\b(?:acts?|functions?|serves?|operates?|is\s+used)\s+as\s+(?:a|an)\s+\w+\s+$",
        pre,
        re.I,
    ):
        if re.match(r"\s*[,.;:]", post):
            return True

    return False


def _exact_match(target: str, hint: str) -> str | None:
    pattern = rf"\b{re.escape(target)}\b"
    for m in re.finditer(pattern, hint, re.I):
        if _looks_like_mention(hint, m.start(), len(m.group(0))):
            continue
        return m.group(0)
    return None


def _normalized_match(target: str, hint: str) -> str | None:
    nt = _normalize(target)
    nh = _normalize(hint)
    if not nt:
        return None
    pattern = rf"\b{re.escape(nt)}\b"
    m = re.search(pattern, nh)
    if not m:
        return None
    # Apply the use-vs-mention guard against the original hint. If every
    # word-boundary occurrence of the target in the original is a mention
    # context, the normalized hit must also be a mention — suppress.
    orig_pattern = rf"\b{re.escape(target)}\b"
    orig_matches = list(re.finditer(orig_pattern, hint, re.I))
    if orig_matches and all(
        _looks_like_mention(hint, om.start(), len(om.group(0))) for om in orig_matches
    ):
        return None
    return m.group(0)


def _substring_match(target: str, hint: str) -> str | None:
    t = target.lower()
    if len(t) < 4 or t in SUBSTRING_STOPLIST:
        return None
    h = hint.lower()
    # Iterate occurrences so we can skip mention-context matches.
    start = 0
    while True:
        idx = h.find(t, start)
        if idx < 0:
            return None
        # Apply the same use-vs-mention guard the exact layer uses.
        if not _looks_like_mention(hint, idx, len(t)):
            ctx_start = max(0, idx - 8)
            ctx_end = min(len(hint), idx + len(t) + 8)
            return hint[ctx_start:ctx_end]
        start = idx + 1


def _phonetic_match(hint: str) -> tuple[str, str] | None:
    for name, pat in PHONETIC_PATTERNS:
        m = pat.search(hint)
        if m:
            return name, m.group(0)
    return None


# --- Optional layers (only active if deps installed) ---


@lru_cache(maxsize=1)
def _lemmatizer():
    """Return WordNet lemmatizer or None if nltk/corpus not available."""
    try:
        from nltk.stem import WordNetLemmatizer
        from nltk.corpus import wordnet  # noqa: F401  forces corpus check
        return WordNetLemmatizer()
    except (ImportError, LookupError):
        return None


def _lemma_set(word: str) -> set[str]:
    """All WordNet lemma forms of `word` across n/v/a/r POS, plus the word itself."""
    lemm = _lemmatizer()
    out = {word.lower()}
    if lemm is None:
        return out
    for pos in ("n", "v", "a", "r"):
        out.add(lemm.lemmatize(word.lower(), pos=pos))
    return out


def _lemma_match(target: str, hint: str) -> str | None:
    lemm = _lemmatizer()
    if lemm is None:
        return None
    target_lemmas = _lemma_set(target)
    # Tokenize hint on word boundaries, lemmatize each, check overlap.
    for tok in re.findall(r"\b[a-zA-Z']+\b", hint):
        tl = tok.lower()
        for pos in ("n", "v", "a", "r"):
            if lemm.lemmatize(tl, pos=pos) in target_lemmas:
                # Skip if the original target word — already caught by layer 1
                if tl == target.lower():
                    continue
                return tok
    return None


@lru_cache(maxsize=1024)
def _synonym_set(target: str) -> frozenset[str]:
    try:
        from nltk.corpus import wordnet
    except (ImportError, LookupError):
        return frozenset()
    syns = set()
    for synset in wordnet.synsets(target.lower()):
        for lemma in synset.lemmas():
            name = lemma.name().replace("_", " ").lower()
            if name != target.lower():
                syns.add(name)
    return frozenset(syns)


# Top-of-tree WordNet ancestors and other generic categorical terms that
# match against virtually any hint mentioning a common class. Without this
# filter, "It's a verb" trips on `verb`, "describes a person" trips on
# `person`, "body parts of an animal" trips on `animal` — false positives
# observed in the n=40 matrix on `came`, `hands`, etc. The hypernym layer
# should fire on *informative* parent classes (oak → tree), not universal
# categories that contribute zero signal about the specific target.
_GENERIC_HYPERNYMS: frozenset[str] = frozenset({
    # Unique beginners (true top of WordNet)
    "entity", "physical entity", "abstract entity", "abstraction",
    "object", "physical object", "thing",
    # Person / animal / being
    "person", "individual", "mortal", "somebody", "someone", "soul",
    "human", "human being", "being", "organism",
    "animal", "creature", "fauna", "beast",
    # Action / event / process
    "action", "activity", "act", "deed", "human action", "human activity",
    "process", "event", "happening", "occurrence", "occurrent",
    # Quality / attribute
    "quality", "attribute", "property", "characteristic", "trait",
    "feature", "aspect",
    # State / condition
    "state", "condition", "status",
    # Form / structure
    "form", "shape", "structure",
    # Grouping
    "whole", "unit", "group", "set", "collection", "aggregation",
    # Relation
    "relation", "association", "connection",
    # Communication
    "communication", "content", "message", "signal",
    # Substance / material
    "substance", "matter", "stuff", "material",
    # Quantity
    "measure", "magnitude", "amount", "quantity",
    # Location / space
    "region", "location", "place", "area", "point", "space",
    # Artifact
    "artifact", "artefact", "instrumentality", "instrument",
    # Time
    "time", "time period", "period", "duration",
    # POS labels (surface as hypernyms via WordNet's grammatical layer)
    "verb", "noun", "adjective", "adverb",
})


@lru_cache(maxsize=1024)
def _hypernym_lemmas(target: str, depth: int = 2) -> frozenset[str]:
    """Walk hypernym chain up to `depth` levels; return all lemma names found.

    Catches IS-A leaks (prairie → grassland → plain) that the direct synonym
    layer misses because WordNet treats them as hyponyms, not synonyms.

    Skips top-of-tree generic ancestors (`_GENERIC_HYPERNYMS`) that fire
    against any hint mentioning a common category and produce false positives.
    """
    try:
        from nltk.corpus import wordnet
    except (ImportError, LookupError):
        return frozenset()
    out: set[str] = set()
    frontier = list(wordnet.synsets(target.lower()))
    seen = set()
    for _ in range(depth):
        next_frontier = []
        for ss in frontier:
            if ss.name() in seen:
                continue
            seen.add(ss.name())
            for h in ss.hypernyms() + ss.instance_hypernyms():
                for lemma in h.lemmas():
                    name = lemma.name().replace("_", " ").lower()
                    if (
                        name != target.lower()
                        and len(name) >= 4
                        and name not in _GENERIC_HYPERNYMS
                    ):
                        out.add(name)
                next_frontier.append(h)
        frontier = next_frontier
    return frozenset(out)


def _hypernym_match(target: str, hint: str) -> str | None:
    """Match hypernyms allowing common inflection (plural, -ing, -ed).

    WordNet stores hypernyms in lemma form ("tree"). Hints often use the
    plural ("trees") — without the suffix-tolerant match, oak→trees slips
    through.
    """
    hyps = _hypernym_lemmas(target)
    if not hyps:
        return None
    hint_low = hint.lower()
    for hyp in hyps:
        pattern = rf"\b{re.escape(hyp)}(?:s|es|ing|ed)?\b"
        m = re.search(pattern, hint_low)
        if m:
            return f"{hyp}→{m.group(0)}"
    return None


# Skip these grammatical / lexical-category words when checking gloss overlap —
# they appear in many definitions and would false-positive constantly.
_GLOSS_STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "with",
    "is", "are", "was", "were", "be", "been", "being", "as", "or", "and", "but",
    "not", "no", "any", "some", "all", "that", "this", "these", "those", "it",
    "from", "into", "out", "up", "down", "over", "under", "than", "then",
    # very generic content words
    "thing", "things", "person", "persons", "people", "one", "two", "three",
    "having", "used", "use", "make", "made", "act", "state", "quality",
    "characterized", "characteristic", "kind", "type", "sort", "form", "way",
    "manner", "respect", "aspect", "feature", "part", "member", "class",
    "very", "more", "most", "less", "least", "much", "many", "few",
}


def _gloss_overlap_match(target: str, hint: str, *, min_len: int = 4) -> str | None:
    """Tokenize the target's WordNet gloss; flag if any content word appears in hint.

    Catches paraphrase leaks where the hint uses a word that literally
    appears in the target's dictionary definition (prairie's gloss is
    "a treeless grassy plain"; a hint that says "plains" leaks via gloss
    even though plain isn't a direct synonym).
    """
    defn = _target_definition(target)
    if not defn:
        return None
    hint_low = hint.lower()
    target_low = target.lower()
    # Tokenize the gloss into content words.
    for tok in re.findall(r"\b[a-zA-Z]+\b", defn.lower()):
        if len(tok) < min_len:
            continue
        if tok == target_low:
            continue
        if tok in _GLOSS_STOPWORDS:
            continue
        # Match word-boundary occurrence in hint, allowing common inflection
        # by also checking with optional 's' or 'es' / 'ing' / 'ed'.
        pattern = rf"\b{re.escape(tok)}(?:s|es|ing|ed)?\b"
        m = re.search(pattern, hint_low)
        if m:
            return f"{tok}→{m.group(0)}"
    return None


def _synonym_match(target: str, hint: str) -> str | None:
    syns = _synonym_set(target)
    if not syns:
        return None
    hint_low = hint.lower()
    for syn in syns:
        if len(syn) < 4:
            continue
        if re.search(rf"\b{re.escape(syn)}\b", hint_low):
            return syn
    return None


@lru_cache(maxsize=1)
def _embedder():
    """Return a sentence-transformers model or None if not installed."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except ImportError:
        return None


@lru_cache(maxsize=1024)
def _target_definition(target: str) -> str | None:
    try:
        from nltk.corpus import wordnet
    except (ImportError, LookupError):
        return None
    synsets = wordnet.synsets(target.lower())
    if not synsets:
        return None
    # First sense is typically the most common.
    return synsets[0].definition()


def _definition_match(target: str, hint: str, threshold: float = 0.40) -> tuple[str, float] | None:
    """Detect hints that semantically describe the target's meaning.

    Anchor is "{target}: {gloss}" if a gloss is available, else just the target.
    Calibrated against a small mixed probe: clean hints reach 0.10-0.36 (because
    POS-grammar hints correlate with glosses), strong paraphrase leaks reach
    0.42-0.62. Threshold 0.40 favors precision; subtle paraphrase leaks below
    that rely on the deterministic layers (lemma/synonym/hypernym/gloss_overlap)
    and LLM-as-judge. Re-tune against fixtures/gold_hint_leaks.jsonl once labeled.
    """
    emb = _embedder()
    if emb is None:
        return None
    defn = _target_definition(target)
    anchor = target if not defn else f"{target}: {defn}"
    try:
        from sentence_transformers import util as st_util
        vecs = emb.encode([hint, anchor], convert_to_tensor=True)
        sim = float(st_util.cos_sim(vecs[0], vecs[1]))
    except Exception:
        return None
    if sim >= threshold:
        return anchor, sim
    return None


def detect_leak(target: str, hint: str, *, definition_threshold: float = 0.40) -> LeakResult:
    """Run every available layer and aggregate. `leaked=True` if any layer fires."""
    result = LeakResult(leaked=False)

    if (m := _exact_match(target, hint)) is not None:
        result.add("exact", m)

    if (m := _normalized_match(target, hint)) is not None and "exact" not in result.layers_fired:
        result.add("normalized", m)

    if (m := _substring_match(target, hint)) is not None:
        # Don't double-fire if the substring is the same word already caught.
        if "exact" not in result.layers_fired:
            result.add("substring", m)

    pm = _phonetic_match(hint)
    if pm is not None:
        layer, evidence = pm
        result.add(f"phonetic:{layer}", evidence)

    if (m := _lemma_match(target, hint)) is not None:
        result.add("lemma", m)

    if (m := _synonym_match(target, hint)) is not None:
        result.add("synonym", m)

    if (m := _hypernym_match(target, hint)) is not None:
        result.add("hypernym", m)

    if (m := _gloss_overlap_match(target, hint)) is not None:
        result.add("gloss_overlap", m)

    dm = _definition_match(target, hint, threshold=definition_threshold)
    if dm is not None:
        defn, sim = dm
        result.add("definition", f"sim={sim:.2f} :: {defn}")

    return result


def detector_capabilities() -> dict:
    """Report which optional layers are actually wired up."""
    return {
        "exact": True,
        "normalized": True,
        "substring": True,
        "phonetic": True,
        "lemma": _lemmatizer() is not None,
        "synonym": _lemmatizer() is not None,
        "hypernym": _lemmatizer() is not None,
        "gloss_overlap": _lemmatizer() is not None,
        "definition": _embedder() is not None and _lemmatizer() is not None,
    }
