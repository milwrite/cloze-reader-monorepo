"""
Training data generator for cloze-reader fine-tuning.
Harvests examples from the live app endpoint (reader.inference-arcade.com)
for all 4 LLM tasks, saving in ShareGPT chat format.

Usage:
    source unsloth_env/bin/activate
    python generate_training_data.py --task all --count 300
    python generate_training_data.py --task word_selection --count 100
    python generate_training_data.py --task hints --count 100
    python generate_training_data.py --task all --count 300 --delay 1.5
"""

import argparse
import asyncio
import json
import logging
import os
import random
import re
import sys
import time
from pathlib import Path

import httpx


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader — picks up OPENROUTER_API_KEY without external deps."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv()

# ============================================================
# Logging setup
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training_data/generation.log", mode="a"),
    ],
)
log = logging.getLogger("datagen")

# ============================================================
# Constants matching the cloze-reader app (aiService.js)
# ============================================================

# Defaults — overridden by --local flag
API_URL = "https://reader.inference-arcade.com/api/ai/chat"
MODEL = "google/gemma-3-27b-it"
RATE_LIMIT_DELAY = 2.0  # seconds between requests
CONCURRENCY = 1          # parallel requests (increase for local)

OUTPUT_DIR = Path("training_data")
OUTPUT_DIR.mkdir(exist_ok=True)

# Difficulty configurations matching aiService.js
DIFFICULTY_CONFIGS = {
    1: {"label": "easy", "length": "4-12 letters", "blanks": 1},
    2: {"label": "easy", "length": "4-12 letters", "blanks": 1},
    3: {"label": "medium", "length": "4-12 letters", "blanks": 1},
    4: {"label": "medium", "length": "4-12 letters", "blanks": 1},
    5: {"label": "challenging", "length": "4-14 letters", "blanks": 1},
    6: {"label": "easy", "length": "4-12 letters", "blanks": 2},
    7: {"label": "medium", "length": "4-12 letters", "blanks": 2},
    8: {"label": "challenging", "length": "4-14 letters", "blanks": 2},
    9: {"label": "challenging", "length": "4-14 letters", "blanks": 2},
    10: {"label": "challenging", "length": "4-14 letters", "blanks": 3},
}

HINT_TYPES = ["part_of_speech", "sentence_role", "word_category", "synonym"]

# Sample books for batch processing (representative of Project Gutenberg)
SAMPLE_BOOKS = [
    {"title": "Pride and Prejudice", "author": "Jane Austen"},
    {"title": "Moby Dick", "author": "Herman Melville"},
    {"title": "Great Expectations", "author": "Charles Dickens"},
    {"title": "Jane Eyre", "author": "Charlotte Bronte"},
    {"title": "The Adventures of Tom Sawyer", "author": "Mark Twain"},
    {"title": "Wuthering Heights", "author": "Emily Bronte"},
    {"title": "The Picture of Dorian Gray", "author": "Oscar Wilde"},
    {"title": "Frankenstein", "author": "Mary Shelley"},
    {"title": "Dracula", "author": "Bram Stoker"},
    {"title": "The War of the Worlds", "author": "H.G. Wells"},
    {"title": "A Tale of Two Cities", "author": "Charles Dickens"},
    {"title": "The Scarlet Letter", "author": "Nathaniel Hawthorne"},
    {"title": "Little Women", "author": "Louisa May Alcott"},
    {"title": "The Count of Monte Cristo", "author": "Alexandre Dumas"},
    {"title": "Anna Karenina", "author": "Leo Tolstoy"},
]


# ============================================================
# Passage sourcing from manu/project_gutenberg (61k English books)
# ============================================================

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_DATASET = "manu/project_gutenberg"
HF_SPLIT = "en"
HF_TOTAL_ROWS = 61340  # English split size
HF_BATCH_SIZE = 100     # Max rows per API call


def _strip_gutenberg_boilerplate(text: str) -> str:
    """Remove Project Gutenberg header and footer."""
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
    """Extract title and author from Gutenberg header lines."""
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


def _extract_passages_from_text(text: str, title: str, author: str,
                                 max_passages: int = 3) -> list[dict]:
    """Extract a few 400-600 word passages spread through a book."""
    body = _strip_gutenberg_boilerplate(text)
    words = body.split()
    if len(words) < 500:
        return []

    passages = []
    step = max(1, (len(words) - 500) // (max_passages + 1))
    for i in range(max_passages):
        start = min(step * (i + 1), len(words) - 500)
        chunk = " ".join(words[start:start + 500])
        if _passage_quality_ok(chunk):
            passages.append({"text": chunk, "title": title, "author": author})
    return passages


def _fetch_hf_batch(offset: int, length: int = HF_BATCH_SIZE) -> list[dict]:
    """Fetch a batch of rows from the HF datasets server."""
    try:
        resp = httpx.get(
            HF_ROWS_API,
            params={
                "dataset": HF_DATASET,
                "config": "default",
                "split": HF_SPLIT,
                "offset": offset,
                "length": length,
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        return [r["row"] for r in resp.json().get("rows", [])]
    except Exception as e:
        log.warning(f"HF batch fetch failed at offset {offset}: {e}")
        return []


def load_passages(count: int) -> list[dict]:
    """Load diverse passages from 61k English books via HF datasets API.

    Fetches batches of 100 books at random offsets across the full dataset,
    extracts 1-3 passages per book, deduplicates by book ID.
    """
    log.info(f"Loading passages from manu/project_gutenberg ({HF_TOTAL_ROWS:,} English books)")
    log.info(f"  Target: {count} passages")

    passages = []
    seen_ids: set[str] = set()

    # How many batches do we need? ~1-3 passages per book, 100 books per batch.
    # Aim for 2x headroom to account for quality filtering.
    books_needed = count  # ~1 usable passage per book on average after filtering
    batches_needed = max(1, (books_needed // HF_BATCH_SIZE) + 1)

    # Pick random offsets spread across the dataset
    offsets = sorted(random.sample(range(0, HF_TOTAL_ROWS - HF_BATCH_SIZE, HF_BATCH_SIZE),
                                   min(batches_needed * 2, HF_TOTAL_ROWS // HF_BATCH_SIZE)))
    random.shuffle(offsets)

    for batch_num, offset in enumerate(offsets):
        if len(passages) >= count:
            break

        log.info(f"  Batch {batch_num + 1}/{len(offsets)}: offset {offset} "
                 f"({len(passages)}/{count} passages, {len(seen_ids)} unique books)")

        rows = _fetch_hf_batch(offset)
        if not rows:
            continue

        for row in rows:
            if len(passages) >= count:
                break

            book_id = row.get("id", "")
            if book_id in seen_ids:
                continue
            seen_ids.add(book_id)

            text = row.get("text", "")
            if not text or len(text) < 2000:
                continue

            title, author = _extract_title_author(text)
            # Max 2 passages per book for diversity
            book_passages = _extract_passages_from_text(text, title, author, max_passages=2)
            passages.extend(book_passages)

    log.info(f"Loaded {len(passages)} passages from {len(seen_ids)} unique books")
    if len(passages) < count:
        log.warning(f"Got {len(passages)}/{count} — try increasing count or rerunning")
    return passages[:count]


def _passage_quality_ok(text: str) -> bool:
    """Basic quality filter matching cloze-reader's content filtering."""
    caps = sum(1 for c in text if c.isupper())
    if len(text) > 0 and caps / len(text) > 0.12:
        return False
    nums = sum(1 for c in text if c.isdigit())
    if len(text) > 0 and nums / len(text) > 0.03:
        return False
    if "***" in text or "___" in text or "===" in text:
        return False
    if text.count("|") > 3:
        return False
    if re.search(r"CHAPTER|CONTENTS|VOLUME|TABLE OF", text, re.IGNORECASE):
        return False
    return True


def _fallback_passages(count: int) -> list[dict]:
    """Provide a small set of built-in passages if downloads fail."""
    samples = [
        {
            "text": (
                "It is a truth universally acknowledged, that a single man in possession of a good "
                "fortune must be in want of a wife. However little known the feelings or views of such "
                "a man may be on his first entering a neighbourhood, this truth is so well fixed in the "
                "minds of the surrounding families, that he is considered as the rightful property of "
                "some one or other of their daughters. My dear Mr. Bennet, said his lady to him one day, "
                "have you heard that Netherfield Park is let at last? Mr. Bennet replied that he had not. "
                "But it is, returned she; for Mrs. Long has just been here, and she told me all about it. "
                "Mr. Bennet made no answer. Do not you want to know who has taken it? cried his wife "
                "impatiently. You want to tell me, and I have no objection to hearing it. This was "
                "invitation enough. Why, my dear, you must know, Mrs. Long says that Netherfield is "
                "taken by a young man of large fortune from the north of England; that he came down on "
                "Monday in a chaise and four to see the place, and was so much delighted with it that "
                "he agreed with Mr. Morris immediately; that he is to take possession before Michaelmas, "
                "and some of his servants are to be in the house by the end of next week."
            ),
            "title": "Pride and Prejudice",
            "author": "Jane Austen",
        },
        {
            "text": (
                "Call me Ishmael. Some years ago, never mind how long precisely, having little or no "
                "money in my purse, and nothing particular to interest me on shore, I thought I would "
                "sail about a little and see the watery part of the world. It is a way I have of driving "
                "off the spleen and regulating the circulation. Whenever I find myself growing grim about "
                "the mouth; whenever it is a damp, drizzly November in my soul; whenever I find myself "
                "involuntarily pausing before coffin warehouses, and bringing up the rear of every funeral "
                "I meet; and especially whenever my hypos get such an upper hand of me, that it requires "
                "a strong moral principle to prevent me from deliberately stepping into the street, and "
                "methodically knocking people's hats off, then, I account it high time to get to sea as "
                "soon as I can. This is my substitute for pistol and ball. With a philosophical flourish "
                "Cato throws himself upon his sword; I quietly take to the ship. There is nothing "
                "surprising in this. If they but knew it, almost all men in their degree, some time or "
                "other, cherish very nearly the same feelings towards the ocean with me."
            ),
            "title": "Moby Dick",
            "author": "Herman Melville",
        },
    ]
    return (samples * ((count // len(samples)) + 1))[:count]


# ============================================================
# API call helpers
# ============================================================

# Global semaphore — set in main() based on --concurrency
_sem: asyncio.Semaphore | None = None


async def call_api(client: httpx.AsyncClient, messages: list, max_tokens: int = 200,
                   temperature: float = 0.5, retries: int = 3) -> str | None:
    """Call the LLM endpoint (remote, local Ollama, or Google AI Studio) with retries."""
    is_ollama = "11434" in API_URL
    if is_ollama:
        payload = {
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
    else:
        payload = {
            "model": MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {"type": "text"},
        }

    is_openrouter = "openrouter.ai" in API_URL
    is_gemini_direct = "generativelanguage.googleapis.com" in API_URL
    headers = {}
    if is_openrouter:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            log.error("OpenRouter mode requires OPENROUTER_API_KEY in env (.env or shell)")
            return None
        headers["Authorization"] = f"Bearer {key}"
        # OpenRouter recommends an HTTP-Referer / X-Title for analytics — harmless.
        headers["HTTP-Referer"] = "https://cloze-reader.cuny.qzz.io"
        headers["X-Title"] = "cloze-reader-finetune"
    elif is_gemini_direct:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            log.error("Gemini direct mode requires GEMINI_API_KEY (or GOOGLE_API_KEY) in env")
            return None
        headers["Authorization"] = f"Bearer {key}"

    sem = _sem or asyncio.Semaphore(1)

    async with sem:
        for attempt in range(1, retries + 1):
            try:
                resp = await client.post(API_URL, json=payload, timeout=300.0, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                if data.get("error"):
                    log.warning(f"API error: {data['error']}")
                    if attempt < retries:
                        await asyncio.sleep(min(RATE_LIMIT_DELAY, 1) * attempt)
                        continue
                    return None

                # Extract content — Ollama native vs OpenAI format
                if is_ollama:
                    content = data.get("message", {}).get("content", "")
                else:
                    msg = data.get("choices", [{}])[0].get("message", {})
                    content = msg.get("content") or msg.get("reasoning") or ""

                if content:
                    # Strip thinking tags from qwen3 models
                    clean = re.sub(r'<think>[\s\S]*?</think>\s*', '', content).strip()
                    return clean if clean else content.strip()
                log.warning(f"Empty content (attempt {attempt})")
            except httpx.HTTPStatusError as e:
                log.warning(f"HTTP {e.response.status_code} (attempt {attempt}/{retries})")
                if e.response.status_code == 429:
                    await asyncio.sleep(RATE_LIMIT_DELAY * attempt * 2)
                elif e.response.status_code >= 500:
                    await asyncio.sleep(min(RATE_LIMIT_DELAY, 1) * attempt)
                else:
                    return None
            except (httpx.RequestError, httpx.TimeoutException) as e:
                log.warning(f"Request error (attempt {attempt}/{retries}): {e}")
                await asyncio.sleep(min(RATE_LIMIT_DELAY, 1) * attempt)
            except Exception as e:
                log.error(f"Unexpected error (attempt {attempt}/{retries}): {e}")
                if attempt < retries:
                    await asyncio.sleep(min(RATE_LIMIT_DELAY, 1) * attempt)

        if RATE_LIMIT_DELAY > 0:
            await asyncio.sleep(RATE_LIMIT_DELAY)
    return None


def append_example(example: dict, filename: str):
    """Append a single example to a JSONL file (incremental saving)."""
    path = OUTPUT_DIR / filename
    with open(path, "a") as f:
        f.write(json.dumps(example, ensure_ascii=False) + "\n")


def count_existing(filename: str) -> int:
    """Count existing lines in a JSONL file (for resume support)."""
    path = OUTPUT_DIR / filename
    if not path.exists():
        return 0
    with open(path) as f:
        return sum(1 for _ in f)


# ============================================================
# Task 1: Word Selection (single passage)
# ============================================================

async def generate_word_selection(client: httpx.AsyncClient, passages: list[dict],
                                   count: int) -> list[dict]:
    """Generate word selection training examples."""
    existing = count_existing("word_selection_raw.jsonl")
    if existing > 0:
        log.info(f"Resuming word_selection: {existing} examples already exist")

    log.info(f"=== Task 1: Word Selection (target: {count}, starting from {existing}) ===")
    examples = []
    levels = list(DIFFICULTY_CONFIGS.keys())
    errors = 0

    for i in range(existing, min(count, len(passages))):
        passage = passages[i % len(passages)]
        level = random.choice(levels)
        cfg = DIFFICULTY_CONFIGS[level]
        blanks = cfg["blanks"]

        system_msg = "Select words for a cloze exercise. Return ONLY a JSON array of words, nothing else."
        user_msg = (
            f'Select {blanks} {cfg["label"]} words ({cfg["length"]}) from this passage.\n\n'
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
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        response = await call_api(client, messages, max_tokens=200, temperature=0.5)
        if response:
            example = {
                "conversations": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": response},
                ],
                "task": "word_selection",
                "level": level,
                "metadata": {"title": passage["title"], "author": passage["author"]},
            }
            examples.append(example)
            append_example(example, "word_selection_raw.jsonl")
            append_example(example, "all_raw.jsonl")
            log.info(f"  word_selection [{existing + len(examples)}/{count}] L{level} "
                     f"({passage['title'][:20]}): {response[:60]}")
        else:
            errors += 1
            log.warning(f"  word_selection [{i+1}] FAILED ({passage['title'][:30]})")

        await asyncio.sleep(RATE_LIMIT_DELAY)

    log.info(f"Word selection complete: {len(examples)} new, {errors} errors, "
             f"{existing + len(examples)} total")
    return examples


# ============================================================
# Task 2: Batch Word Selection (two passages)
# ============================================================

async def generate_batch_selection(client: httpx.AsyncClient, passages: list[dict],
                                    count: int) -> list[dict]:
    """Generate batch word selection training examples."""
    existing = count_existing("batch_selection_raw.jsonl")
    if existing > 0:
        log.info(f"Resuming batch_selection: {existing} examples already exist")

    log.info(f"=== Task 2: Batch Word Selection (target: {count}, starting from {existing}) ===")
    examples = []
    levels = list(DIFFICULTY_CONFIGS.keys())
    errors = 0

    for i in range(existing, min(count, len(passages) // 2)):
        idx1 = (i * 2) % len(passages)
        idx2 = (i * 2 + 1) % len(passages)
        p1, p2 = passages[idx1], passages[idx2]
        level = random.choice(levels)
        cfg = DIFFICULTY_CONFIGS[level]
        blanks = cfg["blanks"]
        book1 = {"title": p1["title"], "author": p1["author"]}
        book2 = {"title": p2["title"], "author": p2["author"]}

        system_msg = "Process passages for cloze exercises. Return ONLY a JSON object."
        user_msg = (
            f'Select {blanks} {cfg["label"]} words ({cfg["length"]}) from each passage.\n\n'
            f"CRITICAL RULES:\n"
            f"- ONLY select lowercase words (no capitalized words, no proper nouns)\n"
            f"- ONLY select words from the MIDDLE or END of each passage (skip the first ~10 words)\n"
            f'- Words must be {cfg["length"]}\n'
            f'- AVOID compound words like "courthouse" or "steamboat" - choose single, verifiable words with semantic inbetweenness\n'
            f"- AVOID indexes, tables of contents, and capitalized content\n\n"
            f'Passage 1 ("{book1["title"]}" by {book1["author"]}):\n{p1["text"]}\n\n'
            f'Passage 2 ("{book2["title"]}" by {book2["author"]}):\n{p2["text"]}\n\n'
            f'Return JSON: {{"passage1": {{"words": [{blanks} words], "context": "one sentence about book"}}, '
            f'"passage2": {{"words": [{blanks} words], "context": "one sentence about book"}}}}'
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        response = await call_api(client, messages, max_tokens=800, temperature=0.5)
        if response:
            example = {
                "conversations": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": response},
                ],
                "task": "batch_selection",
                "level": level,
                "metadata": {"book1": book1, "book2": book2},
            }
            examples.append(example)
            append_example(example, "batch_selection_raw.jsonl")
            append_example(example, "all_raw.jsonl")
            log.info(f"  batch_selection [{existing + len(examples)}/{count}] L{level}: {response[:60]}")
        else:
            errors += 1
            log.warning(f"  batch_selection [{i+1}] FAILED")

        await asyncio.sleep(RATE_LIMIT_DELAY)

    log.info(f"Batch selection complete: {len(examples)} new, {errors} errors, "
             f"{existing + len(examples)} total")
    return examples


# ============================================================
# Task 3: Contextual Hints
# ============================================================

def _extract_sentence_with_word(passage: str, word: str) -> str:
    """Find a sentence containing the word."""
    sentences = re.split(r'(?<=[.!?])\s+', passage)
    for sent in sentences:
        if re.search(rf'\b{re.escape(word)}\b', sent, re.IGNORECASE):
            return sent
    return sentences[len(sentences) // 2] if sentences else passage[:200]


def _find_target_words(passage: str) -> list[str]:
    """Find lowercase content words from middle/end of passage for hint generation."""
    words = passage.split()
    candidates = []
    stop_words = frozenset([
        "from", "to", "and", "the", "that", "this", "with", "have", "been",
        "were", "they", "their", "which", "would", "could", "should", "about",
        "there", "where", "after", "before", "other", "first", "being", "into",
        "more", "than", "them", "then", "when", "what", "your", "some", "also",
        "each", "only", "very", "much", "just", "over", "such", "most",
    ])
    for i, w in enumerate(words):
        if i < 10:
            continue
        clean = re.sub(r'[^\w]', '', w)
        if not clean or clean[0].isupper():
            continue
        if len(clean) < 4 or len(clean) > 14:
            continue
        if clean.lower() in stop_words:
            continue
        candidates.append(clean.lower())
    return list(set(candidates))


async def generate_hints(client: httpx.AsyncClient, passages: list[dict],
                          count: int) -> list[dict]:
    """Generate contextual hint training examples across all 4 hint types."""
    existing = count_existing("hints_raw.jsonl")
    if existing > 0:
        log.info(f"Resuming hints: {existing} examples already exist")

    log.info(f"=== Task 3: Contextual Hints (target: {count}, starting from {existing}) ===")
    examples = []
    per_type = count // len(HINT_TYPES)
    errors = 0

    system_msg = "You are a helpful assistant that provides hints for word puzzles. Never reveal the answer word directly."

    for hint_type in HINT_TYPES:
        type_count = 0
        passage_idx = 0
        type_errors = 0

        log.info(f"  Starting hint type: {hint_type} (target: {per_type})")

        while type_count < per_type and passage_idx < len(passages):
            passage = passages[passage_idx]
            passage_idx += 1

            target_words = _find_target_words(passage["text"])
            if not target_words:
                continue

            word = random.choice(target_words)
            sentence = _extract_sentence_with_word(passage["text"], word)
            sentence_with_blank = re.sub(
                rf'\b{re.escape(word)}\b', '____', sentence, count=1, flags=re.IGNORECASE
            )

            year = random.choice([None, "1847", "1851", "1859", "1813", "1818", "1897"])
            year_prefix = f'Published in {year}, ' if year else ''
            base_context = f'{year_prefix}from "{passage["title"]}" by {passage["author"]}: "{sentence_with_blank}"'
            safety_rule = f'Important: The hidden word is "{word}". Never say this word directly - use "it," "this word," or "the word" instead.'

            prompts = {
                "part_of_speech": (
                    f'{base_context}\n\n{safety_rule}\n\n'
                    f'Identify the part of speech and share one interesting grammar tip about this type of word. '
                    f'Keep it conversational and under 25 words.\n'
                    f'Example: "It\'s a verb! These words show action or states of being, like \'run\' or \'exist\'."'
                ),
                "sentence_role": (
                    f'{base_context}\n\n{safety_rule}\n\n'
                    f'Explain what role this word plays in the sentence - what\'s its job here? '
                    f'Be specific to THIS sentence. Keep it under 20 words and conversational.\n'
                    f'Example: "Here it connects two ideas, showing how one thing relates to another."'
                ),
                "word_category": (
                    f'{base_context}\n\n{safety_rule}\n\n'
                    f'What general category does this word belong to? Think broadly - is it about people, '
                    f'things, actions, qualities, feelings, places, or ideas? Explain briefly in under 20 words.\n'
                    f'Example: "This word fits in the \'qualities\' category - it describes how something looks or feels."'
                ),
                "synonym": (
                    f'{base_context}\n\n{safety_rule}\n\n'
                    f'Suggest a word that could replace it in this sentence. Pick something simple and explain '
                    f'why it works. Under 15 words.\n'
                    f'Example: "You could use \'bright\' here - it captures the same feeling of intensity."'
                ),
            }

            user_msg = prompts[hint_type]
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]

            response = await call_api(client, messages, max_tokens=150, temperature=0.7)
            if response:
                example = {
                    "conversations": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": response},
                    ],
                    "task": "hint",
                    "hint_type": hint_type,
                    "metadata": {
                        "target_word": word,
                        "title": passage["title"],
                        "author": passage["author"],
                    },
                }
                examples.append(example)
                append_example(example, "hints_raw.jsonl")
                append_example(example, "all_raw.jsonl")
                type_count += 1
                log.info(f"  hint/{hint_type} [{existing + len(examples)}/{count}] "
                         f"'{word}': {response[:60]}")
            else:
                type_errors += 1
                errors += 1
                log.warning(f"  hint/{hint_type} FAILED for word '{word}'")

            await asyncio.sleep(RATE_LIMIT_DELAY)

        log.info(f"  {hint_type} done: {type_count} generated, {type_errors} errors")

    log.info(f"Hints complete: {len(examples)} new, {errors} errors, "
             f"{existing + len(examples)} total")
    return examples


# ============================================================
# Task 4: Literary Contextualization
# ============================================================

async def generate_contextualization(client: httpx.AsyncClient, passages: list[dict],
                                      count: int) -> list[dict]:
    """Generate literary contextualization training examples."""
    existing = count_existing("contextualization_raw.jsonl")
    if existing > 0:
        log.info(f"Resuming contextualization: {existing} examples already exist")

    log.info(f"=== Task 4: Literary Contextualization (target: {count}, starting from {existing}) ===")
    examples = []
    errors = 0

    system_msg = (
        "Provide a single contextual insight about the passage: historical context, "
        "literary technique, thematic observation, or relevant fact. Be specific and direct. "
        "Maximum 25 words. Do not use dashes or em-dashes. Output ONLY the insight itself "
        "with no preamble, acknowledgments, or meta-commentary."
    )

    for i in range(existing, min(count, len(passages))):
        passage = passages[i % len(passages)]
        user_msg = f'From "{passage["title"]}" by {passage["author"]}:\n\n{passage["text"]}'

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        response = await call_api(client, messages, max_tokens=150, temperature=0.7)
        if response:
            example = {
                "conversations": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": response},
                ],
                "task": "contextualization",
                "metadata": {"title": passage["title"], "author": passage["author"]},
            }
            examples.append(example)
            append_example(example, "contextualization_raw.jsonl")
            append_example(example, "all_raw.jsonl")
            log.info(f"  context [{existing + len(examples)}/{count}] "
                     f"({passage['title'][:20]}): {response[:60]}")
        else:
            errors += 1
            log.warning(f"  context [{i+1}] FAILED ({passage['title'][:30]})")

        await asyncio.sleep(RATE_LIMIT_DELAY)

    log.info(f"Contextualization complete: {len(examples)} new, {errors} errors, "
             f"{existing + len(examples)} total")
    return examples


# ============================================================
# Main
# ============================================================

async def main():
    parser = argparse.ArgumentParser(description="Generate training data for cloze-reader fine-tuning")
    parser.add_argument("--task", choices=["all", "word_selection", "batch_selection", "hints", "contextualization"],
                        default="all", help="Which task(s) to generate data for")
    parser.add_argument("--count", type=int, default=300,
                        help="Number of examples per task (default: 300)")
    parser.add_argument("--delay", type=float, default=None,
                        help="Seconds between API requests (default: 2.0 remote, 0 local)")
    parser.add_argument("--local", action="store_true",
                        help="Use local Ollama instead of remote API (fast, no rate limit)")
    parser.add_argument("--gemini", action="store_true",
                        help="Use Gemini 3.1 Flash Lite via OpenRouter (default) "
                             "or direct AI Studio with --gemini-direct")
    parser.add_argument("--gemini-direct", action="store_true",
                        help="With --gemini, hit Google AI Studio directly instead of OpenRouter "
                             "(requires GEMINI_API_KEY)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output directory (default: training_data/). Use this "
                             "to keep new-teacher data separate, e.g. training_data/gemini/.")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name (default: google/gemma-3-27b-it remote, qwen3.5:2b local)")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="Parallel requests (default: 1 remote, 4 local)")
    args = parser.parse_args()

    global API_URL, MODEL, RATE_LIMIT_DELAY, CONCURRENCY, _sem, OUTPUT_DIR

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.gemini:
        # Default route: OpenRouter (user already has OPENROUTER_API_KEY in .env).
        # `--gemini-direct` skips OpenRouter and hits Google AI Studio directly.
        if args.gemini_direct:
            API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            MODEL = args.model or "gemini-3.1-flash-lite-preview"
        else:
            API_URL = "https://openrouter.ai/api/v1/chat/completions"
            MODEL = args.model or "google/gemini-3.1-flash-lite-preview"
        RATE_LIMIT_DELAY = args.delay if args.delay is not None else 0.1
        CONCURRENCY = args.concurrency or 4
    elif args.local:
        API_URL = "http://localhost:11434/api/chat"
        MODEL = args.model or "qwen3.5:2b"
        RATE_LIMIT_DELAY = args.delay if args.delay is not None else 0
        CONCURRENCY = args.concurrency or 1  # Ollama serializes GPU anyway
    else:
        API_URL = "https://reader.inference-arcade.com/api/ai/chat"
        MODEL = args.model or "google/gemma-3-27b-it"
        RATE_LIMIT_DELAY = args.delay if args.delay is not None else 2.0
        CONCURRENCY = args.concurrency or 1

    _sem = asyncio.Semaphore(CONCURRENCY)

    start_time = time.time()
    log.info("=" * 60)
    log.info(f"Training data generation started")
    log.info(f"  Mode: {'LOCAL' if args.local else 'REMOTE'}")
    log.info(f"  Task: {args.task}, Count: {args.count}/task")
    log.info(f"  API: {API_URL}")
    log.info(f"  Model: {MODEL}")
    log.info(f"  Concurrency: {CONCURRENCY}, Delay: {RATE_LIMIT_DELAY}s")
    log.info(f"  Output: {OUTPUT_DIR}/")

    total_calls = args.count * (4 if args.task == "all" else 1)
    if RATE_LIMIT_DELAY > 0:
        est_minutes = total_calls * RATE_LIMIT_DELAY / 60 / CONCURRENCY
        log.info(f"  Estimated time: ~{est_minutes:.0f} minutes ({total_calls} API calls)")
    else:
        log.info(f"  Total API calls: {total_calls} (local, speed depends on GPU)")
    log.info("=" * 60)

    # Load passages (need ~2x count for batch which uses pairs)
    needed = args.count * 2 if args.task in ("all", "batch_selection") else args.count
    passages = load_passages(needed)

    if not passages:
        log.error("Could not load any passages. Exiting.")
        return

    random.shuffle(passages)

    # Clear all_raw.jsonl at start (task-specific files may have resume data)
    all_raw_path = OUTPUT_DIR / "all_raw.jsonl"
    if all_raw_path.exists():
        all_raw_path.unlink()

    async with httpx.AsyncClient() as client:
        all_examples = []

        if args.task in ("all", "word_selection"):
            examples = await generate_word_selection(client, passages, args.count)
            all_examples.extend(examples)

        if args.task in ("all", "batch_selection"):
            examples = await generate_batch_selection(client, passages, args.count)
            all_examples.extend(examples)

        if args.task in ("all", "hints"):
            examples = await generate_hints(client, passages, args.count)
            all_examples.extend(examples)

        if args.task in ("all", "contextualization"):
            examples = await generate_contextualization(client, passages, args.count)
            all_examples.extend(examples)

    elapsed = time.time() - start_time
    elapsed_min = elapsed / 60

    # Save summary
    summary = {
        "total": len(all_examples),
        "by_task": {},
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_minutes": round(elapsed_min, 1),
        "model": MODEL,
        "api_url": API_URL,
        "mode": "local" if args.local else "remote",
    }
    for ex in all_examples:
        task = ex.get("task", "unknown")
        summary["by_task"][task] = summary["by_task"].get(task, 0) + 1
    with open(OUTPUT_DIR / "generation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("=" * 60)
    log.info(f"DONE in {elapsed_min:.1f} minutes")
    log.info(f"Total examples: {len(all_examples)}")
    for task, n in summary["by_task"].items():
        log.info(f"  {task}: {n}")
    log.info(f"Output: {OUTPUT_DIR}/all_raw.jsonl")
    log.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
