"""Model adapters: one shape for both the local fine-tune and the Gemma reference.

Both endpoints accept OpenAI-compatible chat-completion payloads. The local
inference_server.py at 127.0.0.1:1234 ignores the `model` field; the prod
endpoint at reader.inference-arcade.com requires it. We always send it.

For the Q4 vs bf16 head-to-head, two local adapters are exposed:
    merged_model()  → unquantized bf16 served by inference_server.py at :1234
    ollama_model()  → Q4_K_M GGUF served by Ollama at :11434/v1/chat/completions
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import httpx


MERGED_URL = "http://127.0.0.1:1234/v1/chat/completions"
OLLAMA_URL = "http://127.0.0.1:11434/v1/chat/completions"
GEMMA_URL = "https://reader.inference-arcade.com/api/ai/chat"

GEMMA_MODEL = "google/gemma-3-27b-it"
MERGED_MODEL = "cloze-reader"
OLLAMA_MODEL = "cloze-reader:latest"


_THINK_PAIR = re.compile(r"<think[\s\S]*?</think>", re.I)
_THINK_STRAY = re.compile(r"</?think>", re.I)


def _strip_think(text: str) -> str:
    """Remove `<think>...</think>` blocks so Q4 (Ollama) and bf16 outputs are comparable.

    The merged-model server (`inference_server.py`) strips these server-side;
    Ollama does not. The Workers app does the same strip client-side in
    `_cleanupAIResponse()`, so the eval mirrors production behavior.
    """
    return _THINK_STRAY.sub("", _THINK_PAIR.sub("", text)).strip()


@dataclass
class Completion:
    response: str
    raw_response: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    raw: dict


class ChatModel:
    """Common adapter for any OpenAI-compat chat endpoint."""

    def __init__(self, url: str, model: str, name: str, timeout: float = 120.0):
        self.url = url
        self.model = model
        self.name = name
        self._client = httpx.Client(timeout=timeout)

    def complete(
        self,
        messages: list[dict],
        max_tokens: int = 300,
        temperature: float = 0.5,
        top_p: float = 0.9,
    ) -> Completion:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        t0 = time.perf_counter()
        resp = self._client.post(self.url, json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        data = resp.json()

        raw_text = data["choices"][0]["message"]["content"] or ""
        text = _strip_think(raw_text)
        usage = data.get("usage") or {}
        return Completion(
            response=text,
            raw_response=raw_text,
            latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens", 0) or 0,
            completion_tokens=usage.get("completion_tokens", 0) or 0,
            raw=data,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ChatModel":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def merged_model(timeout: float = 120.0) -> ChatModel:
    """Unquantized bf16 served by inference_server.py."""
    return ChatModel(MERGED_URL, MERGED_MODEL, name="cloze-reader-bf16", timeout=timeout)


def ollama_model(timeout: float = 120.0) -> ChatModel:
    """Q4_K_M GGUF served by Ollama."""
    return ChatModel(OLLAMA_URL, OLLAMA_MODEL, name="cloze-reader-q4_k_m", timeout=timeout)


def gemma_model(timeout: float = 60.0) -> ChatModel:
    return ChatModel(GEMMA_URL, GEMMA_MODEL, name="gemma-3-27b", timeout=timeout)


# Back-compat alias — earlier scaffolding referenced `local_model()`.
local_model = merged_model
