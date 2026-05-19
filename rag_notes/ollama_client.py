from __future__ import annotations

from typing import Any

import httpx

from rag_notes.config import OLLAMA_CHAT_MODEL, OLLAMA_EMBED_MODEL, OLLAMA_HOST


def _base_url() -> str:
    return OLLAMA_HOST.rstrip("/")


def embed_texts(client: httpx.Client, texts: list[str], model: str | None = None) -> list[list[float]]:
    model = model or OLLAMA_EMBED_MODEL
    out: list[list[float]] = []
    for t in texts:
        r = client.post(
            f"{_base_url()}/api/embeddings",
            json={"model": model, "prompt": t},
            timeout=120.0,
        )
        r.raise_for_status()
        data: dict[str, Any] = r.json()
        emb = data.get("embedding")
        if not isinstance(emb, list):
            raise RuntimeError(f"Unexpected embeddings response: {data!r}")
        out.append([float(x) for x in emb])
    return out


def chat(
    client: httpx.Client,
    messages: list[dict[str, str]],
    model: str | None = None,
) -> str:
    model = model or OLLAMA_CHAT_MODEL
    r = client.post(
        f"{_base_url()}/api/chat",
        json={"model": model, "messages": messages, "stream": False},
        timeout=600.0,
    )
    r.raise_for_status()
    data: dict[str, Any] = r.json()
    msg = data.get("message") or {}
    content = msg.get("content")
    if not isinstance(content, str):
        raise RuntimeError(f"Unexpected chat response: {data!r}")
    return content


def check_models(client: httpx.Client) -> tuple[bool, str]:
    r = client.get(f"{_base_url()}/api/tags", timeout=30.0)
    r.raise_for_status()
    data: dict[str, Any] = r.json()
    models = {m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)}
    # Ollama names can be "llama3.2:latest"
    def has(prefix: str) -> bool:
        p = prefix.lower()
        return any(name.lower().startswith(p) for name in models)

    embed_ok = has(OLLAMA_EMBED_MODEL.split(":")[0])
    chat_ok = has(OLLAMA_CHAT_MODEL.split(":")[0])
    lines = [
        f"OLLAMA_HOST={OLLAMA_HOST}",
        f"Looking for embed model prefix: {OLLAMA_EMBED_MODEL!r} -> {'ok' if embed_ok else 'MISSING'}",
        f"Looking for chat model prefix: {OLLAMA_CHAT_MODEL!r} -> {'ok' if chat_ok else 'MISSING'}",
    ]
    ok = embed_ok and chat_ok
    return ok, "\n".join(lines)
