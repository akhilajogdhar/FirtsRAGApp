"""Verify Ollama is reachable and expected models are pulled."""

from __future__ import annotations

import sys

import httpx

from rag_notes.config import OLLAMA_HOST
from rag_notes.ollama_client import check_models


def main() -> int:
    try:
        with httpx.Client() as client:
            ok, details = check_models(client)
    except httpx.RequestError as e:
        print(f"Could not reach Ollama at {OLLAMA_HOST}: {e}", file=sys.stderr)
        print("", file=sys.stderr)
        print("That usually means the Ollama app is not running (or not installed).", file=sys.stderr)
        print("1) Install from https://ollama.com/download (Windows)", file=sys.stderr)
        print("2) Open 'Ollama' from the Start menu and wait until it is running (system tray).", file=sys.stderr)
        print("3) In a terminal:", file=sys.stderr)
        print("     ollama pull nomic-embed-text", file=sys.stderr)
        print("     ollama pull llama3.2", file=sys.stderr)
        print("4) If `ollama` is not recognized, restart the terminal or add Ollama to PATH.", file=sys.stderr)
        return 1
    print(details)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
