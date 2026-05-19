from __future__ import annotations

from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from rag_notes.config import DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION


def get_collection(chroma_dir: str | None = None, collection_name: str | None = None) -> Collection:
    path = str(chroma_dir or DEFAULT_CHROMA_DIR)
    name = collection_name or DEFAULT_COLLECTION
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def reset_collection(chroma_dir: str | None = None, collection_name: str | None = None) -> Collection:
    path = str(chroma_dir or DEFAULT_CHROMA_DIR)
    name = collection_name or DEFAULT_COLLECTION
    client = chromadb.PersistentClient(path=path)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def add_chunks(
    collection: Collection,
    ids: list[str],
    documents: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict[str, Any]],
) -> None:
    batch = 128
    for i in range(0, len(ids), batch):
        collection.add(
            ids=ids[i : i + batch],
            documents=documents[i : i + batch],
            embeddings=embeddings[i : i + batch],
            metadatas=metadatas[i : i + batch],
        )
