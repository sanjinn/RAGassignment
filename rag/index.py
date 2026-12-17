"""
 Denna fil ser till att varje chunk har sina tal och sparar dem så 
 att de inte behöver räknas om varje gång man startar chatten.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag.embeddings import SentenceTransformerEmbedder


@dataclass
class Index:
    chunks: list[dict]
    vectors: np.ndarray 


def load_chunks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


def load_or_build_index(chunks: list[dict], embedder: SentenceTransformerEmbedder,
                        cache_dir: Path) -> Index:
    texts = [c["embed_text"] for c in chunks]

    key = hashlib.sha256((embedder.name + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    cache_file = cache_dir / f"vectors_{key}.npy"

    if cache_file.exists():
        return Index(chunks, np.load(cache_file))

    vectors = _normalize(embedder.encode_documents(texts))
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_file, vectors)
    return Index(chunks, vectors)
