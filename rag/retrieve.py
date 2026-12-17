""" Denna fil söker fram de chunks som passar bäst till frågan
Frågan görs om till tal och jämförs med alla chunks och de mest lika skickas vidare till Haiku """

from __future__ import annotations

import numpy as np

from rag.embeddings import SentenceTransformerEmbedder
from rag.index import Index, _normalize
from rag.types import RetrievedChunk


def retrieve(query: str, index: Index, embedder: SentenceTransformerEmbedder,
             top_k: int = 4, min_score: float = 0.0) -> list[RetrievedChunk]:
    q = _normalize(embedder.encode_query(query))
    scores = index.vectors @ q                      
    order = np.argsort(-scores)[:top_k]
    results = []
    for i in order:
        if scores[i] < min_score:
            continue
        c = index.chunks[i]
        results.append(RetrievedChunk(
            chunk_id=c["chunk_id"], point=c["point"], title=c["title"], section=c["section"],
            page_start=c["page_start"], page_end=c["page_end"], text=c["text"],
            score=float(scores[i]),
        ))
    return results
