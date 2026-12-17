"""Embedding-modellen: gör om text till vektorer som går att jämföra.

Modellen körs lokalt och är gratis. Vilken modell som används ställs in i config.py.
"""

from __future__ import annotations

import numpy as np


class SentenceTransformerEmbedder:

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  
        self.name = f"st:{model_name}"
        self._model = SentenceTransformer(model_name)
        self._q = "query: " if "e5" in model_name.lower() else ""
        self._d = "passage: " if "e5" in model_name.lower() else ""

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._model.encode([self._d + t for t in texts], normalize_embeddings=True,
                                  show_progress_bar=len(texts) > 50)

    def encode_query(self, text: str) -> np.ndarray:
        return self._model.encode([self._q + text], normalize_embeddings=True)[0]
