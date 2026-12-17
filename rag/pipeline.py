"""Kopplar ihop retrieval och generering. Gränssnittet i app/ använder bara denna."""

from __future__ import annotations
from pathlib import Path
from config import DEFAULT_CONFIG, INDEX_DIR, PROCESSED_DIR, RagConfig
from rag.embeddings import SentenceTransformerEmbedder
from rag.generate import LLM, SYSTEM_PROMPT, build_user_prompt, make_llm
from rag.index import Index, load_chunks, load_or_build_index
from rag.retrieve import retrieve
from rag.types import Answer


class RAGPipeline:
    def __init__(self, index: Index, embedder: SentenceTransformerEmbedder,
                 llm: LLM, cfg: RagConfig):
        self.index, self.embedder, self.llm, self.cfg = index, embedder, llm, cfg

    @classmethod
    def from_chunks_file(cls, chunks_path: Path = PROCESSED_DIR / "chunks.jsonl",
                         cfg: RagConfig | None = None, llm: LLM | None = None) -> "RAGPipeline":
        cfg = cfg or DEFAULT_CONFIG.rag
        embedder = SentenceTransformerEmbedder(cfg.embedding_model)
        index = load_or_build_index(load_chunks(chunks_path), embedder, INDEX_DIR)
        return cls(index, embedder, llm or make_llm(cfg), cfg)

    def retrieve(self, question: str):
        search_text = question
        if "krock" in question.lower():
            search_text += " trafikolycka anmäla skada trafikförsäkring vagnskadeförsäkring"
        return retrieve(search_text, self.index, self.embedder, self.cfg.top_k, self.cfg.min_score)

    def ask(self, question: str) -> Answer:
        chunks = self.retrieve(question)
        user_prompt = build_user_prompt(question, chunks)
        # Hoppa över LLM-anropet om inget relevant hittades: billigare och ingen risk för påhitt.
        if not chunks:
            text = "Jag hittar inget om det i försäkringsvillkoren."
        else:
            text = self.llm.complete(SYSTEM_PROMPT, user_prompt).strip()
        return Answer(question=question, text=text, retrieved=chunks, prompt=user_prompt)
