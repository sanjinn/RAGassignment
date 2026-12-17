"""Gemensamma datatyper för RAG-kedjan."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class RetrievedChunk:
    chunk_id: str
    point: int | None
    title: str
    section: str
    page_start: int
    page_end: int
    text: str
    score: float

    @property
    def label(self) -> str:
        pages = (f"s. {self.page_start}" if self.page_start == self.page_end
                 else f"s. {self.page_start}-{self.page_end}")
        if self.point is None:
            return f"{self.title or 'Inledning'} ({pages})"
        title = f": {self.title}" if self.title else ""
        return f"Punkt {self.point}{title} ({pages})"


@dataclass
class Answer:
    question: str
    text: str
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    prompt: str = ""

    @property
    def cited_points(self) -> set[int]:
        """Punktnummer som modellen själv hänvisar till, t.ex. '[Punkt 12]'."""
        return {int(n) for n in re.findall(r"[Pp]unkt\s+(\d+)", self.text)}
