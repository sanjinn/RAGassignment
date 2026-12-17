"""Centrala, ändringsbara parametrar för hela pipelinen.

Allt som påverkar resultatet ligger här, så att det kan ändras
utan att resten av koden berörs.
"""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
OVERRIDES_DIR = DATA_DIR / "overrides"


@dataclass
class ExtractConfig:
    top_margin: float = 0.06
    bottom_margin: float = 0.03
    repeat_ratio: float = 0.5
    skip_pages: tuple[int, ...] = ()


@dataclass
class ChunkConfig:
    expected_max_point: int = 138
    max_point_jump: int = 1
    max_chars: int = 1800
    overlap_chars: int = 200
    max_heading_chars: int = 90
    h1_min_delta: float = 5.0
    h2_min_delta: float = 1.0


@dataclass
class RagConfig:
    embedding_model: str = "intfloat/multilingual-e5-small"
    top_k: int = 4
    min_score: float = 0.0
    llm_provider: str = "anthropic"
    llm_model: str = "claude-haiku-5-5"
    anthropic_effort: str = "low"
    max_tokens: int = 2000


@dataclass
class Config:
    document_id: str = "S9173_26-07"
    document_title: str = "Folksam Bilförsäkring, försäkringsvillkor S9173 26-07"
    valid_from: str = "2026-07-01"
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    rag: RagConfig = field(default_factory=RagConfig)


DEFAULT_CONFIG = Config()
