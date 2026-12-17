""" Denna fil extraherar rader ur PDF:en och rensar bort sidhuvud/sidfot och innehållsförteckning
För varje rad sparas vilken sida den kommer från typsnittsstorlek och om raden är fetstil
för att kunna hitta rätt rubriker och punkter i nästa steg. """

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from config import ExtractConfig

BOLD_FLAG = 1 << 4  
TOC_RE = re.compile(r"\.{5,}\s*\d+\s*$")  


@dataclass
class Line:
    text: str
    page: int
    y0: float
    size: float
    bold: bool


def _normalize_for_repeat(text: str) -> str:

    return re.sub(r"\d+", "#", text).strip().lower()


def _raw_lines(doc: pymupdf.Document, cfg: ExtractConfig) -> list[tuple[Line, float]]:

    out = []
    for page_index, page in enumerate(doc):
        page_no = page_index + 1
        if page_no in cfg.skip_pages:
            continue
        height = page.rect.height
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in line["spans"]).strip()

                text = text.rstrip("\u00ad") + ("-" if text.endswith("\u00ad") else "")
                text = text.replace("\u00ad", "").replace("\u200b", "").strip()

                bold_chars = sum(len(s["text"]) for s in spans if s["flags"] & BOLD_FLAG)
                bold = bold_chars >= sum(len(s["text"]) for s in spans) / 2
                size = max(s["size"] for s in spans)
                y0 = line["bbox"][1]
                out.append((Line(text, page_no, y0, round(size, 1), bold), y0 / height))
    return out


def extract_lines(pdf_path: Path, cfg: ExtractConfig) -> tuple[list[Line], list[str]]:


    with pymupdf.open(pdf_path) as doc:
        raw = _raw_lines(doc, cfg)
        n_pages = len(doc) - len(cfg.skip_pages)

    pages_per_text: dict[str, set[int]] = {}
    for line, _ in raw:
        pages_per_text.setdefault(_normalize_for_repeat(line.text), set()).add(line.page)
    repeated = {
        t for t, pages in pages_per_text.items()
        if len(pages) >= 2 and len(pages) / n_pages >= cfg.repeat_ratio
    }

    kept, removed = [], []
    for line, rel_y in raw:
        in_margin = rel_y < cfg.top_margin or rel_y > 1 - cfg.bottom_margin
        is_repeated = _normalize_for_repeat(line.text) in repeated
        is_toc = bool(TOC_RE.search(line.text)) 
        if in_margin or is_repeated or is_toc:
            removed.append(f"s.{line.page}: {line.text}")
        else:
            kept.append(line)
    return kept, removed


def font_size_profile(lines: list[Line]) -> Counter:
    c: Counter = Counter()
    for line in lines:
        c[(line.size, line.bold)] += len(line.text)
    return c
