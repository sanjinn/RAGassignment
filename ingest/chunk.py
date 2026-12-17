"""
  Denna fil tar raderna från extract.py och delar upp dem i chunks, ungefär en per punkt i
  villkoren så att svaren kan hitta till rätt punkt. Är de längre punkter så delas de upp i
  flera chunks. Rubrikerna känns igen på storlek och fetstil och sparas i varje chunk 
  tillsammans med punktnummer och sida.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field

from config import ChunkConfig, Config, OVERRIDES_DIR
from ingest.extract import Line


# Rader som kan vara en ny punkt, t.ex. "12. Text", men inte "12.1" eller "1 000 kr".
POINT_RE = re.compile(r"^(\d{1,3})(\.(?!\d))?(?:\s+(?!\d{3}\b)(\S.*))?$")
BULLET_RE = re.compile(r"^[•●▪–−]\s*")
SUBPOINT_RE = re.compile(r"^[a-h]\.\s") 


@dataclass
class Block:
    number: int | None
    key: str
    title: str 
    section: str
    subsection: str
    lines: list[Line] = field(default_factory=list)

    @property
    def pages(self) -> list[int]:
        return sorted({l.page for l in self.lines})

    @property
    def display_title(self) -> str:
        parts = [p for p in (self.subsection or self.section, self.title) if p]
        return " – ".join(dict.fromkeys(parts))


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    section: str
    subsection: str
    point: int | None
    title: str
    page_start: int
    page_end: int
    part: int
    n_parts: int
    text: str
    embed_text: str
    manual_override: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def body_font_size(lines: list[Line]) -> float:
    
    c: Counter = Counter()
    for l in lines:
        c[l.size] += len(l.text)
    return c.most_common(1)[0][0]


def heading_level(line: Line, body: float, cfg: ChunkConfig) -> int:
    
    text = line.text.strip()
    if (not text or len(text) > cfg.max_heading_chars or text[0].isdigit()
            or text.endswith((".", ",", ";", ":")) or BULLET_RE.match(text)):
        return 0
    if line.size >= body + cfg.h1_min_delta:
        return 1
    if line.bold and line.size >= body + cfg.h2_min_delta:
        return 2
    if line.bold and abs(line.size - body) < 0.6:
        return 3
    return 0


def _tokenize(lines: list[Line], cfg: ChunkConfig) -> list[tuple[int, Line]]:
    
    body = body_font_size(lines)
    tokens: list[tuple[int, Line]] = []
    for line in lines:
        level = heading_level(line, body, cfg)
        if level and tokens:
            prev_level, prev = tokens[-1]
            if (prev_level == level and prev.page == line.page
                    and 0 < line.y0 - prev.y0 < 2 * line.size):
                a, b = prev.text.strip(), line.text.strip()
                joined = a[:-1] + b if a.endswith("-") and b[:1].islower() else f"{a} {b}"
                tokens[-1] = (level, Line(joined, prev.page, prev.y0, prev.size, prev.bold))
                continue
        tokens.append((level, line))
    return tokens


def _point_match(line: Line, last_no: int, cfg: ChunkConfig) -> tuple[int, str] | None:
   
    m = POINT_RE.match(line.text.strip())
    if not m:
        return None
    
    no, has_dot, rest = int(m.group(1)), m.group(2), m.group(3) or ""
    if not (has_dot or rest):
        return None
    
    # Numret måste komma direkt efter förra punkten, annars kan "30 dagar" tolkas som punkt 30.
    if last_no < no <= last_no + cfg.max_point_jump:
        return no, rest
    return None


def split_into_blocks(lines: list[Line], cfg: ChunkConfig) -> tuple[list[Block], list[str]]:
    tokens = _tokenize(lines, cfg)
    warnings: list[str] = []
    section = subsection = ""
    pending_label = "" 
    last_no = 0
    in_numbered_part = False 
    n_unnumbered = 0
    sub_counter: Counter = Counter()

    current = Block(None, "x00", "Försättsblad", "", "")
    blocks = [current]

    def next_content_is_point(i: int) -> bool:
        for level, line in tokens[i + 1:]:
            if level == 0:
                return _point_match(line, last_no, cfg) is not None
        return False

    def start_block(title: str) -> Block:
        nonlocal n_unnumbered
        if in_numbered_part and last_no:
            sub_counter[last_no] += 1
            key = f"p{last_no:03d}{chr(ord('a') + sub_counter[last_no] - 1)}"
            return Block(last_no, key, title, section, subsection)
        n_unnumbered += 1
        return Block(None, f"x{n_unnumbered:02d}", title, section, subsection)

    for i, (level, line) in enumerate(tokens):
        text = line.text.strip()

        if level in (1, 2):
            pending_label = ""
            if level == 1:
                section, subsection, in_numbered_part = text, "", False
            elif next_content_is_point(i) or not (in_numbered_part and last_no):
                subsection = text
            if not next_content_is_point(i):
                current = start_block(text)
                blocks.append(current)
            continue

        if level == 3:
            if next_content_is_point(i):
                pending_label = text
            else:
                current.lines.append(Line(f"{text}:", line.page, line.y0, line.size, True))
            continue

        match = _point_match(line, last_no, cfg)
        if match:
            no, rest = match
            title = rest if (line.bold and rest) else pending_label
            current = Block(no, f"p{no:03d}", title, section, subsection)
            blocks.append(current)
            if rest and not line.bold:
                current.lines.append(Line(rest, line.page, line.y0, line.size, False))
            last_no, pending_label, in_numbered_part = no, "", True
            continue

        m = POINT_RE.match(text)
        if m and int(m.group(1)) == last_no + 2:
            warnings.append(f"s.{line.page}: möjlig hoppad punkt {last_no + 1}? Rad: {text[:60]}")
        current.lines.append(line)

    found = sorted({b.number for b in blocks if b.number is not None})
    missing = sorted(set(range(1, cfg.expected_max_point + 1)) - set(found))
    if missing:
        warnings.append(f"Saknade punktnummer: {missing}")
    if found and found[-1] != cfg.expected_max_point:
        warnings.append(f"Sista punkten är {found[-1]}, förväntade {cfg.expected_max_point}")
    return [b for b in blocks if b.lines or b.number is not None], warnings


def lines_to_text(lines: list[Line]) -> str:

    out = ""
    prev: Line | None = None
    in_list = False
    for line in lines:
        text = line.text.strip()
        if prev is None:
            new_para = True
        elif prev.bold and prev.text.endswith(":"):
            new_para = True 
        elif line.bold and text.endswith(":"):
            new_para = True 
        elif line.page == prev.page:
            new_para = line.y0 - prev.y0 > 1.8 * prev.size
        else:
            new_para = out.endswith(".") and text[:1].isupper()

        if in_list and not BULLET_RE.match(text) and text[:1].isupper():
            new_para, in_list = True, False

        if prev is None:
            out = text
        elif SUBPOINT_RE.match(text):
            out += "\n" + text
            in_list = False
        elif BULLET_RE.match(text):
            in_list = True
            marker = "−" if text.startswith(("−", "–")) else "•"
            indent = "  " if marker == "−" else ""
            out += f"\n{indent}{marker} " + BULLET_RE.sub("", text)
        elif out.endswith(("-", "­")) and text[:1].islower():
            out = out[:-1] + text  
        elif new_para:
            out += "\n\n" + text
        elif prev.bold and prev.text.endswith(":"):
            out += "\n" + text
        else:
            out += " " + text
        prev = line
    out = out.replace("­", "")  
    out = re.sub(r"[ \t]+", " ", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    # Långa texter delas upp med lite överlapp, så att sammanhanget inte tappas.
    if len(text) <= max_chars:
        return [text]
    units: list[str] = []
    for para in text.split("\n\n"):
        if len(para) <= max_chars:
            units.append(para)
        else:
            units.extend(re.split(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ•])", para))

    parts, buf = [], ""
    for u in units:
        if buf and len(buf) + len(u) + 2 > max_chars:
            parts.append(buf)
            tail = buf[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            buf = "…" + tail + "\n\n" + u
        else:
            buf = f"{buf}\n\n{u}" if buf else u
    if buf:
        parts.append(buf)
    return parts


def load_override(key: str) -> str | None:
    # Finns t.ex. punkt_2.md i data/overrides används den i stället för texten från PDF:en.
    m = re.fullmatch(r"p(\d{3})", key)
    if not m:
        return None
    path = OVERRIDES_DIR / f"punkt_{int(m.group(1))}.md"
    return path.read_text(encoding="utf-8").strip() if path.exists() else None



def build_chunks(blocks: list[Block], cfg: Config) -> list[Chunk]:
    chunks: list[Chunk] = []
    for b in blocks:
        override = load_override(b.key)
        text = override if override is not None else lines_to_text(b.lines)
        if not text:
            continue
        parts = split_long_text(text, cfg.chunk.max_chars, cfg.chunk.overlap_chars)
        pages = b.pages or [0]
        title = b.display_title
        if b.number is not None:
            heading = f"Punkt {b.number}" + (f": {title}" if title else "")
        else:
            heading = title or "Inledning"
        context = " > ".join(x for x in (b.section, b.subsection) if x)
        for i, part in enumerate(parts, start=1):
            chunks.append(Chunk(
                chunk_id=f"{cfg.document_id}-{b.key}-{i}",
                document_id=cfg.document_id,
                section=b.section,
                subsection=b.subsection,
                point=b.number,
                title=title,
                page_start=pages[0],
                page_end=pages[-1],
                part=i,
                n_parts=len(parts),
                text=part,
                embed_text=f"{cfg.document_title}\n{context}\n{heading}\n\n{part}",
                manual_override=override is not None,
            ))
    return chunks
