""" build_chunks.py startar extract.py och chunk.py för att bygga chunksen som sedan skapar tre filer
    chunks.jsonl, clean_text.md och removed_lines.txt. """

import argparse
import json
import statistics
from pathlib import Path

from config import DEFAULT_CONFIG, PROCESSED_DIR, RAW_DIR
from ingest.chunk import build_chunks, split_into_blocks
from ingest.extract import extract_lines, font_size_profile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, default=RAW_DIR / "S9173.pdf")
    ap.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--max-chars", type=int, default=None)
    ap.add_argument("--expected-max", type=int, default=None,
                    help="högsta punktnummer i dokumentet (standard 138 för S9173)")
    ap.add_argument("--fonts", action="store_true", help="visa teckenstorlekar (felsökning av rubriker)")
    args = ap.parse_args()

    cfg = DEFAULT_CONFIG
    if args.max_chars:
        cfg.chunk.max_chars = args.max_chars
    if args.expected_max:
        cfg.chunk.expected_max_point = args.expected_max
    args.out_dir.mkdir(parents=True, exist_ok=True)

    lines, removed = extract_lines(args.pdf, cfg.extract)
    if args.fonts:
        for (size, bold), n in sorted(font_size_profile(lines).items()):
            print(f"  storlek {size:>5}  {'fet ' if bold else 'normal'}  {n:>7} tecken")

    blocks, warnings = split_into_blocks(lines, cfg.chunk)
    chunks = build_chunks(blocks, cfg)

    with open(args.out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    with open(args.out_dir / "clean_text.md", "w", encoding="utf-8") as f:
        section = None
        for c in chunks:
            if c.section != section:
                section = c.section
                f.write(f"\n# {section}\n\n")
            tag = f" (del {c.part}/{c.n_parts})" if c.n_parts > 1 else ""
            name = f"Punkt {c.point}: {c.title}" if c.point is not None else c.title
            f.write(f"## {name}{tag}  [{c.chunk_id}, s. {c.page_start}-{c.page_end}]\n\n{c.text}\n\n")

    (args.out_dir / "removed_lines.txt").write_text("\n".join(removed), encoding="utf-8")

    lengths = [len(c.text) for c in chunks]
    print(f"Rader: {len(lines)} behållna, {len(removed)} borttagna")
    n_points = len({b.number for b in blocks if b.number is not None})
    n_free = sum(b.number is None for b in blocks)
    print(f"Punkter: {n_points}  Onumrerade block: {n_free}  Chunkar: {len(chunks)}")
    print(f"Chunklängd (tecken): min {min(lengths)}, median {statistics.median(lengths):.0f}, max {max(lengths)}")
    print(f"Avsnitt: {len({c.section for c in chunks})}")
    for w in warnings:
        print("VARNING:", w)


if __name__ == "__main__":
    main()
