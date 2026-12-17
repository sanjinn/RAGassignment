""" Denna fil startar chatten i terminalen med python -m app.cli.
Den tar emot frågan, skickar den till pipeline.py och skriver ut svaret och källorna. """

import argparse
import dataclasses
from pathlib import Path

from dotenv import load_dotenv

from config import DEFAULT_CONFIG, PROCESSED_DIR
from rag.pipeline import RAGPipeline


def print_answer(ans, show_context: bool) -> None:
    print(f"\n{ans.text}\n")
    if ans.retrieved:
        print("Källor:")
        for c in ans.retrieved:
            used = "*" if c.point in ans.cited_points else " "
            print(f" {used} {c.label}  [likhet {c.score:.2f}]")
        print("  (* = hänvisas till i svaret)")
    if show_context:
        print("\n--- Prompt som skickades till modellen ---\n" + ans.prompt)
    print()


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Chatta med Folksams försäkringsvillkor")
    ap.add_argument("--chunks", type=Path, default=PROCESSED_DIR / "chunks.jsonl")
    ap.add_argument("--k", type=int, help="antal chunkar att hämta")
    ap.add_argument("--min-score", type=float)
    ap.add_argument("--show-context", action="store_true", help="visa hela prompten")
    ap.add_argument("question", nargs="*", help="ställ en enstaka fråga och avsluta")
    args = ap.parse_args()

    cfg = dataclasses.replace(
        DEFAULT_CONFIG.rag,
        top_k=args.k or DEFAULT_CONFIG.rag.top_k,
        min_score=DEFAULT_CONFIG.rag.min_score if args.min_score is None else args.min_score,
    )
    print("Laddar index ...")
    rag = RAGPipeline.from_chunks_file(args.chunks, cfg)

    # Skrivs en fråga direkt i kommandot t.ex.(python -m app.cli "Min fråga") besvaras den direkt
    if args.question:
        print_answer(rag.ask(" ".join(args.question)), args.show_context)
        return
    print("Ställ en fråga om bilförsäkringen (tom rad eller 'exit' avslutar).")
    while True:
        try:
            q = input("Fråga> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        print_answer(rag.ask(q), args.show_context)


if __name__ == "__main__":
    main()
