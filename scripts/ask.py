"""Command-line chatbot. ask one question, or chat interactively.

    python scripts/ask.py "Who won the seat in Pulai?"
    python scripts/ask.py --debug "What were the key issues raised in the Johor campaign?"
    python scripts/ask.py            
"""
import argparse
import textwrap

import _path  # noqa: F401
from johor_rag.rag.pipeline import RAGPipeline


def show(ans, debug=False):
    print("\n" + textwrap.fill(ans.text, 100))
    if ans.citations:
        print("\nSources:")
        for c in ans.citations:
            print(f"  {c.format()}\n      {c.url}")
    print(f"\n[status: {ans.status} | mode: {ans.mode}]")
    if debug:
        print("Guardrail trail:")
        for line in ans.guardrail_log:
            print("  -", line)
        for r in ans.retrieved:
            print(f"  · {r.score:.4f} dense={r.dense_similarity:.2f} bm25={r.lexical_score:.1f}  {r.chunk.title}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    rag = RAGPipeline()
    if args.question:
        show(rag.ask(" ".join(args.question)), args.debug)
    else:
        print("Ask about the Johor state election (Ctrl-C to quit).")
        while True:
            try:
                q = input("\n> ")
            except (KeyboardInterrupt, EOFError):
                break
            show(rag.ask(q), args.debug)
