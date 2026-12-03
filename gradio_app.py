"""Gradio chat UI: works inside Google Colab (public share link) and locally.

    python gradio_app.py            # local: http://127.0.0.1:7860
    # in Colab:  from gradio_app import build_demo; build_demo().launch(share=True)
"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from johor_rag.rag.pipeline import RAGPipeline  # noqa: E402

EXAMPLES = [
    "What were the key issues raised in the Johor campaign?",
    "Who won the seat in Pulai?",
    "What was the voter turnout in the Johor polls?",
    "Who won the Selangor state election?",
    "What is the share price of Maybank today?",
    "Which party should I vote for?",
]
BADGE = {"answered": "✅ Answered from sources", "no_context": "🔎 Not found in indexed coverage",
         "out_of_scope": "🚫 Out of scope", "refused": "⚖️ Declined (neutrality / safety)", "error": "⚠️ Error"}


def format_answer(ans, show_trace: bool = False) -> str:
    parts = [ans.text]
    if ans.citations:
        parts.append("\n**Sources**")
        parts += [f"[{c.ref}] [{c.title}]({c.url}) — *The Star, {c.published_date}*" for c in ans.citations]
    parts.append(f"\n<sub>{BADGE.get(ans.status, ans.status)}</sub>")
    if show_trace:
        parts.append("\n<details><summary>Trace</summary>\n")
        parts += [f"- {line}" for line in ans.guardrail_log]
        parts += [f"- `{r.score:.4f}` dense={r.dense_similarity:.2f} bm25={r.lexical_score:.1f} — {r.chunk.title}"
                  for r in ans.retrieved]
        parts.append("\n</details>")
    return "\n".join(parts)


def build_demo(pipeline: RAGPipeline | None = None, show_trace: bool = False) -> gr.Blocks:
    rag = pipeline or RAGPipeline()
    m = rag.store.manifest

    def respond(message, history):
        return format_answer(rag.ask(message), show_trace)

    return gr.ChatInterface(
        fn=respond,
        title="🗳️ Johor State Election — Ask The Star",
        description=(f"Answers questions about The Star's Johor state election coverage, with citations. "
                     f"Index: {m.get('n_articles', '?')} articles · {m.get('n_chunks', '?')} chunks · mode: {rag.mode}"),
        examples=EXAMPLES,
    )


if __name__ == "__main__":
    build_demo(show_trace="--trace" in sys.argv).launch()
