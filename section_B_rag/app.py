"""Streamlit chat UI.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from johor_rag.rag.pipeline import RAGPipeline  # noqa: E402

st.set_page_config(page_title="Johor Election — Ask The Star", page_icon="🗳️", layout="centered")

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


@st.cache_resource(show_spinner="Loading index…")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


try:
    rag = load_pipeline()
except Exception as exc:
    st.error(f"Could not start the pipeline: {exc}")
    st.info("Build an index first: `python scripts/build_index.py` (or the offline demo in the README).")
    st.stop()

with st.sidebar:
    st.subheader("About")
    st.write("Answers questions about **The Star's coverage of the Johor state election**, with citations. "
             "Out-of-scope questions are politely declined.")
    m = rag.store.manifest
    st.caption(f"Index: {m.get('n_articles', '?')} articles · {m.get('n_chunks', '?')} chunks · updated {m.get('updated_at', '?')}")
    st.caption(f"Mode: {rag.mode}")
    debug = st.toggle("Show retrieval & guardrail trace", value=False)
    st.subheader("Try")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["pending"] = ex
    if st.button("Clear chat"):
        st.session_state["history"] = []

st.title("🗳️ Johor State Election — Ask The Star")
st.session_state.setdefault("history", [])


def render(ans):
    st.markdown(ans.text)
    if ans.citations:
        st.markdown("**Sources**")
        for c in ans.citations:
            st.markdown(f"[{c.ref}] [{c.title}]({c.url}) — *The Star, {c.published_date}*" + (f" · {c.section}" if c.section else ""))
    st.caption(BADGE.get(ans.status, ans.status))
    if debug:
        with st.expander("Trace"):
            for line in ans.guardrail_log:
                st.write("•", line)
            for r in ans.retrieved:
                st.write(f"`{r.score:.4f}` dense={r.dense_similarity:.2f} bm25={r.lexical_score:.1f} — {r.chunk.title} ({r.chunk.published_date})")


for role, payload in st.session_state["history"]:
    with st.chat_message(role):
        render(payload) if role == "assistant" else st.markdown(payload)

question = st.chat_input("Ask about candidates, seats, issues or results in the Johor polls…") or st.session_state.pop("pending", None)
if question:
    st.session_state["history"].append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching The Star's coverage…"):
            ans = rag.ask(question)
        render(ans)
    st.session_state["history"].append(("assistant", ans))
