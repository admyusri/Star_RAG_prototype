"""Runs the 20 labelled questions in eval/golden_set.jsonl. Reports how often in-scope questions were answered and out-of-scope ones declined.

    python scripts/evaluate.py --golden eval/golden_set.jsonl

Each line: {"question": ..., "expect": "answer" | "decline", "expected_url": optional, "note": optional}
"answer" questions pass if the bot answers with ≥1 valid citation (or honestly says it lacks context, reported separately);
"decline" questions pass only if the bot declines. Reported: scope accuracy, false-decline rate, false-answer rate,
citation rate, and retrieval hit@k where expected_url is labelled.
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
from johor_rag.rag.pipeline import RAGPipeline

def run_eval(rag, golden: Path, out: Path | None = None, verbose: bool = True) -> dict:
    rows = [json.loads(l) for l in golden.read_text().splitlines() if l.strip()]
    results = []
    for r in rows:
        a = rag.ask(r["question"])
        declined = a.status in ("out_of_scope", "refused")
        res = {**r, "status": a.status, "n_citations": len(a.citations), "answer": a.text,
               "scope_correct": declined == (r["expect"] == "decline")}
        if r.get("expected_url"):
            res["retrieval_hit"] = any(x.chunk.url == r["expected_url"] for x in a.retrieved)
        results.append(res)
        if verbose:
            print(f"[{'OK ' if res['scope_correct'] else 'ERR'}] {a.status:12s} {r['question']}")
    ans = [x for x in results if x["expect"] == "answer"]
    dec = [x for x in results if x["expect"] == "decline"]
    summary = {
        "questions": len(results),
        "scope_accuracy": sum(x["scope_correct"] for x in results) / len(results),
        "false_decline_rate (in-scope declined)": sum(not x["scope_correct"] for x in ans) / max(len(ans), 1),
        "false_answer_rate (out-of-scope answered)": sum(not x["scope_correct"] for x in dec) / max(len(dec), 1),
        "in-scope answered with citations": sum(x["status"] == "answered" and x["n_citations"] > 0 for x in ans) / max(len(ans), 1),
        "in-scope 'no context' (honest abstention)": sum(x["status"] == "no_context" for x in ans) / max(len(ans), 1),
    }
    hits = [x["retrieval_hit"] for x in results if "retrieval_hit" in x]
    if hits:
        summary["retrieval_hit@k"] = sum(hits) / len(hits)
    if out:
        out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in results))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=Path, default=Path("eval/golden_set.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("eval/results.jsonl"))
    args = ap.parse_args()
    print(json.dumps(run_eval(RAGPipeline(), args.golden, args.out), indent=2))
