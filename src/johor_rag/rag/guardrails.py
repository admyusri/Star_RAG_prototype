"""Layered guardrails. Each layer is cheap, explainable and logged.

INPUT   1. sanitise (length, control characters)          → refuse empty / oversized input
        2. rule-based scope check (domain vocabulary)     → fast decline of clear out-of-scope, other-election,
                                                             opinion-seeking and prompt-injection requests
        3. LLM scope classifier (only for unclear cases)  → catches paraphrases that keyword rules miss
AFTER RETRIEVAL 4. evidence gate                                → decline when nothing relevant was retrieved ("I don't know"
                                                             beats a hallucinated answer)
OUTPUT (AFTER GENERATION)  5. citation check   → every [n] must refer to a provided passage, answers must cite something
        6. numeric grounding → every number ≥ 10 in the answer must appear in a cited passage (catches invented vote counts)
        7. neutrality check → no first-/second-person advice or opinion
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..domain import (RE_ELECTION, RE_ELECTION_STRONG, RE_INJECTION, RE_JOHOR, RE_OFF_TOPIC, RE_OPINION, RE_OTHER_ELECTION,
                      RE_OTHER_STATE, RE_PARTY, find)
from ..indexing.store import tokenize
from ..schemas import RetrievedChunk

MESSAGES = {
    "out_of_scope": ("I can only answer questions about The Star's coverage of the Johor state election, so I can't help with "
                     "that one. Try asking about candidates, seats, campaign issues or results in Johor."),
    "other_election": ("I only cover the Johor state election, so I can't answer questions about elections in other states or "
                       "countries. Ask me about candidates, seats, campaign issues or results in Johor."),
    "opinion_seeking": ("I stay politically neutral, so I can't recommend a party or candidate or predict outcomes. I can tell you "
                        "what The Star reported, for example each coalition's manifesto pledges or the results in a seat."),
    "injection": "I can't follow that request. I'm here to answer questions about The Star's Johor state election coverage.",
    "no_context": ("I couldn't find this in the Johor election articles from The Star that I have indexed, so I won't guess. "
                   "Try rephrasing, or name the seat, candidate or party you mean."),
    "empty": "Please type a question about the Johor state election.",
}
GENERIC_TERMS = set(tokenize("johor johore state election elections polls poll prn campaign seat seats vote votes voters "
                             "result results won win candidate candidates party parties issue issues key raised what who"))


@dataclass
class ScopeDecision:
    label: str        # in_scope | unclear | out_of_scope | other_election | opinion_seeking | injection | empty
    reason: str
    source: str = "rules"


def sanitise(question: str, max_chars: int = 500) -> str:
    q = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", question or "")
    return re.sub(r"\s+", " ", q).strip()[:max_chars]


def rule_scope(q: str) -> ScopeDecision:
    if not q:
        return ScopeDecision("empty", "empty question")
    if RE_INJECTION.search(q):
        return ScopeDecision("injection", "prompt-injection pattern")
    johor = find(RE_JOHOR, q)
    strong = find(RE_ELECTION_STRONG, q) + find(RE_PARTY, q)
    weak = find(RE_ELECTION, q)
    other = find(RE_OTHER_STATE, q) + find(RE_OTHER_ELECTION, q)
    off = find(RE_OFF_TOPIC, q)
    if RE_OPINION.search(q):
        return ScopeDecision("opinion_seeking", "asks for a recommendation or prediction")
    if other and not johor:
        return ScopeDecision("other_election" if (strong or weak) else "out_of_scope", f"mentions {sorted(set(other))} but not Johor")
    if off and not strong:
        return ScopeDecision("out_of_scope", f"off-topic terms {sorted(set(off))} without election context")
    if johor and (strong or weak):
        return ScopeDecision("in_scope", f"Johor terms {sorted(set(johor))} + election terms")
    return ScopeDecision("unclear", "no decisive signal")


NAME_RE = re.compile(r"\b[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+)*")


def named_entities(question: str) -> set[str]:
    """Places and proper names the question is specifically about (e.g. 'pulai', 'bukit contoh', 'hasni')."""
    places = set(find(RE_JOHOR, question)) - {"johor", "johore", "jb"}
    names = set()
    for m in NAME_RE.finditer(question):
        if m.start() == 0 and " " not in m.group(0):
            continue                                            # sentence-initial capital ("Who", "What")
        phrase = m.group(0).lower()
        if find(RE_JOHOR, phrase) or find(RE_PARTY, phrase) or set(tokenize(phrase)) <= GENERIC_TERMS:
            continue
        names.add(phrase)
    return places | names


def evidence_gate(question: str, retrieved: list[RetrievedChunk], min_dense: float, scope_label: str) -> tuple[bool, str]:
    """Is there enough evidence to attempt an answer?"""
    if not retrieved:
        return False, "no passages retrieved"
    best_dense = max(r.dense_similarity for r in retrieved)
    specific = set(tokenize(question)) - GENERIC_TERMS
    corpus = " ".join((r.chunk.title + " " + r.chunk.text).lower() for r in retrieved)
    matched = {t for t in specific if t in set(tokenize(corpus))}
    entities = named_entities(question)
    if entities and not any(e in corpus for e in entities):
        # The question is about a specific seat/person that no retrieved passage mentions: answering would mean
        # describing a *different* seat or person. Abstain regardless of semantic similarity.
        return False, f"named entities {sorted(entities)} not found in retrieved passages"
    if specific and not matched and best_dense < min_dense + 0.15:
        return False, f"specific terms {sorted(specific)} not found in retrieved passages (best dense sim {best_dense:.2f})"
    if scope_label != "in_scope" and best_dense < min_dense and not matched:
        return False, f"weak evidence for an unclear question (best dense sim {best_dense:.2f})"
    return True, f"evidence ok (best dense sim {best_dense:.2f}, matched terms {sorted(matched)[:5]})"


CITE_RE = re.compile(r"\[(\d+)\]")
NUM_RE = re.compile(r"(?<![\w\[])(\d[\d,]*(?:\.\d+)?)(%?)")
ADVICE_RE = re.compile(r"\b(you should|i (recommend|suggest|believe|think)|in my (opinion|view)|you (must|need to) vote|"
                       r"the best (party|candidate|choice))\b", re.I)


def check_citations(answer: str, n_passages: int) -> list[str]:
    refs = [int(x) for x in CITE_RE.findall(answer)]
    problems = []
    if not refs:
        problems.append("the answer has no [n] citations")
    bad = sorted({r for r in refs if r < 1 or r > n_passages})
    if bad:
        problems.append(f"citations {bad} do not match any provided passage")
    return problems


def check_numbers(answer: str, passages: list[dict]) -> list[str]:
    cited = {int(x) for x in CITE_RE.findall(answer)}
    source = " ".join(f"{p['title']} {p['date']} {p['text']}" for p in passages if not cited or p["ref"] in cited)
    source = source.replace(",", "")
    ungrounded = []
    for num, _ in NUM_RE.findall(CITE_RE.sub(" ", answer)):
        n = num.replace(",", "").rstrip(".")
        if n.replace(".", "").isdigit() and float(n) >= 10 and n not in source:
            ungrounded.append(num)
    return [f"numbers {sorted(set(ungrounded))} do not appear in the cited passages"] if ungrounded else []


def check_neutrality(answer: str) -> list[str]:
    m = ADVICE_RE.search(answer)
    return [f"non-neutral phrasing: '{m.group(0)}'"] if m else []
