"""Keep only articles that are genuinely about the Johor state election.

Listing and tag pages also surface loosely related stories (Johor crime, other states' politics), so every article
is scored on its title and lead paragraphs. Transparent keyword scoring is deliberate here: it is cheap, auditable and
easy to tune. An LLM classifier can be layered on top for borderline cases.
"""
from __future__ import annotations

from ..domain import RE_ELECTION_STRONG, RE_JOHOR, RE_OTHER_STATE, RE_PARTY, find
from ..schemas import Article

MIN_SCORE = 3.0


def relevance_score(article: Article) -> float:
    title = article.title
    lead = " ".join(article.body[:4])
    score = 0.0
    score += 2.0 * bool(find(RE_JOHOR, title)) + 1.0 * bool(find(RE_JOHOR, lead))
    score += 2.0 * bool(find(RE_ELECTION_STRONG, title)) + 1.0 * bool(find(RE_ELECTION_STRONG, lead))
    score += 0.5 * min(len(find(RE_PARTY, title + " " + lead)), 4)
    # Stories mainly about another state's politics are penalised unless Johor is in the headline.
    if find(RE_OTHER_STATE, title) and not find(RE_JOHOR, title):
        score -= 2.0
    return score


def is_relevant(article: Article, min_score: float = MIN_SCORE) -> bool:
    article.relevance_score = relevance_score(article)
    text = article.title + " " + " ".join(article.body[:4])
    has_johor = bool(find(RE_JOHOR, text))
    has_election = bool(find(RE_ELECTION_STRONG, text))     # "Johor" alone is not enough (sport, crime, weather...)
    return has_johor and has_election and article.relevance_score >= min_score
