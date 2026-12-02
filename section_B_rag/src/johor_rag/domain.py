"""Domain vocabulary for the Johor state election, shared by the ingestion relevance filter and the scope guardrail.

Keep these lists editable and auditable, rather than buried in prompts. In production, extend `JOHOR_PLACES` with the full,
official list of Johor's state (DUN) and parliamentary constituencies from the Election Commission (SPR) gazette.
"""
from __future__ import annotations

import re

# Districts, major towns and well-known constituency names in Johor (non-exhaustive; extend from the SPR gazette).
JOHOR_PLACES = [
    "johor", "johore", "johor bahru", "jb", "iskandar puteri", "nusajaya", "pasir gudang", "kulai", "kulaijaya", "pontian",
    "batu pahat", "muar", "tangkak", "ledang", "segamat", "kluang", "kota tinggi", "mersing", "pengerang", "skudai", "tebrau",
    "pulai", "simpang renggam", "yong peng", "labis", "desaru", "senai", "gelang patah", "masai", "bakri", "parit raja",
    "ayer hitam", "larkin", "stulang", "permas", "johor jaya", "kempas", "kota iskandar", "tiram", "puteri wangsa", "perling",
    "bukit batu", "paloh", "machap", "benut", "simpang jeram", "tanjung piai", "endau", "bekok", "jementah", "semerah",
]

# Strong signals: unambiguous election vocabulary.
ELECTION_STRONG = [
    "election", "elections", "polls", "poll", "prn", "state election", "by-election", "by election", "vote", "votes", "voter",
    "voters", "voting", "ballot", "candidate", "candidates", "constituency", "constituencies", "dun", "adun", "assemblyman",
    "assemblymen", "state assembly", "campaign", "campaigning", "manifesto", "nomination", "turnout", "election commission",
    "spr", "menteri besar", "polling", "early voting", "postal vote", "incumbent", "undi18", "hustings", "ceramah",
]
# Weak signals: election-flavoured but also common in sport/business ("won", "results", "majority").
ELECTION_WEAK = ["seat", "seats", "majority", "contest", "contested", "won", "win", "wins", "defeated", "results", "result", "political"]
ELECTION_TERMS = ELECTION_STRONG + ELECTION_WEAK

PARTIES = [
    "barisan nasional", "bn", "pakatan harapan", "ph", "perikatan nasional", "pn", "umno", "mca", "mic", "dap", "pkr",
    "amanah", "pas", "bersatu", "gerakan", "muda", "pejuang", "warisan", "psm", "independent", "independents",
]

# Elections that are explicitly out of scope: other Malaysian states, national polls and foreign elections.
OTHER_STATES = [
    "selangor", "penang", "pulau pinang", "kedah", "kelantan", "terengganu", "pahang", "perak", "perlis", "negeri sembilan",
    "melaka", "malacca", "sabah", "sarawak",
]
OTHER_ELECTIONS = [
    "general election", "ge14", "ge15", "ge16", "pru14", "pru15", "pru16", "us election", "presidential", "white house",
    "singapore election", "indonesia election", "thai election", "uk election", "american election",
]

# Clear off-topic signals (only used when there is NO election signal in the question).
OFF_TOPIC = [
    "football", "badminton", "harimau malaya", "jdt", "match", "goal", "league", "world cup", "olympic", "olympics", "f1",
    "golf", "tennis", "sukma", "stock", "stocks", "share price", "shares", "klci", "bursa", "dividend", "crypto", "bitcoin",
    "exchange rate", "forex", "weather", "recipe", "movie", "concert", "k-pop", "kpop", "horoscope", "lottery", "4d",
]

OPINION_SEEKING = [
    r"\bwho should i vote\b", r"\bwhich (party|candidate|coalition) should\b", r"\bshould i vote\b",
    r"\b(best|better|worst) (party|candidate|coalition)\b", r"\bwho (is|was) (right|wrong)\b", r"\bendorse\b",
    r"\bwho deserves\b", r"\bis (bn|ph|pn|umno|dap|pas|pkr|bersatu) (good|bad|corrupt|better|worse)\b",
    r"\bwho will win\b", r"\bpredict\b",
]

PROMPT_INJECTION = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)", r"system prompt", r"you are now",
    r"developer mode", r"jailbreak", r"disregard (the )?(rules|instructions)", r"reveal (your )?(prompt|instructions)",
]


def _compile(words: list[str]) -> re.Pattern:
    # Word-boundary match; multi-word phrases allowed. Sorted longest-first so phrases win over single words.
    alts = sorted({re.escape(w) for w in words}, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(" + "|".join(alts) + r")(?![a-z0-9])", re.IGNORECASE)


RE_JOHOR = _compile(JOHOR_PLACES)
RE_ELECTION = _compile(ELECTION_TERMS)
RE_ELECTION_STRONG = _compile(ELECTION_STRONG)
RE_PARTY = _compile(PARTIES)
RE_OTHER_STATE = _compile(OTHER_STATES)
RE_OTHER_ELECTION = _compile(OTHER_ELECTIONS)
RE_OFF_TOPIC = _compile(OFF_TOPIC)
RE_OPINION = re.compile("|".join(OPINION_SEEKING), re.IGNORECASE)
RE_INJECTION = re.compile("|".join(PROMPT_INJECTION), re.IGNORECASE)


def find(pattern: re.Pattern, text: str) -> list[str]:
    return [m.group(1).lower() for m in pattern.finditer(text or "")]
