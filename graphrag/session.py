"""Per-session state: the entity cache, the cached intent and a pending
clarification question.

Cache rules (Section 1.b):
* the cache holds the last identified value of each slot;
* a follow-up reuses it and replaces only the slots the new message names
  ("And in 2020?" replaces the season, "What about Norris?" the driver);
* an out-of-domain question or a clarification does not change it.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from .lexicon import Lexicon
from .text import norm

CACHE_SLOTS = ["driver", "driver2", "constructor", "circuit", "race", "season", "year", "year_pair"]


@dataclass
class Pending:
    intent: str
    message: str                       # the original question
    slot: str                          # slot being asked for
    options: list[tuple]               # (value, label) when choosing between candidates
    mention: str | None = None         # ambiguous mention text (e.g. "schumacher")
    forced: dict = field(default_factory=dict)
    follow_up: bool = False
    question: str = ""                 # the question as the LLM would see it


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    cache: dict = field(default_factory=dict)
    last_intent: str | None = None
    last_question: str = ""        # the last full question (follow-ups are shown to the LLM with it)
    pending: Pending | None = None
    turn: int = 0

    def update_cache(self, slots: dict, sources: dict) -> None:
        for k in CACHE_SLOTS:
            if k in slots and sources.get(k) in ("message", "derived", "cache") and slots[k] is not None:
                if k == "season" and slots[k] == (None, None):
                    continue
                self.cache[k] = slots[k]
        if slots.get("race") and sources.get("race") in ("message", "cache"):
            pass

    def cache_view(self, lex: Lexicon) -> dict:
        return describe_slots(self.cache, lex)


def describe_slots(slots: dict, lex: Lexicon) -> dict:
    out = {}
    for k, v in slots.items():
        if v is None:
            continue
        if k in ("driver", "driver2") and v in lex.drivers:
            out[k] = lex.drivers[v].name
        elif k == "constructor" and v in lex.constructors:
            out[k] = lex.constructors[v].name
        elif k == "circuit" and v in lex.circuits:
            out[k] = lex.circuits[v].name
        elif k == "race" and v in lex.races:
            out[k] = lex.races[v].label
        elif k == "season":
            a, b = v
            out[k] = ("all seasons" if a is None and b is None else f"up to {b}" if a is None
                      else f"from {a}" if b is None else str(a) if a == b else f"{a}–{b}")
        elif k == "year_pair":
            out[k] = f"{v[0]} → {v[1]}"
        elif k == "before_date":
            out[k] = f"before {v}"
        else:
            out[k] = v
    return out


_ORDINALS = {"first": 0, "1st": 0, "one": 0, "second": 1, "2nd": 1, "two": 1, "third": 2, "3rd": 2, "three": 2,
             "fourth": 3, "4th": 3, "four": 3, "fifth": 4, "5th": 4}


def match_option(reply: str, options: list[tuple]) -> object | None:
    """Pick one of the offered options from the user's reply ("Michael",
    "the second one", "2", a full name ...). Returns the option value."""
    r = norm(reply)
    if not r or not options:
        return None
    toks = r.split()
    if r.isdigit() and 1 <= int(r) <= len(options):
        return options[int(r) - 1][0]
    for t in toks:
        if t in _ORDINALS and _ORDINALS[t] < len(options):
            if any(w in toks for w in ("one", "option", "the")) or len(toks) <= 3:
                return options[_ORDINALS[t]][0]
    scored = []
    for value, label in options:
        lab = norm(label.split("(")[0])
        lab_toks = set(lab.split())
        hit = len([t for t in toks if t in lab_toks])
        if r == lab:
            return value
        if hit:
            scored.append((hit, value))
    if scored:
        scored.sort(key=lambda x: -x[0])
        if len(scored) == 1 or scored[0][0] > scored[1][0]:
            return scored[0][1]
    return None
