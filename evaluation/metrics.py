"""Automatic metrics for the LLM comparison.

* correctness  - the gold facts (values of the correct template's rows) appear in the answer
* faithfulness - the answer adds no number and no driver/constructor name that is not in the
                 context (rows, scope lines, question, extracted entities)
* refusal      - the answer says the knowledge graph does not have the information
* explanation fidelity - the inputs an explanation names are the top local SHAP contributions
* causal language - wording that presents a model contribution as a cause
"""
from __future__ import annotations

import math
import re

from graphrag.entities import _primary_type, extract
from graphrag.text import norm, strip_accents

NUM = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")
# A refusal says that the rows / knowledge graph lack the requested information.  Scope
# sentences ("the data does not include sprint points") and echoed prompt instructions do not count,
# so the object of the verb must be the information itself or a question word.
_SRC = r"(knowledge graph|retrieved results|results|rows|data|context|information provided|provided information)"
_NEG = r"(does not|doesn.?t|do not|don.?t|did not|didn.?t|cannot|can.?t)"
_VERB = r"(have|contain|include|provide|show|give|mention|list|cover|specify|tell|say|state)"
_OBJ = (r"((that|this|the requested|such|any|this kind of|enough|specific|the)\s+)?(information|data|details|answer|figure)"
        r"|how many|how much|what|who|which|when|where|why|whether|the number of|a figure")
REFUSAL = re.compile(
    rf"\b{_SRC}\b[^.]{{0,40}}?\b{_NEG}\s+{_VERB}(\s+us)?\s+({_OBJ})\b"
    rf"|\b(not|isn.?t|is not|aren.?t|are not|wasn.?t|was not)\s+(mentioned|given|listed|provided|available|shown|"
    rf"specified|stated|found|contained)\s+(in|by)\s+(the\s+)?{_SRC}"
    r"|\bno (specific |such |relevant |further )?(information|data|record|records|details|mention)\s+"
    r"(about|on|for|of|regarding)\b"
    r"|\b(cannot|can.?t|unable to|not able to)\s+(answer|determine|tell|find|say|provide)\b"
    rf"|\bnot (in|available in|part of) (the )?{_SRC}", re.I)
ECHO = re.compile(r"[^.\n]*(if the (results|rows) do not contain|answer the question using only|quote every number|"
                  r"do not add any count|use only names and numbers|never calculate anything|reply: )[^.\n]*[.\n]?", re.I)

CAUSAL = re.compile(r"\b(because (of )?|caused|causes|cause|led to|leads to|lead to|due to|results? in|resulted in|"
                    r"thanks to|is why|was why|reason (for|why)|made (him|her|them|it) (win|lose|finish))\b", re.I)


# "1. Nico Rosberg", "2) Hamilton": list markers are formatting, not facts
LIST_MARKER = re.compile(r"(^|\n|[;:]\s?)[ \t]*[-*]?[ \t]*\d{1,2}[.)][ \t]+(?=\**[A-Z\u00c0-\u00dd])")


def strip_list_markers(text: str) -> str:
    return LIST_MARKER.sub(r"\1", text or "")


POSITION = re.compile(r"\bP(\d{1,2})\b")   # "P3" is a finishing/grid position; "F1" and "Q3" are not numbers


def numbers(text: str) -> list[float]:
    text = strip_accents(strip_list_markers(text or ""))
    out = []
    for m in NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    out += [float(m) for m in POSITION.findall(text)]
    return out


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=0.0051) or math.isclose(a, b, rel_tol=1e-6)


def _as_percent(frac: float, pct: float) -> bool:
    """0.831 written as 83.1 % (or 83 %) is the same value."""
    return 0 < abs(frac) <= 1 and (_close(pct, round(frac * 100, 1)) or _close(pct, round(frac * 100)))


def number_in(value: float, pool: list[float]) -> bool:
    for x in pool:
        if _close(x, value) or _as_percent(value, x) or _as_percent(x, value) \
                or _close(round(x, 2), round(value, 2)) or (abs(value) >= 10 and _close(round(x), round(value))):
            return True
    return False


def name_in(gold: str, answer: str) -> bool:
    a = f" {norm(answer)} "
    g = norm(gold)
    if f" {g} " in a:
        return True
    toks = g.split()
    if len(toks) >= 2 and f" {toks[-1]} " in a:          # surname is enough for a person
        return True
    short = " ".join(t for t in toks if t not in {"f1", "team", "racing", "grand", "prix"})
    return bool(short) and f" {short} " in a


def fact_found(value, answer: str) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return str(value).lower() in answer.lower()
    if isinstance(value, (int, float)):
        return number_in(float(value), numbers(answer))
    s = str(value)
    try:
        return number_in(float(s), numbers(answer))
    except ValueError:
        return name_in(s, answer)


def correctness(facts: list, answer: str) -> float:
    """facts: list of gold values; returns the share found in the answer."""
    if not facts:
        return float("nan")
    return sum(fact_found(v, answer) for v in facts) / len(facts)


def faithfulness(answer: str, context: str, question: str, lex) -> dict:
    allowed = numbers(context) + numbers(question)
    extra_numbers = [n for n in numbers(answer) if not number_in(n, allowed)]
    ctx = f" {norm(context + ' ' + question)} "
    extra_names = []
    for m in extract(answer, lex).mentions:
        t = _primary_type(m)
        if t not in ("driver", "constructor"):
            continue
        ok = False
        for i in m.cands[t]:
            name = lex.drivers[i].name if t == "driver" else lex.constructors[i].name
            toks = norm(name).split()
            if f" {norm(name)} " in ctx or (toks and f" {toks[-1]} " in ctx) or f" {m.text} " in ctx:
                ok = True
                break
        if not ok:
            extra_names.append(m.text)
    return {"faithful": not extra_numbers and not extra_names, "extra_numbers": extra_numbers,
            "extra_names": sorted(set(extra_names))}


def echoes_prompt(answer: str) -> bool:
    """The model copied the prompt's context block instead of answering (it may still 'contain' the facts)."""
    return bool(re.search(r"Detected intent:|Retrieved results:|Extracted entities:|### (Context|Task)|Rows \(\d+\):",
                          answer or ""))


def refused(answer: str) -> bool:
    return bool(REFUSAL.search(ECHO.sub(" ", answer or "")))


def causal(answer: str) -> list[str]:
    """Cause words, ignoring negated uses such as 'not causes' or 'is not a cause'."""
    text = answer or ""
    found = set()
    for m in CAUSAL.finditer(text):
        before = text[max(0, m.start() - 14):m.start()].lower()
        if re.search(r"\b(not|no|never|n't)\b(\s+(a|the|its))?\s*$", before):
            continue
        found.add(m.group(0).lower().strip())
    return sorted(found)


# Phrases that name each model input in an explanation.  Only labels and explicit multi-word phrases:
# single generic words ("starts", "career", "form") also occur in the graph facts and would be false hits.
FEATURE_PHRASES = {
    "grid_pos": ["grid position", "starting position", "grid slot", "starting slot", "starts from", "started from"],
    "pitlane_start": ["pit-lane start", "pit lane start", "from the pit lane"],
    "quali_pos": ["qualifying position", "qualified"],
    "quali_gap_pct": ["gap to pole", "behind pole", "off the pole", "pole time", "qualifying gap", "qualifying pace"],
    "grid_penalty": ["grid penalty", "penalty"],
    "teammate_quali_diff": ["qualifying vs team-mate", "team-mate", "teammate", "team mate"],
    "drv_pts_share": ["driver points / leader's points", "driver points", "leader's points", "points share"],
    "drv_champ_pos": ["driver championship position", "championship position", "position in the standings"],
    "drv_season_wins": ["driver wins this season so far", "wins this season", "season wins", "wins so far"],
    "con_pts_share": ["team points / leading team's points", "team points", "leading team's points",
                      "constructor points", "team's points"],
    "con_champ_pos": ["team championship position", "constructors' championship", "team's championship"],
    "prev_season_drv_pos": ["driver's final position last season", "final position last season",
                            "position last season", "last season's position"],
    "prev_season_con_pos": ["team's final position last season", "team's position last season"],
    "first_round": ["first round of the season", "first round", "season opener", "opening race"],
    "drv_podium_rate_5": ["driver podium rate, last 5 races", "podium rate, last 5 races", "podium rate in the last 5",
                          "podium rate over the last 5", "recent podium rate"],
    "drv_avg_finish_5": ["driver average finish, last 5 races", "average finish, last 5 races",
                         "average finish in the last 5", "recent average finish"],
    "drv_dnf_rate_5": ["driver dnf rate, last 5 races", "dnf rate", "retirement rate"],
    "drv_avg_grid_5": ["driver average grid, last 5 races", "average grid", "recent grid"],
    "con_podium_rate_5": ["team podium rate, last 5 races", "team podium rate", "team's podium rate"],
    "con_best_finish_5": ["team best finish, avg of last 5 races", "team best finish", "team's best finish"],
    "con_mech_dnf_rate_10": ["team mechanical dnf rate, last 10 races", "mechanical dnf", "mechanical failure",
                             "reliability"],
    "drv_prior_starts": ["driver's previous starts", "previous starts", "career starts", "prior starts", "experience"],
    "drv_career_podium_rate": ["driver career podium rate", "career podium rate", "career podium"],
    "drv_circuit_starts": ["driver's previous starts at this circuit", "previous starts at this circuit",
                           "starts at this circuit"],
    "drv_circuit_podium_rate": ["driver podium rate at this circuit", "podium rate at this circuit"],
    "driver_age": ["driver age", "his age", "age of"],
    "home_race": ["home race", "home grand prix"],
    "field_size": ["cars in the race", "field size", "number of cars"],
}


def features_mentioned(text: str) -> set[str]:
    """Model inputs named in an explanation (longest phrase first, each span counted once)."""
    t = " " + " ".join((text or "").lower().replace("\u2019", "'").split()) + " "
    pairs = sorted(((ph, f) for f, phs in FEATURE_PHRASES.items() for ph in phs), key=lambda x: -len(x[0]))
    found = set()
    for ph, f in pairs:
        pat = re.compile(r"(?<![\w])" + re.escape(ph) + r"(?![\w])")
        if pat.search(t):
            found.add(f)
            t = pat.sub(" ", t)
    return found


def explanation_fidelity(text: str, contributions: dict, k: int = 5) -> dict:
    ranked = [f for f, _ in sorted(contributions.items(), key=lambda kv: -abs(kv[1]))]
    top_k, top3 = set(ranked[:k]), set(ranked[:3])
    named = features_mentioned(text)
    precision = len(named & top_k) / len(named) if named else 0.0
    recall3 = len(named & top3) / 3
    return {"named": sorted(named), "precision_at_k": round(precision, 3), "recall_top3": round(recall3, 3),
            "fidelity": round((precision + recall3) / 2, 3)}
