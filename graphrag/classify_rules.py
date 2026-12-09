"""Rule-based intent classifier: keyword and paraphrase patterns plus the
entity signals found by the extractor (two drivers -> head-to-head, a race ->
race-level intents, ...).  Returns ``None`` when no rule fires so the session
can treat the message as a follow-up or ask the user to rephrase.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .entities import Extraction, _primary_type
from .text import light, norm

W = re.compile

# paraphrase vocabulary ------------------------------------------------------
WIN = (r"(win|wins|won|winning|winner|victor(y|ies)|first place|p1 finish(es)?|triumph\w*|chequered flag|"
       r"checkered flag|took the flag|crossed the line first|took victory|took the win)")
POINTS = r"(points?|scored?|scoring)"
PODIUM = r"(podiums?|top three|top 3|top-3|rostrum)"
POLE = r"(poles?|pole positions?|started from pole|qualif\w* first|fastest in qualifying)"
Q3 = r"(q3|top ten in qualifying|final qualifying session|qualifying)"
RELIAB = (r"(reliab\w*|unreliab\w*|failed to finish|fail\w* to finish|dnfs?|did not finish|didnt finish|retire\w*|retirements?|finish(ing)? rate|"
          r"breakdowns?|mechanical\w*|failures?|non.?finish\w*|classified finish\w*|not finish|finished races|"
          r"percentage of races)")
H2H = r"(vs|versus|against|head to head|head-to-head|compare\w*|ahead (more often|of)|beat|outscored|in front of|team.?mates?|on top|came out on top)"
GAIN = (r"(gain\w*|lost (the most )?(places|positions)|places (made up|gained|lost)|made up (\d+ )?(places|positions|ground)|"
        r"climb\w*|movers?|moved (forward|up)|up the field|most ground|dropped|from the grid|grid (vs|versus|to) finish\w*|"
        r"comeback|through the field|positions? (gained|lost)|places did)")
PIT = (r"(pit ?stops?|pitstops?|pitted|pit lane|\bpit\b|stops per driver|stops? strategy|stopped (twice|three times|once)|"
       r"(fastest|quickest|shortest|slowest) stops?|how many stops|stops did|number of stops)")
SEASON = (r"(championship|champion|title|standings|points leader|led the (championship|points|standings)|"
          r"most (race )?points|overview|summary|recap|review of the|how many (races|grands? prix|drivers)|took part in the|"
          r"calendar|topped|top of the (table|standings)|points table|different drivers)")
CHANGE = (r"(changed teams?|switched (teams?|constructors?)|swapped teams?|moved (teams?|to (a new|another) (team|constructor))|"
          r"team (changes?|swaps?|moves?|transfers?)|transfer\w*|joined a new team|left (their|his) teams?|"
          r"different (team|constructor)|new (team|constructor)|driver (moves|market)|line ?-?ups? changes?|"
          r"another team)")
TEAMS = (r"(which teams|what teams?|which team|teams? did|constructors? did|constructors? has|drove for|drive for|"
         r"driven for|raced for|race for|raced with|team history|teams of|teams in|constructors of|outfits|represent\w*|"
         r"part of|teams over|every team|all the teams|team was .* with)")
CIRCUIT_INFO = (r"(where is|located|location|which country|what country|in which city|which city|how many (races|grands? prix)|"
                r"races? (held|hosted)|hosted|host\w*|first (race|grand prix|year)|last (race|raced|grand prix)|took place|"
                r"tell me about|history of|most (races|wins) at|most successful|won the most at|raced at)")
CIRCUIT_REC = (r"(record at|results? at|perform\w* at|do at|go at|average finish|best (result|finish) at|"
               r"wins? at|podiums? at|starts? at|at the .* circuit)")
PREDICT = (r"(predict\w*|forecast (a|the) podium|probabilit\w*|chances?|odds|likel\w*|estimate|podium model|"
           r"will .* (podium|top three|top 3)|would .* (podium|top three|top 3)|make the podium)")

# questions the graph cannot answer (in-domain but missing data, or off-topic)
OOS = W(r"\b(designed|designer|how fast|restaurant\w*|followers|weather|rain\w*|temperature|forecast for|salar\w*|earn\w*|paid|contract|net worth|money|girlfriend|"
        r"wife|married|height|how tall|tyres?|tires?|compound|engine|power unit|team principal|boss|ceo|"
        r"sponsor\w*|livery|top speed|lap record|fastest lap|sprint\w*|crash\w*|accident|penalt\w*|"
        r"stewards?|safety car|red flag|radio|helmet|instagram|twitter|tickets?|price|cost|netflix|"
        r"drive to survive|football|soccer|nba|basketball|tennis|cricket|golf|nfl|motogp|nascar|indycar|"
        r"rally|wrc|formula e|recipe|cook\w*|capital of|president|stock|bitcoin|python|javascript|code|"
        r"joke|poem|song|movie|film|greatest|best driver|goat|favou?rite|opinion|do you think|should|"
        r"next (race|season|year|championship|world championship)|will win|who will|going to win|"
        r"overtakes?|lap times?|laps? led|fuel|setup|aero|downforce)\b")
F1_WORDS = W(r"\b(f1|formula 1|formula one|grand prix|gp|driver|drivers|team|teams|constructor|constructors|podium|"
             r"pole|qualifying|race|races|circuit|track|season|championship|pit|grid|lap|laps|points|wins|"
             r"q3|dnf|retire\w*|reliab\w*|stops?)\b")


@dataclass
class RuleResult:
    intent: str | None
    score: float
    scores: dict = field(default_factory=dict)
    fired: list = field(default_factory=list)
    reason: str = ""


RULES: dict[str, list[tuple[str, float]]] = {
    "podium_prediction": [(PREDICT, 3.0), (r"\bpodium\b.*\b(at|in)\b.*\b(20\d\d|19\d\d)\b", 0.3)],
    "driver_season_stats": [(WIN, 1.0), (POINTS, 1.0), (PODIUM, 1.0), (r"(races|starts|entries|season stat\w*|statistics|stats|numbers|tally|best (finish|result)|career)", 0.6),
                            (r"(how did .* do|how well did|do in the|did .* do|how was .* season|perform\w* in)", 1.0)],
    "driver_circuit_record": [(CIRCUIT_REC, 1.4), (WIN, 0.5), (PODIUM, 0.5), (r"(average finish|avg finish)", 0.8)],
    "constructor_season_stats": [(WIN, 1.0), (POINTS, 1.0), (PODIUM, 1.0), (r"(races did .* enter|season)", 0.4),
                                 (r"(how did .* do|how well did|did .* do|how was .* season|perform\w* in)", 1.0)],
    "constructor_reliability": [(RELIAB, 3.0)],
    "head_to_head": [(H2H, 2.0), (r"\bor\b", 0.4)],
    "race_result": [(WIN, 1.0), (PODIUM, 1.0), (r"(results? of|finished (first|second|third|1st|2nd|3rd)|came (first|second|third)|"
                                                r"stood on the podium|took victory|top three of|who won)", 1.2)],
    "circuit_info": [(CIRCUIT_INFO, 2.0)],
    "qualifying_stats": [(POLE, 2.2), (Q3, 1.6), (r"(qualifying position|qualified|front row)", 1.0)],
    "grid_gains": [(GAIN, 2.6)],
    "pit_stops": [(PIT, 3.0)],
    "season_summary": [(SEASON, 2.0)],
    "team_changes": [(CHANGE, 3.0)],
    "driver_teams": [(TEAMS, 2.6)],
}
_COMPILED = {k: [(W(r"\b" + p + r"\b"), w) for p, w in v] for k, v in RULES.items()}
INTENT_WORDS = W(r"\b(" + "|".join([WIN, POINTS, PODIUM, POLE, Q3, RELIAB, GAIN, PIT, SEASON, CHANGE, TEAMS,
                                     CIRCUIT_INFO, PREDICT, r"results?|record|stats|statistics|average"]) + r")\b")


def names_an_intent(text: str) -> bool:
    """True when the message contains intent vocabulary (used for follow-ups)."""
    return bool(INTENT_WORDS.search(light(text)))


def has_f1_signal(ex: Extraction) -> bool:
    return ex.has_any_entity() or bool(F1_WORDS.search(norm(ex.text)))


def classify(ex: Extraction) -> RuleResult:
    text = light(ex.text)
    prim = [(m, _primary_type(m)) for m in ex.mentions]
    n_drv = len([m for m, t in prim if t == "driver"]) + (1 if ex.pronoun_driver else 0)
    n_con = len([m for m, t in prim if t == "constructor"]) + (1 if ex.pronoun_team and not ex.pronoun_driver else 0)
    n_cir = len(ex.of_type("circuit"))
    n_race = len(ex.of_type("race_name"))
    has_year = bool(ex.years.years)
    scores: dict[str, float] = {}
    fired = []
    for intent, pats in _COMPILED.items():
        s = 0.0
        for rx, w in pats:
            if rx.search(text):
                s += w
                fired.append((intent, rx.pattern[:40]))
        scores[intent] = s

    # entity signals -----------------------------------------------------
    only_team = n_con > 0 and n_drv == 0
    racey = (n_race > 0 or n_cir > 0) and has_year
    if n_drv >= 2:
        scores["head_to_head"] += 1.5
    else:
        scores["head_to_head"] *= 0.4
    if only_team:
        for k in ("driver_season_stats", "driver_circuit_record", "qualifying_stats", "driver_teams"):
            scores[k] *= 0.3
    if n_con == 0 or n_drv > 0 and not re.search(r"\b(team|constructor)s?\b", text):
        scores["constructor_season_stats"] *= 0.35 if n_con == 0 else 0.6
        scores["constructor_reliability"] *= 0.8 if n_con == 0 else 1.0
    if racey:
        for k in ("race_result", "grid_gains", "pit_stops"):
            scores[k] += 0.8
        scores["driver_circuit_record"] *= 0.5
        if n_drv:
            scores["race_result"] *= 0.6
    else:
        scores["race_result"] *= 0.5
    if (n_cir or n_race) and n_drv and not has_year or (n_cir and n_drv and ex.years.kind in ("before", "after", "since", "until", "range")):
        scores["driver_circuit_record"] += 1.2
    if (n_cir or n_race) and not n_drv and not has_year:
        scores["circuit_info"] += 0.8
    if n_drv or n_con or n_cir:
        scores["season_summary"] *= 0.3
    if n_drv:
        scores["circuit_info"] *= 0.4
    if not (n_cir or n_race):
        scores["circuit_info"] *= 0.3
    if n_drv == 0 and n_con == 0:
        scores["driver_season_stats"] *= 0.5
    if (n_cir or n_race) and not has_year:
        scores["driver_season_stats"] *= 0.6
    if scores["driver_circuit_record"] > 0 and (n_cir or n_race) and n_drv:
        scores["driver_season_stats"] *= 0.5
    if scores["qualifying_stats"] >= 2 and scores["grid_gains"] < 2:
        for k in ("driver_season_stats", "race_result"):
            scores[k] *= 0.5
    if scores["podium_prediction"] >= 3:
        for k in scores:
            if k != "podium_prediction":
                scores[k] *= 0.3

    best = max(scores, key=scores.get)
    top = scores[best]
    oos = bool(OOS.search(text)) and scores.get("podium_prediction", 0) < 3
    if oos and top < 3.0:
        return RuleResult("out_of_scope", 3.0, scores, fired + [("out_of_scope", "unanswerable-topic pattern")],
                          "unanswerable topic")
    if top < 1.0:
        if not has_f1_signal(ex):
            return RuleResult("out_of_scope", 1.0, scores, fired + [("out_of_scope", "no F1 entity or vocabulary")],
                              "no F1 content")
        return RuleResult(None, top, scores, fired)
    return RuleResult(best, top, scores, fired)
