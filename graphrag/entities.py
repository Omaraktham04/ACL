"""Entity extraction: drivers, constructors, circuits, races (Grand Prix name +
year) and seasons / year ranges, plus the pre-race numbers used by the
prediction path (grid and qualifying position).

``extract`` only finds *mentions* (with every candidate id).  ``resolve``
turns mentions into the slots a template needs, using the session cache for
follow-ups, and returns a clarification request instead of guessing when a
required slot is missing or a name matches more than one entity.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .lexicon import RACE_EQUIVALENTS, CONSTRUCTOR_FIRST, Lexicon
from .text import drop_possessive, light, norm, strip_accents

YEAR = r"(19[5-9]\d|20[0-4]\d)"
_ORIG_TOKEN = re.compile(r"[A-Za-z0-9]+")
# single-word aliases that are also ordinary English words must be capitalised
MAX_OPTIONS = 6   # a clarification lists at most this many drivers (most race starts first)

COMMON_WORDS = {
    "the", "who", "what", "when", "how", "will", "can", "love", "hunt", "hill", "bell", "young", "long",
    "march", "field", "rose", "brown", "white", "black", "green", "gray", "grey", "ward", "price", "rich",
    "best", "most", "more", "first", "last", "won", "win", "race", "races", "team", "shadow", "eagle",
    "arrows", "stake", "alpine", "chase", "may", "june", "power", "speed", "time", "times", "ever", "lamb",
    "mass", "bird", "fox", "wolf", "king", "glass", "parker", "miles", "james", "rb", "str", "spa", "amg",
    "driver", "drivers", "barber", "collins", "cross", "duke", "fry", "hall", "pace", "point", "south", "speed",
    "stewart", "taylor", "walker", "wilson", "moss", "hunt", "love", "bell", "brown", "green", "rose", "ward",
}
PRONOUN_DRIVER = re.compile(r"\b(he|him|his|she|her|hers|this driver|that driver|same driver)\b")
PRONOUN_TEAM = re.compile(r"\b(they|them|their|that team|this team|the team|same team|that constructor)\b")
CAREER = re.compile(r"\b(career|all time|all-time|ever|in total|overall|lifetime|altogether)\b")
FOLLOW_CUE = re.compile(r"^(and|what about|how about|same for|now|ok and|okay and|also|then|and what about|"
                        r"what if it was|for)\b")


@dataclass
class Mention:
    text: str
    start: int
    end: int
    cands: dict[str, list] = field(default_factory=dict)   # etype -> candidate ids / race names


@dataclass
class YearSpec:
    years: list[int] = field(default_factory=list)
    start: int | None = None
    end: int | None = None
    kind: str = "none"          # none | single | range | before | after | since | until | pair


@dataclass
class Extraction:
    text: str
    mentions: list[Mention]
    years: YearSpec
    grid: int | None = None
    quali: int | None = None
    pronoun_driver: bool = False
    pronoun_team: bool = False
    career: bool = False
    follow_cue: bool = False
    gp_word: bool = False
    n_tokens: int = 0

    def of_type(self, etype: str) -> list[Mention]:
        return [m for m in self.mentions if etype in m.cands]

    def has_any_entity(self) -> bool:
        return bool(self.mentions) or bool(self.years.years)

    def masked(self) -> str:
        """Message with entity mentions replaced by placeholders (classifier input)."""
        toks = norm(self.text).split()
        out, i = [], 0
        spans = {m.start: m for m in self.mentions}
        while i < len(toks):
            if i in spans:
                m = spans[i]
                t = _primary_type(m)
                out.append({"driver": "DRIVER", "constructor": "TEAM", "circuit": "CIRCUIT",
                            "race_name": "GRANDPRIX"}.get(t, "ENTITY"))
                i = m.end
                continue
            out.append("YEAR" if re.fullmatch(YEAR, toks[i]) else toks[i])
            i += 1
        return " ".join(out)


def _primary_type(m: Mention) -> str:
    if "constructor" in m.cands and m.text in CONSTRUCTOR_FIRST:
        return "constructor"
    for t in ("driver", "constructor", "circuit", "race_name"):
        if t in m.cands:
            return t
    return "entity"


# ---------------------------------------------------------------------------
# years
# ---------------------------------------------------------------------------
def parse_years(text: str) -> YearSpec:
    t = light(text)
    years = [int(y) for y in re.findall(rf"\b{YEAR}\b", t)]
    ys = YearSpec(years=years)
    if not years:
        return ys
    m = re.search(rf"\b(between|from)\s+(?:the\s+)?{YEAR}(?:\s+season)?\s+(and|to|until|till|through|-)\s+(?:the\s+)?{YEAR}", t) \
        or re.search(rf"\b{YEAR}\s*(?:-|to|through|until|till)\s*{YEAR}\b", t)
    if m:
        a, b = [int(g) for g in m.groups() if g and g.isdigit()][:2]
        ys.start, ys.end, ys.kind = min(a, b), max(a, b), "range"
        return ys
    m = re.search(rf"\b(before|prior to|pre|earlier than)\s*-?\s*{YEAR}", t)
    if m:
        ys.end, ys.kind = int(m.group(2)) - 1, "before"
        return ys
    m = re.search(rf"\b(until|up to|through|till|by)\s+(?:the\s+)?(?:end of\s+)?{YEAR}", t)
    if m:
        ys.end, ys.kind = int(m.group(2)), "until"
        return ys
    m = re.search(rf"\b(after|post)\s*-?\s*{YEAR}", t)
    if m:
        ys.start, ys.kind = int(m.group(2)) + 1, "after"
        return ys
    m = re.search(rf"\b(since|from)\s+{YEAR}", t)
    if m:
        ys.start, ys.kind = int(m.group(2)), "since"
        return ys
    if len(set(years)) >= 2:
        ys.kind = "pair"
        ys.start, ys.end = min(years), max(years)
        return ys
    ys.start = ys.end = years[0]
    ys.kind = "single"
    return ys


# ---------------------------------------------------------------------------
# grid / qualifying numbers (prediction path)
# ---------------------------------------------------------------------------
_ORD = r"(\d{1,2})(?:st|nd|rd|th)?"


def parse_positions(text: str) -> tuple[int | None, int | None]:
    t = light(text)
    grid = quali = None
    if re.search(r"\b(on|from|took|takes|taking|starts? on|starting on|starting from)\s+(the\s+)?pole\b", t):
        quali = 1
        if re.search(r"\b(from|starts? on|starting on|starting from)\s+(the\s+)?pole\b", t):
            grid = 1
    m = re.search(rf"\b(?:start(?:s|ing|ed)?|lin(?:e|es|ing) up)\s+(?:from\s+|on\s+|in\s+|at\s+)?(?:the\s+)?(?:grid\s+)?(?:p|position\s*)?{_ORD}\b", t) \
        or re.search(rf"\bgrid(?:\s+(?:position|slot|spot|place))?\s*(?:of|=|:)?\s*(?:p)?{_ORD}\b", t) \
        or re.search(rf"\bfrom\s+(?:p|position\s*){_ORD}\b", t) \
        or re.search(rf"\bfrom\s+{_ORD}\s*(?:place|position|on the grid)\b", t)
    if m:
        grid = int(m.group(1))
    m = re.search(rf"\bqualif(?:ied|ies|ying|y)\s+(?:in\s+|at\s+|as\s+)?(?:p|position\s*)?{_ORD}\b", t) \
        or re.search(rf"\b(?:p|position\s*){_ORD}\s+in\s+qualifying\b", t) \
        or re.search(rf"\bqualifying\s+(?:position\s*)?(?:of|=|:)?\s*(?:p)?{_ORD}\b", t)
    if m:
        quali = int(m.group(1))
    return grid, quali


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------
def extract(text: str, lex: Lexicon) -> Extraction:
    ntoks = norm(text).split()
    # original-case tokens aligned with the normalised ones
    otoks = _ORIG_TOKEN.findall(drop_possessive(strip_accents(str(text))).replace("'", "").replace("\u2019", ""))
    if len(otoks) != len(ntoks):
        otoks = ntoks
    used = [False] * len(ntoks)
    mentions: list[Mention] = []
    for n in range(min(lex.max_ngram, len(ntoks)), 0, -1):
        for i in range(0, len(ntoks) - n + 1):
            if any(used[i:i + n]):
                continue
            phrase = " ".join(ntoks[i:i + n])
            hits = lex.alias.get(phrase)
            if n == 1 and phrase in lex.shared_forenames and otoks[i][:1].isupper() \
                    and (i > 0 or len(ntoks) <= 3):
                hits = set(hits or ()) | {("driver", d) for d in lex.shared_forenames[phrase]}
            if not hits:
                continue
            if n == 1 and phrase in COMMON_WORDS and (i == 0 or not otoks[i][:1].isupper()):
                continue
            if n == 1 and re.fullmatch(r"\d+", phrase):
                continue
            cands: dict[str, list] = {}
            for etype, val in sorted(hits, key=lambda h: (h[0], str(h[1]))):
                cands.setdefault(etype, []).append(val)
            mentions.append(Mention(phrase, i, i + n, cands))
            for k in range(i, i + n):
                used[k] = True
    # three-letter driver codes typed in capitals (HAM, VER, LEC ...)
    for i, tok in enumerate(otoks):
        if not used[i] and len(tok) == 3 and tok.isupper() and tok in lex.codes:
            mentions.append(Mention(tok.lower(), i, i + 1, {"driver": sorted(lex.codes[tok])}))
            used[i] = True
    mentions.sort(key=lambda m: m.start)
    nt = norm(text)
    grid, quali = parse_positions(text)
    return Extraction(
        text=text, mentions=mentions, years=parse_years(text), grid=grid, quali=quali,
        pronoun_driver=bool(PRONOUN_DRIVER.search(nt)), pronoun_team=bool(PRONOUN_TEAM.search(nt)),
        career=bool(CAREER.search(light(text))), follow_cue=bool(FOLLOW_CUE.search(nt)),
        gp_word=bool(re.search(r"\b(grand prix|gp|race)\b", nt)), n_tokens=len(ntoks),
    )


# ---------------------------------------------------------------------------
# slot resolution
# ---------------------------------------------------------------------------
@dataclass
class Clarification:
    slot: str
    question: str
    options: list[tuple] = field(default_factory=list)     # (value, label)
    mention: str | None = None                             # ambiguous mention text


@dataclass
class Resolution:
    slots: dict
    sources: dict                       # slot -> "message" | "cache" | "derived"
    clarification: Clarification | None = None
    notes: list[str] = field(default_factory=list)
    empty_reason: str | None = None     # e.g. a race that does not exist in that season


INTENT_SLOTS = {
    # intent: (required slots, optional slots)
    "driver_season_stats": (["driver"], ["season"]),
    "driver_circuit_record": (["driver", "circuit"], ["season"]),
    "constructor_season_stats": (["constructor"], ["season"]),
    "constructor_reliability": (["constructor"], ["season"]),
    "head_to_head": (["driver", "driver2"], ["constructor", "season"]),
    "race_result": (["race"], []),
    "circuit_info": (["circuit"], []),
    "qualifying_stats": (["driver"], ["season"]),
    "grid_gains": (["race"], ["driver"]),
    "pit_stops": (["race"], ["driver"]),
    "season_summary": (["year"], []),
    "team_changes": (["year_pair"], []),
    "driver_teams": (["driver"], ["season"]),
    "podium_prediction": (["driver", "race"], ["constructor"]),
}


def _season_from(ex: Extraction) -> tuple[int | None, int | None] | None:
    y = ex.years
    if y.kind == "none":
        return None
    return (y.start, y.end)


def resolve(intent: str, ex: Extraction, lex: Lexicon, cache: dict, follow_up: bool,
            forced: dict | None = None) -> Resolution:
    """Fill the slots ``intent`` needs. Message values win; the cache fills the
    rest when the turn is a follow-up or uses a pronoun; otherwise ask.
    ``forced`` holds answers to earlier clarification questions: either
    {mention text: chosen id} or {"race"/"circuit": chosen id}."""
    forced = forced or {}
    req, opt = INTENT_SLOTS.get(intent, ([], []))
    needed = req + opt
    slots: dict = {}
    src: dict = {}
    notes: list[str] = []
    use_cache = follow_up or ex.pronoun_driver or ex.pronoun_team

    # ---- seasons -------------------------------------------------------
    season = _season_from(ex)
    if "season" in needed:
        if season is not None and intent not in ("race_result", "grid_gains", "pit_stops"):
            slots["season"], src["season"] = season, "message"
        elif ex.career:
            slots["season"], src["season"] = (None, None), "message"
        elif cache.get("season") and use_cache:
            slots["season"], src["season"] = tuple(cache["season"]), "cache"
        else:
            slots["season"], src["season"] = (None, None), "default"
    if "year" in needed:
        if ex.years.years:
            slots["year"], src["year"] = ex.years.years[0], "message"
        elif cache.get("year") and use_cache:
            slots["year"], src["year"] = cache["year"], "cache"
        elif cache.get("season") and use_cache and cache["season"][0] and cache["season"][0] == cache["season"][1]:
            slots["year"], src["year"] = cache["season"][0], "cache"
    if "year_pair" in needed:
        ys = sorted(set(ex.years.years))
        if len(ys) >= 2:
            slots["year_pair"], src["year_pair"] = (ys[0], ys[-1]), "message"
        elif len(ys) == 1:
            slots["year_pair"], src["year_pair"] = (ys[0] - 1, ys[0]), "derived"
            notes.append(f"compared {ys[0] - 1} with {ys[0]}")
        elif cache.get("year_pair") and use_cache:
            slots["year_pair"], src["year_pair"] = tuple(cache["year_pair"]), "cache"
    s_lo, s_hi = slots.get("season") or (None, None)

    # ---- race ------------------------------------------------------------
    race_year = ex.years.years[0] if ex.years.years else None
    if "race" in needed and forced.get("race"):
        slots["race"], src["race"] = forced["race"], "message"
        s_lo = s_hi = lex.races[forced["race"]].year
    elif "race" in needed:
        rr = _resolve_race(ex, lex, race_year, cache if use_cache or not ex.of_type("race_name") else {})
        if isinstance(rr, Clarification):
            return Resolution(slots, src, rr)
        if rr is not None:
            race_id, how, empty = rr
            if empty:
                return Resolution(slots, src, None, notes, empty)
            slots["race"], src["race"] = race_id, how
            r = lex.races[race_id]
            s_lo = s_hi = r.year

    # ---- drivers -----------------------------------------------------------
    dmentions = [m for m in ex.of_type("driver") if _primary_for(m, intent) == "driver"]
    if "driver" in needed:
        found = []
        for m in dmentions:
            ids = [forced[m.text]] if m.text in forced else m.cands["driver"]
            if len(ids) > 1:
                narrowed = lex.drivers_in_years(ids, s_lo, s_hi) if (s_lo or s_hi) else ids
                dom = lex.dominant_driver(narrowed or ids)
                if len(narrowed) == 1:
                    notes.append(f"'{m.text}' resolved to {lex.drivers[narrowed[0]].name} using the season")
                    ids = narrowed
                elif dom is not None:
                    rest = [lex.drivers[i].name for i in (narrowed or ids) if i != dom]
                    others = ", ".join(rest[:3]) + (f" and {len(rest) - 3} more" if len(rest) > 3 else "")
                    notes.append(f"'{m.text}' taken as {lex.drivers[dom].name} (90%+ of the race starts by drivers "
                                 f"with that name; others: {others})")
                    ids = [dom]
                else:
                    pool = sorted(narrowed or ids, key=lambda i: -lex.driver_starts.get(i, 0))[:MAX_OPTIONS]
                    opts = [(i, lex.drivers[i].label) for i in pool]
                    return Resolution(slots, src, Clarification(
                        "driver2" if found else "driver",
                        f"“{m.text.title()}” matches more than one driver. Which one do you mean?", opts,
                        mention=m.text))
            if ids[0] not in found:
                found.append(ids[0])
        if intent == "head_to_head":
            if len(found) >= 2:
                slots["driver"], slots["driver2"] = found[0], found[1]
                src["driver"] = src["driver2"] = "message"
            elif len(found) == 1:
                # "what about Sainz?" after a head-to-head keeps the first driver
                if follow_up and cache.get("driver") and cache.get("driver2"):
                    slots["driver"], src["driver"] = cache["driver"], "cache"
                    slots["driver2"], src["driver2"] = found[0], "message"
                elif cache.get("driver") and (follow_up or ex.pronoun_driver) and cache["driver"] != found[0]:
                    slots["driver"], src["driver"] = cache["driver"], "cache"
                    slots["driver2"], src["driver2"] = found[0], "message"
                else:
                    slots["driver"], src["driver"] = found[0], "message"
            elif use_cache and cache.get("driver") and cache.get("driver2"):
                slots["driver"], slots["driver2"] = cache["driver"], cache["driver2"]
                src["driver"] = src["driver2"] = "cache"
        else:
            if found:
                slots["driver"], src["driver"] = found[0], "message"
            elif cache.get("driver") and (use_cache or "driver" in req):
                slots["driver"], src["driver"] = cache["driver"], "cache"

    # ---- constructor -------------------------------------------------------
    if "constructor" in needed:
        cm = [m for m in ex.of_type("constructor") if _primary_for(m, intent) == "constructor"]
        if cm:
            m = cm[0]
            ids = [forced[m.text]] if m.text in forced else m.cands["constructor"]
            if len(ids) > 1:
                narrowed = lex.constructors_in_years(ids, s_lo, s_hi) if (s_lo or s_hi) else ids
                exact = [i for i in (narrowed or ids) if norm(lex.constructors[i].name) == m.text]
                if len(narrowed) == 1:
                    ids = narrowed
                elif len(exact) == 1:
                    ids = exact
                else:
                    opts = [(i, lex.constructors[i].label) for i in (narrowed or ids)]
                    return Resolution(slots, src, Clarification(
                        "constructor", f"“{m.text.title()}” matches more than one constructor. Which one?", opts,
                        mention=m.text))
            slots["constructor"], src["constructor"] = ids[0], "message"
        elif cache.get("constructor") and (use_cache or "constructor" in req) and intent != "head_to_head":
            slots["constructor"], src["constructor"] = cache["constructor"], "cache"

    # ---- circuit -------------------------------------------------------------
    if "circuit" in needed:
        cm = [m for m in ex.of_type("circuit")]
        ids = None
        if forced.get("circuit"):
            ids = [forced["circuit"]]
        elif cm:
            ids = cm[0].cands["circuit"]
        else:
            rn = ex.of_type("race_name")
            if rn:   # "Hamilton at the British GP" -> circuits that hosted it
                names = set(rn[0].cands["race_name"])
                ids = sorted({r.circuit_id for r in lex.races.values() if r.name in names
                              and (s_lo is None or r.year >= s_lo) and (s_hi is None or r.year <= s_hi)})
        if ids:
            if len(ids) > 1:
                opts = [(i, lex.circuits[i].label) for i in ids]
                return Resolution(slots, src, Clarification("circuit", "That name matches more than one circuit. Which one?", opts))
            slots["circuit"], src["circuit"] = ids[0], "message"
        elif cache.get("circuit") and (use_cache or "circuit" in req):
            slots["circuit"], src["circuit"] = cache["circuit"], "cache"

    # ---- missing required slots -> ask instead of guessing --------------------
    for slot in req:
        if slot == "driver2" and intent == "head_to_head" and "driver" in slots and "driver2" not in slots:
            return Resolution(slots, src, Clarification("driver2", "Which second driver should I compare with "
                                                        f"{lex.drivers[slots['driver']].name}?"))
        if slot not in slots:
            return Resolution(slots, src, Clarification(slot, MISSING_QUESTION[slot]))
    return Resolution(slots, src, None, notes)


MISSING_QUESTION = {
    "driver": "Which driver do you mean? (full name or surname)",
    "driver2": "Which two drivers should I compare?",
    "constructor": "Which constructor (team) do you mean?",
    "circuit": "Which circuit do you mean? (circuit name or city)",
    "race": "Which race do you mean? Please give the Grand Prix name and the year, e.g. “2021 Italian Grand Prix”.",
    "year": "Which season (year) do you mean?",
    "year_pair": "Between which two seasons? e.g. “between 2020 and 2021”.",
}


def _primary_for(m: Mention, intent: str) -> str:
    """Pick the entity type of an ambiguous alias (e.g. 'Williams' = team or driver)."""
    types = set(m.cands)
    if types == {"driver"}:
        return "driver"
    if "driver" in types and "constructor" in types:
        constructor_intent = intent in ("constructor_season_stats", "constructor_reliability")
        if constructor_intent or m.text in CONSTRUCTOR_FIRST:
            return "constructor"
        return "driver"
    if "constructor" in types:
        return "constructor"
    if "driver" in types:
        return "driver"
    return next(iter(types))


def _resolve_race(ex: Extraction, lex: Lexicon, year: int | None, cache: dict):
    """Return (race_id, source, empty_reason) | Clarification | None."""
    rn = ex.of_type("race_name")
    circ = ex.of_type("circuit")
    if year is None and cache.get("race") and (rn or circ):
        year = lex.races[cache["race"]].year            # "what about the Italian GP?"
    toks = norm(ex.text).split()
    gp_after = bool(rn) and any(toks[rn[0].end:rn[0].end + 1] == [w] for w in ("grand", "gp"))
    if circ and year and not gp_after:
        # "at Silverstone in 2020": a circuit + season names every race held there that year
        cid = circ[0].cands["circuit"][0]
        ids = lex.race_by_circuit_year.get((cid, year), [])
        if len(ids) == 1:
            return ids[0], "message", None
        if len(ids) > 1:
            return Clarification("race", f"{lex.circuits[cid].name} held more than one race in {year}. Which one?",
                                 [(i, lex.races[i].label) for i in ids])
    if rn and year:
        names = set(rn[0].cands["race_name"])
        ids = lex.races_for(names, year)
        if not ids:   # same event under its other name that season (2023 "Brazilian" GP = São Paulo GP)
            ids = lex.races_for({e for n in names for e in RACE_EQUIVALENTS.get(n, ())}, year)
        if len(ids) == 1:
            return ids[0], "message", None
        if not ids:
            # a circuit alias may still identify the race (e.g. "Imola 2020")
            if circ:
                ids = lex.race_by_circuit_year.get((circ[0].cands["circuit"][0], year), [])
                if len(ids) == 1:
                    return ids[0], "message", None
            nice = sorted(names)[0]
            return 0, "message", f"There is no {nice} in {year} in the knowledge graph."
        return Clarification("race", "More than one race matches. Which one?",
                             [(i, lex.races[i].label) for i in ids])
    if circ and year:
        cid = circ[0].cands["circuit"][0]
        ids = lex.race_by_circuit_year.get((cid, year), [])
        if len(ids) == 1:
            return ids[0], "message", None
        if len(ids) > 1:
            return Clarification("race", f"{lex.circuits[cid].name} held more than one race in {year}. Which one?",
                                 [(i, lex.races[i].label) for i in ids])
        return 0, "message", f"No race was held at {lex.circuits[cid].name} in {year} according to the knowledge graph."
    if cache.get("race"):
        old = lex.races[cache["race"]]
        if year and year != old.year:                    # "and in 2020?" -> same Grand Prix, new season
            ids = lex.races_for({old.name}, year) or lex.races_for(RACE_EQUIVALENTS.get(old.name, set()), year)
            if len(ids) == 1:
                return ids[0], "cache", None
            if not ids:
                return 0, "cache", f"There is no {old.name} in {year} in the knowledge graph."
        if year is None or year == old.year:
            return cache["race"], "cache", None
    return None
