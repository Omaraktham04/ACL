"""Pre-race features for the podium model, computed from the Milestone 1 CSVs
with the Milestone 1 code (f1podium.entries + f1podium.features), so the
leakage rules are exactly the same: standings come from the previous round,
every rolling/expanding history is shifted by one race, and nothing from the
race being scored (finish, points, status, laps) is used.

The cleaned Milestone 1 tables live in m1_artifacts/clean/.  The feature table
for every driver-race (1950-2024) is built once and cached in
m1_artifacts/feature_table.pkl.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..config import M1_DIR

CLEAN_TABLES = ["results_unique", "races", "circuits", "drivers", "constructors", "status", "qualifying",
                "driver_standings", "constructor_standings"]


def load_clean(m1_dir: Path = M1_DIR) -> dict[str, pd.DataFrame]:
    """Read the cleaned M1 tables back with the dtypes the M1 code expects."""
    from f1podium import cleaning

    d = Path(m1_dir) / "clean"
    out = {}
    for t in CLEAN_TABLES:
        df = pd.read_csv(d / f"{t}.csv.gz", low_memory=False)
        schema = cleaning.SCHEMA["results" if t == "results_unique" else t]
        for c in schema.get("int", []):
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
        for c in schema.get("float", []):
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        for c in schema.get("date", []):
            if c in df:
                df[c] = pd.to_datetime(df[c], errors="coerce")
        out[t] = df
    out["results_u"] = out.pop("results_unique")
    return out


def build_feature_table(m1_dir: Path = M1_DIR) -> pd.DataFrame:
    from f1podium import entries, features

    clean = load_clean(m1_dir)
    ent = entries.build_entries(clean)
    feat = features.build_features(ent, clean["driver_standings"], clean["constructor_standings"], clean["races"])
    keep = ["raceId", "driverId", "constructorId", "year", "round", "date", "name", "circuitId", "circuit_name",
            "driverRef", "forename", "surname", "constructor", "grid", "positionOrder", "positionText", "status",
            "podium"] + features.FEATURES
    keep = [c for c in keep if c in feat.columns]
    return feat[keep].copy()


@lru_cache(maxsize=1)
def feature_table(m1_dir: str | None = None) -> pd.DataFrame:
    m1 = Path(m1_dir) if m1_dir else M1_DIR
    cache = m1 / "feature_table.pkl"
    if cache.is_file():
        return pd.read_pickle(cache)
    ft = build_feature_table(m1)
    try:
        ft.to_pickle(cache)
    except OSError:
        pass
    return ft


# ---------------------------------------------------------------------------
# field metadata: plain-English labels, allowed ranges (from the data), kinds
# ---------------------------------------------------------------------------
@dataclass
class FieldInfo:
    name: str
    label: str
    kind: str            # int | float | binary | rate
    lo: float
    hi: float
    help: str = ""
    aliases: list = field(default_factory=list)   # words an explanation may use for this feature


FIELDS: dict[str, FieldInfo] = {f.name: f for f in [
    FieldInfo("grid_pos", "Grid position", "int", 1, 34, "Starting slot (pit-lane starters use the field size).",
              ["grid", "starting position", "starting slot", "started", "starts from", "start from"]),
    FieldInfo("pitlane_start", "Pit-lane start (1 = yes)", "binary", 0, 1, "1 if the car starts from the pit lane.",
              ["pit lane", "pit-lane"]),
    FieldInfo("quali_pos", "Qualifying position", "int", 1, 34, "Classified qualifying position.",
              ["qualifying position", "qualified", "qualifying result", "pole", "qualifying"]),
    FieldInfo("quali_gap_pct", "Gap to pole (%)", "float", 0, 50, "Best qualifying lap vs pole lap, in percent "
              "(half the field is within 1.7%; above about 7% usually means no representative lap).",
              ["gap to pole", "gap", "pole time", "qualifying pace", "off the pole", "behind pole"]),
    FieldInfo("grid_penalty", "Grid penalty (grid - qualifying)", "int", -33, 33,
              "Positive when the car starts behind its qualifying position.", ["penalty", "grid penalty", "places lost on the grid"]),
    FieldInfo("teammate_quali_diff", "Qualifying vs team-mate (positions)", "float", -33, 33,
              "Own qualifying position minus team-mate's; negative = ahead.", ["team-mate", "teammate"]),
    FieldInfo("drv_pts_share", "Driver points / leader's points", "rate", 0, 1, "Driver standings before the race.",
              ["driver's points", "points share", "championship points", "points tally", "share of the leader"]),
    FieldInfo("drv_champ_pos", "Driver championship position", "int", 1, 60, "Position in the standings before the race.",
              ["championship position", "standings", "championship"]),
    FieldInfo("drv_season_wins", "Driver wins this season so far", "int", 0, 25, "", ["wins this season", "season wins", "wins so far"]),
    FieldInfo("con_pts_share", "Team points / leading team's points", "rate", 0, 1, "Constructor standings before the race.",
              ["team's points", "constructor points", "team points", "car strength", "constructor's points", "team standing"]),
    FieldInfo("con_champ_pos", "Team championship position", "int", 1, 25, "", ["team's championship", "constructor position", "constructors' championship"]),
    FieldInfo("prev_season_drv_pos", "Driver's final position last season", "int", 1, 60, "",
              ["last season", "previous season", "last year"]),
    FieldInfo("prev_season_con_pos", "Team's final position last season", "int", 1, 25, "",
              ["team's last season", "team's previous season", "constructor last season", "team finished last year"]),
    FieldInfo("first_round", "First round of the season (1 = yes)", "binary", 0, 1, "", ["first round", "season opener", "opening race"]),
    FieldInfo("drv_podium_rate_5", "Driver podium rate, last 5 races", "rate", 0, 1, "",
              ["recent podiums", "podium rate", "last five races", "last 5 races", "recent form", "form"]),
    FieldInfo("drv_avg_finish_5", "Driver average finish, last 5 races", "float", 1, 40, "",
              ["average finish", "recent finishes", "recent results"]),
    FieldInfo("drv_dnf_rate_5", "Driver DNF rate, last 5 races", "rate", 0, 1, "", ["dnf", "retirements", "did not finish"]),
    FieldInfo("drv_avg_grid_5", "Driver average grid, last 5 races", "float", 1, 40, "", ["average grid", "recent grid", "recent starting"]),
    FieldInfo("con_podium_rate_5", "Team podium rate, last 5 races", "rate", 0, 1, "", ["team's podium", "team podium", "team's recent podiums"]),
    FieldInfo("con_best_finish_5", "Team best finish, avg of last 5 races", "float", 1, 40, "",
              ["team's best finish", "team's recent results", "team best finish", "best team finish"]),
    FieldInfo("con_mech_dnf_rate_10", "Team mechanical DNF rate, last 10 races", "rate", 0, 1, "",
              ["mechanical", "reliability", "breakdowns"]),
    FieldInfo("drv_prior_starts", "Driver's previous starts", "int", 0, 450, "", ["experience", "starts", "career starts"]),
    FieldInfo("drv_career_podium_rate", "Driver career podium rate", "rate", 0, 1, "", ["career podium", "career"]),
    FieldInfo("drv_circuit_starts", "Driver's previous starts at this circuit", "int", 0, 40, "",
              ["starts at this circuit", "at this track", "circuit experience"]),
    FieldInfo("drv_circuit_podium_rate", "Driver podium rate at this circuit", "rate", 0, 1, "",
              ["podium rate at this circuit", "record at this circuit", "at this track", "here before"]),
    FieldInfo("driver_age", "Driver age (years)", "float", 16, 60, "", ["age", "years old"]),
    FieldInfo("home_race", "Home race (1 = yes)", "binary", 0, 1, "", ["home race", "home grand prix", "home"]),
    FieldInfo("field_size", "Cars in the race", "int", 10, 40, "", ["field size", "number of cars", "cars in the race"]),
]}


def value_text(name: str, v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "not available"
    f = FIELDS[name]
    if f.kind == "binary":
        return "yes" if float(v) >= 0.5 else "no"
    if f.kind == "rate":
        return f"{float(v) * 100:.0f}%"
    if f.kind == "int":
        return f"{float(v):.0f}"
    return f"{float(v):.2f}"


def validate(values: dict) -> list[str]:
    """Error messages for missing or out-of-range manual inputs (empty = valid)."""
    errors = []
    for name, f in FIELDS.items():
        v = values.get(name)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            errors.append(f"{f.label}: missing value.")
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            errors.append(f"{f.label}: not a number.")
            continue
        if not (f.lo <= x <= f.hi):
            errors.append(f"{f.label}: {x:g} is outside the allowed range {f.lo:g}–{f.hi:g}.")
        elif f.kind in ("int", "binary") and abs(x - round(x)) > 1e-9:
            errors.append(f"{f.label}: must be a whole number.")
    return errors


# ---------------------------------------------------------------------------
# pre-race information written in a chat message
# ---------------------------------------------------------------------------
_NUM_WORDS = {"no": 0, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_N = r"(\d{1,2}|no|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_ORDN = r"(?:p)?(\d{1,2})(?:st|nd|rd|th)?"


def _num(tok: str) -> float:
    return float(_NUM_WORDS.get(tok, tok))


def parse_prerace(text: str) -> dict[str, float]:
    """Pre-race facts a user may state in a prediction request, mapped to model inputs.

    Grid and qualifying positions are read by entities.parse_positions; this adds the other
    inputs a fan is likely to mention: pit-lane start, home race, season opener, championship
    positions, wins so far, gap to pole, recent podiums / DNFs, career start number and age.
    Values are validated like manual inputs before anything is scored."""
    t = " ".join((text or "").lower().replace("\u2019", "'").split())
    out: dict[str, float] = {}
    if re.search(r"\bpit[- ]?lane\b", t):
        out["pitlane_start"] = 1.0
    if re.search(r"\bnot (?:at )?(?:his|her|their|a) home (?:race|grand prix|gp)\b", t):
        out["home_race"] = 0.0
    elif re.search(r"\b(?:his|her|their|a) home (?:race|grand prix|gp)\b|\bat home\b|\bhome crowd\b", t):
        out["home_race"] = 1.0
    if re.search(r"\b(?:season opener|opening race|first race of the (?:season|year))\b", t):
        out["first_round"] = 1.0
    m = re.search(rf"\b{_ORDN} (?:place )?in the constructors'? (?:championship|standings)\b", t) \
        or re.search(rf"\b(?:team|constructor) (?:is |are |sits )?{_ORDN} in the (?:championship|standings)\b", t)
    if m:
        out["con_champ_pos"] = float(m.group(1))
        t = t[:m.start()] + " " + t[m.end():]
    if re.search(r"\b(?:leads|leading|leader of|tops|top of) the (?:drivers'? )?(?:championship|standings)\b"
                 r"|\bchampionship leader\b", t):
        out["drv_champ_pos"] = 1.0
    else:
        m = re.search(rf"\b{_ORDN} (?:place )?in the (?:drivers'? )?(?:championship|standings)\b", t)
        if m:
            out["drv_champ_pos"] = float(m.group(1))
    m = re.search(rf"\b{_N} (?:race )?wins? (?:so far|this season|this year)\b", t) \
        or re.search(rf"\bwon {_N} (?:races? |grands? prix |times )?(?:so far|this season|this year)\b", t)
    if m:
        out["drv_season_wins"] = _num(m.group(1))
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*%\s*(?:off|behind|from|slower than|down on|away from) (?:the )?pole\b", t) \
        or re.search(r"\bgap to pole (?:of |was |is )?(\d+(?:\.\d+)?)\s*%", t)
    if m:
        out["quali_gap_pct"] = float(m.group(1))
    m = re.search(rf"\b{_N} podiums? in (?:his |her |the )?last (?:5|five) races\b", t)
    if m:
        out["drv_podium_rate_5"] = round(_num(m.group(1)) / 5, 3)
    m = re.search(rf"\b{_N} (?:dnfs?|retirements?) in (?:his |her |the )?last (?:5|five) races\b", t)
    if m:
        out["drv_dnf_rate_5"] = round(_num(m.group(1)) / 5, 3)
    m = re.search(r"\b(\d{1,3})(?:st|nd|rd|th) (?:career )?(?:start|race|grand prix)\b", t)
    if m:
        out["drv_prior_starts"] = float(int(m.group(1)) - 1)
    m = re.search(r"\b(\d{2}) years? old\b|\baged (\d{2})\b", t)
    if m:
        out["driver_age"] = float(m.group(1) or m.group(2))
    return out


def apply_overrides(base: dict, given: dict) -> tuple[dict, list[str]]:
    """User-supplied values override computed ones; features derived from them
    are recomputed with the Milestone 1 formulas (grid_penalty = grid_pos -
    quali_pos; a pit-lane starter's grid_pos is the field size)."""
    out = dict(base)
    notes = []
    for k, v in given.items():
        if v is not None and k in FIELDS:
            out[k] = float(v)
    if given.get("pitlane_start") == 1 and "grid_pos" not in given:
        out["grid_pos"] = out.get("field_size", out.get("grid_pos"))
        given = dict(given, grid_pos=out["grid_pos"])
        notes.append("pit-lane start: grid_pos set to the field size, as in Milestone 1")
    if "grid_pos" in given or "quali_pos" in given:
        g, q = out.get("grid_pos"), out.get("quali_pos")
        if g is not None and q is not None and not (math.isnan(g) or math.isnan(q)):
            out["grid_penalty"] = float(g) - float(q)
            notes.append("grid_penalty recomputed as grid_pos - quali_pos")
        if "grid_pos" in given and given.get("grid_pos") is not None and given.get("pitlane_start") != 1:
            out["pitlane_start"] = 0.0
    return out, notes
