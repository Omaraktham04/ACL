"""Prediction path: pre-fill the inputs, score the Milestone 1 model, collect
pre-race graph facts (races strictly before the scored race) and build the
payload the language model turns into a plain-language explanation."""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

from ..kg import BaseKG
from ..lexicon import Lexicon
from ..readers import read_rows
from .features import FIELDS, apply_overrides, feature_table, value_text
from .model import PodiumModel, Prediction


@dataclass
class Prefill:
    values: dict                         # feature -> value shown in the form
    sources: dict                        # feature -> message | computed | imputed | default
    model_values: dict                   # feature -> value given to the model (NaN = let the model impute)
    driver_id: int | None = None
    race_id: int | None = None
    constructor_id: int | None = None
    in_data: bool = False
    actual: dict | None = None           # actual result (only shown after the prediction)
    notes: list = field(default_factory=list)


def prefill(model: PodiumModel, lex: Lexicon, driver_id: int | None, race_id: int | None,
            given: dict | None = None) -> Prefill:
    given = {k: v for k, v in (given or {}).items() if v is not None}
    ft = feature_table()
    values, sources, notes = {}, {}, []
    row = None
    if driver_id and race_id:
        hit = ft[(ft.raceId == race_id) & (ft.driverId == driver_id)]
        if len(hit):
            row = hit.iloc[0]
        else:
            notes.append(f"{lex.drivers[driver_id].name} has no entry for the {lex.races[race_id].label} in the "
                         "Milestone 1 data, so the inputs start from the training medians.")
    model_values = {}
    for f in model.features:
        v = None if row is None else row[f]
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            values[f], sources[f], model_values[f] = float(v), "computed", float(v)
        elif row is not None:
            values[f], sources[f], model_values[f] = float(model.medians[f]), "imputed", float("nan")
        else:
            values[f], sources[f], model_values[f] = float(model.medians[f]), "default", float(model.medians[f])
    if given:
        merged, dnotes = apply_overrides(values, given)
        for f in FIELDS:
            if merged[f] != values[f] or f in given:
                values[f] = merged[f]
                model_values[f] = merged[f]
                sources[f] = "message" if f in given else "derived"
        notes += dnotes
    actual = None
    constructor_id = None
    if row is not None:
        constructor_id = int(row.constructorId)
        actual = {"position": row.positionText, "position_order": int(row.positionOrder), "status": row.status,
                  "podium": bool(row.podium)}
    return Prefill(values, sources, model_values, driver_id, race_id, constructor_id, row is not None, actual, notes)


def pre_race_facts(kg: BaseKG | None, lex: Lexicon, driver_id: int | None, race_id: int | None,
                   constructor_id: int | None) -> tuple[list[str], list]:
    """Graph facts restricted to races strictly before the scored race."""
    if kg is None or not driver_id or not race_id:
        return [], []
    race = lex.races[race_id]
    before = dt.date.fromisoformat(race.date)
    facts, retrievals = [], []
    jobs = [("driver_circuit_record", {"driver": driver_id, "circuit": race.circuit_id, "before_date": before},
             "At this circuit before this race"),
            ("driver_season_stats", {"driver": driver_id, "season": (race.year, race.year), "before_date": before},
             f"Earlier in {race.year}")]
    if constructor_id:
        jobs.append(("constructor_reliability", {"constructor": constructor_id, "season": (race.year, race.year),
                                                 "before_date": before}, f"Team reliability earlier in {race.year}"))
    for tid, slots, prefix in jobs:
        r = kg.run_template(tid, slots, with_graph=False)
        retrievals.append(r)
        if r.rows and not r.error:
            facts.append(f"{prefix}: {read_rows(tid, r.rows)}")
        elif not r.error:
            facts.append(f"{prefix}: no earlier races in the knowledge graph.")
    return facts, retrievals


def _vt(f: str, v) -> str:
    if f == "quali_gap_pct" and v is not None and not (isinstance(v, float) and math.isnan(v)):
        return f"{float(v):.2f}%"
    return value_text(f, v)


def payload(pred: Prediction, driver: str, race: str, shown_values: dict, facts: list[str], global_findings: str,
            top_k: int = 4) -> dict:
    contrib = sorted(pred.contributions.items(), key=lambda kv: -abs(kv[1]))
    pos = [(f, c) for f, c in contrib if c > 0][:top_k]
    neg = [(f, c) for f, c in contrib if c < 0][:top_k]
    mk = lambda f, c: {"feature": f, "label": FIELDS[f].label, "value_text": _vt(f, shown_values.get(f)), "pp": c * 100}  # noqa: E731
    return {
        "driver": driver, "race": race,
        "probability_pct": round(pred.probability * 100, 1), "threshold_pct": round(pred.threshold * 100, 1),
        "base_pct": round(pred.base_value * 100, 1),
        "predicted_class": "podium" if pred.predicted_podium else "no podium",
        "features": [{"feature": f, "label": FIELDS[f].label, "value_text": _vt(f, shown_values.get(f))} for f in FIELDS],
        "positive": [mk(f, c) for f, c in pos], "negative": [mk(f, c) for f, c in neg],
        "global_findings": global_findings, "graph_facts": facts,
        "top_features": [f for f, _ in contrib[:3]],
    }


def template_explanation(p: dict) -> str:
    """Deterministic explanation shown when the language-model call fails."""
    up = ", ".join(f"{c['label'].lower()} ({c['value_text']}, +{c['pp']:.1f} pp)" for c in p["positive"][:3]) or "none"
    down = ", ".join(f"{c['label'].lower()} ({c['value_text']}, {c['pp']:.1f} pp)" for c in p["negative"][:3]) or "none"
    txt = (f"The model gives {p['driver']} a {p['probability_pct']}% podium probability at the {p['race']} "
           f"(threshold {p['threshold_pct']}%, so the predicted class is {p['predicted_class']}). Starting from the "
           f"model's average of {p['base_pct']}%, the inputs that pushed the estimate up most were {up}; the ones that "
           f"pulled it down were {down}. These numbers show what the model relied on for this estimate, not what "
           f"happens in the race.")
    if p.get("graph_facts"):
        txt += " Pre-race fact from the knowledge graph: " + p["graph_facts"][0]
    return txt
