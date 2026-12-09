"""Deterministic 'direct reading' of retrieved rows.

Used (1) as the answer shown when a language-model call fails or no key is
set, so the user still sees the facts, and (2) as a baseline in the
evaluation.  It only restates values that are in the rows.
"""
from __future__ import annotations

import json

from .kg import KGResult
from .templates import T


def _period(a, b) -> str:
    if a is None and b is None:
        return "all seasons"
    if a == b:
        return f"in {a}"
    return f"{a}–{b}"


def _n(v, word: str) -> str:
    if v == 1:
        return f"{v} {word}"
    return f"{v} {word}es" if word.endswith(("sh", "ch", "s", "x")) else f"{v} {word}s"


def _pos(v) -> str:
    return f"P{v}" if v is not None else "not classified"


def read_rows(template_id: str, rows: list[dict]) -> str:
    if not rows:
        return ""
    r0 = rows[0]
    g = r0.get
    if template_id == "driver_season_stats":
        return (f"{g('driver')} ({_period(g('first_season'), g('last_season'))}): {_n(g('races'), 'race')}, "
                f"{_n(g('points'), 'point')}, {_n(g('wins'), 'win')}, {_n(g('podiums'), 'podium')}, best finish {_pos(g('best_finish'))}.")
    if template_id == "driver_circuit_record":
        return (f"{g('driver')} at {g('circuit')} ({_period(g('first_year'), g('last_year'))}): {_n(g('race_starts'), 'start')}, "
                f"{_n(g('wins'), 'win')}, {_n(g('podiums'), 'podium')}, average finishing position {g('avg_finish_position')}, "
                f"best finish {_pos(g('best_finish'))}.")
    if template_id == "constructor_season_stats":
        return (f"{g('constructor')} ({_period(g('first_season'), g('last_season'))}): {_n(g('races'), 'race')}, "
                f"{_n(g('points'), 'point')}, {_n(g('wins'), 'win')}, {_n(g('podium_finishes'), 'podium finish')}.")
    if template_id == "constructor_reliability":
        return (f"{g('constructor')} ({_period(g('first_season'), g('last_season'))}): {g('classified_finishes')} "
                f"classified finishes out of {g('entries')} entries (finish rate {g('finish_rate')}), "
                f"{g('not_classified')} not classified.")
    if template_id == "constructor_nonfinish_reasons":
        return "Most frequent non-finish reasons: " + ", ".join(
            f"{r['non_finish_reason']} ({r['times']})" for r in rows) + "."
    if template_id in ("h2h_teammates", "h2h_all_races"):
        parts = []
        for r in rows:
            team = r["constructor"] if template_id == "h2h_teammates" else "any team"
            parts.append(f"{r['driver_1']} vs {r['driver_2']} ({team}, {_period(r['first_season'], r['last_season'])}): "
                         f"{_n(r['shared_races'], 'shared race')}; {r['driver_1']} finished ahead {r['driver_1_finished_ahead']} "
                         f"times, {r['driver_2']} {r['driver_2_finished_ahead']} times.")
        return " ".join(parts)
    if template_id == "race_result":
        podium = "; ".join(f"P{r['position']} {r['driver']} ({r['constructor']})" for r in rows)
        return f"{g('season')} {g('race')} at {g('circuit')} ({g('date')}): {podium}."
    if template_id == "circuit_info":
        return (f"{g('circuit')} is in {g('location')}, {g('country')}. It has held {g('races_held')} championship "
                f"races ({_period(g('first_year'), g('last_year'))}).")
    if template_id == "circuit_top_winners":
        return "Most wins there: " + ", ".join(f"{r['driver']} ({r['wins_at_circuit']})" for r in rows) + "."
    if template_id == "qualifying_stats":
        return (f"{g('driver')} ({_period(g('first_season'), g('last_season'))}): {_n(g('pole_positions'), 'pole position')}, "
                f"{_n(g('q3_appearances'), 'Q3 appearance')} in {_n(g('qualifying_sessions'), 'qualifying session')}, average "
                f"qualifying position {g('avg_qualifying_position')}, best {_pos(g('best_qualifying_position'))}.")
    if template_id == "grid_gains":
        movers = "; ".join(f"{r['driver']} grid {r['grid']} → P{r['finish']} ({r['places_gained']:+d})" for r in rows)
        return f"{g('season')} {g('race')}: {movers}."
    if template_id == "grid_gains_driver":
        gained = g("places_gained")
        tail = f"places gained {gained:+d}" if gained is not None else "no places-gained figure (did not finish or pit-lane start)"
        return (f"{g('driver')} at the {g('season')} {g('race')}: grid {g('grid')}, result {g('classification')} "
                f"({g('status')}); {tail}.")
    if template_id == "pit_stops_fastest":
        stops = "; ".join(f"{r['driver']} {r['duration_seconds']} s (stop {r['stop_number']}, lap {r['lap']})" for r in rows)
        return f"Fastest pit stops at the {g('season')} {g('race')}: {stops}."
    if template_id == "pit_stops_summary":
        return (f"{g('total_stops')} pit stops by {g('drivers_who_stopped')} drivers (average {g('avg_stops_per_driver')} "
                f"per driver, most by one driver {g('most_stops_by_one_driver')}).")
    if template_id == "pit_stops_by_driver":
        return "Pit stops per driver: " + ", ".join(
            f"{r['driver']} {r['stops']} (laps {r['first_stop_lap']}\u2013{r['last_stop_lap']})" if r['stops'] > 1
            else f"{r['driver']} 1 (lap {r['first_stop_lap']})" for r in rows) + "."
    if template_id == "season_summary":
        top = "; ".join(f"{r['driver']} {r['points']} points ({_n(r['wins'], 'win')})" for r in rows)
        return f"{g('season')}: {_n(g('races'), 'race')}, {g('drivers')} drivers. Most race points, in order: {top}."
    if template_id == "team_changes":
        moves = "; ".join(f"{r['driver']} ({r['team_in_first_season']} → {r['team_in_second_season']})" for r in rows)
        return f"Drivers whose main team changed: {moves}."
    if template_id == "driver_teams":
        teams = "; ".join(f"{r['constructor']} ({_period(r['first_season'], r['last_season'])}, {r['races']} races)" for r in rows)
        return f"{g('driver')} raced for: {teams}."
    return " | ".join(", ".join(f"{k}: {v}" for k, v in r.items()) for r in rows)


def direct_reading(kg: KGResult) -> str:
    parts = [read_rows(r.template_id, r.rows) for r in kg.retrievals if r.rows]
    scope = " ".join(dict.fromkeys(T[r.template_id].scope for r in kg.retrievals if r.rows))
    text = " ".join(p for p in parts if p)
    return f"{text}\n\n*Scope: {scope}*" if scope else text


def context_block(kg: KGResult) -> str:
    """Retrieved results as they are shown to the language model."""
    out = []
    for r in kg.retrievals:
        t = T[r.template_id]
        out.append(f"[{r.template_id}] {t.description}")
        out.append(f"Scope: {t.scope}")
        if not r.rows:
            out.append("Rows: none")
            continue
        out.append(f"Rows ({len(r.rows)}):")
        for row in r.rows:
            out.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(out)
