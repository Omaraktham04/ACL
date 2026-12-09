"""Independent pandas implementation of every Cypher template, computed
directly from the Milestone 2 CSVs.  Used by scripts/check_templates.py to
verify that the graph (Neo4j, or the Kùzu test copy) returns the same rows as a
second, separately written calculation."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR

MISSING = {"", "\\N", "\\n", "NULL", "null"}


def _read(name: str, data_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(data_dir / f"{name}.csv", dtype=str, keep_default_na=False, encoding="utf-8")
    for c in df.columns:
        df[c] = df[c].str.strip()
        df.loc[df[c].isin(MISSING), c] = np.nan
    return df


def _num(df, cols, kind=float):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if kind is int:
            df[c] = df[c].astype("Int64")
    return df


@lru_cache(maxsize=1)
def tables(data_dir: str | None = None) -> dict[str, pd.DataFrame]:
    d = Path(data_dir) if data_dir else DATA_DIR
    t = {n: _read(n, d) for n in ["drivers", "constructors", "circuits", "status", "races", "results",
                                   "qualifying", "pit_stops"]}
    _num(t["drivers"], ["driverId"], int)
    t["drivers"]["name"] = t["drivers"].forename + " " + t["drivers"].surname
    _num(t["constructors"], ["constructorId"], int)
    _num(t["circuits"], ["circuitId"], int)
    _num(t["circuits"], ["lat", "lng"])
    _num(t["status"], ["statusId"], int)
    _num(t["races"], ["raceId", "year", "round", "circuitId"], int)
    t["races"]["date"] = pd.to_datetime(t["races"]["date"]).dt.date
    _num(t["results"], ["resultId", "raceId", "driverId", "constructorId", "grid", "position", "positionOrder",
                        "statusId", "laps"], int)
    _num(t["results"], ["points"])
    _num(t["qualifying"], ["qualifyId", "raceId", "driverId", "constructorId", "position"], int)
    _num(t["pit_stops"], ["raceId", "driverId", "stop", "lap", "milliseconds"], int)
    r = (t["results"].merge(t["races"][["raceId", "year", "round", "date", "name", "circuitId"]], on="raceId")
         .merge(t["drivers"][["driverId", "name"]].rename(columns={"name": "driver"}), on="driverId")
         .merge(t["constructors"][["constructorId", "name"]].rename(columns={"name": "constructor"}), on="constructorId")
         .merge(t["status"], on="statusId"))
    t["res"] = r
    return t


def _filt(df, p, year_col="year"):
    m = pd.Series(True, index=df.index)
    if p.get("start_year") is not None:
        m &= df[year_col] >= p["start_year"]
    if p.get("end_year") is not None:
        m &= df[year_col] <= p["end_year"]
    if p.get("before_date") is not None:
        m &= df["date"] < p["before_date"]
    return df[m]


def _i(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA else int(x)


def reference(tid: str, p: dict) -> list[dict]:
    t = tables()
    res = t["res"]
    if tid in ("driver_season_stats", "driver_circuit_record", "qualifying_stats", "driver_teams"):
        name = t["drivers"].set_index("driverId").name.get(p["driver_id"])
    if tid == "driver_season_stats":
        x = _filt(res[res.driverId == p["driver_id"]], p)
        if x.empty:
            return []
        return [dict(driver=name, first_season=int(x.year.min()), last_season=int(x.year.max()),
                     races=int(x.raceId.nunique()), points=float(x.points.sum()), wins=int((x.position == 1).sum()),
                     podiums=int((x.position <= 3).sum()), best_finish=_i(x.position.min()))]
    if tid == "driver_circuit_record":
        x = _filt(res[(res.driverId == p["driver_id"]) & (res.circuitId == p["circuit_id"])], p)
        x = x[~x.status.isin(["Did not qualify", "Did not prequalify", "Withdrew"])]
        if x.empty:
            return []
        cname = t["circuits"].set_index("circuitId").name[p["circuit_id"]]
        return [dict(driver=name, circuit=cname, first_year=int(x.year.min()), last_year=int(x.year.max()),
                     race_starts=int(x.raceId.nunique()), wins=int((x.position == 1).sum()),
                     podiums=int((x.position <= 3).sum()),
                     avg_finish_position=round(float(x.positionOrder.sum()) / len(x), 2),
                     best_finish=_i(x.position.min()), points=float(x.points.sum()))]
    if tid == "constructor_season_stats":
        x = _filt(res[res.constructorId == p["constructor_id"]], p)
        if x.empty:
            return []
        return [dict(constructor=x.constructor.iloc[0], first_season=int(x.year.min()), last_season=int(x.year.max()),
                     races=int(x.raceId.nunique()), car_entries=len(x), points=float(x.points.sum()),
                     wins=int((x.position == 1).sum()), podium_finishes=int((x.position <= 3).sum()))]
    fin = lambda s: (s == "Finished") | s.str.startswith("+")  # noqa: E731
    if tid == "constructor_reliability":
        x = _filt(res[res.constructorId == p["constructor_id"]], p)
        if x.empty:
            return []
        c = int(fin(x.status).sum())
        return [dict(constructor=x.constructor.iloc[0], first_season=int(x.year.min()), last_season=int(x.year.max()),
                     entries=len(x), classified_finishes=c, not_classified=len(x) - c,
                     finish_rate=round(c / len(x), 3))]
    if tid == "constructor_nonfinish_reasons":
        x = _filt(res[res.constructorId == p["constructor_id"]], p)
        x = x[~fin(x.status)]
        g = x.groupby("status").size().reset_index(name="times").sort_values(["times", "status"], ascending=[False, True])
        return [dict(non_finish_reason=r.status, times=int(r.times)) for r in g.head(5).itertuples()]
    if tid in ("h2h_teammates", "h2h_all_races"):
        a = _filt(res[res.driverId == p["driver_id"]], p)
        b = res[res.driverId == p["driver2_id"]][["raceId", "constructorId", "positionOrder", "driver"]]
        keys = ["raceId", "constructorId"] if tid == "h2h_teammates" else ["raceId"]
        j = a.merge(b, on=keys, suffixes=("_a", "_b"))
        if tid == "h2h_teammates" and p.get("constructor_id") is not None:
            j = j[j.constructorId == p["constructor_id"]]
        if j.empty:
            return []
        groups = j.groupby("constructor") if tid == "h2h_teammates" else [("any team (never team-mates in this period)", j)]
        out = []
        for cname, g in groups:
            out.append(dict(driver_1=g.driver_a.iloc[0], driver_2=g.driver_b.iloc[0], constructor=cname,
                            first_season=int(g.year.min()), last_season=int(g.year.max()),
                            shared_races=int(g.raceId.nunique()),
                            driver_1_finished_ahead=int((g.positionOrder_a < g.positionOrder_b).sum()),
                            driver_2_finished_ahead=int((g.positionOrder_b < g.positionOrder_a).sum())))
        out.sort(key=lambda r: (-r["shared_races"], r["constructor"]))
        return out[:5]
    if tid == "race_result":
        x = res[(res.raceId == p["race_id"]) & res.position.notna() & (res.position <= p["top_n"])].sort_values("position")
        cname = t["circuits"].set_index("circuitId").name
        return [dict(season=int(r.year), race=r.name, date=r.date.isoformat(), circuit=cname[r.circuitId],
                     position=int(r.position), driver=r.driver, constructor=r.constructor, grid=_i(r.grid),
                     points=float(r.points)) for r in x.head(10).itertuples()]
    if tid == "circuit_info":
        c = t["circuits"].set_index("circuitId").loc[p["circuit_id"]]
        rr = t["races"][t["races"].circuitId == p["circuit_id"]]
        return [dict(circuit=c["name"], location=c.location, country=c.country, latitude=float(c.lat),
                     longitude=float(c.lng), races_held=len(rr), first_year=_i(rr.year.min()) if len(rr) else None,
                     last_year=_i(rr.year.max()) if len(rr) else None, grand_prix_names=sorted(set(rr.name)))]
    if tid == "circuit_top_winners":
        x = res[(res.circuitId == p["circuit_id"]) & (res.position == 1)]
        g = x.groupby("driver").agg(wins_at_circuit=("raceId", "nunique"), last_win=("year", "max")).reset_index()
        g = g.sort_values(["wins_at_circuit", "last_win", "driver"], ascending=[False, False, True])
        return [dict(driver=r.driver, wins_at_circuit=int(r.wins_at_circuit), last_win=int(r.last_win))
                for r in g.head(5).itertuples()]
    if tid == "qualifying_stats":
        q = t["qualifying"].merge(t["races"][["raceId", "year", "date"]], on="raceId")
        x = _filt(q[q.driverId == p["driver_id"]], p)
        if x.empty:
            return []
        return [dict(driver=name, first_season=int(x.year.min()), last_season=int(x.year.max()),
                     qualifying_sessions=int(x.raceId.nunique()), pole_positions=int((x.position == 1).sum()),
                     q3_appearances=int(x.q3.notna().sum()), avg_qualifying_position=round(float(x.position.mean()), 2),
                     best_qualifying_position=_i(x.position.min()))]
    if tid in ("grid_gains", "grid_losses"):
        x = res[(res.raceId == p["race_id"]) & (res.grid > 0) & res.position.notna()].copy()
        x["places_gained"] = (x.grid - x.position).astype(int)
        x = x.sort_values(["places_gained", "position", "driver"], ascending=[tid == "grid_losses", True, True])
        return [dict(race=r.name, season=int(r.year), driver=r.driver, grid=int(r.grid), finish=int(r.position),
                     places_gained=int(r.places_gained)) for r in x.head(5).itertuples()]
    if tid == "grid_gains_driver":
        x = res[(res.raceId == p["race_id"]) & (res.driverId == p["driver_id"])]
        out = []
        for r in x.head(3).itertuples():
            pos = _i(r.position)
            gained = int(r.grid - r.position) if pos is not None and r.grid > 0 else None
            out.append(dict(race=r.name, season=int(r.year), driver=r.driver, grid=_i(r.grid), finish=pos,
                            classification=r.positionText, status=r.status, places_gained=gained))
        return out
    ps = t["pit_stops"].merge(t["races"][["raceId", "year", "name"]], on="raceId") \
        .merge(t["drivers"][["driverId", "name"]].rename(columns={"name": "driver"}), on="driverId")
    if tid == "pit_stops_fastest":
        x = ps[(ps.raceId == p["race_id"]) & ps.milliseconds.notna()]
        if p.get("driver_id") is not None:
            x = x[x.driverId == p["driver_id"]]
        x = x.sort_values(["milliseconds", "driver", "lap"])
        return [dict(race=r.name, season=int(r.year), driver=r.driver, stop_number=int(r.stop), lap=int(r.lap),
                     duration_seconds=r.duration, milliseconds=int(r.milliseconds)) for r in x.head(5).itertuples()]
    if tid == "pit_stops_summary":
        x = ps[ps.raceId == p["race_id"]]
        if x.empty:
            return []
        g = x.groupby("driverId").size()
        return [dict(race=x.name.iloc[0], season=int(x.year.iloc[0]), drivers_who_stopped=len(g),
                     total_stops=int(g.sum()), avg_stops_per_driver=round(g.sum() / len(g), 2),
                     most_stops_by_one_driver=int(g.max()))]
    if tid == "pit_stops_by_driver":
        x = ps[ps.raceId == p["race_id"]]
        if p.get("driver_id") is not None:
            x = x[x.driverId == p["driver_id"]]
        g = x.groupby(["driver", "name", "year"]).agg(stops=("stop", "size"), first_stop_lap=("lap", "min"),
                                                      last_stop_lap=("lap", "max")).reset_index()
        g = g.sort_values(["stops", "driver"], ascending=[False, True])
        return [dict(race=r.name, season=int(r.year), driver=r.driver, stops=int(r.stops),
                     first_stop_lap=int(r.first_stop_lap), last_stop_lap=int(r.last_stop_lap))
                for r in g.head(25).itertuples()]
    if tid == "season_summary":
        y = p["year"]
        races = int((t["races"].year == y).sum())
        x = res[res.year == y]
        if x.empty or races == 0:
            return []
        g = x.groupby("driver").agg(points=("points", "sum"), wins=("position", lambda s: int((s == 1).sum()))).reset_index()
        g = g.sort_values(["points", "wins", "driver"], ascending=[False, False, True])
        return [dict(season=y, races=races, drivers=int(x.driverId.nunique()), driver=r.driver, points=float(r.points),
                     wins=int(r.wins)) for r in g.head(5).itertuples()]
    if tid == "team_changes":
        a, b = p["year_from"], p["year_to"]
        x = res[res.year.isin([a, b])]
        g = x.groupby(["driverId", "driver", "year", "constructorId", "constructor"]).size().reset_index(name="n")
        g = g.sort_values(["driverId", "year", "n", "constructorId"], ascending=[True, True, False, True])
        main = g.drop_duplicates(["driverId", "year"])
        piv = main.pivot_table(index=["driverId", "driver"], columns="year", values="constructor", aggfunc="first")
        ids = main.pivot_table(index=["driverId", "driver"], columns="year", values="constructorId", aggfunc="first")
        out = []
        if a in ids.columns and b in ids.columns:
            for (did, dname), row in ids.iterrows():
                if pd.notna(row[a]) and pd.notna(row[b]) and row[a] != row[b]:
                    out.append(dict(driver=dname, team_in_first_season=piv.loc[(did, dname), a],
                                    team_in_second_season=piv.loc[(did, dname), b]))
        out.sort(key=lambda r: r["driver"])
        return out[:30]
    if tid == "driver_teams":
        x = _filt(res[res.driverId == p["driver_id"]], p)
        g = x.groupby("constructor").agg(first_season=("year", "min"), last_season=("year", "max"),
                                         races=("raceId", "nunique")).reset_index()
        g = g.sort_values(["first_season", "constructor"])
        return [dict(driver=name, constructor=r.constructor, first_season=int(r.first_season),
                     last_season=int(r.last_season), races=int(r.races)) for r in g.head(20).itertuples()]
    raise KeyError(tid)
