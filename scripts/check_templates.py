"""Run every Cypher template on the knowledge graph and compare the rows with an
independent pandas calculation from the CSVs (graphrag/reference.py).

    python scripts/check_templates.py                 # your Neo4j (config.txt / env vars)
    python scripts/check_templates.py --engine kuzu   # the embedded test copy (.kuzu_graph)

Prints one line per case and exits with status 1 if anything differs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from graphrag.kg import KG, KuzuKG, clean_value  # noqa: E402
from graphrag.lexicon import get_lexicon  # noqa: E402
from graphrag.reference import reference  # noqa: E402
from graphrag.templates import T  # noqa: E402


def ids():
    lex = get_lexicon()
    d = {lex.drivers[i].ref: i for i in lex.drivers}
    c = {lex.constructors[i].ref: i for i in lex.constructors}
    k = {lex.circuits[i].ref: i for i in lex.circuits}
    race = lambda name, y: lex.race_by_name_year[(name, y)][0]  # noqa: E731
    return lex, d, c, k, race


def cases():
    lex, D, C, K, R = ids()
    N = None
    full = dict(start_year=N, end_year=N, before_date=N)
    out = []
    for drv, sy, ey in [("hamilton", 2019, 2019), ("max_verstappen", 2023, 2023), ("alonso", N, N),
                        ("michael_schumacher", 2000, 2004), ("senna", N, N), ("leclerc", 2022, 2022), ("norris", N, 2021)]:
        out.append(("driver_season_stats", dict(full, driver_id=D[drv], start_year=sy, end_year=ey)))
        out.append(("qualifying_stats", dict(full, driver_id=D[drv], start_year=sy, end_year=ey)))
        out.append(("driver_teams", dict(driver_id=D[drv], start_year=sy, end_year=ey)))
    out.append(("driver_season_stats", dict(full, driver_id=D["hamilton"], start_year=2021, end_year=2021,
                                            before_date=dt.date(2021, 7, 18))))
    for drv, circ, sy, ey in [("hamilton", "silverstone", N, 2019), ("alonso", "monaco", N, N), ("senna", "monaco", N, N),
                              ("max_verstappen", "zandvoort", N, N), ("leclerc", "monza", 2019, 2024), ("vettel", "suzuka", N, N)]:
        out.append(("driver_circuit_record", dict(full, driver_id=D[drv], circuit_id=K[circ], start_year=sy, end_year=ey)))
    out.append(("driver_circuit_record", dict(full, driver_id=D["norris"], circuit_id=K["miami"], before_date=dt.date(2024, 5, 5))))
    for con, sy, ey in [("ferrari", 2022, 2022), ("mercedes", 2016, 2016), ("red_bull", 2023, 2023), ("mclaren", 2019, 2021),
                        ("williams", 2014, 2021), ("haas", 2019, 2019), ("brawn", N, N), ("renault", 2016, 2018)]:
        out.append(("constructor_season_stats", dict(full, constructor_id=C[con], start_year=sy, end_year=ey)))
        out.append(("constructor_reliability", dict(full, constructor_id=C[con], start_year=sy, end_year=ey)))
        out.append(("constructor_nonfinish_reasons", dict(full, constructor_id=C[con], start_year=sy, end_year=ey)))
    for a, b, con, sy, ey in [("hamilton", "bottas", N, N, N), ("norris", "ricciardo", "mclaren", N, N),
                              ("hamilton", "rosberg", N, N, N), ("max_verstappen", "perez", N, 2022, 2022),
                              ("leclerc", "sainz", "ferrari", N, N), ("vettel", "webber", N, N, N), ("hamilton", "max_verstappen", N, N, N),
                              ("alonso", "massa", "ferrari", N, N)]:
        p = dict(driver_id=D[a], driver2_id=D[b], constructor_id=C[con] if con else N, start_year=sy, end_year=ey)
        out.append(("h2h_teammates", p))
        out.append(("h2h_all_races", {k: v for k, v in p.items() if k != "constructor_id"}))
    for name, y in [("German Grand Prix", 2019), ("Abu Dhabi Grand Prix", 2021), ("Brazilian Grand Prix", 2008),
                    ("Monaco Grand Prix", 2018), ("Qatar Grand Prix", 2023), ("British Grand Prix", 1950),
                    ("Azerbaijan Grand Prix", 2018), ("Hungarian Grand Prix", 2022), ("Miami Grand Prix", 2024)]:
        rid = R(name, y)
        out.append(("race_result", dict(race_id=rid, top_n=3)))
        out.append(("race_result", dict(race_id=rid, top_n=10)))
        out.append(("grid_gains", dict(race_id=rid)))
        out.append(("grid_losses", dict(race_id=rid)))
        out.append(("pit_stops_fastest", dict(race_id=rid, driver_id=N)))
        out.append(("pit_stops_summary", dict(race_id=rid)))
        out.append(("pit_stops_by_driver", dict(race_id=rid, driver_id=N)))
    out.append(("grid_gains_driver", dict(race_id=R("São Paulo Grand Prix", 2021), driver_id=D["hamilton"])))
    out.append(("grid_gains_driver", dict(race_id=R("Belgian Grand Prix", 2023), driver_id=D["max_verstappen"])))
    out.append(("pit_stops_by_driver", dict(race_id=R("British Grand Prix", 2021), driver_id=D["hamilton"])))
    out.append(("pit_stops_fastest", dict(race_id=R("Abu Dhabi Grand Prix", 2021), driver_id=D["max_verstappen"])))
    for circ in ["monza", "monaco", "silverstone", "hungaroring", "suzuka", "interlagos", "americas", "magny_cours"]:
        out.append(("circuit_info", dict(circuit_id=K[circ])))
        out.append(("circuit_top_winners", dict(circuit_id=K[circ])))
    for y in [1950, 1976, 1988, 2005, 2012, 2016, 2021, 2023]:
        out.append(("season_summary", dict(year=y)))
    for a, b in [(2020, 2021), (2018, 2019), (2016, 2017), (2023, 2024), (2009, 2010)]:
        out.append(("team_changes", dict(year_from=a, year_to=b)))
    return out


def norm_rows(rows):
    out = []
    for r in rows:
        nr = {}
        for k, v in r.items():
            v = clean_value(v)
            if isinstance(v, list):
                v = sorted(map(str, v))
            nr[k] = v
        out.append(nr)
    return out


def same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), abs_tol=0.0051)
    return a == b


def compare(got, exp) -> str | None:
    got, exp = norm_rows(got), norm_rows(exp)
    if len(got) != len(exp):
        return f"row count {len(got)} != {len(exp)}"
    for i, (g, e) in enumerate(zip(got, exp)):
        if set(g) != set(e):
            return f"row {i}: columns {sorted(g)} != {sorted(e)}"
        for k in e:
            if not same(g[k], e[k]):
                return f"row {i} column {k}: graph={g[k]!r} pandas={e[k]!r}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["neo4j", "kuzu"], default="neo4j")
    ap.add_argument("--kuzu-path", default=str(ROOT / ".kuzu_graph"))
    args = ap.parse_args()
    kg = KuzuKG(args.kuzu_path) if args.engine == "kuzu" else KG()
    ok, msg = kg.ping()
    print(("connected: " if ok else "CANNOT CONNECT: ") + msg)
    if not ok:
        return 2
    fails = 0
    allc = cases()
    for tid, p in allc:
        try:
            got = kg.query(T[tid].cypher, p)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR {tid} {p}: {exc}"[:300]); fails += 1
            continue
        exp = reference(tid, p)
        diff = compare(got, exp)
        status = "OK  " if diff is None else "DIFF"
        if diff:
            fails += 1
        shown = {k: v for k, v in p.items() if v is not None}
        print(f"{status} {tid:<30} {str(shown)[:70]:<70} rows={len(got)}" + (f"  <- {diff}" if diff else ""))
        if T[tid].graphical and got:
            try:
                g = kg.graph(T[tid].graph_cypher, p)
                if not g["nodes"] or not g["edges"]:
                    print(f"DIFF {tid} graph query returned no nodes/edges"); fails += 1
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR {tid} graph query: {exc}"[:300]); fails += 1
    print(f"\n{len(allc) - fails}/{len(allc)} template cases match the independent pandas calculation.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
