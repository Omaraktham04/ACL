"""Build the *test copy* of the Milestone 2 knowledge graph in the embedded Kùzu engine.

The application itself uses Neo4j (built with kg/Create_kg.py).  This script
loads the same CSVs with the same conversion code -- it imports kg/Create_kg.py
and reuses its property specs, type converters and missing-value rules -- into
the same labels, relationship types and directions, so automated tests and the
evaluation can run where no Neo4j server is available.

Usage:  python scripts/build_test_graph.py [--data data] [--out .kuzu_graph]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_m2_module():
    spec = importlib.util.spec_from_file_location("create_kg", ROOT / "kg" / "Create_kg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # only definitions run; main() is guarded
    return mod


def kuzu_type(conv, m) -> str:
    return {m.to_int: "INT64", m.to_float: "DOUBLE", m.to_date: "DATE", m.to_str: "STRING"}[conv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / ".kuzu_graph"))
    args = ap.parse_args()
    import kuzu

    m = load_m2_module()
    data = Path(args.data)
    os.chdir(data)                       # Create_kg.find_file looks in the working directory
    m.BASE_DIR = str(data)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out) if out.is_dir() else out.unlink()
    db = kuzu.Database(str(out))
    conn = kuzu.Connection(db)
    tmp = Path(tempfile.mkdtemp())

    specs = {"Driver": (m.DRIVER, "driverId", "drivers.csv"), "Constructor": (m.CONSTRUCTOR, "constructorId", "constructors.csv"),
             "Circuit": (m.CIRCUIT, "circuitId", "circuits.csv"), "Season": (m.SEASON, "year", "seasons.csv"),
             "Status": (m.STATUS, "statusId", "status.csv"), "Race": (m.RACE, "raceId", "races.csv"),
             "Result": (m.RESULT, "resultId", "results.csv"), "Qualifying": (m.QUALIFYING, "qualifyId", "qualifying.csv"),
             "PitStop": (m.PITSTOP, "eventId", "pit_stops.csv")}
    csv_rows = {}
    for label, (spec, key, fname) in specs.items():
        rows = m.read_csv(fname)
        csv_rows[label] = rows
        cols = [(p, kuzu_type(conv, m)) for p, _, conv in spec]
        if label == "PitStop":
            cols = [("eventId", "STRING")] + cols
            node_rows = []
            for r in rows:
                eid = m.pit_event_id(r)
                if eid is not None:
                    props = m.build_props(r, spec)
                    props["eventId"] = eid
                    node_rows.append(props)
        else:
            node_rows = [x["props"] for x in m.node_rows(rows, spec, key)]
        ddl = ", ".join(f"{p} {t}" for p, t in cols)
        conn.execute(f"CREATE NODE TABLE {label}({ddl}, PRIMARY KEY({key}))")
        df = pd.DataFrame(node_rows, columns=[p for p, _ in cols])
        for p, t in cols:
            if t == "DATE":
                df[p] = df[p].map(lambda d: d.isoformat() if d is not None and not pd.isna(d) else None)
            if t == "INT64":
                df[p] = df[p].astype("Int64")
        path = tmp / f"{label}.csv"
        df.to_csv(path, index=False)
        conn.execute(f"COPY {label} FROM '{path}' (header=true)")
        print(f"  {label:<12} {len(df):>6} nodes")

    rel_groups = {
        "AT_CIRCUIT": [("Race", "circuitId")], "IN_SEASON": [("Race", "year")],
        "FOR_RACE": [("Result", "raceId"), ("Qualifying", "raceId"), ("PitStop", "raceId")],
        "BY_DRIVER": [("Result", "driverId"), ("Qualifying", "driverId"), ("PitStop", "driverId")],
        "FOR_CONSTRUCTOR": [("Result", "constructorId"), ("Qualifying", "constructorId")],
        "HAS_STATUS": [("Result", "statusId")],
    }
    target = {"circuitId": "Circuit", "year": "Season", "raceId": "Race", "driverId": "Driver",
              "constructorId": "Constructor", "statusId": "Status"}
    src_key = {"Race": lambda r: m.to_int(r.get("raceId")), "Result": lambda r: m.to_int(r.get("resultId")),
               "Qualifying": lambda r: m.to_int(r.get("qualifyId")), "PitStop": m.pit_event_id}
    for rel, pairs in rel_groups.items():
        conn.execute(f"CREATE REL TABLE {rel}(" + ", ".join(f"FROM {s} TO {target[c]}" for s, c in pairs) + ")")
        for s, c in pairs:
            prs = {(src_key[s](r), m.to_int(r.get(c))) for r in csv_rows[s]}
            prs = sorted(p for p in prs if p[0] is not None and p[1] is not None)
            df = pd.DataFrame(prs, columns=["from", "to"])
            path = tmp / f"{rel}_{s}.csv"
            df.to_csv(path, index=False)
            conn.execute(f"COPY {rel} FROM '{path}' (from='{s}', to='{target[c]}', header=true)")
            print(f"  (:{s})-[:{rel}]->(:{target[c]})  {len(df):>6}")
    n = conn.execute("MATCH (n) RETURN count(n)").get_next()[0]
    r = conn.execute("MATCH ()-[r]->() RETURN count(r)").get_next()[0]
    print(f"Done. Test graph: {n:,} nodes and {r:,} relationships (Milestone 2 Neo4j graph: 51,113 / 163,510).")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if (n, r) == (51113, 163510) else 1


if __name__ == "__main__":
    sys.exit(main())
