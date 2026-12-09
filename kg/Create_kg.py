"""
Milestone 2 - Formula 1 Knowledge Graph
---------------------------------------
Builds the Formula 1 Knowledge Graph in Neo4j from the CSV files that sit in
the same directory as this script.

* Connection settings are read from config.txt (URI, USERNAME, PASSWORD and,
  if present, DATABASE). Values are looked up by key, never by line number.
* Parent nodes (Driver, Constructor, Circuit, Season, Status, Race) are created
  before the fact nodes (Result, Qualifying, PitStop) that link to them.
* Everything is written with MERGE on a unique key, backed by uniqueness
  constraints, so re-running the script never creates duplicates.
* Missing values (the literal \\N and empty cells) are never stored: the
  property is simply omitted from the node.

Usage:  python Create_kg.py
"""

import csv
import os
import sys
from datetime import date

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE = 2000
MISSING = {"", "\\N", "\\n", "NULL", "null"}


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def find_file(name):
    """Look for a file next to the script first, then in the working dir."""
    for folder in (BASE_DIR, os.getcwd()):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"'{name}' was not found in {BASE_DIR} or {os.getcwd()}"
    )


def read_config(filename="config.txt"):
    """Parse KEY=VALUE lines into a dict (keys are case-insensitive)."""
    config = {}
    with open(find_file(filename), "r", encoding="utf-8-sig") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)  # the value itself may contain '='
            config[key.strip().upper()] = value.strip()
    for required in ("URI", "USERNAME", "PASSWORD"):
        if required not in config:
            raise KeyError(f"config.txt is missing the {required} entry")
    return config


# --------------------------------------------------------------------------
# Value conversion helpers (a missing value becomes None and is then dropped)
# --------------------------------------------------------------------------
def clean(value):
    if value is None:
        return None
    value = value.strip()
    return None if value in MISSING else value


def to_str(value):
    return clean(value)


def to_int(value):
    value = clean(value)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return int(float(value))  # e.g. "12.0"


def to_float(value):
    value = clean(value)
    return None if value is None else float(value)


def to_date(value):
    value = clean(value)
    return None if value is None else date.fromisoformat(value[:10])


def build_props(row, spec):
    """spec: list of (property_name, csv_column, converter).
    Properties whose value is missing are omitted altogether."""
    props = {}
    for prop, column, convert in spec:
        value = convert(row.get(column))
        if value is not None:
            props[prop] = value
    return props


def read_csv(name):
    with open(find_file(name), "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def batches(items, size=BATCH_SIZE):
    for start in range(0, len(items), size):
        yield items[start:start + size]


# --------------------------------------------------------------------------
# Schema: node properties
# --------------------------------------------------------------------------
DRIVER = [
    ("driverId", "driverId", to_int),
    ("driverRef", "driverRef", to_str),
    ("number", "number", to_int),
    ("code", "code", to_str),
    ("forename", "forename", to_str),
    ("surname", "surname", to_str),
    ("dob", "dob", to_date),
    ("nationality", "nationality", to_str),
]
CONSTRUCTOR = [
    ("constructorId", "constructorId", to_int),
    ("constructorRef", "constructorRef", to_str),
    ("constructor_name", "name", to_str),
    ("constructor_nationality", "nationality", to_str),
]
CIRCUIT = [
    ("circuitId", "circuitId", to_int),
    ("circuitRef", "circuitRef", to_str),
    ("circuit_name", "name", to_str),
    ("circuit_loc", "location", to_str),
    ("circuit_country", "country", to_str),
    ("lat", "lat", to_float),
    ("lng", "lng", to_float),
    ("alt", "alt", to_int),
]
SEASON = [
    ("year", "year", to_int),
]
STATUS = [
    ("statusId", "statusId", to_int),
    ("status", "status", to_str),
]
RACE = [
    ("raceId", "raceId", to_int),
    ("year", "year", to_int),
    ("round", "round", to_int),
    ("name", "name", to_str),
    ("date", "date", to_date),
    ("time", "time", to_str),
]
RESULT = [
    ("resultId", "resultId", to_int),
    ("number", "number", to_int),
    ("grid", "grid", to_int),
    ("position", "position", to_int),
    ("positionText", "positionText", to_str),
    ("positionOrder", "positionOrder", to_int),
    ("points", "points", to_float),
    ("laps", "laps", to_int),
    ("time", "time", to_str),
    ("milliseconds", "milliseconds", to_int),
    ("fastestLap", "fastestLap", to_int),
    ("rank", "rank", to_int),
    ("fastestLapTime", "fastestLapTime", to_str),
    ("fastestLapSpeed", "fastestLapSpeed", to_float),
]
QUALIFYING = [
    ("qualifyId", "qualifyId", to_int),
    ("number", "number", to_int),
    ("position", "position", to_int),
    ("q1", "q1", to_str),
    ("q2", "q2", to_str),
    ("q3", "q3", to_str),
]
PITSTOP = [
    ("stop", "stop", to_int),
    ("lap", "lap", to_int),
    ("time", "time", to_str),
    ("duration", "duration", to_str),
    ("milliseconds", "milliseconds", to_int),
]

# (label, unique key) - one uniqueness constraint each
UNIQUE_KEYS = [
    ("Driver", "driverId"),
    ("Constructor", "constructorId"),
    ("Circuit", "circuitId"),
    ("Season", "year"),
    ("Status", "statusId"),
    ("Race", "raceId"),
    ("Result", "resultId"),
    ("Qualifying", "qualifyId"),
    ("PitStop", "eventId"),
]


# --------------------------------------------------------------------------
# Generic writers
# --------------------------------------------------------------------------
def create_constraints(session):
    for label, key in UNIQUE_KEYS:
        session.run(
            f"CREATE CONSTRAINT {label.lower()}_{key.lower()}_unique "
            f"IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        ).consume()
    # make sure the backing indexes are online before loading data
    session.run("CALL db.awaitIndexes(300)").consume()


def write_nodes(tx, label, key, rows):
    # SET n = row.props makes the stored properties exactly the ones present
    # in the CSV row, so a re-run can never leave a stale / missing-value
    # property behind.
    tx.run(
        f"UNWIND $rows AS row "
        f"MERGE (n:{label} {{{key}: row.key}}) "
        f"SET n = row.props",
        rows=rows,
    ).consume()


def write_rels(tx, src_label, src_key, rel_type, dst_label, dst_key, rows):
    tx.run(
        f"UNWIND $rows AS row "
        f"MATCH (a:{src_label} {{{src_key}: row.src}}) "
        f"MATCH (b:{dst_label} {{{dst_key}: row.dst}}) "
        f"MERGE (a)-[:{rel_type}]->(b)",
        rows=rows,
    ).consume()


def load_nodes(session, label, key, node_rows):
    for chunk in batches(node_rows):
        session.execute_write(write_nodes, label, key, chunk)
    print(f"  {label:<12} {len(node_rows):>6} nodes")


def load_rels(session, src_label, src_key, rel_type, dst_label, dst_key, pairs):
    pairs = [p for p in pairs if p["src"] is not None and p["dst"] is not None]
    for chunk in batches(pairs):
        session.execute_write(
            write_rels, src_label, src_key, rel_type, dst_label, dst_key, chunk
        )
    print(f"  (:{src_label})-[:{rel_type}]->(:{dst_label})  {len(pairs):>6} rows")


def node_rows(csv_rows, spec, key):
    rows = []
    for row in csv_rows:
        props = build_props(row, spec)
        if key in props:  # a row without its identifier cannot be stored
            rows.append({"key": props[key], "props": props})
    return rows


def rel_rows(csv_rows, src_of, dst_column):
    return [{"src": src_of(r), "dst": to_int(r.get(dst_column))} for r in csv_rows]


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------
def pit_event_id(row):
    race, driver, stop = to_int(row.get("raceId")), to_int(row.get("driverId")), to_int(row.get("stop"))
    if race is None or driver is None or stop is None:
        return None
    return f"{race}:{driver}:{stop}"


def build_graph(session):
    print("Creating uniqueness constraints ...")
    create_constraints(session)

    # ---------------- entity (parent) nodes ----------------
    print("Loading entity nodes ...")
    load_nodes(session, "Driver", "driverId",
               node_rows(read_csv("drivers.csv"), DRIVER, "driverId"))
    load_nodes(session, "Constructor", "constructorId",
               node_rows(read_csv("constructors.csv"), CONSTRUCTOR, "constructorId"))
    load_nodes(session, "Circuit", "circuitId",
               node_rows(read_csv("circuits.csv"), CIRCUIT, "circuitId"))
    load_nodes(session, "Season", "year",
               node_rows(read_csv("seasons.csv"), SEASON, "year"))
    load_nodes(session, "Status", "statusId",
               node_rows(read_csv("status.csv"), STATUS, "statusId"))

    races = read_csv("races.csv")
    load_nodes(session, "Race", "raceId", node_rows(races, RACE, "raceId"))

    print("Linking races ...")
    race_id = lambda r: to_int(r.get("raceId"))
    load_rels(session, "Race", "raceId", "AT_CIRCUIT", "Circuit", "circuitId",
              rel_rows(races, race_id, "circuitId"))
    load_rels(session, "Race", "raceId", "IN_SEASON", "Season", "year",
              rel_rows(races, race_id, "year"))

    # ---------------- Result fact nodes ----------------
    print("Loading Result facts ...")
    results = read_csv("results.csv")
    load_nodes(session, "Result", "resultId", node_rows(results, RESULT, "resultId"))
    result_id = lambda r: to_int(r.get("resultId"))
    load_rels(session, "Result", "resultId", "FOR_RACE", "Race", "raceId",
              rel_rows(results, result_id, "raceId"))
    load_rels(session, "Result", "resultId", "BY_DRIVER", "Driver", "driverId",
              rel_rows(results, result_id, "driverId"))
    load_rels(session, "Result", "resultId", "FOR_CONSTRUCTOR", "Constructor", "constructorId",
              rel_rows(results, result_id, "constructorId"))
    load_rels(session, "Result", "resultId", "HAS_STATUS", "Status", "statusId",
              rel_rows(results, result_id, "statusId"))

    # ---------------- Qualifying fact nodes ----------------
    print("Loading Qualifying facts ...")
    qualifying = read_csv("qualifying.csv")
    load_nodes(session, "Qualifying", "qualifyId",
               node_rows(qualifying, QUALIFYING, "qualifyId"))
    qualify_id = lambda r: to_int(r.get("qualifyId"))
    load_rels(session, "Qualifying", "qualifyId", "FOR_RACE", "Race", "raceId",
              rel_rows(qualifying, qualify_id, "raceId"))
    load_rels(session, "Qualifying", "qualifyId", "BY_DRIVER", "Driver", "driverId",
              rel_rows(qualifying, qualify_id, "driverId"))
    load_rels(session, "Qualifying", "qualifyId", "FOR_CONSTRUCTOR", "Constructor", "constructorId",
              rel_rows(qualifying, qualify_id, "constructorId"))

    # ---------------- PitStop fact nodes ----------------
    print("Loading PitStop facts ...")
    pit_stops = read_csv("pit_stops.csv")
    pit_nodes = []
    for row in pit_stops:
        event_id = pit_event_id(row)
        if event_id is None:
            continue
        props = build_props(row, PITSTOP)
        props["eventId"] = event_id
        pit_nodes.append({"key": event_id, "props": props})
    load_nodes(session, "PitStop", "eventId", pit_nodes)
    load_rels(session, "PitStop", "eventId", "FOR_RACE", "Race", "raceId",
              rel_rows(pit_stops, pit_event_id, "raceId"))
    load_rels(session, "PitStop", "eventId", "BY_DRIVER", "Driver", "driverId",
              rel_rows(pit_stops, pit_event_id, "driverId"))


def print_summary(session):
    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print(f"Done. The graph now has {nodes:,} nodes and {rels:,} relationships.")


def main():
    config = read_config()
    database = config.get("DATABASE") or None  # None -> the server's default database

    driver = GraphDatabase.driver(
        config["URI"], auth=(config["USERNAME"], config["PASSWORD"])
    )
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            build_graph(session)
            print_summary(session)
    finally:
        driver.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # show a clear message and a non-zero exit code
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
