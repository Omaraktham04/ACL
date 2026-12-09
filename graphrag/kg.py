"""Graph access: run a template with parameters, clean the values for the
prompt, and turn graph-returning templates into node / edge tables.

``KG`` talks to the Milestone 2 Neo4j database (the application's backend).
``KuzuKG`` is a test harness: the same graph (same CSVs, labels, relationship
types, directions and property types, loaded with the Milestone 2 conversion
code) in the embedded Kùzu engine, used for automated tests and offline
evaluation runs.  Both run the very same template text; the only rewrite for
Kùzu is ``toFloat(`` -> ``to_double(``.
"""
from __future__ import annotations

import datetime as dt
import decimal
import time
from dataclasses import dataclass, field
from functools import lru_cache

from .config import neo4j_settings
from .templates import FALLBACK, T, params_for

try:  # neo4j driver types
    from neo4j.graph import Node as NeoNode, Relationship as NeoRel
    from neo4j.time import Date as NeoDate, DateTime as NeoDateTime
except Exception:  # pragma: no cover
    NeoNode = NeoRel = NeoDate = NeoDateTime = ()


def clean_value(v):
    """JSON- and prompt-friendly values: dates as ISO text, whole-number floats
    as ints, other floats rounded to 3 decimals."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, float):
        return int(v) if v.is_integer() else round(v, 3)
    if NeoDate and isinstance(v, (NeoDate, NeoDateTime)):
        return v.iso_format()[:10]
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()[:10]
    if isinstance(v, (list, tuple)):
        return [clean_value(x) for x in v]
    if isinstance(v, dict):
        return {k: clean_value(x) for k, x in v.items()}
    return str(v)


@dataclass
class Retrieval:
    template_id: str
    cypher: str
    params: dict
    rows: list[dict]
    columns: list[str]
    ms: float
    graph: dict | None = None
    error: str | None = None
    fallback_from: str | None = None


@dataclass
class KGResult:
    retrievals: list[Retrieval] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return all(not r.rows for r in self.retrievals)

    @property
    def error(self) -> str | None:
        errs = [r.error for r in self.retrievals if r.error]
        return errs[0] if errs else None


class BaseKG:
    engine = "base"

    def query(self, cypher: str, params: dict | None = None) -> list[dict]:
        raise NotImplementedError

    def graph(self, cypher: str, params: dict | None = None) -> dict:
        raise NotImplementedError

    def run_template(self, template_id: str, slots: dict, flags: dict | None = None,
                     with_graph: bool = True) -> Retrieval:
        t = T[template_id]
        params = params_for(template_id, slots, flags)
        t0 = time.perf_counter()
        try:
            rows = self.query(t.cypher, params)
            err = None
        except Exception as exc:  # noqa: BLE001
            rows, err = [], f"{type(exc).__name__}: {exc}"[:300]
        ms = round((time.perf_counter() - t0) * 1000, 1)
        cols = list(rows[0].keys()) if rows else []
        graph = None
        if with_graph and t.graphical and rows and not err:
            try:
                graph = self.graph(t.graph_cypher, params)
            except Exception as exc:  # noqa: BLE001
                graph = {"nodes": [], "edges": [], "error": str(exc)[:200]}
        return Retrieval(template_id, t.cypher.strip(), {k: clean_value(v) for k, v in params.items()},
                         rows, cols, ms, graph, err)

    def retrieve(self, template_ids: list[str], slots: dict, flags: dict | None = None,
                 with_graph: bool = True) -> KGResult:
        out = KGResult()
        for tid in template_ids:
            r = self.run_template(tid, slots, flags, with_graph)
            if not r.rows and not r.error and tid in FALLBACK:
                r2 = self.run_template(FALLBACK[tid], slots, flags, with_graph)
                r2.fallback_from = tid
                out.retrievals.append(r2)
                continue
            out.retrievals.append(r)
        return out


# ---------------------------------------------------------------------------
# Neo4j (the application backend)
# ---------------------------------------------------------------------------
class KG(BaseKG):
    engine = "neo4j"

    def __init__(self, settings=None):
        from neo4j import GraphDatabase

        self.settings = settings or neo4j_settings()
        self.driver = GraphDatabase.driver(self.settings.uri, auth=(self.settings.user, self.settings.password))
        self.database = self.settings.database

    def close(self):
        self.driver.close()

    def ping(self) -> tuple[bool, str]:
        try:
            self.driver.verify_connectivity()
            n = self.query("MATCH (d:Driver) RETURN count(d) AS n")[0]["n"]
            return True, f"Neo4j connected ({n} drivers)"
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"[:200]

    def query(self, cypher: str, params: dict | None = None) -> list[dict]:
        records, _, _ = self.driver.execute_query(cypher, params or {}, database_=self.database)
        return [{k: clean_value(v) for k, v in r.items()} for r in records]

    def graph(self, cypher: str, params: dict | None = None) -> dict:
        records, _, _ = self.driver.execute_query(cypher, params or {}, database_=self.database)
        nodes, rels = {}, {}
        for rec in records:
            for v in _flatten(rec.values()):
                if isinstance(v, NeoNode):
                    nodes[v.element_id] = _node(v.element_id, next(iter(v.labels), "Node"), dict(v))
                elif isinstance(v, NeoRel):
                    for n in (v.start_node, v.end_node):
                        if n is not None and n.element_id not in nodes:
                            nodes[n.element_id] = _node(n.element_id, next(iter(n.labels), "Node"), dict(n))
                    rels[v.element_id] = {"id": v.element_id, "type": v.type,
                                          "source": v.start_node.element_id, "target": v.end_node.element_id}
        return _finish_graph(nodes, rels)


# ---------------------------------------------------------------------------
# Kùzu (embedded test harness with the same graph)
# ---------------------------------------------------------------------------
class KuzuKG(BaseKG):
    engine = "kuzu"

    def __init__(self, db_path: str):
        import kuzu

        self.db = kuzu.Database(db_path, read_only=True)
        self.conn = kuzu.Connection(self.db)

    @staticmethod
    def dialect(cypher: str) -> str:
        return cypher.replace("toFloat(", "to_double(")

    def _exec(self, cypher: str, params: dict | None):
        res = self.conn.execute(self.dialect(cypher), params or {})
        cols = res.get_column_names()
        rows = []
        while res.has_next():
            rows.append(dict(zip(cols, res.get_next())))
        return rows

    def ping(self) -> tuple[bool, str]:
        try:
            n = self.query("MATCH (d:Driver) RETURN count(d) AS n")[0]["n"]
            return True, f"Kùzu test graph ({n} drivers)"
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)[:200]

    def query(self, cypher: str, params: dict | None = None) -> list[dict]:
        return [{k: clean_value(v) for k, v in r.items()} for r in self._exec(cypher, params)]

    def graph(self, cypher: str, params: dict | None = None) -> dict:
        nodes, rels = {}, {}
        for rec in self._exec(cypher, params):
            for v in rec.values():
                if isinstance(v, dict) and "_src" in v:
                    rid = _kid(v["_id"])
                    rels[rid] = {"id": rid, "type": v["_label"], "source": _kid(v["_src"]), "target": _kid(v["_dst"])}
                elif isinstance(v, dict) and "_label" in v:
                    nid = _kid(v["_id"])
                    props = {k: x for k, x in v.items() if not k.startswith("_") and x is not None}
                    nodes[nid] = _node(nid, v["_label"], props)
        rels = {k: e for k, e in rels.items() if e["source"] in nodes and e["target"] in nodes}
        return _finish_graph(nodes, rels)


def _kid(x) -> str:
    return f"{x['table']}:{x['offset']}"


def _flatten(values):
    for v in values:
        if isinstance(v, (list, tuple)):
            yield from _flatten(v)
        else:
            yield v


# ---------------------------------------------------------------------------
# neutral subgraph -> node table, edge table, relationship statements
# ---------------------------------------------------------------------------
CAPTION = {
    "Driver": lambda p: f"{p.get('forename', '')} {p.get('surname', '')}".strip(),
    "Constructor": lambda p: p.get("constructor_name", ""),
    "Circuit": lambda p: p.get("circuit_name", ""),
    "Race": lambda p: f"{p.get('year', '')} {p.get('name', '')}".strip(),
    "Season": lambda p: str(p.get("year", "")),
    "Status": lambda p: p.get("status", ""),
    "Result": lambda p: f"Result P{p.get('positionText', '?')} (grid {p.get('grid', '?')})",
    "Qualifying": lambda p: f"Qualifying P{p.get('position', '?')}",
    "PitStop": lambda p: f"Stop {p.get('stop', '?')}, lap {p.get('lap', '?')} ({p.get('duration', '?')} s)",
}
KEY = {"Driver": "driverId", "Constructor": "constructorId", "Circuit": "circuitId", "Race": "raceId",
       "Season": "year", "Status": "statusId", "Result": "resultId", "Qualifying": "qualifyId", "PitStop": "eventId"}


def _node(nid: str, label: str, props: dict) -> dict:
    props = {k: clean_value(v) for k, v in props.items()}
    key = KEY.get(label, "id")
    return {"id": nid, "label": label, "key": f"{key}: {props.get(key, '')}",
            "caption": CAPTION.get(label, lambda p: label)(props), "properties": props}


def _finish_graph(nodes: dict, rels: dict) -> dict:
    for e in rels.values():
        s, t = nodes[e["source"]], nodes[e["target"]]
        e["statement"] = f"({s['label']} {{{s['key']}}})-[:{e['type']}]->({t['label']} {{{t['key']}}})"
        e["readable"] = f"({s['label']}: {s['caption']})-[:{e['type']}]->({t['label']}: {t['caption']})"
    return {"nodes": list(nodes.values()), "edges": list(rels.values())}


@lru_cache(maxsize=1)
def get_kg(engine: str = "neo4j", path: str | None = None) -> BaseKG:
    if engine == "kuzu":
        return KuzuKG(path)
    return KG()
