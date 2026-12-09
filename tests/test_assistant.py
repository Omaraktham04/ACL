"""Automated checks of the preprocessing, retrieval and prediction paths.

    pip install pytest kuzu
    python scripts/build_test_graph.py      # embedded copy of the M2 graph
    pytest -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from graphrag.entities import extract, parse_positions, parse_years  # noqa: E402
from graphrag.lexicon import get_lexicon  # noqa: E402
from graphrag.pipeline import Assistant  # noqa: E402
from graphrag.session import Session  # noqa: E402

lex = get_lexicon()


def kg_or_skip():
    path = ROOT / ".kuzu_graph"
    if not path.exists():
        pytest.skip("run scripts/build_test_graph.py first")
    from graphrag.kg import KuzuKG

    return KuzuKG(str(path))


@pytest.fixture(scope="module")
def assistant():
    return Assistant(lex, kg_or_skip(), classifier="rules", log_path=Path("/dev/null") if sys.platform != "win32" else None)


# ---------------------------------------------------------------- entities
def test_years():
    assert (parse_years("between 2014 and 2021").start, parse_years("between 2014 and 2021").end) == (2014, 2021)
    assert parse_years("before 2020").end == 2019
    assert parse_years("in 2019").kind == "single"
    assert parse_years("2014-2016").kind == "range"


def test_positions():
    assert parse_positions("starting from P3") == (3, None)
    assert parse_positions("qualified 2nd") == (None, 2)
    assert parse_positions("from pole") == (1, 1)


def test_aliases_and_accents():
    ex = extract("Pérez vs HAM at redbull in 2021", lex)
    names = {lex.label("driver", m.cands["driver"][0]) for m in ex.of_type("driver")}
    assert {"Sergio Pérez", "Lewis Hamilton"} <= names
    assert ex.of_type("constructor")


def test_common_word_is_not_a_driver():
    ex = extract("Which driver gained the most places at Monza in 2021?", lex)
    assert not ex.of_type("driver")


# ---------------------------------------------------------------- conversation
def test_follow_up_cache(assistant):
    s = Session()
    t1 = assistant.handle("How many podiums did Leclerc get in 2022?", s, models=[], run_llm=False)
    assert t1.kind == "answer" and t1.kg.retrievals[0].rows[0]["podiums"] == 11
    t2 = assistant.handle("And in 2020?", s, models=[], run_llm=False)
    assert t2.intent_source.startswith("cache") and t2.entities["season"] == "2020"
    t3 = assistant.handle("What about Norris?", s, models=[], run_llm=False)
    assert t3.entities["driver"] == "Lando Norris" and t3.entities["season"] == "2020"
    t4 = assistant.handle("What is the weather in Monaco?", s, models=[], run_llm=False)
    assert t4.kind == "refuse" and t4.kg is None
    assert s.cache_view(lex)["driver"] == "Lando Norris"     # out of scope does not clear the cache


def test_ambiguous_name_asks(assistant):
    s = Session()
    t = assistant.handle("How many wins did Schumacher have?", s, models=[], run_llm=False)
    assert t.kind == "clarify" and len(t.clarification_options) == 3
    t2 = assistant.handle("Michael", s, models=[], run_llm=False)
    assert t2.kind == "answer" and t2.kg.retrievals[0].rows[0]["wins"] == 91


def test_first_name_follow_ups(assistant):
    s = Session()
    assistant.handle("How many podiums did Hamilton get in 2023?", s, models=[], run_llm=False)
    t = assistant.handle("What about Max?", s, models=[], run_llm=False)      # season narrows 'Max' to Verstappen
    assert t.entities["driver"] == "Max Verstappen" and t.entities["season"] == "2023"
    s2 = Session()
    assert assistant.handle("How many points did Nico score?", s2, models=[], run_llm=False).kind == "clarify"
    s3 = Session()
    assistant.handle("How many wins did Schumacher have?", s3, models=[], run_llm=False)
    assistant.handle("Ralf", s3, models=[], run_llm=False)
    t3 = assistant.handle("And Michael?", s3, models=[], run_llm=False)      # 90%+ of the starts by 'Michael's
    assert t3.entities["driver"] == "Michael Schumacher"


def test_renamed_grand_prix(assistant):
    t = assistant.handle("Who won the 2023 Brazilian Grand Prix?", Session(), models=[], run_llm=False)
    assert t.kind == "answer" and t.entities["race"] == "2023 São Paulo Grand Prix"
    t2 = assistant.handle("Who won the 2020 German Grand Prix?", Session(), models=[], run_llm=False)
    assert t2.kind == "empty"                     # no German GP in 2020: no silent substitution


def test_missing_slot_asks(assistant):
    s = Session()
    t = assistant.handle("Who won the German GP?", s, models=[], run_llm=False)
    assert t.kind == "clarify"
    t2 = assistant.handle("2019", s, models=[], run_llm=False)
    assert t2.kg.retrievals[0].rows[0]["driver"] == "Max Verstappen"


def test_empty_result_no_llm(assistant):
    t = assistant.handle("What was the fastest pit stop at the 1990 Monaco Grand Prix?", Session(), models=[], run_llm=False)
    assert t.kind == "empty" and not t.answers


def test_graph_trace(assistant):
    t = assistant.handle("Who won the 2019 German Grand Prix?", Session(), models=[], run_llm=False)
    g = t.kg.retrievals[0].graph
    assert g["nodes"] and g["edges"] and all("statement" in e for e in g["edges"])


# ---------------------------------------------------------------- prediction
def test_prediction_prefill_from_message(assistant):
    from graphrag.prediction.features import parse_prerace

    msg = ("Predict Norris at the 2024 Miami Grand Prix from P2; he is 2nd in the championship with "
           "no wins so far and it is not his home race")
    t = assistant.handle(msg, Session(), models=[], run_llm=False)
    assert t.kind == "predict" and t.prefill["grid"] == 2
    assert t.prefill["features"] == {"home_race": 0.0, "drv_champ_pos": 2.0, "drv_season_wins": 0.0}
    assert parse_prerace("starting from the pit lane, 0.4% off pole")["quali_gap_pct"] == 0.4


def test_model_reproduces_milestone1():
    from graphrag.prediction.explain import prefill
    from graphrag.prediction.model import get_model

    m = get_model()
    ver = next(i for i, d in lex.drivers.items() if d.ref == "max_verstappen")
    race = lex.race_by_name_year[("Belgian Grand Prix", 2023)][0]
    pf = prefill(m, lex, ver, race)
    pred = m.explain(pf.model_values)
    assert math.isclose(pred.probability, 0.6579, abs_tol=1e-3)          # Milestone 1 notebook value
    assert math.isclose(pred.base_value + sum(pred.contributions.values()), pred.probability, abs_tol=1e-6)


def test_validation_rejects_out_of_range():
    from graphrag.prediction.features import FIELDS, validate

    vals = {f: (FIELDS[f].lo + FIELDS[f].hi) / 2 for f in FIELDS}
    vals = {f: round(v) if FIELDS[f].kind in ("int", "binary") else v for f, v in vals.items()}
    assert validate(vals) == []
    vals["grid_pos"] = 99
    assert any("Grid position" in e for e in validate(vals))
    vals["grid_pos"] = None
    assert any("missing" in e for e in validate(vals))
