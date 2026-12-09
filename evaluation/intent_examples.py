"""Report table 'question types and examples': one example per intent run
through the deployed pipeline (no LLM), with the template it reaches and a
reading of the rows it returned.  Also lists four different labelled
questions per intent with the intent the deployed classifier gives them.

    python evaluation/intent_examples.py [--engine kuzu]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from graphrag.classify_embed import EmbeddingClassifier  # noqa: E402
from graphrag.intents import INTENTS  # noqa: E402
from graphrag.kg import KG, KuzuKG  # noqa: E402
from graphrag.lexicon import get_lexicon  # noqa: E402
from graphrag.pipeline import Assistant  # noqa: E402
from graphrag.session import Session  # noqa: E402

OUT = ROOT / "evaluation" / "results"

EXAMPLES = {
    "driver_season_stats": "How many podiums did Leclerc get in 2022?",
    "driver_circuit_record": "How many wins did Hamilton have at Silverstone before 2020?",
    "constructor_season_stats": "How many points did Ferrari score in 2022?",
    "constructor_reliability": "How reliable was Williams between 2014 and 2021?",
    "head_to_head": "Who finished ahead more often, Norris or Ricciardo at McLaren?",
    "race_result": "Who won the 2019 German Grand Prix?",
    "circuit_info": "How many Grands Prix has Suzuka hosted?",
    "qualifying_stats": "How many pole positions did Max Verstappen get in 2023?",
    "grid_gains": "Which driver gained the most places from the grid at Monza in 2021?",
    "pit_stops": "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
    "season_summary": "Who scored the most race points in 2016?",
    "team_changes": "Which drivers changed teams between 2020 and 2021?",
    "driver_teams": "Which teams did Fernando Alonso drive for?",
    "podium_prediction": "Predict Norris at the 2024 Miami Grand Prix",
    "out_of_scope": "Which tyres did Hamilton use at Monaco in 2019?",
}


def short(text: str, n: int = 260) -> str:
    text = " ".join(text.replace("*", "").split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + " …"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["neo4j", "kuzu"], default="neo4j")
    args = ap.parse_args()
    lex = get_lexicon()
    kg = KuzuKG(str(ROOT / ".kuzu_graph")) if args.engine == "kuzu" else KG()
    a = Assistant(lex, kg, classifier="hybrid", embed_clf=EmbeddingClassifier(lex),
                  log_path=ROOT / "logs" / "examples_turns.jsonl")

    rows = []
    for intent, q in EXAMPLES.items():
        t = a.handle(q, Session(), models=[], run_llm=False)
        templates = ", ".join(r.template_id for r in t.kg.retrievals) if t.kg else "-"
        if t.kind == "answer":
            result = short(t.direct.split("\n\n*Scope")[0])
        elif t.kind == "predict":
            result = "opens the prediction view pre-filled with " + ", ".join(f"{k} = {v}" for k, v in t.entities.items())
        else:
            result = short(t.reply)
        rows.append({"intent": intent, "table row": INTENTS[intent]["row"], "entities": INTENTS[intent]["entities"],
                     "example": q, "detected": t.intent, "template(s)": templates, "result": result})
    df = pd.DataFrame(rows)

    lab = pd.read_csv(ROOT / "evaluation" / "data" / "intent_labelled.csv")
    four = []
    for intent, grp in lab.groupby("intent", sort=False):
        for q in list(grp.question)[:4]:
            t = a.handle(q, Session(), models=[], run_llm=False)
            four.append({"intent": intent, "question": q, "deployed classifier": t.intent or "(rephrase)",
                         "outcome": t.kind})
    df4 = pd.DataFrame(four)

    md = ["### Question types and examples\n", df.to_markdown(index=False), "\n\n### Four different questions per intent\n",
          df4.to_markdown(index=False), "\n"]
    (OUT / "intent_examples.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "intent_examples.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
