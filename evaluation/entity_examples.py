"""Report table for entity extraction and the session cache: tricky inputs and
what the deployed pipeline makes of them (no LLM).

    python evaluation/entity_examples.py [--engine kuzu]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from graphrag.classify_embed import EmbeddingClassifier  # noqa: E402
from graphrag.kg import KG, KuzuKG  # noqa: E402
from graphrag.lexicon import get_lexicon  # noqa: E402
from graphrag.pipeline import Assistant  # noqa: E402
from graphrag.session import Session  # noqa: E402

OUT = ROOT / "evaluation" / "results"

SINGLE = [
    "How many points did redbull score in 2021?",
    "How many wins did mercedes amg get in 2020?",
    "What is Leclerc's best result at Monaco?",
    "How many podiums did Raikkonen get in 2007?",
    "How many poles did VER take in 2023?",
    "How did Checo do in 2022?",
    "How many wins did Schumacher have?",
    "How many points did Schumacher score in 2021?",
    "How many wins did Hamilton have at Silverstone before 2020?",
    "Who won at Silverstone in 2020?",
    "Who won the Monaco Grand Prix in 2020?",
    "How many points did the driver with number 44 score?",
    "How reliable was Williams from 2014 to 2021?",
    "Predict Norris at the 2024 Miami Grand Prix from P2",
]
CONVERSATIONS = [
    ["How many podiums did Leclerc get in 2022?", "And in 2020?", "What about Norris?", "2021?",
     "How many points did he score in 2019?", "What is the weather in Monaco?", "And in 2023?"],
    ["How many wins did Schumacher have?", "Ralf", "And Michael?"],
    ["How many podiums did Hamilton get in 2023?", "What about Max?", "And Charles?"],
    ["How reliable was Williams between 2014 and 2021?", "And Ferrari?", "Who won the 2019 German Grand Prix?",
     "And in 2018?"],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["neo4j", "kuzu"], default="neo4j")
    args = ap.parse_args()
    lex = get_lexicon()
    kg = KuzuKG(str(ROOT / ".kuzu_graph")) if args.engine == "kuzu" else KG()
    a = Assistant(lex, kg, classifier="hybrid", embed_clf=EmbeddingClassifier(lex),
                  log_path=ROOT / "logs" / "examples_turns.jsonl")

    rows = []
    for q in SINGLE:
        t = a.handle(q, Session(), models=[], run_llm=False)
        what = ", ".join(f"{k} = {v}" for k, v in t.entities.items()) if t.kind in ("answer", "empty", "predict") else ""
        if t.kind in ("clarify", "empty", "refuse", "rephrase"):
            what = t.reply
        if t.notes:
            what += " (" + "; ".join(t.notes) + ")"
        rows.append({"message": q, "intent": t.intent, "outcome": t.kind, "entities / question back": what})
    single = pd.DataFrame(rows)

    conv = []
    for c_i, turns in enumerate(CONVERSATIONS, 1):
        s = Session()
        for m in turns:
            t = a.handle(m, s, models=[], run_llm=False)
            reply = t.direct.split("\n\n*Scope")[0] if t.kind == "answer" else t.reply
            reply = " ".join(reply.split())
            conv.append({"conv": c_i, "message": m, "intent (source)": f"{t.intent} ({t.intent_source})",
                         "outcome": t.kind,
                         "cache after the turn": "; ".join(f"{k} = {v}" for k, v in t.cache_after.items()),
                         "reply (direct reading)": reply[:150] + ("…" if len(reply) > 150 else "")})
    conv = pd.DataFrame(conv)
    md = ["### Entity extraction examples\n", single.to_markdown(index=False),
          "\n\n### Follow-ups and the entity cache\n", conv.to_markdown(index=False), "\n"]
    (OUT / "entity_examples.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
