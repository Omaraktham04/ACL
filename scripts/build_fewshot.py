"""Build the worked examples of the few-shot prompts.

* graphrag/llm/fewshot.json    (prompt v1, first run): three fixed examples.
* graphrag/llm/fewshot_v2.json (prompt v2, improved run): one example per
  intent - the prompt shows only the example of the question's own intent - and
  one example whose rows do NOT answer the question, answered with the refusal.

The contexts are real template results for questions that are NOT in the
evaluation sets; the answers were written by hand from those rows (every
number copied exactly, scope stated, nothing added or calculated).  Re-run
after rebuilding the graph:  python scripts/build_fewshot.py [--engine kuzu]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from graphrag.kg import KG, KuzuKG  # noqa: E402
from graphrag.lexicon import get_lexicon  # noqa: E402
from graphrag.pipeline import Assistant  # noqa: E402
from graphrag.readers import context_block  # noqa: E402
from graphrag.session import Session  # noqa: E402

EXAMPLES = [
    ("How many wins did Sebastian Vettel get in 2011?",
     "Sebastian Vettel won 11 of his 19 races in 2011, with 17 podiums and 392 points. "
     "Scope: Grand Prix results only, so sprint points and historic dropped-score rules are not included."),
    ("Who was on the podium at the 2012 Monaco Grand Prix?",
     "Mark Webber won the 2012 Monaco Grand Prix for Red Bull from grid slot 1. Nico Rosberg (Mercedes) "
     "finished second and Fernando Alonso (Ferrari) third after starting fifth. "
     "Scope: official finishing positions of that race."),
    ("How reliable was Toro Rosso between 2014 and 2016?",
     "From 2014 to 2016 Toro Rosso cars were classified as finishers 86 times out of 118 entries, a finish rate "
     "of 0.729, and 32 entries ended without a classification. The most frequent non-finish reasons were Power "
     "Unit (4), Retired (4), Electrical (3), Engine (3) and Suspension (3). "
     "Scope: a classified finish means status 'Finished' or '+N Lap(s)', counted per car entry."),
]


EXAMPLES_V2 = [  # (question, answer); the intent comes from the pipeline
    ("How many wins did Sebastian Vettel get in 2011?",
     "Sebastian Vettel won 11 of his 19 races in 2011, with 17 podiums and 392 points. "
     "Scope: Grand Prix results only, so sprint points and historic dropped-score rules are not included."),
    ("How many podiums has Kimi Räikkönen scored at Spa-Francorchamps?",
     "Kimi Räikkönen scored 5 podiums in his 17 starts at the Circuit de Spa-Francorchamps between 2001 and 2021, "
     "and 4 of them were wins. His average finishing position there is 9.88. "
     "Scope: races he started at this circuit; the average uses the final classification order, so retirements "
     "count at the back."),
    ("How many points did McLaren score in 2012?",
     "McLaren scored 378 points in 2012 from 40 car entries across 20 races, with 7 wins and 13 podium finishes. "
     "Scope: race points from Grand Prix results; sprint points and championship penalties are not included."),
    ("How reliable was Toro Rosso between 2014 and 2016?",
     "From 2014 to 2016 Toro Rosso cars were classified as finishers 86 times out of 118 entries, a finish rate "
     "of 0.729, and 32 entries ended without a classification. The most frequent non-finish reasons were Power "
     "Unit (4), Retired (4), Electrical (3), Engine (3) and Suspension (3). "
     "Scope: a classified finish means status 'Finished' or '+N Lap(s)', counted per car entry."),
    ("Who finished ahead more often, Button or Hamilton at McLaren?",
     "As McLaren team-mates from 2010 to 2012, Lewis Hamilton finished ahead of Jenson Button 32 times and Button "
     "finished ahead 26 times in their 58 shared races. "
     "Scope: only races where both drove for McLaren; a retirement counts as finishing behind."),
    ("Who was on the podium at the 2012 Monaco Grand Prix?",
     "Mark Webber won the 2012 Monaco Grand Prix for Red Bull from grid slot 1. Nico Rosberg (Mercedes) "
     "finished second and Fernando Alonso (Ferrari) third after starting fifth. "
     "Scope: official finishing positions of that race."),
    ("How many Grands Prix has Spa-Francorchamps hosted?",
     "The Circuit de Spa-Francorchamps in Spa, Belgium, has hosted 57 championship races, from 1950 to 2024, "
     "all as the Belgian Grand Prix. Michael Schumacher won there most often (6 wins), followed by Lewis Hamilton "
     "and Ayrton Senna with 5 each. Scope: World Championship races held at the circuit in the dataset."),
    ("How many pole positions did Nico Rosberg get in 2014?",
     "Nico Rosberg took 11 pole positions in 2014. He reached Q3 in all 19 of his qualifying sessions, and his "
     "average qualifying position was 1.68. Scope: a pole is qualifying position 1 (grid penalties are not "
     "applied), and qualifying data starts in 1994."),
    ("Who gained the most places at the 2018 German Grand Prix?",
     "Lewis Hamilton gained the most places at the 2018 German Grand Prix: he started 14th and won, a gain of 13 "
     "places. Esteban Ocon (15th to 8th) and Brendon Hartley (17th to 10th) each gained 7. "
     "Scope: grid slot minus finishing position, for classified finishers who started from a grid slot."),
    ("What was the fastest pit stop at the 2022 Hungarian Grand Prix?",
     "The fastest pit stop at the 2022 Hungarian Grand Prix was Sergio Pérez's first stop, on lap 18, at 21.118 "
     "seconds, and his second stop (21.167 s) was next. In total 20 drivers made 42 stops, 2.1 per driver on "
     "average. Scope: the duration is the time from pit-lane entry to exit, not the stationary time; pit-stop "
     "data starts in 2011."),
    ("Who scored the most race points in 2010?",
     "Sebastian Vettel scored the most race points in 2010, 256, just ahead of Fernando Alonso (252) and Mark "
     "Webber (242); Vettel and Alonso both won 5 races. The season had 19 races and 27 drivers. "
     "Scope: ranking by the sum of race points in the results table, so it can differ from the official "
     "championship."),
    ("Which drivers changed teams between 2016 and 2017?",
     "These drivers changed their main team from 2016 to 2017: Valtteri Bottas (Williams to Mercedes), Nico "
     "Hülkenberg (Force India to Renault), Kevin Magnussen (Renault to Haas F1 Team), Esteban Ocon (Manor "
     "Marussia to Force India) and Pascal Wehrlein (Manor Marussia to Sauber). "
     "Scope: a driver's team in a season is the constructor he drove for most often."),
    ("Which teams did Felipe Massa drive for?",
     "Felipe Massa drove for Sauber (2002–2005, 53 races), Ferrari (2006–2013, 140 races) and Williams "
     "(2014–2017, 78 races). Scope: constructors from his Grand Prix entries; the seasons are the first and last "
     "years with an entry for each team."),
]
REFUSAL_EXAMPLE = (  # (question, question whose rows form the context, answer)
    "Why did Felipe Massa leave Ferrari after 2013?",
    "Which teams did Felipe Massa drive for?",
    "The knowledge graph does not have that information. The rows only show that Felipe Massa drove for Ferrari "
    "from 2006 to 2013 (140 races) and for Williams from 2014 to 2017 (78 races), not why he changed teams.")


def build_v2(a) -> list[dict]:
    out = []
    for q, answer in EXAMPLES_V2:
        t = a.handle(q, Session(), models=[], run_llm=False)
        assert t.kind == "answer", (q, t.kind, t.reply)
        out.append({"question": q, "intent": t.intent, "entities": t.entities,
                    "context": context_block(t.kg), "answer": answer, "refusal": False})
    q, ctx_q, answer = REFUSAL_EXAMPLE
    t = a.handle(ctx_q, Session(), models=[], run_llm=False)
    out.append({"question": q, "intent": t.intent, "entities": t.entities, "context": context_block(t.kg),
                "answer": answer, "refusal": True})
    assert len({e["intent"] for e in out if not e["refusal"]}) == 13, "one example per graph intent"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["neo4j", "kuzu"], default="neo4j")
    args = ap.parse_args()
    kg = KuzuKG(str(ROOT / ".kuzu_graph")) if args.engine == "kuzu" else KG()
    a = Assistant(get_lexicon(), kg, log_path=ROOT / "logs" / "fewshot_turns.jsonl")
    out = []
    for q, answer in EXAMPLES:
        t = a.handle(q, Session(), models=[], run_llm=False)
        assert t.kind == "answer", (q, t.kind, t.reply)
        out.append({"question": q, "intent": t.intent, "entities": t.entities,
                    "context": context_block(t.kg), "answer": answer})
    path = ROOT / "graphrag" / "llm" / "fewshot.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(out)} examples to {path}")
    v2 = build_v2(a)
    path2 = ROOT / "graphrag" / "llm" / "fewshot_v2.json"
    path2.write_text(json.dumps(v2, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(v2)} examples to {path2}")


if __name__ == "__main__":
    main()
