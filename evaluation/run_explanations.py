"""Explanation test cases for the prediction path (Section 5.c).

    python evaluation/run_explanations.py --tag final [--engine kuzu] [--models ...]

For each driver-race pair: pre-race inputs computed with the Milestone 1
rules, the saved Milestone 1 model, live SHAP values, pre-race graph facts
(races strictly before the scored race), then every compared model writes the
plain-language explanation.  Metrics: explanation fidelity (do the named
inputs match the top local SHAP contributions?), causal language, latency,
tokens.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from graphrag.config import load_registry  # noqa: E402
from graphrag.kg import KG, KuzuKG  # noqa: E402
from graphrag.lexicon import get_lexicon  # noqa: E402
from graphrag.llm.prompts import explanation_messages  # noqa: E402
from graphrag.llm.providers import chat  # noqa: E402
from graphrag.prediction.explain import payload, pre_race_facts, prefill, template_explanation  # noqa: E402
from graphrag.prediction.model import get_model  # noqa: E402
from metrics import causal, explanation_fidelity  # noqa: E402

OUT = ROOT / "evaluation" / "results"
CASES = [  # (driverRef, race name, season)
    ("max_verstappen", "Belgian Grand Prix", 2023),
    ("leclerc", "Abu Dhabi Grand Prix", 2024),
    ("norris", "Miami Grand Prix", 2024),
    ("hamilton", "British Grand Prix", 2024),
    ("alonso", "Bahrain Grand Prix", 2023),
    ("perez", "Saudi Arabian Grand Prix", 2023),
    ("bottas", "Monaco Grand Prix", 2024),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--engine", choices=["neo4j", "kuzu"], default="neo4j")
    ap.add_argument("--models", default="local/qwen3-0.6b,local/smollm2-135m,local/tinyllama-1.1b")
    ap.add_argument("--rescore", action="store_true",
                    help="recompute the metrics (and the no-LLM template text) of a finished run without calling models")
    args = ap.parse_args()
    lex = get_lexicon()
    kg = KuzuKG(str(ROOT / ".kuzu_graph")) if args.engine == "kuzu" else KG()
    reg = {s.id: s for s in load_registry()}
    models = [reg[m] for m in args.models.split(",") if m]
    m = get_model()
    dref = {d.ref: i for i, d in lex.drivers.items()}
    saved = {}
    if args.rescore:
        for line in (OUT / f"explanations_{args.tag}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            saved.setdefault((r["driver"], r["race"]), []).append(r)
        models = []
    rows = []
    for ref, rname, year in CASES:
        did, rid = dref[ref], lex.race_by_name_year[(rname, year)][0]
        pf = prefill(m, lex, did, rid)
        pred = m.explain(pf.model_values)
        facts, _ = pre_race_facts(kg, lex, did, rid, pf.constructor_id)
        pl = payload(pred, lex.drivers[did].name, lex.races[rid].label, pf.values, facts, m.global_findings())
        case = {"driver": pl["driver"], "race": pl["race"], "probability": round(pred.probability, 4),
                "predicted_class": pl["predicted_class"], "actual": pf.actual, "top_features": pl["top_features"],
                "graph_facts": facts}
        print(f"{case['driver']} @ {case['race']}: p={case['probability']} -> {case['predicted_class']} "
              f"(actual {pf.actual['position'] if pf.actual else '?'}) top={case['top_features']}", flush=True)
        base = template_explanation(pl)
        rows.append(dict(case, model="template (no LLM)", explanation=base, ok=True, latency_s=0, input_tokens=0,
                         output_tokens=0, **explanation_fidelity(base, pred.contributions), causal=causal(base)))
        for old_row in saved.get((case["driver"], case["race"]), []):
            if old_row["model"] == "template (no LLM)":
                continue
            txt = old_row["explanation"]
            rows.append(dict(old_row, **case, **explanation_fidelity(txt, pred.contributions), causal=causal(txt)))
        for spec in models:
            r = chat(spec, explanation_messages(pl), max_tokens=350)
            txt = r.text if r.ok else ""
            fid = explanation_fidelity(txt, pred.contributions)
            rows.append(dict(case, model=spec.id, explanation=txt, ok=r.ok, latency_s=r.latency_s,
                             input_tokens=r.input_tokens, output_tokens=r.output_tokens, **fid, causal=causal(txt)))
            print(f"   {spec.id:<22} fidelity={fid['fidelity']:.2f} named={fid['named']} causal={causal(txt)} "
                  f"{r.latency_s:.1f}s", flush=True)
    with open(OUT / f"explanations_{args.tag}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    summ = {}
    for mid in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == mid]
        summ[mid] = {"cases": len(rs),
                     "explanation_fidelity": round(float(np.mean([r["fidelity"] for r in rs])), 3),
                     "precision_at_5": round(float(np.mean([r["precision_at_k"] for r in rs])), 3),
                     "recall_top3": round(float(np.mean([r["recall_top3"] for r in rs])), 3),
                     "causal_language_rate": round(float(np.mean([bool(r["causal"]) for r in rs])), 3),
                     "mean_latency_s": round(float(np.mean([r["latency_s"] for r in rs])), 2),
                     "mean_input_tokens": round(float(np.mean([r["input_tokens"] for r in rs])), 1),
                     "mean_output_tokens": round(float(np.mean([r["output_tokens"] for r in rs])), 1)}
    (OUT / f"explanations_{args.tag}_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
