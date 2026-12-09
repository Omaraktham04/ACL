"""Turn the evaluation outputs into the Markdown tables used in REPORT.md.

    python evaluation/summarize.py [--baseline baseline] [--improved improved] [--expl final]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
RES = ROOT / "evaluation" / "results"


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.is_file() else []


def degenerate(text: str) -> bool:
    toks = re.findall(r"\w+", (text or "").lower())
    if len(toks) < 8:
        return False
    grams = [" ".join(toks[i:i + 4]) for i in range(len(toks) - 3)]
    return len(grams) > 0 and (1 - len(set(grams)) / len(grams)) > 0.35


def classify_failure(r: dict, pipe: dict) -> str | None:
    from metrics import echoes_prompt

    if r["ok"] and echoes_prompt(r["answer"]):
        return "degenerate output (prompt echo / repetition)"
    if r["correctness"] == 1.0 and r["faithful"]:
        return None
    if not pipe.get("intent_ok"):
        return "intent"
    if pipe.get("slots_ok") is False:
        return "entity"
    if pipe.get("retrieval_ok") is False:
        return "query"
    if not r["ok"]:
        return "api"
    if degenerate(r["answer"]):
        return "degenerate output (prompt echo / repetition)"
    if not r["faithful"]:
        return "hallucination (extra number/name)"
    return "model misread rows / incomplete"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--improved", default="improved")
    ap.add_argument("--expl", default="final")
    ap.add_argument("--intent", default="final")
    args = ap.parse_args()
    out = []

    # ---- intent classifiers --------------------------------------------------
    for tag in ("v1", args.intent):
        p = RES / f"intent_{tag}.json"
        if p.is_file():
            r = json.loads(p.read_text())
            rows = []
            for name, m in r["approaches"].items():
                rows.append({"approach": name, "labelled acc": m["accuracy"], "labelled macro-F1": m["macro_f1"],
                             "unsure": m["unsure_rate"], "hold-out acc": r["holdout"][name]["accuracy"],
                             "hold-out macro-F1": r["holdout"][name]["macro_f1"],
                             "QA-set acc": r["qa_testset"][name]["accuracy"], "ms/question": m["mean_ms"]})
            out.append(f"### Intent classifiers ({tag})\n\n" + md(pd.DataFrame(rows)))
            if tag == args.intent:
                per = pd.DataFrame(r["approaches"]["hybrid"]["per_intent"]).T.reset_index().rename(columns={"index": "intent"})
                out.append("### Per-intent F1 (hybrid, labelled set)\n\n" + md(per))

    # ---- QA runs ----------------------------------------------------------------
    for tag in (args.baseline, args.improved):
        p = RES / f"qa_{tag}_summary.json"
        if not p.is_file():
            continue
        s = json.loads(p.read_text())
        out.append(f"### System metrics ({tag})\n\n" + md(pd.DataFrame([s["system"]])))
        rows = [{"model | prompt": k, **v} for k, v in s["models"].items()]
        out.append(f"### LLM comparison ({tag})\n\n" + md(pd.DataFrame(rows)))

    # ---- report tables: comparison and before/after ---------------------------------
    sums = {}
    for tag in (args.baseline, args.improved):
        f = RES / f"qa_{tag}_summary.json"
        if f.is_file():
            sums[tag] = json.loads(f.read_text())["models"]
    if sums:
        rows = []
        for tag, models in sums.items():
            for key, v in models.items():
                m, c = [x.strip() for x in key.split("|")]
                if m.startswith("direct") and tag != args.baseline:
                    continue
                rows.append({"model": m, "prompt": c, "correctness": v["correctness"],
                             "fully correct": v["fully_correct"], "faithfulness": v["faithfulness"],
                             "insufficient-context refusal": v["insufficient_context_refusal"],
                             "false refusal": v.get("false_refusal"), "prompt echo": v.get("prompt_echo"),
                             "API errors": v["api_errors"], "latency s": v["mean_latency_s"],
                             "input tokens": v["mean_input_tokens"], "output tokens": v["mean_output_tokens"]})
        out.append("### LLM comparison, all runs\n\n" + md(pd.DataFrame(rows)))
        if args.baseline in sums and args.improved in sums:
            ba = []
            for key, v in sums[args.baseline].items():
                m, c = [x.strip() for x in key.split("|")]
                if m.startswith("direct"):
                    continue
                c2 = c.replace("v1", "v2")
                w = sums[args.improved].get(f"{m} | {c2}")
                if not w:
                    continue
                for metric in ("correctness", "faithfulness", "insufficient_context_refusal", "false_refusal"):
                    ba.append({"model": m, "shots": c.split("-")[0], "metric": metric,
                               "first run (v1)": v.get(metric), "improved (v2)": w.get(metric)})
            out.append("### Before and after\n\n" + md(pd.DataFrame(ba)))

    # ---- error analysis on the baseline + improved answers ------------------------
    for tag in (args.baseline, args.improved):
        pipe = {r["id"]: r for r in json.loads((RES / f"qa_{tag}_pipeline.json").read_text())} \
            if (RES / f"qa_{tag}_pipeline.json").is_file() else {}
        ans = load_jsonl(RES / f"qa_{tag}_answers.jsonl")
        if not ans:
            continue
        cats = Counter()
        by_model = {}
        examples = []
        for r in ans:
            c = classify_failure(r, pipe.get(r["id"], {}))
            if c:
                cats[c] += 1
                by_model.setdefault(r["model"], Counter())[c] += 1
                if len(examples) < 400:
                    examples.append({"id": r["id"], "model": r["model"], "config": r["config"], "stage": c,
                                     "question": r["question"], "gold": r["gold_facts"],
                                     "answer": r["answer"][:220].replace("\n", " "),
                                     "extra": r["extra_numbers"] + r["extra_names"]})
        tab = pd.DataFrame([{"stage": k, "failures": v, **{m: by_model[m].get(k, 0) for m in by_model}}
                            for k, v in cats.most_common()])
        out.append(f"### Failure stages ({tag}, {len(ans)} answers)\n\n" + md(tab))
        pd.DataFrame(examples).to_csv(RES / f"error_analysis_{tag}.csv", index=False)

    # ---- explanations -----------------------------------------------------------------
    p = RES / f"explanations_{args.expl}_summary.json"
    if p.is_file():
        s = json.loads(p.read_text())
        out.append("### Explanation fidelity\n\n" + md(pd.DataFrame([{"model": k, **v} for k, v in s.items()])))
        rows = load_jsonl(RES / f"explanations_{args.expl}.jsonl")
        cases = []
        for r in rows:
            if r["model"] == "template (no LLM)":
                cases.append({"driver": r["driver"], "race": r["race"], "P(podium)": r["probability"],
                              "predicted": r["predicted_class"], "actual": (r.get("actual") or {}).get("position"),
                              "top SHAP inputs": ", ".join(r["top_features"])})
        out.append("### Explanation cases\n\n" + md(pd.DataFrame(cases)))

    text = "\n\n".join(out) + "\n"
    (RES / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
