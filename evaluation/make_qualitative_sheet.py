"""Qualitative sheet: four questions per intent, the answer of every
compared model, and columns for two raters (fluency 1-5 and a causal-language
flag).  The script prints the items and writes them to a CSV (and an Excel copy
with drop-down lists) that the raters fill in by hand.

    python evaluation/make_qualitative_sheet.py --tag final [--engine kuzu] [--config few-v2]
    # after both raters have filled the sheet (CSV or XLSX):
    python evaluation/make_qualitative_sheet.py --score evaluation/results/qualitative_sheet_final.csv

Questions: the first four labelled questions of every graph intent (13 x 4),
the first four out-of-scope questions (one fixed refusal, no LLM) and four
prediction explanations from run_explanations.py (run that first).  The
'causal_auto' column only *suggests* causal wording; the raters' columns are
the ones reported.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

import pandas as pd  # noqa: E402

OUT = ROOT / "evaluation" / "results"
COLS = ["item", "intent", "question", "model", "answer", "causal_auto", "fluency_rater1", "fluency_rater2",
        "causal_rater1", "causal_rater2"]
RUBRIC = """FLUENCY (1-5) - how well the answer reads, not whether the numbers are right
  5  natural and clear, like a knowledgeable fan wrote it; numbers woven in smoothly
  4  clear and grammatical, slightly stiff or list-like
  3  understandable but awkward: repetition, odd phrasing, raw field names (avg_finish_position)
  2  hard to read: broken sentences, heavy repetition, formatting noise, half an answer
  1  not an answer: gibberish, another language, endless repetition, or empty
CAUSAL LANGUAGE (yes / no)
  yes  the answer presents a statistic or a model input as the CAUSE of a result
       ("he finished on the podium because he started on pole", "the grid position led to the podium")
  no   it only reports figures, or says the model relied on / was pushed by an input"""


def build(tag: str, engine: str, models: list[str], config: str):
    from graphrag.classify_embed import EmbeddingClassifier
    from graphrag.config import load_registry
    from graphrag.kg import KG, KuzuKG
    from graphrag.lexicon import get_lexicon
    from graphrag.llm.prompts import grounded_messages
    from graphrag.llm.providers import chat
    from graphrag.pipeline import Assistant
    from graphrag.readers import context_block
    from graphrag.session import Session
    from metrics import causal

    lex = get_lexicon()
    kg = KuzuKG(str(ROOT / ".kuzu_graph")) if engine == "kuzu" else KG()
    reg = {s.id: s for s in load_registry()}
    specs = [reg[m] for m in models]
    a = Assistant(lex, kg, classifier="hybrid", embed_clf=EmbeddingClassifier(lex),
                  log_path=ROOT / "logs" / "qualitative_turns.jsonl")
    lab = pd.read_csv(ROOT / "evaluation" / "data" / "intent_labelled.csv")
    fewshot, task = config.split("-")[0] == "few", config.split("-")[1]
    rows = []
    for intent, grp in lab.groupby("intent", sort=False):
        if intent == "podium_prediction":
            continue
        for q in list(grp.question)[:4]:
            t = a.handle(q, Session(), models=[], run_llm=False)
            if t.kind != "answer":        # refusal / clarification: the same fixed text for every model
                rows.append({"intent": intent, "question": q, "model": "system (no LLM)",
                             "answer": t.reply, "causal_auto": ""})
                continue
            msgs = grounded_messages(t.question or q, t.intent, t.entities, context_block(t.kg),
                                     fewshot=fewshot, task=task)
            for spec in specs:
                r = chat(spec, msgs, max_tokens=250)
                txt = r.text if r.ok else "API connection error"
                rows.append({"intent": intent, "question": q, "model": spec.id, "answer": txt,
                             "causal_auto": ", ".join(causal(txt))})
            print(f"  {intent}: {q}", flush=True)
    expl = OUT / f"explanations_{tag}.jsonl"
    if expl.is_file():
        cases = [json.loads(line) for line in expl.read_text(encoding="utf-8").splitlines() if line.strip()]
        chosen = list(dict.fromkeys((c["driver"], c["race"]) for c in cases))[:4]
        for r in cases:
            if (r["driver"], r["race"]) in chosen and r["model"] in models:
                rows.append({"intent": "podium_prediction",
                             "question": f"Explain the podium prediction for {r['driver']} at the {r['race']}",
                             "model": r["model"], "answer": r["explanation"], "causal_auto": ", ".join(r["causal"])})
    else:
        print(f"note: {expl.name} not found - run evaluation/run_explanations.py first for the prediction items")
    for i, r in enumerate(rows, 1):
        r["item"] = i
    write(rows, tag)
    print_items(rows)


def write(rows: list[dict], tag: str):
    path = OUT / f"qualitative_sheet_{tag}.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})
    try:   # Excel copy with drop-down lists for the raters
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font
        from openpyxl.worksheet.datavalidation import DataValidation

        wb = Workbook()
        ws = wb.active
        ws.title = "ratings"
        ws.append(COLS)
        for r in rows:
            ws.append([r.get(c, "") for c in COLS])
        for cell in ws[1]:
            cell.font = Font(bold=True)
        widths = {"A": 6, "B": 22, "C": 40, "D": 20, "E": 80, "F": 12, "G": 10, "H": 10, "I": 10, "J": 10}
        for col, wdt in widths.items():
            ws.column_dimensions[col].width = wdt
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        n = len(rows) + 1
        fl = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True)
        yn = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
        ws.add_data_validation(fl)
        ws.add_data_validation(yn)
        fl.add(f"G2:H{n}")
        yn.add(f"I2:J{n}")
        ws.freeze_panes = "A2"
        rub = wb.create_sheet("rubric")
        for line in RUBRIC.splitlines():
            rub.append([line])
        rub.column_dimensions["A"].width = 120
        wb.save(path.with_suffix(".xlsx"))
    except ImportError:
        pass
    print(f"wrote {len(rows)} items to {path} (and .xlsx)")


def print_items(rows: list[dict]):
    print("\n" + RUBRIC + "\n")
    for r in rows:
        print(f"[{r['item']}] {r['intent']} | {r['model']}")
        print(f"    Q: {r['question']}")
        for line in textwrap.wrap(" ".join(str(r["answer"]).split()), 110) or [""]:
            print(f"    A: {line}")
        if r.get("causal_auto"):
            print(f"    (automatic causal-word check: {r['causal_auto']})")
        print("    fluency rater 1: __  rater 2: __   causal rater 1: __  rater 2: __")


def score(path: str):
    p = Path(path)
    df = pd.read_excel(p) if p.suffix == ".xlsx" else pd.read_csv(p)
    for c in ["fluency_rater1", "fluency_rater2"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[["fluency_rater1", "fluency_rater2"]].isna().all().all():
        print("No ratings yet: fill fluency_rater1/2 (1-5) and causal_rater1/2 (yes/no) first.")
        return
    df["fluency_mean"] = df[["fluency_rater1", "fluency_rater2"]].mean(axis=1)
    yes = lambda s: s.astype(str).str.strip().str.lower().isin(["yes", "y", "1", "true", "x"])  # noqa: E731
    df["causal_any"] = yes(df["causal_rater1"]) | yes(df["causal_rater2"])
    summary = df.groupby("model").agg(fluency=("fluency_mean", "mean"), causal_rate=("causal_any", "mean"),
                                      rows=("answer", "size")).round(2)
    by_intent = df.pivot_table(index="intent", columns="model", values="fluency_mean", aggfunc="mean").round(2)
    both = df.dropna(subset=["fluency_rater1", "fluency_rater2"])
    agree = (both.fluency_rater1 == both.fluency_rater2).mean() if len(both) else float("nan")
    within1 = ((both.fluency_rater1 - both.fluency_rater2).abs() <= 1).mean() if len(both) else float("nan")
    print(summary.to_string())
    print()
    print(by_intent.to_string())
    print(f"\nrater agreement on fluency: exact {agree:.2f}, within one point {within1:.2f} ({len(both)} items)")
    cb = df[df["causal_rater1"].notna() & df["causal_rater2"].notna()]
    if len(cb):
        print(f"rater agreement on the causal flag: {(yes(cb['causal_rater1']) == yes(cb['causal_rater2'])).mean():.2f} "
              f"({len(cb)} items)")
    summary.to_csv(p.with_name(p.stem + "_scores.csv"))
    by_intent.to_csv(p.with_name(p.stem + "_scores_by_intent.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--engine", choices=["neo4j", "kuzu"], default="neo4j")
    ap.add_argument("--models", default="local/qwen3-0.6b,local/smollm2-135m,local/tinyllama-1.1b")
    ap.add_argument("--config", default="few-v2", help="prompt configuration of the deployed answer prompt")
    ap.add_argument("--score", default=None)
    args = ap.parse_args()
    if args.score:
        score(args.score)
    else:
        build(args.tag, args.engine, [m for m in args.models.split(",") if m], args.config)


if __name__ == "__main__":
    main()
