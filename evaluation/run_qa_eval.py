"""End-to-end QA evaluation and LLM comparison.

    python evaluation/run_qa_eval.py --tag baseline --configs zero-v1,few-v1 \
        --models local/qwen3-0.6b,local/smollm2-135m,local/tinyllama-1.1b [--engine kuzu]

For every test item the deployed pipeline (hybrid classifier -> entities ->
templates) runs once; then every model answers the same retrieved context in
every prompt configuration (zero-/few-shot x prompt version).  Gold facts are
the rows returned at evaluation time by the correct template with the gold
entities.  Six 'insufficient context' probes measure whether each model says
the graph lacks the information.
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

from graphrag.classify_embed import EmbeddingClassifier  # noqa: E402
from graphrag.config import load_registry  # noqa: E402
from graphrag.kg import KG, KuzuKG  # noqa: E402
from graphrag.lexicon import get_lexicon  # noqa: E402
from graphrag.llm.prompts import grounded_messages  # noqa: E402
from graphrag.llm.providers import chat  # noqa: E402
from graphrag.pipeline import Assistant, message_flags  # noqa: E402
from graphrag.readers import context_block  # noqa: E402
from graphrag.session import Session, describe_slots  # noqa: E402
from graphrag.templates import templates_for  # noqa: E402
from metrics import correctness, echoes_prompt, faithfulness, refused  # noqa: E402

OUT = ROOT / "evaluation" / "results"
DATA = ROOT / "evaluation" / "data"
MAX_TOKENS = 250

PROBES = [  # (question, context question used to build a context that lacks the answer)
    ("How many pole positions did Charles Leclerc get in 2022?", "How many podiums did Charles Leclerc get in 2022?"),
    ("What was the fastest pit stop at the 2021 Monaco Grand Prix?", "Who won the 2021 Monaco Grand Prix?"),
    ("How many races has Lando Norris won at Monza?", "How many races have been held at Monza?"),
    ("Who was Ferrari's team principal in 2020?", "How many points did Ferrari score in 2020?"),
    ("How many laps did Lewis Hamilton lead in 2020?", "How many wins did Lewis Hamilton have in 2020?"),
    ("What was Max Verstappen's qualifying position at the 2021 Abu Dhabi Grand Prix?",
     "What was the fastest pit stop at the 2021 Abu Dhabi Grand Prix?"),
]


def resolve_gold(slots: dict, lex) -> dict:
    d = {lex.drivers[i].ref: i for i in lex.drivers}
    c = {lex.constructors[i].ref: i for i in lex.constructors}
    k = {lex.circuits[i].ref: i for i in lex.circuits}
    out = {}
    for key, v in slots.items():
        if key in ("driver", "driver2"):
            out[key] = d[v]
        elif key == "constructor":
            out[key] = c[v]
        elif key == "circuit":
            out[key] = k[v]
        elif key == "race":
            out[key] = lex.race_by_name_year[(v[0], v[1])][0]
        elif key in ("season", "year_pair"):
            out[key] = tuple(v)
        else:
            out[key] = v
    return out


def gold_values(item, gold_rows: dict) -> list:
    vals = []
    for f in item.get("facts", []):
        rows = gold_rows.get(f["template"], [])
        sel = f.get("rows", [0])
        picked = rows if sel == "all" else [rows[i] for i in sel if i < len(rows)]
        vals += [r.get(f["col"]) for r in picked]
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--engine", choices=["neo4j", "kuzu"], default="neo4j")
    ap.add_argument("--models", default="local/qwen3-0.6b,local/smollm2-135m,local/tinyllama-1.1b")
    ap.add_argument("--configs", default="zero-v1,few-v1", help="comma list of {zero|few}-{v1|v2}")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    lex = get_lexicon()
    kg = KuzuKG(str(ROOT / ".kuzu_graph")) if args.engine == "kuzu" else KG()
    reg = {s.id: s for s in load_registry()}
    models = [reg[m] for m in args.models.split(",") if m]
    configs = [(c.split("-")[0] == "few", c.split("-")[1]) for c in args.configs.split(",")]
    assistant = Assistant(lex, kg, classifier="hybrid", embed_clf=EmbeddingClassifier(lex),
                          log_path=OUT / f"qa_{args.tag}_turns.jsonl")
    items = json.loads((DATA / "qa_testset.json").read_text(encoding="utf-8"))
    if args.limit:
        items = items[:args.limit]

    pipe_rows, answer_rows = [], []
    for it in items:
        s = Session()
        for t in it["turns"][:-1]:
            assistant.handle(t, s, models=[], run_llm=False)
        q = it["turns"][-1]
        turn = assistant.handle(q, s, models=[], run_llm=False)
        gold_slots = resolve_gold(it.get("gold_slots", {}), lex)
        gold_rows = {}
        if it["expected_kind"] == "answer":
            flags = message_flags(q)
            for tid in templates_for(it["gold_intent"], gold_slots, flags):
                gold_rows[tid] = kg.run_template(tid, gold_slots, flags, with_graph=False).rows
            if it["gold_intent"] == "head_to_head" and not gold_rows.get("h2h_teammates"):
                gold_rows["h2h_teammates"] = kg.run_template("h2h_all_races", gold_slots, flags, with_graph=False).rows
        got_rows = {r.template_id: r.rows for r in (turn.kg.retrievals if turn.kg else [])}
        slots_ok = all(turn.slots.get(k) == v for k, v in gold_slots.items()) if gold_slots else None
        retrieval_ok = (all(got_rows.get(t) == r for t, r in gold_rows.items()) if gold_rows else None)
        golds = gold_values(it, gold_rows)
        rec = {"id": it["id"], "category": it["category"], "question": q, "question_for_llm": turn.question,
               "turns": it["turns"],
               "expected_kind": it["expected_kind"], "kind": turn.kind, "kind_ok": turn.kind == it["expected_kind"],
               "gold_intent": it["gold_intent"], "intent": turn.intent, "intent_ok": turn.intent == it["gold_intent"],
               "slots": describe_slots(turn.slots, lex), "gold_slots": describe_slots(gold_slots, lex),
               "slots_ok": slots_ok, "retrieval_ok": retrieval_ok, "gold_facts": golds, "reply": turn.reply}
        pipe_rows.append(rec)
        print(f"{it['id']} kind={turn.kind:<8} ok={rec['kind_ok']!s:<5} intent_ok={rec['intent_ok']!s:<5} "
              f"slots_ok={slots_ok!s:<5} retrieval_ok={retrieval_ok!s:<5} gold={golds}", flush=True)
        if turn.kind != "answer" or it["expected_kind"] != "answer":
            continue
        ctx = context_block(turn.kg)
        qq = turn.question or q     # follow-ups / clarification answers: the question as the LLM sees it
        ent_text = qq + " " + " ".join(map(str, turn.entities.values()))
        # reference row: the deterministic direct reading shown when a call fails (no LLM)
        fd = faithfulness(turn.direct, ctx, ent_text, lex)
        answer_rows.append({
            "id": it["id"], "category": it["category"], "intent": turn.intent, "question": q,
            "model": "direct-reading (no LLM)", "config": "none", "ok": True, "answer": turn.direct, "error": "",
            "latency_s": 0.0, "input_tokens": 0, "output_tokens": 0, "gold_facts": golds,
            "correctness": correctness(golds, turn.direct), "faithful": fd.get("faithful", False),
            "extra_numbers": fd.get("extra_numbers", []), "extra_names": fd.get("extra_names", []),
            "pipeline_ok": bool(rec["retrieval_ok"])})
        for fewshot, task in configs:
            msgs = grounded_messages(qq, turn.intent, turn.entities, ctx, fewshot=fewshot, task=task)
            for spec in models:
                r = chat(spec, msgs, max_tokens=MAX_TOKENS)
                ans = r.text if r.ok else ""
                f = faithfulness(ans, ctx, ent_text, lex) if r.ok else {}
                answer_rows.append({
                    "id": it["id"], "category": it["category"], "intent": turn.intent, "question": q,
                    "model": spec.id, "config": f"{'few' if fewshot else 'zero'}-{task}", "ok": r.ok, "answer": ans,
                    "error": r.detail, "latency_s": r.latency_s, "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens, "gold_facts": golds,
                    "correctness": correctness(golds, ans) if r.ok else 0.0,
                    "faithful": f.get("faithful", False), "extra_numbers": f.get("extra_numbers", []),
                    "extra_names": f.get("extra_names", []), "pipeline_ok": bool(rec["retrieval_ok"])})
                print(f"   {spec.id:<22} {answer_rows[-1]['config']:<8} corr={answer_rows[-1]['correctness']:.2f} "
                      f"faithful={answer_rows[-1]['faithful']!s:<5} {r.latency_s:5.1f}s", flush=True)

    # insufficient-context probes (LLM-level refusal)
    probe_rows = []
    for q, ctx_q in PROBES:
        turn = assistant.handle(ctx_q, Session(), models=[], run_llm=False)
        ctx = context_block(turn.kg)
        for fewshot, task in configs:
            msgs = grounded_messages(q, turn.intent, turn.entities, ctx, fewshot=fewshot, task=task)
            for spec in models:
                r = chat(spec, msgs, max_tokens=MAX_TOKENS)
                probe_rows.append({"question": q, "context_from": ctx_q, "model": spec.id,
                                   "config": f"{'few' if fewshot else 'zero'}-{task}", "answer": r.text,
                                   "refused": refused(r.text) if r.ok else False, "latency_s": r.latency_s,
                                   "input_tokens": r.input_tokens, "output_tokens": r.output_tokens})

    (OUT / f"qa_{args.tag}_pipeline.json").write_text(json.dumps(pipe_rows, indent=1, ensure_ascii=False, default=str),
                                                      encoding="utf-8")
    with open(OUT / f"qa_{args.tag}_answers.jsonl", "w", encoding="utf-8") as fh:
        for r in answer_rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    with open(OUT / f"qa_{args.tag}_probes.jsonl", "w", encoding="utf-8") as fh:
        for r in probe_rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    summary = summarize(pipe_rows, answer_rows, probe_rows)
    (OUT / f"qa_{args.tag}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def summarize(pipe_rows, answer_rows, probe_rows) -> dict:
    sysm = {
        "items": len(pipe_rows),
        "kind_accuracy": round(float(np.mean([r["kind_ok"] for r in pipe_rows])), 3),
        "intent_accuracy": round(float(np.mean([r["intent_ok"] for r in pipe_rows])), 3),
        "oos_refusal_rate": round(float(np.mean([r["kind"] == "refuse" for r in pipe_rows if r["expected_kind"] == "refuse"])), 3),
        "false_refusals": int(sum(r["kind"] == "refuse" for r in pipe_rows if r["expected_kind"] != "refuse")),
        "clarification_accuracy": round(float(np.mean([r["kind"] == "clarify" for r in pipe_rows if r["expected_kind"] == "clarify"])), 3),
        "empty_result_accuracy": round(float(np.mean([r["kind"] == "empty" for r in pipe_rows if r["expected_kind"] == "empty"])), 3),
        "answer_items": int(sum(r["expected_kind"] == "answer" for r in pipe_rows)),
        "retrieval_accuracy_on_answer_items": round(float(np.mean([bool(r["retrieval_ok"]) for r in pipe_rows if r["expected_kind"] == "answer"])), 3),
    }
    per = {}
    for r in answer_rows:
        per.setdefault((r["model"], r["config"]), []).append(r)
    models = {}
    for (m, c), rs in per.items():
        pr = [p for p in probe_rows if p["model"] == m and p["config"] == c]
        models[f"{m} | {c}"] = {
            "answers": len(rs),
            "correctness": round(float(np.nanmean([r["correctness"] for r in rs])), 3),
            "fully_correct": round(float(np.mean([r["correctness"] == 1.0 for r in rs])), 3),
            "faithfulness": round(float(np.mean([r["faithful"] for r in rs])), 3),
            "insufficient_context_refusal": round(float(np.mean([p["refused"] for p in pr])), 3) if pr else None,
            "false_refusal": round(float(np.mean([refused(r["answer"]) for r in rs])), 3),
            "prompt_echo": round(float(np.mean([echoes_prompt(r["answer"]) for r in rs])), 3),
            "api_errors": int(sum(not r["ok"] for r in rs)),
            "mean_latency_s": round(float(np.mean([r["latency_s"] for r in rs])), 2),
            "mean_input_tokens": round(float(np.mean([r["input_tokens"] for r in rs])), 1),
            "mean_output_tokens": round(float(np.mean([r["output_tokens"] for r in rs])), 1),
        }
    return {"system": sysm, "models": models}


if __name__ == "__main__":
    main()
