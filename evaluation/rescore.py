"""Recompute the automatic metrics of a finished QA run with the current
metrics.py, so every run in the report is scored by the same code.

    python evaluation/rescore.py --tag baseline [--engine kuzu]

The pipeline is deterministic, so the retrieved context of every item is
rebuilt by re-running it (no LLM).  The saved answers are not changed; only
their scores are.  The deterministic direct reading (the no-LLM fallback) is
(re)added as a reference row.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from graphrag.classify_embed import EmbeddingClassifier  # noqa: E402
from graphrag.kg import KG, KuzuKG  # noqa: E402
from graphrag.lexicon import get_lexicon  # noqa: E402
from graphrag.pipeline import Assistant  # noqa: E402
from graphrag.readers import context_block  # noqa: E402
from graphrag.session import Session  # noqa: E402
from metrics import correctness, faithfulness, refused  # noqa: E402
from run_qa_eval import OUT, summarize  # noqa: E402

DIRECT = "direct-reading (no LLM)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--engine", choices=["neo4j", "kuzu"], default="neo4j")
    args = ap.parse_args()

    lex = get_lexicon()
    kg = KuzuKG(str(ROOT / ".kuzu_graph")) if args.engine == "kuzu" else KG()
    a = Assistant(lex, kg, classifier="hybrid", embed_clf=EmbeddingClassifier(lex),
                  log_path=ROOT / "logs" / "rescore_turns.jsonl")
    items = {it["id"]: it for it in json.loads((ROOT / "evaluation" / "data" / "qa_testset.json").read_text("utf-8"))}
    pipe = json.loads((OUT / f"qa_{args.tag}_pipeline.json").read_text("utf-8"))
    answers = [json.loads(l) for l in (OUT / f"qa_{args.tag}_answers.jsonl").read_text("utf-8").splitlines() if l.strip()]
    probes = [json.loads(l) for l in (OUT / f"qa_{args.tag}_probes.jsonl").read_text("utf-8").splitlines() if l.strip()]

    ctx, ent, direct = {}, {}, {}
    for rec in pipe:
        it = items[rec["id"]]
        s = Session()
        for t in it["turns"][:-1]:
            a.handle(t, s, models=[], run_llm=False)
        turn = a.handle(it["turns"][-1], s, models=[], run_llm=False)
        if turn.kind == "answer" and turn.kg is not None:
            ctx[rec["id"]] = context_block(turn.kg)
            ent[rec["id"]] = (turn.question or turn.message) + " " + " ".join(map(str, turn.entities.values()))
            direct[rec["id"]] = turn.direct

    out = []
    for r in answers:
        if r["model"] == DIRECT:
            continue
        c = ctx[r["id"]]
        if r["ok"]:
            f = faithfulness(r["answer"], c, ent[r["id"]], lex)
            r.update(correctness=correctness(r["gold_facts"], r["answer"]), faithful=f["faithful"],
                     extra_numbers=f["extra_numbers"], extra_names=f["extra_names"])
        out.append(r)
    for rec in pipe:
        if rec["expected_kind"] != "answer" or rec["id"] not in ctx:
            continue
        d = direct[rec["id"]]
        f = faithfulness(d, ctx[rec["id"]], ent[rec["id"]], lex)
        out.append({"id": rec["id"], "category": rec["category"], "intent": rec["intent"], "question": rec["question"],
                    "gold_facts": rec["gold_facts"], "pipeline_ok": bool(rec["retrieval_ok"]),
                    "model": DIRECT, "config": "none", "ok": True, "answer": d, "error": "", "latency_s": 0.0,
                    "input_tokens": 0, "output_tokens": 0, "correctness": correctness(rec["gold_facts"], d),
                    "faithful": f["faithful"], "extra_numbers": f["extra_numbers"], "extra_names": f["extra_names"]})
    for p in probes:
        p["refused"] = refused(p["answer"])

    with open(OUT / f"qa_{args.tag}_answers.jsonl", "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    with open(OUT / f"qa_{args.tag}_probes.jsonl", "w", encoding="utf-8") as fh:
        for r in probes:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    summary = summarize(pipe, out, probes)
    (OUT / f"qa_{args.tag}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["models"], indent=1))


if __name__ == "__main__":
    main()
