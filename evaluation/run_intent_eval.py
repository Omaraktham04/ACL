"""Compare the two intent classifiers on the labelled question set.

    python evaluation/run_intent_eval.py [--tag NAME]

Writes evaluation/results/intent_<tag>.json, per-approach confusion matrices
(CSV + PNG) and the list of misclassified questions.  The embedding classifier
is also run without entity masking (ablation).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from graphrag.classify_embed import EmbeddingClassifier  # noqa: E402
from graphrag.classify_rules import classify as rule_classify  # noqa: E402
from graphrag.entities import extract  # noqa: E402
from graphrag.intents import LABELS  # noqa: E402
from graphrag.lexicon import get_lexicon  # noqa: E402

OUT = ROOT / "evaluation" / "results"
NONE = "(ask to rephrase)"


def metrics(gold, pred, labels):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    lab = labels + [NONE]
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    return {
        "accuracy": round(accuracy_score(gold, pred), 4),
        "macro_f1": round(float(np.mean(f)), 4),
        "macro_precision": round(float(np.mean(p)), 4),
        "macro_recall": round(float(np.mean(r)), 4),
        "unsure_rate": round(float(np.mean([x == NONE for x in pred])), 4),
        "per_intent": {l: {"precision": round(float(a), 3), "recall": round(float(b), 3), "f1": round(float(c), 3)}
                       for l, a, b, c in zip(labels, p, r, f)},
    }, confusion_matrix(gold, pred, labels=lab), lab


def plot_cm(cm, lab, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(lab)), lab, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(lab)), lab, fontsize=8)
    for i in range(len(lab)):
        for j in range(len(lab)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


class _Unmasked(EmbeddingClassifier):
    """Ablation: embed the raw text instead of the entity-masked text."""

    def __init__(self, lex):
        super().__init__(lex)
        from graphrag.intents import EXAMPLES

        texts = [e for exs in EXAMPLES.values() for e in exs]
        self.matrix = self.emb.encode(texts)

    def intent_scores(self, ex):
        v = self.emb.encode([ex.text])[0]
        sims = self.matrix @ v
        out = {}
        for intent in dict.fromkeys(self.labels):
            s = np.sort(sims[self.labels == intent])[::-1][:2]
            out[intent] = float(s.mean())
        return out


def hybrid_intent(ex, emb):
    """Rules first; when no rule fires, the embedding classifier (with its own
    confidence and margin checks) gets a chance before asking to rephrase."""
    r = rule_classify(ex)
    if r.intent is not None:
        return r.intent
    return emb.classify(ex).intent


def run(questions: pd.DataFrame, tag: str, extra_sets: dict | None = None):
    lex = get_lexicon()
    emb = EmbeddingClassifier(lex)
    unmasked = _Unmasked(lex)
    approaches = {"rules": lambda ex: rule_classify(ex).intent, "embedding": lambda ex: emb.classify(ex).intent,
                  "embedding_unmasked": lambda ex: unmasked.classify(ex).intent,
                  "hybrid": lambda ex: hybrid_intent(ex, emb)}
    labels = [l for l in LABELS]
    report = {"n": len(questions), "approaches": {}}
    rows = []
    for name, fn in approaches.items():
        preds, times = [], []
        for q in questions.question:
            ex = extract(q, lex)
            t0 = time.perf_counter()
            p = fn(ex) or NONE
            times.append(time.perf_counter() - t0)
            preds.append(p)
        m, cm, lab = metrics(list(questions.intent), preds, labels)
        m["mean_ms"] = round(1000 * float(np.mean(times)), 2)
        report["approaches"][name] = m
        pd.DataFrame(cm, index=lab, columns=lab).to_csv(OUT / f"intent_{tag}_confusion_{name}.csv")
        if name != "embedding_unmasked":
            plot_cm(cm, lab, f"Confusion matrix — {name} ({tag})", OUT / f"intent_{tag}_confusion_{name}.png")
        for q, g, p in zip(questions.question, questions.intent, preds):
            if g != p:
                rows.append({"approach": name, "question": q, "gold": g, "predicted": p})
    for set_name, df in (extra_sets or {}).items():
        report[set_name] = {}
        for name, fn in approaches.items():
            preds = [fn(extract(q, lex)) or NONE for q in df.question]
            m, cm, lab = metrics(list(df.intent), preds, [l for l in labels if l in set(df.intent)] or labels)
            report[set_name][name] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "unsure_rate": m["unsure_rate"]}
            if set_name == "holdout":
                pd.DataFrame(cm, index=lab, columns=lab).to_csv(OUT / f"intent_{tag}_holdout_confusion_{name}.csv")
                if name != "embedding_unmasked":
                    plot_cm(cm, lab, f"Hold-out confusion matrix — {name} ({tag})",
                            OUT / f"intent_{tag}_holdout_confusion_{name}.png")
            for q, g, p in zip(df.question, df.intent, preds):
                if g != p:
                    rows.append({"approach": f"{name} [{set_name}]", "question": q, "gold": g, "predicted": p})
    pd.DataFrame(rows).to_csv(OUT / f"intent_{tag}_errors.csv", index=False)
    (OUT / f"intent_{tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    q = pd.read_csv(ROOT / "evaluation" / "data" / "intent_labelled.csv")
    qa = json.loads((ROOT / "evaluation" / "data" / "qa_testset.json").read_text(encoding="utf-8"))
    qa_df = pd.DataFrame([{"question": it["turns"][-1], "intent": it["gold_intent"]} for it in qa
                          if len(it["turns"]) == 1 and it.get("gold_intent")])
    hold = pd.read_csv(ROOT / "evaluation" / "data" / "intent_holdout.csv")
    report, rows = run(q, args.tag, {"holdout": hold, "qa_testset": qa_df})
    for name, m in report["approaches"].items():
        print(f"{name:<20} labelled: acc {m['accuracy']:.3f} macro-F1 {m['macro_f1']:.3f} unsure {m['unsure_rate']:.3f} "
              f"| holdout: acc {report['holdout'][name]['accuracy']:.3f} F1 {report['holdout'][name]['macro_f1']:.3f} "
              f"| QA set: acc {report['qa_testset'][name]['accuracy']:.3f} | {m['mean_ms']} ms")
    if args.verbose:
        for r in rows:
            if not r["approach"].startswith("embedding_unmasked"):
                print(f"  [{r['approach']}] {r['question']}  gold={r['gold']}  pred={r['predicted']}")


if __name__ == "__main__":
    main()
