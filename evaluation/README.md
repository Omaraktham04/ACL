# Evaluation

## Test sets (`data/`)

| File | What it is |
|---|---|
| `intent_labelled.csv` | 75 questions, 5 per intent including out-of-scope, phrased differently from the classifier examples in `graphrag/intents.py`. Used for the classifier comparison and confusion matrices. After the first run (v1) it was also used to improve the rules. |
| `intent_holdout.csv` | 45 questions, 3 per intent. Written before any tuning and never used to change a rule, example or threshold: the fair comparison. |
| `qa_testset.json` | 45 question-answering items (25 single, 5 ambiguous names, 5 follow-ups, 5 out-of-scope, 4 empty results, 1 prediction). An item has the turns, the expected outcome (`answer`, `clarify`, `refuse`, `empty`, `predict`), the gold intent, the gold entities (by Milestone 2 reference ids), and the template columns that hold the gold facts. **Gold values are not written by hand.** At evaluation time the correct template runs with the gold entities, and its rows are the gold facts. |

## Scripts (run from the repository root; add `--engine kuzu` to use the embedded test copy instead of Neo4j)

| Script | Output in `results/` |
|---|---|
| `run_intent_eval.py --tag final` | `intent_final.json` (accuracy, macro-F1, per intent, unsure rate, latency), confusion matrices for the labelled and hold-out sets (`*_confusion_*.csv/png`), `intent_final_errors.csv` |
| `intent_examples.py` | `intent_examples.md`: one example per intent with the template and its result, plus four different questions per intent |
| `entity_examples.py` | `entity_examples.md`: tricky entity inputs and follow-up conversations with the cache |
| `run_qa_eval.py --tag baseline --configs zero-v1,few-v1` | `qa_baseline_pipeline.json` (per item: outcome, intent, entities, retrieval vs gold), `qa_baseline_answers.jsonl` (every model × prompt configuration, with correctness, faithfulness, extra numbers and names, latency, tokens), `qa_baseline_probes.jsonl` (insufficient-context probes), `qa_baseline_summary.json` |
| `rescore.py --tag baseline` | recomputes all metrics of a finished run with the current `metrics.py` and adds the no-LLM direct reading as a reference row |
| `run_qa_eval.py --tag improved --configs zero-v2,few-v2` | the same files for the improved prompt (before-and-after) |
| `run_explanations.py --tag final` | `explanations_final.jsonl` and `_summary.json`: the 7 driver-race cases, probability, class, actual finish, top SHAP inputs, every model's explanation, fidelity, causal flags |
| `make_qualitative_sheet.py --tag final` | prints the items (saved as `qualitative_sheet_final_items.txt`) and writes `qualitative_sheet_final.csv` and `.xlsx` for the two raters |
| `make_qualitative_sheet.py --score results/qualitative_sheet_final.xlsx` | mean fluency per model and intent, causal-language rate, agreement between the raters |
| `summarize.py` | `summary.md` (all tables) and `error_analysis_<tag>.csv` (every failed answer with its stage) |

## The qualitative sheet

`results/qualitative_sheet_final.xlsx` has 170 items: 4 questions per intent, answered by every compared model with the deployed prompt, plus explanations and fixed system replies. The rubric is in the second sheet and is also printed by the script.

* **Fluency** is about how the answer reads, not whether the numbers are right; correctness is measured automatically.
* **Causal = yes** when a statistic or a model input is presented as the cause of a result.

**How to rate (two team members).** Each rater takes their own copy of the Excel file and fills only their own two columns: rater 1 fills `fluency_rater1` and `causal_rater1`, and rater 2 fills `fluency_rater2` and `causal_rater2`. Neither looks at the other's scores. Then copy rater 2's two columns into rater 1's file, save it as `results/qualitative_sheet_final.xlsx`, and run `make_qualitative_sheet.py --score results/qualitative_sheet_final.xlsx`. Paste the printed tables into section 8 of `REPORT.md`.
