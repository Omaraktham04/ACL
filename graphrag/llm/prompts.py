"""Prompts for the grounded answer and for the prediction explanation.

Grounded-answer prompt = Persona (system message) + Context (question, detected
intent, extracted entities, retrieved rows with their scope) + Task (rules).
The few-shot variant adds worked examples as earlier chat turns; the examples
come from real template results for questions that are not in the test sets
(scripts/build_fewshot.py).  Prompt v1 (first run) always shows the same three
examples (fewshot.json).  Prompt v2 (improved run) shows only the example of the
question's own intent (fewshot_v2.json): in the first run the small models
copied facts from unrelated examples into their answers.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..intents import DESCRIPTIONS

PERSONA = (
    "You are PitWall, the Formula 1 statistics assistant of a fan website. "
    "Every answer you give is grounded in a Formula 1 knowledge graph: you receive the rows that a database "
    "query returned and turn them into a short, friendly, precise answer. You never use outside knowledge, "
    "you never guess, and you say so plainly when the rows do not answer the question."
)

TASK_V1 = """### Task
Answer the question using only the retrieved results above.
- Quote every number exactly as it appears in the results.
- Do not add any count, name, date or fact that is not in the results.
- If the results do not contain what the question asks, say that the knowledge graph does not have that information.
- Add one short sentence on the scope of the figures (what they cover and exclude), based on the Scope lines.
- Write 2 to 4 conversational sentences."""

# v2 = the 'after' prompt of the before-and-after experiment (REPORT.md, section 5.6).
# First run: faithfulness was the weakest metric under few-shot prompting, because the small
# models copied facts from the fixed examples into unrelated answers.  v2 adds the rules
# below and shows only the worked example of the question's own intent (fewshot_v2.json).
TASK_V2 = """### Task
Answer the question using only the retrieved results above.
- Use only names and numbers that appear in the rows or in the question, and copy them exactly.
- Do not calculate new numbers (no sums, differences or averages that are not in the rows); a rate such as
  0.831 may be written as 83.1%.
- Do not mention any driver, team, race or year that is not in the rows. The earlier example answer is about
  other data: never copy its names or numbers.
- If the rows do not answer the question, say that the knowledge graph does not have that information.
- End with one short sentence on the scope of the figures (what they cover and exclude), based on the Scope lines.
- Write 2 to 4 conversational sentences."""

TASKS = {"v1": TASK_V1, "v2": TASK_V2}
DEFAULT_TASK = "v2"
DEFAULT_FEWSHOT = True    # the deployed configuration (REPORT.md, section 5.6)

FEWSHOT_FILE = Path(__file__).with_name("fewshot.json")
FEWSHOT_V2_FILE = Path(__file__).with_name("fewshot_v2.json")


def entity_line(entities: dict) -> str:
    if not entities:
        return "none"
    return "; ".join(f"{k} = {v}" for k, v in entities.items() if v not in (None, "", [], ()))


def context_message(question: str, intent: str, entities: dict, context: str, task: str = DEFAULT_TASK) -> str:
    return (
        "### Context\n"
        f"Question: {question}\n"
        f"Detected intent: {intent} ({DESCRIPTIONS.get(intent, '')})\n"
        f"Extracted entities: {entity_line(entities)}\n"
        f"Retrieved results:\n{context}\n\n"
        f"{TASKS[task]}\nAnswer:"
    )


def load_fewshot(task: str = "v1", intent: str | None = None, with_refusal: bool = False) -> list[dict]:
    """v1: the three fixed examples.  v2: only the worked example of this intent (optionally preceded by
    the example whose rows do not answer the question; it did not help on our dev questions)."""
    path = FEWSHOT_V2_FILE if task == "v2" else FEWSHOT_FILE
    if not path.is_file():
        return []
    examples = json.loads(path.read_text(encoding="utf-8"))
    if task != "v2":
        return examples
    same = [e for e in examples if not e.get("refusal") and e["intent"] == intent][:1]
    return ([e for e in examples if e.get("refusal")] if with_refusal else []) + same


def grounded_messages(question: str, intent: str, entities: dict, context: str,
                      fewshot: bool = True, task: str = DEFAULT_TASK) -> list[dict]:
    msgs = [{"role": "system", "content": PERSONA}]
    if fewshot:
        for ex in load_fewshot(task, intent):
            msgs.append({"role": "user", "content": context_message(ex["question"], ex["intent"], ex["entities"],
                                                                    ex["context"], task)})
            msgs.append({"role": "assistant", "content": ex["answer"]})
    msgs.append({"role": "user", "content": context_message(question, intent, entities, context, task)})
    return msgs


# ---------------------------------------------------------------------------
# prediction explanation
# ---------------------------------------------------------------------------
EXPLAIN_PERSONA = (
    "You are PitWall's model explainer. You explain to Formula 1 fans, in plain language, why a machine-learning "
    "model gave a certain podium probability. You only use the numbers you are given and you never claim that a "
    "feature caused a result: a large contribution means the model relies on that feature for this prediction."
)

EXPLAIN_TASK = """### Task
Write 4 to 6 sentences for a non-technical F1 fan:
1. Start with the predicted podium probability and the predicted class exactly as given.
2. Name the inputs that pushed the probability up and roughly by how much (use the percentage points given).
3. Name the inputs that pushed it down and roughly by how much.
4. You may add one pre-race fact from the knowledge graph if it is listed, saying it comes from races before this one.
Rules: only use features, values and facts listed above; do not invent any. Do not say a feature caused,
led to or was the reason for a podium; say the model relied on it or that it pushed the estimate up or down.
Explanation:"""


def explanation_messages(payload: dict) -> list[dict]:
    lines = ["### Context",
             f"Driver: {payload['driver']}   Race: {payload['race']}",
             f"Predicted podium probability: {payload['probability_pct']}%   Threshold: {payload['threshold_pct']}%   "
             f"Predicted class: {payload['predicted_class']}",
             f"Model's average podium probability (starting point of the explanation): {payload['base_pct']}%",
             "Input values:"]
    lines += [f"- {f['label']}: {f['value_text']}" for f in payload["features"]]
    lines.append("Inputs that pushed the probability UP (local SHAP contributions, percentage points):")
    lines += [f"- {c['label']} = {c['value_text']}: +{c['pp']:.1f} pp" for c in payload["positive"]] or ["- none"]
    lines.append("Inputs that pushed the probability DOWN:")
    lines += [f"- {c['label']} = {c['value_text']}: {c['pp']:.1f} pp" for c in payload["negative"]] or ["- none"]
    lines.append("Global findings from Milestone 1 (what the model relies on overall): " + payload["global_findings"])
    if payload.get("graph_facts"):
        lines.append("Pre-race facts from the knowledge graph (only races before this one):")
        lines += [f"- {fact}" for fact in payload["graph_facts"]]
    return [{"role": "system", "content": EXPLAIN_PERSONA},
            {"role": "user", "content": "\n".join(lines) + "\n\n" + EXPLAIN_TASK}]
