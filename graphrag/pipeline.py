"""One conversational turn, end to end:

message -> entity extraction -> intent (deployed classifier) -> follow-up /
clarification handling with the session cache -> Cypher templates -> grounded
answers from two language models (or the direct reading when a call fails)
-> turn log.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .classify_rules import classify as rule_classify, names_an_intent
from .config import LOG_DIR, ModelSpec
from .entities import Extraction, extract, resolve
from .kg import KG, KGResult
from .lexicon import Lexicon
from .llm.prompts import DEFAULT_TASK, grounded_messages
from .llm.providers import API_ERROR, chat
from .readers import context_block, direct_reading
from .session import Pending, Session, describe_slots, match_option
from .templates import templates_for
from .text import light

REFUSAL = ("I don't have the knowledge to answer that. I can only answer questions that the Formula 1 knowledge "
           "graph covers: race results, points, wins and podiums, qualifying and grid positions, pit stops, "
           "circuits, constructors and seasons.")
REPHRASE = ("I'm not sure what you are asking. Could you rephrase it? For example: “How many podiums did "
            "Leclerc get in 2022?”, “Who won the 2019 German Grand Prix?” or “How reliable was "
            "Williams between 2014 and 2021?”")
NO_DATA = "The knowledge graph has no data for that question."


@dataclass
class ModelAnswer:
    model_id: str
    ok: bool
    text: str                 # what the UI shows (LLM answer, or the direct reading after a failure)
    error: str = ""
    detail: str = ""
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Turn:
    message: str
    kind: str                           # answer | clarify | refuse | rephrase | empty | predict | kg_error
    question: str = ""                  # the question as the LLM sees it (follow-ups include the earlier question)
    reply: str = ""
    intent: str | None = None
    intent_source: str = ""             # rules | embedding | cache (follow-up) | clarification
    classifier: dict = field(default_factory=dict)
    entities: dict = field(default_factory=dict)       # display form of the resolved slots
    slot_sources: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    kg: KGResult | None = None
    direct: str = ""
    prompt: list = field(default_factory=list)
    answers: list[ModelAnswer] = field(default_factory=list)
    prefill: dict = field(default_factory=dict)
    cache_before: dict = field(default_factory=dict)
    cache_after: dict = field(default_factory=dict)
    clarification_options: list = field(default_factory=list)
    slots: dict = field(default_factory=dict)


def message_flags(text: str) -> dict:
    t = light(text)
    flags = {}
    if re.search(r"\b(lost|lose|dropped|fell|worst|went backwards|losing)\b", t):
        flags["lost"] = True
    m = re.search(r"\btop (\d+|five|ten)\b", t)
    if m:
        flags["top_n"] = {"five": 5, "ten": 10}.get(m.group(1), None) or min(int(m.group(1)), 10)
    elif re.search(r"\b(full results|results of|classification|finishing order|top ten)\b", t):
        flags["top_n"] = 10
    return flags


class Assistant:
    def __init__(self, lex: Lexicon, kg: KG | None, classifier: str = "rules", embed_clf=None,
                 log_path: Path | None = None):
        self.lex = lex
        self.kg = kg
        self.classifier = classifier
        self.embed_clf = embed_clf
        self.log_path = log_path or (LOG_DIR / "turns.jsonl")

    # ------------------------------------------------------------------ intent
    def classify(self, ex: Extraction) -> tuple[str | None, dict]:
        if self.classifier == "hybrid":
            r = rule_classify(ex)
            top = sorted(r.scores.items(), key=lambda kv: -kv[1])[:3]
            if r.intent is not None or self.embed_clf is None:
                return r.intent, {"method": "hybrid: rules", "top3": [(k, round(v, 2)) for k, v in top],
                                  "reason": r.reason}
            e = self.embed_clf.classify(ex)
            etop = sorted(e.scores.items(), key=lambda kv: -kv[1])[:3]
            return e.intent, {"method": "hybrid: embedding fallback", "top3": [(k, round(v, 3)) for k, v in etop],
                              "reason": e.reason}
        if self.classifier == "embedding" and self.embed_clf is not None:
            r = self.embed_clf.classify(ex)
            top = sorted(r.scores.items(), key=lambda kv: -kv[1])[:3]
            return r.intent, {"method": "embedding", "top3": [(k, round(v, 3)) for k, v in top], "reason": r.reason}
        r = rule_classify(ex)
        top = sorted(r.scores.items(), key=lambda kv: -kv[1])[:3]
        return r.intent, {"method": "rules", "top3": [(k, round(v, 2)) for k, v in top], "reason": r.reason}

    # ------------------------------------------------------------------ turn
    def handle(self, message: str, session: Session, models: list[ModelSpec] | None = None,
               fewshot: bool = True, task: str = DEFAULT_TASK, run_llm: bool = True) -> Turn:
        session.turn += 1
        turn = Turn(message=message, kind="answer", cache_before=session.cache_view(self.lex))
        ex = extract(message, self.lex)
        forced: dict = {}
        follow_up = False
        intent = None
        question = message

        # 1) an answer to a clarification question?
        if session.pending is not None:
            p = session.pending
            chosen = match_option(message, p.options) if p.options else None
            if chosen is not None:
                forced = dict(p.forced)
                forced[p.mention or p.slot] = chosen
                intent, follow_up = p.intent, p.follow_up
                ex = extract(p.message, self.lex)
                question = f"{p.question or p.message} (clarified: {message})"
                turn.intent_source = "clarification"
            elif not p.options:
                new_intent, info = self.classify(ex)
                if new_intent is None or new_intent == p.intent or not names_an_intent(message):
                    # the reply supplies the missing slot: read it together with the question
                    ex = extract(p.message + " " + message, self.lex)
                    intent, follow_up, forced = p.intent, p.follow_up, dict(p.forced)
                    question = f"{p.question or p.message} (clarified: {message})"
                    turn.intent_source = "clarification"
            session.pending = None

        # 2) classify (and detect follow-ups that keep the cached intent)
        if intent is None:
            intent, info = self.classify(ex)
            turn.classifier = info
            turn.intent_source = info["method"]
            short = ex.n_tokens <= 6
            no_new_intent = not names_an_intent(message)
            if session.last_intent and intent != "out_of_scope" and (
                    (intent is None and (ex.has_any_entity() or ex.pronoun_driver or ex.pronoun_team))
                    or ((ex.follow_cue or short) and no_new_intent and ex.has_any_entity())):
                intent, follow_up = session.last_intent, True
                turn.intent_source = "cache (follow-up)"
                if session.last_question:
                    question = (f"{message} (a follow-up to the earlier question “{session.last_question}”, "
                                f"now for the extracted entities)")
            elif intent is not None and intent != "out_of_scope" and (ex.pronoun_driver or ex.pronoun_team):
                follow_up = False   # new intent, pronoun resolved from the cache inside resolve()
        turn.intent = intent
        turn.question = question

        if intent == "out_of_scope" and turn.classifier.get("reason") == "no F1 content" and (
                ex.follow_cue or ex.n_tokens <= 3) and session.last_intent:
            intent = None   # a short follow-up we cannot read is not refused: ask to rephrase
        if intent is None:
            turn.kind, turn.reply = "rephrase", REPHRASE
            return self._finish(turn, session)
        if intent == "out_of_scope":
            turn.kind, turn.reply = "refuse", REFUSAL
            return self._finish(turn, session)

        # 3) slots (entities + cache) -> clarification if needed
        res = resolve(intent, ex, self.lex, session.cache, follow_up, forced)
        turn.slots, turn.slot_sources, turn.notes = dict(res.slots), dict(res.sources), list(res.notes)
        turn.entities = describe_slots(res.slots, self.lex)

        if intent == "podium_prediction":
            turn.kind = "predict"
            from .prediction.features import parse_prerace

            turn.prefill = {"driver": res.slots.get("driver"), "race": res.slots.get("race"),
                            "grid": ex.grid, "quali": ex.quali, "constructor": res.slots.get("constructor"),
                            "features": parse_prerace(message)}
            if res.clarification and not res.slots.get("race"):
                turn.notes.append("No race recognised; choose it in the prediction view.")
            turn.reply = "Opening the prediction view with the details from your message."
            session.update_cache(res.slots, res.sources)
            session.last_intent = intent
            return self._finish(turn, session)

        if res.clarification is not None:
            c = res.clarification
            session.pending = Pending(intent, ex.text, c.slot, c.options, c.mention, forced, follow_up,
                                      question=question)
            turn.kind, turn.reply = "clarify", c.question
            turn.clarification_options = [label for _, label in c.options]
            return self._finish(turn, session)

        session.last_intent = intent
        if not follow_up:
            session.last_question = question
        if res.empty_reason:
            turn.kind, turn.reply = "empty", f"{NO_DATA} {res.empty_reason}"
            session.update_cache(res.slots, res.sources)
            return self._finish(turn, session)

        # 4) retrieval
        if self.kg is None:
            turn.kind, turn.reply = "kg_error", "The knowledge graph is not connected (check the Neo4j settings)."
            return self._finish(turn, session)
        tids = templates_for(intent, res.slots, message_flags(message))
        kgres = self.kg.retrieve(tids, res.slots, message_flags(message))
        turn.kg = kgres
        session.update_cache(res.slots, res.sources)
        if kgres.error:
            turn.kind, turn.reply = "kg_error", "The knowledge graph query failed (see the log for details)."
            return self._finish(turn, session)
        if kgres.empty:
            turn.kind, turn.reply = "empty", NO_DATA
            return self._finish(turn, session)

        # 5) language models (or the direct reading)
        turn.direct = direct_reading(kgres)
        ctx = context_block(kgres)
        turn.prompt = grounded_messages(question, intent, turn.entities, ctx, fewshot=fewshot, task=task)
        for spec in (models or []):
            if not run_llm:
                turn.answers.append(ModelAnswer(spec.id, False, turn.direct, API_ERROR, "LLM disabled"))
                continue
            r = chat(spec, turn.prompt)
            text = r.text if r.ok else turn.direct
            turn.answers.append(ModelAnswer(spec.id, r.ok, text, r.error, r.detail, r.latency_s,
                                            r.input_tokens, r.output_tokens))
        turn.reply = turn.answers[0].text if turn.answers else turn.direct
        return self._finish(turn, session)

    # ------------------------------------------------------------------ log
    def _finish(self, turn: Turn, session: Session) -> Turn:
        turn.cache_after = session.cache_view(self.lex)
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(turn_record(turn, session), ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass
        return turn


def turn_record(turn: Turn, session: Session) -> dict:
    kg = turn.kg
    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session": session.id, "turn": session.turn,
        "user_message": turn.message, "question_for_llm": turn.question, "kind": turn.kind, "reply": turn.reply,
        "intent": turn.intent, "intent_source": turn.intent_source, "classifier": turn.classifier,
        "entities": turn.entities, "slot_sources": turn.slot_sources, "notes": turn.notes,
        "cache_before": turn.cache_before, "cache_after": turn.cache_after,
        "templates": [{"template": r.template_id, "cypher": r.cypher, "params": r.params, "rows": r.rows,
                       "ms": r.ms, "fallback_from": r.fallback_from, "error": r.error}
                      for r in (kg.retrievals if kg else [])],
        "prompt": turn.prompt,
        "answers": [asdict(a) for a in turn.answers],
        "direct_reading": turn.direct,
    }
