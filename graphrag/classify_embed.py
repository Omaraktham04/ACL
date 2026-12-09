"""Neural intent classifier: embedding similarity with all-MiniLM-L6-v2.

The example phrasings of each intent are embedded once (entity mentions are
replaced by placeholders such as DRIVER / YEAR so the vectors capture the
*question form*, not the names).  A message goes to the intent of its nearest
examples by cosine similarity, but only if

* the best score is at least ``MIN_SCORE`` and
* it beats the best *other* intent by at least ``MARGIN``;

otherwise the classifier returns ``None`` and the assistant asks the user to
rephrase instead of guessing.  ``out_of_scope`` is never decided by similarity
alone: it also needs an explicit signal (no F1 entity/vocabulary at all, or an
unanswerable-topic word such as weather, salary or tyres).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .classify_rules import OOS, has_f1_signal
from .embedder import get_embedder
from .entities import Extraction, extract
from .intents import EXAMPLES
from .lexicon import Lexicon
from .text import light

MIN_SCORE = 0.60   # chosen by leave-one-out on EXAMPLES (wrong answers weighted 2x)
MARGIN = 0.02
TOP_K = 2      # intent score = mean of its TOP_K most similar examples


@dataclass
class EmbedResult:
    intent: str | None
    score: float
    second: str | None
    second_score: float
    scores: dict = field(default_factory=dict)
    reason: str = ""


class EmbeddingClassifier:
    def __init__(self, lex: Lexicon, examples: dict[str, list[str]] | None = None,
                 min_score: float = MIN_SCORE, margin: float = MARGIN):
        self.lex = lex
        self.min_score, self.margin = min_score, margin
        self.emb = get_embedder()
        examples = examples or EXAMPLES
        self.labels, texts = [], []
        for intent, exs in examples.items():
            for e in exs:
                self.labels.append(intent)
                texts.append(extract(e, lex).masked())
        self.matrix = self.emb.encode(texts)
        self.labels = np.array(self.labels)

    def intent_scores(self, ex: Extraction) -> dict[str, float]:
        v = self.emb.encode([ex.masked()])[0]
        sims = self.matrix @ v
        out = {}
        for intent in dict.fromkeys(self.labels):
            s = np.sort(sims[self.labels == intent])[::-1][:TOP_K]
            out[intent] = float(s.mean())
        return out

    def classify(self, ex: Extraction) -> EmbedResult:
        scores = self.intent_scores(ex)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        (best, s1), (second, s2) = ranked[0], ranked[1]
        if best == "out_of_scope":
            # never refuse on similarity alone
            if not has_f1_signal(ex) or OOS.search(light(ex.text)):
                return EmbedResult("out_of_scope", s1, second, s2, scores, "similarity + domain check")
            return EmbedResult(None, s1, second, s2, scores, "nearest is out-of-scope but message has F1 content")
        if s1 < self.min_score:
            if not has_f1_signal(ex):
                return EmbedResult("out_of_scope", s1, second, s2, scores, "low similarity and no F1 content")
            return EmbedResult(None, s1, second, s2, scores, f"best score {s1:.2f} < {self.min_score}")
        if s1 - s2 < self.margin:
            return EmbedResult(None, s1, second, s2, scores, f"margin {s1 - s2:.3f} < {self.margin}")
        return EmbedResult(best, s1, second, s2, scores, "ok")
