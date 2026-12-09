"""The Milestone 1 podium model, loaded from file (never re-trained here), with
live local explanations set up exactly as in Milestone 1:

* SHAP: ``shap.TreeExplainer(clf)`` on the transformed inputs (28 features +
  missing-value indicators), class 1 = podium.  Indicator contributions are
  added to their feature so every explanation is over the 28 named inputs.
* LIME: ``LimeTabularExplainer`` on the transformed training split
  (2003-2016), discretize_continuous=True, 4,000 samples, random_state=42.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import M1_DIR

SEED = 42


@dataclass
class Prediction:
    probability: float
    predicted_podium: bool
    threshold: float
    base_value: float
    contributions: dict            # feature -> SHAP value (probability units), indicators merged
    values: dict                   # feature -> value used (NaN = imputed by the model)
    imputed: list = field(default_factory=list)


class PodiumModel:
    def __init__(self, m1_dir: Path = M1_DIR):
        import joblib

        import f1podium.preprocessing  # noqa: F401  (needed to unpickle the Winsorizer)

        m1_dir = Path(m1_dir)
        self.pipe = joblib.load(m1_dir / "model.joblib")
        self.spec = json.loads((m1_dir / "feature_spec.json").read_text(encoding="utf-8"))
        res_file = m1_dir / "m1_results.json"
        self.m1_results = json.loads(res_file.read_text(encoding="utf-8")) if res_file.is_file() else {}
        self.features: list[str] = self.spec["features"]
        self.threshold = float(self.spec["threshold"])
        self.medians = self.spec["train_medians"]
        self.prep = self.pipe.named_steps["prep"]
        self.clf = self.pipe.named_steps["clf"]
        ind = self.prep.named_steps["impute"].indicator_.features_
        self.t_names = list(self.features) + [f"missing_{self.features[i]}" for i in ind]
        self._shap = None
        self._lime = None
        self.m1_dir = m1_dir

    # ------------------------------------------------------------------
    def frame(self, values: dict) -> pd.DataFrame:
        row = {f: (np.nan if values.get(f) is None else float(values.get(f))) for f in self.features}
        return pd.DataFrame([row], columns=self.features).astype(float)

    def transform(self, values: dict) -> pd.DataFrame:
        return pd.DataFrame(self.prep.transform(self.frame(values)), columns=self.t_names)

    def probability(self, values: dict) -> float:
        return float(self.pipe.predict_proba(self.frame(values))[0, 1])

    @property
    def explainer(self):
        if self._shap is None:
            import shap

            self._shap = shap.TreeExplainer(self.clf)
        return self._shap

    def explain(self, values: dict) -> Prediction:
        X = self.frame(values)
        p = float(self.pipe.predict_proba(X)[0, 1])
        Xt = pd.DataFrame(self.prep.transform(X), columns=self.t_names)
        sv = self.explainer(Xt)
        vals = sv.values[0, :, 1] if sv.values.ndim == 3 else sv.values[0]
        base = float(np.atleast_1d(sv.base_values[0])[-1]) if np.ndim(sv.base_values[0]) else float(sv.base_values[0])
        contrib = {f: 0.0 for f in self.features}
        for name, v in zip(self.t_names, vals):
            key = name[len("missing_"):] if name.startswith("missing_") else name
            contrib[key] += float(v)
        imputed = [f for f in self.features if math.isnan(X.at[0, f])]
        return Prediction(p, p >= self.threshold, self.threshold, base, contrib,
                          {f: float(X.at[0, f]) for f in self.features}, imputed)

    # ------------------------------------------------------------------
    def lime(self, values: dict, num_features: int = 10, num_samples: int = 4000):
        """LIME explanation as in Milestone 1 (returns list of (condition, weight) and R^2)."""
        if self._lime is None:
            from lime.lime_tabular import LimeTabularExplainer

            mt = pd.read_csv(self.m1_dir / "modelling_table.csv.gz")
            X_tr = mt[mt.split == "train"][self.features].astype(float)
            Xt_tr = self.prep.transform(X_tr)
            self._lime = LimeTabularExplainer(Xt_tr, feature_names=self.t_names, class_names=["no podium", "podium"],
                                              mode="classification", discretize_continuous=True, random_state=SEED)
        row = self.transform(values).values[0]
        exp = self._lime.explain_instance(row, self.clf.predict_proba, num_features=num_features,
                                          num_samples=num_samples)
        return exp.as_list(label=1), float(exp.score), exp

    def global_findings(self) -> str:
        top = self.m1_results.get("shap_top") or []
        from .features import FIELDS

        names = [f"{FIELDS[f].label.lower()} ({v:.3f})" for f, v in top[:6] if f in FIELDS]
        return ("averaged over the Milestone 1 test season sample, the inputs with the largest mean |SHAP| were "
                + ", ".join(names) + "; starting position, qualifying pace and car strength dominate, while "
                "experience and context features add little. These describe how the model uses inputs, not causes.")


@lru_cache(maxsize=1)
def get_model() -> PodiumModel:
    return PodiumModel()
