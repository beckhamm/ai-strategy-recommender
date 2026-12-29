"""Feature encoding, the XGBoost recommender and per-prediction explanations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

from .simulate import ACCREDITATION, CATEGORICAL_FEATURES, LAB_TYPES, NUMERIC_FEATURES, PAIN_POINTS, STRATEGIES

CATEGORIES = {"lab_type": LAB_TYPES, "pain_point": PAIN_POINTS, "accreditation": ACCREDITATION}

DEFAULT_PARAMS = dict(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.8,
    min_child_weight=2,
    reg_lambda=1.0,
    objective="multi:softprob",
    eval_metric="mlogloss",
    tree_method="hist",
    n_jobs=4,
)


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode with a fixed category list so training and serving always agree on columns."""
    out = df[NUMERIC_FEATURES].astype(float).copy()
    for col in CATEGORICAL_FEATURES:
        values = df[col].astype(str)
        unknown = set(values) - set(CATEGORIES[col])
        if unknown:
            raise ValueError(f"unknown {col}: {sorted(unknown)}")
        for cat in CATEGORIES[col]:
            out[f"{col}={cat}"] = (values == cat).astype(float)
    return out


def feature_of(column: str) -> str:
    """Encoded column -> original questionnaire field."""
    return column.split("=", 1)[0]


@dataclass
class StrategyModel:
    booster: xgb.XGBClassifier
    columns: list[str]

    @classmethod
    def fit(cls, df: pd.DataFrame, y: np.ndarray, params: dict | None = None, balanced: bool = True):
        X = encode(df)
        clf = xgb.XGBClassifier(**{**DEFAULT_PARAMS, **(params or {})})
        weights = compute_sample_weight("balanced", y) if balanced else None
        clf.fit(X, y, sample_weight=weights)
        return cls(clf, list(X.columns))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict_proba(encode(df)[self.columns])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(df).argmax(1)

    def contributions(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        """TreeSHAP contributions from XGBoost itself: shape (rows, classes, questionnaire fields + bias)."""
        dm = xgb.DMatrix(encode(df)[self.columns])
        raw = self.booster.get_booster().predict(dm, pred_contribs=True)  # (rows, classes, cols + 1)
        fields = list(dict.fromkeys(feature_of(c) for c in self.columns))
        idx = {f: [i for i, c in enumerate(self.columns) if feature_of(c) == f] for f in fields}
        grouped = np.stack([raw[:, :, idx[f]].sum(-1) for f in fields], axis=-1)
        return np.concatenate([grouped, raw[:, :, -1:]], axis=-1), fields

    def explain(self, row: pd.DataFrame, top: int = 4) -> list[dict]:
        """Top reasons (in log-odds) for and against the recommended strategy of a single assessment."""
        contrib, fields = self.contributions(row)
        k = int(self.predict(row)[0])
        values = contrib[0, k, :-1]
        order = np.argsort(-np.abs(values))[:top]
        return [{"field": fields[i], "value": row.iloc[0][fields[i]], "impact": float(values[i])} for i in order]

    def save(self, path: str) -> None:
        self.booster.save_model(path)

    @classmethod
    def load(cls, path: str) -> "StrategyModel":
        clf = xgb.XGBClassifier()
        clf.load_model(path)
        return cls(clf, list(clf.get_booster().feature_names))


def label_names(y) -> list[str]:
    return [STRATEGIES[int(k)] for k in y]
