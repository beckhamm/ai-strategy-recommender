"""Train and evaluate the recommender; writes reports/metrics.json, figures and models/strategy.json.

Run: ``PYTHONPATH=src python -m aistrategy.train``
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .model import StrategyModel, encode
from .simulate import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    STRATEGIES,
    expert_rubric,
    make_dataset,
    readiness_scores,
)

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
MODELS = ROOT / "models"
SEED = 7


def _scores(y_true, proba) -> dict:
    pred = proba.argmax(1)
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 4),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro")), 4),
        "log_loss": round(float(log_loss(y_true, proba, labels=list(range(len(STRATEGIES))))), 4),
    }


def _sk_pre():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def baselines() -> dict:
    return {
        "Majority class": make_pipeline(_sk_pre(), DummyClassifier(strategy="prior")),
        "Logistic regression": make_pipeline(_sk_pre(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random forest": make_pipeline(
            _sk_pre(), RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=SEED,
                                              n_jobs=4)
        ),
    }


def cross_validate(X: pd.DataFrame, y: np.ndarray, folds: int = 5) -> dict:
    skf = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    res: dict[str, list] = {}
    for tr, va in skf.split(X, y):
        for name, est in baselines().items():
            est.fit(X.iloc[tr], y[tr])
            res.setdefault(name, []).append(_scores(y[va], est.predict_proba(X.iloc[va]))["macro_f1"])
        m = StrategyModel.fit(X.iloc[tr], y[tr])
        res.setdefault("XGBoost", []).append(_scores(y[va], m.predict_proba(X.iloc[va]))["macro_f1"])
    return {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} for k, v in res.items()}


def run(n: int = 6000) -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = make_dataset(n, SEED)
    X, y = df[FEATURES], df["strategy"].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

    cv = cross_validate(X_tr, y_tr)
    results = {}
    for name, est in baselines().items():
        est.fit(X_tr, y_tr)
        results[name] = _scores(y_te, est.predict_proba(X_te))
    model = StrategyModel.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)
    results["XGBoost"] = _scores(y_te, proba)

    # Ceiling: the rubric applied to the *true* (noise-free) readiness scores. Labels carry perception and
    # label noise, so no model should be expected to beat this.
    oracle = expert_rubric(readiness_scores(X_te), X_te)
    ceiling = {
        "accuracy": round(float(accuracy_score(y_te, oracle)), 4),
        "macro_f1": round(float(f1_score(y_te, oracle, average="macro")), 4),
    }

    pred = proba.argmax(1)
    cm = confusion_matrix(y_te, pred, labels=range(len(STRATEGIES)))
    contrib, fields = model.contributions(X_te)
    k = pred
    chosen = contrib[np.arange(len(k)), k, :-1]  # contributions toward the recommended class
    importance = pd.Series(np.abs(chosen).mean(0), index=fields).sort_values(ascending=False)

    # Sensitivity: how fast does quality fall as labels get noisier?
    sens = []
    for noise in [0.0, 0.08, 0.15, 0.25]:
        d = make_dataset(n, SEED, label_noise=noise)
        a, b, ya, yb = train_test_split(d[FEATURES], d["strategy"].to_numpy(), test_size=0.25,
                                        stratify=d["strategy"], random_state=SEED)
        f1 = _scores(yb, StrategyModel.fit(a, ya).predict_proba(b))["macro_f1"]
        sens.append({"label_noise": noise, "macro_f1": f1})

    model.save(str(MODELS / "strategy.ubj"))
    metrics = {
        "n_assessments": n,
        "test_size": int(len(y_te)),
        "class_share": {STRATEGIES[i]: round(float((y == i).mean()), 3) for i in range(len(STRATEGIES))},
        "cv_macro_f1_5fold": cv,
        "test": results,
        "rubric_ceiling_test": ceiling,
        "label_noise_sensitivity": sens,
        "per_class_f1": dict(zip(STRATEGIES, np.round(f1_score(y_te, pred, average=None), 4).tolist())),
        "confusion_matrix": cm.tolist(),
        "mean_abs_shap_top": {k: round(float(v), 4) for k, v in importance.head(8).items()},
        "encoded_columns": len(encode(X_te.head(1)).columns),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _plots(cm, importance, results, ceiling, sens)
    return metrics


def _plots(cm, importance, results, ceiling, sens):
    short = ["Foundations", "Automate", "Buy", "Partner", "Build"]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(short)):
        for j in range(len(short)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if norm[i, j] > 0.55 else "#222")
    ax.set_xticks(range(5), short, rotation=25)
    ax.set_yticks(range(5), short)
    ax.set_xlabel("Recommended by model")
    ax.set_ylabel("Expert label")
    ax.set_title("XGBoost confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    imp = importance.head(10)[::-1]
    ax.barh(imp.index, imp.values, color="#2563eb")
    ax.set_xlabel("mean |SHAP| toward the recommended strategy (log-odds)")
    ax.set_title("What drives the recommendation")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    names = list(results)
    vals = [results[n]["macro_f1"] for n in names]
    ax.barh(names, vals, color=["#9ca3af"] * (len(names) - 1) + ["#2563eb"])
    ax.axvline(ceiling["macro_f1"], color="#dc2626", ls="--", label=f"rubric ceiling {ceiling['macro_f1']:.2f}")
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("macro F1 (test)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot([s["label_noise"] for s in sens], [s["macro_f1"] for s in sens], "o-", color="#2563eb")
    ax.set_xlabel("share of noisy expert labels")
    ax.set_ylabel("macro F1 (test)")
    ax.set_title("Sensitivity to expert disagreement")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIG / "label_noise.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
