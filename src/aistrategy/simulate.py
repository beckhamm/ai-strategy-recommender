"""Simulated AI-readiness assessments for clinical laboratories.

No public dataset pairs laboratory profiles with the AI strategy experts would recommend, so this module
*simulates* one from a transparent rubric (see ``STRATEGIES`` and ``expert_rubric``). Every assumption is in
code, which makes the benchmark honest about what it measures: how well a model recovers a known decision
process from noisy questionnaire answers, not real-world validity.

Generation has three layers of noise on purpose:

1. Questionnaire answers are correlated the way they tend to be in practice (bigger labs have better
   information systems, more budget and more staff), not independent coin flips.
2. The expert does not see the true readiness, only a noisy perception of it (``perception_noise``).
3. A share of labels is replaced by a plausible neighbouring strategy (``label_noise``), mimicking expert
   disagreement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STRATEGIES = [
    "Foundations first",       # fix data capture / LIS before any AI
    "Automation & analytics",  # rules, RPA and dashboards: value without ML risk
    "Buy vendor AI",           # switch on AI modules from the LIS / analyzer vendor
    "Partner pilot",           # co-develop a scoped pilot with a vendor or university
    "Build in-house",          # own data team builds and operates models
]

LAB_TYPES = ["hospital", "reference", "public_health", "research", "clinic"]
PAIN_POINTS = ["turnaround_time", "qc_errors", "staff_shortage", "cost_pressure", "reporting_burden"]
ACCREDITATION = ["none", "national", "international"]

# Neighbouring strategies an expert might reasonably pick instead (used for label noise).
NEIGHBOURS = {
    0: [1],
    1: [0, 2],
    2: [1, 3],
    3: [2, 4],
    4: [3],
}

NUMERIC_FEATURES = [
    "annual_tests_k", "staff", "lis_maturity", "digitized_pct", "data_quality", "it_budget_pct",
    "leadership_support", "ai_literacy", "risk_tolerance", "has_data_team", "has_api",
]
CATEGORICAL_FEATURES = ["lab_type", "pain_point", "accreditation"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _clip(x, lo, hi):
    return np.clip(x, lo, hi)


def simulate_assessments(n: int = 6000, seed: int = 7) -> pd.DataFrame:
    """Draw ``n`` questionnaire answers with realistic correlations."""
    rng = np.random.default_rng(seed)
    lab_type = rng.choice(LAB_TYPES, size=n, p=[0.35, 0.15, 0.12, 0.08, 0.30])
    size_shift = pd.Series(lab_type).map(
        {"hospital": 0.4, "reference": 1.2, "public_health": 0.2, "research": -0.3, "clinic": -1.0}
    ).to_numpy()
    scale = rng.normal(size_shift, 0.8)  # latent "size / resources" factor

    annual_tests_k = np.round(np.exp(5.0 + 1.1 * scale + rng.normal(0, 0.35, n)), 1)  # thousands per year
    staff = np.maximum(2, np.round(np.exp(2.8 + 0.9 * scale + rng.normal(0, 0.3, n)))).astype(int)
    lis_maturity = _clip(np.round(1.6 + 0.8 * scale + rng.normal(0, 0.8, n)), 0, 4).astype(int)
    digitized_pct = _clip(35 + 14 * lis_maturity + rng.normal(0, 12, n), 0, 100).round(0)
    data_quality = _clip(30 + 0.45 * digitized_pct + rng.normal(0, 12, n), 0, 100).round(0)
    it_budget_pct = _clip(rng.gamma(2.0, 0.9, n) + 0.5 * scale, 0.2, 9.0).round(1)
    leadership_support = _clip(np.round(3 + 0.4 * scale + rng.normal(0, 1.0, n)), 1, 5).astype(int)
    ai_literacy = _clip(np.round(2.4 + 0.5 * scale + 0.3 * (lab_type == "research") + rng.normal(0, 0.9, n)), 1, 5)
    ai_literacy = ai_literacy.astype(int)
    p_team = 1 / (1 + np.exp(-(-2.2 + 1.3 * scale + 0.6 * (ai_literacy - 3) + 1.0 * (lab_type == "research"))))
    has_data_team = (rng.random(n) < p_team).astype(int)
    has_api = (rng.random(n) < 1 / (1 + np.exp(-(lis_maturity - 2.3) * 1.6))).astype(int)
    risk_tolerance = _clip(np.round(rng.normal(3, 1.0, n) + 0.4 * (lab_type == "research")), 1, 5).astype(int)
    pain_point = rng.choice(PAIN_POINTS, size=n, p=[0.28, 0.18, 0.22, 0.20, 0.12])
    accreditation = np.where(
        rng.random(n) < 1 / (1 + np.exp(-(scale - 0.3) * 1.4)),
        rng.choice(["national", "international"], size=n, p=[0.55, 0.45]),
        "none",
    )
    return pd.DataFrame({
        "lab_type": lab_type, "annual_tests_k": annual_tests_k, "staff": staff, "lis_maturity": lis_maturity,
        "digitized_pct": digitized_pct, "data_quality": data_quality, "it_budget_pct": it_budget_pct,
        "leadership_support": leadership_support, "ai_literacy": ai_literacy, "has_data_team": has_data_team,
        "has_api": has_api, "risk_tolerance": risk_tolerance, "pain_point": pain_point,
        "accreditation": accreditation,
    })


def readiness_scores(df: pd.DataFrame) -> pd.DataFrame:
    """The rubric's four 0-100 pillars, computed from questionnaire answers."""
    data = 0.35 * (df["lis_maturity"] / 4 * 100) + 0.35 * df["data_quality"] + 0.30 * df["digitized_pct"]
    talent = (
        0.45 * ((df["ai_literacy"] - 1) / 4 * 100)
        + 0.40 * df["has_data_team"] * 100
        + 0.15 * (df["lab_type"] == "research") * 100
    )
    invest = (
        0.45 * np.minimum(df["it_budget_pct"] / 6, 1) * 100
        + 0.35 * ((df["leadership_support"] - 1) / 4 * 100)
        + 0.20 * np.minimum(np.log10(df["annual_tests_k"] + 1) / 4, 1) * 100
    )
    integ = 0.6 * df["has_api"] * 100 + 0.4 * (df["lis_maturity"] / 4 * 100)
    return pd.DataFrame({"data": data, "talent": talent, "investment": invest, "integration": integ})


def expert_rubric(scores: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Map readiness pillars to a strategy, the way the documented rubric says an expert would."""
    data, talent, invest, integ = (scores[c].to_numpy() for c in ["data", "talent", "investment", "integration"])
    risk = df["risk_tolerance"].to_numpy()
    strict = (df["accreditation"] == "international").to_numpy()
    pain = df["pain_point"].to_numpy()

    out = np.full(len(df), 1)  # default: automation & analytics
    foundations = data < 45
    build = (data >= 62) & (talent >= 60) & (invest >= 55) & (risk >= 3)
    partner = (data >= 52) & (talent >= 35) & (invest >= 45) & ~build
    buy = (data >= 50) & (integ >= 55) & (invest >= 38) & ~build & ~partner
    # Labs under international accreditation take the more controlled route when the call is close.
    partner_to_buy = partner & strict & (risk <= 3) & (integ >= 55)
    # Reporting burden and cost pressure are usually solved by automation before ML.
    automate_instead = (pain == "reporting_burden") & ~build & (data < 60)

    out[buy] = 2
    out[partner] = 3
    out[partner_to_buy] = 2
    out[build] = 4
    out[automate_instead] = 1
    out[foundations] = 0
    return out


def make_dataset(
    n: int = 6000, seed: int = 7, perception_noise: float = 6.0, label_noise: float = 0.08
) -> pd.DataFrame:
    """Questionnaire answers plus the strategy label an (imperfect) expert would give."""
    rng = np.random.default_rng(seed + 1)
    df = simulate_assessments(n, seed)
    scores = readiness_scores(df)
    perceived = scores + rng.normal(0, perception_noise, scores.shape)
    y = expert_rubric(perceived, df)
    flip = rng.random(n) < label_noise
    y[flip] = [rng.choice(NEIGHBOURS[int(k)]) for k in y[flip]]
    df["strategy"] = y
    return df
