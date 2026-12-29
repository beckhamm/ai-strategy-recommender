"""Streamlit front end: fill in the readiness questionnaire, get a strategy, the reasons and a 90-day plan.

Run: ``streamlit run app/streamlit_app.py``
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aistrategy.model import StrategyModel  # noqa: E402
from aistrategy.playbook import PLAYBOOK  # noqa: E402
from aistrategy.simulate import FEATURES, LAB_TYPES, PAIN_POINTS, STRATEGIES, make_dataset  # noqa: E402

LABELS = {
    "annual_tests_k": "Annual test volume (thousands)", "staff": "Laboratory staff", "lis_maturity": "LIS maturity",
    "digitized_pct": "Results captured digitally (%)", "data_quality": "Data quality score", "it_budget_pct":
    "IT budget (% of revenue)", "leadership_support": "Leadership support", "ai_literacy": "Staff AI literacy",
    "risk_tolerance": "Risk tolerance", "has_data_team": "In-house data team", "has_api": "LIS has an API",
    "lab_type": "Laboratory type", "pain_point": "Main pain point", "accreditation": "Accreditation",
}


@st.cache_resource
def load_model() -> StrategyModel:
    path = ROOT / "models" / "strategy.ubj"
    if path.exists():
        return StrategyModel.load(str(path))
    df = make_dataset()
    return StrategyModel.fit(df[FEATURES], df["strategy"].to_numpy())


st.set_page_config(page_title="AI Strategy Recommender", page_icon="🧪", layout="wide")
st.title("🧪 AI strategy recommender for clinical laboratories")
st.caption("Trained on simulated assessments from a documented rubric. A decision aid, not a verdict.")

with st.sidebar:
    st.header("Readiness questionnaire")
    row = {
        "lab_type": st.selectbox(LABELS["lab_type"], LAB_TYPES),
        "annual_tests_k": st.number_input(LABELS["annual_tests_k"], 1.0, 50000.0, 250.0, step=10.0),
        "staff": st.number_input(LABELS["staff"], 2, 3000, 25),
        "lis_maturity": st.select_slider(LABELS["lis_maturity"], [0, 1, 2, 3, 4], 2,
                                         help="0 paper, 1 basic LIS, 2 integrated LIS, 3 LIS + middleware, "
                                              "4 cloud + APIs"),
        "digitized_pct": st.slider(LABELS["digitized_pct"], 0, 100, 70),
        "data_quality": st.slider(LABELS["data_quality"], 0, 100, 60),
        "it_budget_pct": st.slider(LABELS["it_budget_pct"], 0.2, 9.0, 2.0, 0.1),
        "leadership_support": st.slider(LABELS["leadership_support"], 1, 5, 3),
        "ai_literacy": st.slider(LABELS["ai_literacy"], 1, 5, 2),
        "risk_tolerance": st.slider(LABELS["risk_tolerance"], 1, 5, 3),
        "has_data_team": int(st.checkbox(LABELS["has_data_team"])),
        "has_api": int(st.checkbox(LABELS["has_api"], True)),
        "pain_point": st.selectbox(LABELS["pain_point"], PAIN_POINTS),
        "accreditation": st.selectbox(LABELS["accreditation"], ["none", "national", "international"]),
    }

model = load_model()
x = pd.DataFrame([row])[FEATURES]
proba = model.predict_proba(x)[0]
best = STRATEGIES[int(proba.argmax())]
plan = PLAYBOOK[best]

left, right = st.columns([3, 2])
with left:
    st.subheader(f"Recommended: {best}")
    st.write(plan["why"])
    st.markdown("**First 90 days**")
    for step in plan["first_90_days"]:
        st.markdown(f"- {step}")
    st.markdown(f"**Track:** {plan['kpi']}")
    st.markdown("**Why the model chose this**")
    for r in model.explain(x):
        arrow = "⬆️ supports" if r["impact"] > 0 else "⬇️ argues against"
        st.markdown(f"- {LABELS.get(r['field'], r['field'])} = `{r['value']}` {arrow} ({r['impact']:+.2f})")
with right:
    st.markdown("**Probability per strategy**")
    st.bar_chart(pd.Series(proba, index=STRATEGIES, name="probability"), horizontal=True)
