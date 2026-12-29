# AI Strategy Recommender for Clinical Laboratories

![CI](https://github.com/beckhamm/ai-strategy-recommender/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![XGBoost](https://img.shields.io/badge/model-XGBoost-1f6feb)
![License](https://img.shields.io/badge/license-MIT-green)

**Should this lab buy an AI module, run a pilot with a partner, build its own models, or fix its data first?**
A lab fills in a 14-question readiness assessment; an XGBoost model recommends one of five adoption strategies,
explains the recommendation with SHAP values, and returns a concrete 90-day plan. A Streamlit app wraps it for
non-technical users.

| Strategy | When it fits |
|---|---|
| **Foundations first** | Data is still on paper or unreliable: fix capture and quality before any AI |
| **Automation & analytics** | The pain point is solvable with rules, dashboards and auto-verification |
| **Buy vendor AI** | Data and integrations are ready, but no in-house team |
| **Partner pilot** | Promising data and some skills: share the risk on one scoped use case |
| **Build in-house** | Strong data, a data team, budget and appetite for risk |

## Important: the data is simulated

There is no public dataset that pairs laboratory profiles with the strategy an expert would recommend. So this
project **simulates** 6,000 assessments from a rubric that is written out in code
([`simulate.py`](src/aistrategy/simulate.py)), with three deliberate sources of noise:

1. **Correlated answers:** bigger labs tend to have better information systems, budgets and staff, as in practice.
2. **Imperfect perception:** the expert sees each readiness pillar with ±6 points of noise.
3. **Expert disagreement:** 8% of labels are swapped for a neighbouring strategy.

The numbers below therefore measure *how well a model recovers a known decision process from noisy
questionnaire data*. They say nothing about real-world validity; that would need labels from real assessments.

## Results (1,500 held-out assessments)

| Model | CV macro F1 (5-fold) | Test macro F1 | Test accuracy | Log loss |
|---|---|---|---|---|
| Majority class | 0.111 | 0.111 | 38.5% | 1.296 |
| Logistic regression | 0.605 ± 0.023 | 0.615 | 70.2% | 0.766 |
| Random forest | 0.661 ± 0.023 | 0.680 | 74.5% | 0.714 |
| **XGBoost** (selected) | **0.675 ± 0.030** | **0.701** | **75.3%** | **0.681** |
| *Ceiling: the rubric applied to noise-free scores* | | *0.741* | *77.3%* | |

Because the labels themselves are noisy, even the rubric that generated them only scores 0.741 macro F1 against
them. XGBoost closes most of the gap between logistic regression and that ceiling.

<p align="center">
  <img src="reports/figures/model_comparison.png" width="48%">
  <img src="reports/figures/confusion_matrix.png" width="44%">
</p>

- Per-class F1: Foundations 0.82, Automation 0.73, Buy 0.75, **Partner 0.55**, Build 0.66. Partner pilots sit
  between "buy" and "build", so they are the hardest to separate, which is also where human experts disagree most.
- Classes are imbalanced (Build in-house is 2.4% of labs); training uses balanced sample weights.
- With no swapped labels the model reaches 0.72 macro F1; at 25% swapped labels it drops to 0.54
  ([`label_noise.png`](reports/figures/label_noise.png)).

## Why a recommendation was made

XGBoost computes exact TreeSHAP values (`pred_contribs=True`); the one-hot columns are summed back to the
original questionnaire fields so each reason is readable.

<p align="center"><img src="reports/figures/feature_importance.png" width="60%"></p>

Information-system maturity, digitization and data quality dominate, which matches the rubric's design: data
readiness gates everything else.

## Approach

```mermaid
flowchart LR
    A[Readiness questionnaire<br/>14 fields] --> B[encode<br/>fixed one-hot schema]
    B --> C[XGBoost<br/>multi:softprob, balanced weights]
    C --> D[Strategy + probabilities]
    C --> E[TreeSHAP<br/>reasons for / against]
    D --> F[Playbook<br/>90-day plan + KPI]
    E & F --> G[Streamlit app]
```

## Run it

```bash
pip install -r requirements.txt
make train   # simulate, cross-validate, evaluate; writes reports/ and models/strategy.ubj
make app     # streamlit run app/streamlit_app.py
make test    # 14 tests, including the Streamlit app itself
```

## Project layout

```
src/aistrategy/
  simulate.py   documented rubric + data generator
  model.py      encoding, XGBoost wrapper, SHAP explanations, save/load
  playbook.py   90-day plan per strategy
  train.py      baselines, CV, test metrics, figures
app/streamlit_app.py
tests/          generator, model and app tests
```

## Limitations

- Simulated data, as described above. The rubric weights are reasonable defaults, not validated research.
- Five strategies are a simplification; real labs often mix them (for example buy now, build later).
- The playbook is generic guidance and does not replace a regulatory or validation review.
