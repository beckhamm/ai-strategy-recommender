import numpy as np
import pandas as pd
import pytest

from aistrategy.model import StrategyModel, encode
from aistrategy.playbook import PLAYBOOK
from aistrategy.simulate import FEATURES, STRATEGIES, make_dataset


@pytest.fixture(scope="module")
def fitted():
    df = make_dataset(1500, seed=11)
    m = StrategyModel.fit(df[FEATURES], df["strategy"].to_numpy(), params={"n_estimators": 60})
    return m, df


def test_encode_fixed_columns():
    df = make_dataset(5, seed=0)[FEATURES]
    assert list(encode(df).columns) == list(encode(df.head(1)).columns)
    bad = df.head(1).assign(lab_type="spaceship")
    with pytest.raises(ValueError):
        encode(bad)


def test_learns_better_than_chance(fitted):
    m, _ = fitted
    test = make_dataset(800, seed=99)
    acc = (m.predict(test[FEATURES]) == test["strategy"].to_numpy()).mean()
    assert acc > 0.6


def test_probabilities_sum_to_one(fitted):
    m, df = fitted
    p = m.predict_proba(df[FEATURES].head(20))
    assert p.shape == (20, len(STRATEGIES)) and np.allclose(p.sum(1), 1)


def test_shap_contributions_add_up(fitted):
    m, df = fitted
    x = df[FEATURES].head(10)
    contrib, fields = m.contributions(x)
    margins = m.booster.get_booster().predict(__import__("xgboost").DMatrix(encode(x)[m.columns]), output_margin=True)
    assert np.allclose(contrib.sum(-1), margins, atol=1e-3)
    assert set(fields) == set(FEATURES)


def test_explain_and_roundtrip(fitted, tmp_path):
    m, df = fitted
    row = df[FEATURES].head(1)
    reasons = m.explain(row, top=3)
    assert len(reasons) == 3 and all(r["field"] in FEATURES for r in reasons)
    path = tmp_path / "m.ubj"
    m.save(str(path))
    m2 = StrategyModel.load(str(path))
    assert np.allclose(m.predict_proba(row), m2.predict_proba(row))


def test_playbook_covers_every_strategy():
    assert set(PLAYBOOK) == set(STRATEGIES)
    assert all(len(p["first_90_days"]) >= 3 for p in PLAYBOOK.values())


def test_single_row_dataframe():
    row = pd.DataFrame([make_dataset(1, seed=5).iloc[0][FEATURES].to_dict()])
    assert encode(row).shape[0] == 1
