import numpy as np
import pandas as pd

from aistrategy.simulate import FEATURES, STRATEGIES, expert_rubric, make_dataset, readiness_scores


def test_dataset_shape_and_ranges():
    df = make_dataset(800, seed=1)
    assert len(df) == 800 and set(FEATURES) <= set(df.columns)
    assert df["strategy"].between(0, len(STRATEGIES) - 1).all()
    assert df["digitized_pct"].between(0, 100).all() and df["data_quality"].between(0, 100).all()
    assert df["lis_maturity"].between(0, 4).all()


def test_dataset_is_reproducible():
    a, b = make_dataset(300, seed=3), make_dataset(300, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_every_strategy_appears():
    assert set(make_dataset(3000, seed=2)["strategy"]) == set(range(len(STRATEGIES)))


def _lab(**kw):
    base = dict(lab_type="hospital", annual_tests_k=500.0, staff=40, lis_maturity=3, digitized_pct=90,
                data_quality=85, it_budget_pct=5.0, leadership_support=5, ai_literacy=5, has_data_team=1,
                has_api=1, risk_tolerance=4, pain_point="qc_errors", accreditation="national")
    base.update(kw)
    return pd.DataFrame([base])


def test_rubric_extremes():
    strong = _lab()
    assert STRATEGIES[expert_rubric(readiness_scores(strong), strong)[0]] == "Build in-house"
    paper = _lab(lis_maturity=0, digitized_pct=10, data_quality=20)
    assert STRATEGIES[expert_rubric(readiness_scores(paper), paper)[0]] == "Foundations first"


def test_noise_free_labels_follow_rubric():
    df = make_dataset(500, seed=4, perception_noise=0.0, label_noise=0.0)
    expected = expert_rubric(readiness_scores(df), df)
    assert np.array_equal(df["strategy"].to_numpy(), expected)
