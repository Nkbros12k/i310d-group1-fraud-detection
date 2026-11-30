from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fraud_model as fm

ROWS = 400
FRAUD_RATE = 0.1


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    fraud = (rng.random(ROWS) < FRAUD_RATE).astype(int)
    return pd.DataFrame({
        "transaction_id": range(ROWS),
        "customer_id": rng.integers(0, 50, ROWS),
        "card_id": rng.integers(0, 80, ROWS),
        "merchant_id": rng.integers(0, 30, ROWS),
        "fraud_type": np.where(fraud == 1, "card_theft", "none"),
        "fraud_amount_lost": np.where(fraud == 1, rng.uniform(10, 500, ROWS), 0.0),
        fm.TIME_COL: pd.date_range("2026-01-01", periods=ROWS, freq="h"),
        "transaction_amount": rng.uniform(5, 300, ROWS) + fraud * 200,
        "customer_age": rng.integers(18, 80, ROWS),
        "customer_gender": rng.choice(["F", "M"], ROWS),
        "browser": rng.choice(["Chrome", "Safari", "None"], ROWS),
        fm.TARGET: fraud,
    })


def test_time_split_keeps_order_and_covers_every_row(synthetic):
    train, val, test = fm.time_split(synthetic)
    assert len(train) + len(val) + len(test) == ROWS
    assert train[fm.TIME_COL].max() < val[fm.TIME_COL].min()
    assert val[fm.TIME_COL].max() < test[fm.TIME_COL].min()


def test_features_drop_leaky_columns_and_target(synthetic):
    cols = fm.features(synthetic).columns
    assert not set(fm.LEAKY + [fm.TARGET]) & set(cols)


def test_recall_target_threshold_reaches_target():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    score = np.linspace(0.1, 0.9, len(y))
    threshold = fm.recall_target_threshold(y, score, target=0.5)
    assert ((score >= threshold) & (y == 1)).sum() / y.sum() >= 0.5


def test_baseline_at_default_threshold_flags_nothing(synthetic):
    train, _, test = fm.time_split(synthetic)
    pipe = fm.fit(fm.build_models()[fm.BASELINE], train)
    m = fm.evaluate(test[fm.TARGET].to_numpy(), fm.scores(pipe, test), fm.DEFAULT_THRESHOLD)
    assert m["tp"] + m["fp"] == 0


def test_xgboost_beats_baseline_pr_auc(synthetic):
    train, _, test = fm.time_split(synthetic)
    y = test[fm.TARGET].to_numpy()
    xgb = fm.evaluate(y, fm.scores(fm.fit(fm.build_models()["xgboost"], train), test), fm.DEFAULT_THRESHOLD)
    assert xgb["pr_auc"] > y.mean()


def test_cost_view_splits_fraud_money(synthetic):
    pred = synthetic[fm.TARGET].to_numpy()
    view = fm.cost_view(synthetic, pred)
    assert view["money missed"] == 0
    assert view["false alarms"] == 0
    assert view["money caught"] == pytest.approx(synthetic["fraud_amount_lost"].sum())


@pytest.mark.skipif(not Path(fm.CSV).exists(), reason="dataset CSV not present")
def test_full_data_xgboost_beats_baseline():
    _, _, _, results = fm.run(fm.load_data())
    assert results["xgboost"]["pr_auc"] > results[fm.BASELINE]["pr_auc"]
