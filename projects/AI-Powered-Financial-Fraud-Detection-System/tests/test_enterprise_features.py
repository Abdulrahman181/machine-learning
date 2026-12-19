import numpy as np
import pandas as pd
import pytest

from fraud_detection import (
    FEATURE_COLUMNS,
    chronological_split,
    ensemble_probability,
    evaluate_probabilities,
    fit_feature_state,
    frame_fingerprint,
    select_cost_sensitive_threshold,
    transform_temporal_features,
)
from monitoring import data_quality_report, drift_report, population_stability_index


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "step": [1, 2, 3, 4, 5, 6, 7, 8],
            "type": ["TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER", "CASH_OUT"],
            "amount": [10.0, 20.0, 30.0, 1000.0, 50.0, 60.0, 2000.0, 70.0],
            "nameOrig": ["C1", "C1", "C1", "C1", "C2", "C2", "C2", "C2"],
            "nameDest": ["D1", "D1", "D2", "D3", "D1", "D2", "D3", "D4"],
            "isFraud": [0, 0, 0, 1, 0, 0, 1, 0],
        }
    )


def test_temporal_features_are_prior_only_and_have_fixed_contract():
    frame = make_frame()
    train, _, _ = chronological_split(frame, 0.5, 0.25)
    state = fit_feature_state(train)
    features = transform_temporal_features(train, state, include_training_history=True)
    assert list(features.columns) == FEATURE_COLUMNS
    assert features.loc[train.index[0], "user_tx_count"] == 0
    assert features.loc[train.index[1], "user_tx_count"] == 1
    assert features.loc[train.index[1], "last_amount"] == 10.0
    assert np.isfinite(features.to_numpy()).all()


def test_temporal_batch_updates_history_without_future_peeking():
    history = make_frame().iloc[:4].copy()
    frame = make_frame().iloc[4:6].copy()
    state = fit_feature_state(history)
    first = transform_temporal_features(frame.iloc[:1], state)
    full = transform_temporal_features(frame, state)
    first_index, second_index = frame.index.tolist()
    assert first.loc[first_index, "user_tx_count"] == full.loc[first_index, "user_tx_count"]
    assert full.loc[second_index, "user_tx_count"] == full.loc[first_index, "user_tx_count"] + 1


def test_cost_threshold_validates_policy_and_returns_probability():
    threshold = select_cost_sensitive_threshold(
        pd.Series([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]), false_negative_cost=10, false_positive_cost=1
    )
    assert 0 <= threshold <= 1
    with pytest.raises(ValueError, match="positive"):
        select_cost_sensitive_threshold(pd.Series([0, 1]), np.array([0.2, 0.8]), false_negative_cost=0)


def test_drift_report_flags_distribution_shift():
    baseline = pd.DataFrame({"amount": np.arange(100, dtype=float)})
    current = pd.DataFrame({"amount": np.arange(100, 200, dtype=float)})
    assert population_stability_index(baseline["amount"], current["amount"]) > 0
    report = drift_report(baseline, current, features=["amount"])
    assert report["features"][0]["status"] in {"warning", "critical"}
    assert report["status"] in {"warning", "critical"}


def test_drift_report_handles_missing_feature():
    report = drift_report(pd.DataFrame({"amount": [1]}), pd.DataFrame({"other": [1]}), features=["amount"])
    assert report["features"][0]["status"] == "missing"


class FakeModel:
    def predict_proba(self, features):
        return np.column_stack([np.full(len(features), 0.8), np.full(len(features), 0.2)])


def test_ensemble_contract_and_metrics_are_deterministic():
    features = pd.DataFrame(np.zeros((2, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    probabilities = ensemble_probability({"xgb": FakeModel(), "lgb": FakeModel(), "cat": FakeModel()}, features)
    assert np.allclose(probabilities, [0.2, 0.2])
    metrics = evaluate_probabilities(pd.Series([0, 1]), np.array([0.2, 0.8]), 0.5)
    assert metrics["true_positives"] == 1
    assert metrics["true_negatives"] == 1
    assert frame_fingerprint(make_frame()) == frame_fingerprint(make_frame())


def test_data_quality_report_is_explicit():
    report = data_quality_report(pd.DataFrame({"amount": [1.0, np.nan]}), {"amount", "step"})
    assert report["status"] == "fail"
    assert "step" in report["missing_columns"]
    assert report["missing_values"]["amount"] == 1
