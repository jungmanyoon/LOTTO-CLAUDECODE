"""Independent chronological-feature oracles and failure/leakage regression."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

from src.ml import causal_number_model as causal


def make_history(count, seed=913):
    rng = np.random.RandomState(seed)
    return [(index + 1, sorted(rng.choice(np.arange(1, 46), 6, replace=False).tolist())) for index in range(count)]


def membership_of(rows):
    membership = np.zeros((len(rows), 45), dtype=np.uint8)
    for index, (_, numbers) in enumerate(rows):
        for number in numbers:
            membership[index, number - 1] = 1
    return membership


def scalar_features(prior, number):
    flags = [int(number in numbers) for _, numbers in prior]
    recent = [sum(flags[-window:]) / min(len(flags), window) if flags else 0 for window in (5, 20, 60)]
    total = sum(flags) / len(flags) if flags else 0
    last_seen = max((index for index, flag in enumerate(flags) if flag), default=-1)
    age = min(len(flags) - last_seen, 60) / 60
    streak = 0
    for flag in reversed(flags):
        if not flag:
            break
        streak += 1
    return recent + [total, age, flags[-1] if flags else 0, min(streak, 10) / 10, int(last_seen == -1)]


@pytest.mark.parametrize("count", [0, 1, 60, 61, 90])
def test_probability_ranges_serialization_and_declared_fallback(count):
    result = causal.fit_number_models(make_history(count), train_until=max(1, count))
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for key in ("bayesian_probabilities", "ml_probabilities"):
        probabilities = np.asarray(result[key])
        assert probabilities.shape == (45,)
        assert np.all((probabilities > 0) & (probabilities < 1))
        assert probabilities.sum() == pytest.approx(6, abs=1e-12)
    assert result["diagnostics"]["ml"]["status"] == ("fitted" if count > 60 else "uniform_insufficient_history")
    if count <= 60:
        assert result["ml_probabilities"] == [6 / 45] * 45
    if not count:
        assert result["diagnostics"]["bayesian"]["status"] == "uniform_prior_no_history"
        assert result["bayesian_probabilities"] == [6 / 45] * 45


def test_bayesian_matches_independent_beta_posterior_and_uses_entire_history():
    rows = [(index + 1, [1, 2, 3, 4, 5, 6]) for index in range(700)]
    result = causal.fit_number_models(rows, train_until=700)
    expected = [(700 + 8) / 760] * 6 + [8 / 760] * 39
    np.testing.assert_array_equal(result["bayesian_probabilities"], expected)
    assert result["diagnostics"]["ml"]["training_draw_count"] == 600
    assert result["diagnostics"]["ml"]["train_first_round"] == 101
    assert result["diagnostics"]["bayesian"]["training_draw_count"] == 700


def test_future_rows_payloads_and_labels_cannot_change_any_output():
    rows = make_history(100)
    expected = causal.fit_number_models(rows, train_until=100)
    future = [(101, [1, 2, 3, 4, 5, 6]), (102, "45,44,43,42,41,40", "ignored date")]
    assert causal.fit_number_models(rows + future, train_until=100) == expected
    # Future number payloads are deliberately never read, even if unusable.
    assert causal.fit_number_models(rows + [(500, object())], train_until=100) == expected
    assert causal.fit_number_models(reversed(rows + future), train_until=100) == expected


def test_same_seed_and_cutoff_give_bitwise_identical_output():
    rows = make_history(140)
    first = causal.fit_number_models(rows, train_until=140, seed=72)
    second = causal.fit_number_models(rows, train_until=140, seed=72)
    assert first == second


def test_database_and_parsed_formats_produce_identical_hash_and_signals():
    rows = make_history(80)
    database = [(rid, ", ".join(str(value) for value in reversed(numbers)), "unused date") for rid, numbers in rows]
    expected = causal.fit_number_models(rows, train_until=80)
    assert causal.fit_number_models(database, train_until=80) == expected
    encoded = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    assert expected["history_sha256"] == hashlib.sha256(encoded).hexdigest()


def test_every_timeline_feature_matches_an_independent_strict_prior_oracle():
    rows = make_history(75)
    # Exercise ages capped at 60 and long streaks, not only random short runs.
    rows[:65] = [(index + 1, [1, 2, 3, 4, 5, 6]) for index in range(65)]
    values = causal._causal_feature_rows(membership_of(rows))
    assert values.shape == (76, 45, 8)
    for target in range(76):
        for number in range(1, 46):
            np.testing.assert_allclose(values[target, number - 1], scalar_features(rows[:target], number), atol=1e-15)


def test_altering_target_label_cannot_change_its_features_but_changes_next_features():
    rows = make_history(90)
    altered = rows.copy()
    altered[70] = (71, [1, 2, 3, 4, 5, 6])
    original = causal._causal_feature_rows(membership_of(rows))
    changed = causal._causal_feature_rows(membership_of(altered))
    np.testing.assert_array_equal(original[:71], changed[:71])
    assert np.any(original[71] != changed[71])


def test_fitted_rows_and_labels_are_aligned_and_recent_600_cap_is_explicit(monkeypatch):
    rows = make_history(700)
    captured = {}

    class RecordingLogistic:
        def __init__(self, **parameters):
            captured["parameters"] = parameters
            self.n_iter_ = np.array([1])
            self.coef_ = np.zeros((1, 8))
            self.intercept_ = np.zeros(1)

        def fit(self, x, y):
            captured["x"] = x.copy()
            captured["y"] = y.copy()
            return self

        def predict_proba(self, x):
            captured["next_x"] = x.copy()
            return np.tile([39 / 45, 6 / 45], (45, 1))

    monkeypatch.setattr(causal, "LogisticRegression", RecordingLogistic)
    result = causal.fit_number_models(rows, train_until=700)
    assert captured["x"].shape == (600 * 45, 8)
    for local_target in (0, 211, 599):
        target = local_target + 100
        for number in (1, 12, 45):
            sample = local_target * 45 + number - 1
            np.testing.assert_allclose(captured["x"][sample], scalar_features(rows[:target], number), atol=1e-15)
            assert captured["y"][sample] == (number in rows[target][1])
    for number in range(1, 46):
        np.testing.assert_allclose(captured["next_x"][number - 1], scalar_features(rows, number), atol=1e-15)
    diagnostic = result["diagnostics"]["ml"]
    assert diagnostic["train_first_round"] == 101
    assert diagnostic["train_last_round"] == 700
    assert diagnostic["feature_history_first_round"] == 1
    assert diagnostic["training_positive_count"] == 3600


def test_noncontiguous_actual_ids_are_sorted_and_gaps_disclosed():
    rows = [(10, [1, 2, 3, 4, 5, 6]), (4, [7, 8, 9, 10, 11, 12])]
    result = causal.fit_number_models(rows, train_until=10)
    assert result["diagnostics"]["history_first_round"] == 4
    assert result["diagnostics"]["history_last_round"] == 10
    assert result["diagnostics"]["missing_rounds_within_history"] == 5
    assert result["diagnostics"]["ml"]["feature_window_unit"] == "observed_draws"


@pytest.mark.parametrize("cutoff", [0, -1, True, 1.5, "100", np.bool_(True)])
def test_invalid_cutoff_rejected(cutoff):
    with pytest.raises(ValueError, match="train_until"):
        causal.fit_number_models([], train_until=cutoff)


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5, "100"])
def test_invalid_seed_rejected(seed):
    with pytest.raises(ValueError, match="seed"):
        causal.fit_number_models([], train_until=1, seed=seed)


@pytest.mark.parametrize(
    "row",
    [
        (0, [1, 2, 3, 4, 5, 6]),
        (True, [1, 2, 3, 4, 5, 6]),
        (1.5, [1, 2, 3, 4, 5, 6]),
        ("1", [1, 2, 3, 4, 5, 6]),
        (1,),
        (1, [1, 2, 3, 4, 5]),
        (1, [1, 2, 3, 4, 5, 5]),
        (1, [0, 2, 3, 4, 5, 6]),
        (1, [1, 2, 3, 4, 5, 46]),
        (1, [True, 2, 3, 4, 5, 6]),
        (1, [1.0, 2, 3, 4, 5, 6]),
        (1, "1,2,3,4,5,6.0"),
        (1, "1,2,3,4,5"),
        (1, None),
    ],
)
def test_invalid_history_rejected(row):
    with pytest.raises(ValueError):
        causal.fit_number_models([row], train_until=100)


@pytest.mark.parametrize("round_id", [1, 101])
def test_duplicate_ids_rejected_even_when_future(round_id):
    row = (round_id, [1, 2, 3, 4, 5, 6])
    with pytest.raises(ValueError, match="Duplicate round"):
        causal.fit_number_models([row, row], train_until=100)


@pytest.mark.parametrize("nonconvergence", [False, True])
def test_training_failure_or_nonconvergence_never_returns_hidden_success(monkeypatch, nonconvergence):
    def failing_fit(*args, **kwargs):
        if nonconvergence:
            warnings.warn("deliberate failed convergence", causal.ConvergenceWarning)
        raise ValueError("deliberate fit failure")

    monkeypatch.setattr(causal.LogisticRegression, "fit", failing_fit)
    with pytest.raises(RuntimeError, match="Causal logistic training failed"):
        causal.fit_number_models(make_history(61), train_until=61)


def test_normalization_preserves_order_sum_and_bounds_even_for_extreme_outputs():
    raw = np.concatenate(([0, 1], np.linspace(1e-10, 1 - 1e-10, 43)))
    normalized = causal._normalize_marginals(raw)
    assert normalized.sum() == pytest.approx(6, abs=1e-12)
    assert np.all((normalized > 0) & (normalized < 1))
    np.testing.assert_array_equal(np.argsort(raw), np.argsort(normalized))


@pytest.mark.parametrize("invalid", [np.zeros(44), np.full(45, np.nan), np.full(45, 1.01)])
def test_invalid_model_outputs_raise(invalid):
    with pytest.raises(RuntimeError, match="probabilities"):
        causal._normalize_marginals(invalid)


def test_lightweight_import_does_not_import_tensorflow_or_old_predictors():
    script = """
import importlib.abc
import sys
class RejectHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'tensorflow', 'keras', 'xgboost'} or fullname in {
            'src.ml.lstm_predictor', 'src.ml.ensemble_predictor'
        }:
            raise AssertionError('Unexpected heavy import: ' + fullname)
sys.meta_path.insert(0, RejectHeavy())
from src.ml.causal_number_model import fit_number_models
assert fit_number_models([], train_until=1)['history_count'] == 0
assert 'tensorflow' not in sys.modules
assert 'src.ml.lstm_predictor' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_lazy_package_preserves_all_six_public_exports_and_caches_access():
    script = """
import types
import src.ml as package
names = {'IMLPredictor', 'IHyperparameterOptimizable', 'IFilterAwarePredictor',
         'BaseMLPredictor', 'LSTMPredictor', 'EnsemblePredictor'}
assert set(package.__all__) == names
assert names.issubset(dir(package))
from src.ml.ml_interfaces import IMLPredictor
assert package.IMLPredictor is IMLPredictor
assert package.IMLPredictor is IMLPredictor
calls = []
sentinels = {name: object() for name in names}
def fake_import(module, parent):
    calls.append((module, parent))
    return types.SimpleNamespace(**sentinels)
package.import_module = fake_import
for name in sorted(names - {'IMLPredictor'}):
    assert getattr(package, name) is sentinels[name]
    before = len(calls)
    assert getattr(package, name) is sentinels[name]
    assert len(calls) == before
try:
    package.nonexistent_export
except AttributeError:
    pass
else:
    raise AssertionError('Unknown export should raise AttributeError')
"""
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
