"""Exercise the real literal filter and shared ranker through policy/predictor APIs."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.core import automatic_thresholds as automatic
from src.core.historical_filter_policy import DEFAULTS, HistoricalFilterPolicy
from src.core.historical_pool_predictor import HistoricalPoolPredictor
from src.core.extremeness_scorer import ExtremenessScorer
from src.ml.causal_number_model import fit_number_models


pytestmark = pytest.mark.unit
SEED = 20260905


class MemoryHistory:
    def __init__(self, count=160):
        self.rows = [
            (i + 1, ",".join(map(str, numbers)), "2020-01-01")
            for i, numbers in enumerate(automatic.sample_candidates(48, 1, count))
        ]

    def get_all_numbers(self):
        return deepcopy(self.rows)


@pytest.fixture
def calibrated(monkeypatch, tmp_path):
    db = MemoryHistory()
    universe = automatic.sample_candidates(81, 161, 1800)
    config = {
        **DEFAULTS,
        "strategy": "occurrence_exclusion",
        "candidate-selection": "calibrated",
        "calibrated-selection-mode": "blend",
        "automatic-thresholds": False,
        "occurrence-cutoff-percent": 0.0,
        "occurrence-family-overrides": {},
        "auto-candidate-count": len(universe),
        "auto-tickets": 5,
        "auto-seed": SEED,
    }
    config_path = tmp_path / "policy.yaml"
    weights = tmp_path / "weights.json"
    weights.write_text("{}", encoding="utf-8")
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    sample_calls = []

    def sample(seed, round_num, count):
        sample_calls.append((seed, round_num, count))
        assert count <= len(universe)
        return universe[:count].copy()

    monkeypatch.setattr(automatic, "sample_candidates", sample)
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", staticmethod(lambda: universe.copy()))

    def create():
        predictor = HistoricalPoolPredictor(
            db,
            target_K=1,
            weights_path=str(weights),
            cache_dir=str(tmp_path / "pools"),
            policy_config_path=str(config_path),
            policy_cache_dir=str(tmp_path / "policies"),
        )

        def forbidden_legacy(*args, **kwargs):
            raise AssertionError("Calibrated selection must not call the legacy quality model")

        monkeypatch.setattr(predictor, "_legacy_pool_quality", forbidden_legacy)
        return predictor

    def save_config(**changes):
        config.update(changes)
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    return SimpleNamespace(
        db=db,
        universe=universe,
        config=config,
        config_path=config_path,
        create=create,
        save_config=save_config,
        sample_calls=sample_calls,
    )


def numbers(predictions):
    return np.asarray([row["numbers"] for row in predictions], dtype=np.uint8)


@pytest.mark.parametrize("mode", automatic.MODES)
def test_real_shared_sample_filter_rank_equals_prediction(calibrated, mode):
    calibrated.save_config(**{"calibrated-selection-mode": mode})
    predictor = calibrated.create()
    predictor.build_pool(train_until=150)
    policy = predictor._historical_policy
    keep, _ = HistoricalFilterPolicy.filter_pool(calibrated.universe, policy)
    causal_history = [row for row in calibrated.db.rows if row[0] <= 150]
    models = fit_number_models(causal_history, train_until=150, seed=SEED)
    expected, _ = automatic.rank_candidates(
        calibrated.universe[keep], causal_history, mode, SEED, num_sets=5, models=models
    )
    actual = predictor.predict(num_sets=5, seed=SEED)
    assert np.array_equal(numbers(actual), expected)
    assert {tuple(row) for row in numbers(actual)}.issubset({tuple(row) for row in predictor._pool_combos})
    assert np.all(predictor._pool_quality == 0)
    assert actual[0]["characteristics"]["calibrated_selection"]["train_until"] == 150
    assert actual[0]["pool_filtering"]["score_exclusions"] == 0
    assert calibrated.sample_calls[-1] == (SEED, 151, len(calibrated.universe))


def test_target_and_future_payloads_cannot_change_explicit_historical_prediction(calibrated):
    predictor = calibrated.create()
    predictor.build_pool(train_until=150)
    baseline = predictor.predict(num_sets=5, seed=SEED)
    policy_identity = predictor._historical_policy["fingerprint"]
    calibrated.db.rows = [
        row if row[0] <= 150 else (row[0], "malformed future label", "bad date") for row in calibrated.db.rows
    ]
    after = predictor.predict(num_sets=5, seed=SEED)
    assert np.array_equal(numbers(baseline), numbers(after))
    assert predictor._historical_policy["fingerprint"] == policy_identity
    assert after[0]["characteristics"]["calibrated_selection"]["models"]["history_count"] == 150


def test_prior_tickets_are_excluded_from_shared_ranking_without_duplicates(calibrated):
    predictor = calibrated.create()
    predictor.build_pool(train_until=150)
    initial = predictor.predict(num_sets=5, seed=SEED)
    previous = [row["numbers"] for row in initial[:2]]
    actual = predictor.predict(num_sets=5, seed=SEED, prior_tickets=previous)
    blocked = {tuple(row) for row in previous}
    survivors = np.asarray([row for row in predictor._pool_combos if tuple(row) not in blocked])
    history = [row for row in calibrated.db.rows if row[0] <= 150]
    expected, _ = automatic.rank_candidates(survivors, history, "blend", SEED, num_sets=5)
    assert np.array_equal(numbers(actual), expected)
    assert len({tuple(row) for row in numbers(actual)}) == 5
    assert not blocked.intersection(map(tuple, numbers(actual)))


def test_external_model_inputs_do_not_override_causal_calibrated_mode(calibrated, monkeypatch):
    predictor = calibrated.create()
    predictor.build_pool(train_until=150)
    expected = predictor.predict(num_sets=5, seed=SEED)

    def reject_legacy_signal(*args, **kwargs):
        raise AssertionError("External legacy ML signal was used")

    monkeypatch.setattr(predictor, "_ml_number_signal", reject_legacy_signal)
    actual = predictor.predict(
        num_sets=5, seed=SEED, ml_predictions={"future": object()}, ml_signal=np.full(45, np.nan), ml_beta=999
    )
    assert np.array_equal(numbers(actual), numbers(expected))
    assert all(row["source"] == "HistoricalFilter-Calibrated-blend" for row in actual)


def test_insufficient_surviving_sample_fails_without_relaxing_filters(calibrated):
    predictor = calibrated.create()
    predictor.build_pool(train_until=150)
    previous = predictor._pool_combos.astype(int).tolist()
    with pytest.raises(ValueError, match="Insufficient surviving reservoir"):
        predictor.predict(num_sets=5, seed=SEED, prior_tickets=previous)
    assert len(predictor._pool_combos) == len(previous)


def test_production_five_ticket_diversity_and_refill(calibrated, monkeypatch):
    calibrated.save_config(**{"five-ticket-diversity": True})
    predictor = calibrated.create()
    predictor.build_pool()
    prior = [tuple(int(n) for n in predictor._pool_combos[0])]
    monkeypatch.setattr(automatic, "sample_candidates", lambda *args: predictor._pool_combos[:1])
    batch = predictor.predict(num_sets=5, seed=SEED, prior_tickets=prior)
    tickets = {tuple(row["numbers"]) for row in batch}
    assert len(tickets) == 5 and not tickets.intersection(prior)
    assert tickets.issubset(set(map(tuple, predictor._pool_combos)))
    details = batch[0]["characteristics"]["calibrated_selection"]
    assert details["five_ticket_diversity"] and details["refilled_from_pool"] >= 5
    assert batch[0]["portfolio_probability"]["scope"] == "current_batch"


def test_stored_calibrated_record_is_compact_but_keeps_provenance(calibrated, tmp_path):
    """저장 기록은 줄이되 출처와 모델 상태는 남기고, 메모리 안의 예측은 그대로 둔다."""
    import json

    from src.core.prediction_tracker import PredictionTracker

    calibrated.save_config(**{"five-ticket-diversity": True})
    predictor = calibrated.create()
    predictor.build_pool(train_until=150)
    batch = predictor.predict(num_sets=5, seed=SEED)
    untouched = deepcopy(batch)
    tracker = PredictionTracker(tmp_path / "store" / "predictions.db")
    assert tracker.save_predictions(151, batch, require_new=True)
    assert batch == untouched

    stored = tracker.get_predictions(151)
    backup = json.loads(next((tmp_path / "store").glob("*/week_151.json")).read_text(encoding="utf-8"))
    assert [row["characteristics"] for row in stored] == [row["characteristics"] for row in backup["predictions"]]
    for original, row in zip(batch, stored):
        raw = json.dumps(original["characteristics"], ensure_ascii=False, separators=(",", ":"))
        kept = json.dumps(row["characteristics"], ensure_ascii=False, separators=(",", ":"))
        assert len(kept) * 2 < len(raw)
        full, slim = original["characteristics"]["calibrated_selection"], row["characteristics"]["calibrated_selection"]
        for key in ("train_until", "prediction_round", "seed", "selection_mode", "candidate_count", "reservoir_count"):
            assert slim[key] == full[key]
        for key in ("train_until", "history_count", "history_sha256"):
            assert slim["models"][key] == full["models"][key]
        assert slim["models"]["diagnostics"]["ml"]["status"] == full["models"]["diagnostics"]["ml"]["status"]
        assert slim["models"]["diagnostics"]["bayesian"]["status"] == full["models"]["diagnostics"]["bayesian"]["status"]
        assert set(slim["models"]["diagnostics"]) <= {"algorithm_version", "bayesian", "ml"}
        diagnostics = full["models"]["diagnostics"]
        assert slim["models"]["diagnostics"]["algorithm_version"] == diagnostics["algorithm_version"]
        if "sklearn_version" in diagnostics["ml"]:
            assert slim["models"]["diagnostics"]["ml"]["sklearn_version"] == diagnostics["ml"]["sklearn_version"]
        assert "coefficients" not in slim["models"]["diagnostics"]["ml"]
        assert not {"score_interpretation", "blend", "tie_priority", "portfolio_probability"} & set(slim)
        assert row["characteristics"]["historical_filter_policy"] == original["characteristics"]["historical_filter_policy"]
        assert row["characteristics"]["prediction_seed"] == original["characteristics"]["prediction_seed"]
        portfolio = original["characteristics"]["portfolio_probability"]
        assert row["characteristics"]["portfolio_probability"]["probability"] == portfolio["probability"]
        assert row["characteristics"]["portfolio_probability"]["four_plus"]["probability"] == (
            portfolio["four_plus"]["probability"]
        )


def test_automatic_policy_applies_cutoff_overrides_and_mode_then_uses_cache(calibrated, monkeypatch):
    calls = []

    def optimize(rows, config):
        calls.append([r[0] for r in rows])
        assert config["automatic-thresholds"] is True
        return {
            "cutoff_percent": 0.1,
            "family_overrides": {"extended:odd_count": 2.0},
            "selection_mode": "bayesian",
            "selected_style": "per_family",
            "all_family_thresholds": {"extended:odd_count": 2.0},
        }

    monkeypatch.setattr(automatic, "optimize_thresholds", optimize)
    calibrated.save_config(**{"automatic-thresholds": True})
    predictor = calibrated.create()
    predictor.build_pool(train_until=150)
    first = predictor._historical_policy
    assert first["search"]["cutoff_percent"] == 0.1
    assert first["search"]["family_overrides"] == {"extended:odd_count": 2.0}
    assert first["candidate_selection"]["mode"] == "bayesian"
    assert first["effective_configuration"]["occurrence-cutoff-percent"] == 0.1
    assert first["effective_configuration"]["occurrence-family-overrides"] == {"extended:odd_count": 2.0}
    assert all(
        rule["cutoff_percent"] == (2.0 if rule["family"] == "extended:odd_count" else 0.1) for rule in first["rules"]
    )
    predictor.predict(num_sets=5, seed=SEED)
    assert len(calls) == 1
    fresh = calibrated.create()
    fresh.build_pool(train_until=150)
    assert len(calls) == 1
    assert fresh._historical_policy["fingerprint"] == first["fingerprint"]
    fresh.build_pool(train_until=151)
    assert calls == [list(range(1, 151)), list(range(1, 152))]
    assert fresh._historical_policy["fingerprint"] != first["fingerprint"]


def test_automatic_learning_failure_is_not_replaced_by_off_policy(calibrated, monkeypatch):
    def optimize(*args, **kwargs):
        raise ValueError("No tested policy supplies every fixed ticket budget")

    monkeypatch.setattr(automatic, "optimize_thresholds", optimize)
    calibrated.save_config(**{"automatic-thresholds": True})
    predictor = calibrated.create()
    with pytest.raises(ValueError, match="No tested policy supplies"):
        predictor.build_pool(train_until=150)
    assert predictor._pool_combos is None
