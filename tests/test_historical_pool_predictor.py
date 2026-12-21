"""Historical rules, not a fixed central-score K, determine the production pool."""

import os
import json
from types import SimpleNamespace

import numpy as np
import pytest

import src.core.historical_pool_predictor as module


pytestmark = pytest.mark.unit


class FakePolicy:
    def __init__(self):
        self.fingerprint = "history-v1"
        self.train_until = 2
        self.indices = np.array([0, 2, 4], dtype=np.int32)
        self.ensure_calls = []
        self.filter_calls = 0

    def ensure(self, train_until=None, force=False):
        self.ensure_calls.append((train_until, force))
        return {
            "fingerprint": self.fingerprint,
            "train_until": self.train_until if train_until is None else train_until,
            "rules": [],
            "context": {},
        }

    def filter_pool(self, combos, policy, batch_size=100000):
        self.filter_calls += 1
        return self.indices, {"raw_removed": len(combos) - len(self.indices), "marginal_removed": []}


class FakeScorer:
    def __init__(self):
        self.training = None
        self.batch_sizes = []
        self._feature_scale = None
        self.cov_inv = np.eye(2)

    def fit(self, training):
        self.training = training.copy()

    def score(self, combinations):
        self.batch_sizes.append(len(combinations))
        return combinations.sum(axis=1).astype(np.float32)


@pytest.fixture
def setup_predictor(monkeypatch, tmp_path):
    policy = FakePolicy()
    all_combos = np.array([tuple(range(start, start + 6)) for start in range(1, 37, 6)], dtype=np.int8)
    db = SimpleNamespace(
        get_all_numbers=lambda: [
            (3, "13,14,15,16,17,18", "2026-01-17"),
            (1, "1,2,3,4,5,6", "2026-01-03"),
            (2, "7,8,9,10,11,12", "2026-01-10"),
        ]
    )
    monkeypatch.setattr(module, "HistoricalFilterPolicy", lambda *args, **kwargs: policy)
    monkeypatch.setattr(module.ExtremenessScorer, "all_combinations", staticmethod(lambda: all_combos))
    weights = tmp_path / "weights.json"
    weights.write_text('{"version":1}', encoding="utf-8")
    config = tmp_path / "historical.yaml"
    config.write_text("enabled: true\n", encoding="utf-8")
    scorers = []

    def create(**kwargs):
        predictor = module.HistoricalPoolPredictor(
            db,
            target_K=kwargs.pop("target_K", 1),
            weights_path=str(weights),
            cache_dir=str(tmp_path / "pools"),
            policy_config_path=str(config),
            policy_cache_dir=str(tmp_path / "policies"),
            **kwargs,
        )
        scorer = FakeScorer()
        scorers.append(scorer)
        monkeypatch.setattr(predictor, "_load_weight_params", lambda: {})
        monkeypatch.setattr(predictor, "_build_scorer", lambda params: (scorer, False))
        return predictor, scorer

    return SimpleNamespace(
        create=create, policy=policy, all_combos=all_combos, weights=weights, root=tmp_path, scorers=scorers
    )


def test_all_rule_survivors_are_retained_despite_fixed_k(setup_predictor):
    fixture = setup_predictor
    predictor, scorer = fixture.create(target_K=1)
    assert predictor.build_pool() == 3
    np.testing.assert_array_equal(predictor._pool_combos, fixture.all_combos[[0, 2, 4]])
    np.testing.assert_array_equal(predictor._pool_quality, -fixture.all_combos[[0, 2, 4]].sum(axis=1))
    assert predictor.target_K == 3
    assert predictor._pool_filter_diagnostics["score_exclusions"] == 0
    # Chronological fit excludes the available future draw.
    np.testing.assert_array_equal(scorer.training, fixture.all_combos[:2])


def test_policy_is_rechecked_before_memory_and_disk_cache_hits(setup_predictor):
    fixture = setup_predictor
    predictor, _ = fixture.create()
    predictor.build_pool()
    predictor.build_pool()
    assert len(fixture.policy.ensure_calls) == 2
    assert fixture.policy.filter_calls == 1

    fixture.policy.fingerprint = "same-round-history-corrected"
    fixture.policy.indices = np.array([1, 3], dtype=np.int32)
    assert predictor.build_pool() == 2
    np.testing.assert_array_equal(predictor._pool_combos, fixture.all_combos[[1, 3]])
    assert fixture.policy.filter_calls == 2

    fresh, scorer = fixture.create()
    assert fresh.build_pool() == 2
    np.testing.assert_array_equal(fresh._pool_combos, fixture.all_combos[[1, 3]])
    assert scorer.training is None
    assert fixture.policy.filter_calls == 2
    assert len(fixture.policy.ensure_calls) == 4
    assert len(list((fixture.root / "pools").glob("historical_pool_*.npz"))) == 2


def test_cache_fingerprint_uses_weight_contents_even_when_mtime_is_unchanged(setup_predictor):
    fixture = setup_predictor
    predictor, _ = fixture.create()
    predictor.build_pool()
    previous_stat = fixture.weights.stat()
    fixture.weights.write_text('{"version":2}', encoding="utf-8")
    os.utime(fixture.weights, ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns))
    predictor.build_pool()
    assert fixture.policy.filter_calls == 2
    assert len(list((fixture.root / "pools").glob("historical_pool_*.npz"))) == 2


def test_empty_policy_pool_fails_explicitly_without_reintroducing_rejected_tickets(setup_predictor):
    fixture = setup_predictor
    fixture.policy.indices = np.array([], dtype=np.int32)
    predictor, scorer = fixture.create()
    with pytest.raises(RuntimeError, match="excluded every combination"):
        predictor.build_pool()
    assert scorer.training is None
    assert predictor._pool_combos is None


def test_weighted_soft_scorer_preserves_feature_scale_transform(setup_predictor, monkeypatch):
    predictor, scorer = setup_predictor.create()
    scorer._feature_scale = np.array([2.0, 3.0])
    monkeypatch.setattr(predictor, "_build_scorer", lambda params: (scorer, True))
    predictor.build_pool()
    np.testing.assert_array_equal(scorer.cov_inv, np.diag([4.0, 9.0]))


def test_prediction_rechecks_new_policy_and_preserves_exclusions_and_batch_metadata(setup_predictor):
    fixture = setup_predictor
    fixture.policy.indices = np.arange(len(fixture.all_combos), dtype=np.int32)
    predictor, _ = fixture.create()
    previous = [tuple(int(n) for n in fixture.all_combos[0])]
    predictions = predictor.predict(prior_tickets=previous)
    assert len(predictions) == 5
    assert previous[0] not in [tuple(prediction["numbers"]) for prediction in predictions]
    assert all(prediction["source"].startswith("HistoricalFilter-Diversity") for prediction in predictions)
    assert predictions[0]["pool_filtering"]["retained_combinations"] == 6
    assert predictions[0]["portfolio_probability"]["ticket_count"] == 5
    characteristics = predictions[0]["characteristics"]
    assert characteristics["historical_filter_policy"] == {
        "fingerprint": fixture.policy.fingerprint,
        "train_until": 2,
        "retained_combinations": 6,
    }
    assert characteristics["portfolio_probability"]["ticket_count"] == 5
    assert characteristics["prediction_seed"] == 42
    assert "pool_filtering" not in characteristics

    fixture.policy.fingerprint = "new-draw"
    fixture.policy.train_until = 3
    fixture.policy.indices = np.array([1, 3, 5], dtype=np.int32)
    updated = predictor.predict(num_sets=2)
    assert predictor._train_until == 3
    assert updated[0]["pool_filtering"]["retained_combinations"] == 3
    assert {tuple(prediction["numbers"]) for prediction in updated}.issubset(
        {tuple(row) for row in fixture.all_combos[[1, 3, 5]]}
    )


def test_predict_preserves_explicit_backtest_training_cutoff(setup_predictor):
    fixture = setup_predictor
    predictor, scorer = fixture.create()
    predictor.build_pool(train_until=1)
    fixture.policy.train_until = 3
    predictor.predict(num_sets=1)
    assert predictor._train_until == 1
    assert fixture.policy.ensure_calls[-1][0] == 1
    np.testing.assert_array_equal(scorer.training, fixture.all_combos[:1])


def test_soft_scoring_is_bounded_to_100000_row_batches(setup_predictor, monkeypatch):
    fixture = setup_predictor
    large_pool = np.tile(np.arange(1, 7, dtype=np.int8), (100003, 1))
    monkeypatch.setattr(module.ExtremenessScorer, "all_combinations", staticmethod(lambda: large_pool))
    fixture.policy.indices = np.arange(len(large_pool), dtype=np.int32)
    predictor, scorer = fixture.create()
    assert predictor.build_pool() == 100003
    assert scorer.batch_sizes == [100000, 3]


def test_pool_cache_write_is_atomic_and_leaves_no_temporary_files(setup_predictor):
    fixture = setup_predictor
    predictor, _ = fixture.create()
    predictor.build_pool()
    cache_files = list((fixture.root / "pools").iterdir())
    assert len(cache_files) == 1
    assert cache_files[0].suffix == ".npz"


def test_current_pool_status_is_republished_on_memory_and_disk_cache_hits(setup_predictor):
    fixture = setup_predictor
    predictor, _ = fixture.create()
    predictor.build_pool()
    status_path = fixture.root / "policies" / "latest_pool.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["retained_combinations"] == 3
    assert status["policy_fingerprint"] == fixture.policy.fingerprint
    status_path.unlink()
    predictor.build_pool()
    assert status_path.is_file()
    status_path.unlink()
    fresh, _ = fixture.create()
    fresh.build_pool()
    assert status_path.is_file()
    assert fixture.policy.filter_calls == 1


def test_explicit_historical_build_does_not_overwrite_current_pool_status(setup_predictor):
    fixture = setup_predictor
    predictor, _ = fixture.create()
    predictor.build_pool()
    status_path = fixture.root / "policies" / "latest_pool.json"
    previous_status = status_path.read_bytes()
    predictor.build_pool(train_until=1)
    assert status_path.read_bytes() == previous_status
