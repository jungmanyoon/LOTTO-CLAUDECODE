"""Chronological screening, rule overlap and exact full-pool application."""

import json

import numpy as np
import pytest
import yaml

from src.core.historical_filter_policy import HistoricalFilterPolicy, _streak_observations

pytestmark = pytest.mark.unit


class History:
    def __init__(self, rows):
        self.rows = rows

    def get_all_numbers(self):
        return list(self.rows)


def make_engine(tmp_path, rows, **overrides):
    """Exercise the chronological loss-budget strategy independently of the production default."""
    config = {
        "strategy": "screened_rarity",
        "minimum-training-rounds": 10,
        "validation-rounds": 10,
        "reference-sample-size": 1000,
        "discovery-enabled": False,
        **overrides,
    }
    config_path = tmp_path / "policy.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return HistoricalFilterPolicy(History(rows), config_path=config_path, cache_dir=tmp_path / "cache")


def sample_rows(count=80):
    rng = np.random.default_rng(10)
    return [
        (i + 1, ",".join(map(str, sorted(rng.choice(np.arange(1, 46), 6, replace=False)))), "2020-01-01")
        for i in range(count)
    ]


def test_same_round_history_correction_and_configuration_invalidate_cache(tmp_path):
    rows = sample_rows()
    engine = make_engine(tmp_path, rows)
    first = engine.ensure()
    assert engine.ensure() == first
    rows[0] = (1, "1,2,3,4,5,6", rows[0][2])
    corrected = engine.ensure()
    assert corrected["train_until"] == first["train_until"]
    assert corrected["fingerprint"] != first["fingerprint"]
    config = yaml.safe_load(engine.config_path.read_text(encoding="utf-8"))
    config["combined-max-loss"] = 0.02
    engine.config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert engine.ensure()["fingerprint"] != corrected["fingerprint"]


def test_future_draws_cannot_change_earlier_policy(tmp_path):
    rows = sample_rows()
    engine = make_engine(tmp_path, rows)
    policy = engine.ensure(train_until=60)
    engine.db.rows.extend([(81, "1,2,3,4,5,6", "2020-01-01")])
    assert engine.ensure(train_until=60, force=True) == policy
    assert engine.ensure()["train_until"] == 81
    assert policy["threshold_training_until"] == 50


def test_observed_union_loss_budgets_hold_and_sparse_streaks_stay_inactive(tmp_path):
    engine = make_engine(tmp_path, sample_rows(), **{"per-filter-max-loss": 0.05, "combined-max-loss": 0.08})
    policy = engine.ensure()
    assert policy["combined"]["training_loss"] <= 0.08
    assert policy["combined"]["validation_loss"] <= 0.08
    for rule in policy["rules"]:
        assert rule["training_loss"] <= 0.05
        assert rule["validation_loss"] <= 0.05
        assert rule["feature"] not in ("number_streak", "max_streak_extension")
    assert any(c.get("reason") == "insufficient_conditional_evidence" for c in policy["candidates"])


def test_chunked_filter_masks_count_overlap_once_and_do_not_prune_to_k():
    combos = np.asarray(
        [
            [1, 3, 5, 7, 9, 11],  # low sum and all odd
            [2, 4, 6, 8, 10, 12],  # low sum only
            [25, 27, 29, 31, 33, 35],  # all odd only
            [20, 21, 22, 23, 24, 25],  # retained
        ]
    )
    policy = {
        "fingerprint": "test",
        "train_until": 80,
        "context": {},
        "rules": [
            {"feature": "sum", "side": "low", "threshold": 50},
            {"feature": "odd_count", "side": "high", "threshold": 6},
        ],
    }
    for batch_size in (1, 2, 10):
        indices, report = HistoricalFilterPolicy.filter_pool(combos, policy, batch_size=batch_size)
        assert indices.tolist() == [3]
        assert report["pattern_rejected"] == 3
        assert report["score_rejected"] == 0
        assert [r["raw_removed_count"] for r in report["rules"]] == [2, 2]
        assert [r["marginal_removed_count"] for r in report["rules"]] == [2, 1]


def test_supported_streak_rule_only_excludes_current_forbidden_numbers():
    combos = np.asarray([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    policy = {
        "fingerprint": "test",
        "train_until": 80,
        "context": {},
        "rules": [{"feature": "number_streak", "length": 3, "forbidden_numbers": [3]}],
    }
    indices, report = HistoricalFilterPolicy.filter_pool(combos, policy)
    assert indices.tolist() == [1]
    assert report["rules"][0]["raw_removed_count"] == 1


def test_no_history_raises_and_insufficient_history_does_not_invent_filters(tmp_path):
    engine = make_engine(tmp_path, [])
    with pytest.raises(ValueError):
        engine.ensure()
    engine.db.rows = sample_rows(5)
    policy = engine.ensure()
    assert policy["status"] == "insufficient_history"
    assert policy["rules"] == []
    assert json.loads((engine.cache_dir / "latest.json").read_text(encoding="utf-8")) == policy


def test_streak_opportunities_use_prior_round_and_reset_at_gaps():
    rows = [(1, "1,2,3,4,5,6", ""), (2, "1,7,8,9,10,11", ""), (4, "1,2,3,4,5,6", "")]
    opportunities, successes = _streak_observations(rows)
    assert opportunities[1].tolist() == [0, 6, 0]
    assert successes[1].tolist() == [0, 1, 0]


def test_invalid_config_is_not_silently_ignored(tmp_path):
    engine = make_engine(tmp_path, sample_rows(), **{"combined-max-loss": 1.5})
    with pytest.raises(ValueError):
        engine.ensure()


def test_missing_previous_draw_is_not_evidence_for_excluding_repeated_numbers(tmp_path):
    rows = [(2 * r, numbers, date) for r, numbers, date in sample_rows()]
    policy = make_engine(tmp_path, rows).ensure()
    assert not any(rule["feature"] == "previous_overlap" for rule in policy["rules"])
    assert any(
        c["feature"] == "previous_overlap" and c["reason"] == "insufficient_observed_context"
        for c in policy["candidates"]
    )


def test_historical_backtest_does_not_replace_current_published_policy(tmp_path):
    engine = make_engine(tmp_path, sample_rows())
    current = engine.ensure()
    engine.ensure(train_until=60)
    published = json.loads((engine.cache_dir / "latest.json").read_text(encoding="utf-8"))
    assert published["fingerprint"] == current["fingerprint"]
    # A stale external pointer is repaired even when current policy is cached.
    (engine.cache_dir / "latest.json").write_text('{"fingerprint": "stale"}', encoding="utf-8")
    engine.ensure()
    published = json.loads((engine.cache_dir / "latest.json").read_text(encoding="utf-8"))
    assert published["fingerprint"] == current["fingerprint"]


def test_interaction_mask_requires_both_conditions():
    combos = np.asarray([[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12], [25, 27, 29, 31, 33, 35]])
    policy = {
        "fingerprint": "test",
        "train_until": 80,
        "context": {},
        "rules": [
            {
                "feature": "interaction",
                "clauses": [
                    {"feature": "sum", "side": "low", "threshold": 50},
                    {"feature": "odd_count", "side": "high", "threshold": 6},
                ],
            }
        ],
    }
    indices, report = HistoricalFilterPolicy.filter_pool(combos, policy, batch_size=1)
    assert indices.tolist() == [1, 2]
    assert report["pattern_rejected"] == 1


def test_automatically_discovers_and_applies_a_new_nonrandom_joint_pattern(tmp_path):
    # A planted data-generating rule, not a production assumption: individual
    # odd/sum tails still occur, but their forbidden conjunction never does.
    rng = np.random.default_rng(190)
    rows = []
    while len(rows) < 2000:
        ticket = np.sort(rng.choice(np.arange(1, 46), 6, replace=False))
        if np.count_nonzero(ticket % 2) <= 2 and ticket.sum() >= 160:
            continue
        rows.append((len(rows) + 1, ",".join(map(str, ticket)), "2020-01-01"))
    engine = make_engine(
        tmp_path,
        rows,
        **{
            "discovery-enabled": True,
            "minimum-training-rounds": 300,
            "validation-rounds": 500,
            "reference-sample-size": 20000,
        }
    )
    policy = engine.ensure()
    discovered = [rule for rule in policy["rules"] if rule["feature"] == "interaction"]
    assert discovered, "A strong joint signal should reach the actual pool policy"
    assert all(rule["adjusted_p_value"] <= rule["validation_alpha"] for rule in discovered)
    assert policy["combined"]["validation_loss"] <= policy["configuration"]["combined-max-loss"]
