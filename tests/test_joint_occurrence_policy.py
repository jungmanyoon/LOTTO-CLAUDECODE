"""Independent event oracles and chronological joint-selection contracts."""

from itertools import combinations

import numpy as np
import pytest
import yaml

from src.core.historical_filter_policy import DEFAULTS, HistoricalFilterPolicy
from src.core.joint_occurrence_policy import (
    _atoms,
    _screen,
    filter_joint_pool,
    learn_joint_policy,
    select_joint_thresholds,
    validate_settings,
)
from src.core.occurrence_patterns import (
    EXTRA_NAMES,
    clause_mask,
    context_values,
    history_values,
    repeat_active,
    repeat_opportunities,
    static_values,
)


pytestmark = pytest.mark.unit


def rows(count=75):
    rng = np.random.default_rng(23)
    return [
        (i + 1, ",".join(map(str, sorted(rng.choice(np.arange(1, 46), 6, replace=False)))), "2020-01-01")
        for i in range(count)
    ]


def config():
    return {
        **DEFAULTS,
        "strategy": "joint_occurrence",
        "minimum-training-rounds": 20,
        "joint-tuning-rounds": 15,
        "validation-rounds": 15,
        "reference-sample-size": 150,
        "joint-min-opportunities": 3,
        "joint-max-interactions": 4,
        "occurrence-step-percent": 0.5,
    }


def test_static_features_agree_with_python_oracle():
    tickets = np.array([[1, 4, 9, 16, 25, 45], [5, 6, 10, 11, 35, 40], [2, 3, 4, 5, 6, 7]])
    actual = static_values(tickets, EXTRA_NAMES)
    for i, ticket in enumerate(tickets.tolist()):
        gaps = [b - a for a, b in zip(ticket, ticket[1:])]
        expected = {
            "min_gap": min(gaps),
            "gap_square_sum": sum(g * g for g in gaps),
            "adjacent_pairs": gaps.count(1),
            "mirror_pairs": sum(a + b == 46 for a, b in combinations(ticket, 2)),
            "square_count": sum(n in {1, 4, 9, 16, 25, 36} for n in ticket),
            "section15_max": max(sum((n - 1) // 15 == s for n in ticket) for s in range(3)),
            "section10_distinct": len({(n - 1) // 10 for n in ticket}),
            "end_digit_sum": sum(n % 10 for n in ticket),
            "middle_sum": ticket[2] + ticket[3],
            "edge_sum": ticket[0] + ticket[-1],
            **{f"multiple_{d}": sum(n % d == 0 for n in ticket) for d in (3, 4, 5, 7)},
            **{f"residue{d}_max": max(sum(n % d == r for n in ticket) for r in range(d)) for d in (3, 4)},
            **{f"section_{s + 1}": sum((n - 1) // 10 == s for n in ticket) for s in range(5)},
        }
        assert {name: int(values[i]) for name, values in actual.items()} == expected
    assert all(len(v) == 0 for v in static_values(np.empty((0, 6), dtype=int)).values())
    with pytest.raises(ValueError):
        static_values(tickets, ["nonsense"])


def test_history_features_equal_context_candidate_values_and_reset_at_gaps():
    observations = rows(18)
    observations[10:] = [(r + 1, nums, date) for r, nums, date in observations[10:]]
    parsed, historical, known = history_values(observations)
    names = list(historical)
    for i in range(len(parsed)):
        candidate, available = context_values(np.asarray([parsed[i][1]]), parsed[:i], names)
        # The context helper assumes prediction immediately after the final supplied
        # draw. Historical missing-context masks override it at a missing target.
        if i == 10:
            assert not known["previous_overlap"][i]
            continue
        for name in names:
            if known[name][i]:
                # Candidate max matches buckets below3; rules only use >=3..6.
                assert int(candidate[name][0]) == (
                    max(2, int(historical[name][i])) if name == "history_max_match" else int(historical[name][i])
                )
                assert available[name]


def test_repeat_uses_conditional_opportunities_and_exact_lengths():
    values = np.array([6, 6, 6, 0, 6, 6, 0])
    rounds_array = np.arange(1, 8)
    assert repeat_opportunities(values, rounds_array, 6, 2).tolist() == [False, False, True, False, False, False, True]
    broken = rounds_array.copy()
    broken[2:] += 1
    assert not repeat_opportunities(values, broken, 6, 2)[2]
    history = [(1, np.array([1, 3, 5, 7, 9, 11])), (2, np.array([1, 3, 5, 7, 9, 13]))]
    assert repeat_active(history, "odd_count", 6, 2)
    assert not repeat_active(history, "odd_count", 6, 1)
    assert not repeat_active([], "odd_count", 6, 1)


def test_match_occurrence_uses_all_draws_but_reports_comparable_denominator():
    observations = [(1, "1,2,3,4,5,6", ""), (2, "1,2,3,4,5,7", ""), (3, "20,21,22,23,24,25", "")]
    parsed, values, known = history_values(observations)
    settings = {**config(), "joint-min-opportunities": 1, "joint-max-interactions": 0}
    atoms, _ = _atoms(values, known, parsed, 3, settings)
    match = next(a for a in atoms if a["family"] == "history_max_match" and a["clauses"][0]["threshold"] == 5)
    assert match["training_occurrences"] == 1
    assert match["training_opportunities"] == 3
    assert match["training_comparable_draws"] == 2
    assert match["occurrence_rate"] == 1 / 3


def test_joint_search_counts_overlap_once_and_never_selects_empty_pool():
    # Two useful groups overlap on the same lost draw; their union loses just one.
    options = {
        "a": [
            {"tick": -1, "history": 0, "reference": 0, "ids": []},
            {"tick": 1, "history": 1, "reference": 0b00111111, "ids": [0]},
        ],
        "b": [
            {"tick": -1, "history": 0, "reference": 0, "ids": []},
            {"tick": 2, "history": 1, "reference": 0b11110000, "ids": [1]},
        ],
    }
    common, individual, search = select_joint_thresholds(options, 10, 10)
    assert common["a"]["tick"] == 1 and individual["b"]["tick"] == 2
    assert search["common_trials"][-1]["draws_removed"] == 1
    assert search["common_trials"][-1]["reference_removed"] == 8
    options["a"][1].update(history=(1 << 10) - 1, reference=(1 << 10) - 1)
    common, _, _ = select_joint_thresholds(options, 10, 10)
    assert common["a"]["tick"] == -1


def test_validation_rejects_noise_and_accepts_large_independent_advantage():
    proposals = {"common": [{"id": 0}], "per_family": [{"id": 1}]}
    reports = _screen(
        proposals, {0: 0, 1: (1 << 500) - 1}, {0: (1 << 5000) - 1, 1: (1 << 5000) - 1}, 1000, 10000, 0.05, range(1000)
    )
    assert reports[0]["passed"] and reports[0]["excess_lower_bound"] > 0
    assert not reports[1]["passed"]
    assert len(reports[1]["rejected_rounds"]) == 500


def test_training_conditions_and_tuned_proposals_do_not_see_validation_labels():
    original = rows()
    changed = original[:-15] + [(r, "1,2,3,4,5,6", d) for r, _, d in original[-15:]]
    first, second = learn_joint_policy(original, config()), learn_joint_policy(changed, config())
    assert first["search"] == second["search"]
    for arm in ("common", "per_family"):

        def canonical(policy):
            return [{k: v for k, v in a.items() if k != "status"} for a in policy["proposals"][arm]]

        assert canonical(first) == canonical(second)
    assert first["threshold_training_until"] == 45


def test_exact_pool_counts_and_dynamic_match_oracle():
    history = [[1, [1, 2, 3, 4, 5, 6]]]
    candidates = np.array([[1, 2, 3, 4, 5, 7], [1, 3, 5, 7, 9, 11], [10, 20, 30, 40, 44, 45]])
    policy = {
        "fingerprint": "test",
        "train_until": 1,
        "status": "validated",
        "strategy": "joint_occurrence",
        "context": {"history": history},
        "rules": [
            {"kind": "single", "clauses": [{"feature": "history_max_match", "op": "ge", "threshold": 5}]},
            {"kind": "single", "clauses": [{"feature": "sum", "op": "le", "threshold": 50}]},
        ],
    }
    for batch in (1, 5):
        indices, report = HistoricalFilterPolicy.filter_pool(candidates, policy, batch)
        assert indices.tolist() == [2]
        assert [r["raw_removed_count"] for r in report["rules"]] == [1, 2]
        assert [r["marginal_removed_count"] for r in report["rules"]] == [1, 1]
    with pytest.raises(ValueError):
        filter_joint_pool(candidates, policy, batch_size=0)
    with pytest.raises(ValueError, match="immediately next"):
        filter_joint_pool(candidates, {**policy, "prediction_round": 3})
    with pytest.raises(ValueError):
        clause_mask({"sum": np.array([1])}, {"feature": "sum", "op": "unknown", "threshold": 2})


def test_cached_policy_relearns_on_new_round_and_cutoff_never_publishes_future(tmp_path):
    class DB:
        observations = rows()

        def get_all_numbers(self):
            return self.observations

    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config()), encoding="utf-8")
    db = DB()
    engine = HistoricalFilterPolicy(db, cfg, tmp_path / "cache")
    first = engine.ensure(train_until=70)
    db.observations += [(76, "1,2,3,4,5,6", "2020-01-01")]
    assert engine.ensure(train_until=70, force=True) == first
    assert engine.ensure()["fingerprint"] != first["fingerprint"]
    assert engine.ensure()["train_until"] == 76


@pytest.mark.parametrize(
    "key,value",
    [
        ("strategy", "typo"),
        ("occurrence-step-percent", 0),
        ("occurrence-max-percent", 51),
        ("joint-tuning-rounds", True),
        ("joint-family-alpha", float("nan")),
        ("joint-max-interactions", -1),
        ("occurrence-step-percent", 0.3),
    ],
)
def test_invalid_settings_fail_explicitly(key, value):
    settings = config()
    settings[key] = value
    with pytest.raises(ValueError):
        validate_settings(settings)


def test_insufficient_history_does_not_invent_rules():
    policy = learn_joint_policy(rows(25), config())
    assert policy["status"] == "insufficient_history" and not policy["rules"]
