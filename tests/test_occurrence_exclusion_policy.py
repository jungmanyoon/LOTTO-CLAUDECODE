"""User-directed exclusions remain active, chronological, and reviewable."""

from copy import deepcopy

import numpy as np
import pytest
import yaml

from src.core.historical_filter_policy import DEFAULTS, HistoricalFilterPolicy
from src.core.occurrence_exclusion_policy import learn_occurrence_exclusion, validate_exclusion_settings


pytestmark = pytest.mark.unit


class History:
    def __init__(self, rows):
        self.rows = rows

    def get_all_numbers(self):
        return list(self.rows)


def config(**changes):
    return {
        **DEFAULTS,
        "strategy": "occurrence_exclusion",
        "occurrence-pattern-source": "extended",
        "occurrence-include-repeats": False,
        **changes,
    }


def rows(tickets):
    return [(i + 1, ",".join(map(str, ticket)), "2020-01-01") for i, ticket in enumerate(tickets)]


def policy(tickets, **changes):
    result = learn_occurrence_exclusion(rows(tickets), config(**changes))
    result.update(fingerprint="test", train_until=len(tickets))
    return result


def only(result, feature, kind="single"):
    narrowed = deepcopy(result)
    narrowed["rules"] = [r for r in result["rules"] if r["feature"] == feature and r["kind"] == kind]
    return narrowed


def test_zero_observed_pattern_is_actually_removed_and_first_observation_releases_it():
    history = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
    all_odd = [1, 3, 5, 7, 9, 11]
    candidates = np.asarray([all_odd, [2, 3, 4, 5, 6, 7]])
    before = only(policy(history), "odd_count")
    keep, diagnostics = HistoricalFilterPolicy.filter_pool(candidates, before)
    assert keep.tolist() == [1]
    assert diagnostics["pattern_rejected"] == 1
    after = only(policy(history + [all_odd]), "odd_count")
    restored, _ = HistoricalFilterPolicy.filter_pool(candidates, after)
    assert restored.tolist() == [0, 1]
    assert after["combined"]["superiority_veto"] is False


def test_cutoff_is_in_percent_and_uses_inclusive_boundary():
    common = [1, 2, 3, 4, 5, 6]
    rare = [1, 3, 5, 7, 9, 11]
    history = [common] * 19 + [rare]
    candidates = np.asarray([rare, common])
    at = only(policy(history, **{"occurrence-cutoff-percent": 5.0}), "odd_count")
    below = only(policy(history, **{"occurrence-cutoff-percent": 4.9}), "odd_count")
    assert HistoricalFilterPolicy.filter_pool(candidates, at)[0].tolist() == [1]
    assert HistoricalFilterPolicy.filter_pool(candidates, below)[0].tolist() == [0, 1]


def test_continuous_values_use_range_tails_not_exact_decimal_membership():
    result = only(policy([[1, 2, 3, 4, 5, 6], [10, 20, 30, 35, 40, 45]]), "sum")
    keep, _ = HistoricalFilterPolicy.filter_pool(np.asarray([[2, 4, 6, 8, 10, 12]]), result)
    assert keep.tolist() == [0]  # Sum 42 was unseen, but is inside the original range definition.
    assert {r["clauses"][0]["op"] for r in result["rules"]} == {"lt", "gt"}


def test_no_supremacy_screen_or_hidden_loss_budget_can_turn_literal_policy_off(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Superiority screen must not run")

    monkeypatch.setattr("src.core.joint_occurrence_policy._screen", forbidden)
    result = policy([[1, 2, 3, 4, 5, 6]] * 40, **{"combined-max-loss": 0.0, "per-filter-max-loss": 0.0})
    assert result["status"] == "applied_empirical_exclusions"
    assert result["rules"] and result["search"]["superiority_veto"] is False


def test_zero_conditional_opportunities_are_unknown_rate_and_not_claimed_as_zero_percent():
    result = policy([[1, 2, 3, 4, 5, 6]] * 4, **{"occurrence-include-repeats": True})
    relevant = [r for r in result["rules"] if r["feature"] == "odd_count" and r["kind"] == "repeat"]
    current = next(r for r in relevant if r["length"] == 4)
    assert current["training_occurrences"] == current["training_opportunities"] == 0
    assert current["occurrence_rate"] is None
    assert current["evidence"] == "unobserved_opportunity"
    assert current["active_for_prediction"] is True
    filtered = only(result, "odd_count", "repeat")
    assert not len(HistoricalFilterPolicy.filter_pool(np.asarray([[7, 8, 9, 10, 11, 12]]), filtered)[0])


def test_conditional_first_occurrence_releases_rule_and_gaps_reset_state():
    base = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12], [1, 3, 5, 7, 9, 11]]
    before = policy(base, **{"occurrence-include-repeats": True})
    rule = [
        r
        for r in before["rules"]
        if r["feature"] == "odd_count"
        and r["kind"] == "repeat"
        and r["length"] == 1
        and r["clauses"][0]["threshold"] == 6
    ][0]
    assert rule["training_opportunities"] == 1 and rule["training_occurrences"] == 0
    after = policy(base + [base[-1]], **{"occurrence-include-repeats": True})
    assert not any(
        r["feature"] == "odd_count" and r["kind"] == "repeat" and r["length"] == 1 and r["clauses"][0]["threshold"] == 6
        for r in after["rules"]
    )
    broken = rows(base)
    broken[-1] = (5, broken[-1][1], broken[-1][2])
    gap_policy = learn_occurrence_exclusion(broken, config(**{"occurrence-include-repeats": True}))
    assert not any(
        r["feature"] == "odd_count" and r["kind"] == "repeat" and r["length"] > 1 and r["active_for_prediction"]
        for r in gap_policy["rules"]
    )


def test_overlap_counts_once_and_empty_pool_is_not_replaced_with_unfiltered_tickets():
    result = only(policy([[1, 2, 3, 4, 5, 6]] * 10), "odd_count")
    result["rules"] += deepcopy(result["rules"])
    candidates = np.asarray([[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]])
    for size in (1, 10):
        keep, diagnostics = HistoricalFilterPolicy.filter_pool(candidates, result, size)
        assert len(keep) == 0 and diagnostics["pattern_rejected"] == 2
        assert [r["raw_removed_count"] for r in diagnostics["rules"]] == [2, 2]
        assert [r["marginal_removed_count"] for r in diagnostics["rules"]] == [2, 0]


def test_future_data_does_not_change_earlier_policy_and_new_observations_refresh_cache(tmp_path):
    observations = rows([[1, 2, 3, 4, 5, 6]] * 10)
    database = History(observations)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config()), encoding="utf-8")
    engine = HistoricalFilterPolicy(database, path, tmp_path / "cache")
    before = engine.ensure(train_until=10)
    database.rows.append((11, "1,3,5,7,9,11", "2020-01-01"))
    assert engine.ensure(train_until=10, force=True) == before
    after = engine.ensure()
    assert after["fingerprint"] != before["fingerprint"]
    assert after["threshold_training_until"] == 11


def test_family_specific_cutoff_changes_only_requested_family():
    observations = [[1, 2, 3, 4, 5, 6]] * 19 + [[1, 3, 5, 7, 9, 11]]
    result = policy(observations, **{"occurrence-family-overrides": {"extended:odd_count": 5.0}})
    selected = [r for r in result["rules"] if r["training_occurrences"]]
    assert selected and all(r["family"] == "extended:odd_count" for r in selected)
    with pytest.raises(ValueError, match="Unknown occurrence families"):
        policy(observations, **{"occurrence-family-overrides": {"typo": 1.0}})


def test_missing_recent_context_is_reported_inactive_instead_of_as_zero_occurrence():
    history = rows([[1, 2, 3, 4, 5, 6]] * 12)
    history[-1] = (20, history[-1][1], history[-1][2])
    result = learn_occurrence_exclusion(history, config())
    temporal = [r for r in result["rules"] if r["feature"] == "recent5_overlap"]
    assert temporal and all(not r["active_for_prediction"] for r in temporal)


def test_missing_config_keeps_user_exclusion_default_instead_of_old_superiority_gate(tmp_path):
    database = History(rows([[1, 2, 3, 4, 5, 6]] * 10))
    engine = HistoricalFilterPolicy(database, tmp_path / "missing.yaml", tmp_path / "cache")
    result = engine.ensure()
    assert result["strategy"] == "occurrence_exclusion"
    assert result["rules"] and result["search"]["superiority_veto"] is False


@pytest.mark.parametrize("value", [-1, 50.1, float("nan"), float("inf"), True, "0"])
def test_invalid_cutoffs_are_rejected(value):
    with pytest.raises(ValueError):
        validate_exclusion_settings(config(**{"occurrence-cutoff-percent": value}))
