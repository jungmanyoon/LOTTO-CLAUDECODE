"""Interaction discovery checks independent holdout use and multiplicity control."""

import numpy as np
import pytest
from scipy.stats import beta

from src.core.historical_pattern_discovery import discover_interactions, holm_adjust


pytestmark = pytest.mark.unit


def forbidden_interaction_data(count=3000, reference_count=20000):
    rng = np.random.default_rng(17)
    # Every historical draw belongs to (0,0), (0,1), or (1,0); the conjunction
    # (1,1) is forbidden in this synthetic process, not just rare individually.
    allowed = np.asarray([[0, 0], [0, 1], [1, 0]])
    historical = allowed[rng.integers(0, 3, size=count)]
    reference = rng.integers(0, 2, size=(reference_count, 2))
    return (
        {"sum": historical[:, 0], "odd_count": historical[:, 1]},
        {"sum": reference[:, 0], "odd_count": reference[:, 1]},
    )


def test_holm_adjustment_matches_hand_calculated_oracle():
    assert holm_adjust([0.01, 0.04, 0.03, 0.002]) == pytest.approx([0.03, 0.06, 0.06, 0.008])
    assert holm_adjust([0.01, 0.01]) == pytest.approx([0.02, 0.02])
    assert holm_adjust([]) == []
    for invalid in [[-0.1], [1.1], [float("nan")], [[0.1]]]:
        with pytest.raises(ValueError):
            holm_adjust(invalid)


def test_true_forbidden_conjunction_passes_corrected_held_out_screen():
    historical, reference = forbidden_interaction_data()
    report = discover_interactions(historical, reference, 2000, {})
    validated = [candidate for candidate in report["candidates"] if candidate["status"] == "validated"]
    assert len(validated) == 1
    rule = validated[0]
    assert rule["clauses"] == [
        {"feature": "odd_count", "side": "high", "threshold": 1},
        {"feature": "sum", "side": "high", "threshold": 1},
    ]
    assert rule["training_loss"] == rule["validation_loss"] == 0
    assert 0.23 < rule["reference_removal_estimate"] < 0.27
    assert rule["adjusted_p_value"] <= 0.025
    assert report["generated_pairs"] == 4
    assert report["training_shortlist"] == 1
    assert "not proof" in report["interpretation"]
    expected_lower = beta.ppf(
        0.05 / (2 * report["generated_pairs"]),
        rule["reference_removed_count"],
        rule["reference_sample_size"] - rule["reference_removed_count"] + 1,
    )
    assert rule["reference_removal_lower_bound"] == expected_lower


def test_unchanged_training_and_reference_keep_thresholds_and_shortlist_fixed():
    historical, reference = forbidden_interaction_data()
    first = discover_interactions(historical, reference, 2000, {})
    altered = {name: np.concatenate([values[:2000], np.ones(1700, dtype=int)]) for name, values in historical.items()}
    second = discover_interactions(altered, reference, 2000, {})
    assert [rule["clauses"] for rule in first["candidates"]] == [rule["clauses"] for rule in second["candidates"]]
    assert first["generated_pairs"] == second["generated_pairs"]
    assert all(rule["status"] == "not_selected" for rule in second["candidates"])
    assert second["candidates"][0]["validation_loss"] == 1


def test_tiny_reference_sample_cannot_support_a_zero_loss_claim():
    historical, _ = forbidden_interaction_data(count=200)
    reference = {"sum": np.array([0, 0, 1, 1]), "odd_count": np.array([0, 1, 0, 1])}
    report = discover_interactions(historical, reference, 100, {})
    assert report["training_shortlist"] == 1
    rule = report["candidates"][0]
    assert rule["training_loss"] == rule["validation_loss"] == 0
    assert rule["status"] == "not_selected"
    assert rule["reason"] == "holm_validation_failed"


def test_prespecified_random_null_replicates_do_not_report_validated_patterns():
    # Fixed, consecutive seeds are specified before the test. No seed search or
    # best replicate selection is used to manufacture a favourable result.
    validated_count = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        historical = {name: rng.integers(0, 100, 2000) for name in ("sum", "odd_count", "max_gap")}
        reference = {name: rng.integers(0, 100, 10000) for name in historical}
        report = discover_interactions(historical, reference, 1000, {})
        validated_count += sum(rule["status"] == "validated" for rule in report["candidates"])
        assert report["generated_pairs"] > 0
        assert report["training_shortlist"] <= 64
    assert validated_count == 0


def test_duplicate_observed_events_are_not_counted_as_distinct_evidence():
    historical, reference = forbidden_interaction_data()
    historical["prime_count"] = historical["odd_count"].copy()
    reference["prime_count"] = reference["odd_count"].copy()
    report = discover_interactions(historical, reference, 2000, {})
    assert report["training_rejection_counts"]["duplicate_observed_masks"] >= 1
    assert report["training_shortlist"] == 1
    assert len(report["candidates"]) == 1


def test_dynamic_context_features_are_never_discovered_as_static_rules():
    historical, reference = forbidden_interaction_data()
    historical["previous_overlap"] = np.zeros(3000, dtype=int)
    historical["max_streak_extension"] = np.ones(3000, dtype=int)
    reference["previous_overlap"] = np.ones(20000, dtype=int)
    reference["max_streak_extension"] = np.full(20000, 6, dtype=int)
    report = discover_interactions(historical, reference, 2000, {})
    assert report["atom_count"] == 4
    assert all(clause["feature"] in {"sum", "odd_count"} for rule in report["candidates"] for clause in rule["clauses"])


def test_training_shortlist_cap_preserves_all_held_out_rejections_in_report():
    rng = np.random.default_rng(55)
    historical = {name: rng.integers(0, 100, 2000) for name in ("sum", "odd_count", "max_gap")}
    reference = {name: rng.integers(0, 100, 10000) for name in historical}
    report = discover_interactions(historical, reference, 1000, {"discovery-max-candidates": 2})
    assert report["training_shortlist"] == 2
    assert len(report["candidates"]) == 2
    assert report["training_rejection_counts"]["not_in_training_shortlist"] > 0
    assert all(rule["status"] == "not_selected" for rule in report["candidates"])
    assert all("adjusted_p_value" in rule for rule in report["candidates"])


def test_absent_validation_or_reference_never_enables_patterns():
    historical, reference = forbidden_interaction_data(count=100)
    for history, uniform, split in [
        (historical, reference, 100),
        ({}, {}, 1),
        (historical, {key: np.array([], dtype=int) for key in historical}, 50),
    ]:
        report = discover_interactions(history, uniform, split, {})
        assert report["candidates"] == []
        assert report["status"] == "insufficient_data"


@pytest.mark.parametrize(
    "override",
    [
        {"discovery-max-candidates": 0},
        {"discovery-max-candidates": True},
        {"discovery-tail-grid": []},
        {"discovery-tail-grid": [0.5]},
        {"discovery-family-alpha": 0},
        {"discovery-family-alpha": float("nan")},
    ],
)
def test_invalid_discovery_configuration_is_rejected(override):
    historical, reference = forbidden_interaction_data()
    with pytest.raises(ValueError):
        discover_interactions(historical, reference, 2000, override)
