"""Full inventory, causal contexts, exact physical domains and packed semantics."""

import copy
import json

import numpy as np
import pytest

from src.core import comprehensive_filter_catalog as full
from src.core import discrete_filter_conditions as old
from src.core.automatic_thresholds import sample_candidates


def history(count=35):
    return [(index + 1, ticket.tolist()) for index, ticket in enumerate(sample_candidates(823, 150, count))]


def condition(catalog, feature, op, value, context=None):
    return next(
        row
        for row in catalog["conditions"]
        if (row["feature"], row["op"], row["value"], row["context"]) == (feature, op, value, context)
    )


def cached(rows, candidates):
    prepared = old.prepare_conditions(candidates, rows)
    return {
        "round": rows[-1][0] + 1,
        "candidates": candidates,
        "values": prepared["values"],
        "availability": prepared["availability"],
        "current_runs": prepared["current_runs"],
        "base_allowed": np.zeros(len(candidates), dtype=bool),
    }


def scalar(value, clause):
    boundary = clause["value"]
    op = clause["op"]
    if op == "not_in":
        return value not in boundary
    if op == "eq":
        return value == boundary
    if op == "le":
        return value <= boundary
    if op == "ge":
        return value >= boundary
    if op == "lt":
        return value < boundary
    return value > boundary


def test_complete_ledger_and_all_boundary_values_without_family_screen():
    rows = history()
    catalog = full.build_catalog(rows)
    assert catalog == full.build_catalog(rows)
    json.dumps(catalog, allow_nan=False)
    assert catalog["counts"]["raw_features"] == 125
    assert catalog["counts"]["canonical_features"] == 121
    assert catalog["counts"]["source_families"] == 65
    assert catalog["counts"]["canonical_families"] == 63
    assert {name for row in catalog["coverage_ledger"] for name in row["aliases"]} == set(full.RAW_FEATURES)
    assert all(row["all_features_accounted_for"] for row in catalog["family_ledger"])
    assert all(row["covered"] or row["observed_draws"] == 0 for row in catalog["coverage_ledger"])
    assert len({row["id"] for row in catalog["conditions"]}) == len(catalog["conditions"])
    for ledger in catalog["coverage_ledger"]:
        if ledger["kind"] != "tail" or ledger["physical_domain"] is not None:
            continue
        start = ledger["condition_start"]
        end = start + ledger["condition_count"]
        selected = catalog["conditions"][start:end]
        for op in ("le", "ge"):
            assert [row["value"] for row in selected if row["op"] == op] == ledger["observed_unique_values"]
    assert condition(catalog, "sum", "le", max(row[1] and sum(row[1]) for row in rows))["historical_count"] == len(rows)


def test_core_match_run_and_asymmetric_parity_are_independent():
    rows = history()
    catalog = full.build_catalog(rows)
    for name in ("history_max_match", "max_consecutive", "legacy_consecutive_max"):
        for threshold in (6, 5, 4):
            condition(catalog, name, "ge", threshold)
    combos = np.asarray([[1, 3, 5, 7, 9, 2], [1, 2, 4, 6, 8, 10]], dtype=np.uint8)
    frame = full.augment_frame(cached(rows, combos), rows)
    clause = condition(catalog, "odd_count", "eq", 5)
    assert full.masks(frame, [clause], packed=False).tolist() == [[True, False]]
    assert full.masks(frame, [], packed=False).shape == (0, 2)
    assert "base_allowed" not in frame
    assert frame["implicit_baseline"] is False


def test_physical_domains_exclude_impossible_values_and_include_unobserved_values():
    catalog = full.build_catalog(history(4))
    ledger = {row["feature"]: row for row in catalog["coverage_ledger"]}
    assert ledger["geometric_triples"]["physical_domain"] == [0, 1, 2, 3, 4, 6]
    assert ledger["legacy_outlier_count"]["physical_domain"] == [0, 1, 2]
    assert ledger["legacy_geometric_max"]["physical_domain"] == [0, 2, 3, 4, 5, 6]
    assert ledger["legacy_fixed_step_44"]["physical_domain"] == [1, 2]
    assert ledger["section_5"]["physical_domain"] == list(range(6))
    assert ledger["distinct_last_digits"]["physical_domain"] == list(range(2, 7))
    assert ledger["max_same_last_digit"]["physical_domain"] == list(range(1, 6))
    assert ledger["ac_value"]["physical_domain"] == list(range(11))
    assert condition(catalog, "odd_count", "eq", 6)["historical_count"] == 0
    assert condition(catalog, "prime_count", "ge", 5)["op"] == "ge"


def test_cached_augmentation_computes_only_streak_and_restores_exact_small_match(monkeypatch):
    rows = [(1, [1, 2, 3, 4, 5, 6])]
    combos = np.asarray([[7, 8, 9, 10, 11, 12], [1, 8, 9, 10, 11, 12]], dtype=np.uint8)
    source = cached(rows, combos)
    assert source["values"]["history_max_match"].tolist() == [2, 2]
    original = copy.deepcopy(source)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Cached values must not be recomputed")

    monkeypatch.setattr(full, "_feature_data", forbidden)
    monkeypatch.setattr(full, "_history_features", forbidden)
    frame = full.augment_frame(source, rows)
    assert frame["values"]["history_max_match"].tolist() == [0, 1]
    assert frame["values"]["max_streak_extension"].tolist() == [1, 2]
    assert frame["values"]["sum"] is source["values"]["sum"]
    assert frame["missing_features_computed"] == sorted(full.NEW_FEATURES)
    assert "max_streak_extension" not in source["values"]
    assert source["values"]["history_max_match"].tolist() == original["values"]["history_max_match"].tolist()
    assert frame["train_until"] == 1


def test_fresh_and_cached_frames_have_identical_values_and_masks():
    rows = history(20)
    combos = sample_candidates(77, 21, 19)
    old_frame = full.augment_frame(cached(rows, combos), rows)
    fresh = full.augment_frame({"round": 21, "candidates": combos}, rows)
    assert all(np.array_equal(fresh["values"][key], value) for key, value in old_frame["values"].items())
    catalog = full.build_catalog(rows)
    assert np.array_equal(full.masks(fresh, catalog), full.masks(old_frame, catalog))


def test_complete_packed_matrix_matches_independent_scalar_oracle_and_padding():
    rows = history(18)
    combos = sample_candidates(229, 19, 17)
    frame = full.augment_frame(cached(rows, combos), rows)
    catalog = full.build_catalog(rows)
    packed = full.masks(frame, catalog)
    unpacked = np.unpackbits(packed, axis=1, bitorder="little")[:, :17].astype(bool)
    direct = full.masks(frame, catalog, packed=False)
    assert np.array_equal(unpacked, direct)
    assert not (packed[:, -1] & 254).any()
    batches = list(full.iter_masks(frame, catalog, batch_size=13))
    assert [start for start, _ in batches] == list(range(0, len(catalog["conditions"]), 13))
    assert np.array_equal(np.concatenate([batch for _, batch in batches]), packed)
    for index, clause in enumerate(catalog["conditions"]):
        feature = clause["feature"]
        active = frame["availability"][feature]
        context = clause["context"]
        if context:
            active &= tuple(frame["current_runs"][feature]) == (context["value"], context["length"])
        expected = [active and scalar(value, clause) for value in frame["values"][feature]]
        assert direct[index].tolist() == expected


def test_extended_repeat_length_and_unknown_opportunity_are_explicit():
    odd = [1, 3, 5, 7, 9, 11]
    rows = [(index, odd) for index in range(1, 8)]
    catalog = full.build_catalog(rows)
    context = {"kind": "exact_run", "value": 6, "length": 7}
    clause = condition(catalog, "odd_count", "eq", 6, context)
    assert clause["opportunities"] == 0
    assert clause["percent"] is None
    assert clause["evidence"] == "unknown_opportunity"
    condition(catalog, "odd_count", "eq", 6, {**context, "length": 8})
    frame = full.augment_frame({"round": 8, "candidates": [odd, [2, 4, 6, 8, 10, 12]]}, rows)
    assert full.masks(frame, [clause], packed=False).tolist() == [[True, False]]
    assert condition(catalog, "odd_count", "eq", 6, {**context, "length": 6})["opportunities"] == 1
    assert frame["values"]["max_streak_extension"].tolist() == [8, 1]


def test_gaps_disable_unknown_streak_and_temporal_context_until_reestablished():
    first = [1, 2, 3, 4, 5, 6]
    other = [11, 12, 13, 14, 15, 16]
    rows = [(1, first), (3, first)]
    frame = full.augment_frame({"round": 4, "candidates": [first]}, rows)
    assert frame["availability"]["max_streak_extension"] is False
    assert frame["availability"]["lag2_overlap"] is False
    assert frame["current_runs"]["odd_count"] == [3, 1]
    catalog = full.build_catalog(rows)
    clause = condition(catalog, "max_streak_extension", "ge", 1)
    assert not full.masks(frame, [clause], packed=False).any()
    restored = full.augment_frame({"round": 5, "candidates": [first]}, rows + [(4, other)])
    assert restored["availability"]["max_streak_extension"] is True
    assert restored["values"]["max_streak_extension"].tolist() == [1]
    initial_missing = full.augment_frame({"round": 11, "candidates": [first]}, [(10, first)])
    assert initial_missing["availability"]["max_streak_extension"] is False


def test_new_age_and_occurrence_features_match_independent_prior_only_formula():
    rows = [(number, [((number - 1) * 6 + offset) % 45 + 1 for offset in range(6)]) for number in range(1, 31)]
    candidates = np.asarray([[1, 2, 3, 4, 5, 6], [7, 11, 18, 25, 34, 45]], dtype=np.uint8)
    frame = full.augment_frame({"round": 31, "candidates": candidates}, rows)
    for index, ticket in enumerate(candidates):
        ages = [31 - max(number for number, numbers in rows if value in numbers) for value in ticket]
        assert frame["values"]["number_age_min"][index] == min(ages)
        assert frame["values"]["number_age_max"][index] == max(ages)
        assert frame["values"]["number_age_sum"][index] == sum(ages)
        for window in (5, 10, 20):
            expected = sum(len(set(ticket) & set(numbers)) for _, numbers in rows[-window:])
            assert frame["values"][f"recent{window}_occurrence_sum"][index] == expected
    assert all(frame["availability"][name] for name in full.AGE_FEATURES + full.FREQUENCY_FEATURES)
    assert frame["values"]["recent20_occurrence_sum"].max() > 6
    catalog = full.build_catalog(rows)
    frequency = condition(catalog, "recent20_occurrence_sum", "ge", 12)
    assert frequency["opportunities"] == 10
    gap_rows = rows[:20] + [(32, rows[20][1])]
    gap = full.augment_frame({"round": 33, "candidates": candidates}, gap_rows)
    assert not any(gap["availability"][name] for name in full.AGE_FEATURES + full.FREQUENCY_FEATURES)


def test_new_frequency_is_sum_of_occurrences_not_union_membership():
    rows = [(number, [1, 2, 3, 4, 5, 6]) for number in range(1, 21)]
    frame = full.augment_frame({"round": 21, "candidates": [[1, 2, 3, 4, 5, 6]]}, rows)
    assert frame["values"]["recent5_overlap"].tolist() == [6]
    assert frame["values"]["recent5_occurrence_sum"].tolist() == [30]
    assert frame["values"]["recent10_occurrence_sum"].tolist() == [60]
    assert frame["values"]["recent20_occurrence_sum"].tolist() == [120]
    assert not any(frame["availability"][name] for name in full.AGE_FEATURES)


class Poison:
    def __iter__(self):
        raise AssertionError("Future payload was inspected")


@pytest.mark.parametrize("call", ["build", "augment"])
def test_all_future_ids_rejected_before_payload(call):
    rows = [(1, Poison()), (3, Poison())]
    with pytest.raises(ValueError, match="future"):
        if call == "build":
            full.build_catalog(rows, 3)
        else:
            full.augment_frame({"round": 3, "candidates": Poison()}, rows)


@pytest.mark.parametrize("bad", [True, 2.5, 0])
def test_round_validation(bad):
    with pytest.raises(ValueError):
        full.build_catalog([(bad, [1, 2, 3, 4, 5, 6])])


def test_catalog_future_boundary_cannot_be_reused_on_earlier_frame():
    rows = history(10)
    frame = full.augment_frame({"round": 10, "candidates": [rows[0][1]]}, rows[:9])
    with pytest.raises(ValueError, match="future"):
        full.masks(frame, full.build_catalog(rows))
    with pytest.raises(ValueError, match="future"):
        full.masks(frame, full.build_catalog(rows)["conditions"])


def test_memory_budget_is_explicit_and_empty_candidates_supported():
    rows = history(5)
    catalog = full.build_catalog(rows)
    frame = full.augment_frame({"round": 6, "candidates": [rows[0][1]]}, rows)
    with pytest.raises(ValueError, match="iter_masks"):
        full.masks(frame, catalog, max_mask_bytes=1)
    assert sum(len(batch) for _, batch in full.iter_masks(frame, catalog, batch_size=3)) == len(catalog["conditions"])
    empty = full.augment_frame({"round": 6, "candidates": np.empty((0, 6), dtype=np.uint8)}, rows)
    assert full.masks(empty, catalog).shape == (len(catalog["conditions"]), 0)


@pytest.mark.parametrize("key,value", [("train_until", 2), ("history_sha256", "wrong")])
def test_augmentation_checks_provenance(key, value):
    rows = history(5)
    with pytest.raises(ValueError):
        full.augment_frame({"round": 6, "candidates": [rows[0][1]], key: value}, rows)


@pytest.mark.parametrize("mutate", ["operator", "nan", "id", "context", "missing_context", "availability", "shape"])
def test_malformed_clauses_and_frames_are_rejected(mutate):
    rows = history(5)
    frame = full.augment_frame({"round": 6, "candidates": [rows[0][1]]}, rows)
    clause = copy.deepcopy(condition(full.build_catalog(rows), "odd_count", "eq", 3))
    if mutate == "operator":
        clause["op"] = "unknown"
    elif mutate == "nan":
        clause["value"] = float("nan")
    elif mutate == "id":
        clause["id"] = None
    elif mutate == "context":
        clause["context"] = {"kind": "exact_run", "value": 2, "length": 1}
    elif mutate == "missing_context":
        clause["context"] = {"kind": "exact_run", "value": 3, "length": 1}
        del frame["current_runs"]["odd_count"]
    elif mutate == "availability":
        frame["availability"]["odd_count"] = 1
    else:
        frame["values"]["odd_count"] = np.ones((1, 1))
    with pytest.raises(ValueError):
        full.masks(frame, [clause])
