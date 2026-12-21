"""Direct clauses keep numeric meaning, causal contexts and explicit aliases."""

import copy
import json

import numpy as np
import pytest

from src.core import discrete_filter_conditions as discrete
from src.core.automatic_thresholds import sample_candidates
from src.core.occurrence_exclusion_policy import SETTINGS, filter_occurrence_pool, learn_occurrence_exclusion


def history(count=65):
    tickets = sample_candidates(912, 100, count)
    return [(i + 1, ticket.tolist()) for i, ticket in enumerate(tickets)]


def find(catalog, feature, op, value, context=None):
    return next(
        row
        for row in catalog
        if (row["feature"], row["op"], row["value"], row["context"]) == (feature, op, value, context)
    )


def scalar_clause(value, condition):
    bound = condition["value"]
    op = condition["op"]
    if op == "eq":
        return value == bound
    if op == "not_in":
        return value not in bound
    if op == "lt":
        return value < bound
    if op == "le":
        return value <= bound
    if op == "gt":
        return value > bound
    return value >= bound


def scalar_current_run(data, known, rounds):
    if not known[-1]:
        return None, 0
    value = data[-1]
    length = 0
    for i in range(len(data) - 1, -1, -1):
        if not known[i] or data[i] != value or (i < len(data) - 1 and rounds[i + 1] != rounds[i] + 1):
            break
        length += 1
    return value, length


def test_catalog_covers_all_source_features_without_match_or_parity_alias_conditions():
    catalog = discrete.build_catalog(history())
    assert catalog == discrete.build_catalog(history())
    json.dumps(catalog, allow_nan=False)
    aliases = {name for row in catalog for name in row["aliases"]}
    assert len(aliases) == 118
    assert len({family for row in catalog for family in row["source_families"]}) == 62
    assert len({row["id"] for row in catalog}) == len(catalog)
    assert not {row["feature"] for row in catalog} & (discrete.REPLACED_FEATURES - {"odd_count", "history_max_match"})
    assert [row["value"] for row in catalog if row["family"] == "match"] == [6, 5, 4]
    parity = [row for row in catalog if row["family"] == "parity" and not row["context"]]
    assert [row["value"] for row in parity] == list(range(7))
    assert all(row["op"] == "eq" for row in parity)
    assert all(row["opportunities"] > 0 for row in catalog if row["context"])


def test_match_history_counts_use_only_earlier_winners_and_draw_denominator():
    tickets = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [1, 2, 3, 4, 8, 9], [1, 2, 3, 4, 5, 6]]
    rows = [(i + 1, ticket) for i, ticket in enumerate(tickets)]
    catalog = discrete.build_catalog(rows)
    for threshold in (6, 5, 4):
        record = find(catalog, "history_max_match", "ge", threshold)
        counted = sum(
            any(len(set(ticket) & set(prior)) >= threshold for prior in tickets[:i]) for i, ticket in enumerate(tickets)
        )
        assert record["historical_count"] == counted
        assert record["opportunities"] == len(rows)
        assert record["percent"] == 100 * counted / len(rows)


def test_odd_five_selection_does_not_reject_odd_one_and_even_alias_is_explicit():
    rows = history()
    catalog = discrete.build_catalog(rows)
    odd_five = find(catalog, "odd_count", "eq", 5)
    combos = np.asarray([[1, 3, 5, 7, 9, 2], [1, 2, 4, 6, 8, 10]])
    masks = discrete.compile_masks(combos, rows, [odd_five])
    assert masks.tolist() == [[True, False]]
    assert "legacy_multiple_2" in odd_five["aliases"]
    assert odd_five["alias_transforms"]["legacy_even_count"] == "6 - canonical_value"
    assert discrete.compile_masks(combos, rows, []).shape == (0, 2)


def test_first_history_still_has_direct_match_states_with_draw_denominator():
    rows = [(1, [1, 2, 3, 4, 5, 6])]
    match = [item for item in discrete.build_catalog(rows) if item["family"] == "match"]
    assert [item["value"] for item in match] == [6, 5, 4]
    assert all(item["historical_count"] == 0 and item["opportunities"] == 1 for item in match)
    assert discrete.compile_masks(np.asarray([[1, 2, 3, 4, 5, 6]]), rows, match).all()


@pytest.mark.parametrize("gaps", [False, True])
def test_dynamic_baseline_equals_actual_old_zero_rules_after_all_aliases_removed(gaps):
    rows = history()
    if gaps:
        rows = rows[:25] + rows[30:]
    combos = sample_candidates(951, 66, 220)
    triples = [(rnd, ticket, None) for rnd, ticket in rows]
    policy = learn_occurrence_exclusion(triples, SETTINGS)
    policy["rules"] = [row for row in policy["rules"] if row["feature"] not in discrete.REPLACED_FEATURES]
    policy.update(fingerprint="independent-original-path", train_until=65)
    retained, _ = filter_occurrence_pool(combos, policy)
    mask, diagnostics = discrete.baseline_mask(combos, rows)
    assert np.array_equal(np.flatnonzero(~mask), retained)
    assert diagnostics["rejected"] == int(mask.sum())
    assert sum(row["marginal_removed"] for row in diagnostics["rules"]) == int(mask.sum())
    assert not {row["feature"] for row in diagnostics["rules"]} & discrete.REPLACED_FEATURES


def test_prepared_masks_match_independent_scalar_clauses_and_contexts():
    rows = history()
    # Missing history is not an unobserved zero feature or an unbroken run.
    rows = rows[:59] + rows[62:]
    combos = sample_candidates(75, 66, 45)
    catalog = discrete.build_catalog(rows)
    prepared = discrete.prepare_conditions(combos, rows)
    masks = discrete.compile_masks(combos, rows, catalog, prepared=prepared)
    raw = discrete.compile_masks_from_features(
        prepared["values"],
        prepared["availability"],
        catalog,
        round_num=66,
        current_runs=prepared["current_runs"],
    )
    assert np.array_equal(raw, masks)
    for index, condition in enumerate(catalog):
        feature = condition["feature"]
        active = prepared["availability"][feature]
        context = condition["context"]
        if context:
            current = scalar_current_run(
                prepared["observations"][feature], prepared["known"][feature], prepared["rounds"]
            )
            active &= current == (context["value"], context["length"])
        expected = [active and scalar_clause(value, condition) for value in prepared["values"][feature]]
        assert masks[index].tolist() == expected, condition
    assert np.array_equal(
        discrete.baseline_mask(combos, rows, prepared=prepared)[0], discrete.baseline_mask(combos, rows)[0]
    )
    values, available = discrete.condition_features(combos, rows)
    assert available == prepared["availability"]
    assert all(np.array_equal(values[name], prepared["values"][name]) for name in values)


def test_tail_count_boundaries_respect_ties_and_remain_fixed_across_later_history():
    assert discrete._tail_clauses(np.asarray([10, 10, 20, 30, 30]), (0, 1, 2, 3)) == [
        ("lt", 10),
        ("gt", 30),
        ("le", 10),
        ("ge", 30),
        ("le", 20),
        ("ge", 20),
    ]
    rows = history()
    catalog = discrete.build_catalog(rows, include_repeats=False)
    condition = next(row for row in catalog if row["feature"] == "legacy_sum" and row["op"] == "lt")
    before = copy.deepcopy(condition)
    combos = np.asarray([[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45]])
    first = discrete.compile_masks(combos, rows, [condition])
    later = rows + [(66, combos[0].tolist()), (67, combos[1].tolist())]
    assert np.array_equal(first, discrete.compile_masks(combos, later, [condition]))
    assert condition == before


def test_repeat_uses_exact_previous_run_and_resets_at_gaps():
    odd3, odd2 = [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 6, 8]
    rows = [(1, odd3), (2, odd3), (3, odd2), (4, odd3), (5, odd3)]
    catalog = discrete.build_catalog(rows)
    condition = find(catalog, "odd_count", "eq", 3, {"kind": "exact_run", "value": 3, "length": 2})
    assert condition["opportunities"] == 1 and condition["historical_count"] == 0
    combos = np.asarray([odd3, odd2])
    assert discrete.compile_masks(combos, rows, [condition]).tolist() == [[True, False]]
    assert not discrete.compile_masks(combos, rows + [(6, odd3)], [condition]).any()
    assert not discrete.compile_masks(combos, rows[:-1] + [(7, odd3)], [condition]).any()
    assert not any(row["opportunities"] == 0 for row in catalog if row["context"])


def test_old_zero_opportunity_baseline_is_retained_but_reported_unknown():
    rows = [(i + 1, [1, 2, 3, 4, 5, 6]) for i in range(4)]
    mask, report = discrete.baseline_mask(np.asarray([[1, 2, 3, 4, 5, 6]]), rows)
    assert mask.tolist() == [True]
    unknown = [row for row in report["rules"] if row["active"] and row["opportunities"] == 0]
    assert unknown and all(row["percent"] is None for row in unknown)
    assert report["unknown_opportunity_active"] == len(unknown)


@pytest.mark.parametrize("function", [discrete.build_catalog, discrete.prepare_conditions, discrete.baseline_mask])
def test_future_history_is_rejected_before_any_numbers_are_parsed(function):
    class Explosive:
        def __array__(self, *_args, **_kwargs):
            raise AssertionError("The payload must not be accessed")

    rows = [(1, Explosive()), (3, Explosive())]
    args = (rows,) if function is discrete.build_catalog else (np.empty((0, 6), dtype=int), rows)
    with pytest.raises(ValueError, match="target or future"):
        function(*args, round_num=3)


def test_future_catalog_empty_inputs_and_prepared_provenance_guards():
    rows = history()
    combos = sample_candidates(42, 66, 8)
    catalog = discrete.build_catalog(rows)
    with pytest.raises(ValueError, match="Catalog boundaries"):
        discrete.compile_masks(combos, rows[:-1], catalog)
    assert discrete.compile_masks(np.empty((0, 6), dtype=int), rows, catalog).shape == (len(catalog), 0)
    prepared = discrete.prepare_conditions(combos, rows)
    with pytest.raises(ValueError, match="Prepared condition"):
        discrete.compile_masks(combos[::-1], rows, catalog, prepared=prepared)
    with pytest.raises(ValueError, match="Prepared condition"):
        discrete.baseline_mask(combos, rows[:-1], prepared=prepared)
    with pytest.raises(ValueError, match="memory budget"):
        discrete.compile_masks(combos, rows, catalog, max_mask_bytes=1)


@pytest.mark.parametrize(
    "mutation,message",
    [
        (lambda item: item.update(op="invalid"), "operator"),
        (lambda item: item.update(value=float("nan")), "finite"),
        (lambda item: item.update(feature="missing"), "missing feature"),
        (lambda item: item.update(context={"kind": "unknown"}), "context"),
        (lambda item: item.update(context={"kind": "exact_run", "value": 500, "length": 2}), "same equality"),
        (lambda item: item.update(context={"kind": "exact_run", "value": 3, "length": 5}), "1..4"),
    ],
)
def test_invalid_catalog_is_not_silently_ignored(mutation, message):
    rows = history()
    condition = copy.deepcopy(find(discrete.build_catalog(rows), "odd_count", "eq", 3))
    mutation(condition)
    with pytest.raises(ValueError, match=message):
        discrete.compile_masks(np.asarray([[1, 2, 3, 4, 5, 6]]), rows, [condition])


def test_low_level_requires_context_and_consistent_feature_lengths():
    rows = history()
    condition = next(row for row in discrete.build_catalog(rows) if row["context"])
    feature = condition["feature"]
    with pytest.raises(ValueError, match="explicit current context"):
        discrete.compile_masks_from_features({feature: np.asarray([2])}, {feature: True}, [condition], round_num=66)
    with pytest.raises(ValueError, match="equal lengths"):
        discrete.compile_masks_from_features({"a": np.asarray([2]), "b": np.asarray([2, 3])}, {}, [], round_num=66)


@pytest.mark.parametrize(
    "rows,kwargs,message",
    [
        ([], {}, "prior draws"),
        ([(1, [1, 2, 3, 4, 5, 6])] * 2, {}, "duplicate"),
        ([(True, [1, 2, 3, 4, 5, 6])], {}, "integer"),
        ([(1, [1, 2, 3, 4, 5, 6])], {"round_num": 3}, "immediately"),
        ([(1, [1, 2, 3, 4, 5, 6])], {"max_repeat_length": 5}, "lengths"),
        ([(1, [1, 2, 3, 4, 5, 6])], {"tail_counts": []}, "not be empty"),
        ([(1, [1, 2, 3, 4, 5, 6])], {"include_repeats": "yes"}, "boolean"),
    ],
)
def test_invalid_history_and_catalog_settings_fail(rows, kwargs, message):
    with pytest.raises(ValueError, match=message):
        discrete.build_catalog(rows, **kwargs)
