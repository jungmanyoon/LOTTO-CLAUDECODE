"""Independent scalar and complete-subset checks for packed joint search."""

from itertools import combinations

import numpy as np
import pytest

from src.core import all_filter_search as searcher


def _packed(masks, winners):
    condition_count, draws, probe = masks.shape
    candidate_words = searcher.to_words(
        np.packbits(masks.reshape(condition_count, draws * probe), axis=1, bitorder="little")
    )
    winner_words = np.array(
        [sum(1 << draw for draw, rejected in enumerate(row) if rejected) for row in winners], dtype=np.uint64
    )
    return candidate_words, winner_words


def _scalar_node(masks, winners, indices):
    rejected = np.zeros(masks.shape[1:], dtype=bool)
    lost = np.zeros(winners.shape[1:], dtype=bool)
    for index in indices:
        rejected |= masks[index]
        lost |= winners[index]
    return int(rejected.sum()), int(lost.sum()), int((~rejected).sum(axis=1).min())


def _full_subsets(count):
    for length in range(count + 1):
        yield from combinations(range(count), length)


def test_word_layout_preserves_little_order_and_padding_without_aliasing():
    original = np.zeros((2, 11), dtype=np.uint8)
    original[0, (0, 7, 8, 10)] = [1, 128, 2, 4]
    original[1, 9] = 255
    words = searcher.to_words(original)
    assert words.dtype == np.uint64
    assert words.shape == (2, 2)
    assert int(words[0, 0]) == 1 | (128 << 56)
    assert int(words[0, 1]) == 2 | (4 << 16)
    assert int(words[1, 1]) == 255 << 8
    original[:] = 0
    assert int(words[0, 0]) == 1 | (128 << 56)


@pytest.mark.parametrize("bad", [np.zeros(8, dtype=np.uint8), np.zeros((2, 8), dtype=np.int8)])
def test_word_layout_rejects_nonbyte_or_nonmatrix_input(bad):
    with pytest.raises(ValueError):
        searcher.to_words(bad)


@pytest.mark.parametrize("value", [0, 1, 2**63, 2**64 - 1, 0x0123456789ABCDEF])
def test_popcount_including_high_unsigned_bit(value):
    assert searcher._popcount(np.uint64(value)) == bin(value).count("1")


def test_all_add_scores_agree_with_scalar_or_including_per_draw_minimum():
    rng = np.random.RandomState(1056)
    masks = rng.random_sample((13, 5, 128)) < 0.17
    winners = rng.random_sample((13, 5)) < 0.24
    packed, won = _packed(masks, winners)
    selected = (1, 4, 7)
    current = searcher.union_rows(packed, np.array(selected, dtype=np.int64))
    winner_union = np.bitwise_or.reduce(won[list(selected)])
    actual = searcher.add_scores(packed, won, current, winner_union, 2)
    expected = np.array([_scalar_node(masks, winners, (*selected, index)) for index in range(13)])
    np.testing.assert_array_equal(actual, expected)


def test_recomputed_removal_preserves_other_conditions_overlap():
    masks = np.zeros((3, 2, 64), dtype=bool)
    masks[0, :, :30] = True
    masks[1, :, 20:40] = True
    masks[2, :, 35:45] = True
    winners = np.array([[True, False], [True, True], [False, True]])
    packed, won = _packed(masks, winners)
    before = searcher._node((0, 1, 2), packed, won, 1)
    after = searcher._node((1, 2), packed, won, 1)
    assert (before["removed"], before["loss"]) == (90, 2)
    assert (after["removed"], after["loss"]) == (50, 2)
    np.testing.assert_array_equal(after["combined"], packed[1] | packed[2])
    assert np.any((before["combined"] & ~packed[0]) != after["combined"])


@pytest.mark.parametrize("seed", [25, 1068, 20260906])
def test_wide_beam_matches_complete_subset_frontier(seed):
    rng = np.random.RandomState(seed)
    masks = rng.random_sample((6, 4, 64)) < 0.13
    winners = rng.random_sample((6, 4)) < 0.23
    packed, won = _packed(masks, winners)
    expected = {}
    for subset in _full_subsets(len(masks)):
        removed, loss, minimum = _scalar_node(masks, winners, subset)
        if minimum < 2:
            continue
        key = (-removed, -minimum, len(subset), subset)
        if loss not in expected or key < expected[loss][0]:
            expected[loss] = (key, subset)
    callbacks = []
    actual = searcher.search(
        packed,
        won,
        draws=4,
        probe_per_draw=64,
        beam_per_loss=100,
        max_steps=16,
        minimum_survivors=2,
        progress=callbacks.append,
    )
    assert actual["converged"]
    assert not actual["global_optimum_proven"]
    assert actual["remove_evaluations"] > 0
    observed = {}
    for node in actual["finalists"]:
        removed, loss, minimum = _scalar_node(masks, winners, node["clauses"])
        assert (node["removed"], node["loss"], node["minimum_survivors"]) == (removed, loss, minimum)
        key = (-removed, -minimum, len(node["clauses"]), tuple(node["clauses"]))
        if loss not in observed or key < observed[loss][0]:
            observed[loss] = (key, tuple(node["clauses"]))
    assert observed == expected
    assert callbacks == actual["trace"]
    assert actual["add_evaluations"] == len(masks) * sum(item["expanded_nodes"] for item in callbacks)
    assert actual["all_single_condition_scores"] == [
        list(_scalar_node(masks, winners, (index,))) for index in range(len(masks))
    ]


def test_identical_training_masks_deduplicate_without_merging_distinct_winner_masks():
    masks = np.zeros((4, 3, 64), dtype=bool)
    masks[:3, :, :8] = True
    masks[3, :, 8:16] = True
    winners = np.array([[True, False, False], [True, False, False], [False, True, False], [False, False, True]])
    packed, won = _packed(masks, winners)
    actual = searcher.search(packed, won, draws=3, probe_per_draw=64, beam_per_loss=32, max_steps=12)
    singles = actual["all_single_condition_scores"]
    assert singles[0] == singles[1] == singles[2]
    finalists = actual["finalists"]
    assert len({node["signature"] for node in finalists}) == len(finalists)
    assert any(node["clauses"] == [0] for node in finalists)
    assert not any(node["clauses"] == [1] for node in finalists)
    assert any(node["clauses"] == [2] for node in finalists)


def test_no_mandatory_baseline_and_all_conditions_logged_even_if_probe_infeasible():
    masks = np.zeros((3, 2, 64), dtype=bool)
    masks[0, 0, :] = True
    masks[1, :, :63] = True
    masks[2, :, :5] = True
    winners = np.array([[False, True], [True, True], [False, False]])
    packed, won = _packed(masks, winners)
    actual = searcher.search(packed, won, draws=2, probe_per_draw=64, minimum_survivors=2)
    empty = next(node for node in actual["finalists"] if not node["clauses"])
    assert (empty["removed"], empty["loss"], empty["minimum_survivors"]) == (0, 0, 64)
    assert len(actual["all_single_condition_scores"]) == 3
    assert actual["all_single_condition_scores"][0] == [64, 1, 0]
    assert actual["all_single_condition_scores"][1] == [126, 2, 1]
    assert all(0 not in node["clauses"] and 1 not in node["clauses"] for node in actual["finalists"])


def test_empty_catalog_returns_empty_policy_and_step_limit_is_reported_honestly():
    empty = searcher.search(
        np.empty((0, 2), dtype=np.uint64), np.array([], dtype=np.uint64), draws=2, probe_per_draw=64
    )
    assert empty["converged"] and empty["add_evaluations"] == 0
    assert empty["finalists"][0]["clauses"] == []
    masks = np.array([[1, 2]], dtype=np.uint64)
    before = masks.copy()
    capped = searcher.search(masks, np.array([0], dtype=np.uint64), draws=2, probe_per_draw=64, max_steps=1)
    assert not capped["converged"] and capped["steps"] == 1
    np.testing.assert_array_equal(masks, before)


@pytest.mark.parametrize(
    "keyword,value",
    [
        ("draws", True),
        ("draws", 1.0),
        ("draws", 0),
        ("draws", 65),
        ("probe_per_draw", 63),
        ("probe_per_draw", False),
        ("beam_per_loss", 0),
        ("max_steps", 0),
        ("minimum_survivors", 0),
        ("minimum_survivors", 65),
    ],
)
def test_search_rejects_invalid_scalar_parameters(keyword, value):
    options = {"draws": 2, "probe_per_draw": 64}
    options[keyword] = value
    with pytest.raises(ValueError):
        searcher.search(np.zeros((1, 2), dtype=np.uint64), np.zeros(1, dtype=np.uint64), **options)


@pytest.mark.parametrize(
    "masks,winners",
    [
        (np.zeros((1, 2), dtype=np.int64), np.zeros(1, dtype=np.uint64)),
        (np.zeros(2, dtype=np.uint64), np.zeros(1, dtype=np.uint64)),
        (np.zeros((1, 1), dtype=np.uint64), np.zeros(1, dtype=np.uint64)),
        (np.zeros((1, 2), dtype=np.uint64), np.zeros(1, dtype=np.int64)),
        (np.zeros((1, 2), dtype=np.uint64), np.zeros((1, 1), dtype=np.uint64)),
        (np.zeros((1, 2), dtype=np.uint64), np.array([4], dtype=np.uint64)),
    ],
)
def test_search_rejects_layout_and_winner_bits_outside_declared_draws(masks, winners):
    with pytest.raises(ValueError):
        searcher.search(masks, winners, draws=2, probe_per_draw=64)


def test_full_unsigned_64_draw_window_is_supported():
    masks = np.zeros((1, 64), dtype=np.uint64)
    result = searcher.search(masks, np.array([2**64 - 1], dtype=np.uint64), draws=64, probe_per_draw=64)
    assert result["all_single_condition_scores"] == [[0, 64, 64]]


def test_grade_orders_matches_independent_ordered_ticket_loop_at_budget_1000():
    rng = np.random.RandomState(1206)
    allowed = np.zeros((4, 2400), dtype=bool)
    allowed[0, :] = True
    allowed[1, :777] = True
    allowed[3, ::2] = True
    orders = np.array([rng.permutation(2400) for _ in range(8)], dtype=np.int32)
    hits = rng.randint(0, 7, size=2400).astype(np.int8)
    expected = np.zeros((4, 8, 4), dtype=np.int64)
    for p in range(4):
        for m in range(8):
            selected = [int(index) for index in orders[m] if bool(allowed[p, index])][:1000]
            expected[p, m] = (
                len(selected),
                sum(int(hits[index]) >= 3 for index in selected),
                sum(int(hits[index]) >= 4 for index in selected),
                sum(bool(x) for x in allowed[p]),
            )
    np.testing.assert_array_equal(searcher.grade_orders(allowed, orders, hits, 1000), expected)


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_grade_orders_rejects_invalid_budget(budget):
    with pytest.raises(ValueError):
        searcher.grade_orders(np.ones((1, 3), dtype=bool), np.array([[0, 1, 2]]), np.array([0, 3, 4]), budget)


@pytest.mark.parametrize(
    "allowed,orders,hits",
    [
        (np.ones((1, 3), dtype=np.int8), np.array([[0, 1, 2]]), np.array([0, 3, 4])),
        (np.ones(3, dtype=bool), np.array([[0, 1, 2]]), np.array([0, 3, 4])),
        (np.ones((1, 3), dtype=bool), np.array([[0, 1, 1]]), np.array([0, 3, 4])),
        (np.ones((1, 3), dtype=bool), np.array([[0, 1, 3]]), np.array([0, 3, 4])),
        (np.ones((1, 3), dtype=bool), np.array([[-1, 1, 2]]), np.array([0, 3, 4])),
        (np.ones((1, 3), dtype=bool), np.array([[0.0, 1.0, 2.0]]), np.array([0, 3, 4])),
        (np.ones((1, 3), dtype=bool), np.array([[0, 1, 2]]), np.array([0, 3])),
        (np.ones((1, 3), dtype=bool), np.array([[0, 1, 2]]), np.array([0, 3, 7])),
    ],
)
def test_grade_orders_rejects_invalid_layout_permutation_and_match_values(allowed, orders, hits):
    with pytest.raises(ValueError):
        searcher.grade_orders(allowed, orders, hits, 2)


def _independent_size_bucket(size):
    boundaries = (0, 1, 2, 4, 8, 16, 32, 64)
    return next(index for index, maximum in enumerate(boundaries) if size <= maximum)


def test_archive_retains_simple_policy_after_final_beam_has_more_compressed_policies():
    masks = np.zeros((5, 2, 64), dtype=bool)
    for index in range(5):
        start = 4 * index
        end = start + 4
        masks[index, :, start:end] = True
    winners = np.zeros((5, 2), dtype=bool)
    packed, won = _packed(masks, winners)
    actual = searcher.search(packed, won, draws=2, probe_per_draw=64, beam_per_loss=2)
    assert actual["converged"]
    final_best = actual["trace"][-1]["best_by_loss"][0]
    assert final_best["clauses"] == [0, 1, 2, 3, 4]
    simple = [node for node in actual["finalists"] if len(node["clauses"]) == 1]
    assert len(simple) == 2
    assert {tuple(node["clauses"]) for node in simple} == {(0,), (1,)}
    assert all(node["removed"] == 8 and node["loss"] == 0 for node in simple)
    assert any(not node["clauses"] for node in actual["finalists"])


def test_archive_covers_every_complexity_boundary_and_respects_per_bucket_diversity_cap():
    # Disjoint equal-size clauses force best compression to keep improving through
    # 1, 2, 4, 8, 16, 32 and 35 clauses, without any extra winning-draw loss.
    masks = np.zeros((35, 2, 128), dtype=bool)
    for index in range(35):
        masks[index, :, index] = True
    winners = np.zeros((35, 2), dtype=bool)
    packed, won = _packed(masks, winners)
    actual = searcher.search(packed, won, draws=2, probe_per_draw=128, beam_per_loss=2, max_steps=64)
    buckets = {}
    for node in actual["finalists"]:
        key = (node["loss"], _independent_size_bucket(len(node["clauses"])))
        buckets.setdefault(key, []).append(node)
        assert (node["removed"], node["loss"], node["minimum_survivors"]) == _scalar_node(
            masks, winners, node["clauses"]
        )
    assert set(buckets) == {(0, bucket) for bucket in range(8)}
    assert [max(len(node["clauses"]) for node in buckets[0, bucket]) for bucket in range(8)] == [
        0,
        1,
        2,
        4,
        8,
        16,
        32,
        35,
    ]
    assert all(len(nodes) <= 2 for nodes in buckets.values())
    assert all(len({node["signature"] for node in nodes}) == len(nodes) for nodes in buckets.values())
    assert len(actual["finalists"]) <= (actual["draws"] + 1) * 8 * 2
    assert actual["add_evaluations"] == 35 * sum(row["expanded_nodes"] for row in actual["trace"])
    assert actual["all_single_condition_scores"] == [[2, 0, 127]] * 35


def test_archive_single_step_keeps_only_generated_states_and_does_not_claim_convergence():
    masks = np.zeros((4, 3, 64), dtype=bool)
    for index in range(4):
        masks[index, :, index] = True
    winners = np.array([[False, False, False], [True, False, False], [False, True, False], [True, True, True]])
    packed, won = _packed(masks, winners)
    actual = searcher.search(packed, won, draws=3, probe_per_draw=64, beam_per_loss=2, max_steps=1)
    assert actual["steps"] == 1 and not actual["converged"]
    assert all(len(node["clauses"]) <= 1 for node in actual["finalists"])
    assert len(actual["all_single_condition_scores"]) == 4
    assert actual["add_evaluations"] == 4
    assert not actual["global_optimum_proven"]
