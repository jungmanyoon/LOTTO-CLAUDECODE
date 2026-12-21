"""Independent invariants for the compact, label-blind random reference files."""

import hashlib
import os
from itertools import combinations

import numpy as np
import pytest

from src.backtesting.replay_baselines import (
    ARMS,
    _derived_seed,
    _whole_space_batch,
    load_baseline_artifact,
    write_baseline_artifact,
)


pytestmark = pytest.mark.unit


def pool():
    return np.array(list(combinations(range(1, 11), 6)), dtype=np.int16)


def artifact(tmp_path, tickets=8, repetitions=4):
    return write_baseline_artifact(tmp_path, 1207, pool(), tickets, repetitions, 20260905)


def rewrite(tmp_path, metadata, arrays):
    path = tmp_path / metadata["relative_path"]
    np.savez_compressed(path, **arrays)
    return {
        **metadata,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }


def test_roundtrip_preserves_unique_raw_tickets_and_same_pool_membership(tmp_path):
    metadata = artifact(tmp_path)
    arrays = load_baseline_artifact(tmp_path, metadata)
    assert metadata["schema_version"] == 1
    assert metadata["size_bytes"] == (tmp_path / metadata["relative_path"]).stat().st_size
    expected_pool = {tuple(ticket) for ticket in pool().tolist()}
    for arm, batches in arrays.items():
        assert batches.shape == (4, 8, 6)
        assert batches.dtype == np.uint8
        for batch in batches.tolist():
            canonical = [tuple(sorted(ticket)) for ticket in batch]
            assert len(set(canonical)) == 8
            assert all(len(set(ticket)) == 6 and min(ticket) >= 1 and max(ticket) <= 45 for ticket in batch)
            if arm == ARMS[0]:
                assert set(canonical) <= expected_pool


def test_seed_formula_matches_existing_replay_and_repeated_run_is_immutable(tmp_path):
    from src.backtesting.historical_blind_replay import _derived_seed as existing_seed

    for arm in ARMS:
        assert _derived_seed(20260905, 1207, arm) == existing_seed(20260905, 1207, arm)
    first = artifact(tmp_path)
    before = (tmp_path / first["relative_path"]).read_bytes()
    assert artifact(tmp_path) == first
    assert (tmp_path / first["relative_path"]).read_bytes() == before
    other = write_baseline_artifact(tmp_path, 1208, pool(), 8, 4, 20260905)
    assert other["sha256"] != first["sha256"]
    assert not list((tmp_path / "baselines").glob("*.tmp"))


def test_same_pool_rows_match_independent_without_replacement_rng(tmp_path):
    metadata = artifact(tmp_path)
    actual = load_baseline_artifact(tmp_path, metadata)[ARMS[0]]
    rng = np.random.default_rng(_derived_seed(20260905, 1207, ARMS[0]))
    expected = np.array([pool()[rng.choice(len(pool()), 8, replace=False)] for _ in range(4)], dtype=np.uint8)
    np.testing.assert_array_equal(actual, expected)


def test_whole_space_rejects_duplicate_sets_preserving_first_seen_order():
    first = [1, 2, 3, 4, 5, 6]
    second = [7, 8, 9, 10, 11, 12]
    third = [13, 14, 15, 16, 17, 18]

    class FixedKeys:
        def __init__(self):
            self.calls = 0

        def random(self, shape):
            requested = [[first, first, second], [third]][self.calls]
            self.calls += 1
            assert shape == (len(requested), 45)
            keys = np.full(shape, 10.0)
            for row, ticket in enumerate(requested):
                keys[row, np.array(ticket) - 1] = np.arange(6)
            return keys

    assert _whole_space_batch(FixedKeys(), 3).tolist() == [first, second, third]


@pytest.mark.parametrize("tickets,repetitions,seed", [(0, 2, 1), (8, 0, 1), (True, 2, 1), (8, 2, -1)])
def test_invalid_generation_dimensions_fail_without_output(tmp_path, tickets, repetitions, seed):
    with pytest.raises(ValueError):
        write_baseline_artifact(tmp_path, 1207, pool(), tickets, repetitions, seed)
    assert not list(tmp_path.iterdir())


def test_memory_budget_is_explicit_and_never_truncates(tmp_path):
    with pytest.raises(ValueError, match="memory budget"):
        write_baseline_artifact(tmp_path, 1207, pool(), 1000, 100000, 1)


@pytest.mark.parametrize(
    "bad_pool",
    [np.ones((10, 6), dtype=int), np.tile([1, 2, 3, 4, 5, 257], (10, 1)), pool().astype(float)],
)
def test_invalid_or_duplicate_sampled_pool_tickets_are_rejected(tmp_path, bad_pool):
    with pytest.raises(ValueError):
        write_baseline_artifact(tmp_path, 1207, bad_pool, 8, 2, 1)


def test_uint8_cast_does_not_hide_invalid_numbers(tmp_path):
    bad_pool = np.tile([1, 2, 3, 4, 5, 257], (8, 1))
    with pytest.raises(ValueError, match="1..45"):
        write_baseline_artifact(tmp_path, 1207, bad_pool, 8, 1, 1)


def test_file_mutation_is_detected_before_loading(tmp_path):
    metadata = artifact(tmp_path)
    with (tmp_path / metadata["relative_path"]).open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="size and digest"):
        load_baseline_artifact(tmp_path, metadata)


def test_valid_fortran_order_arrays_are_accepted(tmp_path):
    metadata = artifact(tmp_path)
    arrays = {arm: np.asfortranarray(values) for arm, values in load_baseline_artifact(tmp_path, metadata).items()}
    metadata = rewrite(tmp_path, metadata, arrays)
    loaded = load_baseline_artifact(tmp_path, metadata)
    for arm in ARMS:
        np.testing.assert_array_equal(loaded[arm], arrays[arm])


@pytest.mark.parametrize("path", ["../outside.npz", "baselines/../../outside.npz", "C:/outside.npz"])
def test_relative_path_cannot_escape_output(tmp_path, path):
    metadata = artifact(tmp_path)
    with pytest.raises(ValueError, match="directory"):
        load_baseline_artifact(tmp_path, {**metadata, "relative_path": path})


@pytest.mark.parametrize(
    "mutation", ["duplicate_ticket", "duplicate_number", "out_of_range", "wrong_dtype", "wrong_shape"]
)
def test_array_invariants_checked_even_with_matching_digest(tmp_path, mutation):
    metadata = artifact(tmp_path)
    arrays = load_baseline_artifact(tmp_path, metadata)
    target = arrays[ARMS[1]]
    if mutation == "duplicate_ticket":
        target[0, 1] = target[0, 0][::-1]
    elif mutation == "duplicate_number":
        target[0, 0, 1] = target[0, 0, 0]
    elif mutation == "out_of_range":
        target[0, 0, 0] = 46
    elif mutation == "wrong_dtype":
        arrays[ARMS[1]] = target.astype(np.int16)
    else:
        arrays[ARMS[1]] = target[:, :-1]
    metadata = rewrite(tmp_path, metadata, arrays)
    with pytest.raises(ValueError):
        load_baseline_artifact(tmp_path, metadata)


def test_atomic_publication_failure_cleans_only_its_temporary_file(tmp_path, monkeypatch):
    preserved = tmp_path / "original.txt"
    preserved.write_text("preserve", encoding="utf-8")

    def fail(*_args):
        raise OSError("publication unavailable")

    # Inject failure at the actual no-replace publish operation on this OS.
    monkeypatch.setattr(os, "rename" if os.name == "nt" else "link", fail)
    with pytest.raises(OSError, match="publication unavailable"):
        artifact(tmp_path)
    assert preserved.read_text(encoding="utf-8") == "preserve"
    assert not list((tmp_path / "baselines").iterdir())


def test_thousand_unique_tickets_per_replicate_and_compact_dtype(tmp_path):
    larger_pool = np.array(list(combinations(range(1, 14), 6)), dtype=np.uint8)
    metadata = write_baseline_artifact(tmp_path, 1207, larger_pool, 1000, 3, 20260905)
    arrays = load_baseline_artifact(tmp_path, metadata)
    assert sum(a.nbytes for a in arrays.values()) == 2 * 3 * 1000 * 6
    for batches in arrays.values():
        assert all(len({tuple(ticket) for ticket in batch.tolist()}) == 1000 for batch in batches)
