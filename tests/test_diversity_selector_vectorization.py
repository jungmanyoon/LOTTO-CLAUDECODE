"""Compare vectorized selection with the frozen, independent scalar implementation."""

import hashlib
import importlib.util
import logging
from pathlib import Path

import numpy as np
import pytest

from src.core.diversity_selector import DiversitySelector, combo_triples


SNAPSHOT = Path(__file__).resolve().parent / "fixtures/diversity_selector_scalar_reference.py"
SNAPSHOT_SHA256 = "45a4f72746f2d1af441110417cb0e0dd908bb39164475a9815273cdfdbede612"


@pytest.fixture(scope="module")
def scalar_selector():
    assert hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() == SNAPSHOT_SHA256
    spec = importlib.util.spec_from_file_location("frozen_diversity_scalar_oracle", SNAPSHOT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DiversitySelector


def make_pool(size=120, seed=481):
    rng = np.random.RandomState(seed)
    return np.asarray([rng.choice(np.arange(1, 46), 6, replace=False) for _ in range(size)], dtype=np.int16)


def assert_same(scalar_selector, pool, weights=None, constructor=None, **options):
    constructor = constructor or {}
    scalar = scalar_selector(weights, **constructor)
    vector = DiversitySelector(weights, **constructor)
    expected = scalar.select(pool, **options)
    actual = vector.select(pool, **options)
    assert actual == expected  # Ordered tickets, including local-search replacements.
    return actual


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("num_tickets", [1, 5, 7, 20, 40])
@pytest.mark.parametrize("use_prior", [False, True])
@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
def test_scalar_equivalence_across_float_types_and_budgets(scalar_selector, dtype, num_tickets, use_prior):
    rng = np.random.RandomState(731)
    pool = make_pool()
    weights = rng.uniform(0.5, 1.5, 45).astype(dtype)
    prior = set(combo_triples(pool[0])) | set(combo_triples(pool[1])) if use_prior else None
    assert_same(
        scalar_selector,
        pool,
        weights,
        num_tickets=num_tickets,
        quality=rng.normal(size=len(pool)),
        candidate_sample=100,
        seed=812,
        local_search_iters=200,
        prior_triples=prior,
    )


@pytest.mark.parametrize("seed", range(12))
def test_scalar_equivalence_ties_zero_weights_relaxation_and_novelty(scalar_selector, seed):
    rng = np.random.RandomState(seed + 891)
    pool = make_pool(seed=seed)
    weights = rng.choice([0.5, 0.7, 1.0, 1.1, 1.5], 45).astype(np.float32)
    constructor = dict(
        lambda_cov=rng.choice([0, 1, 1.1]),
        lambda_wcov=rng.choice([0, 1, 1.2]),
        lambda_overlap=rng.choice([0, 1, 2.2]),
        max_number_repeat=seed % 3,
        max_pairwise_overlap=(seed // 3) % 3,
    )
    assert_same(
        scalar_selector,
        pool,
        weights,
        constructor,
        num_tickets=seed + 1,
        quality=rng.choice([0, 0, 0, 1e-6], len(pool)) if seed % 2 else None,
        candidate_sample=80,
        seed=seed,
        local_search_iters=30,
        prior_triples=None if seed % 2 else set(),
    )


@pytest.mark.parametrize("num_tickets", [5, 25, 50])
def test_exclusions_duplicates_and_sample_refill_keep_rng_order(scalar_selector, num_tickets):
    base = make_pool(40)
    pool = np.concatenate([base, base[::-1], base[:10]])
    excluded = base[:15].tolist()
    output = assert_same(
        scalar_selector,
        pool,
        num_tickets=num_tickets,
        quality=np.linspace(-1, 1, len(pool), dtype=np.float32),
        candidate_sample=3,
        seed=17,
        local_search_iters=20,
        excluded_tickets=excluded,
        prior_triples=set(),
    )
    assert len(output) == min(num_tickets, 25)
    assert not set(output).intersection(map(tuple, map(sorted, excluded)))


def test_uniform_score_ties_preserve_first_input_candidate(scalar_selector):
    pool = make_pool(200)
    constructor = dict(lambda_cov=0, lambda_wcov=0, lambda_quality=0, lambda_overlap=0, lambda_novel=0)
    output = assert_same(
        scalar_selector, pool, constructor=constructor, num_tickets=35, candidate_sample=100, local_search_iters=0
    )
    first_sample = np.random.RandomState(42).choice(len(pool), 100, replace=False)[0]
    assert output[0] == tuple(sorted(pool[first_sample]))


def test_no_new_numbers_float64_stage_matches_scalar(scalar_selector):
    # Once all 45 numbers are covered the original empty weighted sum changes dtype.
    pool = make_pool(250, 1211)
    output = assert_same(
        scalar_selector,
        pool,
        np.linspace(0.75, 1.25, 45, dtype=np.float32),
        num_tickets=50,
        quality=np.linspace(-1e-6, 1e-6, len(pool), dtype=np.float32),
        local_search_iters=25,
    )
    assert len({n for ticket in output for n in ticket}) == 45


def test_empty_and_fully_excluded_pools_match_scalar(scalar_selector):
    assert_same(scalar_selector, [], num_tickets=1000)
    pool = make_pool(5)
    assert_same(scalar_selector, pool, num_tickets=0)
    assert_same(scalar_selector, pool, excluded_tickets=pool)


def test_thousand_ticket_request_is_complete_unique_and_reports_cap_relaxation(caplog):
    pool = make_pool(1400, 2901)
    with caplog.at_level(logging.WARNING, logger="src.core.diversity_selector"):
        output = DiversitySelector().select(pool, num_tickets=1000, candidate_sample=1300, seed=1236)
    assert len(output) == len(set(output)) == 1000
    assert set(output).issubset({tuple(sorted(row)) for row in pool})
    # The old rule still relaxes: 45 * 2 number slots cannot hold 6 * 1000 usages.
    assert max(sum(number in ticket for ticket in output) for number in range(1, 46)) > 2
    assert len(caplog.records) == 1
    assert caplog.records[0].args[0] == 1000
    assert caplog.records[0].args[2] == 15
    assert caplog.records[0].args[3] >= 985
