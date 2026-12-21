"""Prize accounting and correlation-aware random reference regression tests."""

import math
import sqlite3

import pytest

from src.backtesting.prediction_audit import (
    audit_portfolios,
    audit_prediction_database,
    theoretical_prize_probabilities,
)

pytestmark = pytest.mark.unit


def portfolio(tickets, bonus=7):
    return {"round": 1, "tickets": tickets, "winning_numbers": [1, 2, 3, 4, 5, 6], "bonus_number": bonus}


def test_exact_rank_probabilities_are_separate():
    probabilities = theoretical_prize_probabilities()
    total = math.comb(45, 6)
    assert probabilities["5"] == 182780 / total
    assert probabilities["any_prize"] == pytest.approx(194130 / total)
    assert probabilities["2"] == 6 / total
    assert probabilities["3"] == 228 / total


def test_prize_accounting_includes_bonus_and_excludes_two_matches():
    tickets = [
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 7],
        [1, 2, 3, 4, 5, 8],
        [1, 2, 3, 4, 8, 9],
        [1, 2, 3, 8, 9, 10],
        [1, 2, 8, 9, 10, 11],
    ]
    result = audit_portfolios([portfolio(tickets)], simulations=100, seed=7)
    assert result["rank_counts"] == {"1": 1, "2": 1, "3": 1, "4": 1, "5": 1}
    assert result["random_reference"]["any_prizes"]["observed"] == 5
    assert result["random_reference"]["winning_rounds"]["observed"] == 1
    assert result["fifth_per100"] == pytest.approx(100 / 6)
    assert result == audit_portfolios([portfolio(tickets)], simulations=100, seed=7)


def test_duplicate_tickets_have_shared_simulated_outcomes():
    ticket = [1, 2, 3, 8, 9, 10]
    single = audit_portfolios([portfolio([ticket])], simulations=2000, seed=11)
    repeated = audit_portfolios([portfolio([ticket] * 10)], simulations=2000, seed=11)
    # Independent Bernoulli simulation would lose this exact dependence.
    for metric in ("fifth_prizes", "any_prizes", "four_plus_prizes"):
        expected = single["random_reference"][metric]
        actual = repeated["random_reference"][metric]
        assert actual["random_mean"] == pytest.approx(10 * expected["random_mean"])
        assert actual["upper_tail_fraction"] == expected["upper_tail_fraction"]
    assert single["random_reference"]["winning_rounds"] == repeated["random_reference"]["winning_rounds"]


def test_unknown_bonus_does_not_fabricate_third_prize():
    result = audit_portfolios([portfolio([[1, 2, 3, 4, 5, 8]], bonus=None)], simulations=5)
    assert result["rank_counts"] == {"2_or_3_unknown_bonus": 1}
    assert result["unknown_bonus_five_matches"] == 1


@pytest.mark.parametrize("bonus", [True, 7.9, "7", 0, 46, 1])
def test_invalid_bonus_is_rejected(bonus):
    with pytest.raises(ValueError):
        audit_portfolios([portfolio([[1, 2, 3, 4, 5, 8]], bonus=bonus)], simulations=5)


@pytest.mark.parametrize("ticket", [[1, 1, 2, 3, 4, 5], [0, 2, 3, 4, 5, 6], [1, 2, 3], [1.1, 2, 3, 4, 5, 6]])
def test_invalid_tickets_are_rejected(ticket):
    with pytest.raises(ValueError):
        audit_portfolios([portfolio([ticket])], simulations=5)


def test_rejects_split_rounds_and_invalid_simulation_budget():
    item = portfolio([[1, 2, 3, 4, 5, 6]])
    with pytest.raises(ValueError):
        audit_portfolios([item, item], simulations=5)
    with pytest.raises(ValueError):
        audit_portfolios([item], simulations=0)
    assert audit_portfolios([], simulations=5)["available"] is False


def test_database_audit_is_read_only_and_recomputes_eligible_unique_tickets(tmp_path):
    prediction_path = tmp_path / "predictions.db"
    draw_path = tmp_path / "draws.db"
    with sqlite3.connect(prediction_path) as connection:
        connection.execute(
            "CREATE TABLE predictions (id INTEGER PRIMARY KEY, round INTEGER, numbers TEXT, "
            "prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        connection.execute(
            "CREATE TABLE prediction_results (id INTEGER PRIMARY KEY, round INTEGER, prediction_id INTEGER, "
            "match_count INTEGER, rank INTEGER, prize_amount INTEGER, bonus_match INTEGER)"
        )
        connection.executemany(
            "INSERT INTO predictions VALUES (?, ?, ?, ?)",
            [
                (1, 1, "1,2,3,8,9,10", "2002-12-07 10:59:59"),
                (2, 1, "10,9,8,3,2,1", "2002-12-06 10:00:00"),
                (3, 1, "1,2,3,4,5,6", "2002-12-07 11:00:00"),
                (4, 2, "1,2,3,4,5,6", "2002-12-07 10:00:00"),
                (5, 1, "1,1,1,1,1,1", "2002-12-06 10:00:00"),
            ],
        )
        # Deliberately wrong cached result must never determine the new report.
        connection.execute("INSERT INTO prediction_results VALUES (1, 1, 1, 6, 1, 2000000000, 0)")
    with sqlite3.connect(draw_path) as connection:
        connection.execute(
            "CREATE TABLE lotto_numbers (round INTEGER PRIMARY KEY, numbers TEXT, draw_date TEXT, bonus_number INTEGER)"
        )
        connection.execute("INSERT INTO lotto_numbers VALUES (1, '1,2,3,4,5,6', '2002-12-07', 7)")
    before = {path: path.read_bytes() for path in (prediction_path, draw_path)}
    result = audit_prediction_database(str(prediction_path), str(draw_path), simulations=20, seed=5)
    assert result["ticket_count"] == 1
    assert result["rank_counts"] == {"5": 1}
    assert result["eligibility"]["excluded_counts"] == {
        "after_cutoff": 1,
        "invalid_numbers": 1,
        "duplicate_combination": 1,
    }
    assert result["eligibility"]["pending_records"] == 1
    assert {path: path.read_bytes() for path in before} == before
