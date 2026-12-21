"""Read-only prize audit against random draws, preserving each issued portfolio.

Tickets for the same draw are dependent. Simulate one winning draw per portfolio,
not independent Bernoulli outcomes per ticket. This is a conditional reference
for the recorded portfolios, not proof of prospective skill: later portfolios
may have been adapted after observing earlier outcomes.
"""

import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np


def theoretical_prize_probabilities() -> Dict[str, float]:
    """Exact probabilities for a single 6/45 ticket (mutually exclusive ranks)."""
    total = math.comb(45, 6)
    counts = {"1": 1, "2": 6, "3": 6 * 38, "4": math.comb(6, 4) * math.comb(39, 2)}
    counts["5"] = math.comb(6, 3) * math.comb(39, 3)
    probabilities = {rank: count / total for rank, count in counts.items()}
    probabilities["any_prize"] = sum(probabilities.values())
    probabilities["four_plus"] = sum(probabilities[str(rank)] for rank in range(1, 5))
    return probabilities


def _numbers(values: Sequence[int]) -> np.ndarray:
    numbers = np.asarray(values)
    if (
        numbers.shape != (6,)
        or not np.issubdtype(numbers.dtype, np.integer)
        or np.any(numbers < 1)
        or np.any(numbers > 45)
        or len(np.unique(numbers)) != 6
    ):
        raise ValueError("Each draw and ticket must contain six distinct integers in 1..45")
    return numbers.astype(np.int16)


def audit_portfolios(portfolios: Sequence[Mapping], simulations: int = 20000, seed: int = 20260905) -> dict:
    """Recompute observed ranks and a fixed-portfolio random-draw reference.

    Each mapping has round, tickets, winning_numbers, and bonus_number. Exactly
    one independent simulated winning draw is shared by all tickets in a round.
    Duplicate tickets are retained here (if supplied) because they share outcomes.
    The database loader separately deduplicates issued combinations, not purchases.
    """
    if isinstance(simulations, bool) or not isinstance(simulations, int) or simulations < 1:
        raise ValueError("simulations must be a positive integer")
    if len({int(p["round"]) for p in portfolios}) != len(portfolios):
        raise ValueError("Group all tickets for a round in one portfolio")
    baseline = theoretical_prize_probabilities()
    if not portfolios:
        return {"available": False, "reason": "no_eligible_predictions", "baseline": baseline}

    rng = np.random.default_rng(seed)
    keys = ("fifth_prizes", "any_prizes", "four_plus_prizes", "winning_rounds")
    null = {key: np.zeros(simulations, dtype=np.int64) for key in keys}
    observed = dict.fromkeys(keys, 0)
    ranks = Counter()
    rounds = []
    total_tickets = 0
    unknown_bonus_five_matches = 0
    for portfolio in sorted(portfolios, key=lambda p: int(p["round"])):
        winning = _numbers(portfolio["winning_numbers"])
        tickets = np.asarray([_numbers(ticket) for ticket in portfolio["tickets"]], dtype=np.int16)
        if len(tickets) == 0:
            raise ValueError("Each portfolio must contain at least one ticket")
        bonus = portfolio.get("bonus_number")
        if bonus is not None and (
            isinstance(bonus, (bool, np.bool_))
            or not isinstance(bonus, (int, np.integer))
            or not 1 <= bonus <= 45
            or bonus in winning
        ):
            raise ValueError("Bonus must be an integer in 1..45 and outside the six winning numbers")
        matches = np.isin(tickets, winning).sum(axis=1)
        rank_counts = Counter()
        for ticket, matched in zip(tickets, matches):
            if matched == 6:
                rank_counts["1"] += 1
            elif matched == 5:
                if bonus is None:
                    unknown_bonus_five_matches += 1
                    rank_counts["2_or_3_unknown_bonus"] += 1
                else:
                    rank_counts["2" if int(bonus) in ticket else "3"] += 1
            elif matched == 4:
                rank_counts["4"] += 1
            elif matched == 3:
                rank_counts["5"] += 1
        ranks.update(rank_counts)
        fifth = int(np.count_nonzero(matches == 3))
        any_prize = int(np.count_nonzero(matches >= 3))
        four_plus = int(np.count_nonzero(matches >= 4))
        observed["fifth_prizes"] += fifth
        observed["any_prizes"] += any_prize
        observed["four_plus_prizes"] += four_plus
        observed["winning_rounds"] += int(any_prize > 0)
        total_tickets += len(tickets)
        rounds.append(
            {
                "round": int(portfolio["round"]),
                "tickets": len(tickets),
                "rank_counts": dict(rank_counts),
                "fifth_prizes": fifth,
                "any_prizes": any_prize,
                "fifth_per100": 100 * fifth / len(tickets),
                "any_prize_per100": 100 * any_prize / len(tickets),
            }
        )

        # Bound temporary allocations for large weekly issue volumes. Sampling
        # the six smallest iid continuous keys gives a uniform six-number set.
        batch_size = max(1, min(512, 2_000_000 // (6 * len(tickets))))
        for start in range(0, simulations, batch_size):
            end = min(start + batch_size, simulations)
            draws = np.argpartition(rng.random((end - start, 45)), 5, axis=1)[:, :6]
            membership = np.zeros((end - start, 45), dtype=np.uint8)
            np.put_along_axis(membership, draws, 1, axis=1)
            hits = membership[:, tickets - 1].sum(axis=2)
            null["fifth_prizes"][start:end] += np.count_nonzero(hits == 3, axis=1)
            null["any_prizes"][start:end] += np.count_nonzero(hits >= 3, axis=1)
            null["four_plus_prizes"][start:end] += np.count_nonzero(hits >= 4, axis=1)
            null["winning_rounds"][start:end] += (hits >= 3).any(axis=1)

    reference = {}
    for key, values in null.items():
        lower, upper = np.quantile(values, [0.025, 0.975])
        reference[key] = {
            "observed": observed[key],
            "random_mean": float(values.mean()),
            "random_95pct_interval": [float(lower), float(upper)],
            "upper_tail_fraction": float((1 + np.count_nonzero(values >= observed[key])) / (simulations + 1)),
        }
    return {
        "available": True,
        "round_count": len(rounds),
        "ticket_count": total_tickets,
        "rank_counts": dict(ranks),
        "unknown_bonus_five_matches": unknown_bonus_five_matches,
        "fifth_per100": 100 * observed["fifth_prizes"] / total_tickets,
        "any_prize_per100": 100 * observed["any_prizes"] / total_tickets,
        "any_prize_lift": observed["any_prizes"] / (total_tickets * baseline["any_prize"]),
        "baseline": baseline,
        "expected_fifth_prizes": total_tickets * baseline["5"],
        "expected_any_prizes": total_tickets * baseline["any_prize"],
        "random_reference": reference,
        "rounds": rounds,
        "simulations": simulations,
        "seed": seed,
        "interpretation": (
            "Conditional random-draw reference preserving within-round ticket overlap. "
            "The interval is a random-reference interval, not a confidence interval for forecast accuracy. "
            "Upper-tail fractions are diagnostic, not proof of future predictive skill; "
            "portfolios may adapt across rounds. Confirm any proposed strategy on untouched future draws. "
            "Issued combinations are not verified purchases or unique people."
        ),
    }


def audit_prediction_database(
    prediction_db: str, lotto_db: str, simulations: int = 20000, seed: int = 20260905
) -> dict:
    """Audit valid pre-sales-cutoff records; never trust stored ranks or mutate DBs."""
    from src.core.prediction_eligibility import load_eligible_predictions

    with sqlite3.connect(Path(lotto_db).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        draw_rows = connection.execute("SELECT round, numbers, draw_date, bonus_number FROM lotto_numbers").fetchall()
    draws = {
        int(rnd): {"winning_numbers": [int(n) for n in numbers.split(",")], "bonus_number": bonus, "date": date}
        for rnd, numbers, date, bonus in draw_rows
    }
    eligibility = load_eligible_predictions(prediction_db, {rnd: draw["date"] for rnd, draw in draws.items()})
    grouped = defaultdict(list)
    seen = set()
    exclusions = Counter(record["eligibility"] for record in eligibility["excluded"])
    for record in eligibility["eligible"]:
        try:
            numbers = tuple(sorted(_numbers(record["numbers"]).tolist()))
        except (ValueError, TypeError):
            exclusions["invalid_numbers"] += 1
            continue
        key = (int(record["round"]), numbers)
        if key in seen:
            exclusions["duplicate_combination"] += 1
            continue
        seen.add(key)
        grouped[key[0]].append(numbers)
    portfolios: List[dict] = [
        {"round": rnd, "tickets": tickets, **draws[rnd]} for rnd, tickets in sorted(grouped.items())
    ]
    report = audit_portfolios(portfolios, simulations=simulations, seed=seed)
    report["eligibility"] = {
        "cutoff": "strictly before draw day 20:00 Asia/Seoul",
        "excluded_counts": dict(exclusions),
        "pending_records": len(eligibility["pending"]),
        "legacy_timezone": eligibility["legacy_timezone"],
    }
    report["inputs"] = {"predictions": str(prediction_db), "draws": str(lotto_db)}
    return report
