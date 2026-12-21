"""Run an offline, read-only audit: python -m src.scripts.audit_prediction_performance."""

import argparse
import json
from pathlib import Path

from src.backtesting.prediction_audit import audit_prediction_database


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-db", default="data/predictions/predictions.db")
    parser.add_argument("--lotto-db", default="data/lotto_numbers.db")
    parser.add_argument("--simulations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--output", default="reports/prediction_performance_audit.json")
    args = parser.parse_args()
    if args.simulations < 1:
        parser.error("--simulations must be positive")
    destination = Path(args.output).resolve()
    if destination in (Path(args.predictions_db).resolve(), Path(args.lotto_db).resolve()):
        parser.error("--output must not overwrite an input database")
    report = audit_prediction_database(args.predictions_db, args.lotto_db, args.simulations, args.seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["available"]:
        print(f"Eligible: {report['ticket_count']} tickets across {report['round_count']} draws")
        print(f"Fifth prizes per 100: {report['fifth_per100']:.4f} (random: {100 * report['baseline']['5']:.4f})")
        print(
            f"Any prizes per 100: {report['any_prize_per100']:.4f} "
            f"(random: {100 * report['baseline']['any_prize']:.4f})"
        )
        reference = report["random_reference"]["any_prizes"]
        print(f"Random-draw 95% count interval: {reference['random_95pct_interval']}")
        print(f"Conditional upper-tail fraction: {reference['upper_tail_fraction']:.4f}")
        print("Historical comparison only; this does not establish future predictive advantage.")
    else:
        print("No eligible predictions to audit.")
    print(f"Exclusions: {report['eligibility']['excluded_counts']}")
    print(f"Report: {destination}")


if __name__ == "__main__":
    main()
