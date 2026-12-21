"""Generate chronological blind replay artifacts; grading is a separate later step."""

import argparse
import json
import logging
from pathlib import Path
import sys


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtesting.historical_blind_replay import generate_blind_replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, help="Read-only JSON list of official draw records")
    parser.add_argument("--output-dir", required=True, help="Isolated replay artifacts and temporary caches")
    parser.add_argument("--config", default="configs/historical_filter_policy.yaml")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--start-round", type=int)
    parser.add_argument("--end-round", type=int)
    parser.add_argument("--tickets", type=int, default=5, help="Distinct tickets per draw, 1..1000")
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--baseline-repetitions", type=int, default=1000)
    parser.add_argument("--minimum-history", type=int)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = generate_blind_replay(
        args.snapshot,
        args.output_dir,
        args.config,
        rounds=args.rounds,
        start_round=args.start_round,
        end_round=args.end_round,
        tickets=args.tickets,
        seed=args.seed,
        baseline_repetitions=args.baseline_repetitions,
        minimum_history=args.minimum_history,
        workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
