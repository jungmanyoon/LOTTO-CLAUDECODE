"""Verify completed frozen replay artifacts, then grade every target round."""

import argparse
import hashlib
import json
from pathlib import Path

from src.backtesting.blind_replay_evaluation import evaluate_frozen_records, write_evaluation_report
from src.backtesting.historical_blind_replay import load_completed_replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--simulations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260905)
    args = parser.parse_args()
    records, snapshot = load_completed_replay(args.replay_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plan = {
        "primary_metric": "any_prizes_per_fixed_ticket_budget",
        "secondary_metrics": ["winning_rounds", "all_prize_ranks", "mean_best_match", "filter_preservation"],
        "seed": args.seed,
        "simulations": args.simulations,
        "replay_manifest_sha256": records[0]["manifest_sha256"],
        "fold_record_sha256": {str(record["round"]): record["record_sha256"] for record in records},
        "grader_sha256": hashlib.sha256(
            (Path(__file__).parents[1] / "backtesting" / "blind_replay_evaluation.py").read_bytes()
        ).hexdigest(),
    }
    plan_path = output / "evaluation_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise RuntimeError("Existing grading plan differs; use a separate explicitly labeled experiment")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    result = evaluate_frozen_records(
        records, snapshot, simulations=args.simulations, seed=args.seed, baseline_root=args.replay_dir
    )
    result["evaluation_plan"] = plan
    write_evaluation_report(result, output)
    print(
        json.dumps({"strategies": result["strategies"], "filter_preservation": result["filter_preservation"]}, indent=2)
    )
    print(f"Report: {output.resolve() / 'REPORT.md'}")


if __name__ == "__main__":
    main()
