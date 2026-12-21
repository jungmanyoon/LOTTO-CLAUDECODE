"""Run the production joint policy against a fixed snapshot in an isolated directory."""

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.historical_filter_policy import HistoricalFilterPolicy, _write_json
from src.core.extremeness_scorer import ExtremenessScorer
from src.backtesting.historical_blind_replay import HistoryView, _snapshot


def audit(snapshot, output_dir, config_path, cutoff=None, full_space=False):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = _snapshot(Path(snapshot).read_bytes())
    if cutoff is not None:
        records = [record for record in records if record["round"] <= cutoff]
    if not records:
        raise ValueError("No observations at the requested cutoff")
    history = HistoryView(records, records[-1]["round"] + 1)
    engine = HistoricalFilterPolicy(history, config_path, output / "policy_cache")
    started = time.perf_counter()
    policy = engine.ensure(train_until=records[-1]["round"])
    _write_json(output / "policy.json", policy)
    summary = {
        "cutoff": records[-1]["round"],
        "history_count": len(records),
        "snapshot_sha256": hashlib.sha256(Path(snapshot).read_bytes()).hexdigest(),
        "fingerprint": policy["fingerprint"],
        "status": policy["status"],
        "validation": policy.get("validation", []),
        "exact_pools": {},
        "interpretation": "Chronological replay of previously inspected data; not an untouched new blind experiment.",
    }
    if full_space:
        combos = ExtremenessScorer.all_combinations()
        for name, rules in {"active": policy["rules"], **policy.get("proposals", {})}.items():
            indices, diagnostics = engine.filter_pool(combos, {**policy, "rules": rules})
            summary["exact_pools"][name] = {
                "input": len(combos),
                "retained": len(indices),
                "removed": diagnostics["pattern_rejected"],
            }
            _write_json(output / f"pool_{name}.json", diagnostics)
            with (output / f"rules_{name}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "family",
                        "condition",
                        "historical_occurrences",
                        "opportunities",
                        "occurrence_percent",
                        "raw_removed",
                        "marginal_removed",
                        "remaining",
                    ]
                )
                remaining = len(combos)
                for rule in diagnostics["rules"]:
                    remaining -= rule["marginal_removed_count"]
                    writer.writerow(
                        [
                            rule["family"],
                            json.dumps(rule["clauses"], ensure_ascii=False),
                            rule["training_occurrences"],
                            rule["training_opportunities"],
                            100 * rule["occurrence_rate"],
                            rule["raw_removed_count"],
                            rule["marginal_removed_count"],
                            remaining,
                        ]
                    )
            logging.info(
                "[전수 후보] %s: %s -> %s (제거 %s)",
                name,
                f"{len(combos):,}",
                f"{len(indices):,}",
                f"{diagnostics['pattern_rejected']:,}",
            )
    summary["elapsed_seconds"] = time.perf_counter() - started
    _write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/historical_filter_policy.yaml")
    parser.add_argument("--cutoff", type=int)
    parser.add_argument("--full-space", action="store_true")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(output / "run.log", encoding="utf-8")],
    )
    result = audit(args.snapshot, output, args.config, args.cutoff, args.full_space)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
