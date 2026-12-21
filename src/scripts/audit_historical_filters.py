"""Inspect per-filter learning; add --full-scan for exact all-combination removal counts."""

import argparse
import json
from pathlib import Path
import sqlite3

from src.core.historical_filter_policy import HistoricalFilterPolicy


class ReadOnlyDrawHistory:
    def __init__(self, path):
        self.path = Path(path).resolve()

    def get_all_numbers(self):
        with sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True) as connection:
            return connection.execute("SELECT round, numbers, draw_date FROM lotto_numbers ORDER BY round").fetchall()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lotto-db", default="data/lotto_numbers.db")
    parser.add_argument("--config", default="configs/historical_filter_policy.yaml")
    parser.add_argument("--train-until", type=int)
    parser.add_argument("--full-scan", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output", default="reports/historical_filter_audit.json")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output in (Path(args.lotto_db).resolve(), Path(args.config).resolve()):
        parser.error("--output must not overwrite an input file")
    engine = HistoricalFilterPolicy(ReadOnlyDrawHistory(args.lotto_db), config_path=args.config)
    policy = engine.ensure(train_until=args.train_until, force=args.force)
    result = {"policy": policy}
    print(f"History through {policy['train_until']}: {policy['history_count']} draws; status={policy['status']}")
    print(f"Active rules: {len(policy['rules'])}; combined screening: {policy.get('combined', {})}")
    if args.full_scan:
        from src.core.extremeness_scorer import ExtremenessScorer

        combos = ExtremenessScorer.all_combinations()
        _, diagnostics = engine.filter_pool(combos, policy)
        result["exact_pool"] = diagnostics
        print(
            f"Full pool: {len(combos):,}; removed: {diagnostics['pattern_rejected']:,}; "
            f"retained: {diagnostics['retained_combinations']:,}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
