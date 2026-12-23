"""Select and freeze empirical thresholds using only a requested history prefix."""

import argparse
import hashlib
import logging
from pathlib import Path
import sys

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtesting.historical_blind_replay import HistoryView, _snapshot
from src.core.automatic_thresholds import optimize_thresholds
from src.core.historical_filter_policy import HistoricalFilterPolicy, _write_json


def calibrate(snapshot, config_path, output_dir, train_until):
    output = Path(output_dir).resolve()
    if (output / "plan.json").exists():
        raise FileExistsError("Calibration already started; use a new directory")
    output.mkdir(parents=True, exist_ok=True)
    snapshot_path = Path(snapshot).resolve()
    raw = snapshot_path.read_bytes()
    records = [r for r in _snapshot(raw) if r["round"] <= train_until]
    if not records or records[-1]["round"] != train_until:
        raise ValueError("Requested training cutoff must exist in the snapshot")
    history = HistoryView(records, train_until + 1)
    config = HistoricalFilterPolicy(history, config_path, output / "cache")._config()
    source_root = Path(__file__).resolve().parents[1]
    source_files = [
        "core/automatic_thresholds.py",
        "ml/causal_number_model.py",
        "ml/__init__.py",
        "core/occurrence_exclusion_policy.py",
        "core/occurrence_patterns.py",
        "core/legacy_occurrence_patterns.py",
        "core/historical_filter_features.py",
        "core/extremeness_scorer.py",
        "core/historical_match.py",
    ]
    sources = {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest() for name in source_files}
    plan = {
        "train_until": train_until,
        "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
        "configuration": config,
        "source_sha256": sources,
        "outer_test": {
            "start_round": train_until + 1,
            "end_round": train_until + 30,
            "tickets_per_round": config["auto-tickets"],
        },
        "selection": "60 tuning targets then 30 selection targets; only earlier prefix for each target",
        "comparison": "literal0/common/per_family x uniform/bayesian/ml/blend; no OFF candidate",
        "primary_metric": config["auto-metric"],
        "interpretation": (
            "Best among tested policies; outer targets previously examined, historical replay not prospective"
        ),
    }
    _write_json(output / "plan.json", plan)
    _write_json(output / "history.snapshot.json", records)
    result = optimize_thresholds(history.get_all_numbers(), config)
    if any(hashlib.sha256((source_root / name).read_bytes()).hexdigest() != value for name, value in sources.items()):
        raise RuntimeError("Calibration source changed during execution")
    _write_json(output / "optimization.json", result)
    frozen = {
        **config,
        "automatic-thresholds": False,
        "candidate-selection": "calibrated",
        "calibrated-selection-mode": result["selection_mode"],
        "calibration-train-until": train_until,
        "occurrence-cutoff-percent": result["cutoff_percent"],
        "occurrence-family-overrides": result["family_overrides"],
    }
    (output / "selected.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False, allow_unicode=True), encoding="utf-8")
    logger = logging.getLogger(__name__)
    logger.info(
        "[최종 선택] %s / %s / 공통 %.1f%%", result["selected_style"], result["selection_mode"], result["cutoff_percent"]
    )
    for name, value in result["all_family_thresholds"].items():
        logger.info("[최종 계열 임계값] %s = %.1f%%", name, value)
    for candidate in result["candidates"]:
        logger.info(
            "[후보 성적] %s / %s / 튜닝 %s / 선택 %s",
            candidate["selection_mode"],
            candidate["selected_style"],
            candidate["tuning"],
            candidate["validation"],
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--config", default="configs/historical_filter_policy.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-until", required=True, type=int)
    args = parser.parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(Path(args.output_dir) / "calibration.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    calibrate(args.snapshot, args.config, args.output_dir, args.train_until)


if __name__ == "__main__":
    main()
