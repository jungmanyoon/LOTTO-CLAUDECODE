"""Audit occurrence exclusions over all 6/45 tickets using a fixed history snapshot."""

import argparse
import csv
import hashlib
import json
import logging
from math import comb
from numbers import Integral
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtesting.historical_blind_replay import HistoryView, _snapshot
from src.core.extremeness_scorer import ExtremenessScorer
from src.core.historical_filter_policy import HistoricalFilterPolicy, _write_json


LOGGER = logging.getLogger(__name__)
TOTAL_COMBINATIONS = comb(45, 6)
CSV_FIELDS = (
    "order",
    "id",
    "source",
    "family",
    "feature",
    "kind",
    "length",
    "active_for_prediction",
    "evidence",
    "condition",
    "historical_occurrences",
    "opportunities",
    "occurrence_percent",
    "cutoff_percent",
    "raw_removed_count",
    "overlap_with_previous_count",
    "marginal_removed_count",
    "cumulative_joint_removed_count",
    "remaining_count",
    "rule_json",
)


def _count(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _rule_rows(diagnostics, input_count, retained_count):
    """Keep raw counts separate from order-dependent additions to the union."""
    expected = {
        "input_combinations": input_count,
        "retained_combinations": retained_count,
        "pattern_rejected": input_count - retained_count,
    }
    for name, count in expected.items():
        if _count(diagnostics[name], name) != count:
            raise ValueError(f"Pool diagnostics disagree with actual {name}")
    cumulative = 0
    rows = []
    for order, rule in enumerate(diagnostics["rules"], start=1):
        raw = _count(rule["raw_removed_count"], "raw_removed_count")
        marginal = _count(rule["marginal_removed_count"], "marginal_removed_count")
        if not marginal <= raw <= input_count:
            raise ValueError("Invalid raw or marginal removal count")
        cumulative += marginal
        if cumulative > input_count:
            raise ValueError("Cumulative exclusions exceed the supplied combination pool")
        rate = rule.get("occurrence_rate")
        family = rule.get("family", "")
        family_source = family.partition(":")[0]
        source = rule.get("source", family_source if family_source in {"legacy", "extended"} else "unknown")
        rows.append(
            {
                "order": order,
                "id": rule.get("id", ""),
                "source": source,
                "family": family,
                "feature": rule.get("feature", ""),
                "kind": rule.get("kind", ""),
                "length": rule.get("length", ""),
                "active_for_prediction": rule.get("active_for_prediction", True),
                "evidence": rule.get("evidence", ""),
                "condition": json.dumps(rule.get("clauses", []), ensure_ascii=False, sort_keys=True),
                "historical_occurrences": rule.get("training_occurrences", ""),
                "opportunities": rule.get("training_opportunities", ""),
                "occurrence_percent": 100 * rate if rate is not None else "unknown",
                "cutoff_percent": rule.get("cutoff_percent", ""),
                "raw_removed_count": raw,
                "overlap_with_previous_count": raw - marginal,
                "marginal_removed_count": marginal,
                "cumulative_joint_removed_count": cumulative,
                "remaining_count": input_count - cumulative,
                "rule_json": json.dumps(rule, ensure_ascii=False, sort_keys=True, allow_nan=False),
            }
        )
    if cumulative != input_count - retained_count:
        raise ValueError("Marginal removal counts do not sum to the exact union removal count")
    return rows


def audit(snapshot, output_dir, config_path, train_until):
    """Use the requested policy unchanged; validation results never disable it here."""
    cutoff = _count(train_until, "train_until")
    if cutoff == 0:
        raise ValueError("train_until must be a positive integer")
    snapshot_path, configuration_path = Path(snapshot).resolve(), Path(config_path).resolve()
    snapshot_bytes, config_bytes = snapshot_path.read_bytes(), configuration_path.read_bytes()
    snapshot_records = _snapshot(snapshot_bytes)
    records = [row for row in snapshot_records if row["round"] <= cutoff]
    if not records or records[-1]["round"] != cutoff:
        raise ValueError("The requested train_until round must exist in the snapshot")
    history = HistoryView(records, cutoff + 1)
    output = Path(output_dir).resolve()
    artifacts = (
        "policy.json",
        "pool.json",
        "summary.json",
        "rules.csv",
        "history.snapshot.json",
        "config.snapshot.yaml",
    )
    if any((output / name).exists() for name in artifacts):
        raise FileExistsError("Audit artifacts already exist; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    frozen_config = output / "config.snapshot.yaml"
    frozen_config.write_bytes(config_bytes)
    _write_json(output / "history.snapshot.json", records)
    summary = {
        "complete": False,
        "train_until": cutoff,
        "prediction_round": cutoff + 1,
        "history_count": len(records),
        "history_first_round": records[0]["round"],
        "snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
        "history_sha256": hashlib.sha256((output / "history.snapshot.json").read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "source_snapshot": str(snapshot_path),
        "source_config": str(configuration_path),
        "interpretation": (
            "Exact candidate exclusion audit using only draws through train_until. "
            "Historical occurrence and validation statistics do not establish a winning-probability advantage. "
            "The active policy is applied without an audit-side validation veto."
        ),
    }
    _write_json(output / "summary.json", summary)
    started = time.perf_counter()
    LOGGER.info("[출현 제외 전수 감사] 학습 %s회까지, %s개 회차, 다음 회차 %s", cutoff, len(records), cutoff + 1)
    engine = HistoricalFilterPolicy(history, frozen_config, output / "policy_cache")
    policy = engine.ensure(train_until=cutoff)
    if policy.get("strategy") != "occurrence_exclusion":
        raise ValueError("This audit requires the occurrence_exclusion policy strategy")
    if policy.get("train_until") != cutoff or policy.get("prediction_round", cutoff + 1) != cutoff + 1:
        raise ValueError("Policy training/prediction cutoff disagrees with the requested history")
    _write_json(output / "policy.json", policy)
    active_rule_count = sum(bool(rule.get("active_for_prediction", True)) for rule in policy["rules"])
    LOGGER.info(
        "[정책] 상태 %s, 선택 규칙 %s개, 현재 문맥 적용 %s개",
        policy.get("status"),
        len(policy["rules"]),
        active_rule_count,
    )
    pool_started = time.perf_counter()
    combos = ExtremenessScorer.all_combinations()
    if combos.shape != (TOTAL_COMBINATIONS, 6):
        raise ValueError("The audit requires the complete C(45,6) combination pool")
    LOGGER.info("[전수 후보 생성] %s개", f"{len(combos):,}")
    indices, diagnostics = engine.filter_pool(combos, policy)
    if len(indices) > len(combos):
        raise ValueError("Retained combination count exceeds the input pool")
    if len(diagnostics["rules"]) != len(policy["rules"]):
        raise ValueError("Pool diagnostics do not account for every active policy rule")
    rows = _rule_rows(diagnostics, len(combos), len(indices))
    _write_json(output / "pool.json", diagnostics)
    with (output / "rules.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        LOGGER.info(
            "[규칙 %s] %s/%s: 개별 제거 %s, 추가 제거 %s, 누적 합집합 제거 %s, 잔존 %s",
            row["order"],
            row["source"],
            row["family"],
            f"{row['raw_removed_count']:,}",
            f"{row['marginal_removed_count']:,}",
            f"{row['cumulative_joint_removed_count']:,}",
            f"{row['remaining_count']:,}",
        )
    removed = len(combos) - len(indices)
    summary.update(
        complete=True,
        fingerprint=policy["fingerprint"],
        strategy=policy["strategy"],
        status=policy.get("status"),
        selected_rule_count=len(policy["rules"]),
        active_rule_count=active_rule_count,
        input_combinations=len(combos),
        retained_combinations=len(indices),
        joint_removed_count=removed,
        raw_removed_count_sum=sum(row["raw_removed_count"] for row in rows),
        marginal_removed_count_sum=sum(row["marginal_removed_count"] for row in rows),
        removal_percent=100 * removed / len(combos),
        historical_statistics=policy.get("combined", {}),
        validation=policy.get("validation", []),
        search=policy.get("search", {}),
        full_space_elapsed_seconds=time.perf_counter() - pool_started,
        elapsed_seconds=time.perf_counter() - started,
        count_note=(
            "Raw counts overlap. Marginal counts depend on rule order and sum to the exact joint removal count."
        ),
    )
    _write_json(output / "summary.json", summary)
    LOGGER.info(
        "[전수 결과] 전체 %s -> 잔존 %s, 합집합 제거 %s (%.6f%%)",
        f"{len(combos):,}",
        f"{len(indices):,}",
        f"{removed:,}",
        summary["removal_percent"],
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, help="Fixed JSON draw snapshot; no operational database is opened")
    parser.add_argument("--config", required=True, help="YAML configuration selecting occurrence_exclusion")
    parser.add_argument(
        "--train-until", required=True, type=int, help="Last completed draw included in policy learning"
    )
    parser.add_argument("--output-dir", required=True, help="Isolated output directory without prior audit artifacts")
    args = parser.parse_args(argv)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(output / "run.log", encoding="utf-8")],
        force=True,
    )
    try:
        result = audit(args.snapshot, output, args.config, args.train_until)
    except Exception:
        LOGGER.exception("[출현 제외 전수 감사 실패] 완료된 전수 결과를 생성하지 못했습니다")
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
