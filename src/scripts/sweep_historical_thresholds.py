"""Replay every frozen threshold candidate with shared exact selection work.

Generation receives only earlier draw histories. Grading starts after all frame
artifacts have been serialized. This expands a previously inspected historical
comparison and never installs the retrospectively best setting in production.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import platform
import time

import numpy as np
import yaml

from src.backtesting.historical_blind_replay import CODE_FILES, HistoryView, _snapshot
from src.backtesting.threshold_sweep import build_policies, generate_frame, grade_frame
from src.core.automatic_thresholds import family_activation_ticks
from src.core.historical_filter_policy import _write_json


ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()


def checksum(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_checksums():
    files = sorted(
        set(CODE_FILES) | {"src/backtesting/threshold_sweep.py", "src/scripts/sweep_historical_thresholds.py"}
    )
    return {name: file_checksum(ROOT / name) for name in files}


def assert_frozen(manifest, output):
    if source_checksums() != manifest["source_sha256"]:
        raise RuntimeError("Sweep source changed after generation started")
    for name, digest in manifest["frozen_files"].items():
        if file_checksum(output / name) != digest:
            raise RuntimeError(f"Sweep frozen input changed: {name}")


def exact_pool_counts(rows, config, policies, output):
    """One full-universe traversal measures all common cutoffs and four vectors."""
    from src.core.automatic_thresholds import _activation, _candidate_values, _space
    from src.core.extremeness_scorer import ExtremenessScorer
    from src.core.occurrence_exclusion_policy import _observations

    started = time.perf_counter()
    observed = _observations(rows, config["occurrence-pattern-source"])
    space = _space(*observed, config)
    maximum = int(round(config["auto-max-percent"] / config["auto-step-percent"]))
    hist = np.zeros(maximum + 2, dtype=np.int64)
    family_policies = [p for p in policies if p["style"] == "per_family"]
    individual = {p["id"]: 0 for p in family_policies}
    combos = ExtremenessScorer.all_combinations()
    for start in range(0, len(combos), 100000):
        batch = combos[start : start + 100000]
        values, known = _candidate_values(batch, space)
        ticks = _activation(values, known, space)
        hist += np.bincount(ticks.min(axis=0), minlength=len(hist))
        for policy in family_policies:
            threshold = np.asarray(policy["threshold_ticks"], dtype=np.uint16)
            individual[policy["id"]] += int(np.all(ticks > threshold[:, None], axis=0).sum())
        if start % 1000000 == 0:
            LOGGER.info("[전수 공유 계산] %s / %s 조합", min(start + len(batch), len(combos)), len(combos))
    common = len(combos) - np.cumsum(hist)[: maximum + 1]
    result = {
        "complete": True,
        "target_round": rows[-1][0] + 1,
        "train_until": rows[-1][0],
        "total_combinations": len(combos),
        "common": [
            {"cutoff_percent": round(t * config["auto-step-percent"], 10), "retained": int(n)}
            for t, n in enumerate(common)
        ],
        "per_family": individual,
        "elapsed_seconds": time.perf_counter() - started,
        "scope": "Exact counts at this single historical prediction context, shared across ranking modes",
    }
    _write_json(output / "exact_pool_counts.json", result)
    return result


def run(reference_root, output_dir, include_full_space=True):
    started = time.perf_counter()
    reference, output = Path(reference_root).resolve(), Path(output_dir).resolve()
    if (output / "manifest.json").exists():
        raise FileExistsError("Sweep already started; choose another output directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "folds").mkdir(exist_ok=True)
    snapshot_bytes = (reference / "replay/draws.snapshot.json").read_bytes()
    optimization_bytes = (reference / "calibration/optimization.json").read_bytes()
    config_bytes = (reference / "calibration/selected.yaml").read_bytes()
    records = _snapshot(snapshot_bytes)
    optimization = json.loads(optimization_bytes)
    config = yaml.safe_load(config_bytes)
    if optimization["train_until"] != 1206 or config["calibration-train-until"] != 1206:
        raise ValueError("This comparison requires the previously frozen 1206 calibration")
    policies = build_policies(optimization, config)
    frozen = {
        "draws.snapshot.json": snapshot_bytes,
        "optimization.snapshot.json": optimization_bytes,
        "config.snapshot.yaml": config_bytes,
    }
    for name, contents in frozen.items():
        (output / name).write_bytes(contents)
    targets = list(range(1207, 1237))
    before = file_checksum(ROOT / "data/lotto_numbers.db")
    manifest = {
        "schema_version": 1,
        "target_rounds": targets,
        "config": config,
        "policies": policies,
        "source_sha256": source_checksums(),
        "frozen_files": {n: file_checksum(output / n) for n in frozen},
        "snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
        "calibration_sha256": hashlib.sha256(optimization_bytes).hexdigest(),
        "seed": config["auto-seed"],
        "tickets": config["auto-tickets"],
        "candidate_count": config["auto-candidate-count"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "generation_uses_target_labels": False,
        "interpretation": "Retrospective comparison on previously inspected targets; no production policy promotion",
        "sample_feasibility": "Insufficient reservoir is not proof of an insufficient full-universe pool",
    }
    manifest_hash = checksum(manifest)
    _write_json(output / "manifest.json", manifest)
    fold_records = []
    for number in targets:
        prior = [row for row in records if row["round"] < number]
        history = HistoryView(prior, number)
        frame_started = time.perf_counter()
        arrays, metadata = generate_frame(history.get_all_numbers(), number, policies, config)
        array_path = output / "folds" / f"{number}.npz"
        np.savez_compressed(array_path, **arrays)
        metadata.update(array_sha256=file_checksum(array_path), manifest_sha256=manifest_hash)
        metadata["metadata_sha256"] = checksum(metadata)
        _write_json(output / "folds" / f"{number}.json", metadata)
        fold_records.append(
            {"round": number, "array_sha256": metadata["array_sha256"], "metadata_sha256": metadata["metadata_sha256"]}
        )
        assert_frozen(manifest, output)
        LOGGER.info(
            "[공유 재생 생성] %s회 완료 (%s/30), %.2f초, 정책 %s개 × 요청 %s세트",
            number,
            len(fold_records),
            time.perf_counter() - frame_started,
            len(policies),
            config["auto-tickets"],
        )
    after = file_checksum(ROOT / "data/lotto_numbers.db")
    if after != before:
        raise RuntimeError("Operational draw database changed during generation")
    generation_seconds = time.perf_counter() - started
    _write_json(
        output / "generation_summary.json",
        {
            "complete": True,
            "completed_rounds": len(fold_records),
            "manifest_sha256": manifest_hash,
            "folds": fold_records,
            "database_before_sha256": before,
            "database_after_sha256": after,
            "elapsed_seconds": generation_seconds,
        },
    )
    # All 30 prediction frames are now immutable on disk. Targets enter here.
    assert_frozen(manifest, output)
    grade_started = time.perf_counter()
    by_round = {row["round"]: row for row in records}
    summary = [
        {
            "id": p["id"],
            "mode": p["mode"],
            "style": p["style"],
            "cutoff_percent": p["cutoff_percent"],
            "family_overrides": p["family_overrides"],
            "tickets": 0,
            "any_prizes": 0,
            "four_plus_prizes": 0,
            "fifth_prizes": 0,
            "rank_counts": {str(i): 0 for i in range(1, 6)},
            "full_budget_rounds": 0,
            "insufficient_rounds": [],
            "tested_rounds": 0,
            "winning_combinations_retained": 0,
            "winning_rounds": 0,
            "sample_survivors_sum": 0,
        }
        for p in policies
    ]
    graded_rounds = []
    for number in targets:
        metadata = json.loads((output / "folds" / f"{number}.json").read_text(encoding="utf-8"))
        frozen_fold = next(f for f in fold_records if f["round"] == number)
        content = {key: value for key, value in metadata.items() if key != "metadata_sha256"}
        if (
            checksum(content) != frozen_fold["metadata_sha256"]
            or metadata.get("metadata_sha256") != frozen_fold["metadata_sha256"]
            or metadata.get("manifest_sha256") != manifest_hash
            or metadata.get("array_sha256") != frozen_fold["array_sha256"]
            or file_checksum(output / "folds" / f"{number}.npz") != frozen_fold["array_sha256"]
        ):
            raise RuntimeError("Prediction artifact changed before grading")
        with np.load(output / "folds" / f"{number}.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        grades = grade_frame(arrays, metadata, by_round[number])
        prior = HistoryView([r for r in records if r["round"] < number], number).get_all_numbers()
        _, winner = family_activation_ticks(np.asarray([by_round[number]["numbers"]], dtype=np.uint8), prior, config)
        preserved = np.all(winner[:, 0] > arrays["threshold_ticks"], axis=1)
        for i, (total, grade) in enumerate(zip(summary, grades)):
            actual = grade if grade["full_budget"] else grade["partial_stats"]
            total["tickets"] += grade["tickets"]
            for key in ("any_prizes", "four_plus_prizes", "fifth_prizes"):
                total[key] += actual[key]
            for rank in total["rank_counts"]:
                total["rank_counts"][rank] += actual["rank_counts"][rank]
            total["tested_rounds"] += 1
            total["full_budget_rounds"] += int(grade["full_budget"])
            total["winning_rounds"] += int(actual["any_prizes"] > 0)
            total["sample_survivors_sum"] += int(arrays["reservoir_survivors"][i])
            total["winning_combinations_retained"] += int(preserved[i])
            grade["winning_combination_retained"] = bool(preserved[i])
            if not grade["full_budget"]:
                total["insufficient_rounds"].append(number)
        graded_rounds.append({"round": number, "policies": grades})
    for total in summary:
        total["full_budget"] = total["full_budget_rounds"] == len(targets)
        total["partial_only"] = not total["full_budget"]
        total["any_prize_percent"] = 100 * total["any_prizes"] / total["tickets"] if total["full_budget"] else None
        total["four_plus_percent"] = (
            100 * total["four_plus_prizes"] / total["tickets"] if total["full_budget"] else None
        )
        total["mean_sample_survivors"] = total["sample_survivors_sum"] / len(targets)
    result = {
        "complete": True,
        "manifest_sha256": manifest_hash,
        "summary": summary,
        "rounds": graded_rounds,
        "generation_seconds": generation_seconds,
        "grading_seconds": time.perf_counter() - grade_started,
        "scope": manifest["interpretation"],
        "operational_configuration_changed": False,
    }
    _write_json(output / "evaluation.json", result)
    if include_full_space:
        prior = HistoryView([r for r in records if r["round"] < targets[-1]], targets[-1]).get_all_numbers()
        exact_pool_counts(prior, config, policies, output)
    assert_frozen(manifest, output)
    LOGGER.info(
        "[전체 비교 완료] 생성 %.2f초, 채점 %.2f초, 1000세트 유지 가능한 설정 %s/%s",
        generation_seconds,
        result["grading_seconds"],
        sum(r["full_budget"] for r in summary),
        len(summary),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", default="reports/automatic_thresholds_20260905")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-full-space", action="store_true")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output / "sweep.log", encoding="utf-8"), logging.StreamHandler()],
    )
    run(args.reference_root, output, not args.skip_full_space)


if __name__ == "__main__":
    main()
