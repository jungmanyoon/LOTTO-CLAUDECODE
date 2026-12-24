"""Generate frozen chronological replay predictions without grading held-out labels."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
import hashlib
import json
from numbers import Integral
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = (
    "src/backtesting/historical_blind_replay.py",
    "src/backtesting/replay_baselines.py",
    "src/core/historical_pool_predictor.py",
    "src/core/historical_filter_policy.py",
    "src/core/historical_filter_features.py",
    "src/core/historical_pattern_discovery.py",
    "src/core/joint_occurrence_policy.py",
    "src/core/occurrence_patterns.py",
    "src/core/occurrence_exclusion_policy.py",
    "src/core/automatic_thresholds.py",
    "src/core/legacy_occurrence_patterns.py",
    "src/core/historical_match.py",
    "src/core/extremeness_pool_predictor.py",
    "src/core/extremeness_scorer.py",
    "src/core/stage_rules.py",
    "src/core/rare_patterns.py",
    "src/core/fast.py",
    "src/core/tail_probability_scorer.py",
    "src/core/diversity_selector.py",
    "src/core/prize_probability.py",
    "src/ml/causal_number_model.py",
    "src/ml/__init__.py",
)


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _code_hashes():
    return {name: _digest((PROJECT_ROOT / name).read_bytes()) for name in CODE_FILES}


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_json_bytes(value))
            stream.write(b"\n")
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _ticket(values):
    if not isinstance(values, (list, tuple)) or len(values) != 6:
        raise ValueError("A ticket must contain six distinct integer numbers")
    if any(isinstance(number, bool) or not isinstance(number, Integral) or not 1 <= number <= 45 for number in values):
        raise ValueError("Ticket numbers must be integers in 1..45")
    if len(set(values)) != 6:
        raise ValueError("A ticket must contain six distinct numbers")
    return sorted(int(number) for number in values)


def _snapshot(raw):
    records = json.loads(raw)
    if not isinstance(records, list) or not records:
        raise ValueError("Snapshot must be a nonempty JSON list of draw records")
    normalized = []
    for row in records:
        number = _integer(row["round"], "round")
        numbers = _ticket(row["numbers"])
        bonus = row.get("bonus_number")
        if bonus is not None:
            bonus = _integer(bonus, "bonus_number")
            if bonus > 45 or bonus in numbers:
                raise ValueError("Bonus number must be outside the winning six numbers and within 1..45")
        draw_date = str(row["draw_date"])
        date.fromisoformat(draw_date)
        normalized.append({"round": number, "numbers": numbers, "bonus_number": bonus, "draw_date": draw_date})
    normalized.sort(key=lambda row: row["round"])
    if any(second["round"] != first["round"] + 1 for first, second in zip(normalized, normalized[1:])):
        raise ValueError("Snapshot draw rounds must be unique and contiguous")
    return normalized


class HistoryView:
    """Expose only completed earlier draws to the real production predictor."""

    def __init__(self, records, target_round):
        if not records or max(row["round"] for row in records) >= target_round:
            raise ValueError("History must be nonempty and strictly earlier than the target draw")
        self._records = tuple((row["round"], ",".join(map(str, row["numbers"])), row["draw_date"]) for row in records)

    def get_all_numbers(self):
        return list(self._records)

    def get_last_round(self):
        return self._records[-1][0]

    def get_latest_round(self):
        return self.get_last_round()


def _derived_seed(seed, round_num, arm):
    return int.from_bytes(hashlib.sha256(f"{seed}:{round_num}:{arm}".encode()).digest()[:8], "big")


def _whole_space_batch(rng, tickets):
    batch, seen = [], set()
    while len(batch) < tickets:
        ticket = tuple(sorted((rng.choice(45, 6, replace=False) + 1).tolist()))
        if ticket not in seen:
            seen.add(ticket)
            batch.append(list(ticket))
    return batch


def _validate_batch(batch, tickets):
    if not isinstance(batch, list) or len(batch) != tickets:
        raise ValueError("Incomplete baseline/prediction ticket batch")
    canonical = [_ticket(ticket) for ticket in batch]
    if len({tuple(ticket) for ticket in canonical}) != tickets:
        raise ValueError("Duplicate tickets within a fixed-budget batch")


def _internal_candidate_selection(predictions, task, policy):
    """Retain and verify internally fitted signals separately from external ML."""
    selections = [(prediction.get("characteristics") or {}).get("calibrated_selection") for prediction in predictions]
    reported = [selection for selection in selections if selection is not None]
    required = (policy.get("candidate_selection") or {}).get("method") == "calibrated" or any(
        str(prediction.get("source", "")).startswith("HistoricalFilter-Calibrated-") for prediction in predictions
    )
    if not reported:
        if required:
            raise ValueError("Calibrated predictions must retain internal causal model metadata")
        return None
    selected = reported[0]
    if not isinstance(selected, dict) or len(reported) != len(predictions):
        raise ValueError("Every calibrated ticket must retain the same batch selection metadata")
    if any(selection != selected for selection in reported[1:]):
        raise ValueError("Calibrated tickets have inconsistent batch selection metadata")
    expected = {
        "train_until": task["round"] - 1,
        "prediction_round": task["round"],
        "tickets": task["tickets"],
        "seed": task["seed"],
    }
    if any(selected.get(key) != value for key, value in expected.items()):
        raise ValueError("Internal candidate selection does not match the blind fold cutoff/budget/seed")
    mode = selected.get("selection_mode")
    if mode not in {"uniform", "bayesian", "ml", "blend"}:
        raise ValueError("Internal candidate selection mode is invalid")
    configured_mode = (policy.get("candidate_selection") or {}).get("mode")
    if configured_mode is not None and configured_mode != mode:
        raise ValueError("Internal candidate selection differs from the frozen policy mode")
    if _integer(selected.get("candidate_count"), "candidate_count") < task["tickets"]:
        raise ValueError("Internal candidate selection has too few candidates")
    models = selected.get("models")
    if mode != "uniform" and not isinstance(models, dict):
        raise ValueError("A model-based selection must identify its internally fitted models")
    if models is not None:
        canonical_history = [(row["round"], row["numbers"]) for row in task["history"]]
        model_history_sha = _digest(json.dumps(canonical_history, separators=(",", ":")).encode("utf-8"))
        if (
            not isinstance(models, dict)
            or models.get("train_until") != task["round"] - 1
            or models.get("history_count") != len(task["history"])
            or models.get("history_sha256") != model_history_sha
        ):
            raise ValueError("Internal causal model provenance differs from strictly prior fold history")
        diagnostic = models.get("diagnostics")
        if not isinstance(diagnostic, dict):
            raise ValueError("Internal causal model diagnostics are missing")
        if diagnostic.get("prediction_for_round") != task["round"]:
            raise ValueError("Internal causal model prediction round differs from the blind fold")
        ml = diagnostic.get("ml", {})
        last_training = ml.get("train_last_round")
        if last_training is not None and _integer(last_training, "ML training last round") >= task["round"]:
            raise ValueError("Internal ML training includes the held-out prediction round")
    return selected


def _validate_fold(record, task):
    expected = {
        "schema_version": 2 if task["tickets"] > 7 else 1,
        "complete": True,
        "round": task["round"],
        "train_until": task["round"] - 1,
        "manifest_sha256": task["manifest_sha256"],
        "history_count": len(task["history"]),
        "history_sha256": _digest(_json_bytes(task["history"])),
        "seed": task["seed"],
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("Existing fold does not match this frozen replay")
    checksum = record.get("record_sha256")
    content = {key: value for key, value in record.items() if key != "record_sha256"}
    if checksum != _digest(_json_bytes(content)):
        raise ValueError("Existing fold checksum is invalid")
    if record.get("pool_count", 0) < task["tickets"]:
        raise ValueError("Fold pool cannot supply the requested ticket budget")
    policy = record["policy"]
    if not policy.get("fingerprint") or policy.get("train_until") != task["round"] - 1:
        raise ValueError("Fold policy cutoff/fingerprint is invalid")
    if not isinstance(policy.get("rules"), list) or not isinstance(policy.get("context"), dict):
        raise ValueError("Fold must retain the complete applied policy")
    if not isinstance(policy.get("configuration"), dict) or not isinstance(policy.get("combined"), dict):
        raise ValueError("Fold policy configuration and validation evidence are missing")
    selection = _internal_candidate_selection(record.get("prediction_metadata", []), task, policy)
    if record.get("internal_candidate_selection") != selection:
        raise ValueError("Internal selection summary differs from serialized prediction metadata")
    if record.get("external_model_inputs") != {
        "ml_predictions": None,
        "ml_signal": None,
        "weights": {},
        "neutral_weights_scope": "legacy_external_weights_only",
    }:
        raise ValueError("External model inputs must be distinguished from internally fitted models")
    _validate_batch(record["predictions"], task["tickets"])
    for arm in ("same_pool_uniform", "whole_space_uniform"):
        _validate_batch(record["baselines"][arm], task["tickets"])
    if task["tickets"] > 7:
        from src.backtesting.replay_baselines import load_baseline_artifact

        metadata = record.get("baseline_artifact", {})
        if metadata.get("repetitions") != task["baseline_repetitions"] or metadata.get("tickets") != task["tickets"]:
            raise ValueError("External baseline artifact has the wrong comparison budget")
        if not task.get("output_dir"):
            raise ValueError("External baselines require the frozen replay directory")
        load_baseline_artifact(task["output_dir"], metadata)
        return
    for arm in ("same_pool_uniform_replicates", "whole_space_uniform_replicates"):
        batches = record["baselines"][arm]
        if len(batches) != task["baseline_repetitions"]:
            raise ValueError("Incomplete Monte Carlo baseline replicates")
        for batch in batches:
            _validate_batch(batch, task["tickets"])


def _assert_frozen(task):
    root = Path(task["output_dir"])
    if _code_hashes() != task["code_sha256"]:
        raise RuntimeError("Prediction code changed after the replay manifest was frozen")
    for name, checksum in task["frozen_files"].items():
        if _digest((root / name).read_bytes()) != checksum:
            raise RuntimeError(f"Frozen replay input changed: {name}")


def _generate_fold(task, predictor_factory=None):
    """A worker receives prior history and target round number, never target labels."""
    _assert_frozen(task)
    output = Path(task["output_dir"])
    path = output / "folds" / f"{task['round']}.json"
    if path.is_file():
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            _validate_fold(record, task)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise RuntimeError(f"Cannot resume invalid fold {task['round']}") from exc
        return str(path)
    started = time.perf_counter()
    history = HistoryView(task["history"], task["round"])
    if history.get_last_round() != task["round"] - 1:
        raise ValueError("A blind fold requires the immediately preceding draw")
    if predictor_factory is None:
        from src.core.historical_pool_predictor import HistoricalPoolPredictor

        predictor_factory = HistoricalPoolPredictor
    temporary_root = output / "temporary"
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"fold_{task['round']}_", dir=temporary_root) as directory:
        cache = Path(directory).resolve()
        try:
            cache.relative_to(temporary_root.resolve())
        except ValueError as exc:
            raise RuntimeError("Fold cache escaped the replay output directory") from exc
        predictor = predictor_factory(
            history,
            target_K=8145060,
            scoring_method="hybrid",
            spread=0.5,
            weights_path=str(output / "neutral_weights.json"),
            policy_config_path=str(output / "filter_config.snapshot.yaml"),
            cache_dir=str(cache / "pool"),
            policy_cache_dir=str(cache / "policy"),
        )
        predictor.build_pool(train_until=task["round"] - 1)
        predictions = predictor.predict(
            num_sets=task["tickets"], seed=task["seed"], ml_predictions=None, ml_signal=None, prior_tickets=None
        )
        pool = predictor._pool_combos
        if len(predictions) != task["tickets"] or len(pool) < task["tickets"]:
            raise RuntimeError(f"Fold {task['round']} cannot produce the full ticket budget")
        internal_selection = _internal_candidate_selection(predictions, task, predictor._historical_policy)
        baselines = {}
        for arm in ("same_pool_uniform", "whole_space_uniform"):
            rng = np.random.default_rng(_derived_seed(task["seed"], task["round"], arm))
            baselines[arm] = (
                pool[rng.choice(len(pool), task["tickets"], replace=False)].astype(int).tolist()
                if arm == "same_pool_uniform"
                else _whole_space_batch(rng, task["tickets"])
            )
        baseline_artifact = None
        if task["tickets"] > 7:
            from src.backtesting.replay_baselines import write_baseline_artifact

            baseline_artifact = write_baseline_artifact(
                output, task["round"], pool, task["tickets"], task["baseline_repetitions"], task["seed"]
            )
        else:
            for arm in ("same_pool_uniform_replicates", "whole_space_uniform_replicates"):
                rng = np.random.default_rng(_derived_seed(task["seed"], task["round"], arm))
                baselines[arm] = [
                    pool[rng.choice(len(pool), task["tickets"], replace=False)].astype(int).tolist()
                    if arm == "same_pool_uniform_replicates"
                    else _whole_space_batch(rng, task["tickets"])
                    for _ in range(task["baseline_repetitions"])
                ]
        record = {
            "schema_version": 2 if baseline_artifact else 1,
            "complete": True,
            "round": task["round"],
            "train_until": task["round"] - 1,
            "history_count": len(task["history"]),
            "history_sha256": _digest(_json_bytes(task["history"])),
            "manifest_sha256": task["manifest_sha256"],
            "seed": task["seed"],
            "pool_count": len(pool),
            "predictions": [_ticket(prediction["numbers"]) for prediction in predictions],
            "prediction_metadata": [
                {
                    key: value
                    for key, value in prediction.items()
                    if key != "numbers" and (not baseline_artifact or key != "pool_filtering")
                }
                for prediction in predictions
            ],
            "external_model_inputs": {
                "ml_predictions": None,
                "ml_signal": None,
                "weights": {},
                "neutral_weights_scope": "legacy_external_weights_only",
            },
            "internal_candidate_selection": internal_selection,
            "baselines": baselines,
            "policy": predictor._historical_policy,
            "elapsed_seconds": time.perf_counter() - started,
        }
        if baseline_artifact:
            record["baseline_artifact"] = baseline_artifact
            record["prediction_metadata_shared"] = {
                "pool_filtering": getattr(predictor, "_pool_filter_diagnostics", None)
            }
        record["record_sha256"] = _digest(_json_bytes(record))
        _validate_fold(record, task)
        _assert_frozen(task)
        _write_json(path, record)
    return str(path)


def generate_blind_replay(
    snapshot_path,
    output_dir,
    config_path,
    *,
    rounds=30,
    start_round=None,
    end_round=None,
    tickets=5,
    seed=20260905,
    baseline_repetitions=1000,
    minimum_history=None,
    workers=1,
    predictor_factory=None,
):
    """Freeze inputs and generate every requested fold; produce no accuracy statistics.

    With explicit bounds, replay that entire interval; otherwise use the latest
    ``rounds`` draws. Later folds may use completed earlier holdouts as history.
    Corrupt/incompatible existing results stop the run rather than being skipped.
    """
    tickets = _integer(tickets, "tickets")
    if tickets > 1000:
        raise ValueError("This bounded replay supports at most 1000 tickets per draw")
    rounds = _integer(rounds, "rounds")
    seed = _integer(seed, "seed", minimum=0)
    baseline_repetitions = _integer(baseline_repetitions, "baseline_repetitions")
    workers = _integer(workers, "workers")
    if workers > 2 or workers > 1 and predictor_factory is not None:
        raise ValueError("Use at most two workers; injected predictors require one worker")
    snapshot_raw = Path(snapshot_path).read_bytes()
    config_raw = Path(config_path).read_bytes()
    records = _snapshot(snapshot_raw)
    config = yaml.safe_load(config_raw) or {}
    calibrated = config.get("candidate-selection") == "calibrated"
    if calibrated:
        if config.get("automatic-thresholds") is not False:
            raise ValueError("Calibrated replay requires automatic-thresholds: false after prior-only calibration")
        if config.get("calibrated-selection-mode") not in {"uniform", "bayesian", "ml", "blend"}:
            raise ValueError("Calibrated replay requires a frozen calibrated-selection-mode")
        if _integer(config.get("auto-candidate-count", 30000), "auto-candidate-count") < tickets:
            raise ValueError("Calibrated replay candidate count is smaller than the ticket budget")
    if minimum_history is None:
        minimum_history = int(config.get("minimum-training-rounds", 300))
        if config.get("strategy") != "occurrence_exclusion":
            minimum_history += int(config.get("validation-rounds", 200))
        if config.get("strategy") == "joint_occurrence":
            minimum_history += int(config.get("joint-tuning-rounds", 200))
    minimum_history = _integer(minimum_history, "minimum_history")
    if start_round is not None or end_round is not None:
        start = _integer(start_round, "start_round") if start_round is not None else records[0]["round"]
        end = _integer(end_round, "end_round") if end_round is not None else records[-1]["round"]
        if end < start:
            raise ValueError("end_round must be at least start_round")
        targets = [row["round"] for row in records if start <= row["round"] <= end]
        if targets != list(range(start, end + 1)):
            raise ValueError("Snapshot does not contain the entire requested replay interval")
    else:
        if len(records) < rounds:
            raise ValueError("Snapshot has fewer draws than the requested replay length")
        targets = [row["round"] for row in records[-rounds:]]
    if sum(row["round"] < targets[0] for row in records) < minimum_history:
        raise ValueError("Insufficient strictly prior history for the first replay target")
    calibration_cutoff = config.get("calibration-train-until")
    if calibration_cutoff is not None and _integer(calibration_cutoff, "calibration-train-until") >= targets[0]:
        raise ValueError("Calibration cutoff must precede every held-out replay draw")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    frozen = {
        "draws.snapshot.json": snapshot_raw,
        "filter_config.snapshot.yaml": config_raw,
        "neutral_weights.json": b"{}\n",
    }
    code = _code_hashes()
    manifest = {
        "schema_version": 2 if tickets > 7 else 1,
        "target_rounds": targets,
        "tickets": tickets,
        "seed": seed,
        "baseline_repetitions": baseline_repetitions,
        "minimum_history": minimum_history,
        "frozen_files": {name: _digest(raw) for name, raw in frozen.items()},
        "code_sha256": code,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "prediction_mode": "historical_filters",
        "scoring_method": "hybrid",
        "weights": {},
        "ml_signal": None,
        "neutral_weights_scope": "legacy_external_weights_only",
        "internal_model_metadata_path": "prediction_metadata[*].characteristics.calibrated_selection.models",
        "internal_model_training": "strictly_prior_history_per_fold_when_selected_mode_uses_models",
        "selection_configuration": {
            "candidate_selection": config.get("candidate-selection", "diversity"),
            "calibrated_selection_mode": config.get("calibrated-selection-mode"),
            "automatic_thresholds": config.get("automatic-thresholds", False),
            "calibration_train_until": calibration_cutoff,
            "occurrence_cutoff_percent": config.get("occurrence-cutoff-percent"),
            "occurrence_family_overrides": config.get("occurrence-family-overrides", {}),
            "auto_candidate_count": config.get("auto-candidate-count", 30000) if calibrated else None,
            "threshold_selection": "frozen_config_for_all_folds" if calibrated else "configured_policy",
        },
        "operational_prior_tickets": None,
        "grading": "deferred_until_all_folds_serialized",
        "baseline_storage": "uint8_npz" if tickets > 7 else "inline_json",
        "selection_batch": "single_fixed_budget_batch",
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Existing replay manifest does not match current inputs/code/settings")
        for name, raw in frozen.items():
            if not (output / name).is_file() or (output / name).read_bytes() != raw:
                raise RuntimeError(f"Frozen replay input differs: {name}")
    else:
        if any((output / name).exists() for name in frozen) or (output / "folds").exists():
            raise RuntimeError("Replay artifacts exist without a manifest; use a new output directory")
        for name, raw in frozen.items():
            (output / name).write_bytes(raw)
        _write_json(manifest_path, manifest)
    manifest_sha256 = _digest(_json_bytes(manifest))
    tasks = [
        {
            "round": target,
            "history": [row for row in records if row["round"] < target],
            "output_dir": str(output),
            "manifest_sha256": manifest_sha256,
            "seed": seed,
            "tickets": tickets,
            "baseline_repetitions": baseline_repetitions,
            "code_sha256": code,
            "frozen_files": manifest["frozen_files"],
        }
        for target in targets
    ]
    paths = []
    if workers == 1:
        for task in tasks:
            paths.append(_generate_fold(task, predictor_factory=predictor_factory))
            print(f"[blind replay] round {task['round']} serialized ({len(paths)}/{len(tasks)})", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_generate_fold, task): task["round"] for task in tasks}
            try:
                for future in as_completed(futures):
                    paths.append(future.result())
                    print(f"[blind replay] round {futures[future]} serialized ({len(paths)}/{len(tasks)})", flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    summary = {
        "complete": True,
        "target_rounds": targets,
        "completed_rounds": len(paths),
        "manifest_sha256": manifest_sha256,
        "fold_files": sorted(paths),
    }
    _write_json(output / "generation_summary.json", summary)
    return summary


def load_completed_replay(output_dir):
    """Verify the complete frozen experiment before releasing records and labels to a grader."""
    output = Path(output_dir).resolve()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    manifest_sha256 = _digest(_json_bytes(manifest))
    _assert_frozen(
        {
            "output_dir": str(output),
            "code_sha256": manifest["code_sha256"],
            "frozen_files": manifest["frozen_files"],
        }
    )
    summary = json.loads((output / "generation_summary.json").read_text(encoding="utf-8"))
    targets = manifest["target_rounds"]
    if (
        summary.get("complete") is not True
        or summary.get("manifest_sha256") != manifest_sha256
        or summary.get("target_rounds") != targets
        or summary.get("completed_rounds") != len(targets)
    ):
        raise RuntimeError("Blind replay is incomplete or its completion summary is inconsistent")
    if {path.stem for path in (output / "folds").glob("*.json")} != {str(target) for target in targets}:
        raise RuntimeError("Blind replay fold files do not match the complete requested interval")
    snapshot = _snapshot((output / "draws.snapshot.json").read_bytes())
    records = []
    for target in targets:
        record = json.loads((output / "folds" / f"{target}.json").read_text(encoding="utf-8"))
        _validate_fold(
            record,
            {
                "round": target,
                "history": [row for row in snapshot if row["round"] < target],
                "manifest_sha256": manifest_sha256,
                "seed": manifest["seed"],
                "tickets": manifest["tickets"],
                "baseline_repetitions": manifest["baseline_repetitions"],
                "output_dir": str(output),
            },
        )
        records.append(record)
    return records, snapshot
