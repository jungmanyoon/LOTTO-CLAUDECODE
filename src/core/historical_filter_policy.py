"""Chronological, per-feature historical rarity screening for the actual pool.

Choose feature thresholds on the older training segment, then veto on the newer
validation segment. Greedy union checks account for overlapping filters. This is
an adaptive screening policy, not an untouched prospective accuracy experiment.
Rarity alone cannot establish a predictive advantage in independent 6/45 draws.
"""

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import yaml

from src.core.joint_occurrence_policy import SETTINGS as JOINT_SETTINGS, validate_settings
from src.core.occurrence_exclusion_policy import SETTINGS as EXCLUSION_SETTINGS, validate_exclusion_settings
from src.core.automatic_thresholds import SETTINGS as AUTO_SETTINGS, validate_settings as validate_auto_settings

from src.core.historical_filter_features import (
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    LEGACY_FILTER_MAPPING,
    LEGACY_FILTER_NOTES,
    compute_features,
    history_features,
    latest_context,
    streak_continuation_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    **JOINT_SETTINGS,
    **EXCLUSION_SETTINGS,
    **AUTO_SETTINGS,
    "automatic-thresholds": False,
    "candidate-selection": "legacy",
    "calibrated-selection-mode": "uniform",
    "five-ticket-diversity": False,
    "calibration-train-until": None,
    "minimum-training-rounds": 300,
    "validation-rounds": 200,
    "per-filter-max-loss": 0.01,
    "combined-max-loss": 0.05,
    "tail-rate-grid": [0.001, 0.0025, 0.005, 0.01],
    "minimum-reference-removal": 0.0001,
    "minimum-removal-to-loss-ratio": 1.05,
    "reference-sample-size": 100000,
    "seed": 20260905,
    "per-filter-overrides": {},
    "discovery-enabled": True,
    "discovery-max-candidates": 64,
    "discovery-tail-grid": [0.05, 0.1, 0.2],
    "discovery-family-alpha": 0.05,
}


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _write_json(path, value):
    """Atomic per-process temporary file: concurrent calls never expose partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _wilson_upper(successes, opportunities):
    if not opportunities:
        return 1.0
    z = 1.96
    rate = successes / opportunities
    return (
        rate
        + z * z / (2 * opportunities)
        + z * math.sqrt(rate * (1 - rate) / opportunities + z * z / (4 * opportunities * opportunities))
    ) / (1 + z * z / opportunities)


def _streak_observations(rows):
    """Count continuation opportunities, with the state strictly before each draw."""
    state = np.zeros(46, dtype=np.int16)
    previous_round = None
    opportunities, successes = {}, {}
    for i, (round_num, number_text, _) in enumerate(rows):
        if previous_round is not None and round_num != previous_round + 1:
            state[:] = 0
        numbers = np.asarray([int(n) for n in number_text.split(",")], dtype=np.int16)
        for length in np.unique(state[1:]):
            length = int(length)
            if not length:
                continue
            opportunities.setdefault(length, np.zeros(len(rows), dtype=np.int16))[i] = np.count_nonzero(
                state[1:] == length
            )
            successes.setdefault(length, np.zeros(len(rows), dtype=np.int16))[i] = np.count_nonzero(
                state[numbers] == length
            )
        updated = np.zeros(46, dtype=np.int16)
        updated[numbers] = state[numbers] + 1
        state = updated
        previous_round = round_num
    return opportunities, successes


class HistoricalFilterPolicy:
    """Refresh from exact history/config/code fingerprints on every entry point."""

    def __init__(
        self, db_manager, config_path="configs/historical_filter_policy.yaml", cache_dir="cache/historical_filters"
    ):
        self.db = db_manager
        self.config_path = _path(config_path)
        self.cache_dir = _path(cache_dir)

    def _config(self):
        config = dict(DEFAULTS)
        if self.config_path == _path("configs/historical_filter_policy.yaml") and not self.config_path.is_file():
            raise FileNotFoundError(f"Missing production historical filter policy: {self.config_path}")
        if self.config_path.exists():
            loaded = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
            if self.config_path == _path("configs/historical_filter_policy.yaml") and not loaded:
                raise ValueError("Empty production historical filter policy")
            loaded = loaded or {}
            if not isinstance(loaded, dict) or set(loaded) - set(DEFAULTS):
                raise ValueError("Unknown historical filter configuration keys")
            config.update(loaded)
        for name in (
            "minimum-training-rounds",
            "validation-rounds",
            "reference-sample-size",
            "discovery-max-candidates",
        ):
            value = config[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("per-filter-max-loss", "combined-max-loss", "minimum-reference-removal"):
            if not 0 <= config[name] < 1:
                raise ValueError(f"{name} must be in [0,1)")
        if config["minimum-removal-to-loss-ratio"] < 1:
            raise ValueError("minimum-removal-to-loss-ratio must be >=1")
        if not config["tail-rate-grid"] or any(not 0 < rate < 0.5 for rate in config["tail-rate-grid"]):
            raise ValueError("tail-rate-grid must contain rates in (0,0.5)")
        overrides = config["per-filter-overrides"]
        if not isinstance(overrides, dict):
            raise ValueError("per-filter-overrides must be a mapping")
        for name, value in overrides.items():
            if name.replace("-", "_") not in FEATURE_NAMES or not 0 <= value < 1:
                raise ValueError(f"Invalid per-filter override: {name}")
        config["per-filter-overrides"] = {name.replace("_", "-"): value for name, value in overrides.items()}
        validate_settings(config)
        validate_exclusion_settings(config)
        validate_auto_settings(config)
        if not isinstance(config["automatic-thresholds"], bool):
            raise ValueError("automatic-thresholds must be boolean")
        if not isinstance(config["five-ticket-diversity"], bool):
            raise ValueError("five-ticket-diversity must be boolean")
        if config["candidate-selection"] not in {"legacy", "calibrated"}:
            raise ValueError("Invalid candidate-selection")
        if config["calibrated-selection-mode"] not in {"uniform", "bayesian", "ml", "blend"}:
            raise ValueError("Invalid calibrated-selection-mode")
        calibration_cutoff = config["calibration-train-until"]
        if calibration_cutoff is not None and (
            isinstance(calibration_cutoff, bool) or not isinstance(calibration_cutoff, int) or calibration_cutoff < 1
        ):
            raise ValueError("calibration-train-until must be a positive integer or null")
        if config["automatic-thresholds"] and config["candidate-selection"] != "calibrated":
            raise ValueError("Automatic thresholds require the calibrated candidate selector")
        if config["candidate-selection"] == "calibrated" and config["strategy"] != "occurrence_exclusion":
            raise ValueError("Calibrated selection requires occurrence_exclusion")
        if not isinstance(config["discovery-enabled"], bool) or not 0 < config["discovery-family-alpha"] < 1:
            raise ValueError("Invalid discovery-enabled or discovery-family-alpha")
        if not config["discovery-tail-grid"] or any(not 0 < rate < 0.5 for rate in config["discovery-tail-grid"]):
            raise ValueError("discovery-tail-grid must contain rates in (0,0.5)")
        return config

    def _publish_latest(self, policy):
        path = self.cache_dir / "latest.json"
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("fingerprint") == policy["fingerprint"]:
                return
        except (OSError, ValueError):
            pass
        _write_json(path, policy)

    def ensure(self, train_until=None, force=False):
        rows = sorted(
            [
                (int(r), str(numbers), str(date))
                for r, numbers, date in self.db.get_all_numbers()
                if train_until is None or int(r) <= train_until
            ],
            key=lambda row: row[0],
        )
        if not rows:
            raise ValueError("Cannot learn historical filters without draw history")
        if len({row[0] for row in rows}) != len(rows):
            raise ValueError("Duplicate rounds in historical filter training data")
        config = self._config()
        source_files = [
            Path(__file__),
            Path(__file__).with_name("historical_filter_features.py"),
            Path(__file__).with_name("historical_pattern_discovery.py"),
            Path(__file__).with_name("joint_occurrence_policy.py"),
            Path(__file__).with_name("occurrence_patterns.py"),
            Path(__file__).with_name("historical_match.py"),
            Path(__file__).with_name("occurrence_exclusion_policy.py"),
            Path(__file__).with_name("legacy_occurrence_patterns.py"),
            Path(__file__).with_name("extremeness_scorer.py"),
            Path(__file__).with_name("automatic_thresholds.py"),
            PROJECT_ROOT / "src/ml/causal_number_model.py",
            PROJECT_ROOT / "src/ml/__init__.py",
        ]
        source = "".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files)
        fingerprint = hashlib.sha256(
            json.dumps({"rows": rows, "config": config, "source": source}, sort_keys=True, ensure_ascii=True).encode()
        ).hexdigest()
        path = self.cache_dir / f"policy_{fingerprint}.json"
        if path.exists() and not force:
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved.get("fingerprint") == fingerprint:
                    if train_until is None:
                        self._publish_latest(saved)
                    return saved
            except (OSError, ValueError):
                pass
        policy = self._learn(rows, config)
        policy.update({"fingerprint": fingerprint, "train_until": rows[-1][0], "configuration": config})
        policy = json.loads(json.dumps(policy, ensure_ascii=False, allow_nan=False))
        _write_json(path, policy)
        if train_until is None:
            self._publish_latest(policy)
        return policy

    @staticmethod
    def _learn(rows, config):
        if config.get("strategy") == "occurrence_exclusion":
            from src.core.occurrence_exclusion_policy import learn_occurrence_exclusion

            effective = dict(config)
            optimization = None
            if config.get("automatic-thresholds"):
                from src.core.automatic_thresholds import optimize_thresholds

                optimization = optimize_thresholds(rows, config)
                effective.update(
                    {
                        "occurrence-cutoff-percent": optimization["cutoff_percent"],
                        "occurrence-family-overrides": optimization["family_overrides"],
                        "calibrated-selection-mode": optimization["selection_mode"],
                    }
                )
            policy = learn_occurrence_exclusion(rows, effective)
            if config.get("candidate-selection") == "calibrated":
                policy["candidate_selection"] = {
                    "method": "calibrated",
                    "mode": effective["calibrated-selection-mode"],
                    "candidate_count": effective["auto-candidate-count"],
                }
                policy["effective_configuration"] = effective
            if optimization is not None:
                policy["automatic_thresholds"] = optimization
                logger = logging.getLogger(__name__)
                logger.info(
                    "[자동 임계값 선택] %s / %s, 공통 %.1f%%, 개별값 %s개; 학습 마감 %s회",
                    optimization["selected_style"],
                    optimization["selection_mode"],
                    optimization["cutoff_percent"],
                    len(optimization["family_overrides"]),
                    rows[-1][0],
                )
                for family, percent in optimization["all_family_thresholds"].items():
                    logger.info("[계열별 최종 임계값] %s: %.1f%%", family, percent)
            return policy
        if config.get("strategy") == "joint_occurrence":
            from src.core.joint_occurrence_policy import learn_joint_policy

            return learn_joint_policy(rows, config)
        features = history_features(rows)
        context = latest_context(rows)
        context = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in context.items()}
        count = len(rows)
        split = count - config["validation-rounds"]
        policy = {
            "version": 1,
            "status": "screened",
            "history_count": count,
            "training_count": max(split, 0),
            "validation_count": min(config["validation-rounds"], count),
            "threshold_training_until": rows[split - 1][0] if split > 0 else None,
            "context": context,
            "rules": [],
            "candidates": [],
            "feature_statistics": {},
            "streak_continuation": streak_continuation_report(rows),
            "legacy_filter_mapping": LEGACY_FILTER_MAPPING,
            "legacy_filter_notes": LEGACY_FILTER_NOTES,
            "interpretation": (
                "Thresholds chosen on older draws and screened on later draws. Loss budgets bound observed "
                "history only, not future outcomes. Reference removal is a uniform-sample estimate; "
                "filter_pool reports exact actual-pool counts. Repeated screening is exploratory, not proof "
                "of predictive skill. Rare temporal events require conditional continuation opportunities."
            ),
        }
        for name, values in features.items():
            bins, counts = np.unique(values, return_counts=True)
            policy["feature_statistics"][name] = {
                "description": FEATURE_DESCRIPTIONS[name],
                "counts": {str(int(value)): int(n) for value, n in zip(bins, counts)},
                "history_count": count,
            }
        if split < config["minimum-training-rounds"]:
            policy["status"] = "insufficient_history"
            return policy

        rng = np.random.default_rng(config["seed"])
        reference = np.sort(
            np.argpartition(rng.random((config["reference-sample-size"], 45)), 5, axis=1)[:, :6] + 1, axis=1
        ).astype(np.int16)
        reference_features = compute_features(reference, context=context)
        candidates = []
        ratio = config["minimum-removal-to-loss-ratio"]
        consecutive_context = np.array(
            [False] + [rows[i][0] == rows[i - 1][0] + 1 for i in range(1, count)], dtype=bool
        )
        for name in FEATURE_NAMES:
            # Continuing a long streak is evaluated on eligible opportunities below,
            # never inferred to be impossible from its unconditional rarity.
            if name == "max_streak_extension":
                continue
            values = features[name]
            limit = config["per-filter-overrides"].get(name.replace("_", "-"), config["per-filter-max-loss"])
            known = consecutive_context if name == "previous_overlap" else np.ones(count, dtype=bool)
            training_opportunities = int(known[:split].sum())
            validation_opportunities = int(known[split:].sum())
            if (
                training_opportunities < config["minimum-training-rounds"]
                or validation_opportunities < config["validation-rounds"]
            ):
                policy["candidates"].append(
                    {
                        "feature": name,
                        "status": "not_selected",
                        "reason": "insufficient_observed_context",
                        "training_opportunities": training_opportunities,
                        "validation_opportunities": validation_opportunities,
                    }
                )
                continue
            train = values[:split][known[:split]]
            unique = np.unique(train)
            for side in ("low", "high"):
                thresholds = {int(unique[0]) - 1} if side == "low" else {int(unique[-1]) + 1}
                for rate in sorted(set(config["tail-rate-grid"] + [limit])):
                    allowance = min(rate, limit) * len(train)
                    counts = (
                        np.searchsorted(np.sort(train), unique, side="right")
                        if side == "low"
                        else (len(train) - np.searchsorted(np.sort(train), unique, side="left"))
                    )
                    allowed = unique[counts <= allowance]
                    if len(allowed):
                        thresholds.add(int(allowed[-1] if side == "low" else allowed[0]))
                best = None
                for threshold in sorted(thresholds):
                    rejected = values <= threshold if side == "low" else values >= threshold
                    rejected &= known
                    ref_values = reference_features[name]
                    removed = ref_values <= threshold if side == "low" else ref_values >= threshold
                    training_loss = float(rejected[:split].sum() / training_opportunities)
                    removal = float(removed.mean())
                    if training_loss > limit or removal < config["minimum-reference-removal"]:
                        continue
                    if removal < ratio * training_loss:
                        continue
                    score = removal - training_loss
                    if best is None or score > best[0]:
                        best = (score, threshold, rejected, removed, training_loss, removal)
                if best is None:
                    policy["candidates"].append(
                        {
                            "feature": name,
                            "side": side,
                            "status": "not_selected",
                            "reason": "no_useful_rare_training_tail",
                            "per_filter_loss_limit": limit,
                        }
                    )
                    continue
                score, threshold, rejected, removed, training_loss, removal = best
                record = {
                    "feature": name,
                    "side": side,
                    "threshold": threshold,
                    "training_loss": training_loss,
                    "validation_loss": float(rejected[split:].sum() / validation_opportunities),
                    "training_observed_draws": training_opportunities,
                    "validation_observed_draws": validation_opportunities,
                    "reference_removal_estimate": removal,
                    "per_filter_loss_limit": limit,
                    "description": FEATURE_DESCRIPTIONS[name],
                }
                candidates.append((score, record, rejected, removed))

        if config["discovery-enabled"]:
            from src.core.historical_pattern_discovery import discover_interactions

            discovery = discover_interactions(features, reference_features, split, config)
            policy["discovery"] = {key: value for key, value in discovery.items() if key != "candidates"}
            for candidate in discovery["candidates"]:
                record = dict(candidate)
                if record["status"] != "validated":
                    policy["candidates"].append(record)
                    continue
                rejected = np.ones(count, dtype=bool)
                removed = np.ones(len(reference), dtype=bool)
                for clause in record["clauses"]:
                    name, threshold = clause["feature"], clause["threshold"]
                    if clause["side"] == "low":
                        rejected &= features[name] <= threshold
                        removed &= reference_features[name] <= threshold
                    else:
                        rejected &= features[name] >= threshold
                        removed &= reference_features[name] >= threshold
                record["per_filter_loss_limit"] = config["per-filter-max-loss"]
                candidates.append((float(removed.mean() - rejected[:split].mean()), record, rejected, removed))

        # A temporal rule targets an EXACT currently observed streak length. It
        # never extrapolates a lack of six-streaks into an impossible next draw.
        opportunities, successes = _streak_observations(rows)
        for length in sorted(opportunities):
            op, hit = opportunities[length], successes[length]
            train_op, valid_op = int(op[:split].sum()), int(op[split:].sum())
            train_hit, valid_hit = int(hit[:split].sum()), int(hit[split:].sum())
            record = {
                "feature": "number_streak",
                "length": length,
                "training_opportunities": train_op,
                "validation_opportunities": valid_op,
                "training_successes": train_hit,
                "validation_successes": valid_hit,
                "training_wilson_upper": _wilson_upper(train_hit, train_op),
                "validation_wilson_upper": _wilson_upper(valid_hit, valid_op),
                "description": "현재 정확히 이 횟수만큼 연속 출현한 번호의 다음 회차 재출현",
            }
            if (
                min(train_op, valid_op) < 30
                or max(record["training_wilson_upper"], record["validation_wilson_upper"]) >= 6 / 45
            ):
                record.update(status="not_selected", reason="insufficient_conditional_evidence")
                policy["candidates"].append(record)
                continue
            forbidden = [n for n in range(1, 46) if context["streaks"][n] == length]
            record["forbidden_numbers"] = forbidden
            removed = np.isin(reference, forbidden).any(axis=1)
            rejected = hit > 0
            record.update(
                {
                    "training_loss": float(rejected[:split].mean()),
                    "validation_loss": float(rejected[split:].mean()),
                    "reference_removal_estimate": float(removed.mean()),
                    "per_filter_loss_limit": config["per-filter-max-loss"],
                }
            )
            candidates.append((float(removed.mean() - rejected[:split].mean()), record, rejected, removed))

        history_rejected = np.zeros(count, dtype=bool)
        reference_rejected = np.zeros(len(reference), dtype=bool)
        per_feature_rejected = {}
        for _, record, rejected, removed in sorted(
            candidates, key=lambda item: (-item[0], item[1]["feature"], item[1].get("side", ""))
        ):
            marginal = float((removed & ~reference_rejected).mean())
            trial = history_rejected | rejected
            novel_loss = rejected & ~history_rejected
            budget_group = record["feature"]
            if budget_group == "interaction":
                budget_group += ":" + json.dumps(record["clauses"], sort_keys=True)
            feature_trial = per_feature_rejected.get(budget_group, np.zeros(count, dtype=bool)) | rejected
            record["marginal_reference_removal_estimate"] = marginal
            record["marginal_training_loss"] = float(novel_loss[:split].mean())
            record["marginal_validation_loss"] = float(novel_loss[split:].mean())
            if (
                max(
                    float(feature_trial[:split].sum() / record.get("training_observed_draws", split)),
                    float(feature_trial[split:].sum() / record.get("validation_observed_draws", count - split)),
                )
                > record["per_filter_loss_limit"]
            ):
                reason = "per_filter_loss_budget"
            elif record["reference_removal_estimate"] < ratio * record["validation_loss"]:
                reason = "validation_removal_not_useful"
            elif marginal < config["minimum-reference-removal"]:
                reason = "redundant_or_too_small"
            elif marginal < ratio * max(record["marginal_training_loss"], record["marginal_validation_loss"]):
                reason = "marginal_loss_not_useful"
            elif max(float(trial[:split].mean()), float(trial[split:].mean())) > config["combined-max-loss"]:
                reason = "combined_loss_budget"
            else:
                reason = None
            record["status"] = "active" if reason is None else "not_selected"
            record["reason"] = reason or "chronological_screen_passed"
            policy["candidates"].append(record)
            if reason is None:
                history_rejected = trial
                per_feature_rejected[budget_group] = feature_trial
                reference_rejected |= removed
                policy["rules"].append(dict(record))
        policy["combined"] = {
            "training_rejected": int(history_rejected[:split].sum()),
            "validation_rejected": int(history_rejected[split:].sum()),
            "training_loss": float(history_rejected[:split].mean()),
            "validation_loss": float(history_rejected[split:].mean()),
            "reference_removal_estimate": float(reference_rejected.mean()),
            "reference_sample_size": len(reference),
            "active_rule_count": len(policy["rules"]),
        }
        return policy

    @staticmethod
    def filter_pool(combos, policy, batch_size=100000):
        """Apply every active rule to every row, with exact raw/marginal counts."""
        if policy.get("strategy") == "occurrence_exclusion":
            from src.core.occurrence_exclusion_policy import filter_occurrence_pool

            return filter_occurrence_pool(combos, policy, batch_size=batch_size)
        if policy.get("strategy") == "joint_occurrence":
            from src.core.joint_occurrence_policy import filter_joint_pool

            return filter_joint_pool(combos, policy, batch_size=batch_size)
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        rules = policy["rules"]
        keep = np.ones(len(combos), dtype=bool)
        names = set()
        for rule in rules:
            if rule["feature"] == "interaction":
                names.update(clause["feature"] for clause in rule["clauses"])
            elif rule["feature"] != "number_streak":
                names.add(rule["feature"])
        names = sorted(names)
        raw = np.zeros(len(rules), dtype=np.int64)
        marginal = np.zeros(len(rules), dtype=np.int64)
        for start in range(0, len(combos), batch_size):
            end = min(start + batch_size, len(combos))
            chunk = combos[start:end]
            features = compute_features(chunk, context=policy["context"], names=names) if names else {}
            rejected = np.zeros(len(chunk), dtype=bool)
            for i, rule in enumerate(rules):
                if rule["feature"] == "number_streak":
                    blocked = np.isin(chunk, rule["forbidden_numbers"]).any(axis=1)
                elif rule["feature"] == "interaction":
                    blocked = np.ones(len(chunk), dtype=bool)
                    for clause in rule["clauses"]:
                        values = features[clause["feature"]]
                        blocked &= (
                            values <= clause["threshold"] if clause["side"] == "low" else values >= clause["threshold"]
                        )
                else:
                    values = features[rule["feature"]]
                    blocked = values <= rule["threshold"] if rule["side"] == "low" else values >= rule["threshold"]
                raw[i] += np.count_nonzero(blocked)
                marginal[i] += np.count_nonzero(blocked & ~rejected)
                rejected |= blocked
            keep[start:end] = ~rejected
        indices = np.flatnonzero(keep).astype(np.int32)
        details = []
        for i, rule in enumerate(rules):
            details.append({**rule, "raw_removed_count": int(raw[i]), "marginal_removed_count": int(marginal[i])})
        diagnostics = {
            "policy_fingerprint": policy["fingerprint"],
            "train_until": policy["train_until"],
            "input_combinations": len(combos),
            "retained_combinations": len(indices),
            "pattern_rejected": len(combos) - len(indices),
            "score_rejected": 0,
            "rules": details,
            "historical_validation": policy.get("combined", {}),
            "note": "Exact counts for the supplied combination pool; marginal contributions depend on rule order.",
        }
        return indices, diagnostics
