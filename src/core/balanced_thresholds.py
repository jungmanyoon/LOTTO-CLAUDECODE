"""Joint historical-loss constrained search on precomputed chronological frames.

The exclusions remain literal: a threshold of zero still excludes unseen
conditions. Loss budgets constrain the union of all family exclusions on each
window, and do not estimate or guarantee loss probabilities on future draws.
"""

from collections import OrderedDict
import hashlib
import json
import logging
import math
import time

import numpy as np

from src.core import automatic_thresholds as auto


LOGGER = logging.getLogger(__name__)
MODES = (*auto.MODES, "tree", "pattern")
METRICS = ("any_prize", "four_plus")
LOSS_BUDGETS = (0.05, 0.10, 0.20)
RAW_NAMES = (
    "any_prizes",
    "four_plus_prizes",
    "fifth_prizes",
    "sample_survivors_total",
    "feasible_rounds",
    "winning_combinations_retained",
)


def _settings(config):
    merged = auto.validate_settings(config)
    budgets = merged.get("balanced-loss-budgets", LOSS_BUDGETS)
    if not isinstance(budgets, (tuple, list)) or not budgets:
        raise ValueError("balanced-loss-budgets must be a nonempty ascending list")
    if any(
        isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value < 1
        for value in budgets
    ):
        raise ValueError("Joint loss budgets must be finite fractions in [0, 1)")
    if list(budgets) != sorted(set(budgets)):
        raise ValueError("Joint loss budgets must be strictly ascending")
    if merged["auto-coordinate-passes"] > 2:
        raise ValueError("The preregistered bounded search permits at most two coordinate passes")
    merged["balanced-loss-budgets"] = [float(value) for value in budgets]
    return merged


def _window_metadata(frames, name, families=None):
    if not isinstance(frames, (list, tuple)) or not frames:
        raise ValueError(f"{name} must be a nonempty frame sequence")
    rounds = []
    for frame in frames:
        round_num = frame.get("round")
        train_until = frame.get("train_until")
        if (
            isinstance(round_num, bool)
            or not isinstance(round_num, (int, np.integer))
            or round_num <= 1
            or isinstance(train_until, bool)
            or not isinstance(train_until, (int, np.integer))
            or train_until != round_num - 1
        ):
            raise ValueError(f"{name} frame must train strictly before its target round")
        if rounds and round_num <= rounds[-1]:
            raise ValueError(f"{name} rounds must be strictly chronological and unique")
        rounds.append(int(round_num))
        names = frame.get("families")
        if not isinstance(names, (tuple, list)) or not names or len(set(names)) != len(names):
            raise ValueError("Every frame must identify unique filter families")
        if any(not isinstance(value, str) or not value for value in names):
            raise ValueError("Filter family names must be nonempty strings")
        if families is None:
            families = tuple(names)
        if tuple(names) != tuple(families):
            raise ValueError("Filter family order differs between frames")
        fingerprint = frame.get("candidate_sha256")
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(value not in "0123456789abcdef" for value in fingerprint)
        ):
            raise ValueError("Every frame must identify its candidate reservoir SHA-256")
    return rounds, tuple(families)


def _validate_arrays(frames, config, families):
    size = config["auto-candidate-count"]
    maximum = round(config["auto-max-percent"] / config["auto-step-percent"])
    expected_order = np.arange(size)
    for frame in frames:
        for name, shape, upper in (
            ("ticks", (len(families), size), maximum + 1),
            ("winner_ticks", (len(families),), maximum + 1),
            ("hits", (size,), 6),
        ):
            array = frame.get(name)
            if (
                not isinstance(array, np.ndarray)
                or array.shape != shape
                or not np.issubdtype(array.dtype, np.integer)
                or np.any(array < 0)
                or np.any(array > upper)
            ):
                raise ValueError(f"Invalid {name} activation or grading array")
        orders = frame.get("orders", {})
        if set(orders) != set(MODES):
            raise ValueError("Every frame must provide all six preregistered ranking modes")
        for order in orders.values():
            if (
                not isinstance(order, np.ndarray)
                or order.shape != (size,)
                or not np.issubdtype(order.dtype, np.integer)
                or not np.array_equal(np.sort(order), expected_order)
            ):
                raise ValueError("Each ranking order must be a complete candidate permutation")


def _loss_limit(count, budget):
    return math.floor(math.nextafter(count * budget, math.inf))


def _eligible(raw, count, budget):
    return bool(raw[4] == count and count - raw[5] <= _loss_limit(count, budget))


def _metrics(raw, count, config):
    metrics = auto._metrics(raw, count, config)
    lost = count - int(raw[5])
    metrics.update(
        winning_combinations_excluded=lost,
        joint_loss_fraction=lost / count,
        winning_combination_retention_fraction=float(raw[5] / count),
        estimated_pool_removal_fraction=1 - metrics["estimated_pool_fraction"],
        comparable_any_prizes=int(raw[0]) if metrics["full_budget"] else None,
        comparable_four_plus_prizes=int(raw[1]) if metrics["full_budget"] else None,
    )
    return metrics


def _objective(raw, thresholds, common_tick, metric):
    primary = 0 if metric == "any_prize" else 1
    secondary = 1 if metric == "any_prize" else 0
    return (
        int(raw[primary]),
        int(raw[secondary]),
        int(raw[5]),
        -int(np.count_nonzero(thresholds != common_tick)),
        -int(thresholds.sum()),
        -int(common_tick),
    )


def _risk_record(raw, count, budgets):
    return [
        {
            "loss_budget": budget,
            "allowed_excluded_rounds": _loss_limit(count, budget),
            "eligible": _eligible(raw, count, budget),
            "reasons": (
                ([] if raw[4] == count else ["insufficient_candidate_sample"])
                + ([] if count - raw[5] <= _loss_limit(count, budget) else ["joint_loss_budget_exceeded"])
            ),
        }
        for budget in budgets
    ]


def _pareto_ids(records, metric_key):
    """Nondominance on two prize counts, retention, and candidate removal."""
    feasible = [record for record in records if record[metric_key]["full_budget"]]
    if not feasible:
        return []
    points = np.asarray(
        [
            (
                row[metric_key]["any_prizes"],
                row[metric_key]["four_plus_prizes"],
                row[metric_key]["winning_combinations_retained"],
                -row[metric_key]["mean_sample_survivors"],
            )
            for row in feasible
        ]
    )
    return [
        row["id"]
        for row, point in zip(feasible, points)
        if not np.any(np.all(points >= point, axis=1) & np.any(points > point, axis=1))
    ]


class _Search:
    def __init__(self, frames, config, families):
        self.frames = frames
        self.config = config
        self.families = families
        self.groups = auto._groups(frames, families)
        self.maximum = round(config["auto-max-percent"] / config["auto-step-percent"])
        self.budgets = config["balanced-loss-budgets"]
        self.cache = OrderedDict()
        self.cache_hits = 0
        self.curve_calls = 0
        self.common_curves = {}
        self.common_grid = []
        self.candidates = []
        self.candidate_index = {}
        self.raw = {}
        self.trace = []
        self.mode_preselection = []
        self.baseline_ids = []

    def curve(self, mode, current, group):
        outside = current.copy()
        outside[group] = 0
        key = mode, tuple(int(value) for value in outside), tuple(group)
        if key in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        result = auto._curve(self.frames, mode, current, group, self.config)
        self.curve_calls += 1
        self.cache[key] = result
        if len(self.cache) > 256:
            self.cache.popitem(last=False)
        return result

    def add_candidate(self, mode, style, common_tick, thresholds, raw, origin):
        key = mode, tuple(int(value) for value in thresholds), int(common_tick), style
        if key in self.candidate_index:
            candidate = self.candidate_index[key]
            if origin not in candidate["origins"]:
                candidate["origins"].append(origin)
            return candidate
        record = auto._policy_record(
            mode, style, common_tick, thresholds, self.families, raw, len(self.frames), self.config
        )
        record.update(
            id=f"candidate:{len(self.candidates):04d}",
            origins=[origin],
            tuning=_metrics(raw, len(self.frames), self.config),
            tuning_risk=_risk_record(raw, len(self.frames), self.budgets),
        )
        self.candidates.append(record)
        self.candidate_index[key] = record
        self.raw[record["id"]] = raw.copy()
        return record

    def prepare_common(self):
        zero = np.zeros(len(self.families), dtype=np.uint16)
        for mode in MODES:
            curve, _ = self.curve(mode, zero, list(range(len(self.families))))
            self.common_curves[mode] = curve
            for tick, raw in enumerate(curve):
                self.common_grid.append(
                    {
                        "id": f"common:{mode}:{tick:03d}",
                        "selection_mode": mode,
                        "cutoff_percent": round(tick * self.config["auto-step-percent"], 10),
                        "common_tick": tick,
                        "tuning": _metrics(raw, len(self.frames), self.config),
                        "tuning_risk": _risk_record(raw, len(self.frames), self.budgets),
                    }
                )
            LOGGER.info("[joint thresholds] common mode=%s grid=%s complete", mode, len(curve))

    def coordinate(self, mode, start, common_tick, metric, budget, scope):
        current = start.copy()
        raw, _ = auto._evaluate(self.frames, mode, current, self.config)
        if budget is not None and not _eligible(raw, len(self.frames), budget):
            return None
        for pass_index in range(self.config["auto-coordinate-passes"]):
            changed = False
            indexed_groups = list(enumerate(self.groups))
            if scope == "balanced" and pass_index % 2:
                indexed_groups.reverse()
            for group_number, group in indexed_groups:
                curve, effective = self.curve(mode, current, group)
                effective = auto._coordinate_ticks(effective, common_tick)

                def objective(candidate_raw, candidate):
                    if scope == "baseline":
                        return auto._objective(candidate_raw, candidate, common_tick, self.config, len(self.frames))
                    return _objective(candidate_raw, candidate, common_tick, metric)

                best, best_raw = current.copy(), raw.copy()
                best_objective = objective(raw, current)
                eligible_ticks = []
                for tick in effective:
                    if budget is not None and not _eligible(curve[tick], len(self.frames), budget):
                        continue
                    eligible_ticks.append(int(tick))
                    candidate = current.copy()
                    candidate[group] = tick
                    score = objective(curve[tick], candidate)
                    if score > best_objective:
                        best, best_raw, best_objective = candidate, curve[tick].copy(), score
                moved = not np.array_equal(best, current)
                self.trace.append(
                    {
                        "scope": scope,
                        "selection_mode": mode,
                        "metric": metric,
                        "loss_budget": budget,
                        "start_ticks": start.astype(int).tolist(),
                        "common_tick": int(common_tick),
                        "pass": pass_index + 1,
                        "group_index": group_number,
                        "families": [self.families[index] for index in group],
                        "before_ticks": current.astype(int).tolist(),
                        "after_ticks": best.astype(int).tolist(),
                        "tested_effective_ticks": [int(tick) for tick in effective],
                        "eligible_ticks": eligible_ticks,
                        "raw_scores": curve[effective].astype(int).tolist(),
                        "changed": moved,
                    }
                )
                current, raw = best, best_raw
                changed |= moved
                if group_number % 10 == 0:
                    LOGGER.info(
                        "[joint thresholds] %s mode=%s metric=%s budget=%s pass=%s group=%s/%s",
                        scope,
                        mode,
                        metric,
                        budget,
                        pass_index + 1,
                        group_number + 1,
                        len(self.groups),
                    )
            if not changed:
                break
        return current, raw

    def baseline(self):
        zero = np.zeros(len(self.families), dtype=np.uint16)
        for mode in auto.MODES:
            curve = self.common_curves[mode]
            tick = max(
                range(self.maximum + 1),
                key=lambda value: auto._objective(
                    curve[value], np.full(len(zero), value), value, self.config, len(self.frames)
                ),
            )
            common = np.full(len(zero), tick, dtype=np.uint16)
            for style, base, thresholds, raw in (
                ("literal0", 0, zero, curve[0]),
                ("common", tick, common, curve[tick]),
            ):
                candidate = self.add_candidate(mode, style, base, thresholds, raw, {"scope": "baseline"})
                self.baseline_ids.append(candidate["id"])
            thresholds, raw = self.coordinate(mode, common, tick, self.config["auto-metric"], None, "baseline")
            candidate = self.add_candidate(mode, "per_family", tick, thresholds, raw, {"scope": "baseline"})
            self.baseline_ids.append(candidate["id"])

    def balanced(self):
        zero = np.zeros(len(self.families), dtype=np.uint16)
        for budget in self.budgets:
            for metric in METRICS:
                options = []
                for mode in MODES:
                    curve = self.common_curves[mode]
                    eligible = [
                        tick for tick in range(self.maximum + 1) if _eligible(curve[tick], len(self.frames), budget)
                    ]
                    if not eligible:
                        continue
                    tick = max(
                        eligible,
                        key=lambda value: _objective(curve[value], np.full(len(zero), value), value, metric),
                    )
                    thresholds = np.full(len(zero), tick, dtype=np.uint16)
                    origin = {"scope": "balanced", "metric": metric, "loss_budget": budget, "start": "common"}
                    record = self.add_candidate(mode, "common", tick, thresholds, curve[tick], origin)
                    self.add_candidate(mode, "literal0", 0, zero, curve[0], {**origin, "start": "zero"})
                    options.append(record)
                if not options:
                    self.mode_preselection.append(
                        {"metric": metric, "loss_budget": budget, "status": "no_feasible_tuning_policy", "mode": None}
                    )
                    continue
                best = max(
                    options,
                    key=lambda record: (
                        *_objective(
                            self.raw[record["id"]], np.asarray(record["threshold_ticks"]), record["common_tick"], metric
                        ),
                        -MODES.index(record["selection_mode"]),
                    ),
                )
                mode, common_tick = best["selection_mode"], best["common_tick"]
                self.mode_preselection.append(
                    {
                        "metric": metric,
                        "loss_budget": budget,
                        "status": "selected_on_tuning_common_grid",
                        "mode": mode,
                        "common_tick": common_tick,
                        "compared_modes": list(MODES),
                        "candidate_ids": [record["id"] for record in options],
                    }
                )
                starts = [("zero", zero)]
                if common_tick:
                    starts.append(("common", np.full(len(zero), common_tick, dtype=np.uint16)))
                for start_name, start in starts:
                    result = self.coordinate(mode, start, common_tick, metric, budget, "balanced")
                    if result is None:
                        continue
                    thresholds, raw = result
                    self.add_candidate(
                        mode,
                        "per_family",
                        common_tick,
                        thresholds,
                        raw,
                        {"scope": "balanced", "metric": metric, "loss_budget": budget, "start": start_name},
                    )


def _select(search, validation_frames):
    config = search.config
    count = len(validation_frames)
    validation_raw = {}
    unique_raw = {}
    for record in search.candidates:
        key = record["selection_mode"], tuple(record["threshold_ticks"])
        if key not in unique_raw:
            unique_raw[key] = auto._evaluate(validation_frames, key[0], np.asarray(key[1], dtype=np.uint16), config)
        raw, insufficient = unique_raw[key]
        validation_raw[record["id"]] = raw
        record["validation"] = {
            **_metrics(raw, count, config),
            "insufficient_sample_rounds": [int(round_num) for round_num in insufficient],
        }
        record["validation_risk"] = _risk_record(raw, count, search.budgets)
        record["eligible_loss_budgets"] = [
            budget
            for budget in search.budgets
            if _eligible(search.raw[record["id"]], len(search.frames), budget) and _eligible(raw, count, budget)
        ]

    original = [
        record
        for record in search.candidates
        if record["id"] in search.baseline_ids
        and record["tuning"]["full_budget"]
        and record["validation"]["full_budget"]
    ]
    baseline = max(
        original,
        key=lambda record: (
            *auto._objective(
                validation_raw[record["id"]],
                np.asarray(record["threshold_ticks"]),
                record["common_tick"],
                config,
                count,
            ),
            -len(record["family_overrides"]),
            -auto.MODES.index(record["selection_mode"]),
        ),
        default=None,
    )
    selected, decisions = {}, {}
    for metric in METRICS:
        chosen = None
        rejected_bands = []
        for budget in search.budgets:
            candidates = [
                record
                for record in search.candidates
                if any(origin["scope"] == "balanced" for origin in record["origins"])
                and budget in record["eligible_loss_budgets"]
            ]
            if not candidates:
                rejected_bands.append(budget)
                continue
            chosen = max(
                candidates,
                key=lambda record: (
                    *_objective(
                        validation_raw[record["id"]],
                        np.asarray(record["threshold_ticks"]),
                        record["common_tick"],
                        metric,
                    ),
                    -MODES.index(record["selection_mode"]),
                    record["id"],
                ),
            )
            chosen = {**chosen, "selected_loss_budget": budget, "metric": metric}
            break
        selected[metric] = chosen
        decisions[metric] = {
            "status": "selected_tested_policy" if chosen is not None else "no_feasible_policy",
            "selected_loss_budget": chosen["selected_loss_budget"] if chosen is not None else None,
            "rejected_stricter_budgets": rejected_bands,
            "fallback": "strictest_feasible_preregistered_band" if chosen is not None and rejected_bands else None,
            "no_filter_off_fallback": True,
        }
    return baseline, selected, decisions


def optimize_frames(tuning_frames, selection_frames, config):
    """Select from training-derived policies without receiving outer-test frames.

    All six models receive the complete common-grid comparison. To keep the
    individual search bounded, its mode is chosen on tuning results separately
    for each loss budget and objective; zero and best-common starts are then
    searched. The unchanged four-mode search is reproduced as the baseline.
    """
    started = time.perf_counter()
    config = _settings(config)
    tuning_rounds, families = _window_metadata(tuning_frames, "tuning")
    selection_rounds, _ = _window_metadata(selection_frames, "selection", families)
    if tuning_rounds[-1] >= selection_rounds[0]:
        raise ValueError("Tuning and selection windows must be disjoint and chronological")
    if len(tuning_frames) != config["auto-tuning-rounds"] or len(selection_frames) != config["auto-selection-rounds"]:
        raise ValueError("Frame counts differ from the preregistered tuning/selection sizes")
    _validate_arrays(tuning_frames, config, families)
    search = _Search(tuning_frames, config, families)
    search.prepare_common()
    search.baseline()
    search.balanced()
    frozen = [(record["id"], record["selection_mode"], record["threshold_ticks"]) for record in search.candidates]
    fingerprint = hashlib.sha256(json.dumps(frozen, separators=(",", ":")).encode()).hexdigest()
    LOGGER.info("[joint thresholds] frozen %s candidates before selection scoring", len(frozen))
    # Selection label arrays are first read after the train-derived list freezes.
    _validate_arrays(selection_frames, config, families)
    baseline, selected, decisions = _select(search, selection_frames)
    return {
        "status": "completed",
        "baseline_selected": baseline,
        "baseline_candidate_ids": search.baseline_ids,
        "selected": selected,
        "decisions": decisions,
        "configuration": config,
        "family_names": list(families),
        "tuning_rounds": tuning_rounds,
        "selection_rounds": selection_rounds,
        "train_until": selection_rounds[-1],
        "prediction_round": selection_rounds[-1] + 1,
        "candidates": search.candidates,
        "common_grid": search.common_grid,
        "mode_preselection": search.mode_preselection,
        "coordinate_trace": search.trace,
        "trace_raw_columns": list(RAW_NAMES),
        "pareto": {
            "axes": [
                "any_prizes",
                "four_plus_prizes",
                "winning_combinations_retained",
                "estimated_pool_removal_fraction",
            ],
            "tuning_common_ids": _pareto_ids(search.common_grid, "tuning"),
            "tuning_finalist_ids": _pareto_ids(search.candidates, "tuning"),
            "selection_finalist_ids": _pareto_ids(search.candidates, "validation"),
            "scope": "Nondominated tested candidates, not the unsearched Cartesian threshold space",
        },
        "finalist_fingerprint_before_selection": fingerprint,
        "tied_sample_effect_groups": [[families[index] for index in group] for group in search.groups],
        "search_scope": {
            "common_modes": list(MODES),
            "common_grid_size": search.maximum + 1,
            "individual_mode_selection": "Best feasible tuning-common mode for each budget and metric",
            "individual_starts": ["zero", "best_feasible_common"],
            "coordinate_passes": config["auto-coordinate-passes"],
            "balanced_group_order": "forward_then_reverse",
            "baseline_group_order": "original_forward_each_pass",
            "curve_calls": search.curve_calls,
            "curve_cache_hits": search.cache_hits,
            "full_cartesian_search": False,
            "selection_policy": "Both windows feasible; prefer smallest loss budget, then validation prize metric",
        },
        "filter_off_candidate": False,
        "superiority_veto": False,
        "interpretation": (
            "Joint loss is observed union-of-filter loss on tuning and selection windows, not future probability. "
            "Selection scores are used for model choice and are not an unbiased performance estimate. "
            "Candidate-pool removal is sampled, not an exact count over all 8,145,060 combinations."
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
