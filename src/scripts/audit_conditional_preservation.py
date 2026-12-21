"""Causal comparison of conditional support screens and unchanged-policy confirmation.

Every profile considers the complete discrete catalogue. Candidate removal is
limited only by the 1000-ticket issuance budget, never by a 5/10 percent cap.
This is exploratory replay of previously inspected history, not fresh blindness.
"""

import argparse
import hashlib
import logging
from pathlib import Path
import time

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.conditional_preservation_policy import select_policy
from src.core.frozen_policy_validation import validate_frozen_policy
from src.core.joint_preservation_policy import historical_masks
from src.scripts import audit_rolling_filters as rolling
from src.scripts import audit_zero_loss_filters as audit
from src.scripts import compare_all_filters as source


OUTPUT = audit.ROOT / "reports/conditional_preservation_20260906/run"
WINDOWS = (30, 60, 90, 120, 200)
TARGETS = (95, 90)
MODES = ("uniform", "ml")
SEARCH_SIZE, HOLDOUT_SIZE, SAMPLE_SIZE, BUDGET = 20000, 10000, 30000, 1000
WARMUP_START, EVALUATION_START, EVALUATION_END, CURRENT_ROUND = 1117, 1147, 1236, 1237
CONFIRMATION_WINDOW = 30
SPLIT_SEED = 202609067
PROFILES = tuple(f"{method}_{target}" for method in ("empirical", "wilson", "confirmed") for target in TARGETS)
LOGGER = logging.getLogger(__name__)


def split_sample(frame):
    """Use an independent deterministic split, never a rank-selected prefix."""
    if len(frame["candidates"]) != SAMPLE_SIZE:
        raise ValueError("Exactly 30000 candidate combinations are required")
    permutation = np.random.default_rng(SPLIT_SEED + frame["round"]).permutation(SAMPLE_SIZE).astype(np.int32)
    search, holdout = permutation[:SEARCH_SIZE], permutation[SEARCH_SIZE:]
    return (
        search,
        holdout,
        {
            "seed": SPLIT_SEED + frame["round"],
            "algorithm": "numpy default_rng permutation of the frozen candidate indices",
            "search_size": SEARCH_SIZE,
            "holdout_size": HOLDOUT_SIZE,
            "permutation_sha256": hashlib.sha256(permutation.tobytes()).hexdigest(),
            "holdout_used_for_policy_selection": False,
        },
    )


def removed_mask(packed, indices, count=SAMPLE_SIZE):
    union = audit.union(packed[indices], (count + 7) // 8)
    return np.unpackbits(union, bitorder="little", count=count).astype(bool)


def serial_selection(selection, catalog, history, search_counts, full_counts, search, holdout, packed):
    omitted = {"union_mask", "winner_union_mask", "condition_decisions"}
    result = {key: value for key, value in selection.items() if key not in omitted}
    result["clauses"] = []
    for index in selection["selected_indices"]:
        result["clauses"].append(
            {
                **catalog["conditions"][index],
                "search_standalone_removed": int(search_counts[index]),
                "full_sample_standalone_removed": int(full_counts[index]),
                "holdout_standalone_removed": int(full_counts[index] - search_counts[index]),
                "recent_evidence": [
                    {
                        "window": window,
                        "lost": int(history["winner_masks"][index, -window:].sum()),
                        "opportunities": int(history["opportunities"][index, column]),
                    }
                    for column, window in enumerate(WINDOWS)
                ],
                "conditional_decision": selection["condition_decisions"][index],
            }
        )
    result["window_loss_rounds"] = [
        [
            number
            for number, lost in zip(history["window_rounds"][-window:], selection["winner_union_mask"][-window:])
            if lost
        ]
        for window in WINDOWS
    ]
    removed = removed_mask(packed, selection["selected_indices"])
    if int(removed[search].sum()) != selection["removed"]:
        raise RuntimeError("Selection and full-frame search subset counts differ")
    result.update(
        source_round=catalog["round_num"],
        search_sample_size=SEARCH_SIZE,
        full_sample_removed=int(removed.sum()),
        full_sample_size=SAMPLE_SIZE,
        holdout_removed=int(removed[holdout].sum()),
        holdout_size=HOLDOUT_SIZE,
        fallback_reason=None,
        validation=None,
    )
    return result, removed


def confirmed_profile(directory, number, target, prior, frame, search, holdout):
    """Confirm the entire earlier policy without selecting on its confirmation data."""
    origin = number - CONFIRMATION_WINDOW
    path = directory / "policies" / f"{origin}.json.gz"
    frozen = audit.read(directory / "policy_freezes" / f"{origin}.json")
    if frozen["round"] != origin or audit.digest(path) != frozen["policy_sha256"]:
        raise RuntimeError("Earlier policy changed after its issuance freeze")
    previous = rolling.read_gzip(path)
    if previous["round"] != origin or previous["train_until"] != origin - 1:
        raise RuntimeError("Wrong source policy cutoff for delayed confirmation")
    earlier = previous["profiles"][f"wilson_{target}"]
    clauses = earlier["clauses"]
    validation = validate_frozen_policy(
        clauses, prior, target_round=number, window=CONFIRMATION_WINDOW, target_percent=target
    )
    proposed = removed_mask(catalog_api.masks(frame, clauses), list(range(len(clauses))))
    reason = None
    if not validation["passed"]:
        reason = "unchanged_policy_confirmation_loss_exceeded"
    elif clauses and validation["zero_opportunity_condition_ids"]:
        reason = "unobserved_condition_in_confirmation"
    elif SEARCH_SIZE - int(proposed[search].sum()) < BUDGET:
        reason = "confirmed_policy_has_fewer_than_1000_optimization_sample_survivors"
    applied = clauses if reason is None else []
    removed = proposed if reason is None else np.zeros(SAMPLE_SIZE, dtype=bool)
    result = {
        "target_percent": target,
        "source_round": origin,
        "source_train_until": origin - 1,
        "source_profile": f"wilson_{target}",
        "source_policy_sha256": audit.digest(path),
        "source_selected_condition_ids": [row["id"] for row in clauses],
        "source_selection_count": len(clauses),
        "selected_indices": earlier["selected_indices"] if reason is None else [],
        "selected_indices_scope": "Original source-round catalogue; use clause IDs for current catalogue matching",
        "clauses": applied,
        "validation": validation,
        "fallback_reason": reason,
        "proposed_full_sample_removed": int(proposed.sum()),
        "removed": int(removed[search].sum()),
        "search_sample_size": SEARCH_SIZE,
        "full_sample_removed": int(removed.sum()),
        "full_sample_size": SAMPLE_SIZE,
        "holdout_removed": int(removed[holdout].sum()),
        "holdout_size": HOLDOUT_SIZE,
        "candidate_removal_percentage_cap": None,
        "min_tickets": BUDGET,
        "selection_changed_during_confirmation": False,
        "future_preservation_guaranteed": False,
    }
    return result, removed


def generate(directory, frames, number):
    prior = frames.prior(number)
    catalog = catalog_api.build_catalog(prior, round_num=number)
    historical = historical_masks(catalog, prior, WINDOWS)
    frame = (
        audit.prepare(frames.frame(EVALUATION_END)["candidates"], prior)
        if number == CURRENT_ROUND
        else frames.frame(number)
    )
    search, holdout, split = split_sample(frame)
    packed = catalog_api.masks(frame, catalog)
    search_packed = catalog_api.masks(source.subset_frame(frame, search), catalog)
    full_counts = audit.BITCOUNTS[packed].sum(axis=1, dtype=np.int64)
    search_counts = audit.BITCOUNTS[search_packed].sum(axis=1, dtype=np.int64)
    profiles, removed, decisions = {}, {}, {}
    methods = (("wilson", 0.95),) if number < EVALUATION_START else (("empirical", None), ("wilson", 0.95))
    for method, confidence in methods:
        for target in TARGETS:
            key = f"{method}_{target}"
            selection = select_policy(
                search_packed,
                historical,
                target,
                n_candidates=SEARCH_SIZE,
                min_tickets=BUDGET,
                confidence_level=confidence,
            )
            profiles[key], removed[key] = serial_selection(
                selection, catalog, historical, search_counts, full_counts, search, holdout, packed
            )
            decisions[key] = selection["condition_decisions"]
    if number >= EVALUATION_START:
        for target in TARGETS:
            key = f"confirmed_{target}"
            profiles[key], removed[key] = confirmed_profile(directory, number, target, prior, frame, search, holdout)
    policy = {
        "round": number,
        "train_until": number - 1,
        "catalog_counts": catalog["counts"],
        "reference_history_sha256": catalog["history_sha256"],
        "family_ledger": catalog["family_ledger"],
        "sample_split": split,
        "profiles": profiles,
    }
    if number == CURRENT_ROUND:
        references = {row["id"]: row for row in audit.read(audit.CURRENT_COUNTS)["rows"]}
        if set(references) != set(historical["condition_ids"]):
            raise RuntimeError("Current all-condition exact reference catalogue differs")
        rows = []
        for index, condition in enumerate(catalog["conditions"]):
            row = {
                **condition,
                "condition_name_ko": references[condition["id"]]["condition_name_ko"],
                "search_standalone_removed": int(search_counts[index]),
                "full_sample_standalone_removed": int(full_counts[index]),
                "holdout_standalone_removed": int(full_counts[index] - search_counts[index]),
                "exact_standalone_removed": references[condition["id"]]["whole_universe_raw_excluded"],
                "profiles": {},
            }
            for key in profiles:
                if key in decisions:
                    row["profiles"][key] = decisions[key][index]
                else:
                    selected_ids = {clause["id"] for clause in profiles[key]["clauses"]}
                    source_ids = set(profiles[key]["source_selected_condition_ids"])
                    row["profiles"][key] = {
                        "selected": condition["id"] in selected_ids,
                        "selected_in_earlier_policy": condition["id"] in source_ids,
                        "eligible": None,
                        "rejection_reasons": [profiles[key]["fallback_reason"]]
                        if condition["id"] in source_ids and profiles[key]["fallback_reason"]
                        else ["fixed_earlier_policy_no_current_reselection"]
                        if condition["id"] not in source_ids
                        else [],
                    }
            rows.append(row)
        rolling.write_gzip(directory / "all_conditions_1237.json.gz", rows)
    return frame, policy, removed


def issue(directory, frame, policy, removed):
    arrays = {}
    for key in PROFILES:
        allowed = ~removed[key]
        for mode in MODES:
            order = frame["orders"][mode]
            arrays[f"{key}_{mode}"] = order[allowed[order]][:BUDGET].astype(np.int32)
    for mode in MODES:
        arrays[f"{mode}_full"] = frame["orders"][mode][:BUDGET].astype(np.int32)
    for indices in arrays.values():
        if len(indices) != BUDGET or len(np.unique(indices)) != BUDGET:
            raise RuntimeError("Every arm must issue exactly 1000 distinct combinations")
    path = directory / "issued" / f"{policy['round']}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    frozen = {
        "round": policy["round"],
        "train_until": policy["train_until"],
        "target_graded": False,
        "policy_sha256": audit.digest(directory / "policies" / f"{policy['round']}.json.gz"),
        "issued_sha256": audit.digest(path),
        "arms": list(arrays),
        "tickets_each": BUDGET,
    }
    audit.write(path.with_suffix(".json"), frozen)
    return arrays, frozen


def summarize(evaluated):
    result = {}
    for arm in sorted({row["arm"] for row in evaluated}):
        rows = [row for row in evaluated if row["arm"] == arm]
        measured = source.summarize(rows)
        count = len(rows)
        measured.update(
            retention_percent=100 * measured["winning_combinations_retained"] / count,
            loss_rounds=[row["round"] for row in rows if not row["winning_combination_retained"]],
            mean_search_removed_percent=100 * sum(row["search_removed"] for row in rows) / (count * SEARCH_SIZE),
            mean_holdout_removed_percent=100 * sum(row["holdout_removed"] for row in rows) / (count * HOLDOUT_SIZE),
            mean_sample_removed_percent=100 * sum(row["sample_removed"] for row in rows) / (count * SAMPLE_SIZE),
            fallback_rounds=[row["round"] for row in rows if row["fallback_reason"]],
            empty_policy_rounds=[row["round"] for row in rows if row["profile"] and row["selected_count"] == 0],
            target_percent=rows[0]["target_percent"],
            fair_equal_budget_comparison=count == EVALUATION_END - EVALUATION_START + 1 and measured["full_budget"],
        )
        measured["observed_retention_target_met"] = (
            measured["target_percent"] is None or measured["retention_percent"] >= measured["target_percent"]
        )
        result[arm] = measured
    return result


def make_plan(watched):
    return {
        "interpretation": "Exploratory chronological replay of previously inspected history; not a fresh blind test",
        "profiles": {
            key: {
                "target_percent": int(key.rsplit("_", 1)[1]),
                "conditional_guard": "empirical every-window opportunity rate <= allowed loss",
                "confidence_level": None if key.startswith("empirical") else 0.95,
                "confidence_scope": "largest200 window, per-clause heuristic, no simultaneous guarantee",
                "confirmation_window": CONFIRMATION_WINDOW if key.startswith("confirmed") else None,
                "source_policy_age": CONFIRMATION_WINDOW if key.startswith("confirmed") else 0,
            }
            for key in PROFILES
        },
        "joint_historical_windows": list(WINDOWS),
        "warmup_rounds": [WARMUP_START, EVALUATION_START - 1],
        "evaluation_rounds": [EVALUATION_START, EVALUATION_END],
        "evaluation_draws": EVALUATION_END - EVALUATION_START + 1,
        "current_policy_round": CURRENT_ROUND,
        "tickets_per_arm_per_draw": BUDGET,
        "ranking_modes": list(MODES),
        "unfiltered_controls": [f"{mode}_full" for mode in MODES],
        "scope": "All65 source families, all discrete clauses; no family quota or percentage grid",
        "joint_constraint": "OR winner losses in EACH prior window <= floor(window*(100-target)/100)",
        "candidate_removal_percentage_cap": None,
        "issuance_constraint": "Reserve at least1000 candidates in20000 optimization sample",
        "candidate_split": {
            "sample": SAMPLE_SIZE,
            "optimization": SEARCH_SIZE,
            "holdout": HOLDOUT_SIZE,
            "seed_plus_target_round": SPLIT_SEED,
            "independent_of_rank_and_target_outcome": True,
            "holdout_used_for_policy_selection": False,
        },
        "confirmed_rule": (
            "Freeze B at n-30, validate unchanged on n-30..n-1, apply all or empty; "
            "also use empty if any clause has no confirmation opportunity or the current optimization20000 sample "
            "cannot issue1000"
        ),
        "confirmed_current_budget_gate_uses_holdout": False,
        "confirmed_holdout_note": (
            "The earlier policy is unchanged; its current1000-ticket capacity gate uses only the optimization20000 "
            "sample. The holdout10000 never determines a selection or gate"
        ),
        "reference_features": "Entire strictly prior history; no truncation of pattern references",
        "phase_order": "Freeze target policy, issued tickets and hashes before reading that target outcome",
        "model_training": "Reuse existing causally frozen ML orders; no new training or ranking selection",
        "search": "Greedy maximal feasible additions; no global optimality claim",
        "future_preservation_guaranteed": False,
        "production_changes": False,
        "watched_sha256": watched,
    }


def run(output=OUTPUT):
    started = time.perf_counter()
    output = Path(output).resolve()
    directory, records, watched = audit.inputs(output.name, output.parent)
    for path in (
        Path(__file__),
        audit.ROOT / "src/core/conditional_preservation_policy.py",
        audit.ROOT / "src/core/frozen_policy_validation.py",
        audit.ROOT / "src/core/joint_preservation_policy.py",
        audit.ROOT / "src/core/rolling_zero_loss_policy.py",
        audit.CURRENT_COUNTS,
    ):
        watched[str(path.resolve())] = audit.digest(path)
    audit.check_frozen(watched)
    audit.write(directory / "plan.json", make_plan(watched))
    frames = source.Frames(audit.SOURCE_RUN, records)
    evaluated, issuance, policy_issuance = [], [], []
    for number in range(WARMUP_START, CURRENT_ROUND + 1):
        frame, policy, removed = generate(directory, frames, number)
        path = directory / "policies" / f"{number}.json.gz"
        rolling.write_gzip(path, policy)
        policy_freeze = {
            "round": number,
            "train_until": number - 1,
            "policy_sha256": audit.digest(path),
            "target_outcome_used": False,
        }
        audit.write(directory / "policy_freezes" / f"{number}.json", policy_freeze)
        policy_issuance.append(policy_freeze)
        if number < EVALUATION_START:
            if (number - WARMUP_START + 1) % 10 == 0:
                LOGGER.info("Warmup %d/30 frozen (%.1fs)", number - WARMUP_START + 1, time.perf_counter() - started)
            continue
        if number == CURRENT_ROUND:
            audit.write(
                directory / "current_selection.json",
                {"round": number, "policy_sha256": audit.digest(path), "target_outcome_used": False},
            )
            break
        arrays, frozen = issue(directory, frame, policy, removed)
        issuance.append(frozen)
        winner = frames.winner(number)
        retained, failures = {}, {}
        for key in PROFILES:
            clauses = policy["profiles"][key]["clauses"]
            lost = catalog_api.masks(winner, clauses, packed=False)[:, 0]
            retained[key] = not bool(lost.any())
            failures[key] = [clause for clause, hit in zip(clauses, lost) if hit]
        frames.label(frame)
        arm_profiles = {f"{key}_{mode}": key for key in PROFILES for mode in MODES}
        for arm, indices in arrays.items():
            key = arm_profiles.get(arm)
            profile = policy["profiles"].get(key, {})
            row = source.grade_indices(frame, indices, True if key is None else retained[key])
            row.update(
                arm=arm,
                profile=key,
                target_percent=profile.get("target_percent"),
                search_removed=profile.get("removed", 0),
                search_sample_size=SEARCH_SIZE,
                holdout_removed=profile.get("holdout_removed", 0),
                holdout_size=HOLDOUT_SIZE,
                holdout_surviving_fraction=1 - profile.get("holdout_removed", 0) / HOLDOUT_SIZE,
                sample_removed=profile.get("full_sample_removed", 0),
                sample_size=SAMPLE_SIZE,
                selected_count=len(profile.get("clauses", [])),
                source_round=profile.get("source_round"),
                fallback_reason=profile.get("fallback_reason"),
                confirmation_passed=profile["validation"]["passed"] if profile.get("validation") else None,
                failure_conditions=[] if key is None else failures[key],
            )
            evaluated.append(row)
        if (
            audit.digest(path) != frozen["policy_sha256"]
            or audit.digest(directory / "issued" / f"{number}.npz") != frozen["issued_sha256"]
        ):
            raise RuntimeError("Frozen policy or tickets changed during target scoring")
        LOGGER.info(
            "Conditional comparison %d/90 graded (%.1fs)", number - EVALUATION_START + 1, time.perf_counter() - started
        )
    audit.check_frozen(watched)
    for frozen in policy_issuance:
        if audit.digest(directory / "policies" / f"{frozen['round']}.json.gz") != frozen["policy_sha256"]:
            raise RuntimeError("A frozen historical policy changed before the audit completed")
    audit.write(directory / "issuance.json", {"complete": True, "draws": issuance})
    audit.write(directory / "policy_issuance.json", {"complete": True, "draws": policy_issuance})
    result = {
        "complete": True,
        "plan_sha256": audit.digest(directory / "plan.json"),
        "issuance_sha256": audit.digest(directory / "issuance.json"),
        "policy_issuance_sha256": audit.digest(directory / "policy_issuance.json"),
        "evaluation_rounds": [EVALUATION_START, EVALUATION_END],
        "summary": summarize(evaluated),
        "draws": evaluated,
        "all_sources_inputs_unchanged": True,
        "production_changes": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    audit.write(directory / "evaluation.json", result)
    LOGGER.info("Conditional replay complete (%.1fs)", result["elapsed_seconds"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("replay",), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.output)


if __name__ == "__main__":
    main()
