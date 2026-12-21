"""Audit maximum candidate removal among previously saved filter finalists.

This is a retrospective change of objective, not a new global search or a
promotion experiment. Cached causal candidates and eight orders are reused.
"""

import argparse
import copy
import json
import logging
import math
from pathlib import Path
import time

import numpy as np

from src.core import discrete_condition_search as search
from src.scripts import compare_discrete_conditions as discrete


ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)
CUTOFFS = (1146, 1176, 1206)
CAPS = (0.10, 0.15, 0.20)
MODES = discrete.MODES
BUDGET = 1000
CANDIDATES = 30000
METRICS = ("any_prize", "four_plus")
PLAN = {
    "interpretation": "Retrospective objective audit after observing the previous ninety historical outcomes",
    "search_scope": "Only saved optimization.finalists; no new core, clause or numeric-boundary search",
    "cutoffs": list(CUTOFFS),
    "tuning_draws": 60,
    "selection_draws": 30,
    "outer_draws_per_block": 30,
    "candidates_per_draw": CANDIDATES,
    "tickets_per_draw": BUDGET,
    "fixed_loss_caps": list(CAPS),
    "cap_policy": "Evaluate each cap independently in BOTH inner windows; never prefer a stricter cap first",
    "allowed_losses": {
        "cap_10": {"training": 6, "selection": 3},
        "cap_15": {"training": 9, "selection": 4},
        "cap_20": {"training": 12, "selection": 6},
    },
    "filter_deduplication": "Canonical state plus sorted unique clause indices; ignore ranking mode",
    "filter_objective": [
        "maximum minimum of the two inner removal fractions",
        "maximum mean of the two inner removal fractions",
        "maximum minimum then mean inner winning-combination retention fraction",
        "fewest additional clauses",
        "ascending canonical filter id",
    ],
    "removal_denominators": {"training": 1800000, "selection": 900000},
    "mode_selection": "After fixing a filter, evaluate all eight modes on selection only; primary prize metric, "
    "other prize metric, retention, fixed mode order",
    "modes": list(MODES),
    "arms_per_cap": ["any", "four", "uniform"],
    "unavailable": "No feasible filter: null policy, empty issuance, zero tickets, null retention; no relaxation",
    "outer_protocol": "Store selected policies and all three blocks of issued tickets before outer grading",
    "comparators": "Reuse completed old_baseline and direct_any results; do not select using outer outcomes",
    "promotion": False,
    "production_changes": False,
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def cap_id(cap):
    return f"cap_{round(100 * cap):02d}"


def canonical_filter(policy):
    search.decode_state(policy["state"])
    clauses = policy.get("clauses", [])
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in clauses):
        raise ValueError("Clause indices must be nonnegative integers")
    return {"state": int(policy["state"]), "clauses": sorted(set(clauses))}


def pool_metrics(score, rounds, candidate_count=CANDIDATES):
    if len(score) != 6 or any(isinstance(value, bool) or int(value) != value or value < 0 for value in score):
        raise ValueError("Invalid saved six-column score")
    issued, any_prizes, four_prizes, available, insufficient, retained = map(int, score)
    if (
        not 0 <= four_prizes <= any_prizes <= issued <= rounds * BUDGET
        or available > rounds * candidate_count
        or insufficient > rounds
        or retained > rounds
    ):
        raise ValueError("Saved score outside its declared window or budget")
    return {
        "round_count": rounds,
        "tickets": issued,
        "full_budget": issued == rounds * BUDGET and insufficient == 0,
        "insufficient_rounds": insufficient,
        "candidate_sample_count": rounds * candidate_count,
        "sample_survivors_sum": available,
        "mean_sample_survivors": available / rounds,
        "removed_fraction": 1 - available / (rounds * candidate_count),
        "winning_combinations_retained": retained,
        "joint_excluded_rounds": rounds - retained,
        "joint_loss_fraction": (rounds - retained) / rounds,
        "retained_fraction": retained / rounds,
        "exact_full_pool_count": False,
    }


def deduplicate_filters(finalists, candidate_count=CANDIDATES):
    unique = {}
    for row in finalists:
        policy = canonical_filter(row["policy"])
        identifier = discrete.previous.digest_json(policy)[:20]
        training = pool_metrics(row["training_score"], 60, candidate_count)
        selection = pool_metrics(row["selection_score"], 30, candidate_count)
        if identifier in unique:
            saved = unique[identifier]
            if saved["policy"] != policy or saved["training"] != training or saved["selection"] != selection:
                raise ValueError("Mode duplicates disagree on filter-only pool or retention measurements")
            saved["source_finalist_ids"].append(row["id"])
            saved["source_modes"].append(row["policy"]["mode"])
        else:
            unique[identifier] = {
                "id": identifier,
                "policy": policy,
                "training": training,
                "selection": selection,
                "source_finalist_ids": [row["id"]],
                "source_modes": [row["policy"]["mode"]],
            }
    for row in unique.values():
        row["source_finalist_ids"] = sorted(set(row["source_finalist_ids"]))
        row["source_modes"] = sorted(set(row["source_modes"]))
    return sorted(unique.values(), key=lambda row: row["id"])


def compression_key(row):
    training, selection = row["training"], row["selection"]
    # Sixty/thirty fixed windows share the exact denominator after doubling
    # selection counts. Compare integers so equal fractions stay exact ties.
    survivors = (training["sample_survivors_sum"], 2 * selection["sample_survivors_sum"])
    retained = (training["winning_combinations_retained"], 2 * selection["winning_combinations_retained"])
    return (
        max(survivors),
        sum(survivors),
        -min(retained),
        -sum(retained),
        len(row["policy"]["clauses"]),
        row["id"],
    )


def select_compression_filter(finalists, cap, *, candidate_count=CANDIDATES):
    if isinstance(cap, bool) or not math.isfinite(cap) or not 0 <= cap <= 1:
        raise ValueError("Loss cap must be a finite fraction between zero and one")
    candidates = deduplicate_filters(finalists, candidate_count)
    eligible = []
    for row in candidates:
        reasons = []
        for window, rounds in (("training", 60), ("selection", 30)):
            score = row[window]
            if not score["full_budget"]:
                reasons.append(f"{window}_insufficient_budget")
            if score["joint_excluded_rounds"] > math.floor(rounds * cap + 1e-9):
                reasons.append(f"{window}_joint_loss_exceeds_cap")
        row["eligible"] = not reasons
        row["rejection_reasons"] = reasons
        if not reasons:
            eligible.append(row)
    chosen = copy.deepcopy(min(eligible, key=compression_key)) if eligible else None
    return {
        "cap": cap,
        "allowed_training_losses": math.floor(60 * cap + 1e-9),
        "allowed_selection_losses": math.floor(30 * cap + 1e-9),
        "status": "selected" if chosen else "infeasible",
        "reason": None if chosen else "No saved finalist meets both window loss caps and the full ticket budget",
        "saved_finalist_count": len(finalists),
        "unique_filter_count": len(candidates),
        "eligible_filter_count": len(eligible),
        "chosen_filter": chosen,
        "candidates": candidates,
    }


def select_rankers(selection_frames, chosen_filter):
    numbers = [frame["round"] for frame in selection_frames]
    if len(numbers) != 30 or any(b != a + 1 for a, b in zip(numbers, numbers[1:])):
        raise ValueError("Ranking selection requires exactly thirty consecutive chronological inner frames")
    policy = canonical_filter(chosen_filter["policy"])
    scores = {}
    for mode in MODES:
        if any(mode not in frame["orders"] for frame in selection_frames):
            raise ValueError(f"Missing required ranking mode: {mode}")
        scores[mode] = search.score_policy(selection_frames, {**policy, "mode": mode}, BUDGET).tolist()
        if pool_metrics(scores[mode], 30) != chosen_filter["selection"]:
            raise RuntimeError("Recomputed selection pool disagrees with saved finalist pool")
    chosen = {}
    for metric in METRICS:
        primary, other = (1, 2) if metric == "any_prize" else (2, 1)
        mode = min(
            MODES, key=lambda name: (-scores[name][primary], -scores[name][other], -scores[name][5], MODES.index(name))
        )
        chosen[metric] = {**policy, "mode": mode}
    return {"policies": chosen, "mode_scores": scores, "selection_rounds": numbers}


def literal_conditions(policy, shortlist, catalog):
    state = search.decode_state(policy["state"])
    selected = []
    for row in catalog:
        if row.get("context"):
            continue
        if (row["feature"] == "history_max_match" and row["op"] == "ge" and row["value"] == state["match_ge"]) or (
            row["feature"] == "odd_count" and row["op"] == "eq" and row["value"] in state["odd_reject_values"]
        ):
            selected.append(row)
    selected.extend(shortlist[index] for index in policy["clauses"])
    return {
        **state,
        "additional_clauses": [shortlist[index] for index in policy["clauses"]],
        "selected_conditions": selected,
        "mandatory_other_zero_rules_preserved": True,
    }


def source_hashes():
    return {
        **discrete.sources(),
        "src/scripts/compare_compression_finalists.py": discrete.previous.digest_file(Path(__file__)),
    }


def verify_inputs(manifest):
    if source_hashes() != manifest["source_sha256"]:
        raise RuntimeError("Source changed during compression audit")
    for name, expected in manifest["input_sha256"].items():
        if discrete.previous.digest_file(Path(name)) != expected:
            raise RuntimeError(f"Frozen compression audit input changed: {name}")
    if discrete.previous.digest_file(ROOT / "data/lotto_numbers.db") != manifest["database_before_sha256"]:
        raise RuntimeError("Original draw database changed")


def unavailable_grade(number, reason):
    return {
        "round": number,
        "tickets": 0,
        "full_budget": False,
        "rank_counts": {str(rank): 0 for rank in range(1, 6)},
        "any_prizes": 0,
        "four_plus_prizes": 0,
        "winning_combination_retained": None,
        "status": "unavailable",
        "reason": reason,
    }


def summarize(rows):
    ranks = {str(rank): sum(row["rank_counts"][str(rank)] for row in rows) for rank in range(1, 6)}
    missing = [row["round"] for row in rows if row.get("status") == "unavailable"]
    insufficient = [row["round"] for row in rows if not row["full_budget"]]
    tickets = sum(row["tickets"] for row in rows)
    any_prizes, four = sum(ranks.values()), sum(ranks[key] for key in ("1", "2", "3", "4"))
    return {
        "round_count": len(rows),
        "tickets": tickets,
        "full_budget": bool(rows) and not insufficient,
        "fair_equal_budget_comparison": len(rows) == 90 and not insufficient,
        "partial_only": bool(insufficient),
        "unavailable_rounds": missing,
        "insufficient_rounds": insufficient,
        "any_prizes": any_prizes,
        "four_plus_prizes": four,
        "rank_counts": ranks,
        "any_prize_percent": 100 * any_prizes / tickets if tickets else None,
        "four_plus_percent": 100 * four / tickets if tickets else None,
        "winning_rounds": sum(row["any_prizes"] > 0 for row in rows),
        "retention_evaluable_rounds": sum(row["winning_combination_retained"] is not None for row in rows),
        "winning_combinations_retained": sum(row["winning_combination_retained"] is True for row in rows),
        "winning_combinations_excluded": sum(row["winning_combination_retained"] is False for row in rows),
    }


def run(source_run, snapshot, output):
    started = time.perf_counter()
    source_run, snapshot, output = Path(source_run).resolve(), Path(snapshot).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Output must not exist; choose a new audit directory")
    try:
        output.relative_to(source_run)
    except ValueError:
        pass
    else:
        raise ValueError("Audit output must be outside the frozen source run")
    original = read(source_run / "manifest.json")
    generation = read(source_run / "generation.json")
    evaluation = read(source_run / "evaluation.json")
    if not generation.get("complete") or not evaluation.get("complete"):
        raise ValueError("Source experiment must be completed before this retrospective audit")
    if generation["manifest_sha256"] != discrete.previous.digest_file(source_run / "manifest.json"):
        raise RuntimeError("Source generation is not linked to its manifest")
    if discrete.previous.digest_file(snapshot) != original["snapshot_sha256"]:
        raise RuntimeError("Snapshot differs from the original experiment")
    current_sources = source_hashes()
    if any(current_sources.get(name) != expected for name, expected in original["source_sha256"].items()):
        raise RuntimeError("Original experiment source changed")
    input_paths = [
        source_run / name for name in ("manifest.json", "generation.json", "evaluation.json", "outer_generation.json")
    ]
    input_paths.append(snapshot)
    for cutoff in CUTOFFS:
        input_paths.extend(
            source_run / "blocks" / str(cutoff) / f"{name}.json"
            for name in ("optimization", "shortlist", "catalog", "selected")
        )
    manifest = {
        "plan": PLAN,
        "source_run": str(source_run),
        "snapshot": str(snapshot),
        "source_sha256": current_sources,
        "input_sha256": {str(path): discrete.previous.digest_file(path) for path in input_paths},
        "database_before_sha256": discrete.previous.digest_file(ROOT / "data/lotto_numbers.db"),
    }
    # This is written before choosing new filters, modes or grading any new tickets.
    discrete.write_json(output / "manifest.json", manifest)
    manifest_hash = discrete.previous.digest_file(output / "manifest.json")
    records = read(snapshot)
    all_arms = [f"{cap_id(cap)}_{suffix}" for cap in CAPS for suffix in ("any", "four", "uniform")]
    blocks = []
    for cutoff in CUTOFFS:
        directory, source_directory = output / "blocks" / str(cutoff), source_run / "blocks" / str(cutoff)
        optimization = read(source_directory / "optimization.json")
        shortlist, catalog = read(source_directory / "shortlist.json"), read(source_directory / "catalog.json")
        frozen_source = read(source_directory / "selected.json")
        for filename in ("optimization", "shortlist", "catalog"):
            if (
                discrete.previous.digest_file(source_directory / f"{filename}.json")
                != frozen_source[f"{filename}_sha256"]
            ):
                raise RuntimeError("Source finalist inputs disagree with source selected policy")
        selection_frames = []
        allowed_records = [row for row in records if row["round"] <= cutoff]
        for number in range(cutoff - 29, cutoff + 1):
            frame = discrete.label_frame(discrete.load_frame(source_run, number, generation), allowed_records)
            frame["masks"] = discrete.compile_for(frame, shortlist)
            frame["winner_masks"] = discrete.winner_masks(frame, shortlist)
            selection_frames.append(frame)
            if number % 10 == 0:
                LOGGER.info("compression block %d inner labels through %d", cutoff, number)
        cap_results, policies = {}, {}
        for cap in CAPS:
            name = cap_id(cap)
            result = select_compression_filter(optimization["finalists"], cap)
            chosen = result["chosen_filter"]
            if chosen:
                chosen["literal_conditions"] = literal_conditions(chosen["policy"], shortlist, catalog)
                modes = select_rankers(selection_frames, chosen)
                result["mode_scores"] = modes["mode_scores"]
                result["selection_rounds"] = modes["selection_rounds"]
                policies[f"{name}_any"] = modes["policies"]["any_prize"]
                policies[f"{name}_four"] = modes["policies"]["four_plus"]
                policies[f"{name}_uniform"] = {**chosen["policy"], "mode": "uniform"}
            else:
                result["mode_scores"] = {}
                for suffix in ("any", "four", "uniform"):
                    policies[f"{name}_{suffix}"] = None
            cap_results[name] = result
            LOGGER.info("compression block %d %s %s", cutoff, name, result["status"])
        del selection_frames
        selected = {
            "cutoff": cutoff,
            "caps": cap_results,
            "policies": policies,
            "source_shortlist_sha256": discrete.previous.digest_file(source_directory / "shortlist.json"),
            "source_optimization_sha256": discrete.previous.digest_file(source_directory / "optimization.json"),
        }
        discrete.write_json(directory / "selected.json", selected)
        issued, issuance = {}, []
        for number in range(cutoff + 1, cutoff + 31):
            frame = discrete.load_frame(source_run, number, generation)
            frame["masks"] = discrete.compile_for(frame, shortlist)
            for arm, policy in policies.items():
                if policy is None:
                    indices, survivors = np.empty(0, dtype=np.int64), None
                else:
                    indices, survivors = search.issue(frame, policy, BUDGET)
                if len(np.unique(indices)) != len(indices):
                    raise RuntimeError("Issued indices must be unique within a round")
                issued[f"{arm}_{number}"] = indices
                issuance.append(
                    {
                        "round": number,
                        "arm": arm,
                        "tickets": len(indices),
                        "sample_survivors": survivors,
                        "sample_candidates": len(frame["candidates"]),
                        "status": "unavailable" if policy is None else "issued",
                    }
                )
        np.savez_compressed(directory / "issued.npz", **issued)
        discrete.write_json(directory / "issuance.json", issuance)
        blocks.append(
            {
                "cutoff": cutoff,
                "selected_sha256": discrete.previous.digest_file(directory / "selected.json"),
                "issued_sha256": discrete.previous.digest_file(directory / "issued.npz"),
                "issuance_sha256": discrete.previous.digest_file(directory / "issuance.json"),
            }
        )
        LOGGER.info("compression block %d issuance frozen; elapsed %.1fs", cutoff, time.perf_counter() - started)
    discrete.write_json(
        output / "outer_generation.json",
        {"complete": True, "manifest_sha256": manifest_hash, "blocks": blocks, "arms": all_arms},
    )
    verify_inputs(manifest)
    rows = {arm: [] for arm in all_arms}
    for block in blocks:
        cutoff = block["cutoff"]
        directory = output / "blocks" / str(cutoff)
        for filename in ("selected.json", "issued.npz", "issuance.json"):
            if discrete.previous.digest_file(directory / filename) != block[f"{Path(filename).stem}_sha256"]:
                raise RuntimeError("Frozen issuance or selected policy changed before grading")
        selected = read(directory / "selected.json")
        shortlist = read(source_run / "blocks" / str(cutoff) / "shortlist.json")
        with np.load(directory / "issued.npz", allow_pickle=False) as archive:
            issued = {key: archive[key] for key in archive.files}
        for number in range(cutoff + 1, cutoff + 31):
            frame = discrete.label_frame(discrete.load_frame(source_run, number, generation), records)
            frame["winner_masks"] = discrete.winner_masks(frame, shortlist)
            for arm, policy in selected["policies"].items():
                if policy is None:
                    row = unavailable_grade(number, selected["caps"][arm.rsplit("_", 1)[0]]["reason"])
                else:
                    retained = search.winner_retained(frame, policy["state"], policy["clauses"])
                    row = discrete.grade(frame, issued[f"{arm}_{number}"], retained)
                    row["status"] = "graded"
                rows[arm].append(row)
        block["summary"] = {
            arm: summarize([row for row in values if cutoff < row["round"] <= cutoff + 30])
            for arm, values in rows.items()
        }
        LOGGER.info("compression block %d graded", cutoff)
    verify_inputs(manifest)
    if discrete.previous.digest_file(output / "manifest.json") != manifest_hash:
        raise RuntimeError("Audit manifest changed")
    comparators = {
        name: {"totals": evaluation["totals"][name], "rows": evaluation["rows"][name]}
        for name in ("old_baseline", "direct_any", "uniform_full", "uniform_same_pool")
    }
    result = {
        "complete": True,
        "interpretation": PLAN["interpretation"],
        "search_scope": PLAN["search_scope"],
        "manifest_sha256": manifest_hash,
        "blocks": blocks,
        "rows": rows,
        "totals": {arm: summarize(values) for arm, values in rows.items()},
        "comparators": comparators,
        "promotion": {"promoted": False, "eligible": None, "reason": "Descriptive objective audit only"},
        "source_unchanged": True,
        "production_changed": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    discrete.write_json(output / "evaluation.json", result)
    LOGGER.info("compression audit complete %.1fs", result["elapsed_seconds"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=ROOT / "reports/discrete_conditions_20260906/run")
    parser.add_argument(
        "--snapshot", type=Path, default=ROOT / "reports/balanced_methods_20260906/run/draws.snapshot.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reports/compression_finalists_20260906/run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.source_run, args.snapshot, args.output)


if __name__ == "__main__":
    main()
