"""Chronological comparisons of joint-loss thresholds and causal ticket selectors.

This runner keeps the source snapshot, generated ranks, train-selected policies,
and issued tickets separate. Previously inspected historical draws are explicitly
retrospective. No production settings are changed by this experiment.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np
import yaml

from src.backtesting.historical_blind_replay import CODE_FILES, HistoryView, _snapshot, _write_json
from src.core import automatic_thresholds as auto


ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)
MODES = ("uniform", "bayesian", "ml", "blend", "tree", "pattern")
EXTRA_SOURCES = (
    "src/ml/causal_candidate_ranker.py",
    "src/core/balanced_thresholds.py",
    "src/core/coverage_portfolio.py",
    "src/scripts/compare_balanced_methods.py",
)
BLOCK_CUTOFFS = (1146, 1176, 1206)
FIXED_SETTINGS = {
    "auto-seed": 20260905,
    "auto-step-percent": 0.1,
    "auto-max-percent": 50.0,
    "auto-coordinate-passes": 2,
    "auto-metric": "any_prize",
    "occurrence-pattern-source": "legacy_extended",
    "occurrence-include-repeats": True,
    "occurrence-max-repeat-length": 4,
}


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def source_hashes():
    return {name: digest_file(ROOT / name) for name in sorted(set(CODE_FILES) | set(EXTRA_SOURCES))}


def assert_frozen(output, manifest):
    if source_hashes() != manifest["source_sha256"]:
        raise RuntimeError("Experiment source changed after freeze")
    for name, digest in manifest["frozen_files"].items():
        if digest_file(output / name) != digest:
            raise RuntimeError(f"Frozen input changed: {name}")


def generate_frame(prior_records, round_num, config):
    """Accept only earlier records; no target number is passed to ranking."""
    from src.ml.causal_candidate_ranker import prepare_candidate_orders

    history = HistoryView(prior_records, round_num).get_all_numbers()
    if history[-1][0] != round_num - 1:
        raise ValueError("Target lacks its immediately preceding draw")
    candidates = auto.sample_candidates(config["auto-seed"], round_num, config["auto-candidate-count"])
    families, ticks = auto.family_activation_ticks(candidates, history, config)
    orders, diagnostics = prepare_candidate_orders(candidates, history, round_num=round_num, seed=config["auto-seed"])
    if set(orders) != set(MODES):
        raise ValueError("Every declared ranking mode must be generated")
    for order in orders.values():
        if not np.array_equal(np.sort(order), np.arange(len(candidates))):
            raise ValueError("Ranking is not a complete candidate permutation")
    arrays = {"candidates": candidates, "ticks": ticks, **{f"order_{mode}": orders[mode] for mode in MODES}}
    metadata = {
        "round": round_num,
        "train_until": round_num - 1,
        "family_names": list(families),
        "modes": list(MODES),
        "history_count": len(history),
        "candidate_sha256": hashlib.sha256(candidates.tobytes()).hexdigest(),
        "models": diagnostics,
        "labels_used": False,
    }
    return arrays, metadata


def save_frame(output, number, arrays, metadata, manifest_hash):
    path = output / "frames" / f"{number}.npz"
    np.savez_compressed(path, **arrays)
    metadata = {**metadata, "array_sha256": digest_file(path), "manifest_sha256": manifest_hash}
    metadata["metadata_sha256"] = digest_json(metadata)
    _write_json(path.with_suffix(".json"), metadata)
    return {"round": number, "array_sha256": metadata["array_sha256"], "metadata_sha256": metadata["metadata_sha256"]}


def load_frame(output, number, generation):
    """Verify saved arrays against the original generation ledger."""
    frozen = next(row for row in generation["frames"] if row["round"] == number)
    path = output / "frames" / f"{number}.npz"
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    expected_meta = metadata.pop("metadata_sha256")
    if expected_meta != frozen["metadata_sha256"] or digest_json(metadata) != expected_meta:
        raise RuntimeError("Frame metadata changed")
    if metadata["manifest_sha256"] != generation["manifest_sha256"]:
        raise RuntimeError("Frame belongs to another experiment")
    if digest_file(path) != frozen["array_sha256"] or metadata["array_sha256"] != frozen["array_sha256"]:
        raise RuntimeError("Frame arrays changed")
    if metadata["round"] != number or metadata["train_until"] != number - 1 or metadata["labels_used"]:
        raise RuntimeError("Invalid frame chronology")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return {
        "round": number,
        "train_until": number - 1,
        "candidates": arrays["candidates"],
        "ticks": arrays["ticks"],
        "orders": {mode: arrays[f"order_{mode}"] for mode in MODES},
        "families": metadata["family_names"],
        "candidate_sha256": metadata["candidate_sha256"],
        "model_metadata": metadata["models"],
    }


def label_frame(frame, records, config):
    """Called only for an allowed inner window, or after outer tickets freeze."""
    number = frame["round"]
    target = next(row for row in records if row["round"] == number)
    history = HistoryView([row for row in records if row["round"] < number], number).get_all_numbers()
    families, ticks = auto.family_activation_ticks(np.asarray([target["numbers"]], dtype=np.uint8), history, config)
    if list(families) != frame["families"]:
        raise RuntimeError("Winning-combination family order changed")
    return {
        **frame,
        "hits": np.isin(frame["candidates"], target["numbers"]).sum(axis=1).astype(np.uint8),
        "winner_ticks": ticks[:, 0],
        "bonus_hits": np.any(frame["candidates"] == target["bonus_number"], axis=1),
    }


def issue(frame, policy, config, variant="rank"):
    """Apply all exclusions before either rank or portfolio selection."""
    from src.core.coverage_portfolio import select_portfolio

    threshold = np.asarray(policy["threshold_ticks"], dtype=np.uint16)
    if threshold.shape != (len(frame["families"]),):
        raise ValueError("Threshold vector has the wrong family count")
    allowed = np.all(frame["ticks"] > threshold[:, None], axis=0)
    allowed_indices = np.flatnonzero(allowed)
    budget = config["auto-tickets"]
    order = frame["orders"][policy["selection_mode"]]
    ranked = order[allowed[order]]
    if len(ranked) < budget:
        return ranked, {"full_budget": False, "survivors": len(ranked), "variant": variant}
    if variant == "rank":
        selected, diagnostics = ranked[:budget], {}
    elif variant == "coverage":
        local = np.full(len(allowed), -1, dtype=np.int32)
        local[allowed_indices] = np.arange(len(allowed_indices))
        picked, diagnostics = select_portfolio(frame["candidates"][allowed_indices], local[ranked], budget=budget)
        selected = allowed_indices[picked]
    else:
        raise ValueError("Unknown portfolio variant")
    if len(np.unique(selected)) != budget or not np.all(allowed[selected]):
        raise RuntimeError("Selector violated budget, uniqueness or filters")
    return selected, {**diagnostics, "full_budget": True, "survivors": len(ranked), "variant": variant}


def grade_indices(frame, selected, policy, config):
    hits = frame["hits"][selected]
    bonus = frame["bonus_hits"][selected]
    ranks = {
        "1": int(np.sum(hits == 6)),
        "2": int(np.sum((hits == 5) & bonus)),
        "3": int(np.sum((hits == 5) & ~bonus)),
        "4": int(np.sum(hits == 4)),
        "5": int(np.sum(hits == 3)),
    }
    return {
        "round": frame["round"],
        "tickets": len(selected),
        "full_budget": len(selected) == config["auto-tickets"],
        "rank_counts": ranks,
        "any_prizes": sum(ranks.values()),
        "four_plus_prizes": sum(value for key, value in ranks.items() if key != "5"),
        "winning_combination_retained": bool(np.all(frame["winner_ticks"] > np.asarray(policy["threshold_ticks"]))),
    }


def summarize(rows, budget):
    count = len(rows)
    complete = bool(count and all(row["full_budget"] for row in rows))
    ranks = {str(rank): sum(row["rank_counts"][str(rank)] for row in rows) for rank in range(1, 6)}
    return {
        "round_count": count,
        "tickets": sum(row["tickets"] for row in rows),
        "full_budget": complete,
        "partial_only": not complete,
        "any_prizes": sum(ranks.values()),
        "four_plus_prizes": sum(value for key, value in ranks.items() if key != "5"),
        "rank_counts": ranks,
        "any_prize_percent": 100 * sum(ranks.values()) / (count * budget) if complete else None,
        "winning_rounds": sum(row["any_prizes"] > 0 for row in rows),
        "winning_combinations_retained": sum(row["winning_combination_retained"] for row in rows),
        "insufficient_rounds": [row["round"] for row in rows if not row["full_budget"]],
    }


def choose_variant(frames, policy, metric, config):
    results = {}
    for variant in ("rank", "coverage"):
        rows = []
        for frame in frames:
            selected, _ = issue(frame, policy, config, variant)
            rows.append(grade_indices(frame, selected, policy, config))
        results[variant] = summarize(rows, config["auto-tickets"])
    key = "any_prizes" if metric == "any_prize" else "four_plus_prizes"
    selected_variant = max(
        results,
        key=lambda variant: (
            results[variant]["full_budget"],
            results[variant][key],
            results[variant]["winning_rounds"],
            variant == "rank",
        ),
    )
    return {"variant": selected_variant, "selection_only_scores": results, "metric": metric}


def promotion_decision(blocks, rows_by_arm, seed):
    """Predeclared primary comparator; paired rounds, never individual tickets."""
    baseline = rows_by_arm["baseline"]
    challenger = rows_by_arm["balanced_any"]
    if len(challenger) != len(baseline) or not challenger:
        return {"eligible": False, "reason": "missing_challenger", "promoted": False}
    if [r["round"] for r in baseline] != [r["round"] for r in challenger]:
        raise ValueError("Paired comparison requires matching target rounds")
    if (
        [row["round"] for row in baseline] != list(range(1147, 1237))
        or [block.get("cutoff") for block in blocks] != list(BLOCK_CUTOFFS)
        or any(row["tickets"] != 1000 for row in baseline + challenger)
        or any("balanced_any" not in block["summary"] for block in blocks)
    ):
        return {"eligible": False, "reason": "incomplete_preregistered_scope_or_budget", "promoted": False}
    delta = np.asarray([c["any_prizes"] - b["any_prizes"] for b, c in zip(baseline, challenger)])
    rng = np.random.default_rng(seed)
    # Resample paired rounds within each predeclared chronological block.
    block_arrays = [delta[index : index + 30] for index in range(0, len(delta), 30)]
    total_samples = np.zeros(20000)
    for values in block_arrays:
        total_samples += rng.choice(values, size=(len(total_samples), len(values)), replace=True).sum(axis=1)
    ci = np.quantile(total_samples, [0.025, 0.975]).tolist()
    full = all(row["full_budget"] for row in baseline + challenger)
    any_delta = int(delta.sum())
    four_delta = sum(c["four_plus_prizes"] - b["four_plus_prizes"] for b, c in zip(baseline, challenger))
    retained = sum(row["winning_combination_retained"] for row in challenger)
    base_retained = sum(row["winning_combination_retained"] for row in baseline)
    block_retention = all(
        b["summary"]["balanced_any"]["winning_combinations_retained"]
        >= max(27, b["summary"]["baseline"]["winning_combinations_retained"])
        for b in blocks
        if "balanced_any" in b["summary"]
    )
    non_worse_blocks = sum(
        b["summary"].get("balanced_any", {}).get("any_prizes", -1) >= b["summary"]["baseline"]["any_prizes"]
        for b in blocks
    )
    checks = {
        "complete_equal_budget": full,
        "any_prizes_non_worse": any_delta >= 0,
        "four_plus_non_worse": four_delta >= 0,
        "winning_combination_non_worse": retained >= base_retained,
        "winning_combination_at_least_90_percent": retained >= 0.9 * len(challenger),
        "each_block_retention_non_worse_and_90_percent": block_retention,
        "at_least_two_non_worse_blocks": non_worse_blocks >= 2,
        "paired_round_difference_ci_positive": ci[0] > 0,
    }
    return {
        "eligible": all(checks.values()),
        "checks": checks,
        "any_prize_difference": any_delta,
        "four_plus_difference": four_delta,
        "paired_round_bootstrap_total_difference_95_interval": ci,
        "bootstrap_repetitions": 20000,
        "bootstrap_unit": "paired_draw_within_chronological_block",
        "promoted": False,
        "scope": "retrospective procedure comparison; not a future probability guarantee",
    }


def run(snapshot, output_dir, config_path, plan_path):
    from src.core.balanced_thresholds import optimize_frames

    started = time.perf_counter()
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("Use a new experiment output directory")
    output.mkdir(parents=True)
    (output / "frames").mkdir()
    (output / "blocks").mkdir()
    frozen_inputs = {
        "draws.snapshot.json": Path(snapshot).read_bytes(),
        "config.yaml": Path(config_path).read_bytes(),
        "PLAN.md": Path(plan_path).read_bytes(),
    }
    for name, contents in frozen_inputs.items():
        (output / name).write_bytes(contents)
    records = _snapshot(frozen_inputs["draws.snapshot.json"])
    config = auto.validate_settings(yaml.safe_load(frozen_inputs["config.yaml"]))
    config.update({"balanced-loss-budgets": [0.05, 0.10, 0.20]})
    if config["auto-tickets"] != 1000 or config["auto-candidate-count"] != 30000:
        raise ValueError("Preregistered comparison requires 1000 tickets and 30000 candidates")
    if config["auto-tuning-rounds"] != 60 or config["auto-selection-rounds"] != 30:
        raise ValueError("Preregistered windows require 60 tuning and 30 selection draws")
    for name, expected in FIXED_SETTINGS.items():
        if config[name] != expected:
            raise ValueError(f"Preregistered {name} requires {expected}")
    if records[-1]["round"] < 1236:
        raise ValueError("Snapshot does not include the final test block")
    before = digest_file(ROOT / "data/lotto_numbers.db")
    manifest = {
        "source_sha256": source_hashes(),
        "frozen_files": {name: digest_file(output / name) for name in frozen_inputs},
        "config": config,
        "cutoffs": list(BLOCK_CUTOFFS),
        "frame_rounds": list(range(1057, 1237)),
        "modes": list(MODES),
        "primary_arm": "balanced_any",
        "database_before_sha256": before,
        "interpretation": "Retrospective rolling-origin comparison with previously inspected history",
    }
    manifest_hash = digest_json(manifest)
    _write_json(output / "manifest.json", manifest)
    frame_records = []
    generation_started = time.perf_counter()
    for number in manifest["frame_rounds"]:
        arrays, metadata = generate_frame([r for r in records if r["round"] < number], number, config)
        frame_records.append(save_frame(output, number, arrays, metadata, manifest_hash))
        assert_frozen(output, manifest)
        LOGGER.info("[공통 후보 준비] %s/180 대상 %s회, 6모드, 이전 자료만 사용", len(frame_records), number)
    generation = {
        "complete": True,
        "frames": frame_records,
        "manifest_sha256": manifest_hash,
        "elapsed_seconds": time.perf_counter() - generation_started,
    }
    _write_json(output / "generation.json", generation)
    rows_by_arm = {
        arm: [] for arm in ("baseline", "balanced_any", "balanced_four", "uniform_full", "uniform_same_pool")
    }
    blocks = []
    labeled_cache = {}

    def training_frame(number):
        if number not in labeled_cache:
            labeled_cache[number] = label_frame(load_frame(output, number, generation), records, config)
        return labeled_cache[number]

    for cutoff in BLOCK_CUTOFFS:
        block_started = time.perf_counter()
        block_dir = output / "blocks" / str(cutoff)
        block_dir.mkdir()
        LOGGER.info("[개별 최적화 시작] 학습마감 %s회, 튜닝60회+선택30회", cutoff)
        tune = [training_frame(n) for n in range(cutoff - 89, cutoff - 29)]
        selection = [training_frame(n) for n in range(cutoff - 29, cutoff + 1)]
        optimization = optimize_frames(tune, selection, config)
        _write_json(block_dir / "optimization.json", optimization)
        baseline = optimization["baseline_selected"]
        if baseline is None:
            raise RuntimeError("No feasible original baseline; cannot run an equal-budget comparison")
        policies = {"baseline": {**baseline, "variant": "rank"}}
        variant_scores = {}
        for metric, arm in (("any_prize", "balanced_any"), ("four_plus", "balanced_four")):
            policy = optimization["selected"].get(metric)
            if policy is not None:
                variant_scores[arm] = choose_variant(selection, policy, metric, config)
                policies[arm] = {**policy, "variant": variant_scores[arm]["variant"]}
        selection_record = {
            "cutoff": cutoff,
            "policies": policies,
            "variant_scores": variant_scores,
            "manifest_sha256": manifest_hash,
            "target_labels_used": False,
        }
        selection_hash = digest_json(selection_record)
        _write_json(block_dir / "selected.json", selection_record)
        # Generate and serialize every outer ticket before entering outer grading.
        issued, issued_meta = {}, []
        for number in range(cutoff + 1, cutoff + 31):
            frame = load_frame(output, number, generation)
            for arm, policy in policies.items():
                chosen, diagnostics = issue(frame, policy, config, policy["variant"])
                issued[f"{number}_{arm}"] = chosen
                issued_meta.append({"round": number, "arm": arm, "diagnostics": diagnostics})
            issued[f"{number}_uniform_full"] = frame["orders"]["uniform"][: config["auto-tickets"]]
            same_pool = {**baseline, "selection_mode": "uniform"}
            issued[f"{number}_uniform_same_pool"] = issue(frame, same_pool, config)[0]
        ticket_path = block_dir / "issued.npz"
        np.savez_compressed(ticket_path, **issued)
        ticket_sha = digest_file(ticket_path)
        _write_json(
            block_dir / "issued.json",
            {
                "selection_sha256": selection_hash,
                "array_sha256": ticket_sha,
                "metadata": issued_meta,
                "labels_used": False,
            },
        )
        assert_frozen(output, manifest)
        if digest_json(json.loads((block_dir / "selected.json").read_text(encoding="utf-8"))) != selection_hash:
            raise RuntimeError("Policy changed before outer grading")
        if digest_file(ticket_path) != ticket_sha:
            raise RuntimeError("Issued arrays changed before grading")
        block_rows = {arm: [] for arm in rows_by_arm}
        with np.load(ticket_path, allow_pickle=False) as stored:
            for number in range(cutoff + 1, cutoff + 31):
                frame = label_frame(load_frame(output, number, generation), records, config)
                grade_policies = {
                    **policies,
                    "uniform_full": {"threshold_ticks": [-1] * len(frame["families"])},
                    "uniform_same_pool": baseline,
                }
                for arm, policy in grade_policies.items():
                    row = grade_indices(frame, stored[f"{number}_{arm}"], policy, config)
                    block_rows[arm].append(row)
                    rows_by_arm[arm].append(row)
        block = {
            "cutoff": cutoff,
            "summary": {arm: summarize(rows, config["auto-tickets"]) for arm, rows in block_rows.items() if rows},
            "rows": block_rows,
            "policies": policies,
            "variant_scores": variant_scores,
            "elapsed_seconds": time.perf_counter() - block_started,
            "selection_sha256": selection_hash,
            "tickets_sha256": ticket_sha,
        }
        _write_json(block_dir / "evaluation.json", block)
        blocks.append(block)
        _write_json(output / "progress.json", {"complete": False, "blocks": blocks})
        LOGGER.info(
            "[외부30회 완료] %s~%s회 %s",
            cutoff + 1,
            cutoff + 30,
            {arm: row["any_prizes"] for arm, row in block["summary"].items()},
        )
        # Keep only cache entries needed by the next overlapping inner window.
        labeled_cache = {number: frame for number, frame in labeled_cache.items() if number >= cutoff - 59}
    assert_frozen(output, manifest)
    after = digest_file(ROOT / "data/lotto_numbers.db")
    if before != after:
        raise RuntimeError("Production draw database changed during the experiment")
    result = {
        "complete": True,
        "manifest_sha256": manifest_hash,
        "blocks": blocks,
        "summary": {arm: summarize(rows, config["auto-tickets"]) for arm, rows in rows_by_arm.items()},
        "rows": rows_by_arm,
        "promotion": promotion_decision(blocks, rows_by_arm, config["auto-seed"]),
        "generation_seconds": generation["elapsed_seconds"],
        "elapsed_seconds": time.perf_counter() - started,
        "database_before_sha256": before,
        "database_after_sha256": after,
    }
    _write_json(output / "evaluation.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/historical_filter_policy.yaml")
    parser.add_argument("--plan", default="reports/balanced_methods_20260906/PLAN.md")
    args = parser.parse_args()
    log_path = Path(args.output_dir).resolve().parent / "comparison.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
    )
    result = run(args.snapshot, args.output_dir, args.config, args.plan)
    print(
        json.dumps(
            {"complete": result["complete"], "summary": result["summary"], "promotion": result["promotion"]},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
