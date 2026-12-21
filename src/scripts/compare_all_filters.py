"""All-family joint exclusion search, chronological checks and learning ablation.

The source experiment's candidate samples and eight causal rankings are reused.
No legacy baseline mask is applied. All catalog clauses participate in search.
"""

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
import time

import joblib
import numpy as np

from src.core import all_filter_search as search
from src.core import comprehensive_filter_catalog as catalog_api
from src.core import discrete_filter_conditions as legacy_features
from src.ml.conditional_pool_ranker import fit_conditional_ranker, rank_survivors
from src.scripts import compare_discrete_conditions as source


ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)
MODES = source.MODES
CUTOFFS = (1146, 1176, 1206)
BUDGET = 1000
PROBE = 2048
NEW_SOURCES = (
    "src/core/all_filter_search.py",
    "src/core/comprehensive_filter_catalog.py",
    "src/ml/conditional_pool_ranker.py",
    "src/scripts/compare_all_filters.py",
)
PLAN = {
    "interpretation": "Retrospective chronological study; these outcomes were inspected in earlier work",
    "cutoffs": list(CUTOFFS),
    "tune_draws": 60,
    "selection_draws": 30,
    "outer_draws_per_block": 30,
    "tickets_per_draw": BUDGET,
    "candidates_per_draw": 30000,
    "search_probe_per_draw": PROBE,
    "probe_choice": "First 2048 indices of the frozen uniform random order, not lexicographic candidate prefix",
    "catalog": "All supplied families and clauses; no per-family shortlist or historical loss cutoff",
    "implicit_exclusions": [],
    "beam_per_integer_loss": 2,
    "max_search_steps": 64,
    "search": "Every add condition and selected-condition removals; distinct training union masks per loss bucket",
    "global_optimum_claim": False,
    "finalist_archive": (
        "Preserve intermediate policies: two masks per loss and count bucket 0/1/2/3-4/5-8/9-16/17-32/33-64"
    ),
    "probe_minimum_survivors": math.ceil(PROBE * BUDGET / 30000),
    "budget_scope": "Probe and 30000-sample compatibility only, not proof the full 8145060 universe is exhausted",
    "finalists": "Re-evaluate complete 30000 candidates in tune and selection; separately log non-probe counts",
    "risk_curve": "All integer capacities 0..60 for max(tune lost, 2*selection lost); no fixed risk ceiling",
    "compression_choice": "Maximize min(tune removal fraction, selection removal fraction) at each capacity",
    "compression_balance": "Maximize min(tune removal-minus-loss, selection removal-minus-loss); equal weights",
    "compression_balance_ties": "Lower max loss fraction, fewer clauses, stable policy id",
    "prize_choice": "Selection prize count, other prize count, minimum inner compression, lower loss, complexity, id",
    "conditional_models": "Survivor-trained HGB any/four and unfiltered-trained identical HGB controls",
    "conditional_filters": "Filters selected by existing eight ranks for prize_any, prize_four and compression_balance",
    "outer_arm_recipe": (
        "61 capacities x any/four/uniform, fixed primaries, same-filter 8+4 controls, every source-family removal"
    ),
    "unavailable": "Unavailable model: zero tickets, null winner retention, incomplete sample budget",
    "family_removal": "Remove selected clauses linked to each source family including aliases; hold ranking fixed",
    "every_condition_outer_audit": (
        "After issuance freeze: every clause's standalone and marginal-on-improved-any removal and winner-loss rounds"
    ),
    "model_scope": (
        "Existing 8 ranks update per draw; HGB freezes on tune60. Matched HGB controls isolate the training pool"
    ),
    "phase_order": "Freeze training search before selection; freeze all outer issuances before any outer grading",
    "production_changes": False,
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    source.write_json(Path(path), value)


def digest(path):
    return source.previous.digest_file(path)


def policy_id(clauses, catalog):
    return source.previous.digest_json(sorted(catalog["conditions"][index]["id"] for index in clauses))[:20]


class Frames:
    """Only this adapter loads the existing frozen candidate frame files."""

    def __init__(self, source_run, records):
        self.source_run, self.records = Path(source_run), records
        self.generation = read(self.source_run / "generation.json")

    def prior(self, number):
        return [(row["round"], row["numbers"]) for row in self.records if row["round"] < number]

    def frame(self, number):
        frame = source.load_frame(self.source_run, number, self.generation)
        frame["train_until"] = number - 1
        return catalog_api.augment_frame(frame, self.prior(number))

    def label(self, frame):
        target = next(row for row in self.records if row["round"] == frame["round"])
        frame["hits"] = np.isin(frame["candidates"], target["numbers"]).sum(axis=1).astype(np.uint8)
        frame["bonus_hits"] = np.any(frame["candidates"] == target["bonus_number"], axis=1)
        return target

    def winner(self, number):
        target = next(row for row in self.records if row["round"] == number)
        candidates = np.asarray([target["numbers"]], dtype=np.uint8)
        prepared = legacy_features.prepare_conditions(candidates, self.prior(number), round_num=number)
        frame = {
            "round": number,
            "train_until": number - 1,
            "candidates": candidates,
            "values": prepared["values"],
            "availability": prepared["availability"],
            "current_runs": prepared["current_runs"],
        }
        return catalog_api.augment_frame(frame, self.prior(number))


def subset_frame(frame, indices):
    return {
        **frame,
        "candidates": frame["candidates"][indices],
        "values": {name: values[indices] for name, values in frame["values"].items()},
    }


def build_probe(frames, rounds, catalog, directory):
    count = len(catalog["conditions"])
    packed = np.zeros((count, len(rounds) * PROBE // 8), dtype=np.uint8)
    winners = np.zeros(count, dtype=np.uint64)
    for offset, number in enumerate(rounds):
        frame = frames.frame(number)
        indices = frame["orders"]["uniform"][:PROBE]
        probe = subset_frame(frame, indices)
        start, end = offset * PROBE // 8, (offset + 1) * PROBE // 8
        packed[:, start:end] = catalog_api.masks(probe, catalog)
        winner = catalog_api.masks(frames.winner(number), catalog)[:, 0] & np.uint8(1)
        winners |= winner.astype(np.uint64) << np.uint64(offset)
        if (offset + 1) % 10 == 0:
            LOGGER.info("probe %d/%d, %d conditions", offset + 1, len(rounds), count)
    np.savez_compressed(directory / "training_probe.npz", candidate_masks=packed, winner_bits=winners)
    return search.to_words(packed), winners


def policy_allowed(frame, catalog, policies):
    """Evaluate actual OR unions; the old base_allowed field is never used."""
    used = sorted({index for policy in policies for index in policy["clauses"]})
    count = len(frame["candidates"])
    result = np.ones((len(policies), count), dtype=bool)
    if not used:
        return result
    mapping = {value: index for index, value in enumerate(used)}
    packed = catalog_api.masks(frame, [catalog["conditions"][index] for index in used])
    words = search.to_words(packed)
    for index, policy in enumerate(policies):
        local = np.asarray([mapping[value] for value in policy["clauses"]], dtype=np.int64)
        union = search.union_rows(words, local).view(np.uint8)
        result[index] = ~np.unpackbits(union, bitorder="little", count=count).astype(bool)
    return result


def score_frames(frames, rounds, catalog, policies):
    totals = np.zeros((len(policies), len(MODES), 6), dtype=np.int64)
    per_draw = []
    for number in rounds:
        frame = frames.frame(number)
        frames.label(frame)
        allowed = policy_allowed(frame, catalog, policies)
        scores = search.grade_orders(
            allowed,
            np.asarray([frame["orders"][mode] for mode in MODES]),
            frame["hits"],
            BUDGET,
        )
        kept = policy_allowed(frames.winner(number), catalog, policies)[:, 0]
        totals[:, :, :4] += scores
        totals[:, :, 4] += scores[:, :, 0] < BUDGET
        totals[:, :, 5] += kept[:, None]
        probe_survivors = allowed[:, frame["orders"]["uniform"][:PROBE]].sum(axis=1)
        per_draw.append(
            {
                "round": number,
                "scores": scores.tolist(),
                "winner_retained": kept.tolist(),
                "probe_survivors": probe_survivors.tolist(),
                "non_probe_survivors": (scores[:, 0, 3] - probe_survivors).tolist(),
            }
        )
    return {"totals": totals.tolist(), "per_draw": per_draw}


def choose_policies(policies, training, selection):
    tune, valid = np.asarray(training["totals"]), np.asarray(selection["totals"])
    feasible = (tune[:, 0, 4] == 0) & (valid[:, 0, 4] == 0)
    train_loss, selection_loss = 60 - tune[:, 0, 5], 30 - valid[:, 0, 5]
    capacity = np.maximum(train_loss, 2 * selection_loss)
    train_compression, selection_compression = (
        1 - tune[:, 0, 3] / 1800000,
        1 - valid[:, 0, 3] / 900000,
    )
    stable = np.minimum(train_compression, selection_compression)
    complexity = np.asarray([len(policy["clauses"]) for policy in policies])
    available = np.flatnonzero(feasible).tolist()
    if not available:
        raise RuntimeError("Even the unfiltered reference failed the complete candidate-sample budget")

    def compression_key(index):
        return (
            stable[index],
            (train_compression[index] + selection_compression[index]) / 2,
            -capacity[index],
            -complexity[index],
            policies[index]["id"],
        )

    def mode_for(index, metric):
        other = 2 if metric == 1 else 1
        return max(
            range(len(MODES)),
            key=lambda mode: (
                valid[index, mode, metric],
                valid[index, mode, other],
                -mode,
            ),
        )

    risk = {}
    for limit in range(61):
        eligible = [index for index in available if capacity[index] <= limit]
        if not eligible:
            raise RuntimeError("Unfiltered reference should be eligible at every loss capacity")
        chosen = max(eligible, key=compression_key)
        risk[str(limit)] = {
            "filter_index": chosen,
            "policy_id": policies[chosen]["id"],
            "any_mode": MODES[mode_for(chosen, 1)],
            "four_mode": MODES[mode_for(chosen, 2)],
        }
    primary = {}
    for metric, name in ((1, "prize_any"), (2, "prize_four")):
        other = 2 if metric == 1 else 1
        index, mode = max(
            ((index, mode) for index in available for mode in range(len(MODES))),
            key=lambda pair: (
                valid[pair[0], pair[1], metric],
                valid[pair[0], pair[1], other],
                stable[pair[0]],
                -capacity[pair[0]],
                -complexity[pair[0]],
                policies[pair[0]]["id"],
                -pair[1],
            ),
        )
        primary[name] = {"filter_index": index, "mode": MODES[mode]}
    advantage = np.minimum(train_compression - train_loss / 60, selection_compression - selection_loss / 30)
    index = max(
        available,
        key=lambda candidate: (
            advantage[candidate],
            -capacity[candidate],
            -complexity[candidate],
            policies[candidate]["id"],
        ),
    )
    primary["compression_balance"] = {
        "filter_index": index,
        "mode": MODES[mode_for(index, 1)],
    }
    return {
        "risk_curve": risk,
        "primary": primary,
        "filter_metrics": [
            {
                "policy_id": policies[index]["id"],
                "complete_sample_budget": bool(feasible[index]),
                "train_lost": int(train_loss[index]),
                "selection_lost": int(selection_loss[index]),
                "loss_capacity": int(capacity[index]),
                "train_compression": float(train_compression[index]),
                "selection_compression": float(selection_compression[index]),
                "compression_balance": float(advantage[index]),
            }
            for index in range(len(policies))
        ],
    }


def train_stream(frames, rounds, catalog, policy):
    for number in rounds:
        frame = frames.frame(number)
        frames.label(frame)
        frame["allowed"] = policy_allowed(frame, catalog, [policy])[0]
        yield frame


def fit_models(frames, rounds, catalog, policies, selected, directory):
    models, metadata = {}, {}
    chosen_indices = sorted({entry["filter_index"] for entry in selected["primary"].values()})
    settings = [("unfiltered", {"id": "unfiltered", "clauses": []})]
    settings += [(f"filter_{index}", policies[index]) for index in chosen_indices]
    for name, policy in settings:
        for metric in ("any_prize", "four_plus"):
            identifier = f"{name}_{metric}"
            model, info = fit_conditional_ranker(
                train_stream(frames, rounds, catalog, policy),
                policy_id=policy["id"],
                metric=metric,
                seed=20260906,
                train_until=rounds[-1],
            )
            metadata[identifier] = info
            if model is not None:
                model_path = directory / "models" / f"{identifier}.joblib"
                model_path.parent.mkdir(exist_ok=True)
                joblib.dump(model, model_path)
                metadata[identifier]["artifact_sha256"] = digest(model_path)
                models[identifier] = model
            LOGGER.info(
                "conditional fit %s: %s",
                identifier,
                "ready" if model is not None else "unavailable",
            )
    write(directory / "conditional_training.json", metadata)
    return models, chosen_indices


def grade_indices(frame, indices, retained):
    return source.grade(frame, np.asarray(indices, dtype=np.int64), bool(retained))


def model_orders(frame, models):
    """Train-on-unfiltered controls are ranked once; surviving order is sliced later."""
    orders = {}
    for name, model in models.items():
        order, info = rank_survivors(model, {**frame, "allowed": np.ones(len(frame["candidates"]), dtype=bool)})
        if info.get("status") == "unavailable":
            continue
        orders[name] = order
    return orders


def refine_models(frames, rounds, catalog, policies, selected, models, indices, directory):
    totals = {}
    for index in indices:
        for mode in [
            *MODES,
            *(name for name in models if name.startswith("unfiltered_") or name.startswith(f"filter_{index}_")),
        ]:
            totals[f"{index}:{mode}"] = [0, 0, 0]
    rank_ledger = []
    for number in rounds:
        frame = frames.frame(number)
        frames.label(frame)
        extra_orders = model_orders(frame, models)
        path = directory / "selection_ranks" / f"{number}.npz"
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **extra_orders)
        rank_ledger.append({"round": number, "sha256": digest(path)})
        allowed = policy_allowed(frame, catalog, [policies[index] for index in indices])
        for local, index in enumerate(indices):
            orders = {**frame["orders"], **extra_orders}
            for mode, order in orders.items():
                key = f"{index}:{mode}"
                if key not in totals:
                    continue
                issued = order[allowed[local, order]][:BUDGET]
                totals[key][0] += int(np.count_nonzero(frame["hits"][issued] >= 3))
                totals[key][1] += int(np.count_nonzero(frame["hits"][issued] >= 4))
                totals[key][2] += len(issued) == BUDGET
    chosen = {}
    for metric, label in ((0, "improved_any"), (1, "improved_four")):
        eligible = [name for name, score in totals.items() if score[2] == len(rounds)]
        key = max(
            eligible,
            key=lambda name: (totals[name][metric], totals[name][1 - metric], name),
        )
        index, mode = key.split(":", 1)
        chosen[label] = {"filter_index": int(index), "mode": mode}
    result = {"scores": totals, "chosen": chosen, "ranks": rank_ledger}
    write(directory / "conditional_selection.json", result)
    return result


def source_hashes():
    names = (*NEW_SOURCES, "src/scripts/all_filter_condition_audit.py")
    return {**source.sources(), **{name: digest(ROOT / name) for name in names}}


def verify_inputs(manifest):
    if source_hashes() != manifest["source_sha256"]:
        raise RuntimeError("Source changed during the all-filter experiment")
    for name, expected in manifest["input_sha256"].items():
        if digest(Path(name)) != expected:
            raise RuntimeError(f"Frozen experiment input changed: {name}")
    if digest(ROOT / "data/lotto_numbers.db") != manifest["database_before_sha256"]:
        raise RuntimeError("Original draw database changed")


def build_arms(policies, selected, refined, catalog, models):
    """Give changing block-local filter/model indices stable experimental arm names."""
    arms = {}

    def add(name, index, mode):
        policy = policies[index] if index is not None else {"id": "unfiltered", "clauses": []}
        arms[name] = {
            **policy,
            "mode": mode,
            "status": "available" if mode in MODES or mode in models else "unavailable",
        }
        if arms[name]["status"] == "unavailable":
            arms[name]["reason"] = "Requested conditional classifier was unavailable on tuning data"

    for capacity, chosen in selected["risk_curve"].items():
        for suffix, mode in (
            ("any", chosen["any_mode"]),
            ("four", chosen["four_mode"]),
            ("uniform", "uniform"),
        ):
            add(f"risk_{int(capacity):02d}_{suffix}", chosen["filter_index"], mode)
    for role, chosen in {**selected["primary"], **refined["chosen"]}.items():
        add(role, chosen["filter_index"], chosen["mode"])
    add("uniform_full", None, "uniform")
    for role, chosen in selected["primary"].items():
        index = chosen["filter_index"]
        for mode in MODES:
            add(f"same_{role}_{mode}", index, mode)
        for metric in ("any_prize", "four_plus"):
            add(f"same_{role}_filtered_{metric}", index, f"filter_{index}_{metric}")
            add(f"same_{role}_unfiltered_{metric}", index, f"unfiltered_{metric}")
    primary = arms["improved_any"]
    ablations = {}
    for row in catalog["family_ledger"]:
        family = row["source_family"]
        removed = [
            index
            for index in primary["clauses"]
            if family in catalog["conditions"][index].get("source_families", [catalog["conditions"][index]["family"]])
        ]
        clauses = [index for index in primary["clauses"] if index not in removed]
        name = f"ablate_{family}"
        arms[name] = {**primary, "id": policy_id(clauses, catalog), "clauses": clauses}
        ablations[name] = {
            "family": family,
            "reference_arm": "improved_any",
            "removed_clause_indices": removed,
            "removed_condition_ids": [catalog["conditions"][index]["id"] for index in removed],
            "ranking_unchanged": True,
            "alias_scope": "Remove every selected clause naming this source family, including shared canonical aliases",
        }
    return arms, ablations


def issue_outer(frames, rounds, catalog, arms, models, directory):
    """Issue from causal features only; this function never calls label or winner."""
    issued, issuance, ranks = {}, [], []
    names, policies = list(arms), list(arms.values())
    for number in rounds:
        frame = frames.frame(number)
        allowed = policy_allowed(frame, catalog, policies)
        extra_orders = model_orders(frame, models)
        orders = {**frame["orders"], **extra_orders}
        for mode, order in orders.items():
            order = np.asarray(order)
            if (
                order.dtype.kind not in "iu"
                or order.shape != (len(frame["candidates"]),)
                or not np.array_equal(np.sort(order), np.arange(len(order)))
            ):
                raise RuntimeError("Ranking must be a complete candidate permutation before filtering")
        rank_path = directory / "outer_ranks" / f"{number}.npz"
        rank_path.parent.mkdir(exist_ok=True)
        np.savez_compressed(rank_path, **extra_orders)
        ranks.append({"round": number, "sha256": digest(rank_path)})
        order_hashes = {
            mode: hashlib.sha256(np.ascontiguousarray(order).tobytes()).hexdigest() for mode, order in orders.items()
        }
        for local, (arm, policy) in enumerate(zip(names, policies)):
            unavailable = policy["status"] == "unavailable"
            if unavailable:
                indices = np.empty(0, dtype=np.int32)
            else:
                order = np.asarray(orders[policy["mode"]])
                indices = order[allowed[local, order]][:BUDGET].astype(np.int32)
            if len(np.unique(indices)) != len(indices):
                raise RuntimeError("Issued candidate indices are not unique")
            issued[f"{arm}_{number}"] = indices
            issuance.append(
                {
                    "round": number,
                    "arm": arm,
                    "tickets": len(indices),
                    "full_budget": len(indices) == BUDGET,
                    "sample_candidates": len(frame["candidates"]),
                    "sample_survivors": int(allowed[local].sum()),
                    "sample_removed": int((~allowed[local]).sum()),
                    "ranking_sha256": order_hashes.get(policy["mode"]),
                    "issued_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
                    "status": "unavailable" if unavailable else "issued",
                    "labels_used": False,
                }
            )
        if number % 5 == 0:
            LOGGER.info(
                "outer issuance through %d, %d arms, no outer grading",
                number,
                len(arms),
            )
    np.savez_compressed(directory / "issued.npz", **issued)
    write(directory / "issuance.json", issuance)
    write(directory / "outer_ranks.json", ranks)
    return {
        "issued_sha256": digest(directory / "issued.npz"),
        "issuance_sha256": digest(directory / "issuance.json"),
        "outer_ranks_sha256": digest(directory / "outer_ranks.json"),
    }


def _verify_block(directory, block):
    for filename in (
        "selected.json",
        "issued.npz",
        "issuance.json",
        "outer_ranks.json",
    ):
        if digest(directory / filename) != block[f"{Path(filename).stem}_sha256"]:
            raise RuntimeError(f"Frozen block artifact changed: {filename}")
    frozen = read(directory / "selected.json")
    for filename, expected in frozen["inner_sha256"].items():
        if digest(directory / filename) != expected:
            raise RuntimeError(f"Frozen inner selection artifact changed: {filename}")
    for row in read(directory / "outer_ranks.json"):
        if digest(directory / "outer_ranks" / f"{row['round']}.npz") != row["sha256"]:
            raise RuntimeError("Frozen outer ranking changed")
    return frozen


def summarize(rows):
    # The established summary expects booleans. Preserve unavailable status in
    # rows while excluding it from the separately explicit retention denominator.
    ready = [
        {
            **row,
            "winning_combination_retained": row["winning_combination_retained"] is True,
        }
        for row in rows
    ]
    result = source.previous.summarize(ready, BUDGET)
    result["retention_evaluable_rounds"] = sum(row["winning_combination_retained"] is not None for row in rows)
    result["winning_combinations_excluded"] = sum(row["winning_combination_retained"] is False for row in rows)
    result["unavailable_rounds"] = [row["round"] for row in rows if row.get("status") == "unavailable"]
    result["fair_equal_budget_comparison"] = len(rows) == 90 and result["full_budget"]
    return result


def evaluate(output, frames, manifest, *, elapsed_before_evaluation=0):
    from src.scripts.all_filter_condition_audit import ConditionAudit

    started = time.perf_counter()
    outer = read(output / "outer_generation.json")
    manifest_hash = digest(output / "manifest.json")
    if not outer.get("complete") or outer.get("manifest_sha256") != manifest_hash:
        raise RuntimeError("All outer issuances must be complete and linked before grading")
    if [block["cutoff"] for block in outer["blocks"]] != list(CUTOFFS):
        raise RuntimeError("The complete three-block outer generation is required before grading")
    verify_inputs(manifest)
    for block in outer["blocks"]:
        _verify_block(output / "blocks" / str(block["cutoff"]), block)
    rows = {arm: [] for arm in outer["arms"]}
    for block in outer["blocks"]:
        cutoff = block["cutoff"]
        directory = output / "blocks" / str(cutoff)
        selected = read(directory / "selected.json")
        catalog = read(directory / "catalog.json")
        policies = [selected["policies"][arm] for arm in rows]
        condition_audit = ConditionAudit(catalog)
        primary_index = list(rows).index("improved_any")
        issuance = {(row["arm"], row["round"]): row for row in read(directory / "issuance.json")}
        with np.load(directory / "issued.npz", allow_pickle=False) as archive:
            expected_keys = {f"{arm}_{number}" for arm in rows for number in range(cutoff + 1, cutoff + 31)}
            if set(archive.files) != expected_keys:
                raise RuntimeError("Issued archive does not contain exactly the declared arms and rounds")
            for number in range(cutoff + 1, cutoff + 31):
                frame = frames.frame(number)
                frames.label(frame)
                winner_frame = frames.winner(number)
                retained = policy_allowed(winner_frame, catalog, policies)[:, 0]
                primary_allowed = policy_allowed(frame, catalog, [policies[primary_index]])[0]
                condition_audit.update(frame, winner_frame, primary_allowed, retained[primary_index])
                for index, (arm, policy) in enumerate(zip(rows, policies)):
                    indices = archive[f"{arm}_{number}"]
                    issued = issuance[(arm, number)]
                    if hashlib.sha256(indices.tobytes()).hexdigest() != issued["issued_sha256"]:
                        raise RuntimeError("Issued array differs from its per-round ledger")
                    unavailable = policy["status"] == "unavailable"
                    if unavailable and len(indices):
                        raise RuntimeError("Unavailable model cannot issue tickets")
                    row = grade_indices(frame, indices, retained[index])
                    row.update(
                        status="unavailable" if unavailable else "graded",
                        winning_combination_retained=None if unavailable else bool(retained[index]),
                        sample_candidates=issued["sample_candidates"],
                        sample_survivors=issued["sample_survivors"],
                        sample_removed=issued["sample_removed"],
                    )
                    rows[arm].append(row)
        write(directory / "condition_outer_metrics.json", condition_audit.result())
        block["condition_outer_metrics_sha256"] = digest(directory / "condition_outer_metrics.json")
        block["summary"] = {
            arm: summarize([row for row in values if cutoff < row["round"] <= cutoff + 30])
            for arm, values in rows.items()
        }
        LOGGER.info("outer grading complete for block %d", cutoff)
    verify_inputs(manifest)
    if digest(output / "manifest.json") != manifest_hash:
        raise RuntimeError("Experiment manifest changed")
    previous = read(Path(manifest["source_run"]) / "evaluation.json")
    result = {
        "complete": True,
        "interpretation": PLAN["interpretation"],
        "manifest_sha256": manifest_hash,
        "outer_generation_sha256": digest(output / "outer_generation.json"),
        "blocks": outer["blocks"],
        "rows": rows,
        "totals": {arm: summarize(values) for arm, values in rows.items()},
        "comparators": {
            name: {"totals": previous["totals"][name], "rows": previous["rows"][name]}
            for name in ("old_baseline", "direct_any", "uniform_full")
        },
        "promotion": {
            "promoted": False,
            "reason": "Retrospective all-family and learning comparison only",
        },
        "production_changed": False,
        "source_unchanged": True,
        "elapsed_seconds": elapsed_before_evaluation + time.perf_counter() - started,
    }
    write(output / "evaluation.json", result)
    return result


def run(source_run, snapshot, output):
    started = time.perf_counter()
    source_run, snapshot, output = (
        Path(source_run).resolve(),
        Path(snapshot).resolve(),
        Path(output).resolve(),
    )
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty experiment directory")
    try:
        output.relative_to(source_run)
    except ValueError:
        pass
    else:
        raise ValueError("Output must be outside the frozen source experiment")
    original = read(source_run / "manifest.json")
    generation = read(source_run / "generation.json")
    old_evaluation = read(source_run / "evaluation.json")
    old_outer = read(source_run / "outer_generation.json")
    if not all(value.get("complete") for value in (generation, old_evaluation, old_outer)):
        raise ValueError("The source experiment must be completed before this retrospective comparison")
    original_hash = digest(source_run / "manifest.json")
    if generation["manifest_sha256"] != original_hash or old_outer["manifest_sha256"] != original_hash:
        raise RuntimeError("Source generation and outer issuance are not linked to their manifest")
    if digest(snapshot) != original["snapshot_sha256"]:
        raise RuntimeError("Snapshot differs from the completed source experiment")
    current = source_hashes()
    if any(current.get(name) != expected for name, expected in original["source_sha256"].items()):
        raise RuntimeError("Original experiment source changed")
    records = [row for row in read(snapshot) if row["round"] <= 1236]
    if [row["round"] for row in records] != list(range(1, 1237)):
        raise ValueError("The frozen snapshot must contain every chronological draw 1..1236")
    paths = [snapshot] + [
        source_run / filename
        for filename in (
            "manifest.json",
            "generation.json",
            "evaluation.json",
            "outer_generation.json",
        )
    ]
    manifest = {
        "plan": PLAN,
        "source_run": str(source_run),
        "snapshot": str(snapshot),
        "source_sha256": current,
        "input_sha256": {str(path): digest(path) for path in paths},
        "database_before_sha256": digest(ROOT / "data/lotto_numbers.db"),
    }
    write(output / "manifest.json", manifest)
    manifest_hash = digest(output / "manifest.json")
    frames, blocks, arm_names = Frames(source_run, records), [], None
    for cutoff in CUTOFFS:
        block_started = time.perf_counter()
        directory = output / "blocks" / str(cutoff)
        directory.mkdir(parents=True)
        train_rounds, selection_rounds = list(range(cutoff - 89, cutoff - 29)), list(range(cutoff - 29, cutoff + 1))
        catalog = catalog_api.build_catalog(frames.prior(cutoff - 89), round_num=cutoff - 89)
        write(directory / "catalog.json", catalog)
        LOGGER.info("block %d catalog ready: %s", cutoff, catalog["counts"])
        masks, winners = build_probe(frames, train_rounds, catalog, directory)
        found = search.search(
            masks,
            winners,
            draws=60,
            probe_per_draw=PROBE,
            beam_per_loss=PLAN["beam_per_integer_loss"],
            max_steps=PLAN["max_search_steps"],
            minimum_survivors=PLAN["probe_minimum_survivors"],
            progress=lambda entry: LOGGER.info(
                "block %d search step %d, expanded %d, beam %d",
                cutoff,
                entry["step"],
                entry["expanded_nodes"],
                entry["beam_nodes"],
            ),
        )
        del masks, winners
        write(directory / "training_search.json", found)
        policies = [{**row, "id": policy_id(row["clauses"], catalog)} for row in found["finalists"]]
        write(directory / "training_finalists.json", policies)
        frozen_training = {
            filename: digest(directory / filename)
            for filename in (
                "catalog.json",
                "training_probe.npz",
                "training_search.json",
                "training_finalists.json",
            )
        }
        write(directory / "training_freeze.json", frozen_training)
        training = score_frames(frames, train_rounds, catalog, policies)
        write(directory / "training_scores.json", training)
        selection = score_frames(frames, selection_rounds, catalog, policies)
        write(directory / "selection_scores.json", selection)
        selected = choose_policies(policies, training, selection)
        write(directory / "inner_selection.json", selected)
        models, indices = fit_models(frames, train_rounds, catalog, policies, selected, directory)
        refined = refine_models(
            frames,
            selection_rounds,
            catalog,
            policies,
            selected,
            models,
            indices,
            directory,
        )
        arms, ablations = build_arms(policies, selected, refined, catalog, models)
        if arm_names is None:
            arm_names = sorted(arms)
        elif sorted(arms) != arm_names:
            raise RuntimeError("Experimental arm names or source family inventory changed across blocks")
        for filename, expected in frozen_training.items():
            if digest(directory / filename) != expected:
                raise RuntimeError("Training search changed after selection labels became available")
        inner_paths = sorted(directory.glob("*.json")) + sorted((directory / "models").glob("*.joblib"))
        inner_paths += sorted((directory / "selection_ranks").glob("*.npz")) + [directory / "training_probe.npz"]
        frozen = {
            "cutoff": cutoff,
            "original_policies": policies,
            "selection": selected,
            "conditional_selection": refined["chosen"],
            "policies": arms,
            "ablation_families": ablations,
            "inner_sha256": {str(path.relative_to(directory)): digest(path) for path in inner_paths},
        }
        write(directory / "selected.json", frozen)
        ledger = issue_outer(
            frames,
            list(range(cutoff + 1, cutoff + 31)),
            catalog,
            arms,
            models,
            directory,
        )
        blocks.append(
            {
                "cutoff": cutoff,
                "catalog_prefix": cutoff - 90,
                "catalog_count": len(catalog["conditions"]),
                "family_count": len(catalog["family_ledger"]),
                "selected_sha256": digest(directory / "selected.json"),
                **ledger,
                "elapsed_seconds": time.perf_counter() - block_started,
            }
        )
        del models
        write(
            output / "progress.json",
            {"phase": "outer_issuance_before_grading", "blocks": blocks},
        )
        verify_inputs(manifest)
        LOGGER.info(
            "block %d all tickets frozen, %.1fs",
            cutoff,
            time.perf_counter() - block_started,
        )
    write(
        output / "outer_generation.json",
        {
            "complete": True,
            "manifest_sha256": manifest_hash,
            "blocks": blocks,
            "arms": arm_names,
        },
    )
    result = evaluate(
        output,
        frames,
        manifest,
        elapsed_before_evaluation=time.perf_counter() - started,
    )
    LOGGER.info("all-filter experiment complete %.1fs", result["elapsed_seconds"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-run",
        type=Path,
        default=ROOT / "reports/discrete_conditions_20260906/run",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=ROOT / "reports/balanced_methods_20260906/run/draws.snapshot.json",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reports/all_filter_joint_20260906/run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.source_run, args.snapshot, args.output)


if __name__ == "__main__":
    main()
