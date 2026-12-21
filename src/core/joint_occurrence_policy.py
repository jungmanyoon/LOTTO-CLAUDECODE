"""Select occurrence thresholds jointly, then check frozen policies chronologically.

The occurrence cutoff measures how often a *condition* occurred, not a loss
budget. Joint union loss and uniform candidate removal are measured separately.
Training defines conditions, tuning selects common/per-family rates, and a later
segment screens both frozen proposals. Repeated weekly screens are exploratory.
"""

from bisect import bisect_right
from itertools import combinations
import logging
import math

import numpy as np

from src.core.occurrence_patterns import (
    CATEGORICAL,
    DESCRIPTIONS,
    EXTRA_NAMES,
    NAMES,
    REPEAT_NAMES,
    STATIC_NAMES,
    TEMPORAL_NAMES,
    clause_mask,
    context_values,
    history_values,
    repeat_active,
    repeat_opportunities,
    static_values,
)


LOGGER = logging.getLogger(__name__)
SETTINGS = {
    "strategy": "screened_rarity",
    "joint-tuning-rounds": 200,
    "occurrence-step-percent": 0.1,
    "occurrence-max-percent": 50.0,
    "joint-coordinate-passes": 2,
    "joint-min-opportunities": 30,
    "joint-family-alpha": 0.05,
    "joint-max-interactions": 48,
}


def validate_settings(config):
    if config["strategy"] not in {"screened_rarity", "joint_occurrence", "occurrence_exclusion"}:
        raise ValueError("strategy must be screened_rarity, joint_occurrence or occurrence_exclusion")
    for name in ("joint-tuning-rounds", "joint-coordinate-passes", "joint-min-opportunities"):
        if isinstance(config[name], bool) or not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    maximum = config["joint-max-interactions"]
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0:
        raise ValueError("joint-max-interactions must be a nonnegative integer")
    for name in ("occurrence-step-percent", "occurrence-max-percent", "joint-family-alpha"):
        if (
            isinstance(config[name], bool)
            or not isinstance(config[name], (float, int))
            or not math.isfinite(config[name])
        ):
            raise ValueError(f"Invalid {name}")
    step, cap = config["occurrence-step-percent"], config["occurrence-max-percent"]
    if not 0.01 <= step <= cap <= 50 or not 0 < config["joint-family-alpha"] < 1:
        raise ValueError("Occurrence step must be >=0.01%, cap <=50%, and alpha in (0,1)")
    if not math.isclose(cap / step, round(cap / step), abs_tol=1e-8):
        raise ValueError("occurrence-max-percent must be an integer multiple of occurrence-step-percent")


def _sample(rng, count):
    return np.sort(np.argpartition(rng.random((count, 45)), 5, axis=1)[:, :6] + 1, axis=1).astype(np.int16)


def _bits(mask):
    return int.from_bytes(np.packbits(np.asarray(mask, dtype=bool), bitorder="little").tobytes(), "little")


def _reduce_clauses(atoms):
    """Remove redundant same-feature tails from an OR policy, preserving events."""
    result, tails = [], {}
    for atom in atoms:
        if atom["kind"] != "single" or atom["clauses"][0]["op"] == "eq":
            result.append(atom)
            continue
        clause = atom["clauses"][0]
        key = clause["feature"], clause["op"]
        old = tails.get(key)
        if old is None or ((clause["threshold"] > old["clauses"][0]["threshold"]) == (clause["op"] == "le")):
            tails[key] = atom
    return result + list(tails.values())


def _observe_atom(atom, values, known, rounds):
    eligible = np.ones(len(rounds), dtype=bool)
    hit = np.ones(len(rounds), dtype=bool)
    for clause in atom["clauses"]:
        eligible &= known[clause["feature"]]
        hit &= clause_mask(values, clause)
    if atom["kind"] == "repeat":
        clause = atom["clauses"][0]
        eligible &= repeat_opportunities(values[clause["feature"]], rounds, clause["threshold"], atom["length"])
    return hit & eligible, eligible


def _atoms(values, known, parsed, split, config):
    """Generate conditions and interaction shortlist using the training prefix only."""
    rounds = np.asarray([r for r, _ in parsed])
    cap, step = config["occurrence-max-percent"] / 100, config["occurrence-step-percent"] / 100
    atoms = []

    def add(atom):
        hit, eligible = _observe_atom(atom, values, known, rounds)
        opportunities = int(eligible[:split].sum())
        if opportunities < config["joint-min-opportunities"]:
            return
        occurrences = int(hit[:split].sum())
        # Match follows the user's descriptive all-draw convention. Preserve
        # the separate comparable count: the first draw has no earlier match.
        all_draw_denominator = atom["kind"] == "single" and atom["clauses"][0]["feature"] == "history_max_match"
        denominator = split if all_draw_denominator else opportunities
        frequency = occurrences / denominator
        if frequency > cap + 1e-12:
            return
        atom.update(
            training_occurrences=occurrences,
            training_opportunities=denominator,
            training_comparable_draws=opportunities,
            occurrence_denominator="all_draws" if all_draw_denominator else "observed_opportunities",
            occurrence_rate=frequency,
            tick=int(math.ceil(frequency / step - 1e-10)),
        )
        atoms.append(atom)

    for name in NAMES:
        observed = values[name][:split][known[name][:split]]
        if not len(observed):
            continue
        if name == "history_max_match":
            choices = [("ge", k) for k in range(3, 7)]
        elif name in CATEGORICAL:
            choices = [("eq", v) for v in sorted(set(range(7)) | set(int(x) for x in np.unique(observed)))]
        else:
            unique = [int(v) for v in np.unique(observed)]
            choices = [("le", v) for v in [unique[0] - 1] + unique]
            choices += [("ge", v) for v in unique + [unique[-1] + 1]]
        for op, threshold in choices:
            add({"family": name, "kind": "single", "clauses": [{"feature": name, "op": op, "threshold": threshold}]})
    for name in REPEAT_NAMES:
        for value in np.unique(values[name][:split]):
            for length in range(1, 5):
                add(
                    {
                        "family": f"repeat:{name}:{int(value)}:{length}",
                        "kind": "repeat",
                        "length": length,
                        "clauses": [{"feature": name, "op": "eq", "threshold": int(value)}],
                    }
                )

    # Intersections can reveal relationships absent from marginal tails. Select
    # candidates only here, never by their later tuning/validation outcomes.
    rng = np.random.default_rng(config["seed"] + 19)
    reference = static_values(_sample(rng, min(20000, config["reference-sample-size"])))
    shortlist = []
    for name in STATIC_NAMES + EXTRA_NAMES:
        candidates = [a for a in atoms if a["family"] == name and 0.01 <= a["occurrence_rate"] <= 0.30]
        candidates.sort(key=lambda a: (-a["occurrence_rate"], str(a["clauses"])))
        shortlist.extend(candidates[:2])
    pairs = []
    seen = set()
    for left, right in combinations(shortlist, 2):
        if left["family"] == right["family"]:
            continue
        clauses = left["clauses"] + right["clauses"]
        hit = clause_mask(values, clauses[0])[:split] & clause_mask(values, clauses[1])[:split]
        ref = clause_mask(reference, clauses[0]) & clause_mask(reference, clauses[1])
        identity = (_bits(hit), _bits(ref))
        if identity in seen:
            continue
        seen.add(identity)
        score = float(ref.mean() - hit.mean())
        pairs.append((score, clauses))
    for index, (_, clauses) in enumerate(
        sorted(pairs, key=lambda pair: (-pair[0], str(pair[1])))[: config["joint-max-interactions"]]
    ):
        add({"family": f"interaction:{index}", "kind": "interaction", "clauses": clauses})
    for index, atom in enumerate(atoms):
        atom["id"] = index
    return atoms, {
        "conditions": len(atoms),
        "interaction_pairs_examined": len(seen),
        "interaction_shortlist": sum(a["kind"] == "interaction" for a in atoms),
        "repeat_conditions": sum(a["kind"] == "repeat" for a in atoms),
    }


def _reference_arrays(parsed, start, end, names, sample_size, seed):
    """Fresh uniform tickets per target; reference context is strictly prior."""
    from src.core.historical_match import HistoricalMatchIndex

    per_draw = max(1, sample_size // (end - start))
    total = per_draw * (end - start)
    rng = np.random.default_rng(seed)
    candidates = _sample(rng, total)
    arrays = {name: np.empty(total, dtype=np.int16) for name in names}
    known = {name: np.empty(total, dtype=bool) for name in names}
    index = HistoricalMatchIndex([ticket for _, ticket in parsed[:start]]) if "history_max_match" in names else None
    for position in range(start, end):
        section = slice((position - start) * per_draw, (position - start + 1) * per_draw)
        values, available = context_values(candidates[section], parsed[:position], names, match_index=index)
        if position and parsed[position][0] != parsed[position - 1][0] + 1:
            for name in set(names) & set(TEMPORAL_NAMES):
                available[name] = False
        for name in names:
            arrays[name][section] = values[name]
            known[name][section] = available[name]
        if index is not None:
            index.add_draw(parsed[position][1])
    return arrays, known, per_draw


def _mask_bank(atoms, values, known, parsed, start, end, sample_size, seed):
    names = sorted({c["feature"] for a in atoms for c in a["clauses"]})
    reference, reference_known, per_draw = _reference_arrays(parsed, start, end, names, sample_size, seed)
    rounds = np.asarray([r for r, _ in parsed])
    history_bits, reference_bits = {}, {}
    for atom in atoms:
        hit, opportunity = _observe_atom(atom, values, known, rounds)
        reference_hit = np.ones(per_draw * (end - start), dtype=bool)
        for clause in atom["clauses"]:
            reference_hit &= clause_mask(reference, clause) & reference_known[clause["feature"]]
        if atom["kind"] == "repeat":
            reference_hit &= np.repeat(opportunity[start:end], per_draw)
        history_bits[atom["id"]] = _bits(hit[start:end])
        reference_bits[atom["id"]] = _bits(reference_hit)
    return history_bits, reference_bits, per_draw * (end - start)


def _options(atoms, history, reference):
    groups = {}
    for atom in atoms:
        groups.setdefault(atom["family"], []).append(atom)
    result = {}
    for family, members in sorted(groups.items()):
        options = [{"tick": -1, "history": 0, "reference": 0, "ids": []}]
        old_h, old_r, ids = 0, 0, []
        for tick in sorted({a["tick"] for a in members}):
            for atom in members:
                if atom["tick"] == tick:
                    old_h |= history[atom["id"]]
                    old_r |= reference[atom["id"]]
                    ids.append(atom["id"])
            # Keep conditions even when MC failed to sample a very rare event;
            # they can be logged, and they receive no invented removal benefit.
            options.append({"tick": tick, "history": old_h, "reference": old_r, "ids": list(ids)})
        result[family] = options
    return result


def _union(selection):
    history = reference = 0
    for option in selection.values():
        history |= option["history"]
        reference |= option["reference"]
    return history, reference


def _score(history, reference, history_count, reference_count):
    losses, removals = history.bit_count(), reference.bit_count()
    if losses == history_count or removals == reference_count:
        return (-float("inf"), -losses, -removals)
    return (removals / reference_count - losses / history_count, -losses, -removals)


def select_joint_thresholds(options, history_count, reference_count, passes=2):
    """Evaluate all distinct common settings, then two deterministic coordinate starts.

    Off is an explicit option. Coordinate search is a bounded local search, never
    advertised as a global optimum over all combinations of thresholds.
    """
    common_trials = []
    selected_common_tick = -1
    best_score, best = (0.0, 0, 0), {name: group[0] for name, group in options.items()}
    ticks = sorted({option["tick"] for group in options.values() for option in group} | {-1})
    for tick in ticks:
        selection = {
            name: group[bisect_right([option["tick"] for option in group], tick) - 1] for name, group in options.items()
        }
        history, reference = _union(selection)
        score = _score(history, reference, history_count, reference_count)
        common_trials.append(
            {
                "tick": tick,
                "draws_removed": history.bit_count(),
                "reference_removed": reference.bit_count(),
                "excess_survival": score[0] if math.isfinite(score[0]) else None,
            }
        )
        if score > best_score:
            best_score, best = score, selection
            selected_common_tick = tick
    coordinate_best, coordinate_score, evaluated = best, best_score, 0
    for initial in (best, {name: group[0] for name, group in options.items()}):
        selection = dict(initial)
        for _ in range(passes):
            changed = False
            for name, group in options.items():
                rest_h, rest_r = _union({key: value for key, value in selection.items() if key != name})
                current = selection[name]
                current_score = _score(
                    rest_h | current["history"], rest_r | current["reference"], history_count, reference_count
                )
                for option in group:
                    score = _score(
                        rest_h | option["history"], rest_r | option["reference"], history_count, reference_count
                    )
                    evaluated += 1
                    if score > current_score:
                        current, current_score = option, score
                changed |= current is not selection[name]
                selection[name] = current
            if not changed:
                break
        score = _score(*_union(selection), history_count, reference_count)
        if score > coordinate_score:
            coordinate_best, coordinate_score = selection, score
    return (
        best,
        coordinate_best,
        {
            "common_trials": common_trials,
            "coordinate_evaluations": evaluated,
            "selected_common_tick": selected_common_tick,
            "search": "all distinct common cutoffs; coordinate search from common and off",
        },
    )


def _selection_atoms(selection, atoms):
    ids = {idx for option in selection.values() for idx in option["ids"]}
    return _reduce_clauses([atom for atom in atoms if atom["id"] in ids])


def _screen(proposals, history, reference, count, reference_count, alpha, rounds):
    """Simultaneous conservative screen for frozen proposals under the uniform null.

    S_t - q_t is a bounded martingale difference with interval width 1. Separate
    fresh MC samples estimate mean q_t. A union bound covers both errors and all
    proposals. No binomial assumption is made about adaptive history features.
    """
    radius = math.sqrt(math.log(2 * max(len(proposals), 1) / alpha) / (2 * count))
    reference_radius = math.sqrt(math.log(2 * max(len(proposals), 1) / alpha) / (2 * reference_count))
    reports = []
    for name, atoms in proposals.items():
        h = r = 0
        for atom in atoms:
            h |= history[atom["id"]]
            r |= reference[atom["id"]]
        loss, removed = h.bit_count() / count, r.bit_count() / reference_count
        excess = removed - loss
        lower = excess - radius - reference_radius
        reports.append(
            {
                "name": name,
                "draws": count,
                "draws_rejected": h.bit_count(),
                "draws_retained": count - h.bit_count(),
                "loss": loss,
                "reference_removal_estimate": removed,
                "reference_sample_size": reference_count,
                "excess_survival": excess,
                "excess_lower_bound": lower,
                "passed": bool(atoms and lower > 0 and h.bit_count() < count and r.bit_count() < reference_count),
                "rejected_rounds": [int(rnd) for i, rnd in enumerate(rounds) if (h >> i) & 1],
            }
        )
    return reports


def learn_joint_policy(rows, config):
    parsed, values, known = history_values(rows)
    count = len(parsed)
    tuning_end = count - config["validation-rounds"]
    split = tuning_end - config["joint-tuning-rounds"]
    policy = {
        "version": 2,
        "strategy": "joint_occurrence",
        "status": "insufficient_history",
        "rules": [],
        "candidates": [],
        "history_count": count,
        "training_count": max(0, split),
        "validation_count": config["validation-rounds"],
        "threshold_training_until": parsed[split - 1][0] if split > 0 else None,
        "context": {"history": [[r, ticket.astype(int).tolist()] for r, ticket in parsed]},
        "prediction_round": parsed[-1][0] + 1,
        "feature_statistics": {},
        "combined": {},
        "interpretation": (
            "Occurrence cutoffs are per-condition historical frequencies. Combined union loss is measured separately. "
            "Chronological replay uses previously inspected data. Repeated weekly screening is exploratory."
        ),
    }
    for name, data in values.items():
        bins, counts = np.unique(data[known[name]], return_counts=True)
        policy["feature_statistics"][name] = {
            "description": DESCRIPTIONS.get(name, name),
            "history_count": count,
            "observed_draws": int(known[name].sum()),
            "counts": {str(int(v)): int(n) for v, n in zip(bins, counts)},
        }
        if name in CATEGORICAL or name == "history_max_match":
            LOGGER.info(
                "[패턴 발생률] %s: 비교가능 %s/%s회, 값별 회차수 %s",
                name,
                int(known[name].sum()),
                count,
                policy["feature_statistics"][name]["counts"],
            )
    from src.core.historical_match import analyze_historical_matches, log_match_analysis

    log_match_analysis(
        analyze_historical_matches([ticket for _, ticket in parsed], round_ids=[r for r, _ in parsed]), LOGGER
    )
    if split < config["minimum-training-rounds"]:
        return policy
    atoms, generation = _atoms(values, known, parsed, split, config)
    LOGGER.info(
        "[공동 임계값] %s개 특징, %s개 조건; %s회까지 조건학습, %s~%s회 조정, %s~%s회 고정검증",
        len(values),
        len(atoms),
        parsed[split - 1][0],
        parsed[split][0],
        parsed[tuning_end - 1][0],
        parsed[tuning_end][0],
        parsed[-1][0],
    )
    th, tr, reference_count = _mask_bank(
        atoms, values, known, parsed, split, tuning_end, config["reference-sample-size"], config["seed"] + 101
    )
    options = _options(atoms, th, tr)
    common, individual, search = select_joint_thresholds(
        options, tuning_end - split, reference_count, config["joint-coordinate-passes"]
    )
    proposals = {"common": _selection_atoms(common, atoms), "per_family": _selection_atoms(individual, atoms)}
    # Validation arrays are created only after the two proposals are frozen.
    proposed_atoms = list({a["id"]: a for group in proposals.values() for a in group}.values())
    vh, vr, valid_reference_count = _mask_bank(
        proposed_atoms, values, known, parsed, tuning_end, count, config["reference-sample-size"], config["seed"] + 202
    )
    validation = _screen(
        proposals,
        vh,
        vr,
        count - tuning_end,
        valid_reference_count,
        config["joint-family-alpha"],
        [r for r, _ in parsed[tuning_end:]],
    )
    accepted = [report for report in validation if report["passed"]]
    chosen = max(accepted, key=lambda item: item["excess_lower_bound"]) if accepted else None
    for atom in atoms:
        atom["feature"] = atom["clauses"][0]["feature"] if atom["kind"] == "single" else atom["kind"]
        atom["status"] = "active" if chosen and atom in proposals[chosen["name"]] else "not_selected"
    policy.update(
        status="validated" if chosen else "no_validated_advantage",
        candidates=atoms,
        rules=proposals[chosen["name"]] if chosen else [],
        search={
            **generation,
            **search,
            "step_percent": config["occurrence-step-percent"],
            "max_percent": config["occurrence-max-percent"],
            "no_filter_is_separate": True,
            "common_cutoff_percent": None
            if search["selected_common_tick"] < 0
            else round(search["selected_common_tick"] * config["occurrence-step-percent"], 8),
            "grid_points_including_off": int(config["occurrence-max-percent"] / config["occurrence-step-percent"]) + 2,
            "selected_rates_percent": {
                name: {
                    family: (
                        None if option["tick"] == -1 else round(option["tick"] * config["occurrence-step-percent"], 8)
                    )
                    for family, option in selection.items()
                }
                for name, selection in (("common", common), ("per_family", individual))
            },
        },
        proposals=proposals,
        validation=validation,
        combined={
            "active_rule_count": len(proposals[chosen["name"]]) if chosen else 0,
            "validation_rejected": chosen["draws_rejected"] if chosen else 0,
            "validation_loss": chosen["loss"] if chosen else 0.0,
            "reference_removal_estimate": chosen["reference_removal_estimate"] if chosen else 0.0,
            "reference_sample_size": valid_reference_count,
            "selected_strategy": chosen["name"] if chosen else "off",
            "fallback_reason": None
            if chosen
            else "Neither frozen joint proposal beat uniform retention with the configured evidence screen.",
        },
    )
    for report in validation:
        LOGGER.info(
            "[공동 임계값] %s: 당첨조합 %s/%s 보존, 후보 보존 추정 %.3f%%, 차이 %.3f%%p, 검증 %s",
            report["name"],
            report["draws_retained"],
            report["draws"],
            100 * (1 - report["reference_removal_estimate"]),
            100 * report["excess_survival"],
            "통과" if report["passed"] else "미통과",
        )
    return policy


def filter_joint_pool(combos, policy, batch_size=100000):
    """Exact counts for all supplied candidates, including raw and marginal removal."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    rules = policy["rules"]
    history = [(int(r), np.asarray(ticket, dtype=np.int16)) for r, ticket in policy["context"]["history"]]
    if not history or policy.get("prediction_round", history[-1][0] + 1) != history[-1][0] + 1:
        raise ValueError("A joint policy predicts only the immediately next draw after its supplied history")
    names = sorted({c["feature"] for rule in rules for c in rule["clauses"]})
    active = [
        rule["kind"] != "repeat"
        or repeat_active(history, rule["clauses"][0]["feature"], rule["clauses"][0]["threshold"], rule["length"])
        for rule in rules
    ]
    index = None
    if "history_max_match" in names:
        from src.core.historical_match import HistoricalMatchIndex

        index = HistoricalMatchIndex([ticket for _, ticket in history])
    keep = np.ones(len(combos), dtype=bool)
    raw, marginal = np.zeros(len(rules), dtype=np.int64), np.zeros(len(rules), dtype=np.int64)
    if rules:
        for start in range(0, len(combos), batch_size):
            end = start + batch_size
            chunk = combos[start:end]
            values, known = context_values(chunk, history, names, match_index=index)
            removed = np.zeros(len(chunk), dtype=bool)
            for idx, rule in enumerate(rules):
                blocked = np.full(len(chunk), active[idx], dtype=bool)
                for clause in rule["clauses"]:
                    blocked &= clause_mask(values, clause) & known[clause["feature"]]
                raw[idx] += int(blocked.sum())
                marginal[idx] += int((blocked & ~removed).sum())
                removed |= blocked
            keep[slice(start, start + len(chunk))] = ~removed
    indices = np.flatnonzero(keep).astype(np.int32)
    details = [
        {**rule, "raw_removed_count": int(raw[i]), "marginal_removed_count": int(marginal[i])}
        for i, rule in enumerate(rules)
    ]
    return indices, {
        "policy_fingerprint": policy["fingerprint"],
        "train_until": policy["train_until"],
        "input_combinations": len(combos),
        "retained_combinations": len(indices),
        "pattern_rejected": len(combos) - len(indices),
        "score_rejected": 0,
        "rules": details,
        "historical_validation": policy.get("combined", {}),
        "joint_validation": policy.get("validation", []),
        "policy_status": policy["status"],
        "note": "Exact union counts; overlapping exclusions counted once. No active rules means no proposal passed.",
    }
