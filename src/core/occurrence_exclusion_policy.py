"""Apply the user's empirical rarity exclusions without a superiority veto.

Zero observations describes history, not a zero probability of a future event.
Rules use only the supplied past, are rebuilt after each new observation, and
remain applied when subsequent evaluation loses a draw. Unknown opportunities
are reported separately from an observed zero frequency.
"""

from collections import Counter
import logging
import math

import numpy as np

from src.core.occurrence_patterns import CATEGORICAL, TEMPORAL_NAMES, context_values, history_values


LOGGER = logging.getLogger(__name__)
SETTINGS = {
    "strategy": "occurrence_exclusion",
    "occurrence-cutoff-percent": 0.0,
    "occurrence-family-overrides": {},
    "occurrence-pattern-source": "legacy_extended",
    "occurrence-include-repeats": True,
    "occurrence-max-repeat-length": 4,
}


def validate_exclusion_settings(config):
    if config["occurrence-pattern-source"] not in {"legacy", "extended", "legacy_extended"}:
        raise ValueError("Invalid occurrence-pattern-source")
    if not isinstance(config["occurrence-include-repeats"], bool):
        raise ValueError("occurrence-include-repeats must be boolean")
    length = config["occurrence-max-repeat-length"]
    if isinstance(length, bool) or not isinstance(length, int) or not 1 <= length <= 100:
        raise ValueError("occurrence-max-repeat-length must be an integer in 1..100")
    overrides = config["occurrence-family-overrides"]
    if not isinstance(overrides, dict) or any(not isinstance(key, str) for key in overrides):
        raise ValueError("occurrence-family-overrides must be a mapping of family names to percentages")
    for value in [config["occurrence-cutoff-percent"], *overrides.values()]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Occurrence cutoffs must be finite numbers")
        if not 0 <= value <= 50:
            raise ValueError("Occurrence cutoffs must be between 0 and 50 percent")


def _scalar(value):
    return value.item() if isinstance(value, np.generic) else value


def _observations(rows, source):
    parsed, extended, extended_known = history_values(rows)
    values, known, kinds, families = {}, {}, {}, {}
    if source in {"legacy", "legacy_extended"}:
        from src.core.legacy_occurrence_patterns import (
            LEGACY_FAMILIES,
            LEGACY_FEATURE_KINDS,
            legacy_history_values,
        )

        _, legacy, legacy_known = legacy_history_values(parsed)
        values.update(legacy)
        known.update(legacy_known)
        kinds.update(LEGACY_FEATURE_KINDS)
        for family, names in LEGACY_FAMILIES.items():
            families.update({name: "legacy:" + family for name in names})
    if source in {"extended", "legacy_extended"}:
        values.update(extended)
        known.update(extended_known)
        kinds.update({name: "categorical" if name in CATEGORICAL else "tail" for name in extended})
        families.update({name: "extended:" + name for name in extended})
    return parsed, values, known, kinds, families


def _clause_mask(values, clause):
    data = values[clause["feature"]]
    op = clause["op"]
    if op == "not_in":
        return ~np.isin(data, clause["values"])
    threshold = clause["threshold"]
    if op == "lt":
        return data < threshold
    if op == "gt":
        return data > threshold
    if op == "le":
        return data <= threshold
    if op == "ge":
        return data >= threshold
    if op == "eq":
        return data == threshold
    raise ValueError(f"Unknown empirical exclusion operator: {op}")


def learn_occurrence_exclusion(rows, config):
    """Select each literal condition from ALL available prior observations."""
    validate_exclusion_settings(config)
    parsed, values, known, kinds, families = _observations(rows, config["occurrence-pattern-source"])
    if not parsed:
        raise ValueError("Empirical exclusions require past draws")
    overrides = config["occurrence-family-overrides"]
    if set(overrides) - set(families.values()):
        raise ValueError(f"Unknown occurrence families: {sorted(set(overrides) - set(families.values()))}")
    rules, statistics, unobserved = [], {}, []
    rounds = [round_num for round_num, _ in parsed]
    dynamic_names = sorted(set(values) & set(TEMPORAL_NAMES))
    _, current_known = context_values(np.empty((0, 6), dtype=np.int16), parsed, dynamic_names)

    def add(name, clause, occurrences, opportunities, *, kind="single", length=None, active=True):
        family = families[name]
        cutoff = float(overrides.get(family, config["occurrence-cutoff-percent"]))
        frequency = occurrences / opportunities if opportunities else None
        # Literal zero COUNT is permitted even if the conditional opportunity
        # has never occurred. It is labelled unknown-rate, never called 0%.
        if occurrences and (frequency is None or 100 * frequency > cutoff + 1e-12):
            return
        rule = {
            "id": len(rules),
            "feature": name,
            "family": family,
            "kind": kind,
            "clauses": [clause],
            "training_occurrences": int(occurrences),
            "training_opportunities": int(opportunities),
            "occurrence_rate": frequency,
            "cutoff_percent": cutoff,
            "evidence": "unobserved_opportunity" if not opportunities else "observed_history",
            "active_for_prediction": bool(active and (kind == "repeat" or current_known.get(name, True))),
            "status": "selected",
        }
        if length is not None:
            rule["length"] = int(length)
        rules.append(rule)

    for name, data in values.items():
        observed = data[known[name]]
        unique, counts = np.unique(observed, return_counts=True)
        statistics[name] = {
            "family": families[name],
            "kind": kinds[name],
            "observed_draws": len(observed),
            "counts": [{"value": _scalar(v), "count": int(n)} for v, n in zip(unique, counts)],
        }
        if not len(observed):
            unobserved.append(name)
            continue
        if name in {"history_max_match", "legacy_match_max"}:
            for threshold in range(3, 7):
                add(
                    name,
                    {"feature": name, "op": "ge", "threshold": threshold},
                    int((observed >= threshold).sum()),
                    len(observed),
                )
        elif kinds[name] == "categorical":
            add(name, {"feature": name, "op": "not_in", "values": [_scalar(v) for v in unique]}, 0, len(observed))
            for value, count in zip(unique, counts):
                add(name, {"feature": name, "op": "eq", "threshold": _scalar(value)}, int(count), len(observed))
        else:
            # Retain the original range-filter meaning: continuous values are
            # NOT rejected simply because their exact decimal never appeared.
            add(name, {"feature": name, "op": "lt", "threshold": _scalar(unique[0])}, 0, len(observed))
            add(name, {"feature": name, "op": "gt", "threshold": _scalar(unique[-1])}, 0, len(observed))
            cutoff = float(overrides.get(families[name], config["occurrence-cutoff-percent"])) / 100
            low = np.flatnonzero(np.cumsum(counts) / len(observed) <= cutoff + 1e-12)
            high = np.flatnonzero(np.cumsum(counts[::-1]) / len(observed) <= cutoff + 1e-12)
            if len(low):
                index = int(low[-1])
                add(
                    name,
                    {"feature": name, "op": "le", "threshold": _scalar(unique[index])},
                    int(counts[: index + 1].sum()),
                    len(observed),
                )
            if len(high):
                index = len(unique) - 1 - int(high[-1])
                add(
                    name,
                    {"feature": name, "op": "ge", "threshold": _scalar(unique[index])},
                    int(counts[index:].sum()),
                    len(observed),
                )
        if not config["occurrence-include-repeats"] or kinds[name] != "categorical":
            continue
        opportunities, successes = Counter(), Counter()
        previous, run = None, 0
        for i, value in enumerate(data):
            if not known[name][i] or i and rounds[i] != rounds[i - 1] + 1:
                previous, run = None, 0
            if not known[name][i]:
                continue
            value = _scalar(value)
            if run:
                opportunities[(previous, run)] += 1
                successes[(previous, run)] += int(value == previous)
            run = run + 1 if value == previous else 1
            previous = value
        for value in unique:
            value = _scalar(value)
            for length in range(1, config["occurrence-max-repeat-length"] + 1):
                key = value, length
                add(
                    name,
                    {"feature": name, "op": "eq", "threshold": value},
                    successes[key],
                    opportunities[key],
                    kind="repeat",
                    length=length,
                    active=bool(known[name][-1] and value == previous and length == run),
                )

    policy = {
        "version": 3,
        "strategy": "occurrence_exclusion",
        "status": "applied_empirical_exclusions",
        "history_count": len(parsed),
        "training_count": len(parsed),
        "validation_count": 0,
        "threshold_training_until": parsed[-1][0],
        "prediction_round": parsed[-1][0] + 1,
        "context": {"history": [[r, ticket.astype(int).tolist()] for r, ticket in parsed]},
        "rules": rules,
        "candidates": rules,
        "feature_statistics": statistics,
        "unknown_context_features": unobserved,
        "search": {
            "method": "fixed_empirical_cutoff",
            "cutoff_percent": config["occurrence-cutoff-percent"],
            "family_overrides": overrides,
            "source": config["occurrence-pattern-source"],
            "superiority_veto": False,
        },
        "combined": {
            "active_rule_count": sum(r["active_for_prediction"] for r in rules),
            "selected_rule_count": len(rules),
            "selected_strategy": "occurrence_exclusion",
            "fallback_reason": None,
            "superiority_veto": False,
        },
        "interpretation": "User-selected historical occurrence exclusions. A future first occurrence may be lost. "
        "In-sample zero occurrences are not validation or a zero future probability. "
        "Relearn from all prior draws and rebuild the full universe each round; no superiority veto.",
    }
    LOGGER.info(
        "[미출현/희귀 제외] 기준 %.3f%%, %s개 특징, 선택 %s조건, 현재 문맥 적용 %s조건, 우월성 OFF 전환 없음",
        config["occurrence-cutoff-percent"],
        len(values),
        len(rules),
        policy["combined"]["active_rule_count"],
    )
    return policy


def filter_occurrence_pool(combos, policy, batch_size=100000):
    """Apply the frozen exclusions and report exact OR-union/marginal counts."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    history = [(int(r), np.asarray(ticket, dtype=np.int16)) for r, ticket in policy["context"]["history"]]
    if not history or policy["prediction_round"] != history[-1][0] + 1:
        raise ValueError("An exclusion policy predicts only the next draw after its history")
    rules = policy["rules"]
    names = sorted({r["feature"] for r in rules if r["active_for_prediction"]})
    legacy_names = [name for name in names if name.startswith("legacy_") and name != "legacy_match_max"]
    extended_names = [name for name in names if not name.startswith("legacy_") and name != "history_max_match"]
    match_index = None
    match_minimum = 6
    if {"history_max_match", "legacy_match_max"} & set(names):
        from src.core.historical_match import HistoricalMatchIndex

        match_index = HistoricalMatchIndex([ticket for _, ticket in history])
        match_minimum = min(
            rule["clauses"][0]["threshold"]
            for rule in rules
            if rule["feature"] in {"history_max_match", "legacy_match_max"} and rule["active_for_prediction"]
        )
    keep = np.ones(len(combos), dtype=bool)
    raw, marginal = np.zeros(len(rules), dtype=np.int64), np.zeros(len(rules), dtype=np.int64)
    for start in range(0, len(combos), batch_size):
        end = start + batch_size
        chunk = combos[start:end]
        values, available = {}, {}
        if match_index is not None:
            # All match exclusions use >=3..6. Avoid computing unused exact
            # 0/1/2 buckets twice for the legacy and extended names.
            matched = match_index.maximum_matches(chunk, minimum=match_minimum)
            for name in {"history_max_match", "legacy_match_max"} & set(names):
                values[name], available[name] = matched, True
        if legacy_names:
            from src.core.legacy_occurrence_patterns import legacy_pattern_values

            values.update(legacy_pattern_values(chunk, history, legacy_names, match_index=match_index))
            available.update({name: True for name in legacy_names})
        if extended_names:
            extra, known = context_values(chunk, history, extended_names, match_index=match_index)
            values.update(extra)
            available.update(known)
        rejected = np.zeros(len(chunk), dtype=bool)
        for i, rule in enumerate(rules):
            if not rule["active_for_prediction"] or not available[rule["feature"]]:
                continue
            blocked = _clause_mask(values, rule["clauses"][0])
            raw[i] += int(blocked.sum())
            marginal[i] += int((blocked & ~rejected).sum())
            rejected |= blocked
        end = start + len(chunk)
        keep[start:end] = ~rejected
    indices = np.flatnonzero(keep).astype(np.int32)
    return indices, {
        "policy_fingerprint": policy["fingerprint"],
        "train_until": policy["train_until"],
        "input_combinations": len(combos),
        "retained_combinations": len(indices),
        "pattern_rejected": len(combos) - len(indices),
        "score_rejected": 0,
        "rules": [
            {**r, "raw_removed_count": int(raw[i]), "marginal_removed_count": int(marginal[i])}
            for i, r in enumerate(rules)
        ],
        "historical_validation": policy["combined"],
        "policy_status": policy["status"],
        "note": "Empirical exclusions actually applied; no superiority veto or automatic OFF. "
        "Raw counts overlap; marginal counts sum to exact union removal. "
        "Historical zero counts do not guarantee future preservation.",
    }
