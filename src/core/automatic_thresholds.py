"""Chronological, fixed-budget selection of literal empirical cutoffs.

Selection uses a shared uniform candidate reservoir and the exact same ranking
function as prediction. No superiority screen disables empirical exclusions.
An activation tick is the first tested cutoff at which a candidate is rejected.
It represents the existing literal clauses, including unknown zero-opportunity
continuations; it is not a future probability estimate.
"""

from collections import Counter
import hashlib
import json
import logging
import math
import os
from numbers import Integral, Real
import time

import numpy as np

from src.core.occurrence_exclusion_policy import SETTINGS as EXCLUSION_SETTINGS
from src.core.occurrence_exclusion_policy import _observations, validate_exclusion_settings
from src.core.occurrence_patterns import context_values


LOGGER = logging.getLogger(__name__)
MODES = ("uniform", "bayesian", "ml", "blend")
SETTINGS = {
    "auto-tuning-rounds": 60,
    "auto-selection-rounds": 30,
    "auto-candidate-count": 30000,
    "auto-tickets": 1000,
    "auto-step-percent": 0.1,
    "auto-max-percent": 50.0,
    "auto-coordinate-passes": 2,
    "auto-metric": "any_prize",
    "auto-seed": 20260905,
}
_MATCH = {"legacy_match_max", "history_max_match"}


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def validate_settings(config):
    """Validate explicit grids and budgets without changing the supplied mapping."""
    merged = {**EXCLUSION_SETTINGS, **SETTINGS, **config}
    validate_exclusion_settings(merged)
    for name in ("auto-tuning-rounds", "auto-selection-rounds", "auto-candidate-count", "auto-tickets"):
        _integer(merged[name], name)
    _integer(merged["auto-coordinate-passes"], "auto-coordinate-passes", minimum=0)
    _integer(merged["auto-seed"], "auto-seed", minimum=0)
    if merged["auto-seed"] > 2**32 - 1:
        raise ValueError("auto-seed must fit the number model's uint32 seed")
    for name in ("auto-step-percent", "auto-max-percent"):
        value = merged[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    maximum, step = merged["auto-max-percent"], merged["auto-step-percent"]
    if maximum > 50 or not math.isclose(maximum / step, round(maximum / step), abs_tol=1e-10):
        raise ValueError("auto-max-percent must be <=50 and an integer multiple of auto-step-percent")
    if round(maximum / step) > 65000:
        raise ValueError("Automatic grid exceeds the uint16 activation representation")
    if merged["auto-candidate-count"] < merged["auto-tickets"]:
        raise ValueError("The shared candidate reservoir cannot supply the ticket budget")
    if merged["auto-candidate-count"] > math.comb(45, 6):
        raise ValueError("Candidate reservoir exceeds the six-number universe")
    family_count = {"legacy": 19, "extended": 43, "legacy_extended": 62}[merged["occurrence-pattern-source"]]
    frame_bytes = merged["auto-candidate-count"] * (2 * family_count + 4 * len(MODES) + 1)
    if frame_bytes * max(merged["auto-tuning-rounds"], merged["auto-selection-rounds"]) > 1024**3:
        raise ValueError("Automatic activation/ranking cache exceeds the 1 GiB budget; no partial search is run")
    if merged["auto-metric"] not in {"any_prize", "four_plus", "fifth_prize"}:
        raise ValueError("Unknown automatic primary metric")
    return merged


def _seed(seed, round_num, purpose):
    return int.from_bytes(hashlib.sha256(f"{seed}:{round_num}:{purpose}".encode()).digest()[:8], "big")


def _tickets(combos):
    array = np.asarray(combos)
    if array.ndim != 2 or array.shape[1] != 6 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("Candidates must be an integer N by 6 array")
    if np.any((array < 1) | (array > 45)):
        raise ValueError("Candidate numbers must be in 1..45")
    ordered = np.ascontiguousarray(np.sort(array, axis=1), dtype=np.uint8)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError("Candidate tickets must contain distinct numbers")
    keys = ordered.view(np.dtype((np.void, 6))).ravel()
    if len(np.unique(keys)) != len(ordered):
        raise ValueError("Candidate reservoir contains duplicate combinations")
    return ordered


def sample_candidates(seed, round_num, count=30000):
    """Return the same ordered, unique, uniform reservoir for each policy/mode."""
    seed = _integer(seed, "seed", 0)
    round_num = _integer(round_num, "round_num")
    count = _integer(count, "count")
    if count > math.comb(45, 6):
        raise ValueError("Candidate count exceeds the universe")
    rng = np.random.default_rng(_seed(seed, round_num, "automatic_candidates"))
    accepted = np.empty((count, 6), dtype=np.uint8)
    size = 0
    while size < count:
        proposed = np.sort(np.argpartition(rng.random((min(count - size, 30000), 45)), 5, axis=1)[:, :6] + 1, axis=1)
        combined = np.ascontiguousarray(np.concatenate((accepted[:size], proposed)), dtype=np.uint8)
        _, first = np.unique(combined.view(np.dtype((np.void, 6))).ravel(), return_index=True)
        size = len(first)
        accepted[:size] = combined[np.sort(first)]
    return accepted


def _parsed(rows):
    from src.core.historical_filter_features import _history_rows

    parsed = _history_rows(_history_triples(rows))
    if not parsed:
        raise ValueError("Automatic prediction requires past draws")
    return parsed


def _history_triples(rows):
    output = []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) not in (2, 3):
            raise ValueError("History must contain (round, numbers[, date]) rows")
        output.append((row[0], row[1], row[2] if len(row) == 3 else None))
    return output


def _model_metadata(models):
    if models is None:
        return None
    return models.get("metadata") or {key: value for key, value in models.items() if not key.endswith("_probabilities")}


def _validate_models(models, parsed):
    metadata = _model_metadata(models)
    expected = [(int(r), ticket.astype(int).tolist()) for r, ticket in parsed]
    checksum = hashlib.sha256(json.dumps(expected, separators=(",", ":")).encode()).hexdigest()
    if not isinstance(metadata, dict) or metadata.get("train_until") != parsed[-1][0]:
        raise ValueError("Number model training cutoff differs from prediction history")
    if metadata.get("history_count") != len(parsed) or metadata.get("history_sha256") != checksum:
        raise ValueError("Number model provenance differs from prediction history")


def _models(history, seed):
    from src.ml.causal_number_model import fit_number_models

    return fit_number_models(history, train_until=int(history[-1][0]), seed=int(seed))


def _ranking_order(combos, selection_mode, seed, round_num, models):
    if selection_mode not in MODES:
        raise ValueError("Unknown candidate ranking mode")
    # A ticket's tie priority is independent of the order/size of a filtered
    # subset, so tuning a reservoir and ranking its survivors agree exactly.
    lexical = np.zeros(len(combos), dtype=np.uint64)
    for column in range(6):
        lexical = lexical * np.uint64(46) + combos[:, column].astype(np.uint64)
    priority = lexical ^ np.uint64(_seed(seed, round_num, "automatic_rank"))
    with np.errstate(over="ignore"):
        priority = (priority ^ (priority >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        priority = (priority ^ (priority >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        priority ^= priority >> np.uint64(31)
    scores = np.zeros(len(combos), dtype=np.float64)
    if selection_mode != "uniform":
        probabilities = []
        names = (
            ("bayesian_probabilities", "ml_probabilities")
            if selection_mode == "blend"
            else ("bayesian_probabilities" if selection_mode == "bayesian" else "ml_probabilities",)
        )
        for name in names:
            values = np.asarray(models[name], dtype=np.float64)
            if values.shape != (45,) or not np.isfinite(values).all() or np.any((values <= 0) | (values >= 1)):
                raise ValueError("Number model probabilities must be 45 finite values strictly between zero and one")
            probabilities.append(values)
        marginal = np.mean(probabilities, axis=0)
        log_odds = np.log(marginal) - np.log1p(-marginal)
        scores = log_odds[combos.astype(np.int16) - 1].sum(axis=1)
    return np.lexsort((lexical, priority, -scores)).astype(np.int32), scores


def rank_candidates(combos, history, selection_mode, seed, num_sets=1000, models=None, *, diversify=False, prior=()):
    """Rank already filtered candidates without accepting any target labels."""
    tickets = _tickets(combos)
    budget = _integer(num_sets, "num_sets")
    seed = _integer(seed, "seed", minimum=0)
    if len(tickets) < budget:
        raise ValueError("Insufficient surviving reservoir candidates; exclusions are not relaxed")
    parsed = _parsed(history)
    round_num = parsed[-1][0] + 1
    if models is None and selection_mode != "uniform":
        models = _models(parsed, seed)
    if selection_mode != "uniform":
        _validate_models(models, parsed)
    order, scores = _ranking_order(tickets, selection_mode, seed, round_num, models)
    chosen = order[:budget]
    portfolio = None
    if diversify:
        from src.core.diversity_selector import DiversitySelector, combo_triples

        if budget != 5:
            raise ValueError("Five-ticket diversity requires a budget of five")
        covered = set()
        if os.environ.get("LOTTO_GLOBAL_COVER", "1") != "0":
            covered = {key for previous in prior for key in combo_triples(previous)}
        batch, portfolio = DiversitySelector().select_prize_portfolio(
            tickets[order], num_tickets=budget, quality=scores[order], candidate_sample=len(order),
            prior_triples=covered or None, excluded_tickets=prior, seed=seed % (2**32),
        )
        if len(batch) != budget:
            raise ValueError("Insufficient distinct tickets after prior exclusions")
        positions = {tuple(ticket): index for index, ticket in enumerate(tickets)}
        chosen = [positions[tuple(ticket)] for ticket in batch]
    return tickets[chosen], {
        "five_ticket_diversity": bool(diversify),
        "portfolio_probability": portfolio,
        "selection_mode": selection_mode,
        "train_until": int(parsed[-1][0]),
        "prediction_round": int(round_num),
        "candidate_count": len(tickets),
        "tickets": budget,
        "seed": int(seed),
        "score_min": float(scores[chosen].min()),
        "score_max": float(scores[chosen].max()),
        "score_interpretation": "Sum of marginal number log-odds; not a joint winning probability",
        "blend": "Equal mean of Bayesian and ML marginal probabilities before log-odds",
        "tie_priority": "Seeded ticket-specific permutation with lexical final tie break",
        "models": _model_metadata(models),
    }


def _tick(percent, step, maximum):
    ticks = np.ceil((np.asarray(percent, dtype=np.float64) - 1e-12) / step)
    return np.clip(ticks, 0, maximum + 1).astype(np.uint16)


def _repeat_state(data, known, rounds):
    opportunities, successes = Counter(), Counter()
    previous, length = None, 0
    for i, raw in enumerate(data):
        if not known[i] or (i and rounds[i] != rounds[i - 1] + 1):
            previous, length = None, 0
        if not known[i]:
            continue
        value = raw.item() if isinstance(raw, np.generic) else raw
        if length:
            opportunities[previous, length] += 1
            successes[previous, length] += int(value == previous)
        length = length + 1 if value == previous else 1
        previous = value
    return opportunities, successes, previous, length


def _space(parsed, values, known, kinds, families, config, end=None):
    end = len(parsed) if end is None else end
    history = parsed[:end]
    if not history:
        raise ValueError("Literal activation ticks require earlier draws")
    specs = {}
    rounds = [r for r, _ in history]
    for name, data in values.items():
        data, availability = data[:end], known[name][:end]
        observed = data[availability]
        unique, counts = np.unique(observed, return_counts=True)
        spec = {
            "kind": kinds[name],
            "family": families[name],
            "unique": unique,
            "counts": counts,
            "observed": len(observed),
            "repeat": None,
        }
        if config["occurrence-include-repeats"] and kinds[name] == "categorical" and len(observed):
            opportunities, successes, last, length = _repeat_state(data, availability, rounds)
            if availability[-1] and 1 <= length <= config["occurrence-max-repeat-length"]:
                denominator, numerator = opportunities[last, length], successes[last, length]
                spec["repeat"] = (last, 100 * numerator / denominator if denominator else 0.0, denominator)
        specs[name] = spec
    return {
        "history": history,
        "specs": specs,
        "families": tuple(sorted(set(families.values()))),
        "step": config["auto-step-percent"],
        "maximum": int(round(config["auto-max-percent"] / config["auto-step-percent"])),
    }


def _candidate_values(combos, space):
    from src.core.historical_match import HistoricalMatchIndex
    from src.core.legacy_occurrence_patterns import legacy_pattern_values

    names = tuple(space["specs"])
    history = space["history"]
    match_index = HistoricalMatchIndex([ticket for _, ticket in history]) if _MATCH.intersection(names) else None
    legacy = tuple(n for n in names if n.startswith("legacy_"))
    extended = tuple(n for n in names if not n.startswith("legacy_"))
    values = legacy_pattern_values(combos, history, legacy, match_index=match_index) if legacy else {}
    known = {name: True for name in values}
    if extended:
        extra, available = context_values(combos, history, extended, match_index=match_index)
        values.update(extra)
        known.update(available)
    return values, known


def _activation(values, available, space):
    count = len(next(iter(values.values())))
    families = space["families"]
    family_index = {name: i for i, name in enumerate(families)}
    maximum, step = space["maximum"], space["step"]
    result = np.full((len(families), count), maximum + 1, dtype=np.uint16)
    for name, spec in space["specs"].items():
        unique, counts, n = spec["unique"], spec["counts"], spec["observed"]
        if not n or not available.get(name, True):
            continue
        data = np.asarray(values[name])
        percentages = np.full(count, np.inf)
        if name in _MATCH:
            for threshold in range(3, 7):
                rate = 100 * int(counts[unique >= threshold].sum()) / n
                percentages = np.minimum(percentages, np.where(data >= threshold, rate, np.inf))
        elif spec["kind"] == "categorical":
            where = np.searchsorted(unique, data)
            clipped = np.minimum(where, len(unique) - 1)
            percentages = np.where((where < len(unique)) & (unique[clipped] == data), 100 * counts[clipped] / n, 0.0)
        else:
            lower = np.searchsorted(unique, data, side="left")
            upper = np.searchsorted(unique, data, side="right") - 1
            prefix = np.cumsum(counts)
            suffix = np.cumsum(counts[::-1])[::-1]
            percentages = np.minimum(
                100 * prefix[np.clip(lower, 0, len(unique) - 1)] / n,
                100 * suffix[np.clip(upper, 0, len(unique) - 1)] / n,
            )
            percentages[(data < unique[0]) | (data > unique[-1])] = 0.0
        if spec["repeat"] is not None:
            last, rate, _ = spec["repeat"]
            percentages = np.minimum(percentages, np.where(data == last, rate, np.inf))
        row = family_index[spec["family"]]
        result[row] = np.minimum(result[row], _tick(percentages, step, maximum))
    return result


def family_activation_ticks(combos, rows, config=None):
    """Expose exact grid activation for equivalence tests and audit tooling."""
    config = validate_settings(config or {})
    parsed, values, known, kinds, families = _observations(_history_triples(rows), config["occurrence-pattern-source"])
    space = _space(parsed, values, known, kinds, families, config)
    measured, available = _candidate_values(_tickets(combos), space)
    return space["families"], _activation(measured, available, space)


def _selection_curve(order, activation, hits, budget, maximum):
    """Exact fixed-ranking top-budget results for every increasing cutoff.

    Deletions move the selection boundary only forwards. Each candidate enters
    and leaves the selected prefix at most once; this avoids 501 re-sorts.
    Columns are any prizes, four-plus, fifth prizes, survivors, full-budget.
    """
    activation, hits = activation[order], hits[order]
    alive = activation > 0
    positions = np.flatnonzero(alive)[:budget]
    chosen = len(positions)
    boundary = int(positions[-1]) if chosen else -1
    selected_hits = np.bincount(hits[positions], minlength=7).astype(np.int64)
    remaining = int(alive.sum())
    result = np.zeros((maximum + 1, 5), dtype=np.int64)

    def output():
        return [
            int(selected_hits[3:].sum()),
            int(selected_hits[4:].sum()),
            int(selected_hits[3]),
            remaining,
            int(chosen == budget),
        ]

    sorted_positions = np.argsort(activation, kind="stable")
    ordered_ticks = activation[sorted_positions]
    changes = np.unique(ordered_ticks[(ordered_ticks > 0) & (ordered_ticks <= maximum)])
    previous = 0
    for raw_tick in changes:
        tick = int(raw_tick)
        result[previous:tick] = output()
        lo = np.searchsorted(ordered_ticks, tick, side="left")
        hi = np.searchsorted(ordered_ticks, tick, side="right")
        removed = sorted_positions[lo:hi]
        previously_selected = removed[removed <= boundary]
        selected_hits -= np.bincount(hits[previously_selected], minlength=7)
        chosen -= len(previously_selected)
        alive[removed] = False
        remaining -= len(removed)
        while chosen < budget and boundary + 1 < len(alive):
            begin = boundary + 1
            stop = min(len(alive), boundary + 1025)
            needed = budget - chosen
            additional = np.flatnonzero(alive[begin:stop])[:needed] + begin
            if len(additional):
                selected_hits += np.bincount(hits[additional], minlength=7)
                chosen += len(additional)
                boundary = int(additional[-1])
            if chosen < budget:
                boundary = stop - 1
        previous = tick
    result[previous:] = output()
    return result


def _prepare_frame(index, parsed, values, known, kinds, families, config):
    round_num = parsed[index][0]
    if parsed[index - 1][0] != round_num - 1:
        raise ValueError(f"Tuning target {round_num} lacks its immediately preceding draw")
    space = _space(parsed, values, known, kinds, families, config, end=index)
    combos = sample_candidates(config["auto-seed"], round_num, config["auto-candidate-count"])
    measured, available = _candidate_values(combos, space)
    ticks = _activation(measured, available, space)
    models = _models(space["history"], config["auto-seed"])
    orders = {mode: _ranking_order(combos, mode, config["auto-seed"], round_num, models)[0] for mode in MODES}
    # Only after all candidate ranks are fixed do target values enter scoring.
    winning = parsed[index][1]
    hits = np.isin(combos, winning).sum(axis=1).astype(np.uint8)
    winner_values = {name: np.asarray([data[index]]) for name, data in values.items()}
    winner_known = {name: bool(mask[index]) for name, mask in known.items()}
    winner_ticks = _activation(winner_values, winner_known, space)[:, 0]
    return {
        "round": int(round_num),
        "train_until": int(space["history"][-1][0]),
        "ticks": ticks,
        "winner_ticks": winner_ticks,
        "orders": orders,
        "hits": hits,
        "families": space["families"],
        "candidate_sha256": hashlib.sha256(combos.tobytes()).hexdigest(),
        "model_metadata": _model_metadata(models),
    }


def _blocked_counts(state, index, frame, thresholds):
    """후보마다 현재 임계값에 걸린 계열 수를 센다. ``state``가 있으면 바뀐 계열만 다시 센다."""
    ticks = frame["ticks"]
    saved = None if state is None else state.get(index)
    if saved is None or saved[0] is not ticks:
        counts = np.zeros(ticks.shape[1], dtype=np.uint16)
        for row, limit in enumerate(thresholds):
            counts += ticks[row] <= limit
        saved = (ticks, thresholds.copy(), counts)
        if state is not None:
            state[index] = saved
        return counts
    _, previous, counts = saved
    for row in np.flatnonzero(previous != thresholds):
        counts -= ticks[row] <= previous[row]
        counts += ticks[row] <= thresholds[row]
        previous[row] = thresholds[row]
    return counts


def _curve(frames, mode, thresholds, group, config, state=None):
    """한 계열군의 임계값만 움직인 곡선. ``state``는 같은 frames로 반복 호출할 때 넘기는 빈 dict다."""
    maximum = int(round(config["auto-max-percent"] / config["auto-step-percent"]))
    result = np.zeros((maximum + 1, 6), dtype=np.int64)
    group = np.asarray(group, dtype=np.intp)
    group_set = set(group.tolist())
    others = np.asarray([i for i in range(len(thresholds)) if i not in group_set], dtype=np.intp)
    effective = {0}
    for index, frame in enumerate(frames):
        if len(others):
            # 전체에서 걸린 수와 이 계열군에서 걸린 수가 같으면 나머지 계열은 모두 통과한 것이다.
            in_group = np.count_nonzero(frame["ticks"][group] <= thresholds[group, None], axis=0)
            allowed = _blocked_counts(state, index, frame, thresholds) == in_group
            winner_allowed = bool(np.all(frame["winner_ticks"][others] > thresholds[others]))
        else:
            allowed, winner_allowed = np.ones(len(frame["hits"]), dtype=bool), True
        minimum = frame["ticks"][group].min(axis=0)
        order = frame["orders"][mode]
        order = order[allowed[order]]
        result[:, :5] += _selection_curve(order, minimum, frame["hits"], config["auto-tickets"], maximum)
        winner_minimum = int(frame["winner_ticks"][group].min())
        result[:, 5] += winner_allowed & (np.arange(maximum + 1) < winner_minimum)
        effective.update(int(v) for v in np.unique(minimum[allowed]) if v <= maximum)
        if winner_allowed and winner_minimum <= maximum:
            effective.add(winner_minimum)
    return result, sorted(effective)


def _evaluate(frames, mode, thresholds, config):
    result = np.zeros(6, dtype=np.int64)
    insufficient = []
    for frame in frames:
        allowed = np.all(frame["ticks"] > thresholds[:, None], axis=0)
        order = frame["orders"][mode]
        selected = order[allowed[order]][: config["auto-tickets"]]
        hits = frame["hits"][selected]
        feasible = len(selected) == config["auto-tickets"]
        if not feasible:
            insufficient.append(frame["round"])
        result += [
            int((hits >= 3).sum()),
            int((hits >= 4).sum()),
            int((hits == 3).sum()),
            int(allowed.sum()),
            int(feasible),
            int(np.all(frame["winner_ticks"] > thresholds)),
        ]
    return result, insufficient


def _metrics(raw, count, config):
    return {
        "any_prizes": int(raw[0]),
        "four_plus_prizes": int(raw[1]),
        "fifth_prizes": int(raw[2]),
        "mean_sample_survivors": float(raw[3] / count),
        "estimated_pool_fraction": float(raw[3] / count / config["auto-candidate-count"]),
        "feasible_rounds": int(raw[4]),
        "round_count": count,
        "full_budget": bool(raw[4] == count),
        "winning_combinations_retained": int(raw[5]),
        "tickets_per_round": config["auto-tickets"],
        "sample_only_feasibility": True,
    }


def _objective(raw, thresholds, common_tick, config, count):
    metric_column = {"any_prize": 0, "four_plus": 1, "fifth_prize": 2}[config["auto-metric"]]
    return (
        int(raw[4] == count),
        int(raw[metric_column]),
        int(raw[1]),
        int(raw[5]),
        -int(np.count_nonzero(thresholds != common_tick)),
        -int(thresholds.sum()),
        -int(common_tick),
    )


def _groups(frames, families):
    grouped = {}
    for index in range(len(families)):
        fingerprint = hashlib.sha256()
        for frame in frames:
            fingerprint.update(frame["ticks"][index].tobytes())
            fingerprint.update(frame["winner_ticks"][[index]].tobytes())
        grouped.setdefault(fingerprint.hexdigest(), []).append(index)
    return list(grouped.values())


def _coordinate_ticks(effective, common_tick):
    # The common cutoff may lie inside an interval with no activation event.
    # Include it so an equal-scoring override can return to fewer parameters.
    return sorted(set(effective) | {int(common_tick)})


def _policy_record(mode, style, common, thresholds, families, raw, count, config):
    step = config["auto-step-percent"]

    def percent(tick):
        return round(float(tick) * step, 10)

    return {
        "selection_mode": mode,
        "selected_style": style,
        "cutoff_percent": percent(common),
        "family_overrides": {name: percent(tick) for name, tick in zip(families, thresholds) if tick != common},
        "all_family_thresholds": {name: percent(tick) for name, tick in zip(families, thresholds)},
        "threshold_ticks": thresholds.astype(int).tolist(),
        "common_tick": int(common),
        "tuning": _metrics(raw, count, config),
    }


def optimize_thresholds(rows, config):
    """Explore on earlier targets, select once on later targets, then freeze.

    The returned policy is the best tested fixed-budget selection policy. The
    last selection block is not itself an unbiased performance estimate.
    """
    started = time.perf_counter()
    config = validate_settings(config)
    parsed, values, known, kinds, family_map = _observations(
        _history_triples(rows), config["occurrence-pattern-source"]
    )
    tune_count, select_count = config["auto-tuning-rounds"], config["auto-selection-rounds"]
    if len(parsed) <= tune_count + select_count:
        raise ValueError("Insufficient history for disjoint tuning/selection blocks and earlier training")
    start, middle = len(parsed) - tune_count - select_count, len(parsed) - select_count
    frames = []
    for i in range(start, middle):
        frames.append(_prepare_frame(i, parsed, values, known, kinds, family_map, config))
        LOGGER.info("[자동 임계값] 튜닝 회차 준비 %s/%s: 대상 %s, 학습끝 %s", len(frames), tune_count, parsed[i][0], parsed[i - 1][0])
    families = frames[0]["families"]
    zero = np.zeros(len(families), dtype=np.uint16)
    maximum = int(round(config["auto-max-percent"] / config["auto-step-percent"]))
    groups = _groups(frames, families)
    common_grid, coordinate_trace, finalists = [], [], []
    blocked_state = {}
    for mode in MODES:
        LOGGER.info("[자동 임계값] %s 공통 %s개 임계값 비교", mode, maximum + 1)
        curve, _ = _curve(frames, mode, zero, list(range(len(families))), config, blocked_state)
        best_tick = max(
            range(maximum + 1),
            key=lambda tick: _objective(curve[tick], np.full(len(families), tick), tick, config, tune_count),
        )
        common = np.full(len(families), best_tick, dtype=np.uint16)
        for tick in range(maximum + 1):
            common_grid.append(
                {
                    "selection_mode": mode,
                    "cutoff_percent": round(tick * config["auto-step-percent"], 10),
                    **_metrics(curve[tick], tune_count, config),
                }
            )
        finalists.append(_policy_record(mode, "literal0", 0, zero, families, curve[0], tune_count, config))
        finalists.append(
            _policy_record(mode, "common", best_tick, common, families, curve[best_tick], tune_count, config)
        )
        current, current_raw = common.copy(), curve[best_tick].copy()
        for pass_index in range(config["auto-coordinate-passes"]):
            changed = False
            for group_index, group in enumerate(groups):
                candidate_curve, effective = _curve(frames, mode, current, group, config, blocked_state)
                effective = _coordinate_ticks(effective, best_tick)
                old_objective = _objective(current_raw, current, best_tick, config, tune_count)
                best_candidate, best_raw, best_objective = current.copy(), current_raw.copy(), old_objective
                for tick in effective:
                    candidate = current.copy()
                    candidate[group] = tick
                    objective = _objective(candidate_curve[tick], candidate, best_tick, config, tune_count)
                    if objective > best_objective:
                        best_candidate, best_raw, best_objective = candidate, candidate_curve[tick].copy(), objective
                moved = not np.array_equal(best_candidate, current)
                coordinate_trace.append(
                    {
                        "selection_mode": mode,
                        "pass": pass_index + 1,
                        "families": [families[i] for i in group],
                        "changed": moved,
                        "before_ticks": current[group].astype(int).tolist(),
                        "after_ticks": best_candidate[group].astype(int).tolist(),
                        "tested_effective_ticks": effective,
                        "scores": [
                            {"tick": tick, **_metrics(candidate_curve[tick], tune_count, config)} for tick in effective
                        ],
                    }
                )
                changed |= moved
                current, current_raw = best_candidate, best_raw
                LOGGER.info(
                    "[자동 임계값] %s 좌표 탐색 %s/%s, 계열군 %s/%s, 유효값 %s개, 변경 %s",
                    mode,
                    pass_index + 1,
                    config["auto-coordinate-passes"],
                    group_index + 1,
                    len(groups),
                    len(effective),
                    moved,
                )
            if not changed:
                break
        finalists.append(
            _policy_record(mode, "per_family", best_tick, current, families, current_raw, tune_count, config)
        )
    # Freeze the candidate list before any selection labels are scored.
    finalist_fingerprint = hashlib.sha256(
        repr([(r["selection_mode"], r["threshold_ticks"]) for r in finalists]).encode()
    ).hexdigest()
    tuning_rounds = [frame["round"] for frame in frames]
    tuning_metadata = [
        {key: frame[key] for key in ("round", "train_until", "candidate_sha256", "model_metadata")} for frame in frames
    ]
    del frames, blocked_state
    validation_frames = []
    for i in range(middle, len(parsed)):
        validation_frames.append(_prepare_frame(i, parsed, values, known, kinds, family_map, config))
        LOGGER.info(
            "[자동 임계값] 선택 회차 준비 %s/%s: 대상 %s, 학습끝 %s",
            len(validation_frames),
            select_count,
            parsed[i][0],
            parsed[i - 1][0],
        )
    unique_scores = {}
    for candidate in finalists:
        key = candidate["selection_mode"], tuple(candidate["threshold_ticks"])
        if key not in unique_scores:
            unique_scores[key] = _evaluate(validation_frames, key[0], np.asarray(key[1], dtype=np.uint16), config)
        raw, insufficient = unique_scores[key]
        candidate["validation"] = {**_metrics(raw, select_count, config), "insufficient_sample_rounds": insufficient}
    valid = [r for r in finalists if r["tuning"]["full_budget"] and r["validation"]["full_budget"]]
    if not valid:
        raise ValueError(
            "No tested policy supplies every fixed ticket budget; "
            "insufficient sample is not proof of an empty full pool"
        )

    def selected_key(candidate):
        raw = unique_scores[candidate["selection_mode"], tuple(candidate["threshold_ticks"])][0]
        objective = _objective(
            raw, np.asarray(candidate["threshold_ticks"]), candidate["common_tick"], config, select_count
        )
        return (*objective, -len(candidate["family_overrides"]), -MODES.index(candidate["selection_mode"]))

    selected = max(valid, key=selected_key)
    return {
        **{
            key: selected[key]
            for key in (
                "cutoff_percent",
                "family_overrides",
                "selection_mode",
                "selected_style",
                "all_family_thresholds",
                "tuning",
                "validation",
            )
        },
        "status": "selected_tested_policy",
        "metric": config["auto-metric"],
        "configuration": dict(config),
        "train_until": int(parsed[-1][0]),
        "prediction_round": int(parsed[-1][0] + 1),
        "tuning_rounds": tuning_rounds,
        "selection_rounds": [f["round"] for f in validation_frames],
        "tuning_frame_metadata": tuning_metadata,
        "selection_frame_metadata": [
            {key: f[key] for key in ("round", "train_until", "candidate_sha256", "model_metadata")}
            for f in validation_frames
        ],
        "common_grid": common_grid,
        "common_grid_values": [round(t * config["auto-step-percent"], 10) for t in range(maximum + 1)],
        "coordinate_trace": coordinate_trace,
        "candidates": finalists,
        "unique_finalist_count": len(unique_scores),
        "finalist_fingerprint_before_selection": finalist_fingerprint,
        "family_names": list(families),
        "tied_sample_effect_groups": [[families[i] for i in group] for group in groups],
        "superiority_veto": False,
        "filter_off_candidate": False,
        "interpretation": (
            "Best tested fixed-budget policy, not a guarantee of improved future odds. "
            "Selection-block scores are used for selection."
        ),
        "candidate_scope": (
            "A shared uniform reservoir; sample feasibility and removal estimates "
            "do not establish exact full-pool counts."
        ),
        "duplicate_group_scope": (
            "Identical activation on tuning reservoirs and tuning winning combinations; "
            "no claim of full-universe equivalence."
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
