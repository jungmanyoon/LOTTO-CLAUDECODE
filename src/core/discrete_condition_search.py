"""Fixed-budget search over literal match/parity states and clause toggles.

Percentages never activate conditions here. Labels are supplied only by the
backtesting caller, after causal candidate features and ranks have been saved.
"""

import numpy as np
from numba import njit


MATCH_LIMITS = (7, 6, 5, 4)  # Seven is the explicit no-added-match-exclusion state.
CORE_STATE_COUNT = 4 * 128


def decode_state(state):
    if (
        isinstance(state, (bool, np.bool_))
        or not isinstance(state, (int, np.integer))
        or not 0 <= state < CORE_STATE_COUNT
    ):
        raise ValueError("Invalid discrete core state")
    limit = MATCH_LIMITS[state // 128]
    return {
        "match_ge": None if limit == 7 else limit,
        "odd_reject_values": [value for value in range(7) if (state % 128) & (1 << value)],
    }


def allowed_core(base_allowed, matches, odd, state):
    decode_state(state)
    limit, rejected = MATCH_LIMITS[state // 128], state % 128
    return base_allowed & (matches < limit) & (((1 << odd.astype(np.int64)) & rejected) == 0)


@njit(cache=True)
def core_grid(order, base_allowed, matches, odd, hits, budget):
    """512 rows: issued count, >=3 count, >=4 count, available candidate count."""
    if budget < 1:
        raise ValueError("Ticket budget must be positive")
    result = np.zeros((512, 4), dtype=np.int64)
    limits = (7, 6, 5, 4)
    histogram = np.zeros((7, 7, 3), dtype=np.int64)
    for candidate in range(len(order)):
        if base_allowed[candidate]:
            match, parity = matches[candidate], odd[candidate]
            histogram[match, parity, 0] += 1
            histogram[match, parity, 1] += hits[candidate] >= 3
            histogram[match, parity, 2] += hits[candidate] >= 4
    for state in range(512):
        limit, rejected = limits[state // 128], state % 128
        available, partial_any, partial_four = 0, 0, 0
        for match in range(limit):
            for parity in range(7):
                if not rejected & (1 << parity):
                    available += histogram[match, parity, 0]
                    partial_any += histogram[match, parity, 1]
                    partial_four += histogram[match, parity, 2]
        result[state, 3] = available
        if available < budget:
            result[state, 0] = available
            result[state, 1] = partial_any
            result[state, 2] = partial_four
            continue
        for position in range(len(order)):
            candidate = order[position]
            if not base_allowed[candidate] or matches[candidate] >= limit:
                continue
            if rejected & (1 << odd[candidate]):
                continue
            result[state, 0] += 1
            result[state, 1] += hits[candidate] >= 3
            result[state, 2] += hits[candidate] >= 4
            if result[state, 0] == budget:
                break
    return result


@njit(cache=True)
def toggle_grid(order, core_allowed, masks, active, hits, budget):
    """Score the current clause subset followed by each one-clause toggle."""
    if budget < 1:
        raise ValueError("Ticket budget must be positive")
    count = masks.shape[0]
    rejected_count = np.zeros(len(core_allowed), dtype=np.int16)
    for clause in range(count):
        if active[clause]:
            rejected_count += masks[clause]
    result = np.zeros((count + 1, 4), dtype=np.int64)
    for variant in range(count + 1):
        clause = variant - 1
        for position in range(len(order)):
            candidate = order[position]
            if not core_allowed[candidate]:
                continue
            rejected = rejected_count[candidate]
            if clause >= 0:
                if active[clause]:
                    rejected -= masks[clause, candidate]
                else:
                    rejected += masks[clause, candidate]
            if rejected != 0:
                continue
            result[variant, 3] += 1
            if result[variant, 0] < budget:
                result[variant, 0] += 1
                result[variant, 1] += hits[candidate] >= 3
                result[variant, 2] += hits[candidate] >= 4
    return result


def policy_mask(frame, state, clause_ids=()):
    allowed = allowed_core(frame["base_allowed"], frame["matches"], frame["odd"], state)
    if clause_ids:
        allowed &= ~np.any(frame["masks"][list(clause_ids)], axis=0)
    return allowed


def issue(frame, policy, budget=1000):
    allowed = policy_mask(frame, policy["state"], policy.get("clauses", ()))
    order = frame["orders"][policy["mode"]]
    indices = order[allowed[order]][:budget]
    return indices, int(np.count_nonzero(allowed))


def winner_retained(frame, state, clauses=()):
    if not frame["winner_base_allowed"]:
        return False
    condition = decode_state(state)
    if condition["match_ge"] is not None and frame["winner_match"] >= condition["match_ge"]:
        return False
    if frame["winner_odd"] in condition["odd_reject_values"]:
        return False
    return not any(frame["winner_masks"][index] for index in clauses)


def aggregate_grid(frames, mode, budget=1000):
    scores = np.zeros((CORE_STATE_COUNT, 6), dtype=np.int64)
    for frame in frames:
        result = core_grid(
            frame["orders"][mode], frame["base_allowed"], frame["matches"], frame["odd"], frame["hits"], budget
        )
        scores[:, :4] += result
        scores[:, 4] += result[:, 0] != budget
        for state in range(CORE_STATE_COUNT):
            scores[state, 5] += winner_retained(frame, state)
    return scores


def score_policy(frames, policy, budget=1000):
    score = np.zeros(6, dtype=np.int64)
    for frame in frames:
        indices, available = issue(frame, policy, budget)
        hits = frame["hits"][indices]
        score += (
            len(indices),
            np.count_nonzero(hits >= 3),
            np.count_nonzero(hits >= 4),
            available,
            len(indices) != budget,
            winner_retained(frame, policy["state"], policy.get("clauses", ())),
        )
    return score


def eligible(score, rounds, max_loss):
    return score[4] == 0 and rounds - score[5] <= int(rounds * max_loss + 1e-9)


def score_key(score, metric, complexity=0):
    primary, secondary = (1, 2) if metric == "any_prize" else (2, 1)
    return int(score[primary]), int(score[secondary]), int(score[5]), -complexity, -int(score[3])


def refine(frames, initial, metric, max_loss, *, budget=1000, steps=8):
    """Bounded coordinate moves, each scoring every add/remove option."""
    policy = {**initial, "clauses": list(initial.get("clauses", ()))}
    clause_count = frames[0]["masks"].shape[0]
    trace = []
    for step in range(steps):
        active = np.zeros(clause_count, dtype=np.bool_)
        active[policy["clauses"]] = True
        scores = np.zeros((clause_count + 1, 6), dtype=np.int64)
        variants = [policy["clauses"]] + [sorted(set(policy["clauses"]) ^ {index}) for index in range(clause_count)]
        for frame in frames:
            result = toggle_grid(
                frame["orders"][policy["mode"]],
                allowed_core(frame["base_allowed"], frame["matches"], frame["odd"], policy["state"]),
                frame["masks"],
                active,
                frame["hits"],
                budget,
            )
            scores[:, :4] += result
            scores[:, 4] += result[:, 0] != budget
            for index, clauses in enumerate(variants):
                scores[index, 5] += winner_retained(frame, policy["state"], clauses)
        valid = [i for i, score in enumerate(scores) if eligible(score, len(frames), max_loss)]
        if not valid:
            break
        chosen = max(valid, key=lambda i: score_key(scores[i], metric, len(variants[i])))
        trace.append({"step": step, "chosen_variant": chosen, "scores": scores.tolist()})
        if chosen == 0:
            break
        policy["clauses"] = variants[chosen]
    return policy, score_policy(frames, policy, budget), trace
