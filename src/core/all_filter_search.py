"""Joint OR search across every supplied condition, with no mandatory baseline.

The search keeps alternative masks for each integer winning-draw loss count.
This is a bounded beam search, not an exhaustive search over all subsets.
Every condition participates in every expanded node's add comparison.
"""

import hashlib
import math
from numbers import Integral

import numpy as np
from numba import njit


def _positive(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def to_words(packed):
    """Copy little-bit-order bytes into zero-padded 64-bit words."""
    packed = np.asarray(packed)
    if packed.ndim != 2 or packed.dtype != np.uint8:
        raise ValueError("Expected a two-dimensional uint8 packed matrix")
    size = math.ceil(packed.shape[1] / 8) * 8
    padded = np.zeros((len(packed), size), dtype=np.uint8)
    padded[:, : packed.shape[1]] = packed
    return padded.view("<u8")


@njit(cache=True)
def _popcount(value):
    value -= (value >> np.uint64(1)) & np.uint64(0x5555555555555555)
    value = (value & np.uint64(0x3333333333333333)) + ((value >> np.uint64(2)) & np.uint64(0x3333333333333333))
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((value * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def add_scores(masks, winners, current, winner_union, words_per_draw):
    """Every row: union removal, union winner loss, minimum draw survivors."""
    scores = np.empty((len(masks), 3), dtype=np.int64)
    for clause in range(len(masks)):
        removed, minimum_remaining, draw_removed = 0, words_per_draw * 64, 0
        for word in range(masks.shape[1]):
            count = _popcount(masks[clause, word] | current[word])
            removed += count
            draw_removed += count
            if (word + 1) % words_per_draw == 0:
                minimum_remaining = min(minimum_remaining, words_per_draw * 64 - draw_removed)
                draw_removed = 0
        scores[clause, 0] = removed
        scores[clause, 1] = _popcount(winners[clause] | winner_union)
        scores[clause, 2] = minimum_remaining
    return scores


@njit(cache=True)
def union_rows(masks, indices):
    result = np.zeros(masks.shape[1], dtype=np.uint64)
    for index in indices:
        result |= masks[index]
    return result


def _node(clauses, masks, winners, words_per_draw):
    clauses = tuple(sorted(clauses))
    combined = union_rows(masks, np.asarray(clauses, dtype=np.int64))
    winning = np.uint64(0)
    for index in clauses:
        winning |= winners[index]
    score = add_scores(combined[None, :], np.array([winning]), np.zeros_like(combined), np.uint64(0), words_per_draw)[0]
    signature = hashlib.sha256(combined.tobytes() + winning.tobytes()).hexdigest()
    return {
        "clauses": clauses,
        "combined": combined,
        "winner_union": winning,
        "removed": int(score[0]),
        "loss": int(score[1]),
        "minimum_survivors": int(score[2]),
        "signature": signature,
    }


def _key(node):
    return (-node["removed"], -node["minimum_survivors"], len(node["clauses"]), node["clauses"])


def _public(node):
    return {
        key: list(value) if key == "clauses" else value
        for key, value in node.items()
        if key not in {"combined", "winner_union"}
    }


def search(masks, winners, *, draws, probe_per_draw, beam_per_loss=2, max_steps=64, minimum_survivors=1, progress=None):
    """Search all clauses using packed masks, one/two alternatives per loss.

    `minimum_survivors` refers solely to this probe. Downstream callers must
    verify full-size candidate budgets and report sample insufficiency.
    Exact training-mask equivalents are represented once per beam, with every
    raw clause still evaluated. Such equivalence is not claimed outside training.
    """
    draws = _positive(draws, "draws")
    probe_per_draw = _positive(probe_per_draw, "probe_per_draw")
    beam_per_loss, max_steps = _positive(beam_per_loss, "beam_per_loss"), _positive(max_steps, "max_steps")
    minimum_survivors = _positive(minimum_survivors, "minimum_survivors")
    masks, winners = np.asarray(masks), np.asarray(winners)
    if draws > 64 or probe_per_draw % 64:
        raise ValueError("At most 64 draws and a multiple-of-64 probe size are required")
    if masks.dtype != np.uint64 or masks.ndim != 2 or masks.shape[1] != draws * probe_per_draw // 64:
        raise ValueError("Candidate mask word layout differs from declared draws and probe")
    if winners.dtype != np.uint64 or winners.shape != (len(masks),):
        raise ValueError("Expected one uint64 winner mask per condition")
    if draws < 64 and np.any(winners >> np.uint64(draws)):
        raise ValueError("Winner masks have bits outside the declared draw window")
    if minimum_survivors > probe_per_draw:
        raise ValueError("Minimum survivors exceeds the probe size")
    words = probe_per_draw // 64
    empty = _node((), masks, winners, words)
    beam, best, expanded, trace = [empty], {0: [empty]}, set(), []
    archive = {(0, 0): [empty]}
    add_evaluations = remove_evaluations = 0
    first_scores = None
    converged = False
    for step in range(max_steps):
        pending = [node for node in beam if node["clauses"] not in expanded]
        if not pending:
            converged = True
            break
        candidates = {node["clauses"]: node for nodes in best.values() for node in nodes}
        for node in pending:
            expanded.add(node["clauses"])
            scores = add_scores(masks, winners, node["combined"], node["winner_union"], words)
            add_evaluations += len(masks)
            if first_scores is None:
                first_scores = scores.copy()
            # Keep several distinct candidate unions per loss from this parent.
            # With OR filters, a zero-marginal add cannot improve this training
            # union, even after further additions. Its single score remains logged.
            valid = (scores[:, 2] >= minimum_survivors) & (scores[:, 0] > node["removed"])
            if node["clauses"]:
                valid[list(node["clauses"])] = False
            for loss in np.unique(scores[valid, 1]):
                indices = np.flatnonzero(valid & (scores[:, 1] == loss))
                order = np.lexsort((indices, -scores[indices, 2], -scores[indices, 0]))
                signatures, kept = set(), 0
                for index in indices[order]:
                    clauses = tuple(sorted((*node["clauses"], int(index))))
                    if clauses in candidates:
                        continue
                    combined = node["combined"] | masks[index]
                    winning = node["winner_union"] | winners[index]
                    signature = hashlib.sha256(combined.tobytes() + winning.tobytes()).hexdigest()
                    child = {
                        "clauses": clauses,
                        "combined": combined,
                        "winner_union": winning,
                        "removed": int(scores[index, 0]),
                        "loss": int(scores[index, 1]),
                        "minimum_survivors": int(scores[index, 2]),
                        "signature": signature,
                    }
                    if child["signature"] in signatures:
                        continue
                    signatures.add(child["signature"])
                    candidates[clauses] = child
                    kept += 1
                    if kept >= beam_per_loss + 1:
                        break
            # Recompute OR for deletions; AND-NOT would incorrectly undo overlaps.
            for removed in node["clauses"]:
                clauses = tuple(index for index in node["clauses"] if index != removed)
                if clauses not in candidates:
                    candidates[clauses] = _node(clauses, masks, winners, words)
                remove_evaluations += 1
        grouped = {}
        for node in candidates.values():
            if node["minimum_survivors"] >= minimum_survivors:
                grouped.setdefault(node["loss"], []).append(node)
        best = {}
        for loss, nodes in grouped.items():
            kept, signatures = [], set()
            for node in sorted(nodes, key=_key):
                if node["signature"] in signatures:
                    continue
                kept.append(node)
                signatures.add(node["signature"])
                if len(kept) == beam_per_loss:
                    break
            best[loss] = kept
        beam = [node for loss in sorted(best) for node in best[loss]]
        # Preserve less complex intermediate policies for the later time window;
        # retaining only the final compressed beam would discard these controls.
        for node in beam:
            size = len(node["clauses"])
            complexity_bucket = (size - 1).bit_length() + 1 if size else 0
            key = (node["loss"], complexity_bucket)
            options = sorted([*archive.get(key, []), node], key=_key)
            kept, signatures = [], set()
            for option in options:
                if option["signature"] in signatures:
                    continue
                signatures.add(option["signature"])
                kept.append(option)
                if len(kept) == beam_per_loss:
                    break
            archive[key] = kept
        entry = {
            "step": step + 1,
            "expanded_nodes": len(pending),
            "beam_nodes": len(beam),
            "condition_add_evaluations": add_evaluations,
            "condition_remove_evaluations": remove_evaluations,
            "best_by_loss": [_public(best[loss][0]) for loss in sorted(best)],
        }
        trace.append(entry)
        if progress:
            progress(entry)
    finalists = {node["clauses"]: _public(node) for group in archive.values() for node in group}
    return {
        "method": "All-condition add/remove beam; diversity by distinct training union masks",
        "global_optimum_proven": False,
        "converged": converged,
        "steps": len(trace),
        "condition_count": len(masks),
        "beam_per_loss": beam_per_loss,
        "finalist_archive": (
            "Two distinct training masks per loss and condition-count bucket 0/1/2/3-4/5-8/9-16/17-32/33-64"
        ),
        "draws": draws,
        "probe_per_draw": probe_per_draw,
        "probe_minimum_survivors": minimum_survivors,
        "all_single_condition_scores": first_scores.tolist() if first_scores is not None else [],
        "finalists": list(finalists.values()),
        "trace": trace,
        "add_evaluations": add_evaluations,
        "remove_evaluations": remove_evaluations,
    }


@njit(cache=True)
def _grade_orders(allowed, orders, hits, budget):
    """P policies x M ranking modes x (tickets, >=3, >=4, sample survivors)."""
    result = np.zeros((len(allowed), len(orders), 4), dtype=np.int64)
    for policy in range(len(allowed)):
        survivors = int(allowed[policy].sum())
        for mode in range(len(orders)):
            result[policy, mode, 3] = survivors
            for candidate in orders[mode]:
                if allowed[policy, candidate]:
                    result[policy, mode, 0] += 1
                    result[policy, mode, 1] += hits[candidate] >= 3
                    result[policy, mode, 2] += hits[candidate] >= 4
                    if result[policy, mode, 0] == budget:
                        break
    return result


def grade_orders(allowed, orders, hits, budget):
    """Validate public inputs before entering the bounded numeric kernel."""
    budget = _positive(budget, "budget")
    allowed, orders, hits = np.asarray(allowed), np.asarray(orders), np.asarray(hits)
    if allowed.dtype != bool or allowed.ndim != 2:
        raise ValueError("Allowed candidates must be a two-dimensional boolean array")
    count = allowed.shape[1]
    if orders.ndim != 2 or orders.shape[1] != count or orders.dtype.kind not in "iu":
        raise ValueError("Orders must be integer permutations of the candidate indices")
    expected = np.arange(count)
    if any(not np.array_equal(np.sort(order), expected) for order in orders):
        raise ValueError("Every order must be a complete candidate permutation")
    if hits.shape != (count,) or hits.dtype.kind not in "iu" or np.any(hits > 6) or np.any(hits < 0):
        raise ValueError("Hit counts must be integers 0..6 for every candidate")
    return _grade_orders(allowed, orders, hits, budget)
