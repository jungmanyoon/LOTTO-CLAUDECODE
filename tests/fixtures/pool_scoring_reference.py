"""빠르게 고치기 전(커밋 f7fe5f9d)의 채점과 패턴 식. 새 식의 결과가 끝자리까지 같은지 견주는 기준이다."""
from itertools import combinations

import numpy as np

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
PAIRS = list(combinations(range(6), 2))


def continuous_features(combos):
    """(M,6) 오름차순 int16 -> (M,9) float32."""
    c = combos.astype(np.float32)
    pairs = np.array(PAIRS)
    differences = np.sort(np.abs(combos[:, pairs[:, 1]] - combos[:, pairs[:, 0]]), axis=1)
    last = np.sort(combos % 10, axis=1)
    return np.column_stack([
        c.sum(axis=1), c.std(axis=1), np.diff(c, axis=1).max(axis=1), c[:, -1] - c[:, 0],
        (combos % 2 == 1).sum(axis=1), (combos <= 22).sum(axis=1),
        1 + (differences[:, 1:] != differences[:, :-1]).sum(axis=1) - 5,
        np.isin(combos, PRIMES).sum(axis=1), 1 + (last[:, 1:] != last[:, :-1]).sum(axis=1),
    ]).astype(np.float32)


def discrete_values(combos):
    follows = (np.diff(combos, axis=1) == 1).astype(np.int16)
    best = current = np.zeros(len(combos), dtype=np.int16)
    for j in range(5):
        current = (current + 1) * follows[:, j]
        best = np.maximum(best, current)
    sections = np.minimum((combos - 1) // 10, 4)
    return {
        "max_consecutive": best + 1,
        "odd_count": (combos % 2 == 1).sum(axis=1),
        "max_same_last_digit": np.max([(combos % 10 == d).sum(axis=1) for d in range(10)], axis=0),
        "max_section_occupancy": np.max([(sections == s).sum(axis=1) for s in range(5)], axis=0),
    }


def score_components(scorer, combos):
    """scorer 의 mu, cov_inv, 벌점표와 가중치로 옛 순서 그대로 계산한 (거리^2, {차원: 벌점}, 점수)."""
    d = continuous_features(combos) - scorer.mu
    distance = np.einsum("ij,jk,ik->i", d, scorer.cov_inv, d).astype(np.float32)
    penalties, total = {}, np.zeros(len(combos), dtype=np.float32)
    for dim, values in discrete_values(combos).items():
        table = scorer._penalty_tables[dim]
        found = np.array([table.get(int(v), max(table.values())) for v in values], dtype=np.float32)
        penalties[dim] = scorer.penalty_weights[dim] * found
        total = total + penalties[dim]
    return distance, penalties, distance + total


def static_values(tickets):
    """(N,6) 오름차순 int16 -> 이력이 필요 없는 패턴 37가지."""
    gaps = np.diff(tickets, axis=1)
    differences = np.sort(np.column_stack([tickets[:, j] - tickets[:, i] for i, j in PAIRS]), axis=1)
    last = tickets % 10
    sections = (tickets - 1) // 10
    discrete = discrete_values(tickets)
    lengths = np.full((len(tickets), 6, 6), 2, dtype=np.int8)
    longest = np.full(len(tickets), 2, dtype=np.int16)
    for right in range(2, 6):
        for middle in range(1, right):
            for left in range(middle):
                extends = tickets[:, left] + tickets[:, right] == 2 * tickets[:, middle]
                candidate = np.where(extends, lengths[:, left, middle] + 1, 2)
                lengths[:, middle, right] = np.maximum(lengths[:, middle, right], candidate)
            longest = np.maximum(longest, lengths[:, middle, right])
    return {
        "sum": tickets.sum(axis=1),
        "odd_count": (tickets % 2).sum(axis=1),
        "max_gap": gaps.max(axis=1),
        "range": tickets[:, -1] - tickets[:, 0],
        "std_x10": np.rint(10 * tickets.std(axis=1)).astype(np.int16),
        "ac_value": (np.diff(differences, axis=1) != 0).sum(axis=1) - 4,
        "prime_count": np.isin(tickets, PRIMES).sum(axis=1),
        "distinct_last_digits": 1 + (np.diff(np.sort(last, axis=1), axis=1) != 0).sum(axis=1),
        "max_consecutive": discrete["max_consecutive"],
        "max_same_last_digit": discrete["max_same_last_digit"],
        "max_section_occupancy": discrete["max_section_occupancy"],
        "digit_sum": (tickets // 10 + last).sum(axis=1),
        "low_count": (tickets <= 22).sum(axis=1),
        "max_multiple_count": np.max([(tickets % d == 0).sum(axis=1) for d in range(3, 8)], axis=0),
        "max_arithmetic_length": longest,
        "geometric_triples": sum((tickets[:, a] * tickets[:, c] == tickets[:, b] ** 2).astype(np.int16)
                                 for a, b, c in combinations(range(6), 3)),
        "min_gap": gaps.min(axis=1),
        "gap_square_sum": (gaps.astype(np.int32) ** 2).sum(axis=1),
        "adjacent_pairs": (gaps == 1).sum(axis=1),
        "mirror_pairs": np.sum([tickets[:, a] + tickets[:, b] == 46 for a, b in PAIRS], axis=0),
        "square_count": np.isin(tickets, [1, 4, 9, 16, 25, 36]).sum(axis=1),
        "section15_max": np.max([((tickets - 1) // 15 == i).sum(axis=1) for i in range(3)], axis=0),
        "section10_distinct": 1 + (np.diff(sections, axis=1) != 0).sum(axis=1),
        "end_digit_sum": last.sum(axis=1),
        "middle_sum": tickets[:, 2] + tickets[:, 3],
        "edge_sum": tickets[:, 0] + tickets[:, -1],
        **{f"multiple_{d}": (tickets % d == 0).sum(axis=1) for d in (3, 4, 5, 7)},
        **{f"residue{m}_max": np.max([(tickets % m == i).sum(axis=1) for i in range(m)], axis=0) for m in (3, 4)},
        **{f"section_{s + 1}": (sections == s).sum(axis=1) for s in range(5)},
    }


def never_seen(tickets, history, categorical):
    place = 46 ** np.arange(6, dtype=np.int64)
    blocked = np.isin(tickets.astype(np.int64) @ place, history.astype(np.int64) @ place)
    values = static_values(tickets)
    for name, past in static_values(history).items():
        blocked |= ~np.isin(values[name], past) if name in categorical else (
            (values[name] < past.min()) | (values[name] > past.max()))
    return blocked


def pool_diagnostics(components, scores, combos, pool_index):
    """화면과 로그에 쓰는 기여도, 직관 지표, 가장 극단적인 5개, 후보 평균. 반올림하기 전 값이다."""
    keep = np.zeros(len(scores), dtype=bool)
    keep[pool_index] = True
    gone = ~keep
    delta = {key: max(0.0, float(components[key][gone].mean() - components[key][keep].mean())) for key in (
        "mahalanobis2", "pen_max_same_last_digit", "pen_max_section_occupancy", "pen_max_consecutive", "pen_odd_count")}
    features = {name: values[gone] for name, values in components["features"].items()}
    left = np.flatnonzero(gone)
    top = np.argpartition(scores[left], len(left) - 5)[len(left) - 5:]
    pool = combos[pool_index].astype(np.int32)
    return {
        "contrib": [value / sum(delta.values()) * 100.0 for value in delta.values()],
        "intuitive": [float((features["max_section_occupancy"] >= 4).mean() * 100.0),
                      float((features["max_same_last_digit"] >= 3).mean() * 100.0),
                      float(np.isin(features["odd_count"], [0, 1, 5, 6]).mean() * 100.0),
                      float((features["max_consecutive"] >= 4).mean() * 100.0)],
        "extremes": left[top[np.argsort(scores[left][top])[::-1]]],
        "pool_sum_mean": float(pool.sum(axis=1).mean()),
        "pool_odd_mean": float((pool % 2 == 1).sum(axis=1).mean()),
    }


def pattern_counts(combos, features, pool_index, winners):
    """화면 표의 [역대 1등 횟수, 전체 조합 수, 후보에 남긴 수]."""
    past = discrete_values(winners)
    edges = np.array([81, 111, 141, 171, 201])
    measured = [(np.asarray(features[name]), past[name], 7) for name in (
        "odd_count", "max_consecutive", "max_same_last_digit", "max_section_occupancy")]
    measured.append((np.digitize(combos.sum(axis=1), edges), np.digitize(winners.sum(axis=1), edges), 6))
    table = []
    for values, wins, size in measured:
        total, kept, won = (np.bincount(v.astype(np.int64), minlength=size) for v in (values, values[pool_index], wins))
        table.append([[int(won[i]), int(total[i]), int(kept[i])] for i in np.flatnonzero(total)])
    return table
