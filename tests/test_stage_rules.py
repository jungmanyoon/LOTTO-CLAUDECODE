"""단계 시험(src/core/stage_rules.py): 기대값이 정확한지, 뒤 회차를 보지 않는지, 심어 둔 규칙만 통과하는지."""

import json

import numpy as np
import pytest

from src.core import stage_rules as rules
from src.core.pattern_ledger import match_neighborhoods


def draws(rounds, seed=0, keep=None):
    """아무렇게나 뽑은 당첨 기록. keep 을 주면 그 조건에 맞는 조합만 나온다."""
    generator, out = np.random.default_rng(seed), []
    while len(out) < rounds:
        seven = generator.permutation(45)[:7] + 1
        six = np.sort(seven[:6])
        if keep is None or keep(six):
            out.append((six, seven[6]))
    return np.array([six for six, _ in out]), np.array([bonus for _, bonus in out])


@pytest.fixture(scope="module")
def tickets():
    return draws(20_000, seed=9)[0]


@pytest.mark.unit
def test_saved_counts_cover_every_combination_and_match_a_sample(tickets):
    counts = rules.load_counts()
    assert all(sum(c.values()) == rules.TOTAL for c in counts.values())
    for name, values in rules.shape_values(tickets).items():
        found = np.bincount(values, minlength=max(map(int, counts[name])) + 1) / len(tickets)
        assert {int(v) for v in np.unique(values)} <= {int(v) for v in counts[name]}, name
        for value, count in counts[name].items():
            assert abs(found[int(value)] - count / rules.TOTAL) < 0.02, (name, value)


@pytest.mark.unit
def test_number_group_shares_match_a_sample(tickets):
    past, bonus = draws(150, seed=1)
    for name, (_, rule) in rules.SETS.items():
        mask = rule(past, bonus, 150)
        assert mask.shape == (46,) and not mask[0], name
        found = np.bincount(mask[tickets].sum(1), minlength=7) / len(tickets)
        assert np.abs(found - rules._SHARE[mask.sum()]).max() < 0.02, name
    assert np.allclose(rules._SHARE.sum(1), 1)


@pytest.mark.unit
def test_near_counts_are_exact_and_forget_old_draws():
    past, _ = draws(40, seed=2)
    everything, recent = rules._Near(None), rules._Near(10)
    for ticket in past:
        everything.add(rules.neighbours(ticket))
        recent.add(rules.neighbours(ticket))
    assert everything.size == {k: match_neighborhoods(past)[0][k] for k in (4, 5, 6)}
    assert recent.size == {k: match_neighborhoods(past[-10:])[0][k] for k in (4, 5, 6)}
    for ticket in past[:3]:
        same = max(len(set(ticket) & set(other)) for other in past[-10:])
        assert recent.value(rules._rank(ticket[None]))[0] == max(same, 3)


@pytest.mark.unit
def test_rules_read_only_earlier_draws():
    past, bonus = draws(150, seed=3)
    changed, other = past.copy(), bonus.copy()
    changed[120:], other[120:] = draws(30, seed=4)
    for name, (_, rule) in rules.SETS.items():
        assert (rule(past, bonus, 120) == rule(changed, other, 120)).all(), name


@pytest.mark.unit
def test_random_draws_pass_nothing_and_a_planted_rule_is_found_and_applied(tickets):
    result = rules.evaluate(*draws(700, seed=5))
    assert result["round"] == 700 and not [r for r in result["rows"] if r["passed"]]
    # 홀수가 4개 이상인 조합은 전체의 약 3분의 1인데 한 번도 1등이 되지 않은 역사
    past, bonus = draws(700, seed=6, keep=lambda six: (six % 2).sum() <= 3)
    passed = [r for r in rules.evaluate(past, bonus)["rows"] if r["passed"]]
    assert ("odd_count", "이상", 4) in {(r["name"], r["side"], r["k"]) for r in passed}
    odd = [r for r in passed if r["name"] == "odd_count" and r["side"] == "이상"]
    assert (rules.blocked(tickets, odd, past, bonus) == ((tickets % 2).sum(1) >= min(r["k"] for r in odd))).all()


@pytest.mark.unit
def test_blocked_covers_history_rules(tickets):
    past, bonus = draws(130, seed=7)
    near = {"name": "match_100", "side": "이상", "k": 4}
    last = {"name": "last1", "side": "이상", "k": 3}
    some = np.concatenate([tickets[:300], past[-3:], past[:3]])
    same = np.array([[len(set(t) & set(p)) for p in past] for t in some])
    assert (rules.blocked(some, [near], past, bonus) == (same[:, -100:].max(1) >= 4)).all()
    assert (rules.blocked(some, [last], past, bonus) == (same[:, -1] >= 3)).all()
    assert not rules.blocked(some, [], past, bonus).any()


class _Db:
    def __init__(self, past, bonus):
        self.rows = [(i + 1, (*map(int, six), int(b))) for i, (six, b) in enumerate(zip(past, bonus))]

    def get_numbers_with_bonus(self):
        return self.rows[::-1]


@pytest.mark.unit
def test_refresh_runs_once_per_round_and_records_changes(tmp_path, monkeypatch):
    path = tmp_path / "stage_rules.json"
    past, bonus = draws(701, seed=6, keep=lambda six: (six % 2).sum() <= 3)
    first = rules.refresh(_Db(past[:700], bonus[:700]), str(path))
    assert first["changes"]["in"] and not first["changes"]["out"]
    assert rules.in_force(699, str(path)) == [] and {"name": "odd_count", "side": "이상", "k": 4} in rules.in_force(
        700, str(path)
    )
    assert rules.in_force(702, str(path)) == rules.in_force(700, str(path))  # 새 회차를 시험하기 전에는 앞 결과를 이어 쓴다.
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(first))
    monkeypatch.setattr(rules, "evaluate", lambda *a, **k: pytest.fail("같은 회차를 다시 시험했다"))
    assert rules.refresh(_Db(past[:700], bonus[:700]), str(path))["round"] == 700
    monkeypatch.undo()
    assert rules.refresh(_Db(past, bonus), str(path))["round"] == 701
    # 같은 회차라도 당첨번호나 보너스가 고쳐지면 다시 시험한다.
    fixed = bonus.copy()
    fixed[-1] = next(n for n in range(1, 46) if n not in {*past[-1], bonus[-1]})
    before = json.loads(path.read_text(encoding="utf-8"))["history"]
    assert rules.refresh(_Db(past, fixed), str(path))["history"] != before
    assert (
        set(rules.load(str(path))["used"]) == {"700", "701"} and rules.in_force(700, str(path)) == first["used"]["700"]
    )
    missing = _Db(past, bonus)
    del missing.rows[10]
    with pytest.raises(ValueError):
        rules.refresh(missing, str(path))
    # 패턴 목록이 바뀐 뒤의 옛 결과와 깨진 파일은 쓰지 않는다.
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["labels"].pop("odd_count")
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert rules.load(str(path)) is None
    path.write_text("{", encoding="utf-8")
    assert rules.load(str(path)) is None


@pytest.mark.unit
def test_only_passed_stages_leave_the_pool_and_it_stays_full(tickets, monkeypatch):
    from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor

    past, bonus = draws(150, seed=8)
    predictor = ExtremenessPoolPredictor(_Db(past, bonus), target_K=500)
    predictor._train_until = 150
    combos = np.unique(tickets, axis=0)[:5000].astype(np.int8)
    scores = np.random.default_rng(0).random(len(combos)).astype(np.float32)
    plain, unseen = predictor._select_seen_pool(scores, combos, past)

    used = {"150": [{"name": "odd_count", "side": "이상", "k": 4}]}
    monkeypatch.setattr(rules, "load", lambda path=None: {"used": used})
    predictor._stages = rules.in_force(150)
    pool, counted = predictor._select_seen_pool(scores, combos, past)
    odd = (combos % 2).sum(1)
    assert counted == unseen  # 단계로 뺀 것은 '한 번도 안 나온 모습'의 수에 섞지 않는다.
    assert len(pool) == len(plain) == 500 and (odd[pool] < 4).all() and (odd[plain] >= 4).any()
    assert set(plain[odd[plain] < 4]) <= set(pool)

    # 만들어 둔 후보는 새 회차가 오거나 통과한 단계가 바뀌면 다시 만든다. 단계를 쓰지 않는 방식은 회차만 본다.
    assert not predictor.outdated(150) and predictor.outdated(151)
    used["150"] = []
    assert predictor.outdated(150)
    predictor._stages = None
    assert not predictor.outdated(150)
