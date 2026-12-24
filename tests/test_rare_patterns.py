"""모습마다 선을 따로 그어 1등에서 안 나온 값을 지우는 방식의 시험. 선이 많이 그어지도록 대부분 세기 10 으로 본다."""
from collections import Counter
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import rare_patterns as rare, stage_rules
from src.core.db_manager import DatabaseManager
from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor
from src.core.extremeness_scorer import ExtremenessScorer, Tickets
from src.core.stage_rules import STATIC, load_counts, shape_values
from src.scripts import enhanced_dashboard_v2 as dash
from test_dashboard_cards import needs_node, run_page_script


def random_tickets(count, seed):
    return np.sort(np.random.default_rng(seed).random((count, 45)).argsort(axis=1)[:, :6] + 1, axis=1)


# 모습의 끝값이 나오는 조합: 모두 이어짐, 끝수가 같음, 곱해 감, 같은 간격, 양 끝
EDGES = np.array([[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45], [1, 2, 4, 8, 16, 32], [5, 15, 25, 35, 40, 45],
                  [1, 9, 17, 25, 33, 41], [1, 2, 3, 43, 44, 45], [7, 14, 21, 28, 35, 42], [12, 13, 21, 31, 34, 43],
                  [1, 3, 9, 27, 30, 45], [22, 23, 24, 25, 26, 45]])


@pytest.fixture(scope="module")
def history():
    """당첨번호 700회와 보너스"""
    seven = np.random.default_rng(1).random((700, 45)).argsort(axis=1)[:, :7] + 1
    return np.sort(seven[:, :6], axis=1), seven[:, 6]


@pytest.fixture(scope="module")
def lines(history):
    return rare.Lines(*history, 10)


def all_values(tickets, lines):
    """조합마다 모습 124가지의 값을 뜻 그대로 잰 표"""
    out = shape_values(tickets)
    for name, bits in zip(stage_rules.SETS, lines.sets.tolist()):
        out[name] = np.array([sum(bits >> n & 1 for n in ticket) for ticket in tickets.tolist()])
    same = (tickets[:, None, :, None] == lines.draws[None, :, None, :]).sum(axis=(2, 3))
    for name, (_, width) in stage_rules.WINDOWS.items():
        out[name] = same[:, -width:].max(axis=1).clip(3)
    return out


# ---------------------------------------------------------------- 생김새를 재는 식
def test_fast_values_match_the_ones_the_stage_tests_use():
    tickets = np.vstack([EDGES, random_tickets(20_000, 2)])
    slow, chunk = shape_values(tickets), Tickets(tickets)
    assert set(rare.VALUES) >= set(STATIC)
    for name in STATIC:
        assert np.array_equal(np.asarray(rare.VALUES[name](chunk)).astype(np.int64), slow[name]), name


def test_wide_patterns_are_the_ones_with_many_values():
    counts = load_counts()
    assert rare.WIDE == {name for name, values in counts.items() if len(values) > 25}
    assert max(int(value) for values in counts.values() for value in values) < rare._SIZE


# ---------------------------------------------------------------- 모습마다의 선
def record(wins, fair, rounds=300):
    return np.arange(len(wins)), np.array(wins), np.array(fair, float), np.array(fair) / rounds, rounds


def test_a_line_removes_the_very_rare_and_lets_the_record_decide_the_rest():
    """가장 흔한 값이 100번, 세기 10: 5번 미만은 늘 지우고, 5~9번은 놓친 1등이 고르게보다 많지 않을 때만 지운다."""
    fair = [2, 6, 60, 110, 90, 20, 12]
    ends = lambda wins, even=fair, limit=10: tuple(int(edge[0]) for edge in rare._edges("odd_count", record(wins, even), [limit]))
    assert ends([1, 7, 50, 100, 60, 8, 3]) == (1, 6)  # 아래: 8번 <= 고르게 8번이라 1까지. 위: 3 + 8 = 11번은 흔하다
    assert ends([2, 7, 50, 100, 60, 8, 3]) == (0, 6)  # 9번 > 고르게 8번. 아주 드문 0 만 지운다
    assert ends([0, 9, 50, 100, 60, 5, 0]) == (0, 5)  # 위: 5번 <= 고르게 32번
    assert ends([4, 20, 50, 100, 60, 20, 4], [1, 9, 60, 110, 90, 20, 1]) == (0, 6)  # 기대보다 많이 나왔어도 아주 드물면 지운다
    assert ends([30, 20, 50, 100, 60, 20, 30]) == (-1, 7)  # 지울 것이 없다
    assert ends([1, 7, 50, 100, 60, 8, 3], limit=5) == (1, 5) and ends([1, 7, 50, 100, 60, 8, 6], limit=20) == (0, 7)
    few = tuple(int(edge[0]) for edge in rare._edges("odd_count", record([0, 7, 9, 30, 9, 8, 0], fair, rounds=99), [10]))
    assert few == (-1, 7)  # 100회를 세지 못했으면 선을 긋지 않는다


def test_every_pattern_has_its_own_line_from_its_own_record(history, lines):
    """모습 124가지의 선을, 규칙을 그대로 옮긴 느린 식과 견준다."""
    draws, bonus = history
    assert len(rare.NAMES) == len(lines.table) == 124 and len({*rare.NAMES}) == 124
    past = stage_rules.History(draws, bonus)
    everyone, drawn = load_counts(), {}
    for name in rare.NAMES:
        if name in STATIC:
            values, wins = sorted(map(int, everyone[name])), Counter(past.shape[name].tolist())
            fair = {value: everyone[name][str(value)] / stage_rules.TOTAL * 700 for value in values}
        else:
            start, j = 1 if name == "match_all" else 100, rare.NAMES.index(name) - 95
            values, wins = list(range(3 if name in stage_rules.WINDOWS else 0, 7)), Counter(past.past[start:, j].tolist())
            fair = {value: past.share[start:700, j, value].sum() for value in values}
        most = sum(wins.values()) / 2 if name in rare.WIDE else max(wins.values())
        ends = [values[0] - 1, values[-1] + 1]
        for side, order in enumerate((values, values[::-1])):
            missed = even = 0
            for value in order[:-1]:
                missed, even = missed + wins[value], even + fair[value]
                if missed < most / 20 or (missed < most / 10 and missed <= even):
                    ends[side] = value
        assert (lines.low[name], lines.high[name]) == tuple(ends), name
        drawn[name] = ends
        for value in values:
            tail = min(sum(wins[v] for v in values if v <= value), sum(wins[v] for v in values if v >= value))
            kept = min(tail / most, 1) if ends[0] < value < ends[1] else 0
            assert lines.table[name][value] == pytest.approx(kept, abs=1e-6), (name, value)
            assert kept == 0 or kept >= 1 / 20
    assert drawn["match_all"][1] == 5 and len({tuple(ends) for ends in drawn.values()}) > 30


def test_new_draws_move_the_lines(history):
    draws, bonus = history
    before = rare.Lines(draws[:-100], bonus[:-100], 10)
    odd = np.array([[1, 3, 5, 7, 9, 11]] * 100) + np.arange(100)[:, None] % 17 * 2  # 홀수 6개가 갑자기 많이 나온다
    after = rare.Lines(np.vstack([draws[:-100], odd]), bonus, 10)
    assert before.high["odd_count"] == 6 and after.high["odd_count"] == 7
    moved = {row["name"]: (row["before"], [cut["text"] for cut in row["cuts"]]) for row in rare.describe(after, before)}
    assert moved["odd_count"][0] == [cut[0] for cut in rare._cuts("odd_count", before)] and "6" not in moved["odd_count"][1]
    assert all(row["before"] is None for row in rare.describe(before, before)) and rare.describe(before)[0]["before"] is None


# ---------------------------------------------------------------- 지우기
@pytest.mark.parametrize("limit", [20, 10, 6])
def test_a_ticket_is_kept_only_when_it_crosses_no_line(history, limit):
    lines = rare.Lines(*history, limit)
    tickets = np.vstack([EDGES, history[0][:20], random_tickets(6000, 3)])
    lowest = np.min([lines.table[name][values] for name, values in all_values(tickets, lines).items()], axis=0)
    share = rare.rarest(tickets, lines)
    assert np.array_equal(share, lowest) and 0 < np.count_nonzero(share) < len(tickets)
    assert not share[len(EDGES):len(EDGES) + 20].any()  # 이미 1등이었던 조합은 늘 빠진다


def test_a_removed_value_between_kept_ones_is_removed_too(lines):
    """먼저 거를 때는 양 끝만 보므로, 가운데가 비어 있는 모습도 마지막에 걸리는지 본다."""
    table = {name: values.copy() for name, values in lines.table.items()}
    holed = SimpleNamespace(table=table, sets=lines.sets, draws=lines.draws)
    holed.table["min_gap"][2] = 0
    tickets = random_tickets(30_000, 4)
    share, value = rare.rarest(tickets, holed), shape_values(tickets, ("min_gap",))["min_gap"]
    assert not share[value == 2].any() and share[value == 1].any() and share[value == 3].any()


def test_reasons_and_the_table_tell_the_same_story(history, lines):
    table = {row["name"]: row for row in rare.describe(lines)}
    assert len(table) == 124
    order = [sum(cut["total"] for cut in row["cuts"]) for row in rare.describe(lines)]
    assert order == sorted(order, reverse=True)
    for name, row in table.items():
        assert abs(sum(value["total"] for value in row["rows"]) - stage_rules.TOTAL) <= len(row["rows"]), name
        assert sum(value["wins"] for value in row["rows"]) == row["rounds"], name
        gone = [value for value in row["rows"] if value["gone"]]
        assert abs(sum(cut["total"] for cut in row["cuts"]) - sum(value["total"] for value in gone)) <= len(gone) + 1, name
        assert sum(cut["wins"] for cut in row["cuts"]) == sum(value["wins"] for value in gone), name
    same = np.array([max(len({*a} & {*b}) for b in history[0][:t].tolist()) for t, a in enumerate(history[0].tolist()) if t])
    assert [(row["value"], row["wins"]) for row in table["match_all"]["rows"]] == [
        ("3 이하", (same <= 3).sum()), ("4", (same == 4).sum()), ("5", (same == 5).sum()), ("6", 0)]
    assert [cut["text"] for cut in table["match_all"]["cuts"]] == ["5 이상"]
    middle = next(row for row in table["sum"]["rows"] if not row["gone"])
    assert middle["value"] == f"{lines.low['sum'] + 1}~{lines.high['sum'] - 1}"
    found = rare.reasons([6, 5, 4, 3, 2, 1], lines)
    assert len(found) == 124 and found[0]["gone"] and not found[-1]["gone"]
    assert {"label": "번호 합계", "value": "21", "wins": 0, "rounds": 700, "gone": True} in found
    assert {"label": "이어진 번호 개수", "value": "6", "wins": 0, "rounds": 700, "gone": True} in found
    won = {row["label"]: row for row in rare.reasons(history[0][0].tolist(), lines)}["과거 1등과 같은 번호"]
    assert won == {"label": "과거 1등과 같은 번호", "value": "6", "wins": 0, "rounds": 699, "gone": True}
    for ticket in random_tickets(40, 9).tolist():
        assert any(row["gone"] for row in rare.reasons(ticket, lines)) == (rare.rarest([ticket], lines)[0] == 0)


def test_only_values_no_winner_ever_had_are_removed_by_default(history):
    lines = rare.Lines(*history)
    drawn = 0
    for name, (values, count, _, share, rounds) in lines.records.items():
        gone = (values <= lines.low[name]) | (values >= lines.high[name])
        assert count[gone].sum() == 0
        if rounds >= rare.LEAST:  # 1등이 나온 가장 끝의 값 바로 바깥까지 지운다.
            assert not gone[count > 0].any() and gone[: np.flatnonzero(count)[0]].all() and gone[np.flatnonzero(count)[-1] + 1:].all()
            drawn += share[gone].sum() > 0
    assert drawn > 40
    # 되돌려 시험: 선을 그은 기록에 든 1등은 그 회차에 재면 하나도 지워지지 않는다.
    past = stage_rules.History(*history)
    for t in range(500, 700, 7):
        values = [*(past.shape[name][t] for name in STATIC), *past.past[t]]
        assert all(lines.low[name] < value < lines.high[name] for name, value in zip(rare.NAMES, values))


# ---------------------------------------------------------------- 세기를 매주 되돌려 시험해 정하기
def rows(**hits):
    out = []
    for limit, ratio in zip(rare.LIMITS, (0.97, 0.96, 0.93, 0.87, 0.76, 0.61, 0.48, 0.2, 0.02)):
        expected = 750 * ratio
        out.append({"limit": limit, "ratio": ratio, "expected": expected, "hits": hits.get(f"at{limit}", round(expected))})
    return out


def test_the_strongest_lines_that_rarely_remove_a_real_winner_are_used():
    assert list(rare.LIMITS) == sorted(rare.LIMITS, reverse=True) and rare.LIMITS[0] == rare.NEVER
    assert rare.choose_limit(rows()) == 500  # 750회에서 30번. 다음 세기는 52번이라 한도 37번을 넘는다.
    # 한도에 간신히 드는 세기는 고르지 않는다. 31번이면 31 + 5.6 <= 37.5, 32번이면 넘는다.
    assert rare.choose_limit(rows(at500=719)) == 500 and rare.choose_limit(rows(at500=718)) == rare.NEVER
    assert rare.choose_limit(rows(at10=740)) == 10  # 많이 지우고도 1등을 거의 안 지우는 때가 오면 그 세기로 간다.
    assert rare.choose_limit(rows(at10000=600, at500=600)) == rare.NEVER


def test_strengths_are_compared_with_only_the_draws_before(history):
    draws, bonus = history
    found = rare.compare_limits(draws, bonus, folds=3, window=50, size=20_000)
    assert [row["limit"] for row in found] == list(rare.LIMITS)
    past, kept, hits = stage_rules.History(draws, bonus), *np.zeros((2, len(rare.LIMITS)))
    tickets = random_tickets(20_000, 5)
    for first in (550, 600, 650):
        for i, limit in enumerate(rare.LIMITS):
            lines = rare.Lines(draws[:first], bonus[:first], limit)
            if limit in (100, 10):
                kept[i] += np.count_nonzero(rare.rarest(tickets, lines)) / len(tickets) / 3
            for t in range(first, first + 50):  # 묶음과 지난 1등은 그 회차의 것, 선은 구간 앞의 것
                values = [*(past.shape[name][t] for name in STATIC), *past.past[t]]
                hits[i] += all(lines.low[name] < value < lines.high[name] for name, value in zip(rare.NAMES, values))
    assert [row["hits"] for row in found] == hits.tolist()
    for i in (rare.LIMITS.index(100), rare.LIMITS.index(10)):
        assert found[i]["ratio"] == pytest.approx(kept[i], abs=0.015)
        assert found[i]["expected"] == pytest.approx(150 * found[i]["ratio"])
    ratios = [row["ratio"] for row in found]
    assert ratios == sorted(ratios, reverse=True)
    with pytest.raises(ValueError, match="350회 이상"):
        rare.compare_limits(draws[:349], bonus[:349], folds=3, window=50)


def test_refresh_runs_once_per_draw_and_keeps_what_was_used(monkeypatch, tmp_path):
    draws = [(r, (*t, next(n for n in range(1, 46) if n not in t))) for r, t in enumerate(random_tickets(8, 5).tolist(), 1)]
    db = SimpleNamespace(get_numbers_with_bonus=lambda: draws[::-1])
    path, asked = str(tmp_path / "rare.json"), []
    monkeypatch.setattr(rare, "compare_limits", lambda past, bonus: asked.append((past.shape, len(bonus))) or rows(at200=740))
    assert rare.limit_at(8, path) == rare.NEVER and rare.load(path) is None
    assert rare.refresh(db, path)["used"] == {"8": 200} and rare.refresh(db, path)["round"] == 8 and asked == [((8, 6), 8)]
    draws.append((9, (1, 2, 3, 4, 5, 6, 7)))
    assert rare.refresh(db, path)["used"] == {"8": 200, "9": 200} and len(asked) == 2
    draws[-1] = (9, (1, 2, 3, 4, 5, 6, 8))  # 같은 회차의 번호를 고쳐 적으면 다시 잰다.
    assert rare.refresh(db, path)["round"] == 9 and rare.refresh(db, path)["round"] == 9 and len(asked) == 3
    with monkeypatch.context() as stricter:  # 지워진 1등의 한도를 바꾸면 새 회차를 기다리지 않고 다시 고른다.
        stricter.setattr(rare, "LOSS", 0.001)
        assert rare.refresh(db, path)["used"] == {"8": 200, "9": rare.NEVER} and len(asked) == 4
    assert rare.refresh(db, path)["used"]["9"] == 200 and len(asked) == 5
    # 지난 회차의 후보도 그때 쓴 세기로 다시 만들 수 있다.
    assert (rare.limit_at(7, path), rare.limit_at(8, path), rare.limit_at(50, path)) == (rare.NEVER, 200, 200)
    draws.append((11, (1, 2, 3, 4, 5, 6, 7)))
    with pytest.raises(ValueError, match="빠진 회차"):
        rare.refresh(db, path)
    for broken in ("", "[]", '{"round": 9}', '{"round": 9, "used": {"9": 0.05}}'):
        (tmp_path / "rare.json").write_text(broken, encoding="utf-8")
        assert rare.load(path) is None and rare.limit_at(9, path) == rare.NEVER


def test_the_page_reads_the_pool_made_with_the_strength_in_use(monkeypatch, tmp_path):
    """같은 회차를 다른 세기로 만든 저장본이 더 새것이어도, 지금 쓰는 세기의 것을 읽는다."""
    (tmp_path / "cache").mkdir()
    for made, (name, keep) in enumerate([("rare_1254_10000", 1), ("rare_1255_10000", 2), ("rare_1255_10", 3), ("hybrid_1256_1500000", 4)]):
        path = tmp_path / "cache" / f"extremeness_pool_{name}_w1_ab.npz"
        found = {"train_until": int(name.split("_")[1]), "total": 10, "keep": keep, "never_seen_removed": 0, "patterns": []}
        with open(path, "wb") as f:
            np.savez(f, diagnostics=np.array(json.dumps(found)))
        os.utime(path, (made, made))
    monkeypatch.delenv("LOTTO_SCORING_METHOD", raising=False)
    monkeypatch.setattr(dash, "_pool_summary", (None, None))
    monkeypatch.setattr(rare, "limit_at", lambda round_number, path=None: rare.NEVER)
    assert dash._read_pool_summary(tmp_path)["kept"] == 2
    monkeypatch.setattr(rare, "limit_at", lambda round_number, path=None: 10)
    assert dash._read_pool_summary(tmp_path)["kept"] == 3
    monkeypatch.setenv("LOTTO_SCORING_METHOD", "hybrid")
    assert dash._read_pool_summary(tmp_path)["kept"] == 4


# ---------------------------------------------------------------- 후보 만들기
@pytest.fixture
def make(monkeypatch, tmp_path, history):
    monkeypatch.delenv("LOTTO_SCORING_METHOD", raising=False)
    monkeypatch.setattr("src.core.popularity.MODEL_PATH", str(tmp_path / "popularity.json"))
    monkeypatch.setattr("src.core.broadcast_watch.PATH", str(tmp_path / "colors.json"))
    monkeypatch.setattr("src.core.popularity.load_model", lambda cutoff=None: None)
    monkeypatch.setattr(rare, "PATH", str(tmp_path / "rare.json"))
    monkeypatch.setattr(stage_rules, "in_force", lambda round_number, path=None: [])
    limits = {"now": 10}
    monkeypatch.setattr(rare, "limit_at", lambda round_number, path=None: limits["now"])
    combos = np.unique(np.vstack([EDGES, history[0][:50], random_tickets(30_000, 6)]), axis=0).astype(np.int8)
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", staticmethod(lambda: combos))
    monkeypatch.setattr(rare.fast, "native", None)  # Rust 는 늘 814만 조합을 모두 보므로, 조합 3만 개로 줄인 시험은 numpy 로 한다.
    rounds = [(r, tuple(map(int, t))) for r, t in enumerate(history[0], 1)]
    full = [(r, (*t, int(extra))) for (r, t), extra in zip(rounds, history[1])]
    db = SimpleNamespace(get_all_numbers=lambda: [(r, ",".join(map(str, t)), None) for r, t in rounds],
                         get_numbers_with_bonus=lambda: full,
                         get_latest_round=lambda: rounds[-1][0], get_last_round=lambda: rounds[-1][0])
    folder = str(tmp_path / "cache")
    return SimpleNamespace(new=lambda: ExtremenessPoolPredictor(db, cache_dir=folder), limits=limits, combos=combos, rounds=rounds,
                           files=[tmp_path / "popularity.json", tmp_path / "colors.json"])


def keys(tickets):
    return {tuple(map(int, ticket)) for ticket in tickets}


def test_the_pool_crosses_no_line_and_has_no_past_winner(make, lines, history, caplog):
    predictor = make.new()
    with caplog.at_level(logging.INFO):
        size = predictor.build_pool()
    kept = make.combos[rare.rarest(make.combos, lines) > 0]
    assert keys(predictor._pool_combos) == keys(kept) and not keys(kept) & keys(history[0])
    assert size == predictor.target_K == len(kept) and predictor._pool_quality.min() >= 1 / 20
    assert "모습 124가지 가운데" in caplog.text and "많이 지운 선" in caplog.text and "700회 추첨으로 바뀐 선" in caplog.text
    tickets = predictor.predict(num_sets=5, seed=1)
    assert keys(t["numbers"] for t in tickets) <= keys(predictor._pool_combos) and "rare" in tickets[0]["source"]
    assert all(0.5 <= t["confidence"] <= 0.95 for t in tickets)


def test_the_saved_pool_is_reused_until_the_limit_changes(make, monkeypatch):
    first = make.new()
    first.build_pool()
    again = make.new()
    with monkeypatch.context() as patch:
        patch.setattr(rare, "common", lambda *_: pytest.fail("저장한 후보를 다시 쓰지 않았습니다"))
        assert again.build_pool() == again.target_K == first.target_K
    assert np.array_equal(first._pool_combos, again._pool_combos) and not again.outdated(700) and again.outdated(701)
    make.limits["now"] = 15
    assert again.outdated(700) and again.build_pool() > first.target_K


def test_an_open_page_notices_when_what_the_pool_was_made_from_changes(make):
    predictor = make.new()
    predictor.build_pool()
    assert not predictor.outdated(700)
    for path in make.files:  # 몰림을 다시 배웠거나 방송을 더 셌다.
        path.write_text("{}", encoding="utf-8")
        assert predictor.outdated(700)
        predictor.build_pool()
        assert not predictor.outdated(700)
    make.rounds[-1] = (700, (1, 2, 3, 4, 5, 45))  # 당첨번호가 고쳐졌다.
    assert predictor.outdated(700)


def test_a_pool_is_never_made_from_an_incomplete_history(make):
    with pytest.raises(ValueError, match="702회까지의 당첨 기록 가운데 2회가 없어"):
        make.new().build_pool(train_until=702)
    del make.rounds[9]
    with pytest.raises(ValueError, match="1회가 없어"):
        make.new().build_pool()


def test_passed_stages_are_removed_as_well(make, monkeypatch):
    plain = make.new()
    plain.build_pool()
    monkeypatch.setattr(stage_rules, "in_force", lambda round_number, path=None: [{"name": "odd_count", "side": "이상", "k": 4}])
    staged = make.new()
    staged.build_pool()
    odd = (plain._pool_combos % 2).sum(axis=1)
    assert keys(staged._pool_combos) == keys(plain._pool_combos[odd < 4]) and (odd >= 4).any()


def test_a_color_flaw_seen_on_the_broadcast_narrows_the_pool(make, monkeypatch, caplog):
    plain = make.new()
    plain.build_pool()
    weights = np.repeat([0.0, 0, 0.35, 0, 0], [10, 10, 10, 10, 5])
    filmed = {"on": True, "value": 21.0, "limit": 18.0, "rounds": 6, "weights": weights, "flaw": (2, 1.4, 1.0)}
    asked = []
    monkeypatch.setattr("src.core.broadcast_watch.measure", lambda until=None: asked.append(until) or filmed)
    monkeypatch.setattr("src.core.ball_bias.KEEP", 1000)
    narrowed = make.new()
    with caplog.at_level(logging.INFO):
        assert narrowed.build_pool() == 1000 and asked == [700]
    red = lambda pool: ((pool >= 21) & (pool <= 30)).sum(axis=1).mean()
    assert keys(narrowed._pool_combos) < keys(plain._pool_combos) and red(narrowed._pool_combos) > red(plain._pool_combos) + 0.7
    assert "빨간 공이 구멍 앞에 평소의 1.4배" in caplog.text and "21번 1.42배" in caplog.text


def test_summary_for_the_page_counts_every_combination(make):
    predictor = make.new()
    predictor.build_pool()
    cache = next(Path(predictor.cache_dir).glob("extremeness_pool_rare_700_10_w*.npz"))
    with np.load(cache) as data:
        found = json.loads(str(data["diagnostics"]))
    assert (found["method"], found["limit"], found["keep"], found["train_until"]) == ("rare", 10, predictor.target_K, 700)
    for pattern in found["patterns"]:
        assert sum(row["total"] for row in pattern["rows"]) == 8_145_060
        assert sum(row["wins"] for row in pattern["rows"]) == 700
        assert sum(row["kept"] for row in pattern["rows"]) == predictor.target_K
    assert len(found["lines"]) == 124 and found["lines"][0]["cuts"][0]["total"] > 0 and found["never_seen_removed"] > 0


def test_bundles_use_the_half_farthest_from_rare_patterns(make, monkeypatch):
    predictor = make.new()
    predictor.build_pool()
    monkeypatch.setattr("src.core.popularity.load_model", lambda cutoff=None: {"any": 1})
    monkeypatch.setattr("src.core.popularity.crowding", lambda tickets, model: np.asarray(tickets).sum(axis=1).astype(float))
    middle = np.sort(predictor._pool_quality)[len(predictor._pool_quality) // 2]
    quality = dict(zip(map(tuple, predictor._pool_combos.tolist()), predictor._pool_quality))
    tickets = predictor.bundle(5, seed=1)
    assert len(tickets) == 5 and all(quality[tuple(t["numbers"])] >= middle for t in tickets)


# ---------------------------------------------------------------- 화면
@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("LOTTO_POOL_MODE", raising=False)
    monkeypatch.delenv("LOTTO_SCORING_METHOD", raising=False)
    monkeypatch.setitem(dash.app.config, "TESTING", True)
    monkeypatch.setitem(dash.app.config, "RATELIMIT_ENABLED", False)
    return dash.app.test_client()


def test_why_api_tells_the_rare_patterns_of_a_ticket(client):
    gone = client.get("/api/why?numbers=1,2,3,4,5,6").get_json()
    assert gone["kept"] is False and gone["reasons"][0]["gone"] and "안 나온 모습" in gone["note"] and len(gone["reasons"]) == 124
    won = client.get("/api/why?numbers=10 23 29 33 37 40").get_json()  # 1회 1등
    assert won["kept"] is False and won["note"].startswith("1회 1등")
    drawn = np.array([t for _, t in sorted(DatabaseManager().get_numbers_with_bonus())])
    tickets = random_tickets(3000, 7)
    fine = tickets[np.flatnonzero(rare.rarest(tickets, rare.Lines(drawn[:, :6], drawn[:, 6])))[0]].tolist()
    # 번호를 어떤 글자로 나눠 적어도, 두 자리씩 붙여 적어도 읽는다.
    for text in (" ".join(map(str, fine)), "-".join(map(str, fine)), "번 ".join(map(str, fine)) + "번", "".join(f"{n:02}" for n in fine)):
        kept = client.get("/api/why", query_string={"numbers": text}).get_json()
        assert kept["kept"] is True and not kept["reasons"][0]["gone"] and kept["numbers"] == fine
    assert "모두 역대 1등에서 나온 적이 있습니다" in kept["note"]
    for bad in ("", "1,2,3", "1,2,3,4,5,5", "0,1,2,3,4,5", "1,2,3,4,5,46", "가,나,다", "1,2,3,4,5," + "9" * 5000, "123456", "1,2,3,4,5,6,7"):
        assert client.get("/api/why", query_string={"numbers": bad}).status_code == 400


def test_why_api_uses_the_same_draws_as_the_pool_when_a_bonus_is_missing(client, monkeypatch):
    db = DatabaseManager()
    drawn, extra = db.get_all_numbers(), sorted(db.get_numbers_with_bonus())
    late = SimpleNamespace(get_all_numbers=lambda: drawn, get_numbers_with_bonus=lambda: extra[:-1])
    monkeypatch.setattr("src.core.db_manager.DatabaseManager", lambda: late)
    seen = client.get("/api/why?numbers=3,11,19,24,33,42").get_json()
    assert seen["round"] == extra[-1][0] and seen["reasons"][0]["rounds"] >= extra[-1][0] - 100


def test_page_numbers_follow_the_pool_and_the_weekly_file(client, monkeypatch):
    tested = {"round": 1300, "rounds": 750, "window": 50, "rows": rows(), "used": {"1300": 10}}
    line = {"name": "sum", "cuts": [{"text": "82 이하"}]}
    pool = {"round": 1301, "kept": 1_600_000, "limit": 10, "uneven": [], "lines": [line, {"name": "odd_count", "cuts": []}]}
    monkeypatch.setattr(rare, "load", lambda path=None: tested)
    monkeypatch.setattr(dash, "_read_pool_summary", lambda root: pool)
    seen = client.get("/api/extremeness-pool").get_json()
    assert (seen["target_K"], seen["round"], seen["limit"], seen["observed_hits"]) == (1_600_000, 1301, 10, 150)
    assert (seen["tested_rounds"], seen["loss"]) == (750, rare.LOSS)
    amounts = client.get("/api/stage-rules").get_json()["amounts"]
    assert [row["limit"] for row in amounts if row["current"]] == [10] and len(amounts) == len(rare.LIMITS)
    # 표는 열 때 따로 받는다. 첫 화면에는 선이 있는 모습의 수만 보낸다.
    assert client.get("/api/historical-filter-policy").get_json()["removed"]["lines"] == 1 and pool["lines"][0] is line
    assert client.get("/api/pattern-lines").get_json() == {"round": 1301, "limit": 10, "never": False, "lines": pool["lines"]}
    pool["limit"] = rare.NEVER
    assert client.get("/api/pattern-lines").get_json()["never"] and client.get("/api/historical-filter-policy").get_json()["removed"]["never"]
    pool["limit"] = 10
    pool["uneven"] = [[45, 1.28]]
    assert "observed_hits" not in client.get("/api/extremeness-pool").get_json()  # 좁힌 후보의 성적이 아니다
    monkeypatch.setattr(dash, "_read_pool_summary", lambda root: None)
    assert client.get("/api/pattern-lines").status_code == 503
    assert client.get("/api/extremeness-pool").get_json()["target_K"] == round(0.2 * 8_145_060)
    monkeypatch.setattr(rare, "load", lambda path=None: None)
    assert client.get("/api/extremeness-pool").get_json()["error"] is True
    assert client.get("/api/optimizer-status").get_json()["running"] is False  # 맞출 가중치가 없는 방식이다
    assert client.get("/api/optimizer-history").get_json() == []


@needs_node
def test_page_shows_each_line_and_answers_why():
    out = run_page_script("function renderRemovedPatterns(pool, body, subtitle)", "// 단계 = 값이 k 이상", """
const pick = {value: 'match_all', addEventListener: (_, go) => { pick.change = go; }};
const made = {whyNumbers: {value: '1 2 3 4 5 6'}, whyResult: {}, linePattern: pick, lineRows: {}}, linesBody = {dataset: {}};
const document = {getElementById: id => made[id], querySelector: () => linesBody};
const window = {matchMedia: () => ({matches: false})}; const escapeHtml = String, ballHtml = String; let __stageTests = 1;
const answers = [{ok: true, data: {numbers: [1, 2, 3, 4, 5, 6], kept: false, note: '있습니다.', reasons: [
    {label: '번호 합계', value: '21', wins: 0, rounds: 1255, gone: true},
    {label: '홀수 개수', value: '3 이하', wins: 804, rounds: 1255, gone: false}]}},
  {ok: false, error: '번호 6개를 넣어 주세요.'}, {ok: false, error: '준비하는 중'}, {ok: true, data: {round: 1255, limit: 10, lines: [
    {name: 'sum', label: '번호 합계', rounds: 1255, before: ['81 이하'], cuts: [{text: '82 이하', wins: 39, fair: 39.41, total: 255788}],
     rows: [{value: '82 이하', wins: 39, total: 255788, gone: true}, {value: '83~255', wins: 1216, total: 7889272, gone: false}]},
    {name: 'match_all', label: '과거 1등과 같은 번호', rounds: 1254, before: null, cuts: [{text: '6', wins: 0, fair: 0.1, total: 1255}],
     rows: [{value: '3 이하', wins: 619, total: 1394604, gone: false}, {value: '6', wins: 0, total: 1255, gone: true}]}]}}];
const asked = []; const fetchJson = async url => (asked.push(url), answers.shift());
""", """
const pool = {round: 1255, total: 100, kept: 20, limit: 10, uneven: [], never_seen_removed: 3, patterns: [], lines: 105};
const body = {}, old = {}, plain = {}; renderRemovedPatterns(pool, body, {});
renderRemovedPatterns({...pool, lines: null}, old, {}); renderRemovedPatterns({...pool, never: true}, plain, {});
(async () => {
  await checkWhy({preventDefault() {}}); const first = made.whyResult.innerHTML; await checkWhy({preventDefault() {}});
  const second = made.whyResult.innerHTML; await showPatternLines(); const wait = linesBody.innerHTML; await showPatternLines();
  const table = linesBody.innerHTML, match = made.lineRows.innerHTML; pick.value = 'sum'; pick.change(); await showPatternLines();
  const sum = made.lineRows.innerHTML; answers.push({ok: true, data: {round: 1255, limit: 10000, never: true, lines: []}});
  pick.value = 'none'; linesBody.dataset = {}; await showPatternLines().catch(() => {});  // 고를 모습이 없어 표는 그리지 않는다.
  process.stdout.write(JSON.stringify({page: body.innerHTML, old: old.innerHTML, plain: plain.innerHTML, first, second, wait, table, match,
    sum, never: linesBody.innerHTML, asked}));
})();
""")
    assert "105가지에 저마다 다른 선" in out["page"] and "patternLines" in out["page"] and "whyNumbers" in out["page"]
    assert "모습 124가지 가운데 1등에서 거의 안 나온 값이 있는" in out["page"] and "1등에서 한 번도 안 나온 값이 있는" in out["plain"]
    assert "한 번이라도 나온 값은 모두 남기고" in out["never"] and "분의 1" not in out["never"]
    assert "여러 특징을 합친 점수" in out["old"] and "whyNumbers" not in out["old"] and "patternLines" not in out["old"]
    assert "빠졌습니다" in out["first"] and "드문 모습 1가지" in out["first"] and "1,255번 가운데 0번" in out["first"]
    assert "홀수 개수" not in out["first"] and "번호 6개를 넣어 주세요" in out["second"]
    assert "준비하는 중" in out["wait"]  # 실패하면 다시 열 때 또 받는다
    assert "20분의 1" in out["table"] and "바뀐 선 1가지" in out["table"] and "번호 합계 81 이하 → 82 이하" in out["table"]
    assert "모든 선 (2개)" in out["table"] and "39 / 39.4" in out["table"] and "255,788" in out["table"]
    assert out["table"].index("과거 1등과 같은 번호</option>") < out["table"].index("번호 합계</option>")
    assert "619회" in out["match"] and "49.4%" in out["match"] and "<b>지움</b>" in out["match"] and "1등 1,254번" in out["match"]
    assert "83~255" in out["sum"] and "96.9%" in out["sum"]
    assert out["asked"] == ["/api/why?numbers=1%202%203%204%205%206"] * 2 + ["/api/pattern-lines"] * 3
