"""추천 번호 고르기, 걸러낸 내역, 전송량에 대한 시험."""
import gzip
import json
import os
import shutil
import sqlite3
import subprocess

import numpy as np
import pytest

from src.core.diversity_selector import SHARED_PRIZE_DRAWS
from src.core.prize_probability import portfolio_probability
from src.scripts import enhanced_dashboard_v2 as dash

PAGE = dash.HTML_TEMPLATE_V2
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js 필요")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(dash.app.config, "TESTING", True)
    return dash.app.test_client()


def run_page_script(start, end, before, after):
    i = PAGE.index(start)
    script = before + PAGE[i:PAGE.index(end, i)] + after
    done = subprocess.run([shutil.which("node"), "-e", script], text=True, encoding="utf-8",
                          capture_output=True, check=True, timeout=20)
    return json.loads(done.stdout)


@needs_node
def test_visitors_can_page_through_and_filter_every_issued_ticket():
    out = run_page_script("function displayWeekPredictions(data)", "// 성과/공식통계 비교", """
const made = {}; const document = {getElementById: id => made[id] = made[id] || {}};
const escapeHtml = String, ballHtml = String, prettySource = String;
const filterChip = () => '<span class="chip chip-ok">통과</span>', renderInsights = () => {};
""", """
const all = Array.from({length: 30}, (_, i) => ({numbers: [1 + i % 5, 10, 20, 30, 40, 45], confidence: 0.95,
  source: 'ExtremePool-Diversity(K=1500K, cover=30/45)', datetime: '2026-12-22 17:27:05'}));
displayWeekPredictions({all_predictions: all});
const cards = id => (made[id].innerHTML.match(/class="pred-card"/g) || []).length;
const seen = {first: cards('predictionsContent'), page: made.predictionsContent.innerHTML, log: 'logBody' in made};
showMoreCards(); seen.second = cards('cardGrid'); showMoreCards(); seen.third = cards('cardGrid'); seen.more = made.cardMore.innerHTML;
const button = {setAttribute: (k, v) => button[k] = v};
toggleNumber(button, 2); seen.two = cards('cardGrid'); seen.count = made.pickCount.textContent; seen.pressed = button['aria-pressed'];
toggleNumber(button, 7); seen.none = made.cardGrid.innerHTML;
toggleNumber(button, 7); toggleNumber(button, 2); shuffleCards(); seen.shuffled = cards('cardGrid');
seen.kept = cardView.order.length;
process.stdout.write(JSON.stringify(seen));
""")
    assert (out["first"], out["second"], out["third"], out["more"]) == (12, 24, 30, "")
    assert (out["two"], out["count"], out["pressed"]) == (6, "2 포함 6장", "true")
    assert "조합이 없습니다" in out["none"]
    assert (out["shuffled"], out["kept"]) == (12, 30)
    assert "전형성 100" in out["page"] and 'data-numbers="1, 10, 20, 30, 40, 45"' in out["page"]
    assert "통과" not in out["page"] and "ExtremePool" not in out["page"]
    assert out["log"] is False  # 접혀 있는 기록 표는 펼치기 전까지 그리지 않는다.


LIST_PAGE = """
const made = {}; const document = {getElementById: id => made[id] = made[id] || {isConnected: true, focus: () => { made.focused = id; }}};
const escapeHtml = String, ballHtml = String, prettySource = String, setTimeout = run => run();
const filterChip = () => 'chip-ok', renderInsights = () => {};
const currentRound = '1256', asked = [], waiting = [];
const fetchJson = url => { asked.push(url); return new Promise(done => waiting.push(r => done(r.ok ? {ok: true, data: {round: 1256, ...r.data}} : r))); };
"""


@needs_node
def test_a_bundle_is_asked_from_the_server_and_explained():
    out = run_page_script("function displayWeekPredictions(data)", "// 성과/공식통계 비교", LIST_PAGE, """
(async () => {
  const issued = Array.from({length: 30}, () => ({numbers: [7, 10, 20, 30, 40, 45], crowding: 1.1, confidence: 0.9, source: 'ExtremePool'}));
  const tickets = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18], [19, 20, 21, 22, 23, 24], [25, 26, 27, 28, 29, 30]]
    .map(numbers => ({numbers, crowding: 0.84, confidence: 0.8}));
  displayWeekPredictions({all_predictions: issued});
  const cards = () => (made.cardGrid.innerHTML.match(/class="pred-card"/g) || []).length;
  const page = made.predictionsContent.innerHTML;
  const seen = {offered: page.includes('묶음 고르기'), label: page.includes('몰림 110% · 전형성 89')};
  toggleNumber({setAttribute: () => {}}, 7);
  const first = pickBundle(5); seen.busy = made.bundleNote.innerHTML; waiting[0]({ok: true, data: {tickets}}); await first;
  seen.url = asked[0]; seen.cards = cards(); seen.sub = made.predictionsSummary.textContent; seen.count = made.pickCount.textContent;
  seen.note = made.bundleNote.innerHTML; seen.chance = made.bundleChance.innerHTML; seen.plain = made.cardGrid.innerHTML.includes('AI');
  closeBundle(); seen.closed = [cards(), made.bundleNote.innerHTML, made.predictionsSummary.textContent, made.focused];
  const same = pickBundle(5); waiting[1]({ok: true, data: {tickets: tickets.map(t => ({...t, numbers: [1, 2, 3, 4, 5, 6]}))}}); await same;
  seen.same = made.bundleChance.innerHTML; closeBundle();
  const late = pickBundle(10); shuffleCards(); waiting[2]({ok: true, data: {tickets}}); await late;
  seen.late = [cardView.bundle, made.bundleNote.innerHTML, made.predictionsSummary.textContent];
  const old = pickBundle(5), newer = pickBundle(20); waiting[4]({ok: false, error: '번호를 하나 빼 보세요.'}); await newer;
  waiting[3]({ok: true, data: {tickets}}); await old; seen.failed = [cardView.bundle, made.bundleNote.innerHTML];
  const other = pickBundle(5); displayWeekPredictions({all_predictions: issued}); waiting[5]({ok: true, data: {tickets}}); await other;
  seen.moved = cardView.bundle;
  const good = pickBundle(5); waiting[6]({ok: true, data: {tickets}}); await good;
  const next = pickBundle(5); waiting[7]({ok: true, data: {tickets, round: 1257}}); await next;
  seen.next = [cardView.bundle, made.bundleNote.innerHTML, cards()];
  const uneven = pickBundle(5); waiting[8]({ok: true, data: {uneven: true, tickets: tickets.map(t => ({...t, numbers: [1, 2, 3, 4, 5, 6]}))}}); await uneven;
  seen.uneven = made.bundleChance.innerHTML; closeBundle();
  const gone = pickBundle(5); made.bundleNote.isConnected = false; made.bundleNote.innerHTML = '사라진 칸';
  waiting[9]({ok: true, data: {tickets}}); await gone; seen.gone = [cardView.bundle, made.bundleNote.innerHTML];
  made.bundleNote.isConnected = true; closeBundle();
  const again = pickBundle(5); waiting[10]({ok: true, data: {tickets}}); await again; seen.offer = made.bundleNote.innerHTML;
  const extra = tickets.map(t => ({...t, numbers: t.numbers.map(n => n + 15)})), more = pickBundle(5, true);
  waiting[11]({ok: true, data: {tickets: extra}}); await more;
  seen.more = [asked[11], cardView.bundle.map(p => p.numbers), cards(), made.pickCount.textContent, made.bundleChance.innerHTML, made.bundleNote.innerHTML, made.focused];
  const stuck = pickBundle(5, true); waiting[12]({ok: false, error: '번호를 하나 빼 보세요.'}); await stuck;
  seen.stuck = [cardView.bundle.length, made.bundleNote.innerHTML, made.bundleChance.innerHTML];
  cardView.bundle = Array.from({length: 9}, () => tickets).flat(); const last = pickBundle(5, true); waiting[13]({ok: true, data: {tickets}}); await last;
  seen.full = [cardView.bundle.length, made.bundleNote.innerHTML]; closeBundle();
  displayWeekPredictions({all_predictions: issued, winning_numbers: {numbers: [1, 2, 3, 4, 5, 6], bonus: 7}});
  seen.drawn = made.predictionsContent.innerHTML.includes('>묶음 고르기<');
  process.stdout.write(JSON.stringify(seen));
})();""")
    assert out["offered"] and out["label"] and not out["drawn"]
    assert "고르는 중" in out["busy"] and out["url"] == "/api/bundle?count=5&include=7"
    assert (out["cards"], out["sub"], out["count"], out["plain"]) == (5, "고른 묶음", "5장", False)
    assert "평균의 84%로 추정" in out["note"] and "복사해 두세요" in out["note"] and out["note"].count("\n") == 4
    assert "11.9%" in out["chance"] and "11.4%" in out["chance"] and "평균 당첨 장수는 같습니다" in out["chance"]
    assert "2.4%" in out["same"] and "겹치기 때문에 낮아집니다" in out["same"] and "늘어납니다" not in out["same"]
    assert "많이 나오는 번호 위주로" in out["uneven"] and "누른 번호" not in out["uneven"]
    assert out["closed"] == [12, "", "서로 덜 겹치는 순", "bundleToggle"]
    assert out["late"] == [None, "", "섞은 순서"]  # 기다리는 사이 다른 단추를 누르면 늦게 온 묶음은 버린다.
    # 화면을 켜 둔 사이 서버가 다음 회차로 넘어가면 그 번호를 보이지 않고, 앞 묶음도 거둔다.
    assert out["next"][0] is None and "새 회차가 시작됐습니다" in out["next"][1] and out["next"][2] == 12
    assert out["failed"][0] is None and "번호를 하나 빼" in out["failed"][1] and out["moved"] is None
    assert out["gone"] == [None, "사라진 칸"]  # 회차를 바꾸거나 새 예측을 만드느라 칸이 사라졌으면 아무것도 하지 않는다.
    # 이어 고르면 앞에 고른 표를 서버에 알리고, 그 뒤에 붙여 합친 확률을 적는다.
    url, bundle, shown, label, chance, note, focused = out["more"]
    assert "5장 더 고르기" in out["offer"] and "더한" not in out["offer"]
    assert url == "/api/bundle?count=5&include=&have=" + ",".join("-".join(map(str, t)) for t in bundle[:5])
    assert len(bundle) == shown == 10 and label == "10장" and focused == "bundleMore"
    assert f"{portfolio_probability(bundle)['probability'] * 100:.1f}%" in chance and "아무렇게나 고른 10장은 21.4%" in chance
    assert "10장 모두 복사" in note and "더한 5장만 복사" in note
    # 이어 고르지 못해도 앞에 고른 표는 남는다. 50장이 차면 더 고르는 단추가 없다.
    assert out["stuck"][0] == 10 and "번호를 하나 빼" in out["stuck"][1] and "10장 모두 복사" in out["stuck"][1] and "10장은" in out["stuck"][2]
    assert out["full"][0] == 50 and "5장 더 고르기" not in out["full"][1]


@needs_node
def test_the_first_cards_share_few_numbers_and_shuffling_keeps_that():
    """목록의 표는 그대로 두고 보이는 차례만 세운다. 앞의 몇 장만 집어도 서로 덜 겹친다."""
    tickets = np.sort(np.random.default_rng(5).random((300, 45)).argsort(axis=1)[:, :6] + 1, axis=1).tolist()
    tickets[1:3] = [tickets[0][:5] + [45 if tickets[0][4] < 45 and tickets[0][5] != 45 else 44]] * 2  # 처음 것과 거의 같은 표
    out = run_page_script("function displayWeekPredictions(data)", "// 성과/공식통계 비교", LIST_PAGE, """
const all = """ + json.dumps(tickets) + """.map(numbers => ({numbers, confidence: 0.9, source: 'ExtremePool'}));
const order = () => cardView.order.map(p => p.numbers), seen = {}; displayWeekPredictions({all_predictions: all}); seen.first = order();
shuffleCards(); seen.second = order(); shuffleCards(); seen.third = order();
toggleNumber({setAttribute: () => {}}, 7); seen.found = matchingCards().map(p => p.numbers); seen.again = matchingCards().map(p => p.numbers);
displayWeekPredictions({all_predictions: all.map((p, i) => ({...p, matches: i % 4})), winning_numbers: {numbers: [1, 2, 3, 4, 5, 6], bonus: 7}});
seen.drawn = cardView.order.map(p => p.matches); displayWeekPredictions({all_predictions: [all[0]]}); seen.one = order();
process.stdout.write(JSON.stringify(seen));""")
    shared = lambda cards: sum(len(set(a) & set(b)) for i, a in enumerate(cards[:10]) for b in cards[:i])
    same = lambda cards: sorted(cards) == sorted(tickets)
    assert all(same(out[name]) for name in ("first", "second", "third")) and out["first"][0] == tickets[0] and out["one"] == [tickets[0]]
    assert shared(out["first"]) < 0.75 * shared(tickets) and shared(out["second"]) < 0.75 * shared(tickets)
    assert out["second"][:5] != out["third"][:5] and set(map(tuple, out["first"][1:10])).isdisjoint(map(tuple, tickets[1:3]))
    having = [t for t in tickets if 7 in t]
    assert sorted(out["found"]) == sorted(having) and out["found"] == out["again"] and shared(out["found"]) < shared(having)
    assert out["drawn"] == sorted(out["drawn"], reverse=True)  # 추첨 뒤에는 잘 맞은 순이다.
    assert f"SHARED_PRIZE_DRAWS = {SHARED_PRIZE_DRAWS.tolist()}" in PAGE  # 화면과 서버가 같은 값을 쓴다.


@needs_node
def test_the_first_screen_tells_how_many_real_winners_were_removed():
    """남은 비율(96%)을 크게 적으면 맞힐 확률처럼 읽힌다. 되돌려 시험에서 지워진 실제 1등의 수를 앞세운다."""
    out = run_page_script("async function displayKpis(data)", "// ===== 통계 영역", """
const made = {}; const document = {getElementById: id => made[id] = made[id] || {}}; const escapeHtml = String;
let currentRound = '1256', weekRequest = 1, pool = null; const loadSystemMetrics = async () => ({inclusion: null, pool});
""", """
(async () => {
  const seen = [], show = async (found, data) => { pool = found; await displayKpis(data); seen.push(made.kpiGrid.innerHTML); };
  const rare = {target_K: 7983361, pool_ratio: 0.98, limit: 10000, observed_hits: 721, tested_rounds: 750, expected_random_hits: 725.3, loss: 0.05, lift: 0.99, coverage: 0.961};
  await show(rare, {all_predictions: [], total_predictions: 740}); await show(rare, {all_predictions: [], winning_numbers: {numbers: []}});
  await show({target_K: 1500000, pool_ratio: 0.184, lift: 1.09, coverage: 0.201, lift_lcb: 0.9}, {all_predictions: []});
  process.stdout.write(JSON.stringify(seen));
})();""")
    assert "29<small>번</small>" in out[0] and "지워진 실제 1등" in out[0] and "3.9%. 5%를 넘지 않게" in out[0] and "25번입니다" in out[0]
    assert "96.1" not in out[0] and "798<small>만</small>" in out[0]
    assert "지금 추천 후보 조합" in out[1] and "지금 추천 후보 조합" not in out[0]  # 지난 회차를 열어도 후보 수는 지금 것이다.
    assert "20.1<small>%</small>" in out[2] and "지워진 실제 1등" not in out[2]


@needs_node
def test_inclusion_is_told_for_each_way_of_removing():
    from src.automation.weekly_report import inclusion_summary

    rounds = {str(r): {"round": r, "in_pool": r % 3 == 0, "pool_size": 1_500_000, "pool_fraction": 0.184} for r in range(1240, 1252)}
    rounds.update({str(r): {"round": r, "in_pool": True, "pool_size": 7_983_361, "pool_fraction": 0.98, "scoring_method": "rare"} for r in (1252, 1253)})
    summary = inclusion_summary({"rounds": rounds})
    assert [(g["method"], g["weeks"], g["in_pool"]) for g in summary["methods"]] == [("rare", 2, 2), ("hybrid", 12, 4)]
    assert (summary["weeks"], summary["in_pool"]) == (14, 6)
    inc = {"available": True, "start_round": 1240, "rounds": [rounds["1253"]], "summary": summary}
    text = run_page_script("function inclusionBlock(inc)", "// [성적표 통합 2026-08-06]", "const escapeHtml = String;",
                           "process.stdout.write(JSON.stringify(inclusionBlock(" + json.dumps(inc) + ")));")
    assert "798만 개): <b>2주 가운데 2주</b>, 같은 수를 아무렇게나 고르면 평균 2.0주" in text
    assert "150만 개): <b>12주 가운데 4주</b>, 같은 수를 아무렇게나 고르면 평균 2.2주" in text and text.index("798만") < text.index("150만")


@needs_node
def test_the_whole_log_is_drawn_a_hundred_rows_at_a_time():
    out = run_page_script("const LOG_PAGE", "// 성과/공식통계 비교", """
const button = {}, body = {querySelector: () => button}; const document = {getElementById: () => body};
const escapeHtml = String, ballHtml = String, prettySource = String, typicality = String, filterChip = () => '';
""", """
renderLogTable(Array.from({length: 250}, (_, i) => ({numbers: [1], round: i})), null);
const seen = []; const look = () => seen.push([(body.innerHTML.match(/<tr><td/g) || []).length, body.innerHTML.includes('더 보기')]);
look(); button.onclick(); look(); button.onclick(); look(); process.stdout.write(JSON.stringify(seen));""")
    assert out == [[100, True], [200, True], [250, False]]


def test_the_dashboard_finds_another_port_when_5001_is_taken():
    import socket

    import main

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        busy = taken.getsockname()[1]
        assert main._open_port(busy) not in (busy, 0)


@needs_node
def test_an_unreadable_answer_is_a_failure_even_with_status_200():
    out = run_page_script("async function fetchJson(url, opts)", "function setState(id, kind, msg)", "", """
const reply = (status, body) => { globalThis.fetch = async () => ({ok: status < 400, status, json: async () => JSON.parse(body)}); return fetchJson('/x'); };
(async () => {
  process.stdout.write(JSON.stringify([await reply(200, '<html>'), await reply(200, 'null'), await reply(502, '<html>'),
    await reply(409, '{"error": "마감"}'), await reply(200, '{"error": "없음"}'), await reply(200, '[]')]));
})();""")
    assert [r["ok"] for r in out] == [False, False, False, False, False, True]
    assert all("서버가 준비 중" in r["error"] for r in out[:2])
    assert [r["error"] for r in out[2:5]] == ["HTTP 502", "마감", "없음"] and out[5]["data"] == []


@needs_node
def test_chance_of_a_bundle_is_counted_exactly():
    out = run_page_script("function displayWeekPredictions(data)", "// 성과/공식통계 비교", LIST_PAGE, """
const base = [1, 2, 3, 4, 5, 6], both = shared => [...base.slice(0, shared), 40, 41, 42, 43, 44, 45].slice(0, 6);
process.stdout.write(JSON.stringify({one: [chanceOfAny([base]), ONE_TICKET],
  pairs: [0, 1, 2, 3, 4, 5, 6].map(s => Math.round(2 * 194130 - chanceOfAny([base, both(s)]) * 8145060))}));
""")
    assert out["one"] == pytest.approx([194130 / 8145060] * 2)
    assert out["pairs"] == SHARED_PRIZE_DRAWS.tolist()  # 두 장이 함께 5등 이상이 되는 추첨 수


@needs_node
def test_prize_table_divides_the_last_total_and_takes_off_tax():
    out = run_page_script("function displayWeekPredictions(data)", "// 성과/공식통계 비교", LIST_PAGE, """
process.stdout.write(JSON.stringify([prizeHtml({round: 1255, statistics: {first_winners: 14, first_prize: 2038660849}}),
  prizeHtml({error: true}) + prizeHtml({statistics: {first_winners: '<b>', first_prize: 1}}), prizeHtml(null),
  afterTax(2001000), Math.round(afterTax(2038660849))]));
""")
    table, missing, none, untaxed, taxed = out
    assert "<td>5게임</td><td>57.1억 원</td><td>38.6억 원</td>" in table
    assert '<tr class="now"><td>14게임 (지난 회차)</td><td>20.4억 원</td><td>14.0억 원</td>' in table
    assert "1255회 1등 총액 285.4억 원" in table and (missing, none) == ("", "")
    assert untaxed == 2001000 and taxed == 2038660849 - round(0.22 * 3e8 + 0.33 * (2038659849 - 3e8))


@needs_node
def test_removed_patterns_show_wins_totals_and_what_was_kept():
    pool = {"round": 1255, "total": 8145060, "kept": 1500000, "never_seen_removed": 1397, "uneven": [], "patterns": [
        {"name": "odd_count", "label": "홀수 개수", "rows": [
            {"value": "0개", "wins": 17, "total": 74613, "kept": 23},
            {"value": "6개", "wins": 0, "total": 840, "kept": 0}]}]}
    out = run_page_script("function renderRemovedPatterns(", "let __sysMetrics", """
const window = {matchMedia: () => ({matches: true})}, escapeHtml = String;
""", "const a = {}, b = {}, c = {}; renderRemovedPatterns(" + json.dumps(pool) + """, a, b); renderRemovedPatterns(null, c, {});
const seen = [a.innerHTML, b.textContent, c.innerHTML]; renderRemovedPatterns(""" + json.dumps({**pool, "uneven": [[45, 1.28], [9, 1.1]]}) + """, a, b);
process.stdout.write(JSON.stringify([...seen, a.innerHTML]));""")
    html, sub, waiting, ringing = out
    assert "크게 다른 번호" not in html and "크게 다른 번호: 45번 1.28배 · 9번 1.10배" in ringing
    assert "6,645,060개(81.6%)" in html and "1,397개" in html and sub.startswith("1,255회")
    assert "<td>17회</td><td>74,613</td><td>23</td><td>99.9%</td>" in html  # 남은 것이 있으면 100%로 적지 않는다.
    assert '<tr class="never"><td>6개</td><td>0회</td><td>840</td><td>0</td><td>전부</td>' in html
    assert "준비하는 중" in waiting


@needs_node
def test_stage_tests_show_every_step_and_mark_what_is_used():
    row = {"side": "이상", "expected": 20.0, "recent": [1, 5.2], "luck": 0.5, "passed": False}
    result = {"round": 1256, "changes": {"in": ["홀수 개수 5 이상"], "out": []}, "labels": {"odd_count": "홀수 개수", "match_all": "과거 1등과 같은 번호"}, "rows": [
        {**row, "name": "odd_count", "k": 5, "removed": 814506, "caught": 4, "luck": 1e-9, "passed": True},
        {**row, "name": "odd_count", "k": 6, "removed": 8145, "caught": 1},
        {**row, "name": "match_all", "k": 6, "removed": 1256, "caught": 0, "expected": 0.1}]}
    amounts = [{"kept": 1500000, "removed": 0.816, "hits": 147, "expected": 138.1, "current": True},
               {"kept": 200000, "removed": 0.975, "hits": 17, "expected": 18.4, "current": False}]
    data = {"result": result, "amounts": amounts, "amount_rounds": 750, "amount_window": 150, "total": 8145060, "recent": 300}
    out = run_page_script("let __stageTests", "let __sysMetrics", """
const boxes = {}, made = {}, escapeHtml = String; let answer = {ok: false};
const document = {querySelector: q => boxes[q] = boxes[q] || {innerHTML: '', isConnected: true},
  getElementById: id => made[id] = made[id] || {value: 'match_all', addEventListener: (_, run) => made[id].change = run}};
let asked = 0; const fetchJson = async () => { asked++; return answer; };
""", """
(async () => {
  const amount = '#amountTests .disc-body', stage = '#stageTests .disc-body';
  await showStageTests(); const failed = boxes[stage].innerHTML;  // 실패하면 다시 열 때 또 묻는다.
  answer = {ok: true, data: """ + json.dumps(data) + """}; await showStageTests(); await showStageTests();
  const first = made.stageRows.innerHTML; made.stagePattern.value = 'odd_count'; made.stagePattern.change();
  const seen = [failed, boxes[amount].innerHTML, boxes[stage].innerHTML, first, made.stageRows.innerHTML];
  __stageTests = {...__stageTests, result: null, amounts: []}; boxes[stage].innerHTML = ''; await showStageTests();
  seen.push(boxes[amount].innerHTML, boxes[stage].innerHTML, asked);
  __stageTests = null; boxes[amount] = null; boxes[stage] = null; const late = showStageTests(), gone = boxes[stage];
  gone.isConnected = false; await late; seen.push(gone.innerHTML);  // 받는 사이 새로 그려졌으면 옛 칸에 그리지 않는다.
  __stageTests = {...answer.data, loss: 0.05, amounts: [
    {limit: 10000, never: true, kept: 7876000, removed: 0.033, hits: 721, expected: 725.3, current: true},
    {limit: 10, never: false, kept: 1630000, removed: 0.8, hits: 161, expected: 150.1, current: false}]};
  boxes[stage] = null; await showStageTests(); seen.push(boxes[amount].innerHTML);
  process.stdout.write(JSON.stringify(seen));
})();""")
    failed, amount, stage, match, odd, no_amount, no_stage, asked, late, strengths = out
    assert "다시 열어 주세요" in failed and asked == 2 and "불러오는 중" in late
    assert "최근 750회에 되돌려 시험한 값" in amount and "150회씩 나눠" in amount and '<tr class="now"><td>81.6%</td>' in amount and "<tr><td>97.5%</td>" in amount
    assert "<td>603번<br><small>80.4%</small></td><td>612번<br><small>81.6%</small></td>" in amount
    assert "지워진 1등이 5.0%를 넉넉히 밑도는 세기" in strengths and "<td>1/10</td><td>80.0%</td>" in strengths
    assert '<tr class="now"><td>안 나온 값만</td><td>3.3%</td><td class="wide-only">약 788만</td><td>29번<br><small>3.9%</small></td>' in strengths
    assert "750회 동안의 평균" in strengths and "750회 동안의 평균" not in amount
    assert "통과한 단계 1개를 후보에서 뺍니다" in stage and "1,256회 추첨으로 바뀐 것 · 새로 통과: 홀수 개수 5 이상" in stage
    assert "과거 1등과 같은 번호 6 이상" in match and "0.02%" in match and "0 / 0.1" in match
    assert odd.index("홀수 개수 6 이상") < odd.index("홀수 개수 5 이상") and '<tr class="now"><td>홀수 개수 5 이상</td>' in odd
    assert "다음 주간 작업" in no_amount and "다음 주간 작업" in no_stage


@pytest.fixture
def old_method(monkeypatch):
    """평균에서 먼 정도로 지우던 예전 점수 방식"""
    monkeypatch.setenv("LOTTO_SCORING_METHOD", "hybrid")


def test_stage_api_tells_what_is_saved(client, monkeypatch, old_method):
    from src.core import extremeness_threshold_selector, stage_rules

    found = client.get("/api/stage-rules").get_json()
    current = [row for row in found["amounts"] if row["current"]]
    assert len(found["result"]["rows"]) > 1000 and len(current) == 1 and current[0]["removed"] > 0.8
    monkeypatch.setattr(stage_rules, "load", lambda: None)
    monkeypatch.setattr(extremeness_threshold_selector, "load_policy", lambda: None)
    empty = client.get("/api/stage-rules")
    assert empty.status_code == 200 and empty.get_json()["result"] is None and empty.get_json()["amounts"] == []


def test_removed_patterns_come_from_the_newest_pool_file(client, monkeypatch, tmp_path, old_method):
    monkeypatch.setitem(dash.app.config, "HISTORICAL_STATUS_ROOT", str(tmp_path))
    monkeypatch.delenv("LOTTO_POOL_MODE", raising=False)

    def ask():
        return client.get("/api/historical-filter-policy").get_json()["removed"]

    assert ask() is None
    (tmp_path / "cache").mkdir()
    target = tmp_path / "cache" / "extremeness_pool_mahalanobis_7_10_w1.npz"
    np.savez(target, diagnostics=json.dumps({"total": 100, "keep": 10}))
    assert ask() is None  # 집계를 적기 전에 만든 캐시
    found = {"train_until": 7, "total": 100, "keep": 10, "never_seen_removed": 3, "patterns": [{"label": "합"}]}
    newer = tmp_path / "cache" / "extremeness_pool_mahalanobis_7_10_w22.npz"
    np.savez(newer, diagnostics=json.dumps(found))
    later = target.stat().st_mtime + 5
    os.utime(newer, (later, later))
    assert ask() == {"round": 7, "total": 100, "kept": 10, "never_seen_removed": 3, "patterns": [{"label": "합"}], "uneven": [],
                     "limit": None, "lines": None, "never": False}
    # 나중에 다시 만든 지난 회차 풀이 이번 회차 집계를 가리지 않는다.
    rebuilt = tmp_path / "cache" / "extremeness_pool_mahalanobis_6_10_w22_abc.npz"
    np.savez(rebuilt, diagnostics=json.dumps({**found, "train_until": 6}))
    os.utime(rebuilt, (later + 5, later + 5))
    assert ask()["round"] == 7
    # 다른 방식으로 만든 후보는 더 새것이어도 섞지 않는다.
    np.savez(tmp_path / "cache" / "extremeness_pool_rare_8_10_w22.npz", diagnostics=json.dumps({**found, "train_until": 8}))
    assert ask()["round"] == 7
    monkeypatch.delenv("LOTTO_SCORING_METHOD")
    assert ask()["round"] == 8
    monkeypatch.setenv("LOTTO_SCORING_METHOD", "hybrid")
    newer.write_bytes(b"broken")
    assert ask() is None


def test_round_data_is_sent_once_with_the_previous_draw(monkeypatch, tmp_path):
    predictions, lotto = tmp_path / "p.db", tmp_path / "l.db"
    with sqlite3.connect(predictions) as conn:
        conn.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY, round INTEGER, set_number INTEGER, numbers TEXT, "
                     "confidence REAL, source TEXT, characteristics TEXT, prediction_date TEXT)")
        conn.executemany("INSERT INTO predictions (round, set_number, numbers, confidence, source, characteristics, "
                         "prediction_date) VALUES (11, ?, '1,2,3,4,5,6', 0.9, 's', '{\"a\": 1}', ?)",
                         [(1, "2026-12-20T10:00:00+09:00"), (2, "2026-12-21T10:00:00+09:00")])
    with sqlite3.connect(lotto) as conn:
        conn.execute("CREATE TABLE lotto_numbers (round INTEGER, numbers TEXT, bonus_number INTEGER, draw_date TEXT)")
        conn.execute("INSERT INTO lotto_numbers VALUES (10, '4,14,16,23,31,45', 27, '2026-12-19')")
    board = dash.EnhancedLottoDashboard()
    monkeypatch.setattr(board, "predictions_db_path", str(predictions))
    monkeypatch.setattr(board, "lotto_db_path", str(lotto))
    data = board.get_week_predictions(11)
    assert [p["date"] for p in data["all_predictions"]] == ["2026-12-21", "2026-12-20"]
    assert data["date_count"] == 2 and "predictions_by_date" not in data
    assert "characteristics" not in data["all_predictions"][0]
    assert data["winning_numbers"] is None
    assert data["previous_winning"]["round"] == 10 and data["previous_winning"]["bonus"] == 27


def test_page_is_compressed_only_for_browsers_that_ask(client):
    plain = client.get("/")
    packed = client.get("/", headers={"Accept-Encoding": "gzip, br"})
    assert "Content-Encoding" not in plain.headers and packed.headers["Content-Encoding"] == "gzip"
    assert "Accept-Encoding" in packed.headers["Vary"]
    assert "Content-Encoding" not in client.get("/", headers={"Accept-Encoding": "gzip;q=0"}).headers
    assert int(packed.headers["Content-Length"]) == len(packed.data) < len(plain.data) / 3
    assert "로또 오라클" in gzip.decompress(packed.data).decode("utf-8")


@needs_node
def test_a_late_answer_for_another_round_is_dropped():
    out = run_page_script("async function loadWeekData()", "// 필터 경고", """
let currentRound = null, weekRequest = 0;
const select = {}, document = {getElementById: () => select}, waiting = {}, shown = [], states = [];
const setStatus = (kind, text) => states.push(text), setState = () => {}, toast = () => states.push('실패');
const displayWinningNumbers = (_, round) => shown.push(round), displayFilterWarning = () => {}, displayKpis = () => {};
const displayWeekPredictions = data => shown.push(data.id), clearRoundTables = () => shown.push('비움');
const fetchJson = url => new Promise(done => waiting[url.split('/').pop()] = done);
""", """
(async () => {
  select.value = '1255'; const first = loadWeekData();
  select.value = '1256'; const second = loadWeekData();
  waiting['1256']({ok: true, data: {id: 'new'}}); await second;
  waiting['1255']({ok: false}); await first;
  process.stdout.write(JSON.stringify({shown, last: states.at(-1)}));
})();""")
    assert out == {"shown": ["1256", "new"], "last": "1256회차 · 정상"}


GENERATE_PAGE = """
let weekRequest = 1, allRounds = [1255, 1254], answer = null, loaded = true, meanwhile = () => {};
const seen = [], select = {value: '1255'}, document = {getElementById: () => select}, btn = {textContent: '새 예측'};
const setStatus = (kind, text) => seen.push(text), setState = (id, kind, text) => seen.push('화면: ' + text), toast = (title, text) => seen.push('알림: ' + title);
const startGenSkeleton = () => {}, stopGenSkeleton = () => {}, setRounds = rounds => { allRounds = rounds; };
const loadWeekData = async () => { seen.push(select.value + '회 열기'); return loaded; };
globalThis.fetch = async () => { meanwhile(); if (!answer) throw new Error('끊김'); return {ok: answer.status < 400, status: answer.status, json: async () => answer.body}; };
"""


@needs_node
def test_new_predictions_open_their_round_and_never_touch_another_one():
    out = run_page_script("async function generateNewPredictions(btn)", "function highlightNewPredictions()", GENERATE_PAGE, """
const highlightNewPredictions = () => seen.push('강조');
const run = async (reply, moved, drawn) => { seen.length = 0; answer = reply; loaded = drawn; select.value = '1255';
  meanwhile = () => { if (moved) weekRequest++; }; await generateNewPredictions(btn); return seen.slice(1).join(' / '); };
(async () => {
  const good = {status: 200, body: {success: true, round: 1256}}, bad = {status: 500, body: {error: '실패'}};
  const closed = {status: 409, body: {error: '판매 마감'}}, shut = await run(closed, false); seen.length = 0; select.value = ''; await generateNewPredictions(btn);
  const unlisted = seen.slice(1).join(' / ');
  process.stdout.write(JSON.stringify({made: await run(good, false, true), rounds: allRounds, left: await run(good, false, undefined),
    bad: await run(bad, false), badMoved: await run(bad, true), cut: await run(null, true), shut, unlisted, odd: await run({status: 200, body: null}, false), button: btn}));
})();""")
    assert out["made"] == "알림: 1256회차 예측 생성 완료 / 1256회 열기 / 강조" and out["rounds"] == [1256, 1255, 1254]
    assert out["left"].endswith("1256회 열기")  # 여는 사이 다른 회차로 옮겼으면 그 회차 카드를 새 예측처럼 강조하지 않는다.
    assert out["bad"] == "알림: 예측 생성 실패 / 생성 실패 / 화면: 실패"
    assert (out["badMoved"], out["cut"]) == ("알림: 예측 생성 실패", "알림: 오류 발생")  # 옮겨 간 화면은 덮지 않는다.
    assert out["shut"] == "알림: 지금은 새 예측을 만들지 않습니다 / 1255회 열기"
    assert out["unlisted"] == "알림: 지금은 새 예측을 만들지 않습니다 / 회차 데이터 없음 / 화면: 판매 마감"  # 회차 목록이 없어도 만드는 중 화면에 멈추지 않는다.
    assert "화면: 알 수 없는 오류" in out["odd"] and out["button"] == {"textContent": "새 예측", "disabled": False}


@needs_node
def test_a_new_result_is_tried_again_when_the_round_list_fails():
    out = run_page_script("async function refreshWatch()", "// 회차 목록", """
let watchLastRound = 1255, listed = false; const seen = [], document = {getElementById: () => null}, watchText = () => '';
const fetchJson = async () => ({ok: true, data: {last_round: 1256}}), toast = title => seen.push(title), showStatistics = () => {};
const loadRounds = async () => listed, loadLatestRound = async () => seen.push('열기');
""", """
(async () => {
  await refreshWatch(); const failed = [seen.length, watchLastRound]; listed = true; await refreshWatch(); await refreshWatch();
  process.stdout.write(JSON.stringify({failed, seen, watchLastRound}));
})();""")
    assert out == {"failed": [0, 1255], "seen": ["1256회 당첨번호가 반영됐습니다", "열기"], "watchLastRound": 1256}


@needs_node
def test_nothing_of_the_previous_round_stays_when_the_next_one_cannot_be_shown():
    out = run_page_script("// 그 회차의 표를 비운다", "// 필터 경고", """
let currentRound = null, weekRequest = 0, logPending = null, reply = null; const made = {}, toast = () => {}, setStatus = () => {};
const document = {getElementById: id => made[id] = made[id] || {style: {}, value: '1256'}};
const setState = (id, kind) => { document.getElementById(id).innerHTML = kind; }, fetchJson = async () => reply;
const displayFilterWarning = check => { document.getElementById('filterWarningWrap').style.display = check ? '' : 'none'; };
const displayWinningNumbers = () => {}, displayKpis = () => {}, displayWeekPredictions = () => {};
""", """
(async () => {
  const old = () => { logPending = [[], null]; for (const id of ['logBody', 'kpiGrid', 'winningSection', 'predictionsContent']) document.getElementById(id).innerHTML = '앞 회차';
    for (const id of ['predictionsSummary', 'kpiSub']) document.getElementById(id).textContent = '앞 회차';
    for (const id of ['officialDetails', 'filterWarningWrap']) document.getElementById(id).style.display = ''; };
  old(); reply = {ok: false, error: '서버가 준비 중입니다.'}; await loadWeekData();
  const failed = JSON.stringify([made, logPending]); old(); clearRoundTables();
  process.stdout.write(JSON.stringify({failed, tables: [made.logBody.innerHTML, made.officialDetails.style.display, made.predictionsSummary.textContent, logPending]}));
})();""")
    assert "앞 회차" not in out["failed"] and out["failed"].count('"display":"none"') == 2 and out["failed"].endswith("null]")
    assert out["tables"] == ["", "none", "", None]


@needs_node
def test_a_late_metric_answer_does_not_overwrite_the_chosen_round():
    out = run_page_script("async function displayKpis(data)", "// ===== 통계 영역", """
let currentRound = '1255', weekRequest = 1;
const made = {}, document = {getElementById: id => made[id] = made[id] || {}}, waiting = [];
const loadSystemMetrics = () => new Promise(done => waiting.push(done));
""", """
(async () => {
  const first = displayKpis({total_predictions: 111}); weekRequest = 2;
  const second = displayKpis({total_predictions: 222});
  waiting[1]({}); await second; waiting[0]({}); await first;
  process.stdout.write(JSON.stringify(made.kpiGrid.innerHTML));
})();""")
    assert ">222<" in out and "111" not in out


def test_reading_the_page_repeatedly_is_not_blocked(client):
    assert {client.get("/api/filter-criteria").status_code for _ in range(30)} == {200}


def test_upcoming_round_carries_crowding_and_the_last_official_result(monkeypatch, tmp_path):
    from src.core import popularity

    predictions, lotto = tmp_path / "p.db", tmp_path / "l.db"
    with sqlite3.connect(predictions) as conn:
        conn.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY, round INTEGER, set_number INTEGER, numbers TEXT, "
                     "confidence REAL, source TEXT, prediction_date TEXT)")
        conn.executemany("INSERT INTO predictions (round, set_number, numbers, confidence, source, prediction_date) "
                         "VALUES (?, ?, ?, 0.9, 's', '2026-12-20T10:00:00+09:00')",
                         [(11, 1, "1,2,3,4,5,6"), (11, 2, "7,8,9"), (10, 1, "1,2,3,4,5,6")])
    with sqlite3.connect(lotto) as conn:
        conn.execute("CREATE TABLE lotto_numbers (round INTEGER, numbers TEXT, bonus_number INTEGER, draw_date TEXT)")
        conn.execute("INSERT INTO lotto_numbers VALUES (10, '4,14,16,23,31,45', 27, '2026-12-19')")
        ranks = ", ".join(f"{r}_winners, {r}_prize" for r in ("first", "second", "third", "fourth", "fifth"))
        conn.execute(f"CREATE TABLE lotto_statistics (round INTEGER, {ranks}, total_sales)")
        conn.execute("INSERT INTO lotto_statistics VALUES (10, 14, 2038660849, 80, 1, 3000, 1, 160000, 50000, 2700000, 5000, "
                     "118753945000)")
    monkeypatch.setattr(popularity, "load_model", lambda: {
        "constant": 0.9, "coefficients": [0.0] * popularity.WIDTH, "trained_until": 1255})
    board = dash.EnhancedLottoDashboard()
    monkeypatch.setattr(board, "predictions_db_path", str(predictions))
    monkeypatch.setattr(board, "lotto_db_path", str(lotto))
    data = board.get_week_predictions(11)
    assert [p.get("crowding") for p in data["all_predictions"]] == [0.9, None]  # 번호가 모자란 줄에는 붙이지 않는다.
    assert data["previous_statistics"]["statistics"]["first_prize"] == 2038660849
    assert data["previous_statistics"]["first_types"] is None  # 아직 칸이 없는 DB도 읽는다.
    drawn = board.get_week_predictions(10)
    assert "crowding" not in drawn["all_predictions"][0] and drawn["previous_statistics"] is None
    with sqlite3.connect(lotto) as conn:
        for name in ("first_auto", "first_manual", "first_semi"):
            conn.execute(f"ALTER TABLE lotto_statistics ADD COLUMN {name} INTEGER")
    assert board.get_winning_statistics(10)["first_types"] is None
    with sqlite3.connect(lotto) as conn:
        conn.execute("UPDATE lotto_statistics SET first_auto=10, first_manual=4, first_semi=0")
    assert board.get_winning_statistics(10)["first_types"] == {"auto": 10, "manual": 4, "semi": 0}
    monkeypatch.setattr(popularity, "load_model", lambda: None)
    assert "crowding" not in board.get_week_predictions(11)["all_predictions"][0]


@needs_node
def test_official_table_shows_how_the_first_prizes_were_bought():
    out = run_page_script("function renderInsights(data, preds)", "let __historicalStatus", """
const made = {}; const document = {getElementById: id => made[id] = made[id] || {style: {}}};
""", """
const rank = {}; ['first', 'second', 'third', 'fourth', 'fifth'].forEach(r => { rank[r + '_winners'] = 14; });
const data = types => ({winning_numbers: {numbers: [1, 2, 3, 4, 5, 6]}, winning_statistics: {statistics: rank, total_games: 1000, first_types: types}});
renderInsights(data({auto: 10, manual: 4, semi: 0}), [{matches: 1}]); const known = made.officialBody.innerHTML;
renderInsights(data(null), [{matches: 1}]);
process.stdout.write(JSON.stringify([known, made.officialBody.innerHTML]));""")
    known, unknown = out
    assert "1등 (자동 10 · 수동 4)" in known and "당첨 게임 수" in known and "14명" not in known
    assert "판매 게임 중 비율" in known and "확률" not in known  # 그 회차에 실제로 맞은 비율이지 당첨 확률이 아니다.
    assert "자동" not in unknown


@pytest.fixture
def bundle_server(client, monkeypatch):
    """묶음 고르기 API 가 부르는 것들을 가짜로 바꾼다. 무엇을 몇 번 불렀는지 calls 에 남는다."""
    from types import SimpleNamespace

    calls = {"latest": 1255, "arrived": 0, "built": 0, "asked": [], "tickets": [{"numbers": [1, 2, 3, 4, 5, 6]}], "closed": None, "tilt": 0.0}

    class Predictor:
        _tilt = property(lambda self: calls["tilt"])

        def build_pool(self):
            calls["built"] += 1
            calls["latest"] += calls["arrived"]
            self._train_until = calls["latest"]

        def outdated(self, latest):
            return self._train_until < latest

        def bundle(self, count, include=(), held=()):
            calls["asked"].append((count, list(include), *([held] if held else [])))
            if isinstance(calls["tickets"], Exception):
                raise calls["tickets"]
            return calls["tickets"]

    def check(db, latest):
        if calls["closed"]:
            raise calls["closed"]

    monkeypatch.setattr("src.core.db_manager.DatabaseManager", lambda: SimpleNamespace(get_last_round=lambda: calls["latest"]))
    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_predictor", lambda db: Predictor())
    monkeypatch.setattr("src.core.prediction_guard.check_sales_window", check)
    monkeypatch.setattr(dash, "_bundle_predictor", None)
    monkeypatch.setattr(dash, "_is_public_server", lambda: False)
    return client, calls


def test_bundle_api_reuses_one_pool_per_round(bundle_server):
    client, calls = bundle_server
    reply = client.get("/api/bundle?count=5&include=17,7")
    assert reply.status_code == 200 and reply.get_json() == {"round": 1256, "tickets": calls["tickets"], "uneven": False}
    client.get("/api/bundle?count=20")
    assert calls["asked"] == [(5, []), (5, [7, 17]), (20, [])] and calls["built"] == 1  # 처음 한 번은 준비용이다.
    calls["latest"] = 1256  # 새 회차가 들어오면 그 회차의 후보로 다시 만든다.
    assert client.get("/api/bundle?count=10").get_json()["round"] == 1257 and calls["built"] == 2
    calls["tilt"] = 1.0  # 공에 흠이 있다고 보고 골랐으면 그렇다고 알린다.
    assert client.get("/api/bundle?count=10").get_json()["uneven"] is True
    client.get("/api/bundle?count=5&have=1-2-3-4-5-6,45-7-8-9-10-11")
    assert calls["asked"][-1] == (5, [], [[1, 2, 3, 4, 5, 6], [45, 7, 8, 9, 10, 11]])


def test_bundle_api_names_the_round_its_pool_was_built_for(bundle_server):
    client, calls = bundle_server
    calls["arrived"] = 1  # 1255회까지 읽은 뒤 후보를 만드는 사이 1256회가 들어왔다.
    assert client.get("/api/bundle?count=5").get_json()["round"] == 1257
    calls["arrived"] = 0
    assert client.get("/api/bundle?count=5").get_json()["round"] == 1257 and calls["built"] == 1


def test_bundle_api_explains_why_it_cannot_answer(bundle_server, monkeypatch):
    from src.core.prediction_guard import SalesClosedError

    client, calls = bundle_server
    for query in ("", "?count=7", "?count=5&include=46", "?count=5&include=1,2,3,4,5,6", "?count=5&have=1-2-3", "?count=5&have=1-2-3-4-5-5",
                  "?count=5&have=0-2-3-4-5-6", "?count=5&have=1-2-3-4-5-46", "?count=5&have=x", "?count=5&have=1-2-3-4-5-6-x", "?count=5&have=1-2-3-4-5-" + "9" * 5000, "?count=5&have=" + ",".join(["1-2-3-4-5-6"] * 46)):
        assert client.get("/api/bundle" + query).status_code == 400
    assert calls["asked"] == []
    calls["closed"] = SalesClosedError("마감")
    closed = client.get("/api/bundle?count=5")
    assert closed.status_code == 409 and "1256회 판매가 마감" in closed.get_json()["error"]
    calls["closed"] = None
    monkeypatch.setattr(dash, "_is_public_server", lambda: True)
    monkeypatch.setattr(dash._pool_warmer, "ensure", lambda latest: False)
    waiting = client.get("/api/bundle?count=5")
    assert waiting.status_code == 409 and waiting.get_json()["preparing"] and calls["built"] == 0
    monkeypatch.setattr(dash._pool_warmer, "ensure", lambda latest: True)
    calls["tickets"] = []
    assert "번호를 하나 빼" in client.get("/api/bundle?count=5&include=1,2,3,4,5").get_json()["error"]
    calls["tickets"] = RuntimeError("몰림 모형이 없어 묶음을 고를 수 없습니다")
    failed = client.get("/api/bundle?count=5")
    assert failed.status_code == 500 and "몰림 모형이 없어" in failed.get_json()["error"]
