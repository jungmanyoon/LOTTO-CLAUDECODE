"""추천 번호 고르기, 걸러낸 내역, 전송량에 대한 시험."""
import gzip
import json
import os
import shutil
import sqlite3
import subprocess

import numpy as np
import pytest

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


@needs_node
def test_removed_patterns_show_wins_totals_and_what_was_kept():
    pool = {"round": 1255, "total": 8145060, "kept": 1500000, "never_seen_removed": 1397, "patterns": [
        {"name": "odd_count", "label": "홀수 개수", "rows": [
            {"value": "0개", "wins": 17, "total": 74613, "kept": 23},
            {"value": "6개", "wins": 0, "total": 840, "kept": 0}]}]}
    out = run_page_script("function renderRemovedPatterns(", "let __sysMetrics", """
const window = {matchMedia: () => ({matches: true})}, escapeHtml = String;
""", "const a = {}, b = {}, c = {}; renderRemovedPatterns(" + json.dumps(pool) + """, a, b); renderRemovedPatterns(null, c, {});
process.stdout.write(JSON.stringify([a.innerHTML, b.textContent, c.innerHTML]));""")
    html, sub, waiting = out
    assert "6,645,060개(81.6%)" in html and "1,397개" in html and sub.startswith("1,255회")
    assert "<td>17회</td><td>74,613</td><td>23</td><td>99.9%</td>" in html  # 남은 것이 있으면 100%로 적지 않는다.
    assert '<tr class="never"><td>6개</td><td>0회</td><td>840</td><td>0</td><td>전부</td>' in html
    assert "준비하는 중" in waiting


def test_removed_patterns_come_from_the_newest_pool_file(client, monkeypatch, tmp_path):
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
    assert ask() == {"round": 7, "total": 100, "kept": 10, "never_seen_removed": 3, "patterns": [{"label": "합"}]}
    # 나중에 다시 만든 지난 회차 풀이 이번 회차 집계를 가리지 않는다.
    rebuilt = tmp_path / "cache" / "extremeness_pool_mahalanobis_6_10_w22_abc.npz"
    np.savez(rebuilt, diagnostics=json.dumps({**found, "train_until": 6}))
    os.utime(rebuilt, (later + 5, later + 5))
    assert ask()["round"] == 7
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
const displayWeekPredictions = data => shown.push(data.id);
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
