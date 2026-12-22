"""Published filter status is readable without learning, pool construction, or DB writes."""

import builtins
import json
import shutil
import sqlite3
import subprocess
from unittest.mock import Mock
from types import SimpleNamespace

import pytest


pytestmark = pytest.mark.unit


@pytest.fixture
def status_dashboard(tmp_path, monkeypatch):
    import src.scripts.enhanced_dashboard_v2 as dashboard

    monkeypatch.setenv("LOTTO_POOL_MODE", "historical_filters")
    monkeypatch.setitem(dashboard.app.config, "HISTORICAL_STATUS_ROOT", str(tmp_path))
    monkeypatch.setitem(dashboard.app.config, "TESTING", True)
    monkeypatch.setattr(dashboard.limiter, "enabled", False)
    monkeypatch.setattr(
        dashboard, "EnhancedLottoDashboard", Mock(side_effect=AssertionError("No dashboard DB factory"))
    )
    from src.core.historical_filter_policy import HistoricalFilterPolicy
    from src.core.extremeness_scorer import ExtremenessScorer

    monkeypatch.setattr(HistoricalFilterPolicy, "ensure", Mock(side_effect=AssertionError("No policy learning")))
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", Mock(side_effect=AssertionError("No pool construction")))
    config_path = tmp_path / "configs" / "historical_filter_policy.yaml"
    config_path.parent.mkdir()
    config_path.write_text("strategy: screened_rarity\n", encoding="utf-8")
    policy_path = tmp_path / "cache" / "historical_filters" / "latest.json"
    policy_path.parent.mkdir(parents=True)
    policy = {
        "fingerprint": "policy-current",
        "train_until": 1239,
        "status": "screened",
        "feature_statistics": {"sum": {}, "odd_count": {}, "max_same_last_digit": {}},
        "rules": [
            {"feature": "sum", "side": "low", "threshold": 70, "status": "active"},
            {
                "feature": "interaction",
                "status": "active",
                "clauses": [
                    {"feature": "odd_count", "side": "low", "threshold": 1},
                    {"feature": "max_same_last_digit", "side": "high", "threshold": 4},
                ],
            },
        ],
        "candidates": [{"feature": "interaction", "status": "not_selected", "reason": "holm_validation_failed"}],
        "validation_count": 200,
        "combined": {
            "validation_rejected": 3,
            "validation_loss": 0.015,
            "reference_removal_estimate": 0.25,
            "reference_sample_size": 100000,
        },
        "discovery": {
            "generated_pairs": 120,
            "training_shortlist": 8,
            "training_rejection_counts": {"too_little_reference_removal": 6},
        },
    }
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    pool_path = policy_path.with_name("latest_pool.json")
    pool_path.write_text(
        json.dumps(
            {
                "policy_fingerprint": "policy-current",
                "train_until": 1239,
                "total_combinations": 100,
                "retained_combinations": 80,
                "rejected_combinations": 20,
            }
        ),
        encoding="utf-8",
    )
    draw_db = tmp_path / "data" / "lotto_numbers.db"
    draw_db.parent.mkdir(parents=True)
    with sqlite3.connect(draw_db) as conn:
        conn.execute("CREATE TABLE lotto_numbers (round INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO lotto_numbers VALUES (1239)")
    return dashboard.app.test_client(), tmp_path, policy_path, pool_path


def test_status_endpoint_is_read_only_and_separates_discovery_from_adoption(status_dashboard):
    client, root, _, _ = status_dashboard
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    status = client.get("/api/historical-filter-policy").get_json()
    after = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert after == before
    assert status["mode"] == "historical_filters"
    assert status["train_until"] == status["latest_round"] == 1239
    assert status["stale"] is False
    assert status["learned_feature_count"] == 3
    assert status["active_rule_count"] == 2
    assert status["discovery"] == {"generated_pairs": 120, "training_shortlist": 8, "accepted": 1}
    assert status["validation_rejected"] == 3 and status["validation_count"] == 200
    assert status["reference_removal_estimate"] == 0.25
    assert status["pool"]["rejected_combinations"] == 20
    assert status["pool_current"] is True
    assert {item["reason"]: item["count"] for item in status["not_selected_reasons"]} == {
        "holm_validation_failed": 1,
        "too_little_reference_removal": 6,
    }
    assert "번호 합계 70 이하" in status["active_rule_descriptions"]


@pytest.fixture
def occurrence_status(status_dashboard):
    from src.core.historical_filter_policy import HistoricalFilterPolicy

    client, root, policy_path, pool_path = status_dashboard
    config_path = root / "configs" / "historical_filter_policy.yaml"
    config_path.write_text("strategy: occurrence_exclusion\n", encoding="utf-8")
    rules = [
        {
            "id": 0,
            "feature": "legacy_odd_count",
            "kind": "single",
            "status": "selected",
            "active_for_prediction": True,
            "cutoff_percent": 0.0,
            "clauses": [{"feature": "legacy_odd_count", "op": "not_in", "values": [1, 2, 3, 4, 5]}],
            "training_occurrences": 0,
            "training_opportunities": 1239,
            "occurrence_rate": 0.0,
        },
        {
            "id": 1,
            "feature": "odd_count",
            "kind": "repeat",
            "status": "selected",
            "length": 3,
            "active_for_prediction": False,
            "cutoff_percent": 0.0,
            "clauses": [{"feature": "odd_count", "op": "eq", "threshold": 6}],
            "training_occurrences": 0,
            "training_opportunities": 0,
            "occurrence_rate": None,
            "evidence": "unobserved_opportunity",
        },
        {
            "id": 2,
            "feature": "legacy_sum",
            "kind": "single",
            "status": "selected",
            "active_for_prediction": True,
            "cutoff_percent": 0.0,
            "clauses": [{"feature": "legacy_sum", "op": "gt", "threshold": 255}],
            "training_occurrences": 0,
            "training_opportunities": 1239,
            "occurrence_rate": 0.0,
        },
    ]
    policy = {
        "fingerprint": "occurrence-current",
        "train_until": 1239,
        "strategy": "occurrence_exclusion",
        "status": "applied_empirical_exclusions",
        "version": 3,
        "rules": rules,
        "candidates": rules,
        "validation_count": 0,
        "feature_statistics": {rule["feature"]: {} for rule in rules},
        "combined": {"active_rule_count": 2, "selected_rule_count": 3},
        "search": {"cutoff_percent": 0.0, "family_overrides": {}, "superiority_veto": False},
        "configuration": HistoricalFilterPolicy(None, config_path=config_path)._config(),
    }
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    pool["policy_fingerprint"] = policy["fingerprint"]
    pool_path.write_text(json.dumps(pool), encoding="utf-8")
    return client, root, policy_path, pool_path


def test_occurrence_status_separates_selection_from_current_activation_without_writes(occurrence_status):
    client, root, _, _ = occurrence_status
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    status = client.get("/api/historical-filter-policy").get_json()
    assert status["configured_strategy"] == status["policy_strategy"] == "occurrence_exclusion"
    assert status["configured_cutoff_percent"] == status["policy_cutoff_percent"] == 0.0
    assert status["selected_rule_count"] == 3
    assert status["active_rule_count"] == 2 and status["inactive_rule_count"] == 1
    assert status["not_selected_reasons"] == []
    assert status["stale"] is False and status["pool_current"] is True
    assert status["joint_search"] is None and status["joint_validation"] == []
    assert "홀수 개수 값이 과거 관측값 {1, 2, 3, 4, 5}에 없음" in status["active_rule_descriptions"][0]
    assert "번호 합계 255 초과" in status["active_rule_descriptions"][1]
    inactive = status["inactive_rule_descriptions"][0]
    assert "직전 3회 연속이며 이번 회차에도 이어짐 (4회째)" in inactive
    assert "0/0회 (관측 기회 없음 · 발생률 미상)" in inactive
    assert "0.000%" not in inactive
    after = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert after == before


@pytest.mark.parametrize("op,expected", [("lt", "미만"), ("gt", "초과")])
def test_occurrence_continuous_bounds_preserve_strict_comparisons(status_dashboard, op, expected):
    from src.scripts.enhanced_dashboard_v2 import _historical_rule_description

    rule = {"kind": "single", "clauses": [{"feature": "legacy_average", "op": op, "threshold": 7.5}]}
    assert _historical_rule_description(rule, "occurrence_exclusion") == f"번호 평균 7.5 {expected}"


def test_all_legacy_feature_names_have_korean_descriptions(status_dashboard):
    from src.core.legacy_occurrence_patterns import LEGACY_NAMES
    from src.scripts.enhanced_dashboard_v2 import _historical_rule_description

    for name in LEGACY_NAMES:
        rule = {"kind": "single", "clauses": [{"feature": name, "op": "eq", "threshold": 2}]}
        description = _historical_rule_description(rule, "occurrence_exclusion")
        assert "legacy_" not in description and "패턴값" not in description, name


def test_default_configuration_does_not_relabel_an_old_published_policy_as_current(status_dashboard):
    client, root, _, _ = status_dashboard
    (root / "configs" / "historical_filter_policy.yaml").unlink()
    status = client.get("/api/historical-filter-policy").get_json()
    assert status["configured_strategy"] == "occurrence_exclusion" and status["configured_cutoff_percent"] == 0.0
    assert status["policy_strategy"] == "screened_rarity"
    assert status["configuration_changed"] is True and status["stale"] is True
    assert status["pool_current"] is False
    assert client.get("/api/extremeness-pool").get_json()["error"] is True


def test_threshold_change_at_same_draw_invalidates_current_display(occurrence_status):
    client, root, _, _ = occurrence_status
    (root / "configs" / "historical_filter_policy.yaml").write_text(
        "strategy: occurrence_exclusion\noccurrence-cutoff-percent: 0.1\n", encoding="utf-8"
    )
    status = client.get("/api/historical-filter-policy").get_json()
    assert status["train_until"] == status["latest_round"]
    assert status["configured_cutoff_percent"] == 0.1 and status["policy_cutoff_percent"] == 0.0
    assert status["configuration_changed"] and not status["pool_current"]


def test_invalid_current_configuration_is_visible_without_learning(occurrence_status):
    client, root, _, _ = occurrence_status
    (root / "configs" / "historical_filter_policy.yaml").write_text("strategy: typo\n", encoding="utf-8")
    status = client.get("/api/historical-filter-policy").get_json()
    assert status["available"] and status["configuration_error"]
    assert status["configuration_changed"] and status["stale"] and not status["pool_current"]


@pytest.mark.skipif(shutil.which("node") is None, reason="JavaScript render verification requires Node.js")
def test_actual_status_renderer_shows_strategy_cutoff_and_inactive_conditions(occurrence_status):
    from src.scripts.enhanced_dashboard_v2 import HTML_TEMPLATE_V2

    client, root, _, _ = occurrence_status
    (root / "configs" / "historical_filter_policy.yaml").write_text(
        "strategy: occurrence_exclusion\noccurrence-cutoff-percent: 0.1\n", encoding="utf-8"
    )
    status = client.get("/api/historical-filter-policy").get_json()
    start = HTML_TEMPLATE_V2.index("function renderHistoricalFilterStatus(data)")
    end = HTML_TEMPLATE_V2.index("// 파일 기반 지표도", start)
    script = (
        """
const data = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const elements = {historicalPolicyBody: {}, historicalPolicySub: {}};
const document = {getElementById: id => elements[id]};
const escapeHtml = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
"""
        + HTML_TEMPLATE_V2[start:end]
        + """
renderHistoricalFilterStatus(data);
process.stdout.write(JSON.stringify(elements));
"""
    )
    result = subprocess.run(
        [shutil.which("node"), "-e", script],
        input=json.dumps(status),
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
        timeout=10,
    )
    elements = json.loads(result.stdout)
    html = elements["historicalPolicyBody"]["innerHTML"]
    assert "현재 설정: <b>미출현·희귀 출현 제외</b> · 발생률 기준 0.100%" in html
    assert "저장된 적용 정책: <b>미출현·희귀 출현 제외</b> · 발생률 기준 0.000%" in html
    assert "선택 조건 <b>3개" in html and "이번 회차 적용 <b>2개" in html
    assert "이번 회차 문맥 미충족으로 비활성: 1개" in html
    assert "전체 과거 출현 집계 (별도 검증 아님)" in html
    assert "미채택: 해당 없음" in html
    assert "검증에서 제외된 당첨조합" not in html and "새 복합 패턴 탐색" not in html
    assert "설정 변경 후 갱신 대기" in elements["historicalPolicySub"]["textContent"]


def test_current_kpi_uses_exact_historical_survivors(status_dashboard):
    client, _, _, _ = status_dashboard
    response = client.get("/api/extremeness-pool").get_json()
    assert response["error"] is False
    assert response["mode"] == "historical_filters"
    assert response["target_K"] == 80 and response["pool_ratio"] == 0.8
    assert response["count_method"] == "exact"


def test_old_pool_fingerprint_is_not_shown_as_current_exact_count(status_dashboard):
    client, _, _, pool_path = status_dashboard
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    pool["policy_fingerprint"] = "previous-policy"
    pool_path.write_text(json.dumps(pool), encoding="utf-8")
    status = client.get("/api/historical-filter-policy").get_json()
    assert status["available"] and status["pool"] is None
    response = client.get("/api/extremeness-pool").get_json()
    assert response["error"] and "target_K" not in response


def test_new_draw_marks_existing_policy_stale(status_dashboard):
    client, root, _, _ = status_dashboard
    with sqlite3.connect(root / "data" / "lotto_numbers.db") as conn:
        conn.execute("INSERT INTO lotto_numbers VALUES (1240)")
    status = client.get("/api/historical-filter-policy").get_json()
    assert status["stale"] is True and status["pool_current"] is False
    assert client.get("/api/extremeness-pool").get_json()["error"] is True


def test_missing_policy_does_not_create_files(status_dashboard):
    client, root, policy_path, _ = status_dashboard
    policy_path.unlink()
    before = sorted(str(path) for path in root.rglob("*"))
    status = client.get("/api/historical-filter-policy").get_json()
    assert status["available"] is False and status["reason"] == "not_built"
    assert sorted(str(path) for path in root.rglob("*")) == before


def test_status_exposes_legacy_mode_without_relabeling_it(status_dashboard, monkeypatch):
    client, _, _, _ = status_dashboard
    monkeypatch.setenv("LOTTO_POOL_MODE", "score")
    assert client.get("/api/historical-filter-policy").get_json()["mode"] == "score"


@pytest.mark.parametrize(
    "kind,clauses,expected",
    [
        ("single", [{"feature": "sum", "op": "le", "threshold": 70}], "번호 합계 70 이하"),
        ("single", [{"feature": "odd_count", "op": "eq", "threshold": 6}], "홀수 개수 = 6"),
        ("single", [{"feature": "max_gap", "op": "ge", "threshold": 28}], "최대 번호 간격 28 이상"),
        (
            "interaction",
            [
                {"feature": "odd_count", "op": "eq", "threshold": 6},
                {"feature": "sum", "op": "le", "threshold": 70},
            ],
            "홀수 개수 = 6 그리고 번호 합계 70 이하",
        ),
        (
            "repeat",
            [{"feature": "odd_count", "op": "eq", "threshold": 5}],
            "홀수 개수 = 5 상태가 3회 연속 (직전 2회가 같은 상태일 때)",
        ),
    ],
)
def test_joint_rule_descriptions_preserve_operators_and_opportunity_denominators(
    status_dashboard, kind, clauses, expected
):
    from src.scripts.enhanced_dashboard_v2 import _historical_rule_description

    rule = {
        "kind": kind,
        "clauses": clauses,
        "length": 3,
        "training_occurrences": 1,
        "training_opportunities": 25,
    }
    description = _historical_rule_description(rule)
    assert description == expected + " · 과거 해당 기회 1/25회 (4.000%)"
    assert "—" not in description


def test_joint_policy_status_exposes_search_and_failed_proposals_without_writes(status_dashboard):
    client, root, policy_path, _ = status_dashboard
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy.update(
        version=2,
        strategy="joint_occurrence",
        status="no_validated_advantage",
        rules=[],
        candidates=[
            {
                "kind": "single",
                "feature": "history_max_match",
                "status": "not_selected",
                "clauses": [{"feature": "history_max_match", "op": "ge", "threshold": 5}],
                "training_occurrences": 10,
                "training_opportunities": 800,
            }
        ],
        search={
            "conditions": 95,
            "repeat_conditions": 12,
            "interaction_pairs_examined": 300,
            "interaction_shortlist": 8,
        },
        validation=[
            {
                "name": "common",
                "draws_retained": 195,
                "draws": 200,
                "reference_removal_estimate": 0.02,
                "passed": False,
            }
        ],
    )
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    status = client.get("/api/historical-filter-policy").get_json()
    assert status["available"] is True
    assert status["policy_strategy"] == "joint_occurrence"
    assert status["joint_search"]["conditions"] == 95
    assert status["joint_validation"][0]["draws_retained"] == 195
    assert status["discovery"] == {"generated_pairs": 300, "training_shortlist": 8, "accepted": 0}
    assert status["not_selected_reasons"] == [
        {
            "reason": "not_selected",
            "label": "공동 설정의 검증 기준 미통과",
            "count": 1,
        }
    ]
    after = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert after == before


@pytest.mark.parametrize("confidence,changed", [(None, False), (0.75, False), (None, True)])
def test_calibrated_generation_preserves_nullable_scores_and_policy_seed(status_dashboard, monkeypatch, confidence, changed):
    from src.core import db_manager, pool_prediction_factory, prediction_tracker

    client, _, _, _ = status_dashboard
    tracker = Mock()
    tracker.get_issued_combos.return_value = [[1, 2, 3, 4, 5, 6]]
    tracker.save_predictions.return_value = True
    predictor = Mock()
    predictor.target_K = 7000000
    predictor._historical_policy = {"train_until": 1239, "effective_configuration": {"candidate-selection": "calibrated"}}
    predictor.predict.return_value = [
        {"numbers": list(range(i + 1, i + 7)), "confidence": confidence,
         "source": "HistoricalFilter-Calibrated", "characteristics": {"calibrated_selection": {"train_until": 1239}}}
        for i in range(5)
    ]
    db = SimpleNamespace(get_last_round=Mock(side_effect=[1239, 1240 if changed else 1239]))
    db.get_numbers_by_round = lambda r: (r, "", "2099-01-03")
    monkeypatch.setattr(db_manager, "DatabaseManager", lambda: db)
    monkeypatch.setattr(prediction_tracker, "PredictionTracker", lambda: tracker)
    monkeypatch.setattr(pool_prediction_factory, "get_pool_predictor", Mock(return_value=predictor))
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in {"main", "src.core.integrated_filter_manager"}:
            raise AssertionError("Calibrated dashboard must not import operational main or legacy filters")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    response = client.post("/api/generate-predictions")
    if changed:
        assert response.status_code == 409 and response.get_json()["success"] is False
        tracker.save_predictions.assert_not_called()
        return
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()
    assert payload["success"] is True and payload["round"] == 1240
    assert [item["confidence"] for item in payload["predictions"]] == [confidence] * 5
    predictor.predict.assert_called_once_with(
        num_sets=5, seed=None, ml_signal=None, prior_tickets=[[1, 2, 3, 4, 5, 6]]
    )
    saved = tracker.save_predictions.call_args.kwargs["predictions"]
    assert [item["confidence"] for item in saved] == [confidence] * 5
    assert all(item["characteristics"]["calibrated_selection"]["train_until"] == 1239 for item in saved)


def test_score_generation_stores_characteristics_without_loading_main(status_dashboard, monkeypatch):
    """main 을 불러오면 TensorFlow 까지 따라와, 서버가 켜진 뒤 첫 단추가 수십 초 걸리고 메모리를 약 400MB 더 쓴다."""
    from src.core import db_manager, pool_prediction_factory, prediction_tracker

    client, _, _, _ = status_dashboard
    tracker = Mock()
    tracker.get_issued_combos.return_value, tracker.save_predictions.return_value = [], True
    tickets = [{"numbers": [i, i + 1, 20, 30, 41, 45], "confidence": 0.8, "source": "ExtremePool"} for i in range(1, 10, 2)]
    predictor = SimpleNamespace(target_K=1500000, build_pool=lambda: None, predict=lambda **kwargs: tickets)
    monkeypatch.setattr(db_manager, "DatabaseManager", lambda: SimpleNamespace(
        get_last_round=lambda: 1239, get_numbers_by_round=lambda r: (r, "", "2099-01-03")))
    monkeypatch.setattr(prediction_tracker, "PredictionTracker", lambda: tracker)
    monkeypatch.setattr(pool_prediction_factory, "get_pool_predictor", Mock(return_value=predictor))
    monkeypatch.setattr(pool_prediction_factory, "get_pool_mode", lambda: "score")
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name != "main", "화면 서버가 main 을 불러왔다"
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    response = client.post("/api/generate-predictions")
    assert response.status_code == 200, response.get_json()
    saved = tracker.save_predictions.call_args.kwargs["predictions"]
    assert saved[0]["characteristics"] == {"odd_even_ratio": "3:3", "sum_total": 139, "average": 23.2,
                                           "consecutive_count": 1, "section_distribution": [2, 0, 1, 1, 2]}


@pytest.mark.skipif(shutil.which("node") is None, reason="JavaScript render verification requires Node.js")
def test_cards_and_log_table_display_missing_confidence_without_zero_percent():
    from src.scripts.enhanced_dashboard_v2 import HTML_TEMPLATE_V2

    start = HTML_TEMPLATE_V2.index("function displayWeekPredictions(data)")
    end = HTML_TEMPLATE_V2.index("// 성과/공식통계 비교", start)
    script = """
const elements = {predictionsContent: {}, predictionsSummary: {}, predictionsTitle: {}, logBody: {}, logDetails: {open: true}};
const document = {getElementById: id => elements[id]};
const escapeHtml = value => String(value);
const ballHtml = value => String(value);
const prettySource = value => String(value);
const filterChip = () => '';
const renderInsights = () => {};
""" + HTML_TEMPLATE_V2[start:end] + """
displayWeekPredictions({all_predictions: [{numbers: [1,2,3,4,5,6], confidence: null,
  source: 'HistoricalFilter-Calibrated', date: '2026-09-05', round: 1240}]});
process.stdout.write(JSON.stringify(elements));
"""
    result = subprocess.run([shutil.which("node"), "-e", script], text=True, encoding="utf-8",
                            capture_output=True, check=True, timeout=10)
    elements = json.loads(result.stdout)
    cards = elements["predictionsContent"]["innerHTML"]
    table = elements["logBody"]["innerHTML"]
    assert "미제공" in cards and "미제공" in table
    assert 'class="ring"' not in cards
    assert "0.0%" not in table and "미제공%" not in table
