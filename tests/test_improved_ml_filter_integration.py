#!/usr/bin/env python3
"""
개선된 ML-필터 통합 테스트
- ML 예측의 필터 완화 적용 확인
- 유사 조합 찾기 기능 테스트
- 백테스팅 필터링 풀 포함률 측정
"""
import logging
import sys
import os
import random
import tempfile
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

# 프로젝트 루트 경로 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.db_manager import DatabaseManager
from src.core.filter_manager import FilterManager
from src.ml.lstm_predictor import LSTMPredictor
from src.ml.ensemble_predictor import EnsemblePredictor
from src.backtesting.optimized_backtesting_framework import OptimizedBacktestingFramework
from src.core.performance_stats_manager import PerformanceStatsManager
from src.monitoring.ensemble_monitor import EnsemblePerformanceMonitor

# main.py에서 개선된 함수 import
# (extract_combination_features/calculate_similarity_score/find_similar_combinations는
#  활성 예측경로 미사용 죽은 코드로 제거됨 - orchestration-1)
from main import (
    generate_final_predictions_enhanced as generate_final_predictions,
)

# 로깅 설정 (테스트는 콘솔만 사용 - 프로젝트 logs/ 디렉토리를 오염시키지 않도록 FileHandler 제거.
# CLAUDE.md: 테스트 산출물은 logs/에 만들지 않는다)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)


def test_relaxed_filter_for_ml():
    """ML 예측에 대한 완화된 필터 테스트"""
    print("\n[테스트 3] ML 예측용 완화된 필터 테스트")
    print("=" * 50)
    
    db_manager = DatabaseManager()
    filter_manager = FilterManager(db_manager)
    
    # 가상의 ML 예측 생성
    ml_predictions = {
        'lstm': [
            {'numbers': [1, 2, 3, 44, 45, 6], 'confidence': 0.8},  # 극단적인 조합
            {'numbers': [10, 20, 30, 5, 15, 25], 'confidence': 0.7}
        ],
        'ensemble': [
            {'numbers': [7, 14, 21, 28, 35, 42], 'confidence': 0.75}  # 7의 배수
        ]
    }
    
    # 완화된 필터 적용 (ML 우선 모드)
    final_preds_relaxed = generate_final_predictions(
        db_manager,
        filter_manager,
        ml_predictions,
        num_sets=5,
        use_ml_priority_mode=True
    )

    # 엄격한 필터 적용 (ML 우선 모드 비활성화)
    final_preds_strict = generate_final_predictions(
        db_manager,
        filter_manager,
        ml_predictions,
        num_sets=5,
        use_ml_priority_mode=False
    )
    
    print(f"완화된 필터 결과: {len(final_preds_relaxed)}개")
    for i, pred in enumerate(final_preds_relaxed, 1):
        print(f"  {i}. {pred['numbers']} (출처: {pred['source']})")
    
    print(f"\n엄격한 필터 결과: {len(final_preds_strict)}개")
    for i, pred in enumerate(final_preds_strict, 1):
        print(f"  {i}. {pred['numbers']} (출처: {pred['source']})")
    
    # 완화된 필터가 더 많은 ML 예측을 통과시켜야 함
    ml_count_relaxed = sum(1 for p in final_preds_relaxed if 'ML' in p['source'])
    ml_count_strict = sum(1 for p in final_preds_strict if 'ML' in p['source'])
    
    print(f"\nML 예측 통과 수:")
    print(f"  - 완화 필터: {ml_count_relaxed}개")
    print(f"  - 엄격 필터: {ml_count_strict}개")
    
    if ml_count_relaxed >= ml_count_strict:
        print("[O] 완화된 필터가 더 많은 ML 예측 통과")
    else:
        print("[X] 완화된 필터 효과 없음")
    
    return True


def test_backtesting_with_filtered_pool(tmp_path, monkeypatch):
    """백테스팅에서 필터링 풀 포함률 측정 테스트"""
    print("\n[테스트 5] 백테스팅 필터링 풀 포함률 측정")
    print("=" * 50)
    
    db_manager = DatabaseManager()
    
    # Redirect the constructor as well as the write. Even an empty stats DB
    # would otherwise be created in the application's data directory.
    stats = PerformanceStatsManager(str(tmp_path / "data" / "performance_stats.db"))
    with patch("src.backtesting.optimized_backtesting_framework.PerformanceStatsManager", return_value=stats):
        backtest = OptimizedBacktestingFramework(db_manager, enable_fractal=False)
    assert backtest.db_manager is db_manager
    assert backtest.performance_stats_manager is stats
    
    # 최근 10회차 백테스팅
    latest_round = db_manager.get_last_round()
    start_round = max(1, latest_round - 10)
    end_round = latest_round - 1
    
    print(f"백테스팅 범위: {start_round}회차 ~ {end_round}회차")
    
    monkeypatch.setattr(backtest, "state_file", str(tmp_path / "state.json"))
    monkeypatch.setattr(backtest.model_cache, "cache_dir", str(tmp_path))
    (tmp_path / "results").mkdir()
    monitor_file = tmp_path / "results" / "ensemble_performance.json"
    monitor = EnsemblePerformanceMonitor(monitor_file)
    monkeypatch.setattr(
        "src.backtesting.optimized_backtesting_framework.get_ensemble_monitor", lambda: monitor
    )
    save_json = backtest._save_backtest_results

    def save_in_scratch(results):
        # The synchronous writer uses a path relative to the working directory.
        with monkeypatch.context() as sink:
            sink.chdir(tmp_path)
            save_json(results)

    monkeypatch.setattr(backtest, "_save_backtest_results", save_in_scratch)
    results = backtest.run_backtest(start_round, end_round, window_size=50)
    assert not results.get('cancelled')
    assert [row['round'] for row in results['predictions']] == list(range(start_round, end_round + 1))
    for row in results['predictions']:
        assert not row.get('incomplete_models') and not row.get('error')
        assert row['train_range'][1] < row['round']
        validation = row["filter_validation"]
        assert validation and set(validation) == set(row["predictions"])
        for model, picks in row["predictions"].items():
            assert picks and [item["prediction"] for item in validation[model]["validations"]] == picks
        assert 0 <= row['filtered_pool_inclusion_rate'] <= 100
    report, = (tmp_path / "results").glob("backtest_results_optimized_*.json")
    saved = json.loads(report.read_text(encoding="utf8"))
    assert [row["round"] for row in saved["predictions"]] == list(range(start_round, end_round + 1))
    ensemble_count = sum(len(row["predictions"]["ensemble"]) for row in results["predictions"])
    assert monitor.statistics["total_predictions"] == ensemble_count
    if ensemble_count >= monitor._flush_interval:
        assert json.loads(monitor_file.read_text(encoding="utf8"))["statistics"]["total_predictions"] == (
            ensemble_count - ensemble_count % monitor._flush_interval
        )
    with closing(sqlite3.connect(stats.db_path)) as conn:
        assert conn.execute("SELECT test_start_round, test_end_round FROM backtest_sessions").fetchall() == [
            (start_round, end_round)
        ]
    
    # 필터링 풀 포함률 확인
    if 'predictions' in results and results['predictions']:
        total_pool_rate = 0
        count = 0
        
        for pred_result in results['predictions']:
            if 'filtered_pool_inclusion_rate' in pred_result:
                pool_rate = pred_result['filtered_pool_inclusion_rate']
                total_pool_rate += pool_rate
                count += 1
                print(f"  회차 {pred_result['round']}: 필터링 풀 포함률 {pool_rate:.1f}%")
        
        if count > 0:
            avg_pool_rate = total_pool_rate / count
            print(f"\n평균 필터링 풀 포함률: {avg_pool_rate:.1f}%")
            
            if avg_pool_rate < 20:
                print("[!] ML 예측이 필터링 풀과 맞지 않음 - 개선 필요")
            else:
                print("[O] 필터링 풀 포함률 측정 완료")
    


def test_ensemble_monitor_restart_and_retry(tmp_path):
    import numpy as np

    path = tmp_path / "ensemble.json"
    monitor = EnsemblePerformanceMonitor(path)
    pick = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    actual = np.array([1, 2, 11, 12, 13, 14], dtype=np.int32)
    for i in range(50):
        monitor.record_prediction(pick, actual, np.int64(i + 1))
    original = path.read_bytes()
    assert json.loads(original)["statistics"]["match_distribution"]["2"] == 50
    restored = EnsemblePerformanceMonitor(path)
    assert restored.statistics["match_distribution"][2] == 50
    restored._flush_interval = 1
    with patch("src.monitoring.ensemble_monitor.os.replace", side_effect=PermissionError("busy")):
        restored.record_prediction(pick, actual, 51)
    assert path.read_bytes() == original
    assert restored._records_since_flush == 1
    restored.record_prediction(pick, actual, 52)
    after = EnsemblePerformanceMonitor(path)
    assert after.statistics["match_distribution"][2] == after.statistics["total_predictions"] == 52
    assert after.performance_history[-1]["prediction"] == pick.tolist()
    assert not path.with_suffix(".json.tmp").exists()


def _run_filtered_pool_standalone():
    from pytest import MonkeyPatch

    with tempfile.TemporaryDirectory(prefix="filtered-pool-test-") as scratch, MonkeyPatch.context() as changes:
        test_backtesting_with_filtered_pool(Path(scratch), changes)
    return True


def run_all_tests():
    """모든 테스트 실행"""
    print("\n" + "=" * 60)
    print("ML-필터 통합 개선 테스트 시작")
    print("=" * 60)
    
    tests = [
        ("ML용 완화된 필터", test_relaxed_filter_for_ml),
        ("백테스팅 필터링 풀", _run_filtered_pool_standalone),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"\n[X] {test_name} 실패: {e}")
            results.append((test_name, False))
    
    # 결과 요약
    print("\n" + "=" * 60)
    print("테스트 결과 요약")
    print("=" * 60)
    
    total = len(results)
    passed = sum(1 for _, success in results if success)
    
    for test_name, success in results:
        status = "[O]" if success else "[X]"
        print(f"{status} {test_name}")
    
    print(f"\n통과: {passed}/{total} ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("\n✅ 모든 테스트 통과!")
    else:
        print(f"\n⚠️ 일부 테스트 실패 ({total - passed}개)")


if __name__ == "__main__":
    run_all_tests()
