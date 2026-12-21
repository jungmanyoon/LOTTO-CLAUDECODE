# -*- coding: utf-8 -*-
"""정식 경로에서 다음 회차 예측 5세트를 생성하고 로컬 DB에 누적한다.

보정 모드는 현재 이력으로 학습한 후보 순위와 정책 시드를 사용한다.
기존 점수 모드만 동일 회차의 주간 보조 신호를 재사용할 수 있다.
"""
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')


def _weekly_signal(next_round):
    import json
    import numpy as np

    path = os.path.join(ROOT, 'data', 'ml_signal.json')
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as handle:
            record = json.load(handle)
        if int(record.get('round', -1)) == next_round:
            signal = np.array(record.get('signal'), dtype=np.float64)
            if signal.shape == (45,) and np.isfinite(signal).all():
                return signal
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        logging.warning("[bulk] 주간 보조 신호 생략: %s", exc)
    return None


def main():
    from src.core.db_manager import DatabaseManager
    from src.core.pool_prediction_factory import get_pool_predictor
    from src.core.prediction_tracker import PredictionTracker
    from src.core.prediction_guard import SalesClosedError, check_sales_window, verify_prediction_round

    db = DatabaseManager()
    latest = db.get_last_round()
    next_round = int(latest) + 1
    try:
        check_sales_window(db, latest)
    except SalesClosedError:
        # 토 20:00 이후 새 당첨번호가 DB에 들어오기 전에는 next_round 가 방금 추첨이 끝난 회차다.
        # 매시 예약이 이 시간대에 켜지는 것은 정상이므로 실패가 아니라 건너뜀으로 끝낸다.
        print(f"[bulk] {next_round}회 판매 마감 뒤라 발행하지 않습니다 - 새 당첨번호 반영 후 다음 회차로 발행")
        return

    epp = get_pool_predictor(db)
    epp.build_pool()  # 최신 당첨 이력/정책을 확인한 뒤 동일 입력의 생존 풀 캐시를 재사용한다.

    selection = (getattr(epp, '_historical_policy', None) or {}).get('candidate_selection', {})
    if selection.get('method') == 'calibrated':
        seed = epp._historical_policy['effective_configuration']['auto-seed']
        ml_signal = None
        print(f"[bulk] 보정 후보 순위 적용 ({selection['mode']}, 기준 {latest}회)")
    else:
        seed = int(time.time() * 1000) % 2_000_000
        ml_signal = _weekly_signal(next_round)

    tracker = PredictionTracker()

    # [2026-08-06 전역 커버] 이 회차에 이미 발행한 조합을 읽어 넘긴다.
    # 이전에는 30분마다 새 프로세스가 '백지 상태'로 5장을 뽑아, 배치끼리 같은 영역을
    # 반복해 덮었다(498장 누적 트리플 커버 47.8% = 풀에서 무작위로 뽑는 것보다도 나쁨).
    # 손실의 100%가 배치 사이에서 발생했고 배치 내부는 이미 100%였다.
    # 필요한 상태(predictions.db)는 매 실행 체크아웃/커밋되므로 추가 인프라 비용이 0이다.
    prior = tracker.get_issued_combos(next_round)
    if prior:
        print(f"[bulk] {next_round}회 기발행 {len(prior)}장 중복 제외")

    preds = epp.predict(num_sets=5, seed=seed, ml_signal=ml_signal, prior_tickets=prior)
    if not preds or len(preds) != 5 or len({tuple(sorted(p['numbers'])) for p in preds}) != 5:
        raise RuntimeError("[bulk] 서로 다른 예측 5세트를 확보하지 못했습니다")

    # replace=False + 중복 조합 가드 -> 이미 있는 조합은 스킵, 신규만 누적
    next_round = verify_prediction_round(db, latest, preds, getattr(epp, '_historical_policy', None))
    if not tracker.save_predictions(next_round, preds, replace=False, require_new=True):
        raise RuntimeError(f"[bulk] {next_round}회 예측 저장 실패")

    # 커버 진행 상황을 로그로 남긴다(전역 커버가 실제로 작동하는지 배포 후 확인용).
    try:
        from src.core.diversity_selector import combo_triples
        after = tracker.get_issued_combos(next_round)
        tri = set()
        for c in after:
            tri.update(combo_triples(c))
        eff = len(tri) / (len(after) * 20) if after else 0.0
        print(f"[커버] {next_round}회 누적 {len(after)}장 · 서로 다른 3번호묶음 "
              f"{len(tri):,}/14,190 (효율 {eff:.1%})")
    except Exception as e:
        print(f"[커버] 진행 상황 계산 생략({e})")

    print(f"[bulk] {next_round}회 예측 저장 처리 완료 (seed={seed})")


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    main()
