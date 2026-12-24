"""운영 예측 풀을 만드는 방식을 한곳에서 고른다(main, 매시 발행, 대시보드 공용)."""

import os


def get_pool_mode() -> str:
    """기본은 score 다. 815만 조합에서 역대 1등에 안 나온 모습을 가진 조합을 지운다(rare_patterns.py).

    [2026-12-22 사용자 결정] historical_filters 는 자동 조정이 제거량을 목표로 삼지 않아 1~15%만
    제거했다. 사용자 목표는 "출현율 낮은 패턴을 최대한 많이 제거"이므로 점수 방식을 기본으로 되돌렸다.
    historical_filters 는 LOTTO_POOL_MODE 로 명시할 때만 쓴다.
    """
    mode = os.environ.get("LOTTO_POOL_MODE", "score").strip().lower()
    if mode not in {"historical_filters", "score"}:
        raise ValueError("LOTTO_POOL_MODE must be historical_filters or score")
    return mode


def removes_rare_patterns() -> bool:
    """드문 모습만 지우는 기본 방식이면 True. 환경변수로 예전 점수 방식이나 이력 필터를 골랐으면 False."""
    if get_pool_mode() != "score":
        return False
    from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor

    return ExtremenessPoolPredictor.resolve_method() == "rare"


def refresh_amount(db_manager):
    """새 회차가 들어왔으면 얼마나 지울지를 다시 정한다. 모습마다 긋는 선의 세기거나, 예전 점수 방식의 후보 수다."""
    if removes_rare_patterns():
        from src.core import rare_patterns

        return rare_patterns.refresh(db_manager)
    from src.core import extremeness_threshold_selector as selector

    policy = selector.load_policy()
    if policy and policy.get("round") == db_manager.get_latest_round():
        return policy
    return selector.refresh_policy(db_manager)


def get_pool_predictor(db_manager, **kwargs):
    """Construct the production predictor with unchanged constructor arguments."""
    if get_pool_mode() == "historical_filters":
        from src.core.historical_pool_predictor import HistoricalPoolPredictor

        return HistoricalPoolPredictor(db_manager, **kwargs)
    from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor

    return ExtremenessPoolPredictor(db_manager, **kwargs)
