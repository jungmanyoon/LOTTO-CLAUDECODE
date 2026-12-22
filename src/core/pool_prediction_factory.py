"""운영 예측 풀을 만드는 방식을 한곳에서 고른다(main, 매시 발행, 대시보드 공용)."""

import os


def get_pool_mode() -> str:
    """기본은 극단성 점수 방식이다(815만 중 극단 조합을 제거하고 150만 개만 남긴다).

    [2026-12-22 사용자 결정] historical_filters 는 자동 조정이 제거량을 목표로 삼지 않아 1~15%만
    제거했다. 사용자 목표는 "출현율 낮은 패턴을 최대한 많이 제거"이므로 점수 방식을 기본으로 되돌렸다.
    historical_filters 는 LOTTO_POOL_MODE 로 명시할 때만 쓴다.
    """
    mode = os.environ.get("LOTTO_POOL_MODE", "score").strip().lower()
    if mode not in {"historical_filters", "score"}:
        raise ValueError("LOTTO_POOL_MODE must be historical_filters or score")
    return mode


def get_pool_predictor(db_manager, **kwargs):
    """Construct the production predictor with unchanged constructor arguments."""
    if get_pool_mode() == "historical_filters":
        from src.core.historical_pool_predictor import HistoricalPoolPredictor

        return HistoricalPoolPredictor(db_manager, **kwargs)
    from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor

    return ExtremenessPoolPredictor(db_manager, **kwargs)
