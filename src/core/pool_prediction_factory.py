"""Shared production choice of pool-building strategy."""

import os


def get_pool_mode() -> str:
    """Default to separate historical filters; require explicit legacy selection."""
    mode = os.environ.get("LOTTO_POOL_MODE", "historical_filters").strip().lower()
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
