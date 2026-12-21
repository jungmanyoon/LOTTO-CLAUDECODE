"""Validate the draw snapshot immediately before persisting a prediction batch."""

from datetime import datetime, time, timedelta

from src.core.prediction_eligibility import KST


class SalesClosedError(RuntimeError):
    """The next issue cannot be generated until the new draw is available."""


def check_sales_window(db, cutoff, *, now=None):
    """Apply the project's Saturday 20:00 KST rule to the next weekly draw."""
    complete = getattr(db, "has_complete_draw_history", None)
    if complete and not complete(cutoff):
        from src.data_collector import DrawSyncError
        raise DrawSyncError("당첨 이력에 누락된 회차가 있습니다. 수집 완료 후 다시 시도하세요.")
    row = db.get_numbers_by_round(cutoff)
    if not row or row[0] != cutoff:
        raise RuntimeError("예측 기준 회차가 저장되지 않았습니다")
    try:
        next_day = datetime.fromisoformat(str(row[2])).date() + timedelta(days=7)
    except (ValueError, TypeError, IndexError) as exc:
        raise RuntimeError("예측 기준 추첨일 확인 실패") from exc
    if (now or datetime.now(KST)) >= datetime.combine(next_day, time(20), tzinfo=KST):
        raise SalesClosedError("대상 회차 판매 마감 이후입니다. 최신 당첨 결과를 먼저 확인하세요.")


def dispatched_round_is_current(db, dispatched, *, now=None):
    """추첨 감시가 검증해 넘긴 회차가 DB의 최신이고 이력이 완전하며 다음 회차가 판매 중인지 확인한다."""
    try:
        dispatched = int(str(dispatched or "").strip())
    except ValueError:
        return False
    if db.get_last_round() != dispatched:
        return False
    try:
        check_sales_window(db, dispatched, now=now)
    except RuntimeError:
        return False
    return True


def verify_prediction_round(db, cutoff, predictions, policy=None):
    if not predictions or not cutoff or cutoff < 1:
        raise RuntimeError("예측 또는 기준 회차가 없습니다")
    if policy is not None and policy.get("train_until") != cutoff:
        raise RuntimeError("필터 학습 회차와 예측 기준 회차가 다릅니다")
    for prediction in predictions:
        details = prediction.get("characteristics") or {}
        for name in ("calibrated_selection", "historical_filter_policy"):
            record = details.get(name)
            if record is not None and (
                record.get("train_until") != cutoff or record.get("prediction_round", cutoff + 1) != cutoff + 1
            ):
                raise RuntimeError("예측에 기록된 학습 회차 또는 대상 회차가 다릅니다")
    if db.get_last_round() != cutoff:
        raise RuntimeError("예측 중 당첨 회차가 변경되었습니다. 최신 데이터로 다시 생성하세요.")
    check_sales_window(db, cutoff)
    return cutoff + 1
