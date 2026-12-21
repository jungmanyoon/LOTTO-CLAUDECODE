"""공개 서버에서 예측 풀을 미리 계산해 둔다.

서버는 재빌드될 때마다 저장된 계산이 지워진다. 그 직후 예측 버튼을 누르면 정책 학습과
815만 조합 필터를 요청 안에서 다시 하느라 몇 분이 걸려, 사용자는 실패한 것으로 본다.
여기서는 보조 스레드가 계산해 디스크 캐시에 저장하고, 끝나기 전의 요청에는 준비 중이라고 알린다.
"""

import logging
import threading

logger = logging.getLogger(__name__)


def _build_production_pool():
    from src.core.db_manager import DatabaseManager
    from src.core.pool_prediction_factory import get_pool_predictor

    db = DatabaseManager()
    get_pool_predictor(db).build_pool()


class PoolWarmer:
    """회차마다 한 번만 풀을 계산한다. 실패하면 다음 요청 때 다시 시도한다."""

    def __init__(self, build=_build_production_pool):
        self._build = build
        self._lock = threading.Lock()
        self._thread = None
        self._ready_round = None
        self._error = None

    def ensure(self, latest_round):
        """준비됐으면 True. 아니면 계산을 시작해 두고 False(이미 계산 중이면 새로 시작하지 않는다)."""
        with self._lock:
            if self._ready_round == latest_round:
                return True
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, args=(latest_round,), name="pool-warmup", daemon=True
                )
                self._thread.start()
            return False

    @property
    def last_error(self):
        with self._lock:
            return self._error

    def join(self, timeout=None):
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _run(self, latest_round):
        logger.info("[풀 준비] %s회까지의 이력으로 예측 풀 계산 시작", latest_round)
        try:
            self._build()
        except Exception as exc:  # 서버는 계속 떠 있어야 한다. 실패는 상태와 로그로 드러낸다
            logger.exception("[풀 준비] 실패")
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
            return
        with self._lock:
            self._ready_round, self._error = latest_round, None
        logger.info("[풀 준비] %s회 기준 예측 풀 준비 완료", latest_round)


__all__ = ["PoolWarmer"]
