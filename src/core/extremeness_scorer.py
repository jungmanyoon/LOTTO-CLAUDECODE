"""
극단성 점수 엔진 (ExtremenessScorer)

설계 합의 (2026-05-31, Codex gpt-5.5 + Gemini 3.1-pro + Claude 교차검증):
  - "16개 독립 AND 필터"를 폐기하고, 각 조합에 단일 "극단성 점수(extremeness score)"를
    부여한 뒤 "목표 풀 크기 K"가 되도록 점수 상위(가장 극단적)부터 제거하는 단일 컷오프로
    제어한다. -> AND 누적 과필터링(1-(1-p)^16) 문제가 원천 소멸하고, 풀 크기가 직접·단조 제어됨.

극단성 점수 = 마할라노비스 거리(연속 극단) + 비모수 꼬리 페널티(이산 희귀 극단)
  score(x) = d2_mahalanobis(x) + sum_k w_k * penalty_k(x)
    - d2 = (x - mu)^T Sigma^-1 (x - mu)
        : 역사적 당첨번호의 평균/공분산 기준. 차원 간 상관(sum vs average 등)을 Sigma^-1이
          자동 보정하여 중복 가중을 방지.
    - penalty_k = -log((count_k + alpha) / (N + alpha * bins))
        : 역사적으로 거의 안 나온(0~1회) 이산 패턴(최장연속, 동일끝자리수, 구간몰림 등)에
          큰 페널티. 가우시안 가정의 마할라노비스가 놓치는 이산 극단을 상보적으로 포착.

핵심 전략(사용자 확정): "역사상 출현율 극히 낮은 극단 패턴을 최대한 많이 제거 -> 남은 풀에서
다양성 예측". 통과율은 강제 제약이 아니라 참고 지표(coverage).

사용 예:
  scorer = ExtremenessScorer(db)
  scorer.fit_until(round_num=1226)            # 1226회까지 당첨번호로 분포 학습
  combos = ExtremenessScorer.all_combinations()  # (8145060, 6) int8
  scores = scorer.score(combos)                # (8145060,) float32
  pool_idx = scorer.select_pool(scores, target_size=300_000)  # 가장 덜 극단인 30만
"""
import logging
import math
from functools import cached_property
from typing import Optional

import numpy as np

TOTAL_COMBINATIONS = 8_145_060  # C(45, 6)
PRIMES_1_45 = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43}
# 조합을 이만큼씩 나눠 계산한다(결과는 같다). 중간 배열이 작아야 CPU 캐시에 들어가고, 윈도우에서 메모리를 돌려주고
# 다시 받는 시간이 들지 않는다.
CHUNK = 4_096


def bit_mask(test) -> int:
    """조건에 맞는 번호 n 마다 n 번째 비트를 켠 정수."""
    return sum(1 << n for n in range(1, 46) if test(n))


ODD = bit_mask(lambda n: n % 2)
LOW = bit_mask(lambda n: n <= 22)
PRIME = bit_mask(lambda n: n in PRIMES_1_45)
LAST_DIGITS = [bit_mask(lambda n: n % 10 == digit) for digit in range(10)]
SECTIONS = [bit_mask(lambda n: (n - 1) // 10 == section) for section in range(5)]
_ONES = np.unpackbits(np.arange(1 << 16, dtype=np.uint16)[:, None].view(np.uint8), axis=1).sum(axis=1, dtype=np.uint8)


def _count_bits_by_table(words: np.ndarray) -> np.ndarray:
    """정수마다 켜진 비트의 개수 (uint8). 몇 차원이든 된다."""
    return _ONES[np.ascontiguousarray(words)[..., None].view(np.uint16)].sum(axis=-1, dtype=np.uint8)


count_bits = getattr(np, 'bitwise_count', _count_bits_by_table)  # numpy 2.0 부터 있다


class Tickets:
    """조합 (M,6) 한 묶음에서 여러 특징이 함께 쓰는 중간값. 한 번만 계산한다.

    덧셈과 비교는 float32 로 한다. 작은 정수는 정확히 나타나고, numpy 는 정수보다 float32 를 빨리 계산한다.
    """

    def __init__(self, combos: np.ndarray):
        columns = combos.T.astype(np.int64, order='C')
        if (columns[1:] <= columns[:-1]).any():
            columns.sort(axis=0)
            if (columns[1:] == columns[:-1]).any():
                raise ValueError("한 조합에 같은 번호가 두 번 있습니다")
        if columns.shape[1] and (columns[0].min() < 1 or columns[5].max() > 45):
            raise ValueError("번호는 1~45 여야 합니다")
        self.columns = columns  # 오름차순 자리별 번호 (6,M)
        self.bits = 1 << columns[0]  # 든 번호의 비트를 켠 정수 (M,)
        for column in columns[1:]:
            self.bits |= 1 << column
        self.numbers = columns.astype(np.float32)

    def count(self, mask: int) -> np.ndarray:
        """mask 에 든 번호의 개수."""
        return count_bits(self.bits & mask)

    def most(self, masks) -> np.ndarray:
        """여러 묶음 가운데 번호가 가장 많이 든 묶음의 개수."""
        return np.array([self.count(mask) for mask in masks]).max(axis=0)

    @cached_property
    def gaps(self) -> np.ndarray:
        """이웃 번호의 간격 (5,M)."""
        return self.numbers[1:] - self.numbers[:-1]

    @cached_property
    def total(self) -> np.ndarray:
        return self.numbers.sum(axis=0)

    @cached_property
    def odd_count(self) -> np.ndarray:
        return self.count(ODD)

    @cached_property
    def sections(self) -> np.ndarray:
        """다섯 구간마다 든 번호의 개수 (5,M)."""
        return np.array([self.count(mask) for mask in SECTIONS])

    def distinct_last_digits(self) -> np.ndarray:
        """십의 자리를 지워 한 자리로 겹친 뒤 센다."""
        bits = self.bits
        for tens in (40, 20, 10):
            bits = bits | bits >> tens
        return count_bits(bits & 1023)

    def ac_value(self) -> np.ndarray:
        """서로 다른 번호 차이의 개수 - 5.

        비트를 각 번호만큼 내리면 그 번호와의 차이가 켜진다. 자기 자신과의 차이 0 도 켜지므로 6 을 뺀다.
        """
        differences = self.bits >> self.columns[0]
        for column in self.columns[1:5]:
            differences |= self.bits >> column
        return count_bits(differences) - np.uint8(6)

    def max_consecutive(self) -> np.ndarray:
        """1씩 이어지는 번호의 최장 길이."""
        best = current = np.ones(len(self.bits), dtype=np.uint8)
        for follows in self.gaps == 1:
            current = current * follows.view(np.uint8) + np.uint8(1)
            best = np.maximum(best, current)
        return best


class ExtremenessScorer:
    """단일 극단성 점수 기반 풀 제어 엔진."""

    # 전체 조합 배열 캐시 (클래스 레벨).
    # all_combinations()는 params와 무관한 순수 상수 배열(8.14M x 6 int8 ~49MB)이므로
    # 최초 1회만 생성하고 이후 재사용한다. PoolOptimizer가 trial마다 호출하던
    # np.fromiter 전수 재생성(+GC 압박)을 제거한다. (결과 배열 동일성 보장: 동일 입력->동일 출력)
    _ALL_COMBINATIONS_CACHE: Optional[np.ndarray] = None

    # 마할라노비스에 쓰는 연속/순서형 특징 (완전상관 변수는 하나만: average는 sum과 100% 상관 -> 제외)
    CONTINUOUS_FEATURES = [
        'sum', 'std', 'max_gap', 'range', 'odd_count',
        'low_count', 'ac_value', 'prime_count', 'distinct_last_digits',
    ]
    # 비모수 꼬리 페널티에 쓰는 이산 차원 (역사적 희귀 극단 포착)
    PENALTY_DIMS = [
        'max_consecutive',       # 최장 연속 길이 (1~6)
        'odd_count',             # 홀수 개수 (0~6)
        'max_same_last_digit',   # 동일 끝자리 최대 개수 (1~6)
        'max_section_occupancy', # 십구간(5분할) 최대 점유 (1~6)
    ]

    def __init__(self, db_manager, alpha: float = 0.5, penalty_weights: Optional[dict] = None):
        self.db = db_manager
        self.alpha = alpha  # 라플라스 평활 상수
        self.penalty_weights = penalty_weights or {d: 1.0 for d in self.PENALTY_DIMS}
        self.logger = logging.getLogger(__name__)

        self.mu = None
        self.cov_inv = None
        self._penalty_tables = {}  # dim -> {value: penalty}
        self._feature_scale = None  # PoolOptimizer가 주입하는 가중 마할라노비스 스케일 (D,)
        self._fitted = False

    # ------------------------------------------------------------------
    # 조합 생성 / 특징 추출 (벡터화)
    # ------------------------------------------------------------------
    @classmethod
    def all_combinations(cls) -> np.ndarray:
        """전체 C(45,6) 조합을 (8145060, 6) int8 배열로 생성 (오름차순).

        params 무관 상수 배열이므로 클래스 레벨 캐시에 1회 생성 후 재사용한다.
        반환 배열은 읽기 전용(writeable=False)으로 표시하여 캐시 오염을 방지한다
        (score() 등은 내부에서 복사해 쓰므로 원본을 변형하지 않음).
        """
        if cls._ALL_COMBINATIONS_CACHE is None:
            arr = np.arange(1, 46, dtype=np.int8)[:, None]
            for size in range(2, 7):
                # 첫 번호 n 뒤에는 n 보다 큰 번호로 시작하는 조합이 온다. 사전순이라 이어진 뒷부분이다.
                longer, start = np.empty((math.comb(45, size), size), dtype=np.int8), 0
                for n in range(1, 46):
                    tail = arr[np.searchsorted(arr[:, 0], n, side='right'):]
                    part = longer[start:start + len(tail)]
                    part[:, 0] = n
                    for place in range(1, size):
                        part[:, place] = tail[:, place - 1]
                    start += len(tail)
                arr = longer
            arr.setflags(write=False)  # 캐시 무결성 보호 (호출자 우발 변형 차단)
            cls._ALL_COMBINATIONS_CACHE = arr
        return cls._ALL_COMBINATIONS_CACHE

    @staticmethod
    def _to_array(combos) -> np.ndarray:
        """리스트/문자열 조합을 정렬된 (M,6) int 배열로 변환."""
        if isinstance(combos, np.ndarray):
            arr = combos.astype(np.int16)
        else:
            rows = []
            for c in combos:
                if isinstance(c, str):
                    rows.append([int(x) for x in c.split(',')])
                else:
                    rows.append(list(c))
            arr = np.array(rows, dtype=np.int16)
        if (arr[:, 1:] < arr[:, :-1]).any():
            arr.sort(axis=1)
        return arr

    @classmethod
    def _continuous_features(cls, combos: np.ndarray) -> np.ndarray:
        """(M,6) -> (M, D) 연속 특징 행렬 (float32). CONTINUOUS_FEATURES 순서."""
        return np.ascontiguousarray(cls._continuous(Tickets(combos)))

    @staticmethod
    def _continuous(tickets: Tickets) -> np.ndarray:
        """_continuous_features 와 값은 같고, 거리 계산이 빠르도록 특징마다 한 줄로 이어진 배열."""
        F = np.empty((9, len(tickets.bits)), dtype=np.float32)
        F[0] = tickets.total
        # 끝자리가 np.std(axis=1) 과 같도록 앞 번호부터 더한다.
        spread = tickets.numbers - tickets.total / 6
        spread *= spread
        F[1] = np.sqrt(spread.sum(axis=0) / 6)
        F[2] = tickets.gaps.max(axis=0)
        F[3] = tickets.numbers[5] - tickets.numbers[0]
        F[4] = tickets.odd_count
        F[5] = tickets.count(LOW)
        F[6] = tickets.ac_value()
        F[7] = tickets.count(PRIME)
        F[8] = tickets.distinct_last_digits()
        return F.T

    @classmethod
    def _discrete_values(cls, combos: np.ndarray) -> dict:
        """페널티용 이산 차원 값들 -> {dim: (M,) int 배열}."""
        return cls._discrete(Tickets(combos))

    @staticmethod
    def _discrete(tickets: Tickets) -> dict:
        return {name: values.astype(np.int16) for name, values in {
            'max_consecutive': tickets.max_consecutive(),
            'odd_count': tickets.odd_count,
            'max_same_last_digit': tickets.most(LAST_DIGITS),
            'max_section_occupancy': tickets.sections.max(axis=0),
        }.items()}

    # ------------------------------------------------------------------
    # 학습 (역사적 당첨번호 분포)
    # ------------------------------------------------------------------
    def _winning_arrays_until(self, round_num: Optional[int]) -> np.ndarray:
        """round_num 이하(또는 전체) 당첨번호를 (N,6) 배열로 반환."""
        rows = []
        for r, numbers_str, _date in self.db.get_all_numbers():
            if round_num is not None and r > round_num:
                continue
            rows.append(sorted(int(x) for x in numbers_str.split(',')))
        return np.array(rows, dtype=np.int16)

    def fit(self, winning: np.ndarray):
        """당첨번호 배열 (N,6)로 mu/Sigma^-1 및 페널티 테이블 학습."""
        winning = self._to_array(winning)
        N = winning.shape[0]

        F = self._continuous_features(winning)
        self.mu = F.mean(axis=0)
        cov = np.cov(F, rowvar=False)
        # 특이행렬 방지: 의사역행렬 + 미세 정칙화
        cov = cov + np.eye(cov.shape[0], dtype=cov.dtype) * 1e-6
        self.cov_inv = np.linalg.pinv(cov).astype(np.float32)

        # 페널티 테이블: dim 값별 -log 평활빈도
        disc = self._discrete_values(winning)
        self._penalty_tables = {}
        for dim in self.PENALTY_DIMS:
            vals = disc[dim]
            max_v = int(vals.max()) if len(vals) else 6
            bins = max(max_v + 1, 7)
            counts = np.bincount(vals, minlength=bins).astype(np.float64)
            # 가능한 모든 값(0..6 등)에 대해 평활 빈도 -> 페널티
            table = {}
            for v in range(bins):
                cnt = counts[v] if v < len(counts) else 0
                p = (cnt + self.alpha) / (N + self.alpha * bins)
                table[v] = -math.log(p)
            self._penalty_tables[dim] = table

        self._fitted = True
        self.logger.info(f"[ExtremenessScorer] fit 완료: N={N}, 특징={len(self.CONTINUOUS_FEATURES)}, "
                         f"페널티차원={len(self.PENALTY_DIMS)}")
        return self

    def fit_until(self, round_num: Optional[int] = None):
        """round_num 이하 당첨번호로 학습 (None이면 전체)."""
        return self.fit(self._winning_arrays_until(round_num))

    # ------------------------------------------------------------------
    # 채점
    # ------------------------------------------------------------------
    def mahalanobis2(self, F: np.ndarray) -> np.ndarray:
        # 특징마다 한 줄로 이어 놓으면 더하는 순서는 'ij,jk,ik->i' 와 같고(끝자리까지 같다) 6배쯤 빠르다.
        d = np.ascontiguousarray((F - self.mu).T)
        return np.einsum('ji,jk,ki->i', d, self.cov_inv, d).astype(np.float32)

    def _penalty_one_dim(self, dim: str, vals: np.ndarray) -> np.ndarray:
        """단일 페널티 차원 기여분 (가중치 적용 전 w*pen 그대로). penalty()/score()와
        동일한 수식/순서/dtype을 보장하기 위한 내부 단일소스.

        주의: w==0이면 0 배열을 반환한다. penalty()의 `continue`(아예 더하지 않음)와
        수치적으로 완전히 동일하다(0을 더하는 것과 더하지 않는 것은 같음)."""
        w = self.penalty_weights.get(dim, 1.0)
        if w == 0:
            return np.zeros(len(vals), dtype=np.float32)
        table = self._penalty_tables[dim]
        default = max(table.values())  # 미관측 값은 최대 페널티
        # 번호가 여섯 개라 값은 0~6 이다. 색인을 intp 로 바꿔 넘기면 표를 두 배쯤 빨리 찾는다.
        return (w * np.array([table.get(v, default) for v in range(7)], dtype=np.float32))[vals.astype(np.intp)]

    def penalty(self, combos: np.ndarray) -> np.ndarray:
        disc = self._discrete_values(combos)
        out = np.zeros(combos.shape[0], dtype=np.float32)
        for dim in self.PENALTY_DIMS:
            # _penalty_one_dim은 w==0이면 0 배열을 반환하므로 누적 결과 불변.
            out += self._penalty_one_dim(dim, disc[dim])
        return out

    def _score_chunks(self, combos, chunk_size: int):
        """조합을 나눠 채점한다. (구간, 거리^2, 이산 특징, 차원별 페널티, 점수)를 차례로 낸다.

        점수는 float32 로 페널티를 PENALTY_DIMS 순서로 더한 뒤 거리^2 에 더한다(순서가 바뀌면 끝자리가 달라진다).
        """
        if not self._fitted:
            raise RuntimeError("fit() 먼저 호출 필요")
        if not isinstance(combos, np.ndarray):
            combos = self._to_array(combos)
        for start in range(0, len(combos), chunk_size):
            part = slice(start, start + chunk_size)
            tickets = Tickets(combos[part])
            distance = self.mahalanobis2(self._continuous(tickets))
            values = self._discrete(tickets)
            penalties = {dim: self._penalty_one_dim(dim, values[dim]) for dim in self.PENALTY_DIMS}
            yield part, distance, values, penalties, distance + sum(penalties.values())

    def score(self, combos, chunk_size: int = CHUNK) -> np.ndarray:
        """조합 점수 (높을수록 극단 -> 우선 제거). 대량은 청크 처리."""
        out = np.empty(len(combos), dtype=np.float32)
        for part, _, _, _, total in self._score_chunks(combos, chunk_size):
            out[part] = total
        return out

    def score_components(self, combos, chunk_size: int = CHUNK) -> dict:
        """score()와 '완전히 동일한 수식/순서/dtype'으로 점수를 계산하되, 성분별로 분해해
        반환한다(진단/로그 전용). total은 score()와 비트 단위로 동일하다.

        반환 dict:
          {
            'total': (M,) float32,                      # = mahalanobis2 + sum(penalty 차원)
            'mahalanobis2': (M,) float32,
            'pen_max_consecutive': (M,) float32,        # 가중치 적용 후 기여분 (w*penalty)
            'pen_odd_count': (M,) float32,
            'pen_max_same_last_digit': (M,) float32,
            'pen_max_section_occupancy': (M,) float32,
            'features': {                               # 직관 라벨용 이산 특징 (M,) int16
                'max_consecutive', 'odd_count',
                'max_same_last_digit', 'max_section_occupancy'
            }
          }

        동일성 보장: score()와 이 함수는 같은 _score_chunks 를 쓴다."""
        total, maha = np.empty(len(combos), dtype=np.float32), np.empty(len(combos), dtype=np.float32)
        pen_parts = {dim: np.empty(len(combos), dtype=np.float32) for dim in self.PENALTY_DIMS}
        feat_parts = {dim: np.empty(len(combos), dtype=np.int16) for dim in self.PENALTY_DIMS}
        for part, distance, values, penalties, score in self._score_chunks(combos, chunk_size):
            total[part], maha[part] = score, distance
            for dim in self.PENALTY_DIMS:
                pen_parts[dim][part], feat_parts[dim][part] = penalties[dim], values[dim]
        return {
            'total': total,
            'mahalanobis2': maha,
            **{f'pen_{dim}': pen_parts[dim] for dim in self.PENALTY_DIMS},
            'features': feat_parts,
        }

    # ------------------------------------------------------------------
    # 풀 선택 / 커버리지
    # ------------------------------------------------------------------
    @staticmethod
    def cutoff_for_size(scores: np.ndarray, target_size: int) -> float:
        """목표 풀 크기 K에 해당하는 점수 컷오프 (이 값 이하를 유지)."""
        target_size = min(max(target_size, 1), len(scores))
        # K번째로 작은 점수 = 컷오프
        return float(np.partition(scores, target_size - 1)[target_size - 1])

    @staticmethod
    def select_pool(scores: np.ndarray, target_size: int) -> np.ndarray:
        """가장 덜 극단적인 target_size개의 인덱스 반환."""
        target_size = min(max(target_size, 1), len(scores))
        idx = np.argpartition(scores, target_size - 1)[:target_size]
        return idx

    # [코드리뷰 2026-06-27 P3] coverage(holdout, cutoff) 제거: 레포 전체 호출처 0건의 죽은 public
    # 메서드였고, (s<=cutoff).mean() 산식이 실제 풀(select_pool=정확히 K개)과 동점(tie) 구간에서
    # 불일치(커버리지 과대평가)했다. 운영 커버리지/풀비율은 extremeness_threshold_selector·
    # pool_optimizer가 동점 견고한 별도 재계산((scores<=cutoff).mean())으로 이미 처리한다.
