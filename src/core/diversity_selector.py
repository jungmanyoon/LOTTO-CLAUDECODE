"""
표 고르기 (widest, DiversitySelector) + 빈도 분석

운영 발행(ExtremenessPoolPredictor.predict)은 widest 로 고른다. 이미 낸 표가 덮지 못한 추첨(번호 4개 이상 같은 것)을
가장 많이 새로 덮는 표를 한 장씩, 고른 표끼리 번호가 겹치지 않게 고른다. 아래 DiversitySelector 는 2026-12-24 전의
고르기이고, 되돌린 방식(automatic_thresholds.py)과 지난 실험 도구가 쓴다.

NOTE (모듈 구분): 동명의 `src/utils/diversity_selector.py`(Farthest-Point Sampling, Hamming
거리 기반)와는 다른 구현이다. 이 `core` 버전은 가중 번호 커버리지를 사용하는 휴리스틱이며,
일부 과거 실험의 "3개+ 맞추기" 차이만으로 미래 당첨확률 우위를 보장하지 않는다. utils 버전은 구 ML-우선 경로(main.py:1521)의
폴백 보충용으로 잔존한다. 두 모듈은 import 경로가 달라 충돌하지 않는다.

설계 합의 (2026-05-31, Codex gpt-5.5 + Gemini 3.1-pro + Claude):
  - 풀 축소(극단 제거)만으로는 hold-out Lift~1.0 (당첨확률 향상 한계 명확).
  - 번호/트리플 커버리지는 분산 지표이며 실제 당첨 사건의 합집합 확률과 다르다.
  - 품질·겹침 패널티·추가 제약·후보 샘플링이 있으므로 표준 최대 커버리지의 63% 보장은 적용되지 않는다.

목적함수 (5장 집합 T):
  maximize  λ1*unique_coverage(T) + λ2*weighted_coverage(T) + λ3*Σ quality
            - λ4*pairwise_overlap_penalty(T)

제약 (Codex/Gemini 공통 권고):
  - 5장 전체 unique 번호 27~30개
  - 티켓 간 pairwise overlap <= 1
  - 한 번호 최대 반복 2회 (강한 번호만)

빈도 분석 (번호 가중치 w_n, n=1..45):
  사용자 전략("당첨확률 조금이라도 올리는 모든 방법") 반영. 단 노이즈 추종을 막기 위해
  여러 약신호를 평탄하게 결합(가중치 폭을 제한):
    w_n = 0.5(균등) + 0.5 * sigmoid_scaled(freq_z + recency_signal + ml_signal)
  - freq_z      : 전체 출현 빈도 표준화 (장기 빈도)
  - recency     : 최근 N회 출현 가중(hot) - 장기 미출현(cold) 보정
  - ml_signal   : (선택) 외부 ML pool-diversity 가중치 주입
"""
import logging
from itertools import combinations
from math import comb
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.core import fast


class FrequencyAnalyzer:
    """역사적 당첨번호 빈도/최근성 기반 번호 가중치(1..45) 산출."""

    def __init__(self, db_manager):
        self.db = db_manager
        self.logger = logging.getLogger(__name__)

    def _winning_arrays(self, until_round: Optional[int] = None) -> List[Tuple[int, List[int]]]:
        out = []
        for r, s, _ in self.db.get_all_numbers():
            if until_round is not None and r > until_round:
                continue
            out.append((r, sorted(int(x) for x in s.split(','))))
        return out

    def compute_weights(self, until_round: Optional[int] = None,
                        recency_window: int = 30, spread: float = 0.5,
                        ml_signal: Optional[np.ndarray] = None,
                        ml_beta: float = 0.4) -> np.ndarray:
        """번호별 가중치 (45,) 반환. 평균 1.0 근처, spread로 진폭 제어.

        spread=0이면 완전 균등(1.0), 클수록 빈도/최근성 신호 강조.

        Args:
            ml_signal: (45,) ML 예측 기반 번호 선호도(원시값). 주어지면 약신호로 결합.
                       핵심 전략상 ML은 "풀 내 다양성 가중치" 역할(당첨 예측 아님).
            ml_beta: ML 신호 결합 비중 (0=무시, 0.4=기본). 빈도/최근성과 평탄 결합.
        """
        rows = self._winning_arrays(until_round)
        if not rows:
            return np.ones(45, dtype=np.float32)

        rounds = [r for r, _ in rows]
        max_round = max(rounds)

        long_freq = np.zeros(46, dtype=np.float64)   # index 1..45
        recent_freq = np.zeros(46, dtype=np.float64)
        last_seen = {n: 0 for n in range(1, 46)}

        for r, nums in rows:
            for n in nums:
                long_freq[n] += 1
                if r > max_round - recency_window:
                    recent_freq[n] += 1
                last_seen[n] = max(last_seen[n], r)

        lf = long_freq[1:46]
        rf = recent_freq[1:46]
        # 장기 빈도 z-score
        fz = (lf - lf.mean()) / (lf.std() + 1e-9)
        # 최근 hot 신호 (최근 window 내 출현수 z-score)
        rz = (rf - rf.mean()) / (rf.std() + 1e-9)
        # cold 보정: 오래 안 나온 번호에 소폭 가산(미출현 회복 신호; 약하게)
        age = np.array([max_round - last_seen[n] for n in range(1, 46)], dtype=np.float64)
        az = (age - age.mean()) / (age.std() + 1e-9)

        # 약신호 결합 (각 0.5/0.3/0.2 비중)
        signal = 0.5 * fz + 0.3 * rz + 0.2 * az

        # ML 신호 결합 (있으면): 표준화 후 ml_beta 비중으로 가산 (평탄 결합, 노이즈 추종 방지)
        if ml_signal is not None and len(ml_signal) == 45:
            mz = np.asarray(ml_signal, dtype=np.float64)
            if mz.std() > 1e-9:
                mz = (mz - mz.mean()) / mz.std()
                signal = (1.0 - ml_beta) * signal + ml_beta * mz

        s = 1.0 / (1.0 + np.exp(-signal))           # (45,) in (0,1)
        weights = (1.0 - spread) + 2.0 * spread * s  # mean ~1.0, range [1-spread,1+spread]
        return weights.astype(np.float32)

    # [코드리뷰 2026-06-27 P3] get_pair_frequencies() 제거: 레포 전체 호출처 0건의 고아 메서드였고,
    # docstring이 클래스에 정의조차 없는 select_triple_cover를 '사용처'로 가리켜 활성코드로 오인시켰다
    # (2026-06-05 triple-cover 실험 폐기 시 본체만 제거되고 helper+docstring만 잔존). 최종 5세트
    # 경로(compute_weights -> select)는 쌍빈도를 사용하지 않는다.


def combo_triples(combo: Sequence[int]) -> List[int]:
    """조합 6개가 덮는 3-번호 묶음(트리플) 20개를 유일 정수 키로 반환.

    조합 1장은 C(6,3)=20개의 트리플을 덮는다. 그리고 다음이 정확히 성립한다(전수 검증됨):
        |내 조합 ∩ 당첨번호| >= 3   <=>   내 트리플 중 하나가 당첨번호의 트리플과 일치
    다만 서로 다른 트리플 수는 분산 지표일 뿐, 적어도 한 장이 3개 이상 맞을 확률은 아니다.
    서로 다른 트리플도 같은 당첨조합에 함께 포함될 수 있어 당첨 사건의 중복을 별도로 고려해야 한다.
    """
    s = sorted(int(x) for x in combo)
    if len(s) != 6:
        # 6개가 아닌 입력(폴백/부분 조합)도 안전하게 처리
        keys = []
        for i in range(len(s) - 2):
            for j in range(i + 1, len(s) - 1):
                for k in range(j + 1, len(s)):
                    keys.append((s[i] - 1) * 2025 + (s[j] - 1) * 45 + (s[k] - 1))
        return keys
    return [(s[i] - 1) * 2025 + (s[j] - 1) * 45 + (s[k] - 1)
            for i in range(4) for j in range(i + 1, 5) for k in range(j + 1, 6)]


TOTAL = comb(45, 6)
_CHOOSE = np.array([[comb(n, k) for k in range(7)] for n in range(46)])
_GROUPS = [np.array(list(combinations(range(6), size))) for size in (4, 5)]  # 여섯 번호에 든 네 개 묶음 15개와 다섯 개 묶음 6개


def _numbers(places):
    """pattern_ledger._rank 가 매긴 자리의 조합 (M, 6)"""
    left, columns = np.asarray(places), []
    for k in range(6, 0, -1):
        below = np.searchsorted(_CHOOSE[:, k], left, side="right") - 1
        left = left - _CHOOSE[below, k]
        columns.append(below + 1)
    return np.stack(columns[::-1], axis=1)


def _group_places(tickets):
    """표마다 그 안의 묶음이 놓인 자리. 네 개 묶음 (15, M) 과 다섯 개 묶음 (6, M)"""
    return [np.stack([sum(_CHOOSE[tickets[:, column] - 1, k] for k, column in enumerate(columns, 1)) for columns in group])
            for group in _GROUPS]


def _tally(tickets):
    """tickets 를 묶음마다 센 수. 네 개 묶음 148,995개와 다섯 개 묶음 1,221,759개"""
    out = [np.zeros(comb(45, size), np.int64) for size in (4, 5)]
    for start in range(0, len(tickets), 500_000):
        for table, places in zip(out, _group_places(tickets[start:start + 500_000])):
            table += np.bincount(places.ravel(), minlength=len(table))
    return out


def widest(rows, cost, like, issued, count: int, keep: int, apart: bool = True) -> List[int]:
    """이미 낸 표 issued 가 덮지 못한 추첨을 많이 새로 덮는 count장의 위치.

    표 하나는 번호가 4개 이상 같은 추첨 11,350개를 덮는다. 새로 덮는 수를 cost 로 나눈 값이 큰 keep장 가운데 like 가 가장 큰 것을
    한 장씩 고른다. 고른 표끼리는 번호가 겹치지 않으며, 그런 표가 더 없을 때만 겹침을 허락한다(apart 가 거짓이면 처음부터 허락한다).
    당첨되는 장수의 기대는 어떻게 골라도 같다. 목록 안에 4등 이상이 하나라도 있을 가능성이 달라질 뿐이다.
    """
    rows, issued = (np.sort(np.asarray(tickets, np.int64).reshape(-1, 6), axis=1) for tickets in (rows, issued))
    cost, like = np.asarray(cost, float), np.asarray(like, float)
    if fast.native:
        return fast.native.widest(rows.astype(np.int8), cost, like, issued.astype(np.int8), count, keep, apart, fast.THREADS)
    from src.core.stage_rules import _rank, neighbours

    covered = np.zeros(TOTAL, bool)
    for ticket in issued:
        covered[np.concatenate(neighbours(ticket))] = True
    if covered.sum() * 2 < TOTAL:  # 덮인 쪽과 안 덮인 쪽 가운데 적은 쪽을 센다.
        tables = [whole - table for whole, table in zip((comb(41, 2), 40), _tally(_numbers(np.flatnonzero(covered))))]
    else:
        tables = _tally(_numbers(np.flatnonzero(~covered)))
    bits, used, chosen = np.bitwise_or.reduce(np.int64(1) << rows, axis=1), 0, []
    places, own = _group_places(rows), _rank(rows)
    while len(chosen) < min(count, len(rows)):
        left = np.flatnonzero(bits & used == 0) if apart else ()
        if not len(left):
            left = np.setdiff1d(np.arange(len(rows)), chosen)
        # j개 같은 추첨은 네 개 묶음을 C(j, 4)번, 다섯 개 묶음을 C(j, 5)번 세므로 한 번이 되게 맞춘다.
        four, five = (table[place[:, left]].sum(axis=0) for table, place in zip(tables, places))
        value = (four - 4 * five + 10 * ~covered[own[left]]) / cost[left]
        best = np.sort(left[np.argsort(-value, kind="stable")[:keep]])
        pick = int(best[np.argmax(like[best])])
        fresh = np.concatenate(neighbours(rows[pick]))
        fresh = fresh[~covered[fresh]]
        covered[fresh] = True
        for table, gone in zip(tables, _tally(_numbers(fresh))):
            table -= gone
        used |= int(bits[pick])
        chosen.append(pick)
    return chosen


# 두 장이 번호 0~6개를 공유할 때 '둘 다 3개 이상 맞는' 추첨 결과의 수(814만 가지 전수 기준).
SHARED_PRIZE_DRAWS = np.array([400, 3700, 13900, 31470, 60486, 109770, 194130])


def least_shared(pool, count: int, generator, prefer=None, held=()) -> List[int]:
    """함께 5등 이상이 되는 추첨이 가장 적은 count장의 위치. 첫 장이 무작위라 부를 때마다 다른 묶음이 나온다.

    겹치는 정도가 같으면 prefer(0~1)가 작은 조합을 고른다. 다 고른 뒤에는 한 장씩 빼고 더 나은 조합으로 바꿔 끼운다.
    held 는 이미 가진 표다. 바꾸지 않고, 그 표와도 덜 겹치게 고른다.
    5장과 10장은 더 줄일 수 없는 최소 겹침에 닿고, 20장은 하나라도 5등 이상일 확률이 한계보다 0.05%p 낮다.
    """
    rows = np.asarray(pool, dtype=np.int64)
    holds = np.zeros((len(rows), 46), dtype=np.int16)
    holds[np.arange(len(rows))[:, None], rows] = 1

    def shared(index):
        return SHARED_PRIZE_DRAWS[holds @ holds[index]]

    cost = generator.random(len(rows)) if prefer is None else np.array(prefer, dtype=float)
    chosen = []
    for ticket in held:
        cost += SHARED_PRIZE_DRAWS[holds[:, list(ticket)].sum(axis=1)]
    if not len(held):
        chosen.append(int(generator.integers(len(rows))))
        cost += shared(chosen[0])
    while len(chosen) < min(count, len(rows)):
        left = cost.copy()
        left[chosen] = np.inf
        chosen.append(int(np.argmin(left)))
        cost += shared(chosen[-1])
    for _ in range(6):  # 보통 서너 바퀴면 더 바꿀 것이 없다.
        before = list(chosen)
        for place, index in enumerate(before):
            left = cost - shared(index)
            left[chosen[:place] + chosen[place + 1:]] = np.inf
            best = int(np.argmin(left))
            if left[best] < left[index]:
                cost += shared(best) - shared(index)
                chosen[place] = best
        if chosen == before:
            break
    return chosen


class DiversitySelector:
    """필터링된 풀에서 티켓을 번호 커버리지 극대화로 선택.

    [2026-08-06 전역 커버 추가]
    기존 목적함수는 한 배치 내부의 번호 분산만 고려했다. 별도 프로세스에서 5장씩
    누적 생성하면 배치 사이의 반복을 놓칠 수 있다. 기발행 조합 배제는 실제 중복을 막고,
    트리플 신규성은 이전 배치와 다른 영역을 선택하도록 돕는 보조 지표다.

    그래서 `prior_triples`(그 회차에 이미 발행한 조합들이 덮은 트리플)를 받아
    "새로 덮는 트리플 수"를 이득에 더한다. 이전 배치의 분산 상태를 활용하지만,
    배치별 번호 제약과 후보 샘플링이 달라 한 번에 전부 선택하는 것과 동등하지는 않다.

    번호 사용 상한은 현재 배치에만 적용한다. 누적 트리플 커버가 높아도 개별 티켓의
    당첨확률 우위를 의미하지 않으므로 실제 미관측 회차의 등수 적중률을 별도로 검증해야 한다.
    """

    def __init__(self, number_weights: Optional[np.ndarray] = None,
                 lambda_cov: float = 1.0, lambda_wcov: float = 1.0,
                 lambda_quality: float = 0.3, lambda_overlap: float = 2.0,
                 max_number_repeat: int = 2, max_pairwise_overlap: int = 1,
                 lambda_novel: float = 3.0):
        self.w = np.asarray(number_weights) if number_weights is not None else np.ones(45, dtype=np.float32)
        if self.w.shape != (45,) or not np.isfinite(self.w).all():
            raise ValueError("number_weights must contain 45 finite values")
        self.lambda_cov = lambda_cov
        self.lambda_wcov = lambda_wcov
        self.lambda_quality = lambda_quality
        self.lambda_overlap = lambda_overlap
        # 전역 트리플 신규성 가중치. 번호 가중치와 함께 쓰는 분산 휴리스틱이다.
        # 고정 상수로 둔다(Optuna 탐색 대상에 넣지 말 것 - winner's curse 위험).
        self.lambda_novel = lambda_novel
        self.max_number_repeat = max_number_repeat
        self.max_pairwise_overlap = max_pairwise_overlap
        self.logger = logging.getLogger(__name__)

    @staticmethod
    def _canonical_ticket(combo) -> Tuple[int, ...]:
        values = combo.split(',') if isinstance(combo, str) else combo
        ticket = tuple(sorted(int(x) for x in values))
        if len(ticket) != 6 or len(set(ticket)) != 6 or ticket[0] < 1 or ticket[-1] > 45:
            raise ValueError("tickets must contain six distinct numbers from 1 to 45")
        return ticket

    @staticmethod
    def _to_sets(pool) -> List[Tuple[int, ...]]:
        return [DiversitySelector._canonical_ticket(c) for c in pool]

    def select(self, pool, num_tickets: int = 5,
               quality: Optional[Sequence[float]] = None,
               candidate_sample: int = 20000, seed: int = 42,
               local_search_iters: int = 200,
               prior_triples: Optional[set] = None,
               excluded_tickets: Optional[Sequence[Sequence[int]]] = None) -> List[Tuple[int, ...]]:
        """풀에서 num_tickets개 선택.

        Args:
            pool: 조합 리스트 (문자열 'a,b,..' 또는 시퀀스)
            quality: 각 조합의 품질 점수(높을수록 좋음, 예: -극단성). None이면 0.
            candidate_sample: 그리디 평가용 후보 샘플 수 (속도/품질 trade-off)
            local_search_iters: 그리디 후 교체 개선 반복수
            prior_triples: 이 회차에 '이미 발행한' 조합들이 덮은 트리플 키 집합.
                주면 그 영역을 피해 새 영역을 덮는다(전역 커버). None이면 기존 동작과 동일.
            excluded_tickets: 이미 발행한 조합. 트리플 포화 여부와 무관하게 재선택하지 않는다.
        """
        for name, value, minimum in (("num_tickets", num_tickets, 0),
                                     ("candidate_sample", candidate_sample, 1),
                                     ("local_search_iters", local_search_iters, 0)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        n = len(pool)
        if n == 0 or num_tickets == 0:
            return []
        rng = np.random.RandomState(seed)

        # 전역 커버: 이미 덮은 트리플 집합. 선택할 때마다 갱신된다(배치 내부 + 이전 배치 통합).
        use_global = prior_triples is not None
        base_triples = frozenset(prior_triples) if use_global else frozenset()
        covered_triples = set(base_triples)

        if quality is None:
            quality = np.zeros(n, dtype=np.float32)
        else:
            quality = np.asarray(quality, dtype=np.float32)
        if quality.shape != (n,) or not np.isfinite(quality).all():
            raise ValueError("quality must contain one finite value per pool ticket")
        # 품질 정규화 (스케일 통일)
        if quality.std() > 1e-9:
            q_norm = (quality - quality.mean()) / quality.std()
        else:
            q_norm = quality

        # 후보 샘플링 (대형 풀 대비 속도)
        if n > candidate_sample:
            cand_idx = rng.choice(n, candidate_sample, replace=False)
        else:
            cand_idx = np.arange(n)

        # 풀 전체를 Python 튜플로 복사하지 않는다. 풀은 수백만 행이지만
        # 실제 탐색은 3만 행이며, 품질 정규화와 샘플 RNG 순서는 기존과 동일하게 유지한다.
        excluded = {self._canonical_ticket(t) for t in (() if excluded_tickets is None else excluded_tickets)}
        seen = set(excluded)
        combos = {}

        def add_candidate(idx):
            idx = int(idx)
            ticket = self._canonical_ticket(pool[idx])
            if ticket not in seen:
                combos[idx] = ticket
                seen.add(ticket)

        for idx in cand_idx:
            add_candidate(idx)
        if len(combos) < min(num_tickets, n) and len(cand_idx) < n:
            # 이미 발행한 후보나 중복 행이 샘플을 소진하면 남은 풀에서 필요한 장수만 보충한다.
            remaining = np.setdiff1d(np.arange(n), cand_idx, assume_unique=True)
            rng.shuffle(remaining)
            for idx in remaining:
                add_candidate(idx)
                if len(combos) >= min(num_tickets, n):
                    break
        cand_idx = np.array(list(combos), dtype=np.int64)
        if not len(cand_idx):
            return []

        # 후보별 트리플을 1회만 계산해 재사용한다.
        # gain()이 후보마다 매번 계산하면 (후보 3만 x 티켓 5)회의 파이썬 루프가 돌아 느려진다.
        cand_triples = {}
        if use_global:
            for idx in cand_idx:
                cand_triples[int(idx)] = combo_triples(combos[int(idx)])

        selected_idx: List[int] = []
        covered = set()
        number_count = np.zeros(46, dtype=np.int16)
        candidate_rows = np.asarray([combos[int(idx)] for idx in cand_idx], dtype=np.int16)
        selected_mask = np.zeros(len(cand_idx), dtype=bool)
        overlap_squared = np.zeros(len(cand_idx), dtype=np.int64)
        maximum_overlap = np.zeros(len(cand_idx), dtype=np.int8)

        # Preserve Python/scalar-NumPy arithmetic, including float32 rounding and
        # first-candidate ties. In NumPy 2 a nonempty sum of float32 weights stays
        # float32; the empty Python sum is integer zero. Converting every gain to
        # float64 before arithmetic would change some original ticket choices.
        weight_dtype = np.asarray(0 + self.w[0]).dtype
        quality_terms = [self.lambda_quality * float(q_norm[idx]) for idx in cand_idx]
        quality_values = np.asarray(quality_terms)
        novel_terms = [self.lambda_novel * (count / 20.0) for count in range(21)] if use_global else None
        overlap_dtype = np.asarray(self.lambda_overlap * 0).dtype
        arithmetic = {}
        for new_count in range(7):
            weight_probe = 0 if new_count == 0 else 0 + self.w[0]
            product_probe = self.lambda_wcov * weight_probe
            probe = self.lambda_cov * new_count + product_probe
            initial_dtype = np.asarray(probe).dtype
            probe += quality_terms[0]
            quality_dtype = np.asarray(probe).dtype
            if use_global:
                probe += novel_terms[0]
            novel_dtype = np.asarray(probe).dtype
            probe -= self.lambda_overlap * 0
            arithmetic[new_count] = (
                np.asarray(product_probe).dtype,
                initial_dtype,
                quality_dtype,
                novel_dtype,
                np.asarray(probe).dtype,
            )
        gain_dtype = np.result_type(*(entry[-1] for entry in arithmetic.values()))
        triple_rows, triple_covered = None, None
        if use_global:
            triple_rows = np.asarray([cand_triples[int(idx)] for idx in cand_idx], dtype=np.int32)
            triple_covered = np.zeros(45**3, dtype=bool)
            for key in np.unique(triple_rows):
                triple_covered[key] = int(key) in covered_triples

        def gains():
            if len(covered) == 45:
                new_counts = np.zeros(len(cand_idx), dtype=np.int8)
                new_weights = np.zeros(len(cand_idx), dtype=weight_dtype)
            else:
                fresh = number_count[candidate_rows] == 0
                new_counts = fresh.sum(axis=1)
                new_weights = np.zeros(len(cand_idx), dtype=weight_dtype)
                # Same left-to-right order as Python sum over sorted new numbers.
                for column in range(6):
                    contribution = np.where(fresh[:, column], self.w[candidate_rows[:, column] - 1], 0)
                    new_weights = new_weights + contribution.astype(weight_dtype)
            novel_counts = (~triple_covered[triple_rows]).sum(axis=1) if use_global else None
            penalties = overlap_squared.astype(overlap_dtype) * self.lambda_overlap
            result = np.empty(len(cand_idx), dtype=gain_dtype)
            acceptable = np.zeros(len(cand_idx), dtype=bool)
            for count in range(7):
                positions = np.flatnonzero(new_counts == count)
                if not len(positions):
                    continue
                product_dtype, initial_dtype, quality_dtype, novel_dtype, final_dtype = arithmetic[count]
                product = new_weights[positions].astype(product_dtype) * self.lambda_wcov
                part = np.asarray(self.lambda_cov * count, dtype=initial_dtype) + product.astype(initial_dtype)
                part = part.astype(quality_dtype) + quality_values[positions].astype(quality_dtype)
                if use_global:
                    novelty = np.asarray(novel_terms, dtype=novel_dtype)[novel_counts[positions]]
                    part = part.astype(novel_dtype) + novelty
                part = part.astype(final_dtype) - penalties[positions].astype(final_dtype)
                # The old loop started at -1e18 and ignored NaN/non-improving gains.
                acceptable[positions] = part > -1e18
                result[positions] = part
            return result, acceptable

        relaxed_count = 0
        # Each iteration updates overlap against only the newly selected ticket.
        # This removes the previous candidate * requested-tickets-squared loop.
        for _ in range(num_tickets):
            if selected_mask.all():
                break
            available_numbers = ~(number_count[1:] + 1 > self.max_number_repeat)
            if np.count_nonzero(available_numbers) < 6:
                feasible_mask = np.zeros(len(cand_idx), dtype=bool)
            else:
                feasible_mask = ~np.any(number_count[candidate_rows] + 1 > self.max_number_repeat, axis=1)
                if selected_idx:
                    feasible_mask &= ~(maximum_overlap > self.max_pairwise_overlap)
            scores, acceptable = gains()
            eligible = ~selected_mask & acceptable & feasible_mask
            if not eligible.any():
                eligible = ~selected_mask & acceptable
                if not eligible.any():
                    break
                relaxed_count += 1
            positions = np.flatnonzero(eligible)
            best_position = int(positions[np.argmax(scores[positions])])
            best = int(cand_idx[best_position])
            selected_mask[best_position] = True
            selected_idx.append(best)
            for x in combos[best]:
                covered.add(x)
                number_count[x] += 1
            if use_global:
                covered_triples.update(cand_triples[best])
                triple_covered[triple_rows[best_position]] = True
            present = np.zeros(46, dtype=bool)
            present[list(combos[best])] = True
            overlap = present[candidate_rows].sum(axis=1)
            overlap_squared += overlap * overlap
            maximum_overlap = np.maximum(maximum_overlap, overlap)

        if relaxed_count:
            try:
                maximum_strict = 45 * max(0, int(self.max_number_repeat)) // 6
            except (TypeError, ValueError, OverflowError):
                maximum_strict = None
            self.logger.warning(
                "[다양성] 요청 %s장, 번호 반복 상한 %s에서 엄격 조건의 수학적 상한 %s장; " "기존 완화 규칙으로 %s장 선택 (총 %s장 반환, 배치 전체의 원래 제약 보장 안 함)",
                num_tickets,
                self.max_number_repeat,
                maximum_strict,
                relaxed_count,
                len(selected_idx),
            )

        # Every swap keeps 6 * len(selected_idx) number usages. If that exceeds
        # the total capacity, no swap can pass the existing per-number hard guard.
        # Skipping these impossible trials changes neither tickets nor caller RNG.
        if 6 * len(selected_idx) > 45 * float(self.max_number_repeat):
            return [tuple(sorted(combos[i])) for i in selected_idx]

        # 로컬 서치: 선택 티켓 1장을 후보로 교체 시 총 목적함수 개선되면 채택
        def total_objective(sel: List[int]) -> float:
            cov = set()
            for i in sel:
                cov |= set(combos[i])
            val = self.lambda_cov * len(cov)
            val += self.lambda_wcov * sum(self.w[x - 1] for x in cov)
            val += self.lambda_quality * sum(float(q_norm[i]) for i in sel)
            if use_global:
                # 이번 배치가 '새로' 덮은 트리플 수. 그리디와 같은 기준이어야 로컬서치가
                # 그리디 결과를 되돌리지 않는다.
                tri = set()
                for i in sel:
                    tri.update(combo_triples(combos[i]))
                val += self.lambda_novel * (len(tri - base_triples) / 20.0)
            ov = 0
            for a in range(len(sel)):
                for b in range(a + 1, len(sel)):
                    inter = len(set(combos[sel[a]]) & set(combos[sel[b]]))
                    ov += inter * inter
            val -= self.lambda_overlap * ov
            return val

        # [2026-06-13 직교성 하드 가드] 로컬서치 교체가 pairwise overlap<=1 / 번호반복<=2 제약을
        # 깨지 않도록 feasibility를 명시적으로 재확인한다. 기존엔 total_objective의 overlap '패널티'만
        # 의존해 큰 커버리지 이득이 있으면 겹침 2가 끼어들 수 있었다(직교성=공멸방지의 핵심이라 하드화).
        def swap_feasible(sel: List[int], pos: int, new_idx: int) -> bool:
            new_set = set(combos[new_idx])
            # pairwise overlap 제약 (교체 대상 pos를 제외한 나머지 티켓들과)
            for k, s_idx in enumerate(sel):
                if k == pos:
                    continue
                if len(new_set & set(combos[s_idx])) > self.max_pairwise_overlap:
                    return False
            # 번호 반복 제약 (pos를 new로 바꿨을 때 어떤 번호도 max_number_repeat 초과 금지)
            cnt = np.zeros(46, dtype=np.int16)
            for k, s_idx in enumerate(sel):
                use = new_set if k == pos else set(combos[s_idx])
                for x in use:
                    cnt[x] += 1
            return bool((cnt <= self.max_number_repeat).all())

        cur_obj = total_objective(selected_idx)
        for _ in range(local_search_iters):
            # [코드리뷰 2026-06-27 P3] 기존의 `improved` 플래그 + 루프 끝 `if not improved: continue`는
            # for 본문 마지막 문장이라 분기 양쪽 결과가 동일한 죽은 코드였다(결과 불변). 제거함.
            trial = rng.choice(cand_idx)
            if trial in selected_idx:
                continue
            for pos in range(len(selected_idx)):
                if not swap_feasible(selected_idx, pos, int(trial)):
                    continue
                old = selected_idx[pos]
                selected_idx[pos] = int(trial)
                new_obj = total_objective(selected_idx)
                if new_obj > cur_obj + 1e-9:
                    cur_obj = new_obj
                    break
                selected_idx[pos] = old

        return [tuple(sorted(combos[i])) for i in selected_idx]

    def select_prize_portfolio(self, pool, num_tickets: int = 5, **kwargs):
        """Select a fixed-budget batch, accepting a disjoint alternative only if its exact prize chance improves.

        The existing weighted selection remains the initial candidate. For up to
        seven requested tickets, a second candidate may enforce no shared numbers.
        Compare actual uniform 6/45 winning-draw counts, not number/triple coverage.
        This bounded comparison does not search every possible portfolio in the pool.
        Metadata describes this batch only; previously issued tickets are exclusions.
        """
        from src.core.prize_probability import portfolio_probability

        tickets = self.select(pool, num_tickets=num_tickets, **kwargs)
        if not tickets or num_tickets > 7:
            return tickets, None

        previous = portfolio_probability(tickets)
        summary = previous.copy()
        selection = "existing_weighted_selection"

        def disjoint(batch):
            return len({number for ticket in batch for number in ticket}) == 6 * len(batch)

        # A disjoint existing result already has the same chance as any other
        # disjoint batch of this size, so repeating the sampled search adds no value.
        if len(tickets) == num_tickets and not disjoint(tickets):
            strict = DiversitySelector(
                number_weights=self.w,
                lambda_cov=self.lambda_cov,
                lambda_wcov=self.lambda_wcov,
                lambda_quality=self.lambda_quality,
                lambda_overlap=self.lambda_overlap,
                max_number_repeat=1,
                max_pairwise_overlap=0,
                lambda_novel=self.lambda_novel,
            )
            alternative = strict.select(pool, num_tickets=num_tickets, **kwargs)
            # The base selector may relax constraints when the pool cannot supply
            # enough tickets. Never trade fewer tickets for an apparent improvement.
            if len(alternative) == num_tickets and disjoint(alternative):
                alternative_summary = portfolio_probability(alternative)
                if alternative_summary['winning_draw_count'] > previous['winning_draw_count']:
                    tickets, summary = alternative, alternative_summary
                    selection = "higher_prize_probability_disjoint_candidate"
                    self.logger.info("[다양성] 서로 안 겹치는 %s장으로 바꿈", num_tickets)

        summary.update({
            'scope': 'current_batch',
            'objective': 'at_least_one_ticket_with_three_or_more_matches',
            'selection': selection,
            'previous_probability': previous['probability'],
            'improvement_vs_previous': summary['probability'] - previous['probability'],
            'four_plus': portfolio_probability(tickets, min_matches=4),
        })
        return tickets, summary

    @staticmethod
    def coverage_report(tickets: List[Tuple[int, ...]]) -> dict:
        """선택된 5장의 다양성 지표."""
        all_nums = [n for t in tickets for n in t]
        unique = set(all_nums)
        pairwise = []
        for a in range(len(tickets)):
            for b in range(a + 1, len(tickets)):
                pairwise.append(len(set(tickets[a]) & set(tickets[b])))
        from collections import Counter
        cnt = Counter(all_nums)
        return {
            'num_tickets': len(tickets),
            'unique_numbers': len(unique),
            'coverage_pct': len(unique) / 45 * 100,
            'max_pairwise_overlap': max(pairwise) if pairwise else 0,
            'avg_pairwise_overlap': float(np.mean(pairwise)) if pairwise else 0.0,
            'most_repeated': cnt.most_common(3),
            'missing_numbers': sorted(set(range(1, 46)) - unique),
        }
