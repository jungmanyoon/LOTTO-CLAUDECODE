"""
극단성 풀 예측기 (ExtremenessPoolPredictor) - production 통합 어댑터

신 아키텍처(2026-05-31, Codex+Gemini+Claude 합의)를 main.py 본류에 연결하는 단일 진입점.
흐름:
  1. 모습 124가지마다 선을 따로 긋고, 역대 1등에서 안 나온 값을 하나라도 가진 조합을 지운다(rare_patterns.py).
     814만 -> 약 798만. 선은 새 회차마다 다시 긋는다.
     [2026-12-24 사용자 결정] 전에는 평균에서 먼 정도를 합친 극단성 점수로 150만 개를 남겼다. 그 방식은 드문 모습이 없는
     조합까지 지워 뜻과 달랐고, 되돌려 시험하면 실제 1등을 열에 여덟 번 지웠다. LOTTO_SCORING_METHOD=hybrid 로 되돌릴 수 있다.
  2. FrequencyAnalyzer로 번호 가중치 (빈도/최근성 + ML 신호 결합)
  3. 이미 낸 표가 덮지 못한 추첨을 많이 새로 덮는 표를 한 장씩 고른다(diversity_selector.widest).
     사람들이 덜 사는 쪽(popularity.py), 흔한 모습, 번호 가중치가 높은 쪽을 먼저 고른다.

성능:
  - 814만 조합을 재는 데 1.8초(Rust). 같은 회차에 다시 만들지 않게 후보를 디스크에 저장해 둔다
    (cache/extremeness_pool_<방식>_<학습 회차>_<후보 수 또는 선의 세기>_w<판>.npz).

핵심 전략(사용자 확정): 극단 최대 제거 + 남은 풀 다양성 예측. 통과율 강제 제약 없음.
ML은 "당첨 예측"이 아니라 "풀 내 번호 다양성 가중치"로만 사용(CLAUDE.md 핵심전략 정합).
"""
import os
import glob
import json
import logging
from typing import Dict, List, Optional

import numpy as np

TOTAL_COMBINATIONS = 8_145_060  # C(45, 6)
METHODS = ('rare', 'hybrid', 'mahalanobis', 'tail_group_max')


class ExtremenessPoolPredictor:
    """극단 제거 풀 + 5장 다양성 예측 (main.py 통합용 어댑터)."""

    # 발행할 표는 매번 후보의 이만큼을 무작위로 뽑아 그 안에서 고른다. 기록이 따로인 두 서버가 같은 조합을 내는 일을 막는다.
    DRAW_SHARE, DRAW_LEAST, DRAW_MOST = 0.1, 20_000, 160_000
    # '새로 덮는 추첨의 수 / 몰림의 QUIET_POWER 제곱'이 큰 KEEP장 가운데 번호 무게(빈도, 기계 학습 신호)와 전형성이 가장 높은 표를 고른다.
    # 전형성에는 COMMON 배의 무게를 둔다. 후보에서 지우지는 않되, 드문 모습에 가까운 조합은 뒤로 미룬다.
    # 몰림은 QUIET_FROM 장이 나갈 때까지 서서히 쳐준다. 표가 적을 때는 겹치지 않는 것이 먼저이고, 새로 덮는 수가 같으면 덜 몰리는 쪽이다.
    # 한 회차에 950장을 쌓았을 때 목록 안에 4등 이상이 하나라도 있을 비율(814만 추첨 전수)은 798만 후보에서 81.4%다.
    # 163만 후보에서 덜 몰리는 60%로 먼저 좁힌 뒤 덜 겹치는 200장을 견주던 때는 78.5%였다. 몰림(0.94)은 그때와 같다.
    # KEEP 10 에 COMMON 1 이면 81.7%지만, 전형성이 아래 20%인 표가 1%에서 6%로 는다.
    KEEP, COMMON = 30, 3
    QUIET_POWER, QUIET_START, QUIET_FROM = 0.6, 10, 400
    # 공이나 추첨기에 흠이 있으면 1등이 나올 가능성이 조합마다 다르다. 표를 고르는 값에 그 가능성의 LEAN_POWER 제곱을 곱한다.
    # 흠이 있을 가능성(감시의 chance)이 절반보다 작으면 (2 x 가능성)의 제곱만큼 줄이고, LEAN_LEAST 보다 작으면 평소와 똑같이 고른다.
    # 흠이 없으면 어느 조합이나 1등 가능성이 같아, 잘못 기울여도 1등은 잃지 않는다(docs/BALL_BIAS.md).
    # 5장끼리 번호가 겹치는 것은 기울임이 LEAN_LOOSE(가능성 20%)를 넘어야 허락한다. 흠이 없어도 스무 주에 한 주는 5%를 넘는데,
    # 그때부터 허락하면 헛되이 기운 5장에 하나라도 5등 이상일 확률이 11.9%에서 11.1%로 준다.
    LEAN_LEAST, LEAN_LOOSE, LEAN_POWER = 0.05, 0.16, 4.0
    # 묶음 고르기는 전형성이 위 절반인 후보 가운데 덜 몰리는 이만큼에서 고른다. 5%로 좁히면 서로 안 겹치게 고르기 어려워
    # 하나라도 5등 이상일 확률이 줄어든다(20장 42.5% -> 41.5%). 겹침이 같은 조합끼리는 여전히 덜 몰리는 쪽을 쓴다.
    BUNDLE_SHARE = 0.5
    BUNDLE_LOOK = 20_000  # 묶음을 고를 때 한 번에 견주는 후보 수. 5,000개보다 확률과 몰림이 모두 낫고, 5장에 0.03초 걸린다.

    def __init__(self, db_manager, target_K: Optional[int] = None,
                 weights_path: str = "configs/extremeness_weights.json",
                 cache_dir: str = "cache",
                 spread: float = 0.5,
                 scoring_method: Optional[str] = None, policy_cutoff: Optional[int] = None):
        self.db = db_manager
        self.weights_path = weights_path
        self.cache_dir = cache_dir
        self.spread = spread
        self.logger = logging.getLogger(__name__)
        # 지우는 방식: 기본 'rare'(드문 모습만 지움). 남길 개수 target_K 를 직접 정하면 점수 방식인 'hybrid'.
        #  - 'rare'          : 모습마다 그은 선을 하나라도 넘는 조합을 지운다. 개수는 정하지 않는다.
        # 아래는 2026-12-24 까지 쓰던 점수 방식이다(2026-06-13 사용자 채택, Claude+Codex gpt-5.5+Gemini 3.1-pro 합의).
        #  - 'hybrid'        : 풀 '선택'은 마할라노비스(정확도 - blind 6fold 당첨보존율 21.2%로 최상),
        #    '제거 사유 설명'은 비모수 꼬리확률(tail)로 화이트박스 표시. 정확도+투명성 양립.
        #  - 'mahalanobis'   : 선택=마할라, 설명도 마할라(거리 숫자 1개, blackbox). env로 선택 가능.
        #  - 'tail_group_max': 선택·설명 모두 tail 꼬리확률. 보존율 점추정 18.8%로 약간 열위(비유의)
        #    라 기본에서 내림. 투명성만 원하면 env LOTTO_SCORING_METHOD=tail_group_max.
        #  근거: 보존율(=당첨번호 보존) 점추정 마할라 21.2% > tail 18.8%(McNemar 비유의 p>0.24).
        #  KPI=등수적중률이면 점추정 우위인 마할라로 '선택'하고, '설명'만 tail로 얻는 게 최선.
        _sm = self.resolve_method(scoring_method, target_K)
        self.scoring_method = _sm
        # target_K 결정 (하위호환): 명시 인자가 오면 그 값을 그대로 쓴다(기존 호출처 불변).
        # 명시 인자가 없으면(None) 정책 json(SSOT) -> 환경변수 -> 기본 1.5M 순으로 해석한다.
        self._explicit_target_k = target_K is not None
        if _sm == 'rare':
            self.target_K = None  # 드문 모습으로 지우고 남은 수. 후보를 만들어야 정해진다.
        elif self._explicit_target_k:
            self.target_K = int(target_K)
        else:
            self.target_K = self._resolve_target_k(policy_cutoff)
        self._pool_combos = None      # (K, 6) int8
        self._pool_quality = None     # (K,) float32. 클수록 흔한 조합: 가장 드문 모습이 얼마나 흔한가(점수 방식은 -극단성)
        self._limit = None            # 모습마다 긋는 선의 세기. 점수 방식이면 None
        self._train_until = None
        self._bundle_pool = None      # (몰림, 전형성 백분위, 그것을 만든 풀)
        self._made_from = None        # 후보를 만들 때 쓴 재료의 지문. outdated 가 견준다
        self._lean = None             # 흠이 있다면 그 번호별 무게(로그)
        self._tilt = 0.0              # 그 무게를 쳐주는 정도(0~1). 이번 추첨에 흠이 있을 가능성이 정하고, 조용하면 0
        self._stages = None           # 단계 시험을 통과해 자동으로 빠지는 기준. 단계를 쓰지 않는 방식이면 None

    # ------------------------------------------------------------------
    @staticmethod
    def resolve_method(requested: Optional[str] = None, target_K: Optional[int] = None) -> str:
        """지우는 방식의 이름. 정하지 않으면 환경변수를, 그것도 없으면 기본을 쓴다.

        [코드리뷰 2026-07-04 P1] 모르는 이름이 오면 엉뚱한 방식으로 조용히 계산하지 않게 경고하고 기본으로 바꾼다.
        """
        default = 'rare' if target_K is None else 'hybrid'
        method = (requested or os.environ.get('LOTTO_SCORING_METHOD') or default).strip().lower() or default
        if method not in METHODS:
            logging.getLogger(__name__).warning(
                f"[극단풀] 미지원 scoring_method '{method}' - '{default}'로 대체 (지원: {'/'.join(METHODS)})")
            return default
        return method

    def _resolve_target_k(self, cutoff: Optional[int] = None) -> int:
        """운영 target_K 해석 (우선순위: 정책 json -> 환경변수 -> 기본 1.5M).

        - configs/extremeness_pool_policy.json 의 effective_target_K 가 SSOT(단일 진실).
          (주간/새회차 자동 재탐색이 이 파일을 갱신한다.)
        - 정책 파일이 없거나 손상되면 환경변수 EXTREMENESS_TARGET_K / LOTTO_TARGET_POOL_K,
          그래도 없으면 기본 1.5M.
        - 주의: configs/extremeness_weights.json 의 target_K 키는 더 이상 권위가 없다(무시).
          정책 json 이 SSOT 이며, weights.json 의 target_K 는 레거시/참고값일 뿐이다.
        """
        # 1) 정책 json (SSOT)
        try:
            from src.core.extremeness_threshold_selector import load_policy
            policy = load_policy()
            if policy and cutoff is not None:
                trained = policy.get('round')
                if type(trained) is not int or not 0 < trained <= cutoff:
                    self.logger.info("[극단풀] 검증 시작 전 출처가 확인되지 않은 K 정책 제외")
                    policy = None
            if policy and policy.get('effective_target_K'):
                k = int(policy['effective_target_K'])
                self.logger.info(
                    f"[극단풀] target_K=정책 json effective_target_K={k:,} "
                    f"(evidence={policy.get('evidence')}, round={policy.get('round')})")
                return k
        except Exception as e:
            self.logger.warning(f"[극단풀] 정책 json 로드 실패({e}) - 환경변수/기본값 사용")

        # 2) 환경변수
        for env_key in ('EXTREMENESS_TARGET_K', 'LOTTO_TARGET_POOL_K'):
            val = os.environ.get(env_key)
            if val:
                try:
                    k = int(val)
                    self.logger.info(f"[극단풀] target_K={env_key}={k:,} (정책 json 없음)")
                    return k
                except ValueError:
                    pass

        # 3) 기본값
        self.logger.info("[극단풀] target_K=기본값 1,500,000 (정책 json/환경변수 없음)")
        return 1_500_000

    # ------------------------------------------------------------------
    def _resolve_round(self) -> int:
        """학습 기준(최신) 회차 해석.

        구버전은 db.get_authoritative_round() 를 호출했으나 이 메서드는 db_manager 에
        존재하지 않아 매 호출이 AttributeError -> except 폴백으로 빠지는 버그였다.
        실제 존재하는 API(get_latest_round -> get_last_round)를 우선 사용하고,
        둘 다 실패하면 get_all_numbers 의 최대 회차로 폴백한다.
        """
        for attr in ('get_latest_round', 'get_last_round'):
            fn = getattr(self.db, attr, None)
            if callable(fn):
                try:
                    val = fn()
                    if val:
                        return int(val)
                except Exception:
                    continue
        return max(r for r, _, _ in self.db.get_all_numbers())

    # ------------------------------------------------------------------
    def _load_weight_params(self) -> Optional[Dict]:
        path = os.path.join(self._project_root(), self.weights_path) \
            if not os.path.isabs(self.weights_path) else self.weights_path
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    weights = json.load(f)
                from src.core.extremeness_threshold_selector import weights_available_at
                if self._train_until is not None and not weights_available_at(weights, self._train_until):
                    self.logger.warning("[극단풀] 학습 마감 회차를 확인할 수 없는 가중치를 제외합니다")
                    return None
                return weights
            except Exception as e:
                self.logger.warning(f"[극단풀] 가중치 로드 실패({e}) - 균등 가중 사용")
        return None

    @staticmethod
    def _project_root() -> str:
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def _build_scorer(self, weight_json: Optional[Dict]):
        from src.core.extremeness_scorer import ExtremenessScorer
        if weight_json and 'best_params' in weight_json:
            bp = weight_json['best_params']
            pw = {d: bp.get(f"pw_{d}", 1.0) for d in ExtremenessScorer.PENALTY_DIMS}
            scorer = ExtremenessScorer(self.db, alpha=bp.get('alpha', 0.5), penalty_weights=pw)
            scorer._feature_scale = np.array(
                [bp.get(f"fw_{f}", 1.0) for f in ExtremenessScorer.CONTINUOUS_FEATURES],
                dtype=np.float32)
            return scorer, True
        return ExtremenessScorer(self.db), False

    # ------------------------------------------------------------------
    def build_pool(self, train_until: Optional[int] = None, force: bool = False) -> int:
        """극단 제거 풀 형성 (캐시 활용). 반환: 풀 크기."""
        from src.core import (ball_bias, broadcast_watch, extremeness_scorer, fast, historical_filter_features,
                              legacy_occurrence_patterns, occurrence_patterns, rare_patterns, stage_rules)
        from src.core.extremeness_scorer import ExtremenessScorer

        if train_until is None:
            train_until = self._resolve_round()
        rare = self.scoring_method == 'rare'
        if rare:
            self._limit = rare_patterns.limit_at(train_until)
        elif not self._explicit_target_k:
            self.target_K = self._resolve_target_k(train_until)
        self._train_until = train_until

        # 캐시 키에 가중치 파일 버전(mtime) 포함 -> 백그라운드 최적화로 가중치가 갱신되면
        # 풀 캐시가 자동 무효화되어 새 가중치로 재계산됨.
        wpath = os.path.join(self._project_root(), self.weights_path) \
            if not os.path.isabs(self.weights_path) else self.weights_path
        # 선택(selection) 방식: 'hybrid'는 풀을 마할라노비스로 고르고(정확도) tail은 '설명'에만
        # 쓰므로 캐시/버전을 마할라노비스와 공유한다(동일 풀 -> 캐시 중복 방지).
        sel_method = 'mahalanobis' if self.scoring_method in ('mahalanobis', 'hybrid') else self.scoring_method
        # 캐시 버전(wver): 마할라(선택)는 weights.json mtime, tail(선택)은 스코어러 로직 파일 mtime.
        # [2026-06-13] 과거 tail은 wver=0 고정이라 알고리즘을 고쳐도 같은 회차/K면 옛 풀이 silent
        # 재사용됐다 -> 로직 파일 mtime을 버전에 포함해 코드 수정 즉시 캐시 무효화(마할라와 대칭).
        # [코드리뷰 2026-07-04 P1] 풀 형성 로직 일부(가중 변환 S@cov_inv@S, best_params->alpha/fw/pw
        # 매핑)는 '이 파일 자체'에 있으므로 자기 mtime도 캐시 버전에 포함한다. 과거엔 이 파일만
        # 수정하면 세 mtime(weights/scorer/tail)이 모두 불변이라 동일 (method,train_until,K) 키로
        # 옛 풀이 silent 재사용됐다 - 특히 blind 검증 fold는 train_until이 고정 과거라 새 회차
        # 유입으로도 영구히 무효화되지 않는 검증 실행 간 오염 경로였다.
        _pred_py = os.path.abspath(__file__)
        _pmt = int(os.path.getmtime(_pred_py)) if os.path.exists(_pred_py) else 0
        if sel_method == 'mahalanobis':
            # [2026-06-13 코드변경 무효화 보강] 가중치(weights.json) mtime '과' 스코어러 로직 파일
            # (extremeness_scorer.py) mtime의 최대값을 버전으로 쓴다. 과거엔 weights.json mtime만 반영해
            # 마할라 계산/특징셋 코드를 고쳐도(가중치 불변) 같은 회차/K면 옛 풀이 silent 재사용됐다.
            # -> 로직 파일 mtime을 OR로 포함해 '코드 변경 시에도' 캐시 자동 무효화(새 회차뿐 아니라).
            _scorer_py = os.path.join(self._project_root(), 'src', 'core', 'extremeness_scorer.py')
            _wmt = int(os.path.getmtime(wpath)) if os.path.exists(wpath) else 0
            _smt = int(os.path.getmtime(_scorer_py)) if os.path.exists(_scorer_py) else 0
            wver = max(_wmt, _smt, _pmt)
        else:
            _scorer_py = os.path.join(self._project_root(), 'src', 'core',
                                      'rare_patterns.py' if rare else 'tail_probability_scorer.py')
            _tmt = int(os.path.getmtime(_scorer_py)) if os.path.exists(_scorer_py) else 0
            wver = max(_tmt, _pmt)
        # 역대 0회 모습의 정의가 바뀌어도 옛 풀을 다시 쓰지 않는다.
        wver = max(wver, int(os.path.getmtime(occurrence_patterns.__file__)))
        # 캐시 키에 '선택 방식' 포함 -> tail/mahalanobis 캐시 분리 공존(hybrid는 마할라와 공유).
        # A draw correction or policy change at the same round must invalidate
        # the score-mode pool even when file mtimes have not changed.
        import hashlib
        history = sorted((int(r), s) for r, s, _ in self.db.get_all_numbers() if int(r) <= train_until)
        # 기록이 모자란 채 만들면 이름만 train_until 회차인 옛 후보가 조용히 나온다(1236회까지로 만든 '1255회 후보'는 23% 가 다르다).
        if [r for r, _ in history] != list(range(1, train_until + 1)):
            raise ValueError(f"{train_until}회까지의 당첨 기록 가운데 {train_until - len(history)}회가 없어 후보를 만들 수 없습니다")
        weight_json = self._load_weight_params() if sel_method == 'mahalanobis' else None
        self.weights_applied = bool(weight_json and 'best_params' in weight_json)
        # 수정 시각은 배포나 복사로 같아질 수 있으므로 후보를 정하는 코드의 내용도 키에 넣는다.
        sources = []
        for path in (_pred_py, _scorer_py, extremeness_scorer.__file__, occurrence_patterns.__file__,
                     historical_filter_features.__file__, stage_rules.__file__, legacy_occurrence_patterns.__file__,
                     ball_bias.__file__, fast.__file__):
            with open(path, 'rb') as source:
                sources.append(hashlib.sha256(source.read()).hexdigest())
        self._stages = stage_rules.in_force(train_until)
        self._made_from = self._inputs()
        found = {int(r): int(numbers[6]) for r, numbers in self.db.get_numbers_with_bonus()}
        bonus = [found.get(r, 0) for r, _ in history]
        bias = ball_bias.measure([[*map(int, s.split(',')), extra] for (r, s), extra in zip(history, bonus)
                                  if r >= ball_bias.FIRST])
        filmed = broadcast_watch.measure(until=train_until)  # 방송에서 센 공의 색. 쌓인 회차가 없으면 조용하다.
        ringing = [found['weights'] for found in (bias, filmed) if found['on']]
        # 둘 다 울리면 같은 흠을 따로 어림한 것으로 보고 평균을 쓴다. 더하면 흠이 두 배로 보인다.
        lean = np.mean(ringing, axis=0) if ringing else None
        self._lean = bias['weights'] if lean is None else lean
        chance = 1.0 if filmed['on'] else bias['chance']
        self._tilt = min(2 * chance, 1.0) ** 2 if chance >= self.LEAN_LEAST else 0.0
        uneven = self._uneven_numbers(bias, filmed)
        identity = json.dumps([history, bonus, weight_json, sources, self._stages, uneven], sort_keys=True)
        wver = f"{wver}_{hashlib.sha256(identity.encode()).hexdigest()[:20]}"
        # 드문 모습 방식은 개수 대신 선의 세기를 적는다.
        _prefix = f"extremeness_pool_{sel_method}_{train_until}_{self._limit if rare else self.target_K}_w"
        cache_path = os.path.join(self._project_root(), self.cache_dir, f"{_prefix}{wver}.npz")
        if not force and os.path.exists(cache_path):
            try:
                data = np.load(cache_path)
                self._pool_combos = data['combos']
                self._pool_quality = data['quality']
                self.logger.info(f"[극단풀] 캐시 로드: {cache_path} ({len(self._pool_combos):,}개)")
                if rare:
                    self.target_K = len(self._pool_combos)
                    self._log_rare_diagnostics(json.loads(str(data['diagnostics'])))
                    return self.target_K
                _logfn = self._log_tail_diagnostics if sel_method == 'tail_group_max' \
                    else self._log_pool_diagnostics
                # 하위호환: 구캐시(diagnostics 키 없음)는 기본 제거율만 출력.
                if 'diagnostics' in data:
                    try:
                        diag = json.loads(str(data['diagnostics']))
                        _logfn(diag)
                        # [코드리뷰 2026-06-27 P3] hybrid 화이트박스 설명도 캐시 히트에서 재생(표시 일관성).
                        # [코드리뷰 2026-07-04 P2] 단 hybrid 모드일 때만 재생 - hybrid/mahalanobis는
                        # 캐시를 공유(의도적)하므로, mahalanobis 롤백 모드에서 hybrid로 빌드된 캐시를
                        # 히트하면 '[극단풀-하이브리드]' 라벨 로그가 실행 모드와 불일치하게 출력되던
                        # 정직성 갭을 모드 가드로 차단(표시 전용, 예측 불변).
                        if self.scoring_method == 'hybrid':
                            self._replay_hybrid_tail_explanations(diag)
                    except Exception as de:
                        self.logger.warning(f"[극단풀] 진단 요약 파싱 실패({de}) - 기본 표시")
                        _logfn(None)
                else:
                    _logfn(None)
                return len(self._pool_combos)
            except Exception as e:
                self.logger.warning(f"[극단풀] 캐시 로드 실패({e}) - 재계산")

        win_train = np.array(
            [sorted(int(x) for x in s.split(',')) for _, s in history], dtype=np.int16)
        combos = None if rare else ExtremenessScorer.all_combinations()

        if rare:
            lines = rare_patterns.Lines(win_train, bonus, self._limit)
            pool, share = rare_patterns.common(lines)
            pool_idx = np.arange(len(pool))
            if self._stages:
                pool_idx = pool_idx[~self._stage_blocked(pool)]
            self._pool_combos, self._pool_quality = (pool, share) if len(pool_idx) == len(pool) else (pool[pool_idx], share[pool_idx])
            self.target_K = len(pool_idx)
            before = rare_patterns.Lines(win_train[:-1], bonus[:-1], rare_patterns.limit_at(train_until - 1))
            table = rare_patterns.describe(lines, before)
            diag = {
                'method': 'rare', 'limit': self._limit, 'total': TOTAL_COMBINATIONS, 'keep': len(pool_idx),
                'train_until': int(train_until), 'lines': table,
                'never_seen_removed': sum(row['total'] for line in table for row in line['rows'] if row['gone'] and not row['wins']),
                'patterns': self._pattern_table(self._pool_combos, None, None, win_train),
            }
            self._log_rare_diagnostics(diag)
        elif sel_method == 'tail_group_max':
            # [2026-06-07 사용자 채택] 비모수 꼬리확률(화이트박스). 각 특징 역사 꼬리확률 기반.
            from src.core.tail_probability_scorer import TailProbabilityScorer
            scorer = TailProbabilityScorer(self.db, mode='group_max')
            scorer.fit(win_train)
            scores = scorer.score(combos).astype(np.float32)
            pool_idx, blocked = self._select_seen_pool(scores, combos, win_train)
            self._pool_combos = combos[pool_idx]
            self._pool_quality = (-scores[pool_idx]).astype(np.float32)
            diag = self._build_tail_diagnostics(scorer, scores, pool_idx, train_until)
            diag['never_seen_removed'] = blocked
            self._log_tail_diagnostics(diag)
        else:
            # 'mahalanobis' (구 현행, 롤백용): 마할라노비스거리^2 + 페널티.
            scorer, weighted = self._build_scorer(weight_json)
            scorer.fit(win_train)
            if weighted and getattr(scorer, '_feature_scale', None) is not None:
                S = np.diag(scorer._feature_scale).astype(np.float32)
                scorer.cov_inv = (S @ scorer.cov_inv @ S).astype(np.float32)
            # score() 대신 score_components()를 1회 호출(추가 전수패스 금지). total을 선택에
            # 그대로 사용하므로 점수/풀이 score() 사용과 비트 단위로 동일하다(회귀 보장).
            comp = scorer.score_components(combos)
            scores = comp['total']
            pool_idx, blocked = self._select_seen_pool(scores, combos, win_train)
            self._pool_combos = combos[pool_idx]
            self._pool_quality = (-scores[pool_idx]).astype(np.float32)
            # 진단 요약 생성(원본 scores 절대 수정 금지, 전체정렬 금지). 로그 + 캐시 저장.
            diag = self._build_pool_diagnostics(comp, scores, pool_idx, weighted, train_until)
            diag['never_seen_removed'] = blocked
            diag['patterns'] = self._pattern_table(combos, comp['features'], pool_idx, win_train)
            self._log_pool_diagnostics(diag)
            if self.scoring_method == 'hybrid':
                # 화이트박스 설명(표시 전용, 예측 불변): 선택은 마할라(정확도)로 하되, 제거된
                # 극단 예시를 비모수 꼬리확률(tail)로 '왜 버렸는지' 사람이 읽게 설명한다.
                try:
                    _explain = self._log_hybrid_tail_explanations(win_train, combos, scores, pool_idx)
                    # [코드리뷰 2026-06-27 P3] 설명을 diag에 보존 -> 캐시 히트 재실행에서도 재생(표시 일관성).
                    if _explain:
                        diag['hybrid_tail_explain'] = _explain
                except Exception as _he:
                    self.logger.debug(f"[극단풀-하이브리드] tail 설명 생략({_he})")

        diag['uneven'] = uneven
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        try:
            # 원자적 쓰기 (extremeness-pool-1): 임시파일에 쓴 뒤 os.replace로 교체.
            # 동일 파라미터로 동시 build_pool(force) 시 부분 작성된 npz를 읽어
            # 캐시가 깨지는 것을 방지한다. file 핸들로 넘겨 .npz 자동접미사 문제 회피.
            # diagnostics는 JSON 문자열(ensure_ascii=True, 이모지/비ASCII 차단)로 함께 저장.
            diag_str = json.dumps(diag, ensure_ascii=True)
            tmp_cache = cache_path + '.tmp'
            with open(tmp_cache, 'wb') as f:
                # 압축하지 않는다. 후보 798만 개에 80MB 쯤이고, 압축하면 쓰기와 다음 실행의 읽기가 느려진다.
                np.savez(f, combos=self._pool_combos, quality=self._pool_quality, diagnostics=np.array(diag_str))
            os.replace(tmp_cache, cache_path)
            # [코드리뷰 2026-06-27 P2] 같은 (선택방식, 학습회차, K)의 옛 wver npz 정리.
            # 캐시키가 결정적이라 옛 wver는 절대 재로드되지 않지만 디스크에 영구 누적되므로
            # (실측 다수 누적), 새 캐시 저장 직후 동일 prefix의 구버전 파일을 제거한다.
            try:
                _cdir = os.path.dirname(cache_path)
                for _old in glob.glob(os.path.join(_cdir, _prefix + "*.npz")):
                    if os.path.abspath(_old) != os.path.abspath(cache_path):
                        try:
                            os.remove(_old)
                        except OSError:
                            pass
            except Exception:
                pass
        except Exception as e:
            self.logger.warning(f"[극단풀] 캐시 저장 실패({e})")

        return len(pool_idx)

    def _log_rare_diagnostics(self, diag):
        """드문 모습으로 지운 결과를 기록에 남긴다."""
        kept, total, lines = diag['keep'], diag['total'], diag['lines']
        drawn = [line for line in lines if line['cuts']]
        self.logger.info(f"[드문 모습] {total:,}개 가운데 {total - kept:,}개({1 - kept / total:.1%})를 지우고 {kept:,}개를 남김 "
                         f"({diag['train_until']}회까지의 기록으로 모습 {len(lines)}가지 가운데 {len(drawn)}가지에 저마다의 선을 그음)")

        def text(line, cuts):
            return f"{line['label']} {', '.join(cuts) or '선 없음'}"

        self.logger.info("  - 많이 지운 선: " + " / ".join(
            text(line, [f"{cut['text']}({cut['wins']}번, {cut['total']:,}개)" for cut in line['cuts']]) for line in drawn[:6]))
        moved = [f"{text(line, line['before'])} -> {', '.join(cut['text'] for cut in line['cuts']) or '선 없음'}"
                 for line in lines if line['before'] is not None]
        self.logger.info(f"  - {diag['train_until']}회 추첨으로 바뀐 선 {len(moved)}가지" + "".join(f": {' / '.join(moved)}" for _ in moved[:1]))

    def _uneven_numbers(self, bias, filmed):
        """번호 기록과 방송 영상의 감시값을 로그에 남기고, 눈에 띄게 기울여 고를 때는 나오는 정도가 가장 다른 번호 열 개를 [번호, 배율] 로 돌려준다."""
        from src.core import broadcast_watch

        state = ('울림' if bias['on'] else '기울이는 중' if self._tilt >= self.LEAN_LOOSE
                 else '흠이 사라졌거나 이번에 쓰지 않는 추첨기의 것' if bias['value'] >= bias['limit'] else '조용함')
        self.logger.info(f"[추첨기 버릇] 감시값 {bias['value']:.1f}, 문턱 {bias['limit']:.1f} - {state}. "
                         f"이번 추첨에 흠이 있을 가능성 {bias['chance']:.1%}, 번호를 기울이는 정도 {self._tilt:.0%}")
        if filmed['value'] is not None:
            self.logger.info(broadcast_watch.describe(filmed))
        if self._tilt < self.LEAN_LOOSE:
            return []
        lean = self._lean
        uneven = [[int(i) + 1, round(float(np.exp(lean[i])), 2)] for i in np.sort(np.argsort(-np.abs(lean), kind='stable')[:10])]
        self.logger.warning("[추첨기 버릇] 많이 나오는 번호가 든 표를 먼저 고릅니다. 크게 다른 번호: " +
                            ", ".join(f"{number}번 {ratio}배" for number, ratio in uneven))
        return uneven

    def _inputs(self):
        """후보와 묶음을 정하는 재료의 지문: 당첨 기록, 몰림 모형, 방송 기록."""
        from src.core import broadcast_watch, popularity

        files = [os.stat(path).st_mtime_ns if os.path.exists(path) else 0 for path in (popularity.MODEL_PATH, broadcast_watch.PATH)]
        return [row[:2] for row in self.db.get_all_numbers()], self.db.get_numbers_with_bonus(), files

    def outdated(self, latest: int) -> bool:
        """새 회차가 들어왔거나, 후보를 만든 뒤 당첨 기록, 몰림 모형, 방송 기록, 선의 세기, 통과한 단계가 바뀌었으면 True."""
        from src.core import rare_patterns, stage_rules

        return (
            self._train_until < latest
            or (self._made_from is not None and self._made_from != self._inputs())
            or (self._limit is not None and self._limit != rare_patterns.limit_at(self._train_until))
            or (self._stages is not None and self._stages != stage_rules.in_force(self._train_until))
        )

    def _stage_blocked(self, tickets):
        """통과한 단계에 걸리는 조합이면 True."""
        from src.core import stage_rules

        _, draws, bonus = zip(*stage_rules.records(self.db, self._train_until))
        return stage_rules.blocked(tickets, self._stages, draws, bonus)

    def _select_seen_pool(self, scores, combos, win_train):
        """덜 극단적인 순서로 K개를 고르되 역대 한 번도 없던 모습의 조합과 단계 시험을 통과한 기준에 걸리는 조합은 건너뛴다.

        점수만으로 고르면 여러 특징이 평범한 조합 속에 0회 패턴이 조금 남는다(1255회 기준 약 1,400개).
        반환: (풀 인덱스, 점수로는 K 안에 들었지만 0회 패턴이라 뺀 개수)
        """
        from src.core.extremeness_scorer import ExtremenessScorer
        from src.core.occurrence_patterns import never_seen

        size = min(max(self.target_K, 1), len(scores))
        take = min(len(scores), size + max(1000, size // 50))
        while True:
            idx = ExtremenessScorer.select_pool(scores, take)
            unseen = np.concatenate([never_seen(combos[idx[i:i + 500_000]], win_train)
                                     for i in range(0, len(idx), 500_000)])
            kept = idx[~(unseen | self._stage_blocked(combos[idx]) if self._stages else unseen)]
            if len(kept) >= size or take == len(scores):
                break
            take = min(len(scores), take * 2)
        pool_idx = kept[ExtremenessScorer.select_pool(scores[kept], size)]
        inside = np.zeros(len(scores), dtype=bool)
        inside[ExtremenessScorer.select_pool(scores, size)] = True
        removed = int(np.count_nonzero(inside[idx[unseen]]))
        self.logger.info(f"[극단풀] 역대 0회 모습 {removed:,}개를 후보에서 빼고 다음 순위로 채움")
        return pool_idx, removed

    @staticmethod
    def _pattern_table(combos, features, pool_idx, win_train):
        """패턴 값마다 [역대 1등 횟수, 전체 조합 수, 후보에 남긴 수]. 화면 표시용이며 선택에는 쓰지 않는다.

        features 를 주지 않으면 combos 는 남긴 후보이고, 전체 조합 수는 고정 표(stage_value_counts.json)에서 읽는다.
        """
        from src.core.occurrence_patterns import static_values
        from src.core.stage_rules import load_counts

        shown = (('odd_count', '홀수 개수', '개'), ('max_consecutive', '이어진 번호 길이', '개'),
                 ('max_same_last_digit', '끝자리가 같은 번호', '개'), ('max_section_occupancy', '같은 색 공', '개'))
        past = static_values(win_train, [name for name, _, _ in shown])
        everyone = None if features is not None else load_counts()
        if everyone:
            features = static_values(combos, [name for name, _, _ in shown])
        # 길이 1은 이어지거나 겹친 번호가 없다는 뜻이다.
        measured = [(name, label, np.asarray(features[name]), past[name],
                     ['없음' if v == 1 and name != 'odd_count' else f'{v}{unit}' for v in range(7)])
                    for name, label, unit in shown]
        # 합계는 값이 많아 여섯 구간으로 묶는다. 합은 255 이하라 한 바이트로 더하고, 합마다의 구간을 표에서 찾는다.
        section = np.digitize(np.arange(256), [81, 111, 141, 171, 201]).astype(np.uint8)
        names = ['80 이하', '81~110', '111~140', '141~170', '171~200', '201 이상']
        sums = np.zeros(len(combos), dtype=np.uint8)
        for column in combos.T:
            sums += column.astype(np.uint8)
        measured.append(('sum', '번호 여섯 개의 합', section[sums], section[win_train.sum(axis=1)], names))
        table = []
        for name, label, values, wins, texts in measured:
            total, kept, won = ([int(np.count_nonzero(v == i)) for i in range(len(texts))]
                                for v in (values, values if everyone else values[pool_idx], wins))
            if everyone:
                total = [0] * len(texts)
                for value, count in everyone[name].items():
                    total[section[int(value)] if name == 'sum' else int(value)] += count
            table.append({'name': name, 'label': label, 'rows': [
                {'value': texts[i], 'wins': won[i], 'total': total[i], 'kept': kept[i]}
                for i in range(len(texts)) if total[i]]})
        return table

    @staticmethod
    def _removed_extremes(scores, pool_idx, count=5):
        """(후보에서 빠진 조합의 인덱스, 그 가운데 점수가 가장 높은 count개를 높은 순으로). 전체 정렬은 하지 않는다."""
        outside = np.ones(len(scores), dtype=bool)
        outside[pool_idx] = False
        removed = np.flatnonzero(outside)
        count = min(count, len(removed))
        if count == 0:
            return removed, removed
        left = scores[removed]
        top = np.argpartition(left, len(left) - count)[len(left) - count:]
        return removed, removed[top[np.argsort(left[top])[::-1]]]

    # ------------------------------------------------------------------
    # 꼬리확률 제거 진단 (2026-06-07 사용자 채택 - '왜 버렸는지' 투명 표시)
    # ------------------------------------------------------------------
    def _build_tail_diagnostics(self, scorer, scores: np.ndarray,
                                pool_idx: np.ndarray, train_until: Optional[int]) -> dict:
        """비모수 꼬리확률 제거 사유 진단. 제거된 가장 극단 조합 + 특징별 '역사 하위 %' 사유.

        화이트박스 핵심: 마할라노비스(거리 숫자 1개, blackbox)와 달리 '어느 특징이 역사적으로
        하위 몇% 꼬리라 제거됐는가'를 explain()으로 사람이 읽게 표시한다. 표시 전용(예측 불변).
        """
        from src.core.extremeness_scorer import ExtremenessScorer as _ES
        total_n = len(scores)
        keep_n = len(pool_idx)
        removed_n = total_n - keep_n
        removed_mask = np.ones(total_n, dtype=bool)
        removed_mask[pool_idx] = False
        cutoff = float(scores[pool_idx].max()) if keep_n > 0 else float('nan')
        combos_all = _ES.all_combinations()

        # 제거된 가장 극단적 조합 Top-5 + 특징별 사유
        examples = []
        for gi in self._removed_extremes(scores, pool_idx)[1]:
            nums = [int(x) for x in combos_all[gi]]
            ex = scorer.explain(nums)[:3]  # 상위 3개 제거 사유
            examples.append({
                'numbers': nums,
                'score': round(float(scores[gi]), 2),
                'reasons': [[r['feature'], r['tail_pct'], r['tail_side']] for r in ex],
            })

        # 가장자리 제거율 (양끝은 역사상 드물어 데이터 본질적으로 많이 제거됨 - 검증 확인됨)
        has1 = (combos_all == 1).any(axis=1)
        has45 = (combos_all == 45).any(axis=1)
        both = has1 & has45
        edge = {
            'all': round(float(removed_mask.mean()) * 100, 1),
            'n1': round(float(removed_mask[has1].mean()) * 100, 1),
            'n45': round(float(removed_mask[has45].mean()) * 100, 1),
            'both': round(float(removed_mask[both].mean()) * 100, 1) if bool(both.any()) else 0.0,
        }

        pool_sum_mean = 0.0
        pool_odd_mean = 0.0
        if keep_n > 0:
            kc = self._pool_combos.astype(np.int32)
            pool_sum_mean = round(float(kc.sum(axis=1).mean()), 1)
            pool_odd_mean = round(float((kc % 2 == 1).sum(axis=1).mean()), 1)

        return {
            'total': int(total_n), 'keep': int(keep_n), 'removed': int(removed_n),
            'removed_pct': round(float((1 - keep_n / TOTAL_COMBINATIONS) * 100), 1),
            'cutoff': round(cutoff, 2) if keep_n > 0 else None,
            'edge': edge, 'examples': examples,
            'pool_sum_mean': pool_sum_mean, 'pool_odd_mean': pool_odd_mean,
            'method': 'tail_group_max',
            'train_until': int(train_until) if train_until is not None else None,
        }

    def _log_tail_diagnostics(self, diag: Optional[dict]) -> None:
        """꼬리확률 제거 진단을 ASCII/한국어로 로그 출력. diag=None(구캐시)이면 기본만."""
        if diag is None:
            if self._pool_combos is not None:
                keep_n = len(self._pool_combos)
                removed = (1 - keep_n / TOTAL_COMBINATIONS) * 100
                self.logger.info(
                    f"[극단풀-꼬리확률] 형성 완료: {keep_n:,}개 (제거율 {removed:.1f}%) "
                    f"- 진단 없음(구캐시). 재계산(force=True) 시 상세 사유 표시")
            return
        self.logger.info(
            f"[극단풀-꼬리확률] === 역사 꼬리확률 제거 진단 ({diag['total']:,} -> {diag['keep']:,}) ===")
        self.logger.info(
            f"  - 제거: {diag['removed']:,}개 ({diag['removed_pct']}%) | "
            f"컷오프 극단점수: {diag.get('cutoff')} (이 점수 초과분 제거)")
        e = diag.get('edge', {})
        self.logger.info(
            f"  - 가장자리 제거율: 전체 {e.get('all')}% / 번호1 {e.get('n1')}% / "
            f"번호45 {e.get('n45')}% / 1&45 {e.get('both')}% (양끝은 역사상 드물어 데이터본질적 제거)")
        for ex in diag.get('examples', []):
            reasons = ', '.join(f"{f}(역사하위 {p}% {s})" for f, p, s in ex['reasons'])
            self.logger.info(f"  - 제거 {ex['numbers']} score={ex['score']}: {reasons}")
        self.logger.info(
            f"  - 남은 풀 평균: 합계 ~{diag.get('pool_sum_mean')}, "
            f"홀수 ~{diag.get('pool_odd_mean')}개 (역대 당첨 분포 근접)")
        self.logger.info(
            f"  - 점수방식=tail_group_max(비모수 꼬리확률 화이트박스), 학습 ~{diag.get('train_until')}회")

    def _log_hybrid_tail_explanations(self, win_train, combos, scores, pool_idx) -> List[str]:
        """하이브리드 모드: 풀 '선택'은 마할라노비스(정확도)로 하되, '왜 이 극단을 버렸는지'를
        비모수 꼬리확률(tail)로 사람이 읽게 설명한다(표시 전용, 예측 불변).

        마할라가 제거한 가장 극단적인 조합 Top-5에 대해 tail.explain()으로 '어느 특징이
        역사 하위 몇% 꼬리라 극단인지'를 출력한다. 마할라(거리 숫자 1개=blackbox)의 약점인
        '설명 불가'를 보완하는 화이트박스 계층이며, tail은 선택에 전혀 관여하지 않는다.

        [코드리뷰 2026-06-27 P3] 로그 라인을 리스트로 모아 반환한다 -> 호출부가 diag에 직렬화해
        캐시 히트(0.2s 재실행)에서도 동일 설명을 재생(_replay_hybrid_tail_explanations). 과거엔
        재계산 경로에서만 보이고 캐시 히트하는 정상 운영 다수 사이클에선 설명이 통째로 누락됐다.
        """
        from src.core.tail_probability_scorer import TailProbabilityScorer
        # 마할라 점수가 가장 큰(=가장 극단) 제거 조합 Top-5
        extremes = self._removed_extremes(scores, pool_idx)[1]
        if len(extremes) == 0:
            return []
        tail = TailProbabilityScorer(self.db, mode='group_max')
        tail.fit(win_train)
        lines = ["[극단풀-하이브리드] 선택=마할라노비스(정확도), 제거사유는 아래 tail 꼬리확률로 설명(표시전용):"]
        for gi in extremes:
            nums = [int(x) for x in combos[gi]]
            try:
                ex = tail.explain(nums)[:3]
                reasons = ', '.join(
                    f"{r['feature']}(역사하위 {r['tail_pct']}% {r['tail_side']})" for r in ex)
            except Exception:
                reasons = '(설명 계산 실패)'
            lines.append(f"  - 제거 {nums}: {reasons}")
        for ln in lines:
            self.logger.info(ln)
        return lines

    def _replay_hybrid_tail_explanations(self, diag) -> None:
        """캐시 히트 시 빌드 때 diag에 보존한 hybrid tail 제거사유 설명을 그대로 출력(표시 전용).
        [코드리뷰 2026-06-27 P3] 재계산 경로에서만 보이던 화이트박스 설명을 캐시 히트에서도 재생해
        '하이브리드가 약속한 투명성'이 정상 운영 다수 사이클에서 silent 누락되던 것을 해소한다."""
        try:
            lines = (diag or {}).get('hybrid_tail_explain')
        except AttributeError:
            lines = None
        for ln in (lines or []):
            self.logger.info(ln)

    # ------------------------------------------------------------------
    # 극단 제거 진단 (Codex 구조 + Gemini Delta Mean) - 표시 전용, 예측 불변
    # ------------------------------------------------------------------
    def _build_pool_diagnostics(self, comp: dict, scores: np.ndarray,
                                pool_idx: np.ndarray, weighted: bool,
                                train_until: Optional[int]) -> dict:
        """극단 제거 근거 진단 요약 생성.

        통계 방법(Gemini 3.1-pro 채택): '성분 점수 단순 합 비율'은 마할라노비스가
        스케일상 항상 지배하는 착시를 준다. 대신 **Delta Mean**을 쓴다:
          delta_i = mean(성분_i | 제거군) - mean(성분_i | 유지군)
        음수는 0으로 클램프 후 합으로 정규화 -> "무엇이 극단성을 가중시켰는가"의 기여도%.

        주의: 원본 scores를 절대 수정하지 않고, Top-5는 argpartition(전체정렬 금지)로 추출.
        컷오프는 '설명용 수치'일 뿐, 'scores<=cutoff 재선택' 같은 동점 K변동 로직은 쓰지 않는다.
        """
        total_n = len(scores)
        keep_n = len(pool_idx)
        removed_n = total_n - keep_n

        # 유지군/제거군 인덱스 (원본 scores 불변). 평균의 끝자리는 더하는 순서에 달려 있어 둘 다 조합 순서로 둔다.
        removed, extremes = self._removed_extremes(scores, pool_idx)
        kept = np.sort(pool_idx)

        # 컷오프(설명용): 유지된 K개 중 최대 점수 = 컷오프 경계. 이 값 초과분이 제거됨.
        cutoff = float(scores[pool_idx].max()) if keep_n > 0 else float('nan')

        # --- Delta Mean 기여도 (성분: 마할라노비스 + 4개 페널티 차원) ---
        comp_keys = [
            ('마할라노비스', 'mahalanobis2'),
            ('끝자리', 'pen_max_same_last_digit'),
            ('구간몰림', 'pen_max_section_occupancy'),
            ('연속', 'pen_max_consecutive'),
            ('홀짝', 'pen_odd_count'),
        ]
        deltas = {}
        for label, key in comp_keys:
            arr = comp[key]
            if removed_n > 0 and keep_n > 0:
                d = float(arr[removed].mean() - arr[kept].mean())
            else:
                d = 0.0
            deltas[label] = max(0.0, d)  # 음수 클램프
        delta_sum = sum(deltas.values())
        contrib = {}
        for label, _ in comp_keys:
            contrib[label] = (deltas[label] / delta_sum * 100.0) if delta_sum > 0 else 0.0

        # --- 직관 라벨 비율(제거군 대상, 중복 허용) ---
        feats = comp['features']
        intuitive = {}
        if removed_n > 0:
            def share(found):
                """제거군 가운데 해당하는 비율(%) = (전체에서 센 수 - 유지군에서 센 수) / 제거군."""
                return (np.count_nonzero(found) - np.count_nonzero(found[kept])) / removed_n * 100.0

            intuitive['구간 4+몰림'] = share(feats['max_section_occupancy'] >= 4)
            intuitive['끝자리 3+동일'] = share(feats['max_same_last_digit'] >= 3)
            # 홀짝 쏠림: 0,1,5,6 (6홀/6짝/5홀1짝/1홀5짝)
            intuitive['홀짝 쏠림'] = share((feats['odd_count'] <= 1) | (feats['odd_count'] >= 5))
            intuitive['연속 4+'] = share(feats['max_consecutive'] >= 4)
        else:
            intuitive = {'구간 4+몰림': 0.0, '끝자리 3+동일': 0.0, '홀짝 쏠림': 0.0, '연속 4+': 0.0}

        # --- 제거된 가장 극단적 조합 Top-5 ---
        from src.core.extremeness_scorer import ExtremenessScorer as _ES
        combos_all = _ES.all_combinations()
        examples = [{
            'numbers': [int(x) for x in combos_all[gi]],
            'score': round(float(scores[gi]), 2),
            'max_consecutive': int(feats['max_consecutive'][gi]),
        } for gi in extremes]

        # --- 남은 풀 평균(역대 분포 근접 확인용) ---
        pool_sum_mean = 0.0
        pool_odd_mean = 0.0
        if keep_n > 0:
            pool_sum_mean = float(self._pool_combos.sum(dtype=np.int64) / keep_n)
            pool_odd_mean = float(np.count_nonzero(self._pool_combos & 1) / keep_n)

        return {
            'total': int(total_n),
            'keep': int(keep_n),
            'removed': int(removed_n),
            'removed_pct': float((1 - keep_n / TOTAL_COMBINATIONS) * 100.0),
            'cutoff': round(cutoff, 2) if keep_n > 0 else None,
            'contrib': {k: round(v, 1) for k, v in contrib.items()},
            'intuitive': {k: round(v, 1) for k, v in intuitive.items()},
            'examples': examples,
            'pool_sum_mean': round(pool_sum_mean, 1),
            'pool_odd_mean': round(pool_odd_mean, 1),
            'weighted': bool(weighted),
            'train_until': int(train_until) if train_until is not None else None,
        }

    def _log_pool_diagnostics(self, diag: Optional[dict]) -> None:
        """진단 요약을 ASCII/한국어로 로그 출력. diag=None(구캐시/실패)이면 기본만."""
        if diag is None:
            # 구캐시(진단 없음) 또는 파싱 실패: 풀 크기/제거율만 표시.
            if self._pool_combos is not None:
                keep_n = len(self._pool_combos)
                removed = (1 - keep_n / TOTAL_COMBINATIONS) * 100
                self.logger.info(
                    f"[극단풀] 형성 완료: {keep_n:,}개 (제거율 {removed:.1f}%) "
                    f"- 진단 요약 없음(구캐시). 재계산(force=True) 시 상세 진단 표시")
            return

        total_n = diag['total']
        keep_n = diag['keep']
        removed_n = diag['removed']
        removed_pct = diag['removed_pct']
        cutoff = diag.get('cutoff')

        self.logger.info(
            f"[극단풀] === 극단 패턴 제거 진단 ({total_n:,} -> {keep_n:,}) ===")
        cut_str = f"{cutoff}" if cutoff is not None else "N/A"
        self.logger.info(
            f"  - 제거: {removed_n:,}개 ({removed_pct:.1f}%) | "
            f"컷오프 극단점수: {cut_str} (이 점수 초과분 제거)")

        # 기여도(Delta Mean): contrib dict는 삽입 순서 유지(마할라/끝자리/구간/연속/홀짝)
        contrib = diag.get('contrib', {})
        contrib_str = ", ".join(f"{k} {v:.1f}%" for k, v in contrib.items())
        self.logger.info(
            f"  - 제거 근거 기여도(Delta Mean, 유지군 대비 제거군 초과분): {contrib_str}")
        # 홀짝은 마할라노비스(odd_count 특징)와 페널티 양쪽에 들어가 이중계산 가능 -> 명시
        self.logger.info(
            "    (참고: 홀짝은 마할라노비스 특징과 페널티에 모두 반영되어 일부 중복 집계됨)")

        intuitive = diag.get('intuitive', {})
        intu_str = ", ".join(f"{k} {v:.1f}%" for k, v in intuitive.items())
        self.logger.info(f"  - 제거 조합 직관 지표(중복 집계): {intu_str}")

        examples = diag.get('examples', [])
        if examples:
            ex_strs = []
            for ex in examples:
                nums = ex['numbers']
                mc = ex.get('max_consecutive', 0)
                tag = f"(연속{mc})" if mc >= 2 else ""
                ex_strs.append(f"{nums}{tag} score={ex['score']}")
            self.logger.info("  - 제거된 가장 극단적인 조합 예시: " + " / ".join(ex_strs))

        self.logger.info(
            f"  - 남은 풀 평균: 합계 ~{diag.get('pool_sum_mean')}, "
            f"홀수 ~{diag.get('pool_odd_mean')}개 (역대 당첨 분포 근접)")
        self.logger.info(
            f"  - 가중치 {'최적화' if diag.get('weighted') else '균등'}, "
            f"학습 ~{diag.get('train_until')}회")

    # ------------------------------------------------------------------
    @staticmethod
    def _ml_number_signal(ml_predictions) -> Optional[np.ndarray]:
        """ML 예측들에서 번호별 선호도(45,) 추출 (confidence 가중 빈도)."""
        if not ml_predictions:
            return None
        freq = np.zeros(45, dtype=np.float64)
        any_pred = False
        items = []
        if isinstance(ml_predictions, dict):
            # 'combined'은 개별 모델(lstm/ensemble/monte_carlo/bayesian/fractal)의 종합
            # 결과이므로, 개별 모델과 함께 합산하면 같은 신호가 이중 카운팅된다.
            # 따라서 dict 입력에서는 집계 키('combined')를 제외하고 개별 모델만 합산한다.
            _aggregate_keys = {'combined'}
            for _m, preds in ml_predictions.items():
                if _m in _aggregate_keys:
                    continue
                if preds:
                    items.extend(preds)
        elif isinstance(ml_predictions, list):
            items = ml_predictions
        for p in items:
            nums = p.get('numbers', []) if isinstance(p, dict) else []
            conf = p.get('confidence', 0.5) if isinstance(p, dict) else 0.5
            for n in nums:
                if 1 <= n <= 45:
                    freq[n - 1] += conf
                    any_pred = True
        return freq if any_pred else None

    @staticmethod
    def _lexicographic_ticket_ranks(combos):
        """Return exact int32 indices in itertools.combinations(range(1, 46), 6).

        Noncanonical input returns None so typicality can preserve its historical
        equality-based behavior. Work in chunks to avoid an N-by-6 temporary.
        """
        from math import comb

        if combos.ndim != 2 or combos.shape[1] != 6 or not np.issubdtype(combos.dtype, np.integer):
            return None
        choose = np.array([[comb(n, k) for k in range(7)] for n in range(46)], dtype=np.int32)
        ranks = np.empty(len(combos), dtype=np.int32)
        for start in range(0, len(combos), 100000):
            chunk = combos[start : start + 100000]
            if np.any(chunk[:, 0] < 1) or np.any(chunk[:, -1] > 45) or np.any(chunk[:, 1:] <= chunk[:, :-1]):
                return None
            section = ranks[start : start + len(chunk)]
            section.fill(TOTAL_COMBINATIONS - 1)
            for position in range(6):
                section -= choose[45 - chunk[:, position], 6 - position]
        return ranks

    def _ticket_typicality(self, tickets) -> List[float]:
        """각 티켓의 '전형성' 백분위(0~1) 산출 - per-set 정직한 점수용.

        의미: pool_quality(=-극단성, 클수록 덜 극단적=더 전형적)의 풀 내 백분위.
        당첨확률이 아니라 '역대 분포 근접도'다. 풀에서 못 찾으면 0.5(중립).
        대량 발행은 풀의 조합 인덱스를 한 번 계산해 조회한다. 작은 배치와
        비정상 입력은 기존 전수매칭을 유지한다. 백분위 정의는 동일하다.
        """
        if self._pool_combos is None or self._pool_quality is None:
            return [0.5] * len(tickets)
        q = self._pool_quality
        pc = self._pool_combos
        if not hasattr(tickets, "__len__"):
            tickets = list(tickets)
        n = len(q)
        # 몇 장이면 줄을 세우지 않고 센다. 후보 800만 개를 줄 세우면 부를 때마다 0.7초가 든다.
        q_sorted = np.sort(q) if len(tickets) > 7 else None

        def scan(arr):
            if arr.shape == (6,):  # 첫 번호가 같은 줄만 남기고 다음 번호를 본다. 여섯 칸을 한꺼번에 견주면 여덟 배 걸린다.
                match = np.flatnonzero(pc[:, 0] == arr[0])
                for column in range(1, 6):
                    match = match[pc[match, column] == arr[column]]
            else:
                match = np.where((pc == arr).all(axis=1))[0]
            if not len(match):
                return 0.5
            below = np.count_nonzero(q < q[match[0]]) if q_sorted is None else np.searchsorted(q_sorted, q[match[0]])
            return float(below / max(n, 1))

        pool_ranks = self._lexicographic_ticket_ranks(pc) if len(tickets) > 7 else None
        if pool_ranks is None:
            return [scan(np.array(sorted(int(x) for x in t), dtype=pc.dtype)) for t in tickets]

        # Stable ordering preserves the old scanner's first matching row when
        # duplicate pool tickets carry different qualities. No cross-call cache
        # is used: replacing or modifying a pool/quality array remains observable.
        order = None
        if np.any(pool_ranks[1:] < pool_ranks[:-1]):
            order = np.argsort(pool_ranks, kind="stable")
            pool_ranks = pool_ranks[order]

        out = np.full(len(tickets), 0.5, dtype=np.float64)
        canonical = []
        ticket_indices = []
        for index, ticket in enumerate(tickets):
            arr = np.array(sorted(int(x) for x in ticket), dtype=pc.dtype)
            if arr.shape == (6,) and arr[0] >= 1 and arr[-1] <= 45 and np.all(arr[1:] > arr[:-1]):
                canonical.append(arr)
                ticket_indices.append(index)
            else:
                out[index] = scan(arr)
        if canonical:
            query_ranks = self._lexicographic_ticket_ranks(np.asarray(canonical, dtype=pc.dtype))
            positions = np.searchsorted(pool_ranks, query_ranks)
            found = positions < len(pool_ranks)
            found[found] &= pool_ranks[positions[found]] == query_ranks[found]
            pool_indices = positions[found] if order is None else order[positions[found]]
            out[np.asarray(ticket_indices)[found]] = np.searchsorted(q_sorted, np.asarray(q)[pool_indices]) / max(n, 1)
        return out.tolist()

    def bundle(self, count: int, include=(), seed=None, held=()) -> List[Dict]:
        """한 사람이 살 count장: 하나라도 5등 이상일 확률이 가장 높게 서로 덜 겹치고, 같은 조건이면 덜 몰린다.

        부를 때마다 다르며 발행 기록에는 남기지 않는다. 발행 목록은 여러 사람이 함께 보므로 따로 고르게 퍼뜨린다.
        include 의 번호가 모두 든 조합만 고르며, 그런 조합이 count장보다 적으면 빈 목록을 돌려준다.
        held 는 앞에 골라 둔 표다. 다시 내지 않고, 그 표까지 합쳐 확률이 가장 높게 이어 고른다.
        """
        from src.core import ball_bias, popularity
        from src.core.diversity_selector import least_shared

        if self._bundle_pool is None or self._bundle_pool[2] is not self._pool_combos:
            model = popularity.load_model(cutoff=self._train_until)
            if model is None:
                raise RuntimeError("몰림 모형이 없어 묶음을 고를 수 없습니다")
            ranked, crowd = np.sort(self._pool_quality), popularity.crowding(self._pool_combos, model)
            self._bundle_pool = (crowd, np.searchsorted(ranked, self._pool_quality) / len(ranked), self._pool_combos, {})
        crowd, typicality, pool, ready = self._bundle_pool
        found = None if include else ready.get(count)  # 번호를 정하지 않으면 늘 같으므로 한 번만 추린다.
        if found is None:
            # 정한 번호부터 찾는다. 전형성으로 반을 먼저 버리면 후보가 있는데도 모자란다고 답하게 된다.
            found = np.arange(len(pool))
            for number in include:
                found = found[(pool[found] == number).any(axis=1)]
            if len(found) < count:
                return []
            least = 40 * count
            if self._tilt == 1:  # 흠이 있는 쪽이 더 그럴듯하면 가장 많이 나올 조합에서 고른다.
                keep = max(ball_bias.KEEP * len(found) // len(pool), least)  # 번호를 정해 넣었으면 같은 비율로 좁힌다.
                found = found[ball_bias.likely(pool[found], self._pool_quality[found], self._lean, keep)]
            drop = max(min(len(found) // 2, len(found) - least), 0)
            found = found[typicality[found] >= np.partition(typicality[found], drop)[drop]]  # 값이 같은 조합은 함께 넣는다
            size = max(int(len(found) * self.BUNDLE_SHARE), least)
            if size < len(found):
                found = found[np.argpartition(crowd[found], size - 1)[:size]]
            if not include:
                ready[count] = found
        generator = np.random.default_rng(seed)
        few = len(found) <= self.BUNDLE_LOOK
        if not few:  # 매번 다른 일부만 보면 빠르고, 여러 방문자가 같은 조합을 받는 일도 줄어든다.
            found = generator.choice(found, self.BUNDLE_LOOK, replace=False)
        for ticket in held:
            found = found[(pool[found] != sorted(ticket)).any(axis=1)]
        if len(found) < count:
            return []
        quiet = np.argsort(np.argsort(crowd[found])) / len(found)
        if few:  # 번호를 정해 넣어 조합이 적으면 무작위를 절반 섞어야 부를 때마다 다른 묶음이 나온다.
            quiet = (quiet + generator.random(len(found))) / 2
        chosen = found[least_shared(pool[found], count, generator, quiet, held)]
        return [{'numbers': pool[i].tolist(), 'crowding': round(float(crowd[i]), 3),
                 'confidence': round(0.5 + 0.45 * float(typicality[i]), 4)} for i in chosen]

    def predict(self, num_sets: int = 5, ml_predictions=None,
                ml_beta: float = 0.4, seed: int = 42, ml_signal=None,
                prior_tickets=None) -> List[Dict]:
        """최종 num_sets개 예측 생성. 반환: [{'numbers','confidence','source'}, ...]

        이미 나간 표들이 덮지 못한 추첨을 가장 많이 새로 덮는 표를 고른다(diversity_selector.widest). 한 번에 고른 표끼리는
        번호가 겹치지 않는다(흠이 있다고 보고 고를 때는 예외). 7장 이하에서는 이 표들의 정확한 3개+/4개+ 적중 확률을 portfolio_probability 에 넣는다.
        균등 추첨을 가정한 값이며 confidence(전형성)와 다르다.

        Args:
            prior_tickets: 이 회차에 이미 발행한 조합들. 다시 내지 않고, 그 조합들이 덮은 추첨을 피한다.
                LOTTO_GLOBAL_COVER=0 이면 다시 내지 않기만 한다.
        """
        from src.core import popularity
        from src.core.diversity_selector import DiversitySelector, FrequencyAnalyzer, widest
        from src.core.prize_probability import portfolio_probability

        if isinstance(num_sets, bool) or not isinstance(num_sets, (int, np.integer)) or num_sets < 0:
            raise ValueError("num_sets must be a nonnegative integer")
        if num_sets == 0:
            return []
        if self._pool_combos is None:
            self.build_pool()

        # 번호 가중치 (빈도/최근성 + ML 신호)
        fa = FrequencyAnalyzer(self.db)
        # [2026-07-04] ml_signal(45벡터) 직접 주입 지원: bulk 예측이 주간에 계산·저장한 ML 신호를
        # 재사용해 ML 모델 재실행 없이 정식 예측을 100% 재현한다(ML 신호는 회차 고정=결정적).
        # 미지정이면 기존대로 ml_predictions에서 추출(정식 경로 완전 불변).
        ml_sig = ml_signal if ml_signal is not None else self._ml_number_signal(ml_predictions)
        weights = fa.compute_weights(until_round=self._train_until, spread=self.spread,
                                     ml_signal=ml_sig, ml_beta=ml_beta if ml_sig is not None else 0.0)

        issued, broken = set(), 0
        for ticket in (() if prior_tickets is None else prior_tickets):
            try:
                issued.add(DiversitySelector._canonical_ticket(ticket))
            except (TypeError, ValueError, OverflowError):
                broken += 1
        if broken:
            self.logger.warning(f"[극단풀] 손상된 기발행 조합 {broken}건 제외")

        def standard(values):
            return (values - values.mean()) / (values.std() or 1)

        def codes(combos):
            return np.bitwise_or.reduce(np.int64(1) << np.asarray(combos, np.int64).reshape(-1, 6), axis=1)

        pool, quality = self._pool_combos, self._pool_quality
        size = min(max(int(len(pool) * self.DRAW_SHARE), self.DRAW_LEAST), self.DRAW_MOST)
        # 뽑은 차례 그대로 둔다. 새로 덮는 수가 같으면 앞의 것을 고르므로, 번호 순으로 세우면 첫 표가 늘 1, 2, 3 으로 시작한다.
        some = np.random.default_rng(seed).permutation(len(pool)) if len(pool) <= size \
            else np.random.default_rng(seed).choice(len(pool), size, replace=False)
        pool, quality = pool[some], quality[some]
        fresh = ~np.isin(codes(pool), codes(sorted(issued)))
        pool, quality = pool[fresh], quality[fresh]
        model = popularity.load_model(cutoff=self._train_until)
        power = self.QUIET_POWER * min((len(issued) + self.QUIET_START) / self.QUIET_FROM, 1)
        cost = popularity.crowding(pool, model).astype(float) ** power if model and len(pool) else np.ones(len(pool))
        rank = np.searchsorted(np.sort(quality), quality)
        like = standard(weights[pool.astype(np.int64) - 1].mean(axis=1)) + self.COMMON * standard(rank) if len(pool) else rank
        avoid = sorted(issued) if os.environ.get('LOTTO_GLOBAL_COVER', '1') != '0' else []
        if self._tilt:  # 많이 나올 번호가 든 표를 먼저
            cost = cost / np.exp(self._tilt * self.LEAN_POWER * self._lean[pool.astype(np.int64) - 1].sum(axis=1))
        # 5장끼리 겹치는 것을 막으면 많이 나올 번호를 한두 장에만 넣게 된다. 흠이 꽤 그럴듯할 때만 허락한다.
        chosen = widest(pool, cost, like, avoid, num_sets, self.KEEP, apart=self._tilt < self.LEAN_LOOSE)
        tickets = [tuple(sorted(map(int, pool[i]))) for i in chosen]
        portfolio_summary = None
        if tickets and num_sets <= 7:
            portfolio_summary = {
                **portfolio_probability(tickets), 'scope': 'current_batch',
                'objective': 'at_least_one_ticket_with_three_or_more_matches', 'selection': 'widest_new_coverage',
                'four_plus': portfolio_probability(tickets, min_matches=4),
            }
        rep = DiversitySelector.coverage_report(tickets)

        # [2026-06-05] 정직한 per-set 점수: 모든 세트를 0.5(50%)로 고정하던 것을 '전형성 점수'로 교체.
        # 의미: 당첨확률이 아니라 "이 세트가 역대 당첨 분포에 얼마나 가까운가(=극단 회피도)"의 백분위.
        # 근거: pool_quality(=-극단성)가 클수록 덜 극단적/더 전형적. 풀 내 백분위를 50~95% 로 표시.
        # NO FAKE DATA: 가짜 '당첨확률'이 아니라 실제로 계산되는 전형성 지표.
        # 주의(정직성): 이 함수가 반환하는 dict 는 키 'confidence' 만 가지며, '당첨확률 아님'
        #   같은 disclaimer 라벨 자체를 emit 하지 않는다. 그 disclaimer 는 표시 계층
        #   (대시보드 툴팁 / main.py 백테스트 요약)에서 부착된다.
        typ = self._ticket_typicality(tickets)

        # 앞 이름은 지난 기록과 화면이 함께 쓰므로 그대로 두고, 지우는 방식만 뒤에 적는다.
        way = ', rare' if self.scoring_method == 'rare' else ''
        src = f"ExtremePool-Diversity(K={len(self._pool_combos)//1000}K, cover={rep['unique_numbers']}/45{way})"
        out = []
        for t, ty in zip(tickets, typ):
            prediction = {
                'numbers': sorted(int(x) for x in t),
                'confidence': round(0.5 + 0.45 * ty, 4),  # 전형성 백분위 -> 50~95% 표시(중립 50 고정 탈피)
                'source': src,
                'in_pool': True,
            }
            if portfolio_summary is not None:
                prediction['portfolio_probability'] = portfolio_summary
            out.append(prediction)
        self.logger.info(f"[극단풀] {len(out)}세트 생성: 커버 {rep['unique_numbers']}/45번호, "
                         f"티켓간 최대겹침 {rep['max_pairwise_overlap']}")
        return out
