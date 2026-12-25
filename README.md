# 로또 번호 예측 시스템

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/jungmanyoon/LOTTO-CLAUDECODE/actions/workflows/tests.yml/badge.svg)](https://github.com/jungmanyoon/LOTTO-CLAUDECODE/actions/workflows/tests.yml)

역대 1등 번호를 모습 124가지로 나눠 세고, **모습마다 선을 따로 그어 1등이 한 번도 안 나온 값이 하나라도 있는 조합을 제거**합니다.
8,145,060개 중 약 798만 개를 남기고(약 2% 제거), 남은 후보에서 이미 낸 표가 덮지 못한 추첨을 가장 많이 덮는 5장을 서로 겹치지 않게 고릅니다.
새 당첨 회차가 들어오거나 과거 데이터가 정정되면 풀을 다시 만듭니다.

> **당첨 확률을 높이지 않습니다.** 로또는 매 회차 독립 추첨이며 1등 확률은 1장당 1/8,145,060으로, 이 시스템이 내는 번호도 동일합니다.
> 개별 조합의 예측 우위는 입증되지 않았습니다. 희귀 조건 검증은 과거 자료에 대한 선별이며 미래 보장은 아닙니다.
> 같은 5게임의 분산에 따른 묶음 당첨확률은 정확히 계산하고, 실제 당첨률과 구분합니다.

### 예측 풀 방식

기본 운영 방식은 [1등이 안 나온 모습만 지우기](docs/RARE_PATTERNS.md)입니다. 메인·대시보드·대량 생성이 같은 후보를 씁니다.
선은 모습마다 다르고 새 회차마다 다시 긋습니다. 예를 들어 지난 1등과 6개 모두 같은 조합은 지우고(1,254번 가운데 0번), 5개 같은 조합은 남깁니다(21번).
얼마나 세게 지울지는 되돌려 시험이 정합니다. 최근 750회에서 그 앞 기록만으로 지웠을 때 실제 1등이 5% 넘게 지워지지 않는 세기 가운데 가장 많이 지우는 것을 씁니다.
2026-12-24까지는 평균에서 먼 정도를 합친 극단성 점수로 150만 개를 남겼습니다. `LOTTO_SCORING_METHOD=hybrid`로 되돌릴 수 있습니다.

발행할 때는 사람들이 덜 사는 것으로 추정되는 쪽과 흔한 모습 쪽을 먼저 고릅니다. 화면의 묶음 고르기는 같은 장수로 하나라도
5등 이상일 확률이 높아지게 서로 최대한 덜 겹치는 조합을 고르고, 같은 조건이면 사람들이 덜 사는 쪽을 씁니다. '5장 더 고르기'는 앞에 고른 표와도 덜 겹치게 이어 고릅니다.
등수별 당첨 게임 수로 배운 [몰림 모형](configs/popularity_model.json)은 주간 작업이 새 회차마다 갱신합니다.
근거와 채점 방법은 [덜 나눠 갖는 번호와 덜 겹치는 묶음](docs/POPULARITY_AND_BUNDLES.md)에 있습니다.

새 회차마다 세 가지를 자동으로 다시 잽니다. 모습마다의 선, 선을 더 세게 그었을 때 실제 1등이 몇 번 지워지는지(세기 아홉 가지), 모습 124개를 단계별로 바꿔 가며 지웠을 때의 성적입니다.
우연으로 보기 어려울 만큼 1등이 덜 걸린 단계는 다음 후보부터 자동으로 빠집니다. 화면의 '제외 내역'에서 볼 수 있고,
전수 시험 기록은 [패턴 단계 시험](docs/STAGE_TESTS.md)에 있습니다.
지난 회차 번호를 더하고 곱해 다음 회차와 견준 공식 1,722만 개의 결과는 [회차끼리 계산하는 공식 시험](docs/ROUND_FORMULAS.md)에 있습니다.
추첨 장치, 날씨, 시간 흐름, 인공지능 판별 등 아홉 곳에서 찾은 패턴과 이어졌는지는 [패턴 지도](docs/PATTERN_MAP.md)에 있습니다.
추첨기나 공에 흠이 생겨 어떤 번호가 더 나오기 시작하면 알아채고 그쪽 위주로 고르는 장치는 [추첨기 버릇 감시](docs/BALL_BIAS.md)와
[방송으로 공 지켜보기](docs/BROADCAST_WATCH.md)에 있습니다. 지금은 둘 다 조용합니다.

### 이력 필터 방식 (선택)

`LOTTO_POOL_MODE=historical_filters`를 지정하면 역사 패턴별 필터를 씁니다. 이 방식의 기본 정책은 `occurrence_exclusion`과 **자동 임계값 최적화**입니다. 공통 0~50%를 0.1% 간격으로
비교하고, 기존 19계열과 확장 43계열의 개별값도 탐색합니다. 이전 60회에서 후보를 만들고
뒤 30회에서 고른 뒤, 실제 필터와 Bayesian·AI·균등 선택 중 채택된 순위 방식으로 번호를 생성합니다.
각 과거 회차의 통계와 모델은 해당 회차 이전 자료로만 계산합니다. 미출현 조건도 실제로 제외합니다.
사용자가 드문 회차의 탈락을 감수하는 방식으로, 우월성 검증 실패를 이유로 전체 필터를 끄지 않습니다.
조건별 제거량과 중복을 뺀 합집합 제거량, 순차 재현에서 놓친 회차를 별도로 기록합니다.

```bash
# 고정된 자료로 8,145,060개 전수 대조 (새 출력 폴더 사용)
python -m src.scripts.audit_occurrence_exclusion --snapshot reports/bulk_replay_1000_20260905/replay/draws.snapshot.json --config configs/historical_filter_policy.yaml --train-until 1236 --output-dir reports/my_occurrence_audit
```

[설정 파일](configs/historical_filter_policy.yaml)에서 `automatic-thresholds: false`로 설정하면
`occurrence-cutoff-percent`와 `occurrence-family-overrides`에 지정한 값을 고정 사용합니다.
[자동 임계값·학습 순서·1,000장 검증 방법](docs/AUTOMATIC_THRESHOLDS.md)을 참고하세요.
[2026-09-05~06 실제 30,000세트 결과와 전체 로그](reports/automatic_thresholds_20260905/RESULTS.md):
이전 고정 0% 경로의 전체 당첨 678건 대비 이번 818건. 4등 이상은 61→53건으로 줄었으며,
임계값은 탐색 후 공통 0%가 선택되었습니다. 미래 당첨 확률 개선이 입증된 결과는 아닙니다.
[추가 임계값 2,008개 비교 결과](reports/threshold_sweep_20260906/report/index.html)와
[빠른 반복 검증 실행 방법](docs/THRESHOLD_SWEEP.md): 1207~1236회를 공통 0~50% 및 개별 설정으로 재검사했습니다.
같은 AI 방식에서 0.5%는 총 835건·4등 이상 57건, 4.4%는 총 861건·4등 이상 43건이었습니다.
4.4%는 실제 6개 당첨조합을 30회 중 21회 제외했습니다. 사후 최고 성적으로 운영값을 자동 교체하지 않았습니다.
[필터 순서·공동 탈락률·새 선택 방법 비교](docs/BALANCED_METHOD_COMPARISON.md)는
62계열의 개별 임계값, 트리·조합 패턴 순위, 필터 통과 후 세트 중복 조절을 세 구간에서 재현합니다.
각 구간의 이전 60회 튜닝·30회 선택과 다음 30회 평가를 구분하며, 운영 채택 조건을 결과 확인 전에 고정합니다.
[실제 90회 비교 결과](reports/balanced_methods_20260906/RESULTS.md): 새 자동 선택은 기존과 같은
2,078건·4등 이상 133건으로 우위가 확인되지 않았고 운영 설정을 유지했습니다.
동일 필터에서 ML·베이지안·트리·조합 패턴·균등·혼합과 세트 중복 조절의 12가지 결과도 제공합니다.
[전체 필터 공동 탐색·후보 학습 비교](docs/ALL_FILTER_STUDY.md)는 모든 계열의 조건과 새 시간 특징을
공동 탐색하고, 동일 필터에서 기존 8가지 방식 및 필터 생존 후보를 학습한 모델을 비교합니다.
[최근 통계 구간과 필터별 선택 검증](docs/ROLLING_FILTERS.md)은 30·60·90·120·200회 발생 통계를
각각 계산하고, 직전 예측에서 보존을 확인한 필터·기간 설정을 결합합니다.
매치 등 특성은 당시 전체 이력을 참조하며, 최근 구간의 발생률과 다음 회차 보존율을 구분합니다.
[전체 이력 무손실 비교 기준](docs/ZERO_LOSS_FILTERS.md)도 별도로 확인할 수 있습니다.
[95%·90% 공동 보존 목표 비교](docs/JOINT_PRESERVATION_TARGETS.md)는 모든 필터의 합집합 손실을
최근 다섯 구간에서 제한하고, 후보 제거 상한 유무에 따른 실제 다음 회차 보존과 전수 제외량을 비교합니다.
[조건부 발생률·선택 후 확인 검증](docs/CONDITIONAL_PRESERVATION.md)은 실제 문맥 관측 횟수와
불확실성을 반영하고, 20,000개 선택 표본과 10,000개 확인 표본을 분리해 후보 제거량을 측정합니다.

[조건별 전수 제외·공동 손실 조사](docs/LITERAL_FILTER_TRADEOFFS.md)는 연속수 ≥6·≥5·≥4를 독립 선택으로
추가해 매치·홀짝과 함께 2,048개 설정을 모두 비교합니다. [실제 결과](reports/literal_filter_tradeoffs_20260906/REPORT.md)와
[전체 1,846조건 단독 제거량](reports/literal_filter_tradeoffs_20260906/all_conditions_exact.csv)을 확인할 수 있습니다.

[제외 조건을 직접 선택하는 검증](docs/DISCRETE_CONDITION_COMPARISON.md)은 매치 4상태와 홀짝 128상태를
직접 비교하고, 다른 필터의 구체적 조건도 추가·해제합니다. ExtraTrees·GaussianNB를 포함한 8개 방식의
동일 필터 비교와 모델별 필터 선택을 구분하며, 회차당 1,000세트와 기존 결과의 출처 해시를 유지합니다.
[실제 직접 조건 비교 결과](reports/discrete_conditions_20260906/REPORT.md): 주 자동 선택은 5등 이상
2,070건·4등 이상 132건으로 기존 2,078건·133건보다 개선되지 않았습니다. 같은 필터에서 ML은
2,230건·133건, GaussianNB는 2,141건·164건으로 목표별 차이가 있었으며 운영 설정은 교체하지 않았습니다.
0회는 미래 확률 0의 뜻이 아니며, 연속 조건의 관측 기회가 0인 경우 발생률은 `null`로 구분합니다.
원본 범위형 필터는 과거 범위 바깥을 제외하며, 범위 안의 미출현 실수값을 전부 제외하지 않습니다.
이전 `joint_occurrence`는 명시적으로 선택할 수 있는 별도 비교 방식입니다.
기존 1%/5% 손실 한도는 명시적으로 `strategy: screened_rarity`를 선택한 경우에만 사용합니다.
수정 내용과 제외 정의는 [발생률 제외 정책 문서](docs/OCCURRENCE_EXCLUSION.md)를 참고하세요.

### 실측 성능 감사

```bash
python -m src.scripts.audit_prediction_performance --simulations 20000
```

당첨 DB와 예측 DB를 읽기 전용으로 열어 **판매 마감(추첨일 20:00 KST) 전 생성된 유효 조합**만
다시 대조합니다. 5등과 5등 이상을 구분하며, 같은 회차의 번호 겹침을 유지한 무작위 추첨과 비교합니다.
결과는 `reports/prediction_performance_audit.json`에 저장합니다. 입력 경로는 `--predictions-db`,
`--lotto-db`, 보고서 경로는 `--output`, 재현용 시드는 `--seed`로 지정할 수 있습니다.
시간대가 불명확한 과거 기록은 성능 집계에서 제외하고, 신규 예측에는 `+09:00`을 명시해 저장합니다.

최종 선택기는 기발행 조합을 직접 제외하고, 후보를 먼저 샘플링해 큰 풀 전체의 객체 복사를 줄입니다.
`LOTTO_GLOBAL_COVER=0`은 이미 낸 표가 덮은 추첨을 빼고 세는 것만 끄며, 동일 조합 재발행 방지는 유지합니다.
트리플 커버리지는 분산 지표이고 게임당 당첨확률은 아닙니다.
[2026-09-05 원인 분석·검증 보고서](docs/PREDICTION_PERFORMANCE_20260905.md)를 참고하세요.

## 🚀 Quick Start

```bash
# 한 사이클 실행 후 종료
python main.py --once

# 상주 모드 (계속 켜두기)
python main.py              # 대시보드 http://127.0.0.1:5001 및 새 회차 감지 유지

# 테스트 실행
python -m pytest tests/ --no-cov     # 커버리지까지 재려면 --no-cov 를 뺀다(목표 70%, 2026-12-25 현재 약 53%)

# 캐시/모델 오류 해결
python src/scripts/clear_model_cache.py
```

## 🏗️ 아키텍처 개요

```
┌─────────────────────────────────────────────────────────────────┐
│                    Main Application (main.py)                    │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐              │
│  │   Data      │  │   Filter    │  │    ML       │              │
│  │ Collection  │→ │   System    │→ │ Prediction  │→ Dashboard   │
│  │  (Auto)     │  │(16 Filters) │  │  (5 Models) │   (5001)     │
│  └─────────────┘  └─────────────┘  └─────────────┘              │
├─────────────────────────────────────────────────────────────────┤
│           Background: ThresholdOptimizer (Optuna TPE)           │
│           Auto-Learning: SmartAutoLearning (24h cycle)          │
└─────────────────────────────────────────────────────────────────┘
```

**핵심 데이터 흐름**: 데이터 수집 → 전체 814만 조합의 모습 124가지를 역대 1등과 견줌 → 모습마다 그은 선을 하나라도 넘으면 제외(약 798만 개 유지) → 이미 낸 표가 덮지 못한 추첨을 많이 덮는 5장을 번호가 겹치지 않게 선택 → 실제 당첨 성적 기록

📖 **상세 아키텍처**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## 🎯 주요 기능

### 1. 완전 자동화 시스템
- **자동 데이터 수집**: 동행복권에서 최신 당첨번호 수집 (1186+ 회차)
- **새 회차 자동 감지**: 프로그램 실행 중 새 당첨번호 발표 시 자동 업데이트
- **백그라운드 최적화**: Optuna TPE를 이용한 무한 파라미터 최적화 (140개 조합 사이클)
- **자동 롤백**: 성능 저하 시 자동 복구 (>10% 저하 감지)

### 2. 16종 필터링 시스템

| 카테고리 | 필터 | 설명 |
|---------|------|------|
| **필수** | odd_even, consecutive, sum_range, max_gap | 항상 적용 |
| **완화가능** | average, prime_composite, fixed_step, multiple | ML 예측 시 완화 |
| **분석** | ten_section, digit_sum, dispersion, last_digit | 분포 분석 |
| **수열** | arithmetic_sequence, geometric_sequence | 수열 패턴 |
| **구간** | section, match | 구간/일치 패턴 |

### 3. ML/AI 예측 모델

| 모델 | 방식 | 특징 |
|------|------|------|
| **LSTM** | 시계열 | 50회차 시퀀스 학습 |
| **앙상블** | RF + XGBoost + NN | 3개 모델 결합 |
| **Monte Carlo** | 시뮬레이션 | 6,000회, 8 워커 병렬 |
| **베이지안** | 확률 추론 | 사후 확률 계산 |
| **프랙탈** | 카오스 이론 | 비선형 패턴 분석 |

### 4. 웹 대시보드

- **자동 시작**: main.py 실행 시 포트 5001에서 자동 시작
- **실시간 예측**: 예측 결과 실시간 표시
- **온디맨드 생성**: "새 예측 생성" 버튼으로 언제든 5세트 예측 생성

## 📋 요구사항

- **Python**: 3.11 (서버, 매시 작업, 자동 시험이 모두 3.11)
- **OS**: Windows (권장), Linux/Mac 지원
- **메모리**: 4GB+ 권장 (8GB+ 최적)
- **저장공간**: ~2.5GB (모델 캐시 1.7GB + 데이터베이스 500MB)
- **포트**: 5001 (Flask 대시보드)

### 핵심 패키지

| 패키지 | 용도 |
|-------|------|
| tensorflow>=2.8.0 | LSTM 모델 |
| scikit-learn>=1.0.0 | 앙상블 모델 |
| xgboost>=1.5.0 | 그래디언트 부스팅 |
| optuna>=3.0.0 | 하이퍼파라미터 최적화 |
| flask>=2.0.0 | 웹 대시보드 |
| pytz | 한국 시간대 (KST) |

## 🚀 설치 방법

```bash
# 1. 저장소 클론
git clone https://github.com/jungmanyoon/-_CLAUDE-CODE.git
cd -_CLAUDE-CODE

# 2. 의존성 설치
pip install -r requirements.txt

# 3. 실행 (모든 기능 자동 시작)
python main.py
```

## 💻 사용법

### 기본 실행

```bash
python main.py                      # 기본 상주 모드
python main.py --once               # 한 사이클
python main.py --fetch-only --once  # 공식 추첨 결과 수집과 상태 갱신
```

기본 실행은 대시보드와 스케줄러를 유지합니다. 프로젝트의 토요일 20시 한국 시간 마감 규칙에
걸리거나 공식 회차 동기화에 실패하면, 스케줄러가 살아 있는 동안 다음 확인을 기다립니다.
단발 실행은 오류를 종료 코드로 알립니다. 수집 성공과 패턴·필터·ML 완료는 따로 기록합니다.
중간에 빠진 회차도 수집하며, 이력이 불완전하면 예측 저장을 막습니다.

주간 작업은 예측 단계가 성공한 뒤 필수 DB와 예측 결과를 등록합니다. ML 신호와 점수 정책은
파일이 있을 때만 추가합니다. 점수 정책 독자는 정책 내부에 포함된 곡선과 해시를 확인합니다.
구형 정책에서 검증할 수 없는 별도 곡선은 표시하지 않습니다. 구형 앙상블의 새 저장본은
`ensemble_snapshot.pkl` 하나에 모델·스케일러·학습 회차를 함께 담습니다. 점수 모드의
`filtered_ensemble_snapshot.pkl`에는 번호 매핑도 함께 저장합니다. 기존 분리 파일은
새 저장본이 없을 때 읽습니다. 필수 모델이 빠졌거나 기존 풀 저장본을 읽을 수 없으면
재학습이 필요합니다. 대시보드의 Optuna DB 조회는 가장 최근 시도가 있는 풀 실험으로 한정합니다.

### 명령행 옵션

| 옵션 | 설명 |
|------|------|
| `--skip-fetch` | 데이터 수집 건너뛰기 |
| `--ml-only` | ML/AI 분석만 수행 |
| `--no-parallel` | 병렬 처리 비활성화 |
| `--lstm` | LSTM 모델만 사용 |
| `--no-ensemble` | 앙상블 모델 제외 |
| `--no-monte-carlo` | Monte Carlo 시뮬레이션 제외 |

### 유틸리티 스크립트

```bash
# 테스트
python -m pytest tests/                    # 전체 테스트
python -m pytest tests/ -k "test_name"     # 특정 테스트
python -m pytest --cov=src tests/          # 커버리지 포함

# 유지보수
python src/scripts/clear_model_cache.py    # 모델 캐시 정리
python src/scripts/auto_cache_cleaner.py   # 자동 캐시 정리

# 모니터링
python src/scripts/check_optimization_status.py  # 최적화 상태 확인
python src/scripts/analyze_filters.py            # 필터 효과 분석
```

## 📁 프로젝트 구조

```
├── main.py                      # 메인 실행 파일 (F5 엔트리포인트)
├── config.yaml                  # 시스템 설정 (워커, 배치 크기)
├── configs/
│   └── adaptive_filter_config.yaml  # 필터 설정 (Single Source of Truth)
├── src/
│   ├── core/                    # 핵심 모듈
│   │   ├── db_manager.py        # 데이터베이스 관리 (Singleton)
│   │   ├── filter_manager.py    # 필터 오케스트레이션
│   │   ├── threshold_manager.py # 임계값 관리 (Singleton, Observer)
│   │   ├── performance_metrics.py # 성능 메트릭 (Single Source)
│   │   └── threshold_optimizer.py # Optuna 최적화
│   ├── filters/                 # 16개 필터 구현
│   │   ├── base_filter.py       # 기본 필터 클래스
│   │   └── *_filter.py          # 개별 필터들
│   ├── ml/                      # ML 모델
│   │   ├── lstm_predictor.py    # LSTM 시계열 예측
│   │   └── ensemble_predictor.py # 앙상블 모델
│   ├── probabilistic/           # 확률 모델
│   │   ├── monte_carlo_simulator.py
│   │   └── bayesian_inference.py
│   ├── advanced/                # 고급 분석
│   │   └── fractal_pattern_analyzer.py
│   ├── scripts/                 # 유틸리티 스크립트
│   │   └── enhanced_dashboard_v2.py  # 웹 대시보드
│   └── utils/                   # 유틸리티
├── tests/                       # 테스트
├── data/                        # 데이터베이스 파일
├── cache/                       # 모델 캐시 (~1.7GB)
├── logs/                        # 로그 파일
└── docs/                        # API 문서 (Sphinx)
```

## 🔧 성능 최적화

| 구성요소 | 설정 | 비고 |
|---------|------|------|
| **FilterManager** | 12 워커 | 75% CPU 활용 |
| **배치 크기** | 60,000 조합 | 31GB 메모리 최적화 |
| **Monte Carlo** | 6,000 시뮬레이션, 8 워커 | 병렬 처리 |
| **캐시 전략** | 7일 TTL, 1.7GB+ | LRU 캐시 |

### 성능 지표

- **초기 실행**: 5-10분 (데이터 수집 + 학습 + 필터링)
- **이후 실행**: 2-3분 (캐시 활용)
- **필터 효율**: ~96.3% 감소 (8.14M → 300K)
- **백테스트 정확도**: 0.8-1.5 평균 일치 (허용 범위: 0.6-2.0)

## 📊 분석 결과 예시

```
필터링 결과: 8,145,060 → 298,423 조합 (96.3% 감소)
홀짝 분포: 3:3 비율이 33.93%로 가장 빈번
연속 번호: 2개 연속이 46.45%로 가장 많음
번호 일치: 1개 일치가 42.31%로 가장 빈번
ML 포함률: ~8.5% (목표: 15% with 완화된 임계값)
```

## 🧪 테스트

백테스트는 운영 자료와 분리한 복사본에서 실행하세요. 앙상블 모니터는 기본적으로
`results/ensemble_performance.json`에 50건마다 기록하며, 쓰기에 실패하면 다음 기록에서 재시도합니다.
독립 검증에는 `EnsemblePerformanceMonitor(log_file=...)`에 별도 경로를 지정할 수 있습니다.
10회차 통합 시험은 모니터·통계 DB·결과 JSON·상태 파일·모델 캐시를 시험별 임시 경로에 둡니다.
이 성적은 과거 회차를 재생한 진단값입니다.

```bash
# 전체 테스트 실행
python -m pytest tests/

# 커버리지 포함
python -m pytest --cov=src tests/

# 단위/통합 테스트 분리
python -m pytest -m unit          # 단위 테스트만
python -m pytest -m integration   # 통합 테스트만
```

**테스트 커버리지**: 약 53% (2026-12-25, 목표 70%). 코드를 올리면 리눅스와 윈도우에서 시험을 모두 돌리고, 52% 아래로 떨어지면 실패로 알립니다.
시험을 통과한 코드만 화면 서버에 나갑니다(올린 뒤 15분쯤). 급하면 Actions 의 'HF Space 자동 재빌드'에서 `force`를 켜고 손으로 돌립니다.

## 📚 API 문서

Sphinx 기반 API 문서 생성:

```bash
cd docs
sphinx-build -b html . _build/html

# 브라우저에서 열기
start _build/html/index.html  # Windows
open _build/html/index.html   # Mac
```

**API 문서 구조**:
- `docs/api/core.rst` - 핵심 모듈 (DatabaseManager, ThresholdManager 등)
- `docs/api/filters.rst` - 16개 필터 모듈
- `docs/api/ml.rst` - ML 모델 (LSTM, Ensemble 등)

## ⚠️ 주의사항

이 프로그램은 통계적 분석과 패턴 인식을 위한 **연구 목적**으로 개발되었습니다.
로또는 확률 게임이며, 이 프로그램이 당첨을 **보장하지 않습니다**.

## 🔧 문제 해결

### 빠른 해결 가이드

| 증상 | 원인 | 해결 |
|------|------|------|
| StandardScaler 에러 | 캐시 손상 | `python src/scripts/clear_model_cache.py` |
| 메모리 >4GB | 캐시/배치 과대 | `auto_cache_cleaner.py` 실행 |
| 실행 >15분 | 병렬화 문제 | config.yaml에서 max_workers 확인 |
| 필터 포함률 <10% | 임계값 과도 | `global_probability_threshold` 조정 |
| 대시보드 연결 실패 | 포트 5001 사용중 | main.py 재시작 또는 포트 확인 |
| `get_all_rounds()` 에러 | 잘못된 API | `get_all_winning_numbers()` 사용 |

### StandardScaler 에러

```bash
# 손상된 캐시 정리
python src/scripts/clear_model_cache.py

# main.py 재실행
python main.py
```

### 성능 문제

- **첫 실행**: 5-10분 (모델 학습)
- **이후 실행**: 2-3분 (캐시 활용)
- **메모리 부족**: `config.yaml`에서 `batch_size` 감소

### 데이터베이스 잠금

```bash
python src/scripts/kill_db_locks.py
```

## 📖 상세 문서

| 문서 | 설명 |
|------|------|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | 시스템 아키텍처, 다이어그램, 싱글톤 패턴 |
| [CLAUDE.md](CLAUDE.md) | AI 개발 가이드, API 레퍼런스 |
| [ADAPTIVE_FILTER_GUIDE.md](docs/ADAPTIVE_FILTER_GUIDE.md) | 적응형 필터 설정 가이드 |
| [PERFORMANCE_METRICS_QUICK_REF.md](docs/PERFORMANCE_METRICS_QUICK_REF.md) | 성능 메트릭 퀵 레퍼런스 |

## 🔑 핵심 설정 파일

| 파일 | 용도 |
|------|------|
| `config.yaml` | 시스템 설정 (워커, 배치 크기, 메모리) |
| `src/native/bin/` | Rust 로 미리 지은 빠른 계산(윈도우용, 리눅스용). 맞는 파일이 없으면 numpy 로 같은 답을 냄([옮긴 내역](src/native/PORTING.md)) |
| `data/rare_patterns.json` | 모습마다 긋는 선의 세기와 세기별 성적. 주간 작업이 새 회차마다 다시 잼 |
| `data/broadcast_colors.json` | 방송에서 센 공의 색. 이 PC 에서 `watch_broadcast.py`가 쌓음 |
| `configs/extremeness_pool_policy.json` | 예전 점수 방식의 후보 수 K (`LOTTO_SCORING_METHOD=hybrid` 일 때만) |
| `configs/extremeness_weights.json` | 예전 점수 방식의 가중치 (`LOTTO_SCORING_METHOD=hybrid` 일 때만) |
| `configs/popularity_model.json` | 사람들이 많이 사는 조합 추정(몰림). 주간 작업이 새 회차마다 다시 배움 |
| `configs/historical_filter_policy.yaml` | 이력 필터 방식 설정 (`LOTTO_POOL_MODE=historical_filters` 일 때만) |
| `configs/adaptive_filter_config.yaml` | 이전 개별 필터 경로 설정 |

기본 방식은 역대 1등에서 안 나온 모습을 제외합니다. 이력 필터 방식의 발생률 제외 기준은 그 방식을 켰을 때만 `historical_filter_policy.yaml`에서 바꿉니다.

## 📝 라이선스

MIT License

## 👥 기여

버그 리포트, 기능 제안, 풀 리퀘스트를 환영합니다!

## 📧 문의

Issues 탭을 통해 문의해주세요.

---

**버전**: 1.0.0 | **최종 업데이트**: 2025-12-07
