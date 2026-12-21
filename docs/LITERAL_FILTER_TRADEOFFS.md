# 조건 자체의 제외량과 공동 손실 비교

`src/core/literal_filter_tradeoffs.py`는 매치 `제외 없음/≥6/≥5/≥4`, 조합 안 최장 연속수
`제외 없음/≥6/≥5/≥4`, 홀수 개수 0~6의 제외 부분집합 128개를 조합한 2,048개를 모두 비교합니다.
다른 기본 제외는 자동 적용하지 않습니다. 손실 한도를 공통 %로 제한하지 않고,
후보 제거 수와 당첨조합의 합집합 손실에 대한 모든 최적 경계와 동률을 계산합니다.

연속수는 숫자의 개수입니다. `1,2,3,4,5,6`은 최장 연속수 6개이며 인접쌍은 5개입니다.
회차 간 같은 번호가 반복되는 `max_streak_extension`과도 별도입니다.

## 재현

저장된 스냅샷에서 1~1236회만 사용하는 고정 연구입니다. 아래 명령은 보고서와 파생 자료를 생성합니다.
현재 운영 설정이나 원본 DB를 변경하지 않습니다.

```powershell
python reports/literal_filter_tradeoffs_20260906/build_historical_cases.py
python reports/literal_filter_tradeoffs_20260906/count_joint_histogram.py
python reports/literal_filter_tradeoffs_20260906/count_all_conditions.py
python -m src.scripts.audit_literal_filter_tradeoffs
```

마지막 명령의 `--output PATH`는 검증된 `joint_histogram.json`과 `historical_cases.json`이 있는 디렉터리를
지정합니다. 서로 다른 이력 해시 또는 1036/1236 기준이 아닌 입력은 거부합니다.

전체 조합 집계는 1236회 이력 및 보정용 1036회 이력에 대한 두 7×7×7 분포를 생성합니다.
독립 조합식, 직접 집합 교집합, 역사 자료의 원본 필터 계산과 교차검증합니다.
보정 구간 837~1036회의 손실로 선택한 정책을 먼저 저장한 후 1037~1236회의 손실을 계산합니다.
이 결과는 이미 본 과거 자료에 대한 재검토이며 미래 당첨확률을 증명하지 않습니다.

## 산출물과 범위

- `REPORT.md`: 16개 매치·연속수 조합의 정확한 단독/중복/합집합 제외와 역사·최근 손실.
- `all_2048_policies.csv`: 현재 전체 이력에서 2,048개 정책의 모든 손실 회차.
- `calibration_2048_policies.csv`, `calibration_pareto_all_ties.json`: 보정 전체 점수와 동률을 포함한 경계.
- `training_selected.json`, `chronological_frontier.csv`: 선택 고정과 이후 200회 결과.
- `all_conditions_exact.csv/json`: 기존 1,843조건과 추가 명시적 연속수 3조건의 단독 전수 제외량.
  한국어 조건명, 과거 횟수/관측 기회, 현재 활성 여부, 동일 계산의 별칭을 포함합니다.

1,846개는 서로 독립적인 필터 수가 아닙니다. 같은 피처의 여러 조건과 별칭이 포함됩니다.
이들 모든 부분집합을 공동 최적화한 결과는 아니며, 2,048개 완전 탐색은 명시한 세 계열에 한정됩니다.
회차 반복 조건은 현재 상태에 따라 활성 여부가 달라집니다. 과거 빈도와 현재 후보 제외 비율은
분모가 다르므로 따로 기록합니다.

검증: `python -m pytest tests/test_literal_filter_tradeoffs.py -q -o addopts=""`.
실제 독립 검증 파일과 커버리지 보고서는 산출 디렉터리의 `verification/`, `coverage/`에 있습니다.
