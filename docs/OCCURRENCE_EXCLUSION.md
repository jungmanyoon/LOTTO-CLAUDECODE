# 미출현·희귀 패턴을 실제 제외하는 정책

현재 기본 설정은 [자동 임계값 탐색](AUTOMATIC_THRESHOLDS.md)을 사용합니다.
아래 0% 설정과 이전 실험은 `automatic-thresholds: false`일 때의 고정 임계값 경로를 설명합니다.

사용자는 드문 패턴에 해당하는 회차의 탈락을 감수하고 후보를 줄이는 방식을 선택했다.
`occurrence_exclusion`은 그 결정을 적용한다. 과거 성적이 무작위를 넘지 못했다는 이유로
`rules=[]`로 바꾸지 않는다. 별도 비교 전략인 `joint_occurrence`의 자동 OFF와 구분된다.

## 기본값과 적용 범위

```yaml
strategy: occurrence_exclusion
occurrence-cutoff-percent: 0.0
occurrence-family-overrides: {}
occurrence-pattern-source: legacy_extended
occurrence-include-repeats: true
occurrence-max-repeat-length: 4
```

기본은 과거에 **발생한 횟수가 0회인 조건**을 제외한다. 0.5처럼 다른 값을 지정하면 관측
발생률이 0.5% 이하인 조건까지 포함한다. 각 조건에 대한 기준이며 합집합 제거율이나 미래
당첨조합 허용 손실률이 아니다. 현재 실시한 실험은 0%이며 다른 임계값의 성적을 주장하지 않는다.

`occurrence-family-overrides`는 예를 들어 `legacy:odd_even: 0.5`처럼 계열별로 지정한다.
정확한 계열명은 policy.json의 feature_statistics 또는 rules.csv에 나온다. 알 수 없는 계열은 오류다.
`occurrence-pattern-source`는 `legacy`, `extended`, `legacy_extended`를 지원한다.

기존 등록 필터는 ML 제외 **19계열**이다. 매치, 홀짝, 연속수, 합계, 고정간격, 끝자리, 최대간격,
구간, 평균, 배수, 10단위 구간, 등차, 등비, 소수, 자릿수합, 산포, 이상치, 사분면, AC값이다.
75개 구성값을 원본 판정 함수와 대조했으며 확장 특징 43개와 함께 118개 값을 사용한다.
서로 같은 정보를 표현하는 값도 포함되므로 118개가 독립된 예측 신호라는 뜻은 아니다.

원본 판정값을 재사용하지만 이전 YAML의 켜짐 상태·고정 임계값을 그대로 실행하는 것은 아니다.
새로 지정한 발생률 기준으로 적용한다. 구간 분석/적용 정의 불일치 등 확인된 차이와 원본 대조 범위는
[원본 정의 검증 보고서](../reports/session_reaudit_20260905/LEGACY_OCCURRENCE_DEFINITIONS.md)에 명시했다.

## 무엇을 미출현으로 보는가

- 개수형: 과거에 한 번도 없었던 값. 예: 특정 배수 개수 또는 특정 고정간격 수열 길이.
- 범위형: 원본 범위 필터 의미에 따라 과거 최솟값 미만·최댓값 초과. 평균이나 표준편차의
  정확한 실수값이 과거에 없었다는 이유로 범위 내부까지 전부 제외하지 않는다.
- 매치: 해당 회차보다 앞선 당첨번호들과 최대 k개 이상 일치한 사건. k=3..6의 누적 사건을 사용한다.
- 연속: 같은 개수형 값이 직전 1~4회 연속 나왔을 때 다음 회차까지 이어지는 사건.
  현재 연속 길이에 해당할 때만 적용하며 누락 회차는 연속 기록을 끊는다.

관측 기회가 0회인 연속 조건도 발생 횟수 0 규칙으로 선택할 수 있지만 발생률은 `null`/`unknown`이다.
이를 0% 또는 매우 낮은 미래 확률로 해석하지 않는다. 현재 시간 문맥 자체를 알 수 없으면
해당 조건을 현재 비활성으로 표시한다. 0회는 정의된 이 유한한 패턴 목록의 관측 결과다.
과거에 없었던 모든 **번호 조합 자체**를 없애는 의미나 가능한 모든 가설을 검색했다는 의미가 아니다.

## 재계산과 평가

각 예측은 직전 회차까지 전체 자료만 사용한다. 새 패턴이 처음 나오면 해당 회차는 제외될 수 있다.
다음 회차부터 발생 횟수는 1이므로 0회 조건에서 해제된다. 전체 8,145,060개에서 풀을 다시 만들기
때문에 이전에 제거한 후보가 영구적으로 사라지지 않는다. 다른 조건에 걸린 후보는 여전히 제외된다.

이력·설정·원본 정의 코드·정책 코드의 해시가 바뀌면 캐시를 새로 만든다. 설정 파일이 없을 때도
정책 기본값은 occurrence_exclusion이며 옛 우월성 검증 방식으로 조용히 복귀하지 않는다.
풀이 요청 장수보다 작으면 명시적으로 실패한다. 자동 OFF, 중복 번호, 숨은 임계값 완화로 채우지 않는다.

같은 과거에서 0회인 조건을 선택하고 그 과거를 다시 검사해 얻는 보존율은 성능 검증이 아니다.
예측·비교군을 모두 저장한 뒤 별도로 채점하며, 조건이 처음 발생해 잃은 회차도 보고서에 포함한다.

## 실제 전수 결과와 재현

1236회까지 학습한 0% 설정: 선택 조건 820개, 현재 문맥 활성 조건 139개.
전체 8,145,060개에서 중복을 뺀 **77,894개(0.956334%)**를 제거해 **8,067,166개**가 남았다.
개별 제거량 합계 153,281개를 합집합 제거량으로 잘못 보고하지 않는다.

```powershell
python -m src.scripts.audit_occurrence_exclusion --snapshot reports/bulk_replay_1000_20260905/replay/draws.snapshot.json --config configs/historical_filter_policy.yaml --train-until 1236 --output-dir reports/my_occurrence_audit
python -m src.scripts.backtest_historical_blind --snapshot reports/bulk_replay_1000_20260905/replay/draws.snapshot.json --output-dir reports/my_occurrence_replay --start-round 1207 --end-round 1236 --tickets 1000 --baseline-repetitions 1000 --seed 20260905 --workers 2
python -m src.scripts.evaluate_historical_blind --replay-dir reports/my_occurrence_replay --output-dir reports/my_occurrence_evaluation --simulations 20000 --seed 20260905
```

전수 결과: [summary.json](../reports/occurrence_exclusion_20260905/full_space/summary.json),
[조건별 원시·중복·추가 제거량 CSV](../reports/occurrence_exclusion_20260905/full_space/rules.csv).
이번 과거 구간은 이전 설계 때 이미 본 자료이며, 미관측 미래 성능이나 당첨확률 개선을 보장하지 않는다.

1207~1236회의 1,000장 검사도 완료했다. 30회 모두 필터를 적용했으며 1등 당첨조합 보존은
29/30회, 제외 회차는 1235회다. 예측 30,000장 중 5등 617장과 4등 61장이 당첨됐다.
한 회차의 1등 조합을 제외해도 일부 번호만 맞는 하위 등수까지 모두 없어진다는 뜻은 아니다.
회차별 제거량과 무작위·이전 OFF 결과 비교는 [실험 결과](../reports/occurrence_exclusion_20260905/RESULTS.md)에 있다.
