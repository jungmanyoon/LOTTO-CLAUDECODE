# 조합 스냅샷과 재필터링 입력

`CombinationsDB`의 `get_filtered_combinations_count`, `get_filtered_combinations`,
`get_filtered_combinations_generator`는 회차를 생략하면 최신 스냅샷 하나만 조회한다.
특정 회차를 조회하려면 `round_num`을 지정한다. 없는 회차는 빈 결과이며 다른 회차나
기본 조합으로 대체하지 않는다. 읽기 실패는 예외로 전달한다.

```python
count = db.get_filtered_combinations_count(round_num=1236)
for batch in db.get_filtered_combinations_generator(batch_size=50000, round_num=1236):
    consume(batch)
```

제너레이터는 회차 결정, 해당 회차 개수, 정렬된 데이터 읽기를 같은 읽기 트랜잭션에서
수행한다. 도중에 다른 실행이 새 스냅샷을 저장해도 하나의 스트림에 회차가 섞이지 않는다.
여러 API 호출에 걸쳐 같은 회차가 필요하면 위 예처럼 회차를 명시해야 한다.

재필터링은 저장된 필터 결과를 입력으로 사용하지 않는다. 임계값을 완화했을 때 이전에
제외한 조합도 다시 평가해야 하므로 `get_unfiltered_combinations_generator`가
1~45에서 6개를 고르는 전체 8,145,060개를 순서대로 생성한다. 기본 조합 DB가 비어 있거나
부분 적재되어 있어도 원본 범위를 축소하지 않는다. `full`, `incremental`,
`incremental_with_save` 모두 같은 원본에서 시작한다.
스트림 호환 진입점도 같은 실행·저장 경로를 사용한다. 필터의 회차별 메모리 캐시는
재적용 전에 비우며, 예외 후 전체 통과로 돌려준 `_apply_failed` 결과도 성공으로 저장하지 않는다.

레거시 필터 API는 리스트를 요구하므로 아직 전체 입력 리스트가 필요하다. 입력은
50,000개 단위로 생성하고 `FilterCache.memory_limit_mb`의 프로세스 메모리 제한을
배치 전후와 각 필터 적용 전후에 확인한다. 메모리 제한, 취소, 읽기 실패, 예상 개수 불일치는
실행 실패로 처리하며 부분 입력을 정상 결과로 저장하지 않는다. 이것은 모든 필터의 내부
메모리 사용량을 일정하게 만드는 스트리밍 구현은 아니다.

새 결과가 완성되기 전에 이전 스냅샷을 삭제하지 않는다. 같은 회차의 옛 중간 결과는
필터 기준의 지문을 갖고 있지 않으므로 재개 입력으로 사용하지 않는다. 레거시 완료
메타데이터 역시 기준 변경 여부를 증명하지 못해 재필터링 시 원본을 다시 평가한다.
기존 스냅샷 보존은 실패 시 복구 수단이며 새 회차의 검증된 예측 결과라는 뜻은 아니다.

검증은 `tests/test_combination_snapshot_integrity.py`에서 임시 DB로 수행한다.
다중 스냅샷과 동시 갱신, 필터 완화 후 조합 복구, 메모리/취소/짧은 입력 실패,
전체 8,145,060개 생성 범위를 확인한다.
