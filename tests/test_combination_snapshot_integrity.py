"""Snapshot isolation and complete candidate input, using temporary databases only."""

import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.core.filter_orchestrator import FilterOrchestrator
from src.core.specialized_databases import CombinationsDB
from src.utils.constants import LottoConstants


TICKETS = ["1,2,3,4,5,6", "1,2,3,4,5,7", "1,2,3,4,5,8"]


@pytest.fixture
def database(tmp_path):
    return CombinationsDB(str(tmp_path / "combinations.db"))


def insert_rows(database, rows):
    with database._create_connection() as connection:
        connection.executemany("INSERT INTO filtered_combinations (round, combination) VALUES (?, ?)", rows)
        connection.commit()


def test_default_count_list_and_stream_read_only_latest_snapshot(database, caplog):
    insert_rows(database, [(10, TICKETS[0]), (10, TICKETS[1]), (20, TICKETS[1]), (20, TICKETS[2])])
    with caplog.at_level("INFO"):
        batches = list(database.get_filtered_combinations_generator(batch_size=1))
    assert batches == [[TICKETS[1]], [TICKETS[2]]]
    assert database.get_filtered_combinations_count() == 2
    assert database.get_filtered_combinations() == TICKETS[1:]
    assert "20" in caplog.text
    assert database.get_filtered_combinations_count(10) == 2
    assert database.get_filtered_combinations(10) == TICKETS[:2]
    assert list(database.get_filtered_combinations_generator(1, round_num=10)) == [[TICKETS[0]], [TICKETS[1]]]
    assert database.get_filtered_combinations_count(15) == 0
    assert database.get_filtered_combinations(15) == []


def test_empty_snapshot_does_not_fall_back_to_base_or_other_round(database):
    assert database.get_filtered_combinations_count() == 0
    assert database.get_filtered_combinations() == []
    assert list(database.get_filtered_combinations_generator()) == []


def test_stream_keeps_one_read_snapshot_during_concurrent_update(database):
    insert_rows(database, [(20, TICKETS[0]), (20, TICKETS[1])])
    stream = database.get_filtered_combinations_generator(batch_size=1)
    assert next(stream) == [TICKETS[0]]
    with database._create_connection() as connection:
        connection.execute("DELETE FROM filtered_combinations WHERE round = 20")
        connection.execute("INSERT INTO filtered_combinations (round, combination) VALUES (30, ?)", (TICKETS[2],))
        connection.commit()
    assert list(stream) == [[TICKETS[1]]]
    assert database.get_filtered_combinations_count() == 1
    assert database.get_filtered_combinations() == [TICKETS[2]]


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_size_is_not_empty_success(database, batch_size):
    with pytest.raises(ValueError):
        list(database.get_filtered_combinations_generator(batch_size=batch_size))
    with pytest.raises(ValueError):
        list(database.get_unfiltered_combinations_generator(batch_size=batch_size))


@pytest.mark.parametrize("round_num", [0, -1, True, "20"])
def test_invalid_round_cannot_select_all_history(database, round_num):
    with pytest.raises(ValueError):
        database.get_filtered_combinations_count(round_num)
    with pytest.raises(ValueError):
        list(database.get_filtered_combinations_generator(round_num=round_num))


def test_broken_snapshot_read_raises_instead_of_returning_empty(database):
    with database._create_connection() as connection:
        connection.execute("DROP TABLE filtered_combinations")
        connection.commit()
    with pytest.raises(sqlite3.Error):
        list(database.get_filtered_combinations_generator())
    with pytest.raises(sqlite3.Error):
        database.get_filtered_combinations_count()


def test_unfiltered_generator_is_independent_of_incomplete_base_and_snapshots(database):
    insert_rows(database, [(20, TICKETS[2])])
    stream = database.get_unfiltered_combinations_generator(batch_size=3)
    assert next(stream) == TICKETS
    stream.close()
    assert database.get_filtered_combinations(20) == [TICKETS[2]]


@pytest.mark.slow
def test_unfiltered_generator_covers_exact_6_45_universe_in_bounded_batches():
    total = 0
    previous = None
    for batch in CombinationsDB.get_unfiltered_combinations_generator(batch_size=50000):
        assert 0 < len(batch) <= 50000
        first, last = tuple(map(int, batch[0].split(","))), tuple(map(int, batch[-1].split(",")))
        assert previous is None or previous < first
        assert first <= last
        previous = last
        total += len(batch)
    assert total == 8145060
    assert previous == (40, 41, 42, 43, 44, 45)


def orchestrator(database, monkeypatch):
    monkeypatch.setattr(LottoConstants, "TOTAL_COMBINATIONS", len(TICKETS))
    monkeypatch.setattr(
        database, "get_unfiltered_combinations_generator", lambda batch_size: iter([TICKETS[:2], TICKETS[2:]])
    )
    cache = Mock()
    cache.check_memory_pressure.return_value = False
    cache.get_memory_usage.return_value = 10.0
    core = Mock()
    core.current_filter_version = "1.3"
    core.apply_single_filter.side_effect = lambda **kwargs: list(kwargs["combinations"])
    manager = SimpleNamespace(combinations_db=database, filter_dbs={})
    meta = Mock()
    meta.get_last_filtered_round.return_value = 20
    meta.get_filter_version.return_value = "1.3"
    instance = FilterOrchestrator(manager, core, cache, meta)
    instance.get_optimized_filter_order = Mock(return_value=[("example", object())])
    instance._display_filter_statistics_after_filtering = Mock()
    instance._reset_filtered_data = Mock()
    return instance


@pytest.mark.parametrize("mode", ["full", "incremental", "incremental_with_save"])
def test_filter_relaxation_can_restore_previous_exclusions_same_round(database, monkeypatch, mode):
    insert_rows(database, [(20, TICKETS[0])])
    instance = orchestrator(database, monkeypatch)
    instance.filter_cache.get_cached_result.return_value = (1, [TICKETS[0]])
    assert instance.apply_filters(20, update_mode=mode)
    assert database.get_filtered_combinations(20) == TICKETS
    instance.filter_cache.get_cached_result.assert_not_called()
    instance._reset_filtered_data.assert_not_called()


def test_zero_measured_elapsed_time_does_not_fail_a_finished_run(database, monkeypatch):
    """시계 해상도보다 빨리 끝나면 경과 시간이 0 이다. 속도 로그 때문에 저장된 결과가 실패로 바뀌면 안 된다."""
    insert_rows(database, [(20, TICKETS[0])])
    instance = orchestrator(database, monkeypatch)
    monkeypatch.setattr("src.core.filter_orchestrator.time.time", lambda: 1000.0)
    assert instance.apply_filters(20, update_mode="incremental")
    assert database.get_filtered_combinations(20) == TICKETS


def test_memory_failure_never_saves_partial_input_or_erases_previous_results(database, monkeypatch):
    insert_rows(database, [(20, TICKETS[2])])
    instance = orchestrator(database, monkeypatch)
    instance.filter_cache.check_memory_pressure.side_effect = [False, False, True]
    assert not instance.apply_filters(20, update_mode="full", force=True)
    instance.filter_core.apply_single_filter.assert_not_called()
    instance.meta_manager.update_last_filtered_round.assert_not_called()
    instance._reset_filtered_data.assert_not_called()
    assert database.get_filtered_combinations(20) == [TICKETS[2]]


def test_loader_raises_when_source_stops_short(database, monkeypatch):
    instance = orchestrator(database, monkeypatch)
    monkeypatch.setattr(database, "get_unfiltered_combinations_generator", lambda batch_size: iter([TICKETS[:1]]))
    with pytest.raises(RuntimeError, match="Incomplete combination input"):
        instance._load_combinations(20, "incremental", False)


def test_loader_rejects_explicit_truncation_limit(database, monkeypatch):
    instance = orchestrator(database, monkeypatch)
    with pytest.raises(ValueError, match="complete"):
        instance._load_combinations_batch(1)


def test_loader_cancellation_does_not_return_prefix_and_closes_source(database, monkeypatch):
    instance = orchestrator(database, monkeypatch)
    closed = []

    def source(batch_size):
        try:
            yield TICKETS[:1]
            instance.stop_requested = True
            yield TICKETS[1:]
        finally:
            closed.append(True)

    monkeypatch.setattr(database, "get_unfiltered_combinations_generator", source)
    with pytest.raises(RuntimeError, match="cancelled"):
        instance._load_combinations_stream()
    assert closed == [True]


def test_empty_filter_result_preserves_previous_snapshot(database, monkeypatch):
    insert_rows(database, [(20, TICKETS[0])])
    instance = orchestrator(database, monkeypatch)
    instance.filter_core.apply_single_filter.side_effect = lambda **kwargs: []
    assert not instance.apply_filters(20, update_mode="full", force=True)
    assert database.get_filtered_combinations(20) == [TICKETS[0]]
    instance.meta_manager.update_last_filtered_round.assert_not_called()


def test_memory_failure_after_filter_is_not_saved(database, monkeypatch):
    insert_rows(database, [(20, TICKETS[0])])
    instance = orchestrator(database, monkeypatch)

    def filter_result(**kwargs):
        instance.filter_cache.check_memory_pressure.return_value = True
        return list(kwargs["combinations"])

    instance.filter_core.apply_single_filter.side_effect = filter_result
    assert not instance.apply_filters(20, force=True)
    assert database.get_filtered_combinations(20) == [TICKETS[0]]


def test_save_count_mismatch_is_failure(database, monkeypatch):
    instance = orchestrator(database, monkeypatch)
    monkeypatch.setattr(database, "save_filtered_combinations", lambda *args: True)
    monkeypatch.setattr(database, "get_filtered_combinations_count", lambda *args: 1)
    assert not instance._save_final_results(20, TICKETS)


@pytest.mark.parametrize("mode", ["full", "incremental_with_save"])
def test_filter_exception_fallback_cannot_be_saved_as_success(database, monkeypatch, mode):
    insert_rows(database, [(20, TICKETS[0])])
    instance = orchestrator(database, monkeypatch)
    rule = SimpleNamespace(_apply_failed=True, clear_cache=Mock())
    instance.get_optimized_filter_order.return_value = [("example", rule)]

    def fallback(**kwargs):
        assert rule._apply_failed is False
        rule._apply_failed = True
        return list(kwargs["combinations"])

    instance.filter_core.apply_single_filter.side_effect = fallback
    assert not instance.apply_filters(20, update_mode=mode, force=True)
    rule.clear_cache.assert_called_once()
    assert database.get_filtered_combinations(20) == [TICKETS[0]]
    instance.meta_manager.update_last_filtered_round.assert_not_called()


def test_stream_entrypoint_uses_complete_input_and_verified_final_snapshot(database, monkeypatch):
    instance = orchestrator(database, monkeypatch)
    instance.stream_processor = Mock()
    assert instance.apply_filters_streaming(20)
    instance.stream_processor.apply_filters_streaming.assert_not_called()
    assert database.get_filtered_combinations(20) == TICKETS
