"""Synchronization correctness with mocked HTTP and in-memory history only."""

from unittest.mock import Mock

import pytest

from src.data_collector import DataCollector


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError('Tests must provide their own HTTP response')

    monkeypatch.setattr('src.data_collector.requests.get', blocked)
    monkeypatch.setattr('src.data_collector.time.sleep', lambda _: None)


def make_collector(rounds=(1, 2, 3)):
    records = {rnd: (rnd, '1,2,3,4,5,6', '2026-08-29') for rnd in rounds}
    db = Mock()
    db.get_last_round.side_effect = lambda: max(records, default=0)
    db.get_all_numbers.side_effect = lambda: list(records.values())
    db.insert_lotto_numbers_with_bonus.return_value = True
    collector = DataCollector(db_manager=db, lotto_numbers_db=Mock())
    return collector, records


def official_item(round_num):
    return {
        'ltEpsd': round_num,
        **{f'tm{i}WnNo': n for i, n in enumerate([2, 13, 18, 32, 38, 42], 1)},
        'bnsWnNo': 22,
        'ltRflYmd': '20260822',
    }


def serve(monkeypatch, items):
    response = Mock(status_code=200)
    response.json.return_value = {'data': {'list': items}}
    monkeypatch.setattr('src.data_collector.requests.get', Mock(return_value=response))


def test_current_history_retains_false_without_failing_automation():
    collector, _ = make_collector()
    collector.get_latest_round = Mock(return_value=3)
    collector.collect_round_data = Mock()

    assert collector.fetch_lotto_data_or_raise() is False
    assert collector.last_fetch_status == 'already_current'
    assert collector.last_fetch_error is None
    collector.collect_round_data.assert_not_called()


def test_latest_lookup_failure_is_distinct_from_current_history():
    collector, _ = make_collector()
    collector.get_latest_round = Mock(return_value=None)

    assert collector.fetch_lotto_data() is False
    assert collector.last_fetch_status == 'failed'
    with pytest.raises(RuntimeError):
        collector.fetch_lotto_data_or_raise()
    collector.db_manager.insert_lotto_numbers_with_bonus.assert_not_called()


def test_gap_below_maximum_is_repaired_without_refetching_existing_history():
    collector, records = make_collector((1, 3))
    original = dict(records)
    collector.get_latest_round = Mock(return_value=3)
    collector.collect_round_data = Mock(return_value=True)

    assert collector.fetch_lotto_data_or_raise(max_retries=2) is True
    collector.collect_round_data.assert_called_once_with(2, 2)
    assert records == original
    assert collector.last_fetch_status == 'updated'


def test_partial_failure_is_retried_below_maximum_on_next_sync():
    collector, records = make_collector((1, 3))
    original = dict(records)
    collector.get_latest_round = Mock(return_value=4)

    def initial_fetch(round_num, max_retries):
        if round_num == 2:
            return False
        records[round_num] = (round_num, '2,13,18,32,38,42', '2026-08-22')
        return True

    collector.collect_round_data = Mock(side_effect=initial_fetch)
    with pytest.raises(RuntimeError):
        collector.fetch_lotto_data_or_raise()
    assert collector.last_fetch_status == 'partial_failure'
    assert sorted(records) == [1, 3, 4]
    assert {rnd: records[rnd] for rnd in original} == original

    def retry_gap(round_num, max_retries):
        assert round_num == 2
        records[round_num] = (round_num, '2,13,18,32,38,42', '2026-08-22')
        return True

    collector.collect_round_data = Mock(side_effect=retry_gap)
    assert collector.fetch_lotto_data_or_raise() is True
    collector.collect_round_data.assert_called_once_with(2, 3)
    assert sorted(records) == [1, 2, 3, 4]
    assert {rnd: records[rnd] for rnd in original} == original
    assert collector.last_fetch_status == 'updated'
    assert collector.last_fetch_error is None


def test_failed_history_read_does_not_trigger_overwriting_existing_rounds():
    collector, _ = make_collector()
    collector.get_latest_round = Mock(return_value=4)
    collector.db_manager.get_all_numbers.side_effect = lambda: []
    collector.collect_round_data = Mock()

    with pytest.raises(RuntimeError, match='history read was incomplete'):
        collector.fetch_lotto_data_or_raise()
    assert collector.last_fetch_status == 'failed'
    collector.collect_round_data.assert_not_called()


def test_rejected_insert_fails_entire_sync_and_skips_statistics(monkeypatch):
    collector, _ = make_collector((1, 2))
    collector.get_latest_round = Mock(return_value=3)
    collector.db_manager.insert_lotto_numbers_with_bonus.return_value = False
    collector._collect_round_data_legacy = Mock(return_value=False)
    serve(monkeypatch, [official_item(3)])

    with pytest.raises(RuntimeError):
        collector.fetch_lotto_data_or_raise(max_retries=2)
    assert collector.last_fetch_status == 'failed'
    assert collector.db_manager.insert_lotto_numbers_with_bonus.call_count == 2
    collector.lotto_numbers_db.insert_statistics.assert_not_called()


def test_wrong_round_response_is_not_relabelled(monkeypatch):
    collector, _ = make_collector()
    serve(monkeypatch, [official_item(1239)])

    assert collector._collect_round_data_new_api(1238) is False
    collector.db_manager.insert_lotto_numbers_with_bonus.assert_not_called()


def test_requested_round_is_selected_even_when_it_is_not_first(monkeypatch):
    collector, _ = make_collector()
    serve(monkeypatch, [official_item(1239), official_item(1238)])

    assert collector._collect_round_data_new_api(1238) is True
    collector.db_manager.insert_lotto_numbers_with_bonus.assert_called_once_with(
        1238, [2, 13, 18, 32, 38, 42], 22, '2026-08-22'
    )


@pytest.mark.parametrize(
    'change',
    [
        {'tm1WnNo': 13},
        {'tm1WnNo': 0},
        {'tm1WnNo': 46},
        {'tm1WnNo': True},
        {'bnsWnNo': 2},
        {'bnsWnNo': None},
        {'bnsWnNo': 46},
        {'ltRflYmd': '20260230'},
        {'ltRflYmd': ''},
    ],
)
def test_invalid_official_record_is_rejected_before_persistence(monkeypatch, change):
    collector, _ = make_collector()
    item = official_item(1238)
    item.update(change)
    serve(monkeypatch, [item])

    assert collector._collect_round_data_new_api(1238) is False
    collector.db_manager.insert_lotto_numbers_with_bonus.assert_not_called()
    collector.lotto_numbers_db.insert_statistics.assert_not_called()


@pytest.mark.parametrize('response_round, saved', [(1238, False), (1239, True)])
def test_legacy_fallback_rejects_failed_insert_and_redirect(monkeypatch, response_round, saved):
    collector, _ = make_collector()
    collector.db_manager.insert_lotto_numbers_with_bonus.return_value = saved
    response = Mock(status_code=200)
    response.text = (
        f'<meta name="description" content="로또 {response_round}회 당첨번호 2,13,18,32,38,42+22">'
        '<p class="desc">(2026년 8월 22일 추첨)</p>'
    )
    monkeypatch.setattr('src.data_collector.requests.get', Mock(return_value=response))

    assert collector._collect_round_data_legacy(1238) is False
    if response_round != 1238:
        collector.db_manager.insert_lotto_numbers_with_bonus.assert_not_called()
    collector.lotto_numbers_db.insert_statistics.assert_not_called()
