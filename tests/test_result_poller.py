"""Exercise the publication poller with the real collector and controlled external boundaries."""
import sys
from unittest.mock import Mock

import pytest
import requests


@pytest.fixture
def poll_session(monkeypatch):
    from src.core import db_manager
    from src.data_collector import DataCollector
    from src.scripts import poll_and_fetch_result as poll

    emitted = {}
    db = Mock()
    db.get_last_round.return_value = 1
    db.get_all_numbers.return_value = [(1,)]
    monkeypatch.setattr(db_manager, "DatabaseManager", lambda: db)
    monkeypatch.setattr(poll, "_emit", emitted.__setitem__)
    monkeypatch.setattr(poll, "_summary", lambda line: None)
    monkeypatch.setattr(poll, "ensure_statistics", Mock(return_value=True))
    monkeypatch.setattr(sys, "argv", ["poll_and_fetch_result.py", "--once"])
    return poll, db, DataCollector, emitted


@pytest.mark.parametrize("broken", [True, False])
def test_probe_once_distinguishes_network_error_from_unpublished(poll_session, monkeypatch, broken):
    poll, db, _, emitted = poll_session
    reply = Mock()
    reply.json.return_value = {"data": {"list": []}}
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.ConnectionError("offline") if broken else None,
                                             return_value=reply))
    assert poll.main() == int(broken)
    assert emitted["updated"] == "false"
    assert emitted.get("error") == ("api_unreachable" if broken else None)
    if not broken:
        assert emitted["reason"] == "not_published_yet"
    poll.ensure_statistics.assert_not_called()


@pytest.mark.parametrize("missing", [2, 3, None])
def test_poller_cannot_publish_partial_catchup(poll_session, monkeypatch, missing):
    poll, db, collector, emitted = poll_session
    saved = {1}
    db.get_last_round.side_effect = lambda: max(saved)
    db.get_numbers_with_bonus.return_value = [(3, [1, 2, 3, 4, 5, 6, 7])]
    db.get_numbers_by_round.side_effect = lambda n: (n, [1, 2, 3, 4, 5, 6]) if n in saved else None
    monkeypatch.setattr(poll, "probe", lambda target: {"ltEpsd": target})
    monkeypatch.setattr(collector, "get_latest_round", lambda self: 3)

    def collect(self, number, max_retries):
        if number == missing:
            return False
        saved.add(number)
        return True

    monkeypatch.setattr(collector, "collect_round_data", collect)
    assert poll.main() == int(missing is not None)
    assert saved == {1, 2, 3} - {missing}
    if missing is None:
        assert emitted == {"updated": "true", "round": "3", "stats": "true"}
        poll.ensure_statistics.assert_called_once_with(3)
    else:
        assert emitted == {"updated": "false", "error": "save_failed"}
        poll.ensure_statistics.assert_not_called()


def test_probe_rejects_different_draw_with_valid_numbers(monkeypatch):
    from src.scripts import poll_and_fetch_result as poll

    row = {"ltEpsd": 1239, "bnsWnNo": 7, **{f"tm{i}WnNo": i for i in range(1, 7)}}
    reply = Mock()
    reply.json.return_value = {"data": {"list": [row]}}
    monkeypatch.setattr(requests, "get", Mock(return_value=reply))
    with pytest.raises(ValueError):
        poll.probe(1240)
