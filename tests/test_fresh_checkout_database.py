# -*- coding: utf-8 -*-
"""새로 내려받은 폴더(주간 GitHub 작업)에서 조합 DB가 표 없이 남지 않는지 확인한다."""

from unittest.mock import Mock

import pytest

from src.core.specialized_databases import CombinationsDB
from src.meta_data_manager import MetaDataManager
from src.utils.db_migrator import DatabaseMigrator


@pytest.fixture
def fresh_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    return tmp_path


def test_first_run_reset_keeps_an_already_open_combinations_db_usable(fresh_folder):
    # 실제 순서: DatabaseManager가 먼저 표를 만들고, 그 뒤 버전 검사가 파일을 지운다.
    already_open = CombinationsDB(str(fresh_folder / "data" / "combinations.db"))
    migrator = DatabaseMigrator(MetaDataManager())
    success, message = migrator.migrate_if_needed(None)
    assert success, message
    assert already_open.get_filtered_combinations_count(1255) == 0
    assert already_open.get_filtered_combinations(1255) == []
    assert already_open.check_base_combinations_exist() is False
    # 두 번째 실행은 이미 호환되므로 파일을 다시 지우지 않는다.
    assert already_open.save_filtered_combinations(1255, ["1,2,3,4,5,6"])
    assert migrator.migrate_if_needed(None)[0]
    assert already_open.get_filtered_combinations_count(1255) == 1


def test_reset_reports_failure_when_tables_cannot_be_recreated(fresh_folder, monkeypatch):
    monkeypatch.setattr("src.utils.db_migrator.CombinationsDB", Mock(side_effect=OSError("disk full")))
    assert DatabaseMigrator(MetaDataManager()).reset_database() is False
