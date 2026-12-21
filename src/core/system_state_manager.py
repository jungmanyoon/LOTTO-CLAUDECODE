#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
시스템 상태 추적 및 동기화 관리자
새 로또 번호 발표 시 자동 업데이트 처리
"""

import os
import json
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from pathlib import Path


class SystemStateManager:
    """시스템 상태 추적 및 동기화 관리자"""

    STATE_FILE = "data/system_state.json"
    COMPONENT_KEYS = {
        "pattern": "pattern_analysis_round",
        "filter": "filter_update_round",
        "ml": "ml_cache_round",
    }

    def __init__(self, weekly_cycle_manager=None, backtesting_func=None):
        """
        시스템 상태 관리자 초기화

        Args:
            weekly_cycle_manager: WeeklyCycleManager 인스턴스 (선택)
            backtesting_func: 백테스팅 함수 (선택)
        """
        self.state_file = Path(self.STATE_FILE)
        self.state = self._load_state()
        self._observed_db_round = None

        # [NEW] NEW: Weekly Cycle Manager 통합
        self.weekly_cycle_manager = weekly_cycle_manager
        self.backtesting_func = backtesting_func

        logging.info("[SystemStateManager] 상태 관리자 초기화 완료")
        if self.weekly_cycle_manager:
            logging.info("[SystemStateManager] [NEW] WeeklyCycleManager 통합됨")

    def set_weekly_cycle_manager(self, weekly_cycle_manager, backtesting_func=None):
        """
        [NEW] NEW: WeeklyCycleManager 설정 (나중에 설정 가능)

        [automation-1] 주의: WeeklyCycleManager는 UnifiedOptimizer(단일 백그라운드 최적화)로
        대체되었으며 현재 main.py에서 의도적으로 주입하지 않는다(아래 on_new_round_detected 훅은
        weekly_cycle_manager가 None이라 휴면 상태). 이 메서드로 주입하면 ThresholdOptimizer.optimize를
        반복하는 무한 학습 스레드가 추가로 떠 UnifiedOptimizer와 중복되므로 경고를 남긴다.

        Args:
            weekly_cycle_manager: WeeklyCycleManager 인스턴스
            backtesting_func: 백테스팅 함수 (선택)
        """
        self.weekly_cycle_manager = weekly_cycle_manager
        if backtesting_func:
            self.backtesting_func = backtesting_func
        logging.warning(
            "[SystemStateManager] WeeklyCycleManager 주입됨 - 주의: UnifiedOptimizer와 "
            "백그라운드 최적화가 중복될 수 있음(automation-1 참조)"
        )

    def _load_state(self) -> Dict[str, Any]:
        """상태 파일 로드"""
        try:
            if self.state_file.exists():
                with open(self.state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                logging.info(f"[SystemState] 상태 파일 로드: 최신 회차 {state.get('last_round', 0)}")
                return state
            else:
                # 초기 상태 생성
                initial_state = {
                    "last_round": 0,
                    "pattern_analysis_round": 0,
                    "filter_update_round": 0,
                    "ml_cache_round": 0,
                    "last_update": datetime.now().isoformat(),
                }
                self._save_state(initial_state)
                logging.info("[SystemState] 초기 상태 파일 생성")
                return initial_state
        except Exception as e:
            logging.error(f"[SystemState] 상태 파일 로드 실패: {e}")
            return {
                "last_round": 0,
                "pattern_analysis_round": 0,
                "filter_update_round": 0,
                "ml_cache_round": 0,
                "last_update": datetime.now().isoformat(),
            }

    def _save_state(self, state: Dict[str, Any]):
        """상태 파일 저장 (원자적 쓰기: tmp -> os.replace)"""
        try:
            # data 디렉토리 생성
            self.state_file.parent.mkdir(parents=True, exist_ok=True)

            # [NR-P0-3 FIX] 원자적 쓰기: 임시파일에 먼저 쓴 뒤 os.replace로 교체.
            # 기존 직접 쓰기는 쓰는 도중 크래시/동시접근 시 파일이 손상되어, 다음 로드에서
            # 예외 → 회차 0으로 리셋되는 위험이 있었음(재시작 시 "새로 시작" 증상의 한 원인).
            tmp_file = str(self.state_file) + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            os.replace(tmp_file, self.state_file)

            logging.debug(f"[SystemState] 상태 파일 저장: 회차 {state.get('last_round', 0)}")
            return True
        except Exception as e:
            logging.error(f"[SystemState] 상태 파일 저장 실패: {e}")
            return False

    def observe_database_round(self, db_round: int) -> bool:
        """Record the actual data cutoff without claiming that any work completed.

        A state restored from a newer database cannot prove completion against the
        current database. Invalidate its future component markers, retaining older
        markers so skipped work remains visibly out of date.
        """
        if isinstance(db_round, bool) or not isinstance(db_round, int) or db_round < 0:
            raise ValueError("db_round must be a nonnegative integer")
        self._observed_db_round = db_round
        updated = dict(self.state)
        updated["last_round"] = db_round
        for key in self.COMPONENT_KEYS.values():
            if updated.get(key, 0) > db_round:
                logging.warning("[SystemState] DB보다 앞선 작업 상태 무효화: %s=%s, DB=%s", key, updated[key], db_round)
                updated[key] = 0
        if updated == self.state:
            return True
        updated["last_update"] = datetime.now().isoformat()
        if not self._save_state(updated):
            return False
        self.state = updated
        return True

    def check_sync_needed(self, db_round: int) -> bool:
        """
        동기화 필요 여부 확인

        Args:
            db_round: 데이터베이스의 최신 회차

        Returns:
            동기화 필요 여부
        """
        try:
            if isinstance(db_round, bool) or not isinstance(db_round, int) or db_round < 0:
                raise ValueError("db_round must be a nonnegative integer")
            self._observed_db_round = db_round
            state_round = self.state.get("last_round", 0)
            pattern_round = self.state.get("pattern_analysis_round", 0)
            filter_round = self.state.get("filter_update_round", 0)
            ml_round = self.state.get("ml_cache_round", 0)

            # DB 회차가 상태 파일보다 최신인 경우
            if db_round > state_round:
                # [버그수정 2026-06-27] 새 회차 감지는 직후 자동 갱신이 뒤따르는 정상 이벤트이므로 INFO.
                # (아래 컴포넌트별 '미동기화'는 비정상 상황이라 WARNING 유지)
                logging.info(f"[SystemState] [SYNC] 새 회차 감지: {state_round} → {db_round}")
                logging.info("[SystemState] 현재 상태:")
                logging.info(f"  - 패턴 분석: {pattern_round}회차")
                logging.info(f"  - 필터 업데이트: {filter_round}회차")
                logging.info(f"  - ML 캐시: {ml_round}회차")

                # [NEW] NEW: WeeklyCycleManager에 새 회차 알림
                if self.weekly_cycle_manager and self.backtesting_func:
                    try:
                        logging.info(f"[SystemState] [NEW] WeeklyCycleManager에 새 회차 알림: Round #{db_round}")
                        cycle_started = self.weekly_cycle_manager.on_new_round_detected(
                            round_num=db_round, backtesting_func=self.backtesting_func
                        )
                        if cycle_started:
                            logging.info(f"[SystemState] [O] 새 사이클 시작됨: Round #{db_round}")
                        else:
                            logging.info("[SystemState] [INFO] 무한 학습 모드 비활성화 또는 사이클 시작 실패")
                    except Exception as e:
                        logging.error(f"[SystemState] WeeklyCycleManager 호출 실패: {e}")

                return True

            if state_round != db_round:
                logging.warning("[SystemState] 상태 파일과 DB 회차 불일치: 상태=%s, DB=%s", state_round, db_round)
                return True

            # Compare each stage to the actual database in both directions.
            for component, key in self.COMPONENT_KEYS.items():
                if self.state.get(key, 0) != db_round:
                    logging.warning("[SystemState] 작업 미동기화: %s=%s, DB=%s", component, self.state.get(key, 0), db_round)
                    return True

            logging.info(f"[SystemState] [O] 시스템 동기화 상태 양호 (회차: {db_round})")
            return False

        except Exception as e:
            logging.error(f"[SystemState] 동기화 체크 실패: {e}")
            return True  # 오류 시 안전하게 동기화 수행

    def update_state(self, round_num: int, components: Optional[list] = None) -> bool:
        """
        시스템 상태 업데이트

        Args:
            round_num: 업데이트할 회차 번호
            components: 업데이트할 컴포넌트 목록
                       None 또는 ['data']이면 DB 회차만 기록한다.
                       완료를 확인한 ['pattern', 'filter', 'ml']만 명시한다.
                       'all'은 모든 작업 완료를 확인한 명시적 호출에만 사용한다.
        """
        try:
            if isinstance(round_num, bool) or not isinstance(round_num, int) or round_num < 0:
                raise ValueError("round_num must be a nonnegative integer")
            components = set(components or ["data"])
            if components - {"data", "all", *self.COMPONENT_KEYS}:
                raise ValueError("Unknown system state component")
            if "data" in components or "all" in components:
                if not self.observe_database_round(round_num):
                    return False
            elif round_num > self.state.get("last_round", 0):
                raise ValueError("Cannot mark work beyond the observed database round")

            updated = dict(self.state)
            for component, key in self.COMPONENT_KEYS.items():
                if component in components or "all" in components:
                    updated[key] = round_num
            if updated == self.state:
                return True
            updated["last_update"] = datetime.now().isoformat()
            if not self._save_state(updated):
                return False
            self.state = updated
            logging.info("[SystemState] 확인된 작업 상태 저장: 회차=%s, 작업=%s", round_num, sorted(components))
            return True

        except Exception as e:
            logging.error(f"[SystemState] 상태 업데이트 실패: {e}")
            return False

    def get_last_round(self) -> int:
        """마지막 회차 번호 반환"""
        return self.state.get("last_round", 0)

    def get_component_round(self, component: str) -> int:
        """
        특정 컴포넌트의 마지막 업데이트 회차 반환

        Args:
            component: 'pattern', 'filter', 'ml' 중 하나

        Returns:
            해당 컴포넌트의 마지막 회차
        """
        key_map = {"pattern": "pattern_analysis_round", "filter": "filter_update_round", "ml": "ml_cache_round"}

        key = key_map.get(component, f"{component}_round")
        return self.state.get(key, 0)

    def get_status(self) -> Dict[str, Any]:
        """현재 상태 반환"""
        return {
            "last_round": self.state.get("last_round", 0),
            "pattern_round": self.state.get("pattern_analysis_round", 0),
            "filter_round": self.state.get("filter_update_round", 0),
            "ml_round": self.state.get("ml_cache_round", 0),
            "last_update": self.state.get("last_update", "N/A"),
            "sync_status": "OK" if self._is_synced() else "OUT_OF_SYNC",
        }

    def _is_synced(self) -> bool:
        """모든 컴포넌트가 동기화되어 있는지 확인"""
        last_round = self.state.get("last_round", 0)
        observed = getattr(self, "_observed_db_round", None)
        if observed is not None and last_round != observed:
            return False
        pattern_round = self.state.get("pattern_analysis_round", 0)
        filter_round = self.state.get("filter_update_round", 0)
        ml_round = self.state.get("ml_cache_round", 0)

        return last_round == pattern_round and last_round == filter_round and last_round == ml_round

    def reset_component(self, component: str):
        """
        특정 컴포넌트 상태 리셋

        Args:
            component: 리셋할 컴포넌트 ('pattern', 'filter', 'ml')
        """
        key_map = {"pattern": "pattern_analysis_round", "filter": "filter_update_round", "ml": "ml_cache_round"}

        key = key_map.get(component)
        if key:
            self.state[key] = 0
            self._save_state(self.state)
            logging.info(f"[SystemState] {component} 컴포넌트 리셋 완료")

    def force_sync(self, round_num: int):
        """
        강제 동기화 (모든 컴포넌트를 지정 회차로 업데이트)

        Args:
            round_num: 동기화할 회차
        """
        saved = self.update_state(round_num, components=["all", "pattern", "filter", "ml"])
        if saved:
            logging.info(f"[SystemState] 강제 동기화 완료: {round_num}회차")
        return saved
