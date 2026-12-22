"""
예측 번호 저장 및 관리 시스템

매주 생성되는 로또 예측 번호를 체계적으로 저장하고 관리합니다.
"""

import os
import json
import sqlite3
import logging
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import pytz  # 한국 시간대(KST) 처리 - 절대 제거하지 말 것!
from src.utils.json_encoder import NumpyJSONEncoder, convert_numpy_to_python
from src.core.prediction_eligibility import load_eligible_predictions

# 저장 기록에서 빼는 고정 설명문. 같은 문장이 automatic_thresholds.rank_candidates 코드에 있다.
_FIXED_SELECTION_NOTES = ("score_interpretation", "blend", "tie_priority")


def analyze_number_characteristics(numbers):
    """번호 조합의 특성 분석"""
    characteristics = {}
    try:
        # numpy array를 리스트로 변환
        if hasattr(numbers, 'tolist'):
            numbers = numbers.tolist()
        # numpy int를 Python int로 변환
        numbers = [int(n) for n in numbers]

        # 홀짝 비율
        odd_count = sum(1 for n in numbers if n % 2 == 1)
        even_count = 6 - odd_count

        # 번호 구간 분포
        sections = [0] * 5  # 1-9, 10-19, 20-29, 30-39, 40-45
        for num in numbers:
            if num <= 9:
                sections[0] += 1
            elif num <= 19:
                sections[1] += 1
            elif num <= 29:
                sections[2] += 1
            elif num <= 39:
                sections[3] += 1
            else:
                sections[4] += 1

        # 연속 번호
        consecutive = 0
        for i in range(len(numbers) - 1):
            if numbers[i + 1] - numbers[i] == 1:
                consecutive += 1

        # 합계와 평균
        total_sum = sum(numbers)
        avg = total_sum / 6

        # 특성 저장
        characteristics = {
            'odd_even_ratio': f"{odd_count}:{even_count}",
            'sum_total': total_sum,
            'average': round(avg, 1),
            'consecutive_count': consecutive,
            'section_distribution': sections
        }

        logging.info(f"   홀/짝: {odd_count}/{even_count} | 합계: {total_sum} | 평균: {avg:.1f}")
        logging.info(f"   구간분포: {sections} | 연속: {consecutive}개")

        return characteristics

    except Exception as e:
        logging.error(f"특성 분석 실패: {str(e)}")
        return characteristics


def _compact_portfolio(summary):
    """배치 적중 확률표에서 핵심 값만 남긴다. 나머지는 같은 5장으로 다시 계산된다.

    probability 는 배치 중 한 장이라도 3개 이상, four_plus.probability 는 4개 이상 맞을 확률이다.
    """
    if not isinstance(summary, dict):
        return summary
    compact = {key: summary[key] for key in ("ticket_count", "probability") if key in summary}
    four_plus = summary.get("four_plus")
    if isinstance(four_plus, dict) and "probability" in four_plus:
        compact["four_plus"] = {"probability": four_plus["probability"]}
    return compact


def compact_characteristics(characteristics):
    """저장용으로 예측 특성을 줄인다. 받은 dict는 바꾸지 않는다.

    역사 패턴 방식(calibrated)의 예측은 한 장마다 약 4.7KB의 진단을 달고 나온다.
    대부분 같은 배치 5장이나 같은 회차 전체가 공유하는 값이고, 저장한 뒤에는 읽는 곳이 없다.
    그대로 쌓으면 predictions.db 가 주당 약 4.8MB 늘어 GitHub 파일 한도(100MB)에 닿는다.
    출처(학습 회차, 대상 회차, 이력 해시, 시드, 정책 지문, 모델 상태와 버전)는 모두 남긴다.

    값을 더 남길 때는 한 장이 900바이트를 넘지 않게 한다. 약 920바이트를 넘으면 SQLite 4KB 쪽에
    4줄 대신 3줄이 들어가 DB 증가량이 약 27% 늘어난다(2026-12-22 실측).
    """
    if not isinstance(characteristics, dict):
        return characteristics
    compact = dict(characteristics)
    if "portfolio_probability" in compact:
        compact["portfolio_probability"] = _compact_portfolio(compact["portfolio_probability"])
    selection = compact.get("calibrated_selection")
    if isinstance(selection, dict):
        selection = {key: value for key, value in selection.items() if key not in _FIXED_SELECTION_NOTES}
        if "portfolio_probability" in selection:
            portfolio = _compact_portfolio(selection["portfolio_probability"])
            # 바깥 portfolio_probability 와 같으면 한 번만 남긴다.
            if portfolio == compact.get("portfolio_probability"):
                del selection["portfolio_probability"]
            else:
                selection["portfolio_probability"] = portfolio
        models = selection.get("models")
        if isinstance(models, dict) and isinstance(models.get("diagnostics"), dict):
            diagnostics = models["diagnostics"]
            # 학습 상세(계수, 설정값 약 1.5KB)는 이력 해시, 시드, 코드, 라이브러리 버전으로
            # 다시 만들 수 있다. 학습 성공 여부를 읽는 코드가 같은 경로(diagnostics.ml.status)를
            # 쓰므로 구조는 유지한다.
            summary = {key: diagnostics[key] for key in ("algorithm_version",) if key in diagnostics}
            for name in ("bayesian", "ml"):
                part = diagnostics.get(name)
                if isinstance(part, dict):
                    kept = {key: part[key] for key in ("status", "sklearn_version") if key in part}
                    if kept:
                        summary[name] = kept
            selection["models"] = dict(models, diagnostics=summary)
        compact["calibrated_selection"] = selection
    return compact


class PredictionTracker:
    """예측 번호 관리 클래스"""
    
    def __init__(self, db_path: str = None):
        """
        데이터베이스 초기화
        
        Args:
            db_path: 데이터베이스 경로 (기본값: data/predictions/predictions.db)
        """
        if db_path is None:
            base_path = Path(__file__).parent.parent.parent
            db_path = base_path / "data" / "predictions" / "predictions.db"
        
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        self._init_database()
    
    def _init_database(self):
        """데이터베이스 테이블 생성"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # predictions 테이블
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round INTEGER NOT NULL,
                    prediction_date TIMESTAMP DEFAULT (datetime('now', 'localtime')),  -- KST 기준
                    set_number INTEGER NOT NULL,
                    numbers TEXT NOT NULL,
                    confidence REAL,
                    source TEXT,
                    characteristics TEXT
                )
            """)
            
            # prediction_results 테이블
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS prediction_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round INTEGER NOT NULL,
                    prediction_id INTEGER,
                    actual_numbers TEXT NOT NULL,
                    bonus_number INTEGER,
                    match_count INTEGER,
                    bonus_match BOOLEAN DEFAULT 0,
                    rank INTEGER,
                    prize_amount INTEGER,
                    check_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (prediction_id) REFERENCES predictions(id)
                )
            """)
            
            # weekly_performance 테이블
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS weekly_performance (
                    round INTEGER PRIMARY KEY,
                    prediction_count INTEGER DEFAULT 5,
                    checked BOOLEAN DEFAULT 0,
                    best_match INTEGER,
                    best_rank INTEGER,
                    rank_1_count INTEGER DEFAULT 0,
                    rank_2_count INTEGER DEFAULT 0,
                    rank_3_count INTEGER DEFAULT 0,
                    rank_4_count INTEGER DEFAULT 0,
                    rank_5_count INTEGER DEFAULT 0,
                    total_prize INTEGER DEFAULT 0,
                    accuracy_rate REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # 인덱스 생성
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_predictions_round ON predictions(round)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_predictions_date ON predictions(prediction_date)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_results_round ON prediction_results(round)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_results_rank ON prediction_results(rank)")
            
            conn.commit()
            self.logger.info(f"데이터베이스 초기화 완료: {self.db_path}")
    
    def save_predictions(self, round_num: int, predictions: List[Dict], replace: bool = False,
                         *, require_new: bool = False) -> bool:
        """
        예측 5세트 저장
        
        Args:
            round_num: 회차 번호
            predictions: 예측 번호 리스트 (5세트)
                [
                    {
                        'numbers': [1, 2, 3, 4, 5, 6],
                        'confidence': 0.85,
                        'source': 'Ensemble',
                        'characteristics': {...}
                    },
                    ...
                ]
            replace: True면 기존 예측 삭제 후 저장, False면 누적 저장
            require_new: 신규 발급 시 전체 요청이 신규인 경우에만 저장한다.
        
        Returns:
            성공 여부
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Serialize the duplicate check, set numbering and the writes.
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.cursor()

                # replace=True이면 기존 예측 삭제
                if replace:
                    cursor.execute("DELETE FROM predictions WHERE round = ?", (round_num,))
                    self.logger.info(f"{round_num}회차 기존 예측 {cursor.rowcount}개 삭제")
                    start_set_number = 1
                else:
                    # 누적 저장인 경우 기존 로직
                    cursor.execute("SELECT MAX(set_number) FROM predictions WHERE round = ?", (round_num,))
                    result = cursor.fetchone()
                    start_set_number = (result[0] + 1) if result[0] else 1

                # 같은 회차에 이미 저장된 조합(6개 번호 동일)은 재저장하지 않는다.
                # 같은 조합을 여러 세트로 사면 커버리지가 그만큼 낭비되므로
                # (핵심 전략: 같은 예산으로 서로 다른 조합 커버 최대화) 신규 조합만 누적한다.
                existing_combos = set()
                if not replace:
                    cursor.execute("SELECT numbers FROM predictions WHERE round = ?", (round_num,))
                    for (numbers_text,) in cursor.fetchall():
                        try:
                            existing_combos.add(tuple(sorted(int(x) for x in numbers_text.split(','))))
                        except ValueError:
                            continue
                unique_predictions = []
                skipped_count = 0
                for pred in predictions:
                    combo_key = tuple(sorted(int(n) for n in pred['numbers']))
                    if combo_key in existing_combos:
                        skipped_count += 1
                        continue
                    existing_combos.add(combo_key)
                    unique_predictions.append(pred)
                if require_new and (skipped_count or not unique_predictions):
                    raise ValueError("신규 발급 조합이 비었거나 이미 발급된 조합을 포함합니다")
                if skipped_count:
                    self.logger.info(
                        f"{round_num}회차 중복 조합 {skipped_count}세트 저장 생략 "
                        f"(신규 {len(unique_predictions)}세트만 저장)")
                predictions = unique_predictions

                # Explicit offset avoids relying on old SQLite defaults (UTC) or
                # the host's local timezone. Existing historical rows are retained.
                prediction_date = datetime.now(pytz.timezone('Asia/Seoul')).isoformat(timespec='seconds')
                # 예측 저장
                for idx, pred in enumerate(predictions):
                    set_number = start_set_number + idx
                    # numpy int32를 일반 int로 변환
                    numbers = [int(n) for n in pred['numbers']]
                    numbers_str = ','.join(map(str, numbers))
                    # NumPy 타입을 Python 기본 타입으로 변환
                    characteristics = compact_characteristics(
                        convert_numpy_to_python(pred.get('characteristics', {})))
                    characteristics_json = json.dumps(
                        characteristics,
                        cls=NumpyJSONEncoder,
                        ensure_ascii=False,
                        separators=(',', ':'),
                    )
                    
                    cursor.execute("""
                        INSERT INTO predictions 
                        (round, set_number, numbers, confidence, source, characteristics, prediction_date)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        round_num,
                        set_number,
                        numbers_str,
                        None if pred.get('confidence') is None else float(pred['confidence']),
                        pred.get('source', 'Unknown'),
                        characteristics_json,
                        prediction_date
                    ))
                
                # weekly_performance 레코드 생성/갱신
                # [2026-08-06 수정] 기존엔 INSERT OR IGNORE라 '첫 저장 시점의 값'(대개 5)에
                # 영구 고정됐다. bulk가 회차당 400~500장을 누적하는데도 기록은 5로 남아,
                # DB/로그만 보면 발행 규모를 알 수 없었다. 실제 누적 장수로 동기화한다.
                cursor.execute("SELECT COUNT(*) FROM predictions WHERE round = ?", (round_num,))
                actual_count = cursor.fetchone()[0]
                cursor.execute("""
                    INSERT INTO weekly_performance (round, prediction_count)
                    VALUES (?, ?)
                    ON CONFLICT(round) DO UPDATE SET
                        checked = CASE WHEN ? THEN 0 ELSE weekly_performance.checked END,
                        prediction_count = excluded.prediction_count,
                        updated_at = CURRENT_TIMESTAMP
                """, (round_num, actual_count, bool(predictions or replace)))
                
                conn.commit()
                
                # JSON 백업 저장 (중복 제거된 신규분만)
                if predictions or replace:
                    self._save_json_backup(round_num, predictions, replace=replace)

                if predictions:
                    self.logger.info(f"{round_num}회차 예측 {len(predictions)}세트 저장 완료")
                else:
                    self.logger.info(f"{round_num}회차 신규 저장 없음 (요청분 전체가 기존 조합과 중복)")
                return True
                
        except Exception as e:
            self.logger.error(f"예측 저장 실패: {e}")
            return False
    
    def _convert_to_json_serializable(self, obj):
        """numpy 타입을 JSON 직렬화 가능한 타입으로 변환"""
        import numpy as np
        
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: self._convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        else:
            return obj
    
    def _save_json_backup(self, round_num: int, predictions: List[Dict], replace: bool = False):
        """JSON 형식으로 백업 저장
        
        Args:
            round_num: 회차 번호
            predictions: 예측 리스트
            replace: True면 기존 파일 덮어쓰기, False면 누적
        """
        try:
            # 연도별 디렉토리 생성
            # IMPORTANT: 한국 시간대(KST) 사용 - 절대 변경하지 말 것!
            kst = pytz.timezone('Asia/Seoul')
            year = datetime.now(kst).year
            json_dir = self.db_path.parent / str(year)
            json_dir.mkdir(exist_ok=True)
            
            # 파일 경로
            json_path = json_dir / f"week_{round_num}.json"
            
            if replace or not json_path.exists():
                # 새로운 JSON 데이터 구성 (덮어쓰기)
                json_data = {
                    "round": round_num,
                    "prediction_date": datetime.now(pytz.timezone('Asia/Seoul')).isoformat(),  # KST 시간
                    "model_version": "2.0",
                    "predictions": []
                }
                existing_count = 0
            else:
                # 기존 파일에 누적 (손상된 파일 처리)
                try:
                    with open(json_path, 'r', encoding='utf-8') as f:
                        json_data = json.load(f)
                    existing_count = len(json_data.get("predictions", []))
                except (json.JSONDecodeError, ValueError) as json_err:
                    # 손상된 JSON 파일 - 새로 생성
                    self.logger.warning(f"손상된 JSON 파일 감지, 새로 생성: {json_path} ({json_err})")
                    json_data = {
                        "round": round_num,
                        "prediction_date": datetime.now(pytz.timezone('Asia/Seoul')).isoformat(),
                        "model_version": "2.0",
                        "predictions": []
                    }
                    existing_count = 0
            
            # 예측 추가
            for i, pred in enumerate(predictions, existing_count + 1 if not replace else 1):
                # numpy 타입을 일반 타입으로 변환
                numbers = [int(self._convert_to_json_serializable(n)) for n in pred['numbers']]
                characteristics = compact_characteristics(
                    self._convert_to_json_serializable(pred.get('characteristics', {})))

                json_data["predictions"].append({
                    "set": i,
                    "numbers": numbers,
                    "confidence": None if pred.get('confidence') is None else float(pred['confidence']),
                    "source": pred.get('source', 'Unknown'),
                    "characteristics": characteristics
                })
            
            # 결과 섹션 초기화 (기존 결과가 없을 때만)
            if "result" not in json_data:
                json_data["result"] = {
                    "checked": False,
                    "check_date": None,
                    "actual_numbers": None,
                    "bonus_number": None,
                    "matches": [],
                    "best_rank": None,
                    "total_prize": 0
                }
            
            # 파일 저장
            json_path = json_dir / f"week_{round_num}.json"
            # NumPy 타입을 안전하게 변환하여 저장
            json_data_converted = convert_numpy_to_python(json_data)
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(json_data_converted, f, cls=NumpyJSONEncoder, ensure_ascii=False, indent=2)
            
            self.logger.info(f"JSON 백업 저장: {json_path}")
            
        except Exception as e:
            self.logger.error(f"JSON 백업 저장 실패: {e}")
    
    def get_predictions(self, round_num: int) -> List[Dict]:
        """
        특정 회차 예측 조회
        
        Args:
            round_num: 회차 번호
        
        Returns:
            예측 리스트
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, set_number, numbers, confidence, source, characteristics
                    FROM predictions
                    WHERE round = ?
                    ORDER BY set_number
                """, (round_num,))
                
                predictions = []
                for row in cursor.fetchall():
                    predictions.append({
                        'id': row[0],
                        'set_number': row[1],
                        'numbers': list(map(int, row[2].split(','))),
                        'confidence': row[3],
                        'source': row[4],
                        'characteristics': json.loads(row[5]) if row[5] else {}
                    })
                
                return predictions
                
        except Exception as e:
            self.logger.error(f"예측 조회 실패: {e}")
            raise  # 빈 목록으로 돌려주면 '예측 없음'으로 보여 대조 실패가 가려진다
    
    def get_issued_combos(self, round_num: int) -> List[Tuple[int, ...]]:
        """특정 회차에 이미 발행한 조합만 경량 조회 (전역 커버용).

        get_predictions()는 characteristics JSON까지 파싱해 dict를 만들어 500장 기준으로
        무겁다. 전역 커버는 '어떤 조합을 이미 냈는가'만 알면 되므로 번호만 읽는다.

        Returns:
            정렬된 6-튜플 리스트. 조회 실패는 중복 발급 방지를 위해 호출자에게 전달한다.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT numbers FROM predictions WHERE round = ?", (round_num,)
                ).fetchall()
            combos = []
            for (text,) in rows:
                try:
                    combos.append(tuple(sorted(int(x) for x in text.split(','))))
                except (ValueError, AttributeError):
                    continue
            return combos
        except Exception as e:
            self.logger.error(f"기발행 조합 조회 실패: {e}")
            raise

    def get_unchecked_rounds(self) -> List[int]:
        """
        아직 당첨 대조를 하지 않은 회차 전체 조회 (오래된 회차부터)

        기존 get_latest_unchecked는 최신 1개 회차만 반환해, 최신 회차가
        미추첨(waiting)이면 그 이전 회차들(예: 1228, 1230)의 대조가 영구히
        스킵되는 문제가 있었다. 소급 대조를 위해 전체 목록을 제공한다.

        Returns:
            미확인 회차 번호 목록 (오름차순)
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT DISTINCT p.round
                    FROM predictions p
                    LEFT JOIN weekly_performance wp ON p.round = wp.round
                    WHERE wp.checked = 0 OR wp.checked IS NULL
                    ORDER BY p.round ASC
                """)
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            self.logger.error(f"미확인 회차 목록 조회 실패: {e}")
            raise  # 빈 목록으로 돌려주면 '대조할 것 없음'으로 보여 실패가 가려진다

    def get_latest_unchecked(self) -> Optional[Dict]:
        """
        아직 확인하지 않은 최신 예측 조회

        Returns:
            미확인 예측 정보 또는 None
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT p.round, COUNT(p.id) as pred_count
                    FROM predictions p
                    LEFT JOIN weekly_performance wp ON p.round = wp.round
                    WHERE wp.checked = 0 OR wp.checked IS NULL
                    GROUP BY p.round
                    ORDER BY p.round DESC
                    LIMIT 1
                """)
                
                row = cursor.fetchone()
                if row:
                    return {
                        'round': row[0],
                        'prediction_count': row[1],
                        'predictions': self.get_predictions(row[0])
                    }
                
                return None
                
        except Exception as e:
            self.logger.error(f"미확인 예측 조회 실패: {e}")
            return None
    
    def update_characteristics(self, prediction_id: int, characteristics: Dict):
        """
        예측 특성 업데이트
        
        Args:
            prediction_id: 예측 ID
            characteristics: 특성 정보
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                # NumPy 타입을 Python 기본 타입으로 변환
                characteristics_converted = compact_characteristics(convert_numpy_to_python(characteristics))
                characteristics_json = json.dumps(characteristics_converted, cls=NumpyJSONEncoder,
                                                  ensure_ascii=False, separators=(',', ':'))
                cursor.execute("""
                    UPDATE predictions
                    SET characteristics = ?
                    WHERE id = ?
                """, (characteristics_json, prediction_id))
                conn.commit()
                
        except Exception as e:
            self.logger.error(f"특성 업데이트 실패: {e}")
    
    def get_performance_summary(self, recent_rounds: int = 10) -> Dict:
        """
        최근 성과 요약 조회
        
        Args:
            recent_rounds: 조회할 최근 회차 수
        
        Returns:
            성과 요약 정보
        """
        return self._eligible_performance_summary(recent_rounds)

    def _load_eligible_results(self) -> Dict:
        """Read official draw dates next to the standard predictions directory."""
        lotto_path = self.db_path.parent.parent / 'lotto_numbers.db'
        with sqlite3.connect(lotto_path.resolve().as_uri() + '?mode=ro', uri=True) as conn:
            dates = dict(conn.execute('SELECT round, draw_date FROM lotto_numbers'))
        return load_eligible_predictions(self.db_path, dates, evaluated_only=True)

    def _eligible_performance_summary(self, recent_rounds: int) -> Dict:
        empty = {
            'total_rounds': 0, 'total_predictions': 0, 'total_wins': 0, 'win_rate': 0,
            'rank_distribution': {f'{rank}등': 0 for rank in range(1, 6)},
            'total_prize': 0, 'avg_accuracy': 0, 'excluded_predictions': 0,
        }
        try:
            eligibility = self._load_eligible_results()
            records = eligibility['eligible']
            recent = set(sorted({r['round'] for r in records}, reverse=True)[:max(0, recent_rounds)])
            records = [r for r in records if r['round'] in recent]
            ranks = empty['rank_distribution'].copy()
            matches_by_round = {}
            for record in records:
                label = f"{record['rank']}등"
                if label in ranks:
                    ranks[label] += 1
                matches_by_round.setdefault(record['round'], []).append(record['match_count'] or 0)
            wins = sum(ranks.values())
            return {
                'total_rounds': len(recent), 'total_predictions': len(records), 'total_wins': wins,
                'win_rate': wins / len(records) if records else 0,
                'rank_distribution': ranks,
                'total_prize': sum(r['prize_amount'] or 0 for r in records),
                'avg_accuracy': sum(sum(v) / len(v) for v in matches_by_round.values()) / len(recent) if recent else 0,
                'excluded_predictions': sum(r['round'] in recent for r in eligibility['excluded']),
            }
        except Exception as exc:
            self.logger.error(f'검증 가능한 성과 요약 조회 실패: {exc}')
            return empty

    def get_recent_trend(self, recent_rounds: int = 20) -> Dict:
        """회차별 실측 성적 추이 요약 (지속학습 가시화 2026-07-04).

        weekly_performance의 대조 완료(checked=1) 회차를 최신순 N개 조회해
        등수적중률(5등+ = 3개 일치 이상)과 초기하 정확값 기반 무작위 기대를 함께 반환한다.
        NO FAKE DATA: 전부 실측 기록 + 폐쇄형 확률(조합론 정확값). 성능 주장 아님.
        """
        try:
            from math import comb
            eligibility = self._load_eligible_results()
            grouped = {}
            for record in eligibility['eligible']:
                grouped.setdefault(record['round'], []).append(record)
            rows = []
            for rnd in sorted(grouped, reverse=True)[:max(0, recent_rounds)]:
                records = grouped[rnd]
                best_rank = min((r['rank'] for r in records if r['rank']), default=0)
                rows.append((rnd, max(r['match_count'] or 0 for r in records), best_rank, len(records)))
            if not rows:
                return {'rounds_checked': 0}

            # 무작위 기대: 단일 조합 3개+ 일치 확률(초기하 정확값) -> 회차별 세트수 k에 대해
            # 1-(1-p3)^k 의 평균 (회차마다 저장 세트 수가 다를 수 있어 회차별 계산)
            _c456 = comb(45, 6)
            p3 = sum(comb(6, m) * comb(39, 6 - m) for m in (3, 4, 5, 6)) / _c456
            expects = [1.0 - (1.0 - p3) ** max(int(r[3] or 5), 1) for r in rows]

            rank_hits = sum(1 for r in rows if r[2] and 1 <= int(r[2]) <= 5)
            n = len(rows)
            return {
                'rounds_checked': n,
                'excluded_predictions': len(eligibility['excluded']),
                'rank_hit_rounds': rank_hits,
                'rank_hit_rate': rank_hits / n,
                'random_expect': sum(expects) / n,
                'avg_best_match': sum(int(r[1] or 0) for r in rows) / n,
                # 최신순 조회를 회차 오름차순으로 뒤집어 '시간 흐름' 표시
                'recent5': [(int(r[0]), int(r[1] or 0)) for r in reversed(rows[:5])],
                'per_round': [
                    {'round': int(r[0]), 'best_match': int(r[1] or 0),
                     'best_rank': int(r[2] or 0), 'sets': int(r[3] or 5)}
                    for r in reversed(rows)
                ],
            }
        except Exception as e:
            self.logger.error(f"추이 요약 조회 실패: {e}")
            return {'rounds_checked': 0}
