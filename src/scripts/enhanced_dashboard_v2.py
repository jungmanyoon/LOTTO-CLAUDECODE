"""
향상된 로또 예측 대시보드 v2
- 화면 저장 기능
- 당첨번호 상단 표시
- 표 형태 예측 번호
- UX 개선
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import gzip
import json
import re
import sqlite3
import random
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from flask import Flask, render_template_string, jsonify, request, send_file
import logging
import base64
from io import BytesIO
import pytz  # 한국 시간대 처리를 위해 추가
from src.core.pool_warmup import PoolWarmer
from src.core.prediction_eligibility import (
    classify_prediction_timestamp, legacy_prediction_timezone, load_eligible_predictions,
)

# SECURITY: CSRF protection and Rate Limiting
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# ConfigManager import 추가
try:
    from src.utils.config_manager import ConfigManager
except ImportError:
    ConfigManager = None

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

app = Flask(__name__)


@app.after_request
def compress_response(response):
    """화면과 JSON 을 gzip 으로 보낸다. 한 회차 발행분이 수백 KB 라 휴대폰에서 오래 걸렸다."""
    if (response.direct_passthrough or response.status_code != 200 or 'Content-Encoding' in response.headers
            or response.mimetype not in ('text/html', 'application/json')
            or not request.accept_encodings['gzip']):
        return response
    body = response.get_data()
    if len(body) > 1024:
        response.set_data(gzip.compress(body, 6))
        response.headers['Content-Encoding'] = 'gzip'
        response.vary.add('Accept-Encoding')
    return response


# Werkzeug (Flask 내부 서버) 로그 레벨을 WARNING으로 설정
# API 요청 로그 (GET /api/...) 감소
werkzeug_log = logging.getLogger('werkzeug')
werkzeug_log.setLevel(logging.WARNING)

# SECURITY: Configure secret key for CSRF protection (SEC-001: 파일 기반 영구 키)
from pathlib import Path

def get_or_create_secret_key(key_file: str = '.secret_key') -> str:
    """SECRET_KEY를 파일에서 로드하거나 새로 생성

    Args:
        key_file: 키 파일 경로

    Returns:
        str: SECRET_KEY 값
    """
    # 프로젝트 루트 기준으로 경로 설정
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    key_path = Path(os.path.join(project_root, key_file))

    if key_path.exists():
        return key_path.read_text(encoding='utf-8').strip()

    # 새 키 생성 및 저장
    secret_key = os.urandom(32).hex()
    key_path.write_text(secret_key, encoding='utf-8')

    # Windows에서는 os.chmod가 제한적이므로 try-except로 처리
    try:
        os.chmod(str(key_path), 0o600)  # owner만 읽기/쓰기
    except (OSError, PermissionError):
        pass  # Windows에서는 권한 설정이 다르게 동작

    logging.info(f"새 SECRET_KEY 생성됨: {key_path}")
    return secret_key

app.config['SECRET_KEY'] = get_or_create_secret_key()

# SECURITY: Initialize CSRF protection
csrf = CSRFProtect(app)

# SECURITY: Initialize Rate Limiter (SEC-003: 강화된 Rate Limit)
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    # 읽기 주소의 기본 한도. 화면을 한 번 열면 주소 15개를 부르고 열어 두면 1분마다 다시 묻는다.
    # 분당 5번, 시간당 20번이던 때는 새로고침 여섯 번이나 20분이면 화면이 비었다.
    # 예측 생성과 토큰 발급은 아래에서 따로 더 좁게 막는다.
    default_limits=["120 per minute"],
    storage_uri="memory://",
    strategy="fixed-window"
)

# Rate Limit 초과 시 JSON 응답 반환 (HTML 대신)
@app.errorhandler(429)
def ratelimit_handler(e):
    """Rate limit 초과 시 JSON 에러 반환"""
    return jsonify({
        'success': False,
        'error': '요청 한도 초과. 잠시 후 다시 시도해주세요.',
        'error_code': 'RATE_LIMIT_EXCEEDED'
    }), 429

# 일반 에러 핸들러 (500 에러)
@app.errorhandler(500)
def internal_error_handler(e):
    """내부 서버 오류 시 JSON 에러 반환"""
    return jsonify({
        'success': False,
        'error': '서버 내부 오류가 발생했습니다.',
        'error_code': 'INTERNAL_SERVER_ERROR'
    }), 500

# 404 에러 핸들러
@app.errorhandler(404)
def not_found_handler(e):
    """페이지를 찾을 수 없을 때 JSON 에러 반환"""
    return jsonify({
        'success': False,
        'error': '요청한 리소스를 찾을 수 없습니다.',
        'error_code': 'NOT_FOUND'
    }), 404


# ============================================================
# SEC-002: 토큰 기반 인증 시스템
# ============================================================
import secrets
from functools import wraps

class TokenAuthenticator:
    """간단한 토큰 기반 인증 (SEC-002)

    - 로컬호스트(127.0.0.1, localhost)는 인증 없이 허용
    - 외부 접근 시 Bearer 토큰 필요
    """

    def __init__(self, token_file: str = '.api_tokens'):
        self.token_file = token_file
        self.tokens = set()
        self._load_tokens()

    def _get_token_path(self) -> str:
        """토큰 파일 경로 반환"""
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(project_root, self.token_file)

    def _load_tokens(self):
        """저장된 토큰 로드"""
        token_path = self._get_token_path()
        if os.path.exists(token_path):
            try:
                with open(token_path, 'r', encoding='utf-8') as f:
                    self.tokens = set(line.strip() for line in f if line.strip())
            except Exception as e:
                logging.warning(f"토큰 로드 실패: {e}")

    def generate_token(self) -> str:
        """새 토큰 생성 및 저장"""
        token = secrets.token_urlsafe(32)
        self.tokens.add(token)

        token_path = self._get_token_path()
        try:
            with open(token_path, 'a', encoding='utf-8') as f:
                f.write(token + '\n')
            # Windows에서는 chmod 제한적
            try:
                os.chmod(token_path, 0o600)
            except (OSError, PermissionError):
                pass
            logging.info(f"새 API 토큰 생성됨")
        except Exception as e:
            logging.error(f"토큰 저장 실패: {e}")

        return token

    def verify(self, token: str) -> bool:
        """토큰 검증"""
        return token in self.tokens

    def is_localhost(self, remote_addr: str) -> bool:
        """로컬호스트 여부 확인"""
        return remote_addr in ('127.0.0.1', 'localhost', '::1', None)


# 인증 관리자 초기화
authenticator = TokenAuthenticator()


def _mask_ip(ip: str) -> str:
    """IP 주소 마스킹 (SEC-005: 민감 정보 보호)

    예: 192.168.1.100 -> 192.168.*.***
    """
    if not ip:
        return 'unknown'
    parts = ip.split('.')
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.*.*"
    return ip[:len(ip)//2] + '*' * (len(ip) - len(ip)//2)


def _is_public_server():
    """HF Space(SPACE_ID 자동 설정) 또는 공개 모드로 켠 서버인지."""
    return bool(os.environ.get('SPACE_ID')) or os.environ.get('LOTTO_DASHBOARD_PUBLIC') == '1'


_pool_warmer = PoolWarmer()
_generation_lock = threading.Lock()
GENERATION_WAIT_SECONDS = 60


def one_generation_at_a_time(f):
    """예측 생성과 저장을 한 번에 하나씩 처리한다.

    같은 발행 목록을 읽은 두 요청은 같은 5장을 만들어 나중 것이 저장에서 거절된다.
    차례로 처리하면 뒤 요청은 앞 요청의 결과를 반영한 다음 5장을 받는다.
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        if not _generation_lock.acquire(timeout=GENERATION_WAIT_SECONDS):
            return jsonify({'success': False,
                            'error': '다른 예측을 만들고 있습니다. 잠시 뒤 다시 눌러 주세요.'}), 409
        try:
            return f(*args, **kwargs)
        finally:
            _generation_lock.release()
    return decorated


def require_auth(f):
    """인증 필요 데코레이터 (SEC-002)

    - 로컬호스트 접근: 인증 없이 허용
    - 외부 접근: Bearer 토큰 필요

    SEC-005: 토큰 값 로깅 금지, IP 마스킹 적용
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        remote_addr = request.remote_addr

        # [HF 배포 2026-07-04] 공개 배포 모드 인증 우회.
        # HF Space는 SPACE_ID 환경변수를 자동 설정하므로 이를 감지(또는 명시적
        # LOTTO_DASHBOARD_PUBLIC=1)하면 인증 없이 허용한다. 근거: 공개 로또 대시보드라
        # 민감정보가 없고, 예측 생성은 무해하며, @limiter rate limit(예: 30/시간)이 남용을 막는다.
        # HF에선 토큰 발급 API가 '로컬 전용'이라 토큰을 얻을 수조차 없어(구조적 막힘) 이 우회가
        # 없으면 외부 사용자가 예측 생성을 전혀 못 한다. 로컬 실행은 아래 is_localhost로 그대로 통과.
        if _is_public_server():
            return f(*args, **kwargs)

        # 로컬호스트는 인증 없이 허용
        if authenticator.is_localhost(remote_addr):
            return f(*args, **kwargs)

        # 외부 접근은 토큰 검증
        auth_header = request.headers.get('Authorization', '')

        if not auth_header.startswith('Bearer '):
            # SEC-005: IP 마스킹, 토큰 값 노출 금지
            logging.warning(f"[SEC] 인증 실패 - 헤더 없음 (IP: {_mask_ip(remote_addr)})")
            return jsonify({
                'success': False,
                'error': 'Authorization 헤더가 필요합니다 (Bearer 토큰)',
                'error_code': 'AUTH_REQUIRED'
            }), 401

        token = auth_header[7:]  # "Bearer " 제거

        if not authenticator.verify(token):
            # SEC-005: 토큰 값 노출 없이 실패 로깅
            logging.warning(f"[SEC] 인증 실패 - 잘못된 토큰 (IP: {_mask_ip(remote_addr)})")
            return jsonify({
                'success': False,
                'error': '유효하지 않은 토큰입니다',
                'error_code': 'AUTH_FAILED'
            }), 401

        return f(*args, **kwargs)
    return decorated


def require_auth_strict(f):
    """엄격한 인증 데코레이터 (민감한 API용)

    - 모든 접근에 토큰 필요 (로컬호스트 포함)

    SEC-005: 토큰 값 로깅 금지, IP 마스킹 적용
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        remote_addr = request.remote_addr
        auth_header = request.headers.get('Authorization', '')

        if not auth_header.startswith('Bearer '):
            # SEC-005: IP 마스킹, 토큰 값 노출 금지
            logging.warning(f"[SEC-STRICT] 인증 실패 - 헤더 없음 (IP: {_mask_ip(remote_addr)})")
            return jsonify({
                'success': False,
                'error': 'Authorization 헤더가 필요합니다 (Bearer 토큰)',
                'error_code': 'AUTH_REQUIRED'
            }), 401

        token = auth_header[7:]

        if not authenticator.verify(token):
            # SEC-005: 토큰 값 노출 없이 실패 로깅
            logging.warning(f"[SEC-STRICT] 인증 실패 - 잘못된 토큰 (IP: {_mask_ip(remote_addr)})")
            return jsonify({
                'success': False,
                'error': '유효하지 않은 토큰입니다',
                'error_code': 'AUTH_FAILED'
            }), 401

        return f(*args, **kwargs)
    return decorated


# 토큰 생성 엔드포인트 (로컬호스트에서만 접근 가능)
@app.route('/api/generate-token', methods=['POST'])
@limiter.limit("3 per day")  # 하루 3번으로 제한
def generate_api_token():
    """API 토큰 생성 (로컬호스트 전용)"""
    if not authenticator.is_localhost(request.remote_addr):
        return jsonify({
            'success': False,
            'error': '토큰 생성은 로컬호스트에서만 가능합니다',
            'error_code': 'FORBIDDEN'
        }), 403

    token = authenticator.generate_token()
    return jsonify({
        'success': True,
        'token': token,
        'message': '토큰이 생성되었습니다. 안전하게 보관하세요.'
    })
# ============================================================


class EnhancedLottoDashboard:
    """향상된 로또 대시보드 v2"""
    
    def __init__(self):
        # 프로젝트 루트 디렉토리 기준으로 절대 경로 설정
        self.project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.db_path = os.path.join(self.project_root, "data/combinations.db")  # Legacy DB
        self.lotto_db_path = os.path.join(self.project_root, "data/lotto_numbers.db")  # Actual winning numbers DB
        self.predictions_db_path = os.path.join(self.project_root, "data/predictions/predictions.db")
        self.logger = logging.getLogger(__name__)
        self.filter_validation_results = {}  # 필터 검증 결과 저장

        # ConfigManager에서 필터 설정 가져오기
        self.filter_criteria = self._load_filter_criteria()
    
    def _load_filter_criteria(self) -> Dict:
        """필터 기준값 로드"""
        try:
            if ConfigManager:
                config_manager = ConfigManager()
                if config_manager.adaptive_config:
                    dynamic_criteria = config_manager.adaptive_config.get('dynamic_criteria', {})
                    return {
                        'consecutive': dynamic_criteria.get('consecutive', {'max_consecutive': 4}),
                        'sum_range': dynamic_criteria.get('sum_range', {'min_sum': 68, 'max_sum': 209}),
                        'odd_even': dynamic_criteria.get('odd_even', {'excluded_counts': []})
                    }
        except Exception as e:
            self.logger.warning(f"ConfigManager 로드 실패, 기본값 사용: {e}")
        
        # 기본값
        return {
            'consecutive': {'max_consecutive': 4},
            'sum_range': {'min_sum': 68, 'max_sum': 209},
            'odd_even': {'excluded_counts': []}
        }
    
    def get_all_rounds(self) -> List[int]:
        """예측이 있는 회차 번호. 빈 목록은 '예측이 없다'는 뜻이므로 읽지 못하면 오류를 그대로 올린다."""
        with sqlite3.connect(self.predictions_db_path) as conn:
            return [row[0] for row in conn.execute("SELECT DISTINCT round FROM predictions ORDER BY round DESC")]
    
    def get_predictions_by_round(self, round_num: int) -> Dict:
        """특정 회차의 모든 예측 조회"""
        try:
            with sqlite3.connect(self.predictions_db_path) as conn:
                cursor = conn.cursor()
                
                # 예측 조회 - 날짜 순으로 정렬
                cursor.execute("""
                    SELECT id, set_number, numbers, confidence, source, 
                           characteristics, prediction_date
                    FROM predictions
                    WHERE round = ?
                    ORDER BY prediction_date DESC, set_number
                """, (round_num,))
                
                predictions = []
                for row in cursor.fetchall():
                    predictions.append({
                        'id': row[0],
                        'set_number': row[1],
                        'numbers': [int(n) for n in row[2].split(',')],
                        'confidence': row[3],
                        'source': row[4],
                        'characteristics': json.loads(row[5]) if row[5] else {},
                        'date': row[6]
                    })
                
                # 당첨번호 조회
                winning_numbers = self.get_winning_numbers(round_num)
                
                # 결과 분석
                if winning_numbers:
                    naive_timezone = legacy_prediction_timezone(conn)
                    for pred in predictions:
                        pred['eligibility'] = classify_prediction_timestamp(
                            pred['date'], winning_numbers.get('date'), naive_timezone
                        )
                        pred['performance_eligible'] = pred['eligibility'] == 'eligible'
                        pred['matches'] = self.check_matches(
                            pred['numbers'], 
                            winning_numbers['numbers']
                        )
                        pred['bonus_match'] = winning_numbers['bonus'] in pred['numbers']
                        pred['rank'] = self.calculate_rank(
                            pred['matches'], 
                            pred['bonus_match']
                        )
                
                return {
                    'round': round_num,
                    'predictions': predictions,
                    'winning_numbers': winning_numbers,
                    'total_predictions': len(predictions),
                    'analysis': self.analyze_round_performance(predictions, winning_numbers)
                }
                
        except Exception as e:
            self.logger.error(f"예측 조회 실패: {e}")
            return {}
    
    def get_winning_numbers(self, round_num: int) -> Optional[Dict]:
        """당첨번호 조회"""
        try:
            # 먼저 lotto_numbers.db에서 조회 (실제 당첨번호)
            with sqlite3.connect(self.lotto_db_path) as conn:
                cursor = conn.cursor()
                
                # 최신 회차 확인
                cursor.execute("SELECT MAX(round) FROM lotto_numbers")
                latest_round = cursor.fetchone()[0]
                
                # 미래 회차인 경우 처리
                if round_num > latest_round:
                    self.logger.info(f"{round_num}회차는 아직 추첨되지 않았습니다. (최신: {latest_round}회차)")
                    return None
                
                # 예측 회차와 같은 회차의 당첨번호를 조회해야 함!
                # 1186회차 예측 -> 1186회차 당첨번호와 비교
                actual_round = round_num
                
                cursor.execute("""
                    SELECT numbers, draw_date, bonus_number 
                    FROM lotto_numbers 
                    WHERE round = ?
                """, (actual_round,))
                
                row = cursor.fetchone()
                if row:
                    # numbers는 "2,8,13,16,23,28" 형태
                    numbers_str = row[0]
                    numbers = [int(n) for n in numbers_str.split(',')]
                    
                    # 실제 보너스 번호 사용 (DB에서 조회)
                    # 데이터무결성: 보너스가 없으면 가짜로 생성하지 않고 None 유지
                    # -> 2등(5+보너스) 판정은 자동 보류(데이터 없음)되며, 수집을 유도한다.
                    bonus = row[2]
                    if bonus is None:
                        self.logger.warning(
                            f"{actual_round}회차 보너스 번호 없음 -> 2등(5+보너스) 판정 보류. "
                            f"수집하려면 'python src/scripts/complete_bonus_collection.py' 실행"
                        )

                    return {
                        'numbers': numbers[:6],  # 첫 6개만 (보너스 제외)
                        'bonus': bonus,
                        'date': row[1],
                        'round': actual_round
                    }
        except Exception as e:
            self.logger.error(f"당첨번호 조회 실패 (lotto_numbers.db): {e}")
        
        return None
    
    def check_matches(self, pred_numbers: List[int], winning_numbers: List[int]) -> int:
        """일치 개수 확인"""
        return len(set(pred_numbers) & set(winning_numbers))
    
    def calculate_rank(self, matches: int, bonus_match: bool) -> Optional[int]:
        """등수 계산"""
        if matches == 6:
            return 1
        elif matches == 5 and bonus_match:
            return 2
        elif matches == 5:
            return 3
        elif matches == 4:
            return 4
        elif matches == 3:
            return 5
        return None
    
    def analyze_round_performance(self, predictions: List[Dict], winning_numbers: Optional[Dict]) -> Dict:
        """회차별 성능 분석"""
        predictions = [p for p in predictions if p.get('performance_eligible', True)]
        if not winning_numbers or not predictions:
            return {}
        
        match_distribution = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
        rank_distribution = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        
        for pred in predictions:
            if 'matches' in pred:
                match_distribution[pred['matches']] += 1
                if pred.get('rank'):
                    rank_distribution[pred['rank']] += 1
        
        return {
            'match_distribution': match_distribution,
            'rank_distribution': rank_distribution,
            'average_matches': sum(p.get('matches', 0) for p in predictions) / len(predictions) if predictions else 0,
            'best_match': max((p.get('matches', 0) for p in predictions), default=0)
        }
    
    # 무작위 1장이 3개 이상 / 4개 이상 맞을 확률 (조합론적 상수)
    #   P(3+) = [C(6,3)C(39,3) + C(6,4)C(39,2) + C(6,5)C(39,1) + C(6,6)] / C(45,6)
    P3_PLUS = 0.023834079
    P4_PLUS = 0.001450379

    # 자유도별 양측 95% t 임계값.
    # [2026-08-06 수정] 이전에는 표본 30 미만이면 일괄 2.2를 썼는데, 표본이 4개면
    # 실제 임계값은 3.182다. 2.2를 쓰면 신뢰구간이 실제보다 좁아져 "무작위보다 확실히 낫다"는
    # 과대 확신을 만든다(회차를 잘라내 표본이 작아지면 바로 드러나는 오류).
    _T95_TABLE = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
                  7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
                  13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
                  19: 2.093, 20: 2.086, 22: 2.074, 24: 2.064, 26: 2.056, 28: 2.048,
                  30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}

    # 자유도별 양측 99% t 임계값. 판정(confirmed)에만 쓴다.
    # 매주 반복 검정하는 구조라 95%로는 진짜 효과가 0이어도 1년 내 15.7% 확률로 통과한다.
    # 99%로 올리면 같은 조건에서 약 2.3%로 떨어진다(시뮬레이션 실측).
    _T99_TABLE = {1: 63.657, 2: 9.925, 3: 5.841, 4: 4.604, 5: 4.032, 6: 3.707,
                  7: 3.499, 8: 3.355, 9: 3.250, 10: 3.169, 11: 3.106, 12: 3.055,
                  13: 3.012, 14: 2.977, 15: 2.947, 16: 2.921, 17: 2.898, 18: 2.878,
                  19: 2.861, 20: 2.845, 22: 2.819, 24: 2.797, 26: 2.779, 28: 2.763,
                  30: 2.750, 40: 2.704, 60: 2.660, 120: 2.617}

    @classmethod
    def _t95(cls, df: int) -> float:
        """자유도 df의 양측 95% t 임계값. 표에 없으면 보수적으로(더 큰 값) 고른다."""
        return cls._t_from(cls._T95_TABLE, df, 12.706, 1.96)

    @classmethod
    def _t99(cls, df: int) -> float:
        """자유도 df의 양측 99% t 임계값(판정용)."""
        return cls._t_from(cls._T99_TABLE, df, 63.657, 2.576)

    @staticmethod
    def _t_from(table: dict, df: int, tiny: float, floor: float) -> float:
        if df <= 0:
            return tiny
        if df in table:
            return table[df]
        smaller = [d for d in table if d < df]
        return table[max(smaller)] if smaller else floor

    def _get_eligible_results(self) -> Dict:
        """Keep historical rows intact while excluding late/undated forecasts."""
        with sqlite3.connect(Path(self.lotto_db_path).resolve().as_uri() + '?mode=ro', uri=True) as conn:
            draw_dates = dict(conn.execute('SELECT round, draw_date FROM lotto_numbers'))
        return load_eligible_predictions(self.predictions_db_path, draw_dates, evaluated_only=True)

    def get_honest_scorecard(self, recent_limit: int = 12) -> Dict:
        """실제 발행분을 실제 당첨번호와 대조한 '정직한 성적표'.

        [왜 필요한가 - 2026-08-06]
        누적 3개이상 일치 116건이 DB에 정확히 들어 있는데도 화면에서는 볼 수 없었다.
        (성적 요약은 미추첨 회차에서 렌더되지 않고, 누적 수치는 접힌 아코디언 안에 있었다)
        추가 측정 없이, 이미 저장된 prediction_results 를 그대로 집계해 내려준다.

        무작위 기대치를 항상 함께 준다. 단일 회차 값은 변동이 크므로 화면에서
        '참고용'임을 함께 표시해야 한다.
        """
        empty = {'available': False, 'rounds': [], 'cumulative': {}}
        try:
            if not os.path.exists(self.predictions_db_path):
                return empty
            eligibility = self._get_eligible_results()
            grouped = {}
            for record in eligibility['eligible']:
                values = grouped.setdefault(record['round'], [0, 0, 0, 0])
                matches = int(record['match_count'] or 0)
                values[0] += 1
                values[1] += matches >= 3
                values[2] += matches >= 4
                values[3] = max(values[3], matches)
            rows = [(rnd, *grouped[rnd]) for rnd in sorted(grouped, reverse=True)]
            if not rows:
                return empty

            per_round = []
            for r, checked, m3, m4, best in rows:
                checked = int(checked or 0)
                if checked <= 0:
                    continue
                exp3 = checked * self.P3_PLUS
                per_round.append({
                    'round': int(r),
                    'checked': checked,
                    'hits3': int(m3 or 0),
                    'hits4': int(m4 or 0),
                    'best': int(best or 0),
                    'expected3': round(exp3, 2),
                    'ratio': round((m3 or 0) / exp3, 2) if exp3 > 0 else None,
                })

            tot_checked = sum(x['checked'] for x in per_round)
            tot3 = sum(x['hits3'] for x in per_round)
            tot4 = sum(x['hits4'] for x in per_round)
            exp3 = tot_checked * self.P3_PLUS
            exp4 = tot_checked * self.P4_PLUS

            # Use the same ticket-weighted estimator as ratio3. A draw is
            # one independent cluster even if it contains thousands of tickets.
            ci_low = ci_high = None
            k = len(per_round)
            if k >= 3 and exp3 > 0:
                rate = tot3 / tot_checked
                residuals = [x['hits3'] - rate * x['checked'] for x in per_round]
                se = (k / (k - 1) * sum(r * r for r in residuals)) ** 0.5 / tot_checked
                if se > 0:
                    margin = self._t95(k - 1) * se
                    ci_low = round(max(rate - margin, 0.0) / self.P3_PLUS, 2)
                    ci_high = round(min(rate + margin, 1.0) / self.P3_PLUS, 2)

            return {
                'available': True,
                'excluded_predictions': len(eligibility['excluded']),
                'eligibility_rule': '추첨일 20:00 KST 판매 마감 전 발행분만 집계',
                'rounds': per_round[:recent_limit],
                'cumulative': {
                    'rounds': k,
                    'checked': tot_checked,
                    'hits3': tot3,
                    'expected3': round(exp3, 1),
                    'ratio3': round(tot3 / exp3, 2) if exp3 > 0 else None,
                    'ci_low': ci_low,
                    'ci_high': ci_high,
                    'hits4': tot4,
                    'expected4': round(exp4, 2),
                    'one_in': round(1 / self.P3_PLUS, 1),
                },
            }
        except Exception as e:
            self.logger.error(f"정직 성적표 집계 실패: {e}")
            return empty

    # 판정에 요구하는 최소 회차 수. 표본이 적으면 우연히 좋은 구간이 나오기 쉬우므로
    # 아무리 숫자가 좋아도 이 수치 아래에서는 판정을 내리지 않는다.
    VERDICT_MIN_ROUNDS = 20

    def _verdict(self, per_round: List[Dict]) -> Dict:
        """Repeated comparisons to actual buyers are descriptive only."""
        return {
            'status': 'too_few' if len(per_round) < 3 else 'unknown',
            'rounds': len(per_round), 'need_rounds': None, 'low': None, 'high': None,
            'min_rounds': None, 'comparison': 'real_buyers_descriptive_only',
        }

    def get_real_buyer_comparison(self, recent_limit: int = 10) -> Dict:
        """실제로 로또를 산 사람들의 실적 vs 우리 예측 실적 비교.

        [왜 이 비교인가 - 사용자 제안 2026-08-06]
        동행복권은 회차마다 '총 판매 게임 수'와 '등수별 당첨자 수'를 공개한다.
        그래서 "전국에서 N장이 팔렸고 3개 이상 당첨이 M건 나왔다"를 정확히 알 수 있고,
        이를 100장 단위로 환산하면 '보통 사람이 100장 사면 평균 몇 개 맞나'가 된다.
        우리 예측도 같은 방식(100장당 3개 이상 몇 건)으로 환산하면 직접 비교가 가능하다.

        이론 확률(1/42)과 비교하는 것보다 직관적이다. 실제로 돈을 주고 산 수백만 명의
        결과가 기준선이 되기 때문이다. (실측 확인: 실제 구매자 적중률은 이론값과 거의
        일치한다 - 1235회 2.376% vs 이론 2.383%. 즉 실제 구매자는 사실상 무작위 기준선이다.)

        주의: '3개 이상'으로 정의를 통일했다. 공식 통계의 1~5등 당첨자 수 합계가 곧
        '3개 이상 맞은 건수'이고, 우리 쪽도 match_count >= 3 으로 센다.
        """
        empty = {'available': False, 'rounds': [], 'summary': {}}
        try:
            if not os.path.exists(self.predictions_db_path):
                return empty

            # 우리 예측 실적 (회차별)
            eligibility = self._get_eligible_results()
            ours = {}
            for record in eligibility['eligible']:
                counts = ours.setdefault(record['round'], [0, 0])
                counts[0] += 1
                counts[1] += int(record['match_count'] or 0) >= 3
            if not ours:
                return empty

            # 실제 구매자 실적 (공식 통계). self.db_path는 레거시 combinations.db 이므로
            # 당첨번호/공식통계가 들어 있는 lotto_db_path 를 써야 한다.
            with sqlite3.connect(self.lotto_db_path) as conn:
                official = {
                    int(r): (int(ts or 0), int((w1 or 0) + (w2 or 0) + (w3 or 0) + (w4 or 0) + (w5 or 0)))
                    for r, ts, w1, w2, w3, w4, w5 in conn.execute("""
                        SELECT round, total_sales, first_winners, second_winners,
                               third_winners, fourth_winners, fifth_winners
                        FROM lotto_statistics WHERE total_sales > 0
                    """).fetchall()
                }

            per_round = []
            # [2026-08-08] 공식 통계가 아직 없는 회차(대개 방금 추첨된 최신 회차)를 담는다.
            # 예전에는 그런 회차를 통째로 건너뛰어서, 우리 대조는 이미 끝났는데도 성적표가
            # 지난 회차에 멈춰 있는 것처럼 보였다(1236회 실제 사례: 수집 버그로 통계 누락).
            # 성적표는 '마지막 회차 기준'이어야 하므로, 비교 상대가 없더라도 우리 성적은 보여준다.
            pending = []
            sum_ours_n = sum_ours_h = 0
            sum_real_games = sum_real_wins = 0
            for rnd in sorted(ours, reverse=True):
                checked, hits = ours[rnd]
                if checked <= 0:
                    continue
                sales, wins = official.get(rnd, (0, 0))
                games = sales // 1000  # 1게임 1,000원
                ours_per100 = hits / checked * 100
                if games <= 0:
                    pending.append({
                        'round': rnd,
                        'our_tickets': checked,
                        'our_hits': hits,
                        'our_per100': round(ours_per100, 2),
                        'real_games': 0,
                        'real_wins': 0,
                        'real_per100': None,
                        'ratio': None,
                        'pending': True,  # 전국 판매/당첨자 집계 대기
                    })
                    continue
                real_per100 = wins / games * 100
                per_round.append({
                    'round': rnd,
                    'our_tickets': checked,
                    'our_hits': hits,
                    'our_per100': round(ours_per100, 2),
                    'real_games': games,
                    'real_wins': wins,
                    'real_per100': round(real_per100, 2),
                    'ratio': round(ours_per100 / real_per100, 2) if real_per100 > 0 else None,
                })
                sum_ours_n += checked
                sum_ours_h += hits
                sum_real_games += games
                sum_real_wins += wins

            if not per_round and not pending:
                return empty

            # 누적 수치와 판정은 '비교 가능한 회차'만으로 계산한다(집계 대기 회차를 섞으면 왜곡된다).
            ours_all = sum_ours_h / sum_ours_n * 100 if sum_ours_n else 0.0
            real_all = sum_real_wins / sum_real_games * 100 if sum_real_games else 0.0
            # 회차별 승패(우리가 실제 구매자보다 잘한 회차 수)
            better = sum(1 for x in per_round if x['ratio'] is not None and x['ratio'] > 1)

            # 집계 대기 회차가 목록에서 밀려나지 않도록 항상 맨 앞에 둔다(최신 회차 우선).
            rows = (pending + per_round)[:recent_limit]

            return {
                'available': True,
                'excluded_predictions': len(eligibility['excluded']),
                'eligibility_rule': '추첨일 20:00 KST 판매 마감 전 발행분만 집계',
                'rounds': rows,
                'latest_round': rows[0]['round'] if rows else None,
                'summary': {
                    'rounds': len(per_round),
                    'our_tickets': sum_ours_n,
                    'our_hits': sum_ours_h,
                    'our_per100': round(ours_all, 2),
                    'real_games': sum_real_games,
                    'real_wins': sum_real_wins,
                    'real_per100': round(real_all, 2),
                    'ratio': round(ours_all / real_all, 2) if real_all > 0 else None,
                    'better_rounds': better,
                    'pending_rounds': [x['round'] for x in pending],
                },
                'verdict': self._verdict(per_round),
            }
        except Exception as e:
            self.logger.error(f"실구매자 비교 집계 실패: {e}")
            return empty

    def get_statistics(self) -> Dict:
        """전체 통계"""
        try:
            # DB 파일이 없으면 에러 반환 (데모 데이터 사용 금지)
            if not os.path.exists(self.predictions_db_path):
                self.logger.error(f"예측 DB 파일 없음: {self.predictions_db_path}")
                return {
                    'error': True,
                    'error_message': '예측 데이터베이스가 없습니다. main.py를 먼저 실행하세요.',
                    'total_predictions': 0,
                    'total_rounds': 0,
                    'avg_predictions_per_round': 0,
                    'rank_distribution': {'1등': 0, '2등': 0, '3등': 0, '4등': 0, '5등': 0},
                    'total_wins': 0
                }
            
            with sqlite3.connect(self.predictions_db_path) as conn:
                cursor = conn.cursor()
                
                # 전체 예측 수
                cursor.execute("SELECT COUNT(*) FROM predictions")
                total_predictions = cursor.fetchone()[0]
                
                # 전체 회차 수
                cursor.execute("SELECT COUNT(DISTINCT round) FROM predictions")
                total_rounds = cursor.fetchone()[0]
                
                eligibility = self._get_eligible_results()
                match_distribution = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
                rank_stats = {'1등': 0, '2등': 0, '3등': 0, '4등': 0, '5등': 0}
                for record in eligibility['eligible']:
                    matches = record['match_count']
                    if matches in match_distribution:
                        match_distribution[matches] += 1
                    label = f"{record['rank']}등"
                    if label in rank_stats:
                        rank_stats[label] += 1
                
                return {
                    'total_predictions': total_predictions,
                    'total_rounds': total_rounds,
                    'avg_predictions_per_round': total_predictions / total_rounds if total_rounds > 0 else 0,
                    'rank_distribution': rank_stats,
                    'total_wins': sum(rank_stats.values()),
                    'checked_predictions': len(eligibility['eligible']),
                    'excluded_predictions': len(eligibility['excluded']),
                    'match_distribution': match_distribution
                }
                
        except Exception as e:
            self.logger.error(f"통계 조회 실패: {e}")
            return {}

    def get_winning_statistics(self, round_num: Optional[int] = None) -> Dict:
        """당첨 통계 조회 (1~5등 당첨자 수, 당첨금액, 확률)

        Args:
            round_num: 특정 회차 (None이면 최근 회차)

        Returns:
            Dict: 당첨 통계 데이터
        """
        try:
            with sqlite3.connect(self.lotto_db_path) as conn:
                cursor = conn.cursor()

                # 특정 회차 또는 최근 회차
                if round_num:
                    cursor.execute("""
                        SELECT round, first_winners, first_prize, second_winners, second_prize,
                               third_winners, third_prize, fourth_winners, fourth_prize,
                               fifth_winners, fifth_prize, total_sales
                        FROM lotto_statistics WHERE round = ?
                    """, (round_num,))
                else:
                    cursor.execute("""
                        SELECT round, first_winners, first_prize, second_winners, second_prize,
                               third_winners, third_prize, fourth_winners, fourth_prize,
                               fifth_winners, fifth_prize, total_sales
                        FROM lotto_statistics ORDER BY round DESC LIMIT 1
                    """)

                row = cursor.fetchone()
                if row:
                    total_games = row[11] // 1000 if row[11] else 0  # 1게임 1000원 가정
                    # 1등 게임의 자동, 수동, 반자동 수. 아직 채우지 않은 DB에는 칸이 없을 수 있다.
                    types = None
                    if {'first_auto', 'first_manual', 'first_semi'} <= {
                            column[1] for column in cursor.execute('PRAGMA table_info(lotto_statistics)')}:
                        types = cursor.execute('SELECT first_auto, first_manual, first_semi FROM lotto_statistics '
                                               'WHERE round = ? AND first_auto IS NOT NULL', (row[0],)).fetchone()
                    return {
                        'round': row[0],
                        'first_types': dict(zip(('auto', 'manual', 'semi'), types)) if types else None,
                        'statistics': {
                            # JavaScript에서 접근하기 쉬운 키
                            'first_winners': row[1],
                            'first_prize': row[2],
                            'second_winners': row[3],
                            'second_prize': row[4],
                            'third_winners': row[5],
                            'third_prize': row[6],
                            'fourth_winners': row[7],
                            'fourth_prize': row[8],
                            'fifth_winners': row[9],
                            'fifth_prize': row[10],
                            # 한글 키 (하위 호환성)
                            '1등': {'winners': row[1], 'prize': row[2],
                                   'probability': f"{(row[1]/total_games*100):.8f}%" if total_games else "N/A"},
                            '2등': {'winners': row[3], 'prize': row[4],
                                   'probability': f"{(row[3]/total_games*100):.6f}%" if total_games else "N/A"},
                            '3등': {'winners': row[5], 'prize': row[6],
                                   'probability': f"{(row[5]/total_games*100):.4f}%" if total_games else "N/A"},
                            '4등': {'winners': row[7], 'prize': row[8],
                                   'probability': f"{(row[7]/total_games*100):.4f}%" if total_games else "N/A"},
                            '5등': {'winners': row[9], 'prize': row[10],
                                   'probability': f"{(row[9]/total_games*100):.2f}%" if total_games else "N/A"}
                        },
                        'probabilities': {
                            'first_place_probability': '1/8,145,060',
                            'second_place_probability': '1/1,357,510',
                            'third_place_probability': '1/35,724',
                            'fourth_place_probability': '1/733',
                            'fifth_place_probability': '1/45'
                        },
                        'total_sales': row[11],
                        'total_games': total_games
                    }

                return {'error': True, 'error_message': '통계 데이터가 없습니다.'}

        except Exception as e:
            self.logger.error(f"당첨 통계 조회 실패: {e}")
            return {'error': True, 'error_message': str(e)}

    def get_recent_performance(self, limit: int = 10) -> List[Dict]:
        """최근 회차별 성능"""
        try:
            rounds = self.get_all_rounds()[:limit]
            performance = []
            
            for round_num in rounds:
                data = self.get_predictions_by_round(round_num)
                if data and data.get('winning_numbers'):
                    performance.append({
                        'round': round_num,
                        'date': data['winning_numbers']['date'],
                        'predictions': data['total_predictions'],
                        'analysis': data.get('analysis', {})
                    })
            
            return performance
            
        except Exception as e:
            self.logger.error(f"최근 성능 조회 실패: {e}")
            return []
    
    def get_backtest_performance(self) -> Dict:
        """백테스팅 성능 데이터 조회"""
        try:
            # 먼저 데이터베이스에서 실제 백테스팅 성능 데이터 로드 시도
            performance_db_path = os.path.join(self.project_root, "data/performance_stats.db")
            self.logger.info(f"백테스팅 DB 경로 확인: {performance_db_path}, 존재: {os.path.exists(performance_db_path)}")

            if os.path.exists(performance_db_path):
                self.logger.info("데이터베이스에서 백테스팅 데이터 로드 시도...")
                performance_summary = self._load_backtest_from_db(performance_db_path)
                if performance_summary:
                    self.logger.info(f"데이터베이스에서 백테스팅 데이터 로드 성공! 모델 수: {len(performance_summary.get('by_model', []))}")

                    # API 응답용 데이터 구조로 변환 (데모 모드 제거됨 - 실제 데이터만 사용)
                    result = {
                        'error': False,
                        'total_predictions': performance_summary['overall'].get('total_predictions', 0),
                        'average_matches': performance_summary['overall'].get('avg_match_rate', 0),
                        'test_period': performance_summary['overall'].get('test_period', 'N/A'),
                        'probability_threshold': performance_summary['overall'].get('probability_threshold'),
                        'model_performance': {},
                        # 필터 성능 데이터 포함 - 실제 데이터만 사용 (가짜 데이터 금지)
                        'filter_performance': performance_summary.get('filter_performance', {})
                    }

                    # 모델별 성능 데이터 변환
                    for model_data in performance_summary.get('by_model', []):
                        model_name = model_data['model']
                        result['model_performance'][model_name] = {
                            'total_predictions': model_data['total_predictions'],
                            'avg_matches': model_data['avg_matches'],
                            'best_match': model_data['best_match'],
                            'accuracy_3plus': model_data['avg_accuracy_3plus'],
                            'match_distribution': model_data.get('match_distribution', {})
                        }

                    self.logger.info(f"API 응답 데이터 준비 완료 (DB): 총 예측={result['total_predictions']}, 필터 데이터 유무={result['filter_performance'].get('data_available', False)}")
                    return result
                else:
                    self.logger.warning("데이터베이스에서 백테스팅 데이터 로드 실패")

            # JSON 파일에서 백테스팅 결과 로드 (백업)
            backtest_files = []
            possible_paths = [
                os.path.join(self.project_root, "results/backtest_results_*.json"),
                os.path.join(self.project_root, "logs/backtesting_results.json"),
                os.path.join(self.project_root, "cache/backtesting_results.json"),
                os.path.join(self.project_root, "data/backtesting_results.json"),
                os.path.join(self.project_root, "backtesting_results.json")
            ]

            import glob
            for path_pattern in possible_paths:
                if '*' in path_pattern:
                    files = glob.glob(path_pattern)
                    backtest_files.extend(files)
                elif os.path.exists(path_pattern):
                    backtest_files.append(path_pattern)

            if backtest_files:
                # 가장 최근 파일 로드
                latest_file = max(backtest_files, key=os.path.getmtime)

                with open(latest_file, 'r', encoding='utf-8') as f:
                    backtest_data = json.load(f)

                # JSON 데이터를 API 응답 형식으로 변환 (데모 모드 제거됨 - 실제 데이터만 사용)
                result = {
                    'error': False,
                    'total_predictions': 0,
                    'average_matches': 0,
                    'test_period': 'N/A',
                    'model_performance': {}
                }

                # JSON 데이터에서 필요한 정보 추출
                if 'summary' in backtest_data:
                    summary = backtest_data['summary']
                    result['test_period'] = f"{summary.get('test_start', 'N/A')}-{summary.get('test_end', 'N/A')}회차"

                if 'model_performance' in backtest_data:
                    for model_name, model_data in backtest_data['model_performance'].items():
                        result['model_performance'][model_name] = {
                            'total_predictions': model_data.get('total_predictions', 0),
                            'avg_matches': model_data.get('avg_matches', 0),
                            'best_match': model_data.get('max_matches', 0),
                            'accuracy_3plus': model_data.get('three_plus_rate', 0),
                            'match_distribution': model_data.get('match_distribution', {})
                        }
                        result['total_predictions'] += model_data.get('total_predictions', 0)
                        result['average_matches'] += model_data.get('avg_matches', 0) * model_data.get('total_predictions', 0)

                if result['total_predictions'] > 0:
                    result['average_matches'] /= result['total_predictions']

                self.logger.info(f"API 응답 데이터 준비 완료 (JSON): 총 예측={result['total_predictions']}")
                return result

            # 실제 데이터가 없을 경우 에러 반환 (데모 데이터 사용 금지)
            self.logger.error("백테스팅 데이터를 찾을 수 없습니다. main.py를 먼저 실행하세요.")
            return self._generate_error_response("백테스팅 데이터가 없습니다. main.py를 먼저 실행하세요.")

        except Exception as e:
            self.logger.error(f"백테스팅 데이터 로드 실패: {e}")
            return self._generate_error_response(f"백테스팅 데이터 로드 실패: {str(e)}")

    def _load_backtest_from_db(self, db_path: str) -> Optional[Dict]:
        """데이터베이스에서 백테스팅 성능 데이터 로드"""
        try:
            # [코드리뷰 2026-06-27 P3] 대용량 DB의 cleanup DELETE와 동시 조회 시 'database is
            # locked' 회피: 기본 5초 대신 120초 busy_timeout 부여(쓰기 측 WAL은 영속).
            with sqlite3.connect(db_path, timeout=120) as conn:
                conn.execute("PRAGMA busy_timeout=120000")
                cursor = conn.cursor()

                # 최신 세션 정보 조회 - 캐시 무효화를 위해 매번 새로 조회
                # combination_count, ml_inclusion_rate, probability_threshold 추가 조회
                cursor.execute("""
                    SELECT id, session_date, total_rounds, test_start_round, test_end_round,
                           combination_count, ml_inclusion_rate, probability_threshold
                    FROM backtest_sessions
                    ORDER BY session_date DESC, id DESC
                    LIMIT 1
                """)
                session_row = cursor.fetchone()

                if not session_row:
                    self.logger.warning("백테스팅 세션이 없습니다.")
                    return None

                session_id, session_date, total_rounds, start_round, end_round, \
                    combination_count, ml_inclusion_rate, probability_threshold = session_row

                # 최신 세션의 모델 성능 데이터 조회
                cursor.execute("""
                    SELECT model_name, total_predictions, avg_matches, best_match,
                           accuracy_3plus, match_0, match_1, match_2, match_3, match_4, match_5, match_6
                    FROM model_performance
                    WHERE session_id = ?
                    ORDER BY model_name
                """, (session_id,))

                model_rows = cursor.fetchall()

                if not model_rows:
                    self.logger.warning(f"세션 {session_id}의 모델 성능 데이터가 없습니다.")
                    return None

                # 백테스팅 데이터 구조 생성
                model_performance = []
                total_predictions_sum = 0
                total_matches_sum = 0
                best_session_match = 0

                for row in model_rows:
                    model_name, total_preds, avg_matches, best_match, accuracy_3plus, \
                    match_0, match_1, match_2, match_3, match_4, match_5, match_6 = row

                    model_performance.append({
                        'model': model_name,
                        'total_predictions': total_preds,
                        'avg_matches': avg_matches,
                        'avg_accuracy_3plus': accuracy_3plus or 0.0,
                        'best_match': best_match,
                        'sessions': 1,  # 현재는 하나의 세션만 표시
                        'match_distribution': {
                            'match_0': match_0 or 0,
                            'match_1': match_1 or 0,
                            'match_2': match_2 or 0,
                            'match_3': match_3 or 0,
                            'match_4': match_4 or 0,
                            'match_5': match_5 or 0,
                            'match_6': match_6 or 0
                        }
                    })

                    total_predictions_sum += total_preds
                    total_matches_sum += avg_matches * total_preds
                    best_session_match = max(best_session_match, best_match)

                # 전체 통계 계산
                avg_match_rate = total_matches_sum / total_predictions_sum if total_predictions_sum > 0 else 0

                # 필터 성능 데이터 계산 - 실제 데이터만 사용, 가짜 데이터 절대 금지
                total_combinations_before = 8145060  # 45C6 = 8,145,060 (수학적 상수)

                # 실제 데이터가 있는 경우에만 계산
                if combination_count and combination_count > 0:
                    total_combinations_after = combination_count
                    reduction_rate = round((1 - combination_count / total_combinations_before) * 100, 2)
                else:
                    # 실제 데이터가 없으면 None으로 표시 (가짜 데이터 금지)
                    total_combinations_after = None
                    reduction_rate = None

                # ML 포함률도 실제 데이터만 사용
                if ml_inclusion_rate is not None and ml_inclusion_rate > 0:
                    hit_rate_in_filtered_pool = round(ml_inclusion_rate * 100, 2)
                else:
                    hit_rate_in_filtered_pool = None

                return {
                    'overall': {
                        'total_sessions': 1,
                        'avg_match_rate': avg_match_rate,
                        'best_session_match': best_session_match,
                        'total_predictions': total_predictions_sum,
                        'test_period': f"{start_round}-{end_round}회차",
                        'session_date': session_date,
                        'probability_threshold': probability_threshold  # 확률 임계값 추가
                    },
                    'by_model': model_performance,
                    'filter_performance': {
                        'total_combinations_before': total_combinations_before,  # 전체 조합 수 (수학적 상수)
                        'total_combinations_after': total_combinations_after,    # 실제 필터링 후 조합 수 (None if 데이터 없음)
                        'reduction_rate': reduction_rate,                        # 실제 감소율 (None if 데이터 없음)
                        'hit_rate_in_filtered_pool': hit_rate_in_filtered_pool,  # 실제 ML 포함률 (None if 데이터 없음)
                        'data_available': combination_count is not None and combination_count > 0  # 데이터 유무 플래그
                    }
                }

        except Exception as e:
            self.logger.error(f"데이터베이스에서 백테스팅 데이터 로드 실패: {e}")
            return None

    def _generate_error_response(self, error_message: str) -> Dict:
        """에러 응답 생성 (데모 데이터 대신 사용)"""
        return {
            'error': True,
            'error_message': error_message,
            'total_predictions': 0,
            'average_matches': 0,
            'test_period': 'N/A',
            'model_performance': {}
        }

    # NOTE: _generate_demo_backtest_data() 함수 삭제됨 - 데모 데이터 사용 금지 정책
    # 대신 _generate_error_response()를 사용하여 에러 메시지 반환
    
    def _convert_to_kst(self, datetime_str):
        """UTC 시간을 KST로 변환 - 예측 번호는 그대로 유지, 시간만 보정"""
        if not datetime_str:
            return datetime_str
        
        try:
            # IMPORTANT: 한국 시간대(KST) 유지 - 절대 변경하지 말 것!
            # 이 부분은 예측 번호를 변경하지 않고 시간 표시만 KST로 보정합니다.
            
            # 데이터베이스의 시간이 UTC로 저장된 경우 9시간 추가
            # 형식: "YYYY-MM-DD HH:MM:SS"
            if ' ' in datetime_str or 'T' in datetime_str:
                dt = datetime.fromisoformat(datetime_str)
                
                # UTC를 KST로 변환 (UTC + 9시간)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=pytz.UTC)
                kst_dt = dt.astimezone(pytz.timezone('Asia/Seoul'))
                
                # 한국 시간대로 표시 - 예측 번호는 그대로 유지
                return kst_dt.strftime('%Y-%m-%d %H:%M:%S')
                
        except Exception:
            # 변환 실패 시 원본 그대로 반환 (예측 번호 보존)
            pass
            
        return datetime_str
    
    def _process_backtest_data(self, raw_data: Dict) -> Dict:
        """원본 백테스팅 데이터를 대시보드용으로 가공"""
        try:
            # 원본 데이터 구조에 맞게 가공
            return {
                'overall': raw_data.get('summary', {}),
                'by_model': raw_data.get('model_performance', []),
                'filter_performance': raw_data.get('filter_stats', {})
            }
        except Exception as e:
            self.logger.error(f"백테스팅 데이터 가공 실패: {e}")
            return {}
    
    def check_filter_validation(self, round_num: int, winning_numbers: List[int]) -> Dict:
        """당첨번호가 필터를 통과했는지 확인"""
        try:
            # 간단한 필터 검증 (상세 검증은 filter_validator 모듈 사용)
            validation_result = {
                'passed': True,
                'failed_filters': [],
                'warning_message': None
            }
            
            # 기본 필터 확인
            # 1. 연속 번호 필터 (3개 이상 연속)
            consecutive = 0
            for i in range(len(winning_numbers) - 1):
                if winning_numbers[i+1] - winning_numbers[i] == 1:
                    consecutive += 1
                    if consecutive >= 3:
                        validation_result['passed'] = False
                        validation_result['failed_filters'].append('연속번호 필터 (3개 이상 연속)')
                        break
                else:
                    consecutive = 0
            
            # 2. 합계 범위 필터 (adaptive_filter_config.yaml 기준 사용)
            # 실제 설정값: min_sum: 68, max_sum: 209
            total_sum = sum(winning_numbers)
            if total_sum < 68 or total_sum > 209:
                validation_result['passed'] = False
                validation_result['failed_filters'].append(f'합계 필터 (합: {total_sum})')
            
            # 3. 홀짝 균형 필터 (1% 미만만 제외 - 실제로는 홀짝 6개도 1.43%/1.52%로 제외 안함)
            # adaptive_filter_config.yaml: excluded_counts: []
            odd_count = len([n for n in winning_numbers if n % 2 == 1])
            # 현재 설정상 홀짝 6개도 제외하지 않음 (1% 이상 출현)
            # if odd_count == 0 or odd_count == 6:
            #     validation_result['passed'] = False
            #     validation_result['failed_filters'].append(f'홀짝 필터 (홀수: {odd_count}개)')
            
            # 경고 메시지 생성
            if not validation_result['passed']:
                validation_result['warning_message'] = f"[ALERT] 경고: {round_num}회차 당첨번호가 {len(validation_result['failed_filters'])}개 필터에 의해 제외되었습니다!"
                self.logger.warning(validation_result['warning_message'])
            
            # 결과 저장
            self.filter_validation_results[round_num] = validation_result
            
            return validation_result
            
        except Exception as e:
            self.logger.error(f"필터 검증 중 오류: {e}")
            return {'passed': None, 'failed_filters': [], 'warning_message': None}

    def validate_prediction_numbers(self, numbers: List[int], source: str = "Unknown") -> Dict:
        """예측 번호가 필터에 위반되는지 확인 (새로운 검증 기능)"""
        validation_result = {
            'passed': True,
            'failed_filters': [],
            'warning_message': None,
            'in_filtered_pool': False,
            'filter_bypass_applied': False,
            'recommendation': 'accept'
        }

        try:
            # 기본 유효성 검사
            if len(numbers) != 6 or len(set(numbers)) != 6 or not all(1 <= n <= 45 for n in numbers):
                validation_result['passed'] = False
                validation_result['failed_filters'].append('기본 유효성')
                validation_result['recommendation'] = 'reject'
                return validation_result

            # 1. 홀짝 균형 필터 (극단적인 경우만 제외)
            odd_count = len([n for n in numbers if n % 2 == 1])
            if odd_count == 0 or odd_count == 6:
                validation_result['failed_filters'].append(f'홀짝 균형 (홀수: {odd_count}개)')

            # 2. 합계 범위 필터
            total_sum = sum(numbers)
            if total_sum < 68 or total_sum > 209:
                validation_result['failed_filters'].append(f'합계 범위 (합: {total_sum})')

            # 3. 연속 번호 필터 (3개 이상 연속)
            sorted_numbers = sorted(numbers)
            consecutive_count = 0
            max_consecutive = 0
            for i in range(len(sorted_numbers) - 1):
                if sorted_numbers[i+1] - sorted_numbers[i] == 1:
                    consecutive_count += 1
                    max_consecutive = max(max_consecutive, consecutive_count + 1)
                else:
                    consecutive_count = 0

            if max_consecutive >= 3:
                validation_result['failed_filters'].append(f'연속 번호 ({max_consecutive}개 연속)')

            # 4. 최대 간격 필터 (1-45 범위에서 너무 큰 간격)
            max_gap = max(sorted_numbers[i+1] - sorted_numbers[i] for i in range(len(sorted_numbers) - 1))
            if max_gap > 20:  # 20보다 큰 간격
                validation_result['failed_filters'].append(f'최대 간격 (간격: {max_gap})')

            # 실패한 필터가 있는지 확인
            if validation_result['failed_filters']:
                validation_result['passed'] = False

                # ML 예측인 경우 완화 로직 적용
                if source.startswith('ML/'):
                    # 중요 필터만 체크 (홀짝, 합계)
                    critical_failures = []
                    for failed_filter in validation_result['failed_filters']:
                        if '홀짝' in failed_filter or '합계' in failed_filter:
                            critical_failures.append(failed_filter)

                    if not critical_failures:
                        # 중요 필터만 통과하면 완화 적용
                        validation_result['filter_bypass_applied'] = True
                        validation_result['passed'] = True
                        validation_result['recommendation'] = 'accept_with_warning'
                        validation_result['warning_message'] = f"[WARN] ML 예측 완화 적용: {', '.join(validation_result['failed_filters'])}"
                    else:
                        validation_result['recommendation'] = 'reject'
                        validation_result['warning_message'] = f"[X] 중요 필터 실패: {', '.join(critical_failures)}"
                else:
                    validation_result['recommendation'] = 'reject'
                    validation_result['warning_message'] = f"[X] 필터 실패: {', '.join(validation_result['failed_filters'])}"

            # 필터링된 풀 확인 (실제 DB 확인은 성능상 생략, 데모 데이터 사용)
            validation_result['in_filtered_pool'] = validation_result['passed']  # 간단한 근사치

        except Exception as e:
            self.logger.error(f"예측 번호 검증 중 오류: {e}")
            validation_result['passed'] = False
            validation_result['failed_filters'].append(f'검증 오류: {str(e)}')
            validation_result['recommendation'] = 'reject'

        return validation_result

    def _generate_week_predictions_error(self, round_num: int, error_message: str) -> Dict:
        """주간 예측 에러 응답 생성 (데모 데이터 사용 금지 정책)"""
        return {
            'error': True,
            'error_message': error_message,
            'round': round_num,
            'all_predictions': [],
            'winning_numbers': None,
            'total_predictions': 0,
            'date_count': 0,
            'filter_validation': {'passed': False, 'error': True}
        }
    
    @staticmethod
    def _add_crowding(predictions: List[Dict]) -> None:
        """조합마다 몰림(1등일 때 함께 당첨될 게임이 평균의 몇 배인지)을 붙인다. 모형이 없으면 붙이지 않는다."""
        from src.core import popularity

        model = popularity.load_model()
        valid = [p for p in predictions if len(set(p['numbers'])) == 6 and all(1 <= n <= 45 for n in p['numbers'])]
        if model and valid:
            for pred, value in zip(valid, popularity.crowding([p['numbers'] for p in valid], model)):
                pred['crowding'] = round(float(value), 3)

    def get_week_predictions(self, round_num: int) -> Dict:
        """특정 회차 전 일주일간의 예측 조회 (이전 회차 추첨 후 ~ 현재 회차 추첨 전)"""
        try:
            with sqlite3.connect(self.predictions_db_path) as conn:
                cursor = conn.cursor()
                
                # 현재 회차와 이전 회차의 추첨일 가져오기
                with sqlite3.connect(self.lotto_db_path) as lotto_conn:
                    lotto_cursor = lotto_conn.cursor()
                    # 현재 회차 추첨일
                    lotto_cursor.execute("SELECT draw_date FROM lotto_numbers WHERE round = ?", (round_num,))
                    current_draw = lotto_cursor.fetchone()
                    current_draw_date = current_draw[0] if current_draw else None
                    
                    # 이전 회차 추첨일
                    lotto_cursor.execute("SELECT draw_date FROM lotto_numbers WHERE round = ?", (round_num - 1,))
                    prev_draw = lotto_cursor.fetchone()
                    prev_draw_date = prev_draw[0] if prev_draw else None
                
                # 해당 회차의 모든 예측을 조회 (간단하게 변경)
                cursor.execute("""
                    SELECT round, id, set_number, numbers, confidence, source, prediction_date
                    FROM predictions
                    WHERE round = ?
                    ORDER BY prediction_date DESC, set_number
                """, (round_num,))
                
                # 날짜별로 그룹화
                dates = set()
                all_predictions = []
                naive_timezone = legacy_prediction_timezone(conn)
                
                for row in cursor.fetchall():
                    date_str = row[6][:10] if row[6] else 'Unknown'  # YYYY-MM-DD 형식만 추출
                    
                    pred_data = {
                        'round': row[0],
                        'id': row[1],
                        'set_number': row[2],
                        'numbers': [int(n) for n in row[3].split(',')],
                        'confidence': row[4],
                        'source': row[5],
                        'datetime': self._convert_to_kst(row[6]),  # KST로 변환
                        'date': date_str,
                        'eligibility': classify_prediction_timestamp(row[6], current_draw_date, naive_timezone),
                    }
                    pred_data['performance_eligible'] = pred_data['eligibility'] == 'eligible'
                    
                    dates.add(date_str)
                    all_predictions.append(pred_data)
                
                # 당첨번호 조회
                winning_numbers = self.get_winning_numbers(round_num)
                if not winning_numbers:
                    self._add_crowding(all_predictions)
                
                # 필터 검증 (당첨번호가 있을 경우)
                filter_validation = None
                if winning_numbers:
                    filter_validation = self.check_filter_validation(round_num, winning_numbers['numbers'])
                
                # 각 예측과 당첨번호 비교
                if winning_numbers:
                    for pred in all_predictions:
                        pred['matches'] = self.check_matches(
                            pred['numbers'], 
                            winning_numbers['numbers']
                        )
                        pred['bonus_match'] = winning_numbers['bonus'] in pred['numbers']
                        pred['rank'] = self.calculate_rank(
                            pred['matches'], 
                            pred['bonus_match']
                        )
                
                # 공식 당첨 통계 조회
                winning_statistics = self.get_winning_statistics(round_num) if winning_numbers else None

                return {
                    'round': round_num,
                    'all_predictions': all_predictions,
                    'winning_numbers': winning_numbers,
                    'winning_statistics': winning_statistics,
                    'total_predictions': len(all_predictions),
                    'date_count': len(dates),
                    'previous_winning': None if winning_numbers else self.get_winning_numbers(round_num - 1),
                    'previous_statistics': None if winning_numbers else self.get_winning_statistics(round_num - 1),
                    'filter_validation': filter_validation
                }
                
        except Exception as e:
            self.logger.error(f"주간 예측 조회 실패: {e}")
            # 에러 응답 반환 (데모 데이터 사용 금지 정책)
            return self._generate_week_predictions_error(round_num, f"예측 데이터 조회 실패: {str(e)}. main.py를 먼저 실행하세요.")
    


# HTML 템플릿 v2 - 개선된 UI
HTML_TEMPLATE_V2 = """
<!DOCTYPE html>
<html lang="ko" data-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="csrf-token" content="{{ csrf_token() }}">
    <title>로또 오라클 — 드문 모습 제외 번호 추천</title>
    <!-- [2026-08-06] 검색/공유 시 보이는 설명. 'AI가 당첨번호를 맞힌다'로 읽히지 않게 쓴다. -->
    <meta name="description" content="역대 1등에서 안 나온 모습의 조합을 걸러내고, 남은 조합에서 최대한 겹치지 않게 뽑은 추천 번호. 실제 구매자 대비 성적을 그대로 공개합니다. 당첨을 보장하지 않습니다.">
    <meta property="og:title" content="로또 오라클 — 드문 모습 제외 번호 추천">
    <meta property="og:description" content="역대 1등에서 드물었던 모습의 조합을 걸러내고 남은 조합에서 추천. 실제 구매자 대비 성적 공개. 당첨을 보장하지 않습니다.">
    <meta property="og:type" content="website">
    <!-- 파일 추가 없이 동작하도록 인라인 SVG 파비콘을 쓴다(외부 요청 0). -->
    <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%234f7cff'/%3E%3Ctext x='16' y='23' font-size='19' font-family='sans-serif' font-weight='700' fill='white' text-anchor='middle'%3EL%3C/text%3E%3C/svg%3E">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable.min.css">
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
    <script>
      // 테마를 페인트 전에 적용해 깜빡임(FOUC) 방지
      (function () {
        try {
          var saved = localStorage.getItem('lotto-theme');
          if (!saved) {
            saved = (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) ? 'light' : 'dark';
          }
          document.documentElement.setAttribute('data-theme', saved);
        } catch (e) { document.documentElement.setAttribute('data-theme', 'dark'); }
      })();
    </script>
    <style>
      /* ========== 디자인 토큰 ========== */
      :root {
        --font-sans: 'Pretendard Variable','Pretendard',-apple-system,'Apple SD Gothic Neo','Noto Sans KR',sans-serif;
        /* [2026-08-06] JetBrains Mono에는 한글 글리프가 없어, 한글이 섞이면 시스템 고정폭으로
           떨어지면서 '추 첨 예 정', '산 사 람 들'처럼 낱글자가 벌어져 보였다.
           폴백 끝에 Pretendard를 끼워 한글만 본문 서체로 떨어지게 한다. */
        --font-mono: 'JetBrains Mono','SFMono-Regular',Consolas,'Pretendard Variable',Pretendard,monospace;
        --accent-strong: #2F6BF6;  /* 흰 글자를 얹는 바탕(대비 4.5 이상) */
        --r-sm: 8px; --r-md: 12px; --r-lg: 16px; --r-pill: 999px;
        --gap: 16px;
        /* 로또 공 공식 색상대 */
        --b1: #F5C518; --b2: #4D9DE8; --b3: #F0556B; --b4: #9AA3AF; --b5: #7FC24A;
      }
      /* 라이트 테마 */
      :root[data-theme="light"] {
        --bg: #F4F6F9; --bg-grad1: #EAF0FB; --bg-grad2: #F4F6F9;
        --elev: #FFFFFF; --elev-2: #FBFCFE; --inset: #EEF1F5;
        --border: rgba(17,24,39,.08); --border-strong: rgba(17,24,39,.16);
        /* [접근성 2026-08-06] 라이트 모드 대비 보정(WCAG AA 4.5:1).
           기존 --good #06B6A8은 2.39:1로 크게 미달했고, 하필 성적 숫자에 쓰여 잘 안 읽혔다.
           --muted #7B8492도 3.56:1이라 본문 기준 미달 -> 둘 다 어둡게 조정. */
        --text: #14161B; --text-2: #3A4250; --muted: #5F6875;
        --accent: #2459D6; --accent-2: #6E9BFF; --accent-weak: rgba(36,89,214,.10);
        --good: #087067; --good-weak: rgba(8,112,103,.12);
        --warn: #8F5600; --warn-weak: rgba(232,145,11,.12);
        --bad: #C9253E; --bad-weak: rgba(236,59,83,.10);
        --shadow-1: 0 1px 3px rgba(20,30,55,.06), 0 1px 2px rgba(20,30,55,.04);
        --shadow-2: 0 8px 28px rgba(20,30,55,.10);
        --ball-bg-mix: #ffffff; --ball-text: #15171c; --ball-mode-solid: 1;
      }
      /* 다크 테마 */
      :root[data-theme="dark"] {
        --bg: #07080B; --bg-grad1: #0E1018; --bg-grad2: #07080B;
        --elev: #121319; --elev-2: #171922; --inset: #1C1F29;
        --border: rgba(255,255,255,.08); --border-strong: rgba(255,255,255,.16);
        --text: #ECEEF3; --text-2: #B4BCC9; --muted: #8C96A6;
        --accent: #4D8DFF; --accent-2: #7FB0FF; --accent-weak: rgba(77,141,255,.14);
        --good: #1BD4C2; --good-weak: rgba(27,212,194,.12);
        --warn: #FBBF24; --warn-weak: rgba(251,191,36,.12);
        --bad: #FB5870; --bad-weak: rgba(251,88,112,.12);
        --shadow-1: 0 1px 3px rgba(0,0,0,.4);
        --shadow-2: 0 12px 40px rgba(0,0,0,.5);
        --ball-bg-mix: #14161d; --ball-text: #14161d; --ball-mode-solid: 0;
      }

      *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
      html { scroll-behavior: smooth; }
      body {
        font-family: var(--font-sans);
        color: var(--text);
        background:
          radial-gradient(1200px 600px at 80% -10%, var(--bg-grad1), transparent 60%),
          var(--bg-grad2);
        background-attachment: fixed;
        min-height: 100vh; word-break: keep-all; overflow-wrap: anywhere;
        -webkit-font-smoothing: antialiased;
        transition: background-color .25s ease, color .25s ease;
      }
      a { color: var(--accent); text-decoration: none; }
      ::selection { background: var(--accent-weak); }

      /* 스크롤바 */
      ::-webkit-scrollbar { width: 9px; height: 9px; }
      ::-webkit-scrollbar-track { background: transparent; }
      ::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: var(--r-pill); }
      ::-webkit-scrollbar-thumb:hover { background: var(--muted); }

      /* ========== 상단 네비 ========== */
      .app-nav {
        position: sticky; top: 0; z-index: 50;
        display: flex; align-items: center; gap: 14px;
        height: 60px; padding: 0 22px;
        background: color-mix(in srgb, var(--elev) 78%, transparent);
        backdrop-filter: saturate(160%) blur(16px);
        -webkit-backdrop-filter: saturate(160%) blur(16px);
        border-bottom: 1px solid var(--border);
      }
      .brand { display: flex; align-items: center; gap: 11px; flex-shrink: 0; }
      .brand-mark {
        width: 34px; height: 34px; border-radius: 10px;
        display: grid; place-items: center;
        font: 800 16px/1 var(--font-mono); color: #fff;
        background: linear-gradient(135deg, var(--accent), var(--accent-2));
        box-shadow: 0 4px 14px var(--accent-weak);
      }
      .brand-name { font-size: 16px; font-weight: 800; letter-spacing: -.3px; }
      .brand-badge {
        font: 700 12px/1 var(--font-sans); color: var(--accent);
        background: var(--accent-weak); padding: 5px 9px; border-radius: var(--r-pill);
      }
      .nav-spacer { flex: 1; }
      .nav-controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }

      /* 데이터 상태 pill */
      .status-pill {
        display: inline-flex; align-items: center; gap: 7px;
        height: 30px; padding: 0 12px; border-radius: var(--r-pill);
        font-size: 12px; font-weight: 600; color: var(--text-2);
        background: var(--inset); border: 1px solid var(--border);
      }
      .status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); flex-shrink: 0; }
      .status-pill.is-ok   { color: var(--good); background: var(--good-weak); border-color: transparent; }
      .status-pill.is-ok   .status-dot { background: var(--good); box-shadow: 0 0 0 4px var(--good-weak); animation: pulse 2s infinite; }
      .status-pill.is-load { color: var(--accent); background: var(--accent-weak); border-color: transparent; }
      .status-pill.is-load .status-dot { background: var(--accent); animation: pulse 1s infinite; }
      .status-pill.is-err  { color: var(--bad); background: var(--bad-weak); border-color: transparent; }
      .status-pill.is-err  .status-dot { background: var(--bad); }
      @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .35; } }

      /* 폼 컨트롤 */
      select, .btn {
        height: 40px; font-family: inherit; font-size: 13px; font-weight: 600;
        border-radius: var(--r-sm); border: 1px solid var(--border);
        background: var(--elev); color: var(--text-2);
        cursor: pointer; outline: none; transition: all .15s ease;
      }
      select { padding: 0 32px 0 12px; appearance: none; -webkit-appearance: none;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6'%3E%3Cpath d='M0 0l5 6 5-6z' fill='%237B8492'/%3E%3C/svg%3E");
        background-repeat: no-repeat; background-position: right 11px center; }
      select:hover, .btn:hover { border-color: var(--border-strong); }
      select:focus { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-weak); }
      .btn { padding: 0 14px; }
      .btn:hover { background: var(--inset); }
      .btn:active { transform: translateY(1px); }
      .btn:disabled { opacity: .5; cursor: not-allowed; transform: none; }
      .btn-primary {
        color: #fff; border-color: transparent;
        background: var(--accent-strong);
        box-shadow: 0 4px 16px var(--accent-weak);
      }
      .btn-primary:hover { filter: brightness(1.06); background: var(--accent-strong); }
      .btn-icon { width: 40px; padding: 0; display: grid; place-items: center; }
      .btn-icon svg { width: 17px; height: 17px; }

      /* ========== 벤토 레이아웃 ========== */
      .bento {
        max-width: 1320px; margin: 0 auto; padding: 22px;
        display: grid; grid-template-columns: repeat(12, 1fr); gap: var(--gap);
        align-items: start;
      }
      .span-3 { grid-column: span 3; } .span-4 { grid-column: span 4; }
      .span-5 { grid-column: span 5; } .span-6 { grid-column: span 6; }
      .span-7 { grid-column: span 7; } .span-8 { grid-column: span 8; }
      .span-12 { grid-column: span 12; }

      .card {
        background: var(--elev); border: 1px solid var(--border);
        border-radius: var(--r-lg); padding: 20px;
        box-shadow: var(--shadow-1);
      }
      .card-h {
        display: flex; flex-wrap: wrap; align-items: center; gap: 4px 9px;
        font-size: 15px; font-weight: 700; color: var(--text); margin-bottom: 14px;
      }
      .card-h .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }
      .card-h .sub { margin-left: auto; font-weight: 500; color: var(--muted); font-size: 12px; }

      /* ========== 당첨번호 hero ========== */
      .hero {
        position: relative; overflow: hidden;
        background:
          radial-gradient(600px 300px at 110% -40%, var(--accent-weak), transparent 70%),
          var(--elev);
        border: 1px solid var(--border);
      }
      .hero-top { display: flex; align-items: baseline; gap: 10px; margin-bottom: 18px; }
      .hero-round { font: 800 22px/1 var(--font-sans); letter-spacing: -.4px; }
      .hero-round b { color: var(--accent); font-family: var(--font-mono); }
      /* '추첨 예정 · 토 20:45'처럼 한글이 섞여 mono를 쓰지 않는다 */
      .hero-date { margin-left: auto; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
      .hero-balls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
      .hero-plus { font: 700 22px/1 var(--font-mono); color: var(--muted); margin: 0 2px; }
      .hero-note { color: var(--text-2); font-size: 14px; line-height: 1.7; }
      .hero-dday { margin-left: 6px; padding: 4px 9px; border-radius: var(--r-pill); font: 700 13px/1 var(--font-sans);
        color: var(--accent); background: var(--accent-weak); vertical-align: 2px; }
      .hero-last { font-size: 13px; color: var(--muted); margin-bottom: 10px; }
      .hero-act { margin-top: 16px; }
      .hero-mini { display: flex; gap: 22px; margin-top: 18px; padding-top: 16px; border-top: 1px dashed var(--border); flex-wrap: wrap; }
      .hero-mini .mv { font: 700 20px/1 var(--font-sans); color: var(--text); }
      .hero-mini .ml { font-size: 12px; color: var(--muted); margin-top: 4px; }

      /* ========== 로또 공 ========== */
      .ball {
        --bc: var(--muted);
        position: relative; display: inline-grid; place-items: center;
        width: 44px; height: 44px; border-radius: 50%; flex-shrink: 0;
        font: 700 15px/1 var(--font-mono);
        transition: transform .18s cubic-bezier(.34,1.56,.64,1);
      }
      .ball.lb-1 { --bc: var(--b1); } .ball.lb-2 { --bc: var(--b2); }
      .ball.lb-3 { --bc: var(--b3); } .ball.lb-4 { --bc: var(--b4); }
      .ball.lb-5 { --bc: var(--b5); }
      .ball:hover { transform: translateY(-3px) scale(1.06); }
      /* 라이트: 공식색 솔리드 + 내부 하이라이트 */
      :root[data-theme="light"] .ball {
        background: radial-gradient(circle at 34% 30%, color-mix(in srgb, var(--bc) 60%, #fff), var(--bc));
        color: #1c1d22; box-shadow: 0 3px 10px color-mix(in srgb, var(--bc) 40%, transparent);
      }
      /* 다크: 어두운 바탕 + 색은 테두리/숫자/글로우에만 (퀀트 배지) */
      :root[data-theme="dark"] .ball {
        background: var(--ball-bg-mix); color: var(--bc);
        border: 1.5px solid color-mix(in srgb, var(--bc) 70%, transparent);
        box-shadow: inset 0 0 14px -6px var(--bc), 0 0 0 1px rgba(0,0,0,.3);
      }
      .ball.sm { width: 34px; height: 34px; font-size: 12px; }
      .ball.is-bonus::after {
        content: 'B'; position: absolute; top: -5px; right: -5px;
        width: 17px; height: 17px; border-radius: 50%;
        font: 700 9px/1 var(--font-mono); display: grid; place-items: center;
        background: var(--accent); color: #fff; border: 2px solid var(--elev);
      }
      .ball.is-hit { outline: 2px solid var(--good); outline-offset: 0; }

      /* ========== KPI 미니 ========== */
      .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
      .kpi:last-child:nth-child(odd) { grid-column: 1 / -1; }
      .kpi {
        background: var(--elev-2); border: 1px solid var(--border);
        border-radius: var(--r-md); padding: 15px 16px;
        transition: transform .15s, box-shadow .15s, border-color .15s;
      }
      .kpi:hover { transform: translateY(-2px); box-shadow: var(--shadow-1); border-color: var(--border-strong); }
      .kpi .v { font: 700 26px/1 var(--font-mono); letter-spacing: -1px; color: var(--text); }
      .kpi .v small { font-size: 13px; color: var(--muted); font-weight: 600; }
      .kpi .l { font-size: 12px; color: var(--muted); font-weight: 600; margin-top: 7px; }
      .kpi.accent .v { color: var(--accent); }
      .kpi.good .v { color: var(--good); }
      .kpi .trk { height: 3px; border-radius: var(--r-pill); background: var(--inset); margin-top: 9px; overflow: hidden; }
      .kpi .trk i { display: block; height: 100%; border-radius: var(--r-pill); background: var(--accent); transition: width 1s cubic-bezier(.22,1,.36,1); }
      .kpi.good .trk i { background: var(--good); }

      /* ========== 예측 카드 ========== */
      .pred-summary { font-size: 13px; color: var(--text-2); margin-bottom: 16px; display: flex; gap: 16px; flex-wrap: wrap; }
      .pred-summary b { color: var(--text); font-family: var(--font-mono); }
      .pred-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(300px, 100%), 1fr)); gap: 10px; }
      .pred-card {
        background: var(--elev-2); border: 1px solid var(--border);
        border-radius: var(--r-md); padding: 12px 14px;
        transition: box-shadow .18s ease, border-color .18s ease;
      }
      .pred-card:hover { border-color: var(--accent); }
      .pc-top { display: flex; align-items: center; gap: 8px; min-height: 22px; margin-bottom: 6px; }
      .pc-set { font: 700 13px/1 var(--font-mono); color: var(--text); }
      .pc-meta { font-size: 12px; color: var(--muted); white-space: nowrap; }
      .pc-top .pc-meta:last-child { margin-left: auto; }
      .pc-copy { margin-left: auto; padding: 0 10px; font-size: 12px; flex: none; }
      .pc-src { font: 700 12px/1 var(--font-sans); padding: 5px 9px; border-radius: var(--r-pill);
        background: var(--accent-weak); color: var(--accent); }
      .pc-src.s-ml { background: var(--good-weak); color: var(--good); }
      .pc-src.s-monte { background: var(--warn-weak); color: var(--warn); }
      .pc-balls { display: flex; align-items: center; gap: 5px; }
      .pc-balls .ball { width: auto; height: auto; flex: 0 1 38px; aspect-ratio: 1; font-size: 14px; }

      /* 번호로 찾기 */
      .pick-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 12px; }
      .pick-count { margin-left: auto; font-size: 13px; color: var(--text-2); }
      .pick-panel { margin-bottom: 14px; padding: 14px; border: 1px solid var(--border); border-radius: var(--r-md); background: var(--elev-2); }
      .pick-panel p { font-size: 13px; color: var(--text-2); margin-bottom: 10px; }
      .num-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(44px, 1fr)); gap: 6px; }
      .num-btn { height: 44px; padding: 0; font-family: var(--font-mono); }
      .num-btn[aria-pressed="true"] { background: var(--accent-strong); border-color: var(--accent-strong); color: #fff; }
      .pick-row { display: flex; flex-wrap: wrap; gap: 8px; }
      .pick-row .btn { min-width: 72px; }
      .why { margin-top: 14px; }
      .why label { display: block; margin-bottom: 8px; font-size: 14px; font-weight: 600; }
      .why input { flex: 1 1 220px; min-width: 0; min-height: 44px; padding: 0 12px; border: 1px solid var(--border); border-radius: var(--r-sm);
          background: var(--elev); color: var(--text); font: 16px var(--font-mono); }
      .why .pc-balls { margin-top: 14px; }
      .why ul { margin: 0 0 0 18px; font-size: 13px; line-height: 1.9; color: var(--text-2); }
      .why ul b { color: var(--text); }
      #bundleNote:not(:empty) { margin-top: 14px; }
      .data-table.prize-table td, .data-table.prize-table th { text-align: right; font-variant-numeric: tabular-nums; }
      .data-table.prize-table td:first-child, .data-table.prize-table th:first-child { text-align: left; }
      .prize-table tr.now td { color: var(--text); font-weight: 700; }
      .card-more { margin-top: 14px; text-align: center; }
      .type-note { font-size: 12px; color: var(--muted); line-height: 1.6; margin-top: 14px; }

      .score-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; margin-bottom: 12px; }

      /* 무엇을 걸러냈나 */
      .pat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr)); gap: 12px; align-items: start; }
      .pat-grid .disc-body { padding: 0 6px 6px; }
      .pat-grid td, .pat-grid th { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
      .pat-grid td:first-child, .pat-grid th:first-child { text-align: left; }
      .pat-grid tr.never td { color: var(--bad); }
      .pat-grid tr.now td { font-weight: 700; background: var(--inset); }
      .stage-wide { display: block; overflow-x: auto; margin: 10px 0 14px; }
      .pat-grid .data-table.compact th:not(:first-child) { text-align: right; }
      .stage-wide .data-table.compact th { text-align: right; }
      .stage-wide .data-table.compact th:first-child { text-align: left; }
      .stage-wide .data-table.compact td:first-child { white-space: normal; }
      @media (max-width: 720px) { .stage-wide .wide-only { display: none; } }
      .stage-pick { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 13px; font-weight: 600; }
      .stage-pick select { max-width: 100%; min-height: 44px; }

      /* 칩/배지 */
      .chip { font: 700 12px/1 var(--font-sans); padding: 5px 9px; border-radius: var(--r-pill); }
      .chip-ok { background: var(--good-weak); color: var(--good); }
      .chip-warn { background: var(--warn-weak); color: var(--warn); }
      .chip-bad { background: var(--bad-weak); color: var(--bad); }
      .chip-neutral { background: var(--inset); color: var(--muted); }
      .match-badge { font: 700 12px/1 var(--font-sans); padding: 5px 9px; border-radius: var(--r-pill); background: var(--inset); color: var(--text-2); }
      .match-badge.hi { background: var(--good-weak); color: var(--good); }
      .rank-badge { font: 700 12px/1 var(--font-sans); padding: 5px 9px; border-radius: var(--r-pill); color: #fff; }
      .rk-1 { background: #E0A100; } .rk-2 { background: #9AA3AF; } .rk-3 { background: #D08A4C; }
      .rk-1, .rk-2, .rk-3 { color: #14161D; }
      .rk-4 { background: var(--good); color: var(--bg); } .rk-5 { background: var(--accent-strong); }

      /* ========== 분포 차트 ========== */
      .bar-chart { display: flex; gap: 7px; align-items: flex-end; height: 150px; padding: 14px 8px 26px; }
      .bar-col { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; height: 100%; position: relative; }
      .bar { width: 100%; max-width: 38px; border-radius: 5px 5px 0 0; min-height: 4px;
        background: linear-gradient(180deg, var(--accent), color-mix(in srgb, var(--accent) 45%, transparent));
        position: relative; transition: height 1s cubic-bezier(.22,1,.36,1); }
      .bar.hi { background: linear-gradient(180deg, var(--good), color-mix(in srgb, var(--good) 45%, transparent)); }
      .bar-v { white-space: nowrap; position: absolute; top: -18px; left: 50%; transform: translateX(-50%); font: 700 12px/1 var(--font-mono); color: var(--text-2); }
      .bar-l { position: absolute; bottom: -22px; left: 50%; transform: translateX(-50%); font: 500 12px/1 var(--font-mono); color: var(--muted); white-space: nowrap; }

      /* 미니 통계 행 */
      .stat-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 11px; }
      .stat-cell { background: var(--elev-2); border: 1px solid var(--border); border-radius: var(--r-md); padding: 14px; text-align: center; }
      .stat-cell .v { font: 700 22px/1 var(--font-mono); letter-spacing: -.5px; color: var(--accent); }
      .stat-cell .l { font-size: 12px; color: var(--muted); margin-top: 6px; font-weight: 600; }

      /* details (진행적 공개) */
      #patternLines, #amountTests, #stageTests { margin-top: 12px; }
      details.disc { background: var(--elev); border: 1px solid var(--border); border-radius: var(--r-md); overflow: hidden; }
      details.disc > summary {
        list-style: none; cursor: pointer; padding: 15px 18px;
        font-size: 13px; font-weight: 700; color: var(--text-2);
        display: flex; align-items: center; gap: 9px;
      }
      details.disc > summary::-webkit-details-marker { display: none; }
      details.disc > summary::after { content: '+'; margin-left: auto; font: 700 16px/1 var(--font-mono); color: var(--muted); }
      details.disc[open] > summary::after { content: '–'; }
      details.disc[open] > summary { border-bottom: 1px solid var(--border); }
      .disc-body { padding: 16px 18px; }

      /* 데이터 테이블(로그) */
      .data-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
      /* [2026-08-06] 표 헤더는 한글이라 mono/대문자변환/넓은자간이 '회 차'처럼 글자를 흩뜨렸다. */
      .data-table th { text-align: left; padding: 9px 11px; font: 700 12px/1 var(--font-sans);
        color: var(--muted); border-bottom: 1px solid var(--border); position: sticky; top: 0; background: var(--elev); }
      .data-table td { padding: 9px 11px; border-bottom: 1px solid var(--border); color: var(--text-2); vertical-align: middle; }
      .data-table tr:last-child td { border-bottom: none; }
      .data-table tbody tr:hover td { background: var(--accent-weak); }
      .table-scroll { max-height: 420px; overflow: auto; border-radius: var(--r-sm); border: 1px solid var(--border); }

      /* 필터 경고 */
      .warn-card { background: var(--bad-weak); border: 1px solid color-mix(in srgb, var(--bad) 30%, transparent); border-radius: var(--r-md); padding: 15px 18px; }
      .warn-card .wt { display: flex; align-items: center; gap: 9px; font-weight: 700; color: var(--bad); font-size: 14px; }
      .warn-card .wl { margin-top: 8px; font-size: 12px; color: var(--bad); display: flex; flex-wrap: wrap; gap: 6px; }
      .policy-summary { display: flex; flex-wrap: wrap; gap: 8px 24px; font-size: 13px; line-height: 1.8; }
      .policy-note { margin: 12px 0; color: var(--text-2); font-size: 12px; line-height: 1.8; }

      /* 상태(로딩/빈/오류) */
      .state { padding: 38px 20px; text-align: center; color: var(--muted); }
      .state .spinner { width: 30px; height: 30px; margin: 0 auto 12px; border-radius: 50%;
        border: 3px solid var(--inset); border-top-color: var(--accent); animation: spin .85s linear infinite; }
      @keyframes spin { to { transform: rotate(360deg); } }
      .state-err { color: var(--bad); }

      /* 스켈레톤(예측 생성 중) */
      .skel-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(300px, 100%), 1fr)); gap: 10px; }
      .skel { background: var(--elev-2); border: 1px solid var(--border); border-radius: var(--r-md); padding: 16px; height: 92px; position: relative; overflow: hidden; }
      .skel::after { content: ''; position: absolute; inset: 0;
        background: linear-gradient(90deg, transparent, color-mix(in srgb, var(--accent) 8%, transparent), transparent);
        transform: translateX(-100%); animation: shimmer 1.3s infinite; }
      @keyframes shimmer { to { transform: translateX(100%); } }
      .gen-status { text-align: center; color: var(--accent); font: 600 13px/1.5 var(--font-mono); margin-bottom: 14px; }
      .gen-status .seq { color: var(--text-2); }

      /* 토스트 */
      .toast-host { position: fixed; right: 18px; bottom: 18px; z-index: 9999; display: flex; flex-direction: column; gap: 10px; }
      .toast {
        min-width: 240px; max-width: 380px; padding: 13px 16px; border-radius: var(--r-md);
        background: var(--elev); border: 1px solid var(--border); box-shadow: var(--shadow-2);
        color: var(--text); font-size: 13px; line-height: 1.5;
        display: flex; gap: 11px; align-items: flex-start;
        animation: toastIn .3s cubic-bezier(.22,1,.36,1) both;
      }
      .toast.out { animation: toastOut .25s ease forwards; }
      .toast .tbar { width: 4px; align-self: stretch; border-radius: var(--r-pill); background: var(--accent); flex-shrink: 0; }
      .toast.ok .tbar { background: var(--good); } .toast.err .tbar { background: var(--bad); } .toast.warn .tbar { background: var(--warn); }
      .toast .tx b { display: block; margin-bottom: 2px; font-size: 13px; }
      .toast .tx span { color: var(--text-2); font-size: 12px; white-space: pre-line; }
      @keyframes toastIn { from { opacity: 0; transform: translateX(40px); } to { opacity: 1; transform: translateX(0); } }
      @keyframes toastOut { to { opacity: 0; transform: translateX(40px); } }

      /* 인쇄와 PDF 저장: 보이는 색 그대로 */
      @media print {
        * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
        .app-nav { display: none; }
        .hero, .pred-card { break-inside: avoid; }
      }

      /* ========== 반응형 ========== */
      /* ========== 고지 푸터 (2026-08-06) ========== */
      .app-footer {
        max-width: 1440px; margin: 8px auto 0; padding: 28px 24px 40px;
        border-top: 1px solid var(--border);
        font-size: 12px; line-height: 1.85; color: var(--muted);
      }
      .app-footer p { margin: 0 0 8px; max-width: 78ch; }
      .app-footer b { color: var(--text-2); font-weight: 600; }
      .app-footer .ft-strong { font-size: 13px; font-weight: 700; color: var(--text-2); margin-bottom: 10px; }
      .app-footer .ft-em { font-family: var(--font-mono); color: var(--text-2); }
      .app-footer .ft-mini { font-size: 12px; opacity: .85; margin-top: 12px; }

      /* ========== 서비스 소개 (첫 화면) ========== */
      .site-intro {
        margin: 0 0 4px; font-size: 13.5px; line-height: 1.75; color: var(--text-2);
        max-width: 62ch;
      }
      .site-intro b { color: var(--text); font-weight: 600; }
      .site-intro .si-disc { display: block; margin-top: 6px; font-size: 12px; color: var(--muted); }
      .site-intro .si-watch { display: block; margin-top: 4px; font-size: 12px; color: var(--text-2); }
      .site-intro .si-watch:empty { display: none; }

      /* ========== 키보드 포커스 표시 (접근성) ==========
         마우스 클릭 때는 안 보이고 키보드 이동(Tab) 때만 보인다. */
      :where(button, select, a, summary, [tabindex]):focus-visible {
        outline: 2px solid var(--accent);
        outline-offset: 2px;
        border-radius: 6px;
      }

      @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
          animation-duration: .01ms !important; animation-iteration-count: 1 !important;
          transition-duration: .01ms !important; scroll-behavior: auto !important;
        }
      }

      @media (max-width: 1100px) {
        .span-7, .span-8 { grid-column: span 12; }
        .span-5 { grid-column: span 12; }
        .span-3, .span-4 { grid-column: span 6; }
      }
      @media (max-width: 400px) { .brand-badge { display: none; } }
      @media (max-width: 720px) {
        .bento { padding: 14px; gap: 13px; }
        .app-nav { height: auto; padding: 10px 14px; flex-wrap: wrap; }
        .span-3, .span-4, .span-6 { grid-column: span 12; }
        .ball { width: 40px; height: 40px; font-size: 14px; }
        /* 첫 줄: 이름과 작은 단추 둘. 둘째 줄: 회차 선택과 새 예측. */
        .nav-controls { display: contents; }
        .nav-controls .btn-icon { order: 1; }
        .status-pill { order: 2; width: 100%; }
        .status-pill.is-ok { display: none; }
        #roundSelect { order: 3; flex: 1; }
        #genBtn { order: 4; flex: 1; }
        select, .btn { height: 44px; } .btn-icon { width: 44px; }
        .pc-copy { height: 42px; min-width: 48px; }
        .card { padding: 16px 14px; }
        .card-h .sub { margin-left: 0; flex-basis: 100%; }
        .site-intro { font-size: 13px; }
        /* 휴대폰에서는 추천 번호를 지표보다 먼저 보여준다. */
        #kpiSection { order: 1; } #statsSection { order: 2; }
        .hero-balls { gap: 5px; flex-wrap: nowrap; } .hero-plus { margin: 0; font-size: 18px; }
        .hero-balls .ball { width: auto; height: auto; flex: 0 1 40px; aspect-ratio: 1; }

        /* [모바일 레이아웃 수정 2026-08-06]
           좁은 화면에서 8열 표를 그대로 그리면 '예측 번호' 칸이 눌려 공 6개가 세로로 쌓였다.
           표를 행 단위 카드로 바꾸고, 번호는 한 줄에 가로로 들어가도록 공을 줄인다.
           (6 x 26px + 간격 = 약 190px 이라 320px 화면에도 들어간다) */
        .data-table.rwd thead { display: none; }
        .data-table.rwd tbody tr {
          display: block; padding: 12px 2px; border-bottom: 1px solid var(--border);
        }
        .data-table.rwd tbody tr:last-child { border-bottom: none; }
        .data-table.rwd tbody td {
          display: flex; align-items: center; justify-content: space-between;
          gap: 10px; padding: 3px 0; border: none; max-width: none !important;
        }
        .data-table.rwd tbody td::before {
          content: attr(data-label);
          font: 700 12px/1 var(--font-mono); letter-spacing: .05em;
          color: var(--muted); text-transform: uppercase; flex-shrink: 0;
        }
        /* 번호 줄은 라벨 없이 전체 폭을 쓴다 */
        .data-table.rwd tbody td.c-nums { display: block; padding: 6px 0 8px; }
        .data-table.rwd tbody td.c-nums::before { display: none; }
        .data-table.rwd tbody td.c-nums > div {
          flex-wrap: nowrap !important; justify-content: flex-start; gap: 5px !important;
        }
        .data-table.rwd .ball.sm { width: 26px; height: 26px; font-size: 12px; }
        .data-table.rwd tbody td.c-src { font-size: 12px; color: var(--muted); }
        .data-table.rwd tbody td.c-src span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        /* 추첨 전이라 값이 없는 줄은 모바일에서 숨겨 카드 높이를 줄인다 */
        .data-table.rwd tbody td.pre-draw { display: none; }
        .table-scroll { max-height: 60vh; }
        /* 숫자만 있는 좁은 표(성적표/실구매자 비교)는 카드화하지 않고 폰트만 줄인다.
           단 칸이 눌려 글자가 세로로 깨지지 않도록 줄바꿈을 막는다. */
        .data-table.compact { font-size: 12px; }
        .data-table.compact th, .data-table.compact td { padding: 7px 5px; white-space: nowrap; }
      }
    </style>
</head>
<body>
    <!-- 토스트 -->
    <div class="toast-host" id="toastHost"></div>

    <!-- 저장 오버레이 -->
    <!-- 상단 네비 -->
    <nav class="app-nav">
        <div class="brand">
            <div class="brand-mark">L</div>
            <span class="brand-name">로또 오라클</span>
            <span class="brand-badge">드문 모습 제외</span>
        </div>
        <div class="nav-spacer"></div>
        <div class="nav-controls">
            <span class="status-pill" id="statusPill"><span class="status-dot"></span><span id="statusText">연결 확인 중</span></span>
            <select id="roundSelect" aria-label="회차 선택" onchange="loadWeekData()"><option value="">회차 선택...</option></select>
            <button class="btn btn-primary" id="genBtn" onclick="generateNewPredictions(this)">새 예측 생성</button>
            <button class="btn btn-icon" title="인쇄 또는 PDF로 저장" onclick="window.print()" aria-label="인쇄 또는 PDF로 저장">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/></svg>
            </button>
            <button class="btn btn-icon" id="themeBtn" title="테마 전환" onclick="toggleTheme()" aria-label="테마 전환"></button>
        </div>
    </nav>

    <!-- 벤토 본문 -->
    <main class="bento" id="dashboardContainer">

        <!-- [서비스 소개 2026-08-06] 처음 온 사람이 3초 안에 "여기가 뭐 하는 곳인지" 알 수 있어야 한다.
             회차 카드(winningSection) 안에 넣으면 JS가 innerHTML로 통째 교체할 때 지워지므로
             일부러 그 바깥(bento 최상단)에 둔다. h1이 없던 문제도 여기서 함께 해결한다. -->
        <header class="span-12">
            <h1 class="site-intro">
                역대 1등 번호를 모습 124가지로 나눠 세고, <b>모습마다 1등에서 안 나온 값이 있는 조합을 걸러낸 뒤</b>
                남은 조합에서 서로 최대한 겹치지 않게 뽑은 추천 번호입니다.
                <b>묶음 고르기</b>를 누르면 같은 장수로 하나라도 맞을 확률이 높아지게 서로 최대한 덜 겹치는 조합을, 그중에서도 사람들이 덜 사는 쪽으로 골라 줍니다.
                실제로 산 사람들과 비교한 성적도 아래에 그대로 공개합니다.
                <span class="si-disc">당첨을 보장하지 않습니다. 로또는 매 회차 독립 추첨입니다.</span>
                <span class="si-watch" id="watchNote" aria-live="polite"></span>
            </h1>
        </header>

        <!-- 필터 경고 (필요 시) -->
        <div class="span-12" id="filterWarningWrap" style="display:none;">
            <div class="warn-card" id="filterWarning">
                <div class="wt">
                    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
                    <span id="warningMessage"></span>
                </div>
                <div class="wl" id="failedFiltersList"></div>
            </div>
        </div>

        <!-- Row 1: 당첨번호 hero -->
        <section class="card hero span-7" id="winningSection">
            <div class="state"><div class="spinner"></div><p>당첨번호를 불러오는 중...</p></div>
        </section>

        <!-- Row 1: KPI 미니 -->
        <section class="card span-5" id="kpiSection">
            <div class="card-h"><span class="dot"></span>핵심 지표<span class="sub" id="kpiSub"></span></div>
            <div class="kpi-grid" id="kpiGrid">
                <div class="state" style="grid-column:1/-1;"><div class="spinner"></div><p>지표 로딩 중...</p></div>
            </div>
        </section>

        <!-- Row 2: 예측 카드 (주인공) -->
        <section class="card span-12" id="predictionsSection">
            <div class="card-h"><span class="dot"></span><span id="predictionsTitle">이번 회차 추천 번호</span><span class="sub" id="predictionsSummary"></span></div>
            <div id="predictionsContent">
                <div class="state"><div class="spinner"></div><p>예측을 불러오는 중...</p></div>
            </div>
        </section>

        <!-- Row 3: 통계 영역 -->
        <section class="span-12" id="statsSection" style="display:grid; grid-template-columns: repeat(12,1fr); gap: var(--gap);">
            <!-- [정직 성적표 2026-08-06] 실제 발행분 x 실제 당첨번호 대조 결과.
                 이 숫자들은 DB에 이미 있었는데 화면 어디에도 안 보여서(성적 요약은 미추첨 회차에서
                 렌더 안 됨, 누적치는 접힌 서랍 안) 사용자가 실적을 알 수 없었다. 항상 보이게 승격. -->
            <!-- [성적표 2026-08-06] 동행복권 공식 통계(총 판매 게임 수 + 등수별 당첨자 수)로
                 "실제로 산 사람들은 100장당 몇 개 맞았나"를 계산해 우리 예측과 같은 단위로 비교한다.
                 이론 확률(무작위 기대)보다 직관적이고, 실제 구매자 적중률은 이론값과 거의 일치해
                 기준선으로 타당하다. 배수가 여러 개 뜨면 헷갈리므로 카드를 하나로 통합했다. -->
            <div class="card span-12" id="scoreCard">
                <div class="card-h"><span class="dot"></span>성적표<span class="sub" id="scoreSub"></span></div>
                <div id="scoreBody"><div class="state"><div class="spinner"></div><p>성적을 불러오는 중...</p></div></div>
            </div>

                <div class="card span-6" id="distCard">
                    <div class="card-h"><span class="dot"></span>맞춘 개수 분포</div>
                    <div id="distChart"><div class="state"><div class="spinner"></div></div></div>
                </div>
                <!-- [지속학습 가시화 2026-07-04] 회차별 실측 추이 - "회차가 쌓일수록 좋아지는가" 확인용 -->
                <div class="card span-6" id="trendCard">
                    <div class="card-h"><span class="dot"></span>회차별 실측 추이<span class="sub" id="trendSub"></span></div>
                    <div id="trendChart"><div class="state"><div class="spinner"></div></div></div>
                </div>

            <section class="card span-12" id="historicalPolicySection">
                <div class="card-h"><span class="dot"></span>무엇을 걸러냈나<span class="sub" id="historicalPolicySub"></span></div>
                <div id="historicalPolicyBody"><div class="state">걸러낸 내역을 불러오는 중...</div></div>
            </section>

            <div class="span-12" id="discWrap" style="display:flex; flex-direction:column; gap: var(--gap);">
                <details class="disc" id="logDetails" ontoggle="renderLogWhenOpen()">
                    <summary>전체 예측 로그 (회차별 상세)</summary>
                    <div class="disc-body" id="logBody"></div>
                </details>
                <details class="disc" id="officialDetails" style="display:none;">
                    <summary>공식 당첨통계 vs 내 예측 비교</summary>
                    <div class="disc-body" id="officialBody"></div>
                </details>
                <details class="disc" id="optHistDetails">
                    <summary>최적화 이력 / 시스템 분석</summary>
                    <div class="disc-body">
                        <div id="basicStatsGrid" style="margin-bottom:16px;"></div>
                        <div id="backtestCard" style="margin-bottom:16px;">
                            <div class="card-h"><span class="dot"></span>백테스트 성능</div>
                            <div id="backtestGrid"></div>
                        </div>
                        <div id="optimizerCard" style="margin-bottom:16px;">
                            <div class="card-h"><span class="dot"></span>자동 튜닝 현황 (Optuna)</div>
                            <div id="optimizerStatusGrid"></div>
                        </div>
                        <div id="optimizerHistoryTable"></div>
                    </div>
                </details>
            </div>
        </section>

    </main>

    <!-- [고지 푸터 2026-08-06] 공개 배포 감사 결과 반영.
         페이지에 footer 태그 자체가 없어 운영주체/책임한계/연령/상담처가 전부 빠져 있었다.
         복권법상 경고문구 의무 주체는 복권사업자이므로 이 사이트에 법적 의무는 없지만,
         로또 구매와 맞닿은 정보를 공개하는 이상 오인과 책임 소재를 분명히 해 둔다.
         전화번호는 동행복권 공식 사이트 표기(080-800-0501)를 그대로 따른다. -->
    <footer class="app-footer">
        <p class="ft-strong">이 사이트는 당첨을 보장하지 않습니다.</p>
        <p>로또 1등 확률은 1장당 1/8,145,060이며, 여기서 추천하는 번호도 똑같습니다.
           성적은 지나간 회차의 실제 기록이고, 몰림과 묶음 확률, 1등 당첨금 표는 추정하거나 계산한 값입니다.
           어느 것도 앞으로의 당첨을 예측하지 않습니다.
           구매 여부와 그 결과에 대한 책임은 이용자 본인에게 있습니다.</p>
        <p>개인이 만든 <b>비공식·비영리 분석 도구</b>로, 기획예산처 복권위원회 및 동행복권과 아무런 관련이 없습니다.
           당첨번호와 판매 통계는 동행복권 공개 자료를 인용했으며,
           공식 확인은 <span class="ft-em">dhlottery.co.kr</span>에서 하시기 바랍니다.</p>
        <p><b>19세 미만은 복권을 구매할 수 없습니다.</b>
           도박문제 전문상담 <b style="white-space:nowrap;">080-800-0501</b></p>
        <p class="ft-mini">회원가입·로그인이 없고 개인정보를 수집하지 않습니다.
           브라우저 저장소는 화면 테마(다크/라이트) 기억에만 사용합니다.</p>
    </footer>

    <script>
        let currentRound = null, weekRequest = 0;
        let allRounds = [];
        let genStatusTimer = null;

        // ===== 공통 헬퍼 =====
        function escapeHtml(value) {
            if (value === null || value === undefined) return '';
            return String(value)
                .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
        }

        // 모든 fetch를 통일: 타임아웃 + ok검사 + 파싱가드 -> {ok, data, error}
        async function fetchJson(url, opts) {
            opts = opts || {};
            const ctrl = new AbortController();
            const t = setTimeout(() => ctrl.abort(), opts.timeout || 20000);
            try {
                const res = await fetch(url, Object.assign({ signal: ctrl.signal }, opts));
                let data = null;
                try { data = await res.json(); } catch (e) { data = null; }
                if (!res.ok || data === null) {  // 서버가 다시 켜지는 동안에는 200으로 안내 페이지가 오기도 한다.
                    const msg = (data && (data.error || data.message)) ||
                        (res.ok ? '서버가 준비 중입니다. 잠시 뒤 다시 눌러 주세요.' : 'HTTP ' + res.status);
                    return { ok: false, status: res.status, data: data, error: msg };
                }
                if (data && data.error) return { ok: false, status: res.status, data: data, error: (data.error_message || data.error) };
                return { ok: true, status: res.status, data: data, error: null };
            } catch (e) {
                return { ok: false, status: 0, data: null, error: (e.name === 'AbortError' ? '요청 시간 초과' : '서버에 연결할 수 없습니다') };
            } finally { clearTimeout(t); }
        }

        function setState(id, kind, msg) {
            const el = document.getElementById(id);
            if (!el) return;
            if (kind === 'loading') el.innerHTML = '<div class="state"><div class="spinner"></div><p>' + escapeHtml(msg || '불러오는 중...') + '</p></div>';
            else if (kind === 'empty') el.innerHTML = '<div class="state">' + escapeHtml(msg || '표시할 데이터가 없습니다.') + '</div>';
            else if (kind === 'error') el.innerHTML = '<div class="state state-err">' + escapeHtml(msg || '데이터를 불러올 수 없습니다.') + '</div>';
        }

        function setStatus(kind, text) {
            const pill = document.getElementById('statusPill');
            const txt = document.getElementById('statusText');
            pill.className = 'status-pill ' + (kind === 'ok' ? 'is-ok' : kind === 'error' ? 'is-err' : 'is-load');
            txt.textContent = text;
        }

        // 토스트
        function toast(title, message, type) {
            const host = document.getElementById('toastHost');
            const el = document.createElement('div');
            el.className = 'toast ' + (type || 'info');
            el.innerHTML = '<div class="tbar"></div><div class="tx"><b>' + escapeHtml(title) + '</b>' +
                (message ? '<span>' + escapeHtml(message) + '</span>' : '') + '</div>';
            host.appendChild(el);
            setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 250); }, type === 'err' ? 6000 : 4000);
        }

        // 테마 전환
        const SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4.5"/><path d="M12 1v3M12 20v3M4.2 4.2l2.1 2.1M17.7 17.7l2.1 2.1M1 12h3M20 12h3M4.2 19.8l2.1-2.1M17.7 6.3l2.1-2.1"/></svg>';
        const MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
        function applyThemeIcon() {
            const cur = document.documentElement.getAttribute('data-theme');
            const btn = document.getElementById('themeBtn');
            if (btn) btn.innerHTML = (cur === 'dark') ? SUN : MOON;
        }
        function toggleTheme() {
            const cur = document.documentElement.getAttribute('data-theme');
            const next = (cur === 'dark') ? 'light' : 'dark';
            document.documentElement.setAttribute('data-theme', next);
            try { localStorage.setItem('lotto-theme', next); } catch (e) {}
            applyThemeIcon();
        }

        // 공 색상대(1-10,11-20,...) 클래스
        function ballZone(n) { return n <= 10 ? 1 : n <= 20 ? 2 : n <= 30 ? 3 : n <= 40 ? 4 : 5; }
        // [2026-08-06] 내부 코드명을 사람이 읽을 수 있는 말로 바꾼다.
        // 'ExtremePool-Diversity(K=1500K, cover=30/45)' 같은 문자열은 DB에 저장된 기록용 값이라
        // 그대로 두고, 화면에 보일 때만 변환한다(과거 데이터와의 정합성 유지).
        function prettySource(src) {
            if (!src) return '-';
            if (/HistoricalFilter/i.test(src)) return '역사 패턴별 필터를 통과한 후보에서 선택';
            const m = String(src).match(/K=(\\d+)K/);
            const pool = m ? (parseInt(m[1], 10) / 10).toFixed(0) + '만' : '';
            if (/ExtremePool/i.test(src)) {
                return (/rare/.test(src) ? '드문 모습 제외 ' : '극단 제외 ') + (pool ? pool + ' 조합' : '풀') + '에서 분산 선택';
            }
            if (/monte/i.test(src)) return '시뮬레이션(몬테카를로)';
            if (/lstm/i.test(src)) return 'AI 시계열(LSTM)';
            if (/ensemble/i.test(src)) return 'AI 앙상블';
            if (/^ML/i.test(src)) return 'AI 보조신호';
            return src;
        }

        function ballHtml(n, opts) {
            opts = opts || {};
            let cls = 'ball lb-' + ballZone(n);
            if (opts.sm) cls += ' sm';
            if (opts.hit) cls += ' is-hit';
            if (opts.bonus) cls += ' is-bonus';
            return '<span class="' + cls + '">' + n + '</span>';
        }

        // ===== 서버 필터 기준 로드 (배지 검증용) =====
        window.FILTER_CRITERIA = { sum_min: 45, sum_max: 235, max_consecutive: 5 };
        fetchJson('/api/filter-criteria').then(r => { if (r.ok && r.data) window.FILTER_CRITERIA = r.data; });

        // 필터 검증 -> 칩 HTML
        function filterChip(numbers, source) {
            if (!numbers || numbers.length !== 6 || new Set(numbers).size !== 6)
                return '<span class="chip chip-bad">무효</span>';
            if (!numbers.every(n => n >= 1 && n <= 45))
                return '<span class="chip chip-bad">범위초과</span>';
            if (source && source.startsWith('HistoricalFilter'))
                return '<span class="chip chip-ok" title="생성 시점의 역사 패턴별 필터를 통과한 조합">역사필터</span>';
            const failed = [];
            const oddCount = numbers.filter(n => n % 2 === 1).length;
            if (oddCount === 0 || oddCount === 6) failed.push('홀짝');
            const sum = numbers.reduce((a, b) => a + b, 0);
            const fc = window.FILTER_CRITERIA || {};
            if (sum < (fc.sum_min || 45) || sum > (fc.sum_max || 235)) failed.push('합계');
            const sorted = [...numbers].sort((a, b) => a - b);
            let run = 0, maxRun = 0;
            for (let i = 0; i < sorted.length - 1; i++) {
                if (sorted[i + 1] - sorted[i] === 1) { run++; maxRun = Math.max(maxRun, run + 1); }
                else run = 0;
            }
            if (maxRun > (fc.max_consecutive || 5)) failed.push('연속');
            if (failed.length === 0) return '<span class="chip chip-ok">통과</span>';
            if (source && source.startsWith('ML/')) {
                const critical = failed.filter(f => f === '홀짝' || f === '합계');
                return critical.length === 0
                    ? '<span class="chip chip-warn">완화</span>'
                    : '<span class="chip chip-bad">중요</span>';
            }
            return '<span class="chip chip-bad">미통과</span>';
        }

        // ===== 초기화 =====
        // 글꼴 서버가 느려도 기다리지 않게 load 가 아니라 DOMContentLoaded 에서 시작한다.
        document.addEventListener('DOMContentLoaded', async function () {
            applyThemeIcon();
            loadHistoricalFilterStatus();
            showStatistics();  // 회차와 무관한 기록이라 회차 자료를 기다리지 않는다.
            setStatus('load', '데이터 로딩 중');
            if (await loadRounds()) await loadLatestRound();
            else showLoadFailure('데이터를 불러오지 못했습니다. 잠시 후 새로고침해 주세요.');

            setInterval(() => {
                const s = document.getElementById('statsSection');
                if (s && s.style.display !== 'none') loadOptimizerStatus();
            }, 30000);
            setInterval(loadHistoricalFilterStatus, 60000);
            refreshWatch();
            setInterval(() => { if (document.visibilityState === 'visible') refreshWatch(); }, 60000);
        });

        // [2026-09-27] 추첨 감시 상태. 서버가 새 당첨번호를 반영하면 열려 있는 화면도 바로 최신 회차로 바꾼다.
        let watchLastRound = null;
        function fmtWatchTime(iso, withDay) {
            if (!iso) return '';
            const d = new Date(iso);
            if (isNaN(d.getTime())) return '';
            const days = ['일', '월', '화', '수', '목', '금', '토'];
            const hm = String(d.getHours()).padStart(2, '0') + ':' + String(d.getMinutes()).padStart(2, '0');
            return withDay ? (d.getMonth() + 1) + '/' + d.getDate() + '(' + days[d.getDay()] + ') ' + hm : hm;
        }
        function watchText(s) {
            if (!s || !s.target_round) return '';
            const t = s.target_round + '회';
            const when = fmtWatchTime(s.draw_at, true);
            if (!s.enabled) return '다음 추첨: ' + t + ' ' + when;
            if (s.phase === 'polling') {
                return t + ' 당첨번호 확인 중 · 게시되는 즉시 반영합니다 (마지막 확인 ' + fmtWatchTime(s.last_check, false) + ')';
            }
            if (s.phase === 'processing') return t + ' 당첨번호 반영 중...';
            if (s.phase === 'error') return '다음 추첨: ' + t + ' ' + when + ' · 자동 확인에 문제가 있어 예약 작업이 대신 반영합니다';
            return '다음 추첨: ' + t + ' ' + when + ' · 추첨 직후 자동으로 결과를 반영합니다';
        }
        async function refreshWatch() {
            const r = await fetchJson('/api/draw-watch-status', { timeout: 8000 });
            if (!r.ok || !r.data) return;
            const s = r.data;
            const note = document.getElementById('watchNote');
            if (note) note.textContent = watchText(s);
            if (watchLastRound !== null && s.last_round && s.last_round > watchLastRound) {
                if (!await loadRounds()) return;  // 보던 화면은 그대로 두고 1분 뒤 다시 시도한다.
                toast(s.last_round + '회 당첨번호가 반영됐습니다', '이번 주 결과를 불러옵니다.', 'ok');
                showStatistics();
                await loadLatestRound();
            }
            if (s.last_round) watchLastRound = s.last_round;
        }

        // 회차 목록
        // [2026-08-06] 첫 로딩이 한 번 실패하면 그 뒤 모든 카드가 '불러오는 중'으로 영구 정지했다.
        // (loadRounds 실패 -> allRounds 비어 있음 -> loadWeekData 미호출 -> 스피너가 영원히 돔)
        // 접속이 몰리거나 서버가 잠에서 깨는 중이면 흔히 생긴다. 실패를 눈에 보이게 알린다.
        function showLoadFailure(msg) {
            const ids = ['predictionsContent', 'scoreBody', 'trendChart', 'distChart',
                         'backtestGrid', 'optimizerStatusGrid', 'kpiGrid', 'winningSection'];
            ids.forEach(id => setState(id, 'error', msg));
            const host = document.getElementById('predictionsContent');
            if (host) {
                host.innerHTML += '<div style="text-align:center; margin-top:12px;">' +
                    '<button class="btn" onclick="location.reload()">다시 시도</button></div>';
            }
        }

        async function loadRounds() {
            const r = await fetchJson('/api/rounds');
            if (!r.ok || !Array.isArray(r.data)) {
                setStatus('error', '서버 연결 실패');
                toast('회차 목록 로드 실패', r.error || '서버 연결을 확인해주세요.', 'err');
                return false;
            }
            setRounds(r.data);
            return true;
        }

        function setRounds(rounds) {
            const select = document.getElementById('roundSelect');
            allRounds = rounds;
            select.innerHTML = '<option value="">회차 선택...</option>';
            allRounds.forEach(round => {
                const o = document.createElement('option');
                o.value = round; o.textContent = round + '회차';
                select.appendChild(o);
            });
        }

        async function loadLatestRound() {
            if (allRounds && allRounds.length > 0) {
                document.getElementById('roundSelect').value = allRounds[0];
                await loadWeekData();
            } else {
                setStatus('error', '회차 데이터 없음');
                showLoadFailure('표시할 회차가 없습니다. 잠시 후 새로고침해 주세요.');
            }
        }

        async function openRound(round) {
            document.getElementById('roundSelect').value = round;
            await loadWeekData();
            window.scrollTo({ top: 0, behavior: 'smooth' });
        }

        // 그 회차의 표를 비운다. 불러오지 못했거나 예측이 없을 때 앞 회차 표가 남으면 이 회차 것처럼 읽힌다.
        function clearRoundTables() {
            logPending = null;
            document.getElementById('logBody').innerHTML = '';
            document.getElementById('officialDetails').style.display = 'none';
            document.getElementById('predictionsSummary').textContent = '';
        }

        // 회차(주간) 데이터 로드
        async function loadWeekData() {
            const roundNum = document.getElementById('roundSelect').value;
            if (!roundNum) { toast('회차를 선택해주세요', '', 'warn'); return; }
            currentRound = roundNum;
            const asked = ++weekRequest;
            setStatus('load', roundNum + '회차 로딩 중');
            setState('predictionsContent', 'loading', '예측을 불러오는 중...');

            const r = await fetchJson('/api/week-predictions/' + roundNum);
            if (asked !== weekRequest) return;  // 그사이 다른 회차를 골랐으면 늦게 온 응답은 버린다.
            if (!r.ok) {
                setStatus('error', '로드 실패');
                clearRoundTables();
                displayFilterWarning(null);
                document.getElementById('kpiSub').textContent = '';
                setState('kpiGrid', 'error', '지표를 불러올 수 없습니다.');
                setState('winningSection', 'error', '당첨번호를 불러올 수 없습니다.');
                setState('predictionsContent', 'error', r.error || '예측 데이터를 불러올 수 없습니다.');
                toast('데이터 로드 실패', r.error || '서버 연결을 확인해주세요.', 'err');
                return;
            }
            const data = r.data || {};
            setStatus('ok', roundNum + '회차 · 정상');
            displayWinningNumbers(data.winning_numbers, roundNum, data.previous_winning);
            displayFilterWarning(data.filter_validation);
            displayWeekPredictions(data);
            displayKpis(data);
            return true;
        }

        // 필터 경고
        function displayFilterWarning(validation) {
            const wrap = document.getElementById('filterWarningWrap');
            const msg = document.getElementById('warningMessage');
            const list = document.getElementById('failedFiltersList');
            if (validation && !validation.passed) {
                wrap.style.display = '';
                msg.textContent = '구 16필터 참고 · ' + (validation.warning_message || '당첨번호의 옛 기준 비교 결과');
                list.innerHTML = '';
                if (validation.failed_filters && validation.failed_filters.length) {
                    validation.failed_filters.forEach(f => {
                        list.innerHTML += '<span class="chip chip-bad">' + escapeHtml(f) + '</span>';
                    });
                }
            } else {
                wrap.style.display = 'none';
            }
        }

        // 당첨번호 hero
        function winningBalls(winning) {
            return '<div class="hero-balls">' + (winning.numbers || []).map(n => ballHtml(n)).join('') +
                '<span class="hero-plus">+</span>' + ballHtml(winning.bonus, { bonus: true }) + '</div>';
        }
        // 다음 추첨일 = 지난 추첨일 + 7일. 남은 날은 보는 사람의 오늘 날짜로 센다.
        function nextDraw(lastDate) {
            const m = /^(\\d{4})-(\\d{2})-(\\d{2})/.exec(lastDate || '');
            if (!m) return null;
            const d = new Date(+m[1], +m[2] - 1, +m[3] + 7), now = new Date();
            const left = Math.round((d - new Date(now.getFullYear(), now.getMonth(), now.getDate())) / 864e5);
            return {
                text: (d.getMonth() + 1) + '월 ' + d.getDate() + '일(토) 20:35 추첨',
                left: left > 0 ? left + '일 남음' : left === 0 ? '오늘 추첨' : ''
            };
        }
        function displayWinningNumbers(winning, roundNum, previous) {
            const sec = document.getElementById('winningSection');
            if (!winning) {
                const next = previous ? nextDraw(previous.date) : null;
                sec.innerHTML =
                    '<div class="hero-top"><div class="hero-round">제 <b>' + escapeHtml(roundNum) + '</b>회' +
                    (next && next.left ? '<span class="hero-dday">' + next.left + '</span>' : '') + '</div>' +
                    '<div class="hero-date">' + (next ? next.text : '추첨 예정') + '</div></div>' +
                    (previous
                        ? '<div class="hero-last">지난 ' + escapeHtml(previous.round) + '회 당첨번호</div>' + winningBalls(previous) +
                          '<div class="hero-act"><button class="btn" onclick="openRound(' + Number(previous.round) + ')">지난 회차 성적 보기</button></div>'
                        : '<div class="hero-note">아직 추첨되지 않은 회차입니다.</div>');
                return;
            }
            sec.innerHTML =
                '<div class="hero-top"><div class="hero-round">제 <b>' + escapeHtml(winning.round) + '</b>회 당첨번호</div>' +
                '<div class="hero-date">' + escapeHtml(winning.date || '') + '</div></div>' + winningBalls(winning) +
                '<div class="hero-mini" id="heroMini"></div>' +
                (allRounds && allRounds.length && Number(roundNum) !== Number(allRounds[0])
                    ? '<div class="hero-act"><button class="btn" onclick="loadLatestRound()">이번 회차 추천 번호 보기</button></div>' : '');
        }

        // 예측 카드 + 로그 테이블 + 통계용 데이터 보관
        function displayWeekPredictions(data) {
            const content = document.getElementById('predictionsContent');
            const summary = document.getElementById('predictionsSummary');
            const preds = data.all_predictions || [];

            if (!preds.length) {
                clearRoundTables();
                setState('predictionsContent', 'empty', '이 회차의 예측 데이터가 없습니다. "새 예측 생성"을 눌러보세요.');
                return;
            }

            const win = data.winning_numbers;
            // [재설계 2026-07-04] 섹션 제목을 회차 상태에 맞춰 동적으로: 추첨 후엔 '예측 성적'(성적이
            //   주인공), 추첨 전엔 'AI 예측'(예측이 주인공). 아래 카드 정렬/성적요약과 맥락 일치.
            const _title = document.getElementById('predictionsTitle');
            if (_title) _title.textContent = win ? '이번 회차 예측 성적' : '이번 회차 추천 번호';
            const sorted = win ? '잘 맞은 순' : '서로 덜 겹치는 순';
            summary.textContent = sorted;

            // 추첨이 끝난 회차는 그 회차 전체에서 잘 맞은 순, 추첨 전에는 앞에서 몇 장을 집어도 서로 덜 겹치는 순이다.
            const order = win
                ? preds.filter(p => p.performance_eligible !== false).sort((a, b) => (b.matches || 0) - (a.matches || 0))
                : spreadCards(preds);
            cardView = { order: order, picked: new Set(), shown: CARD_PAGE, win: win, bundle: null, sorted: sorted };
            bundleAsked++;
            let numbers = '';
            for (let n = 1; n <= 45; n++) {
                numbers += '<button class="btn num-btn" aria-pressed="false" onclick="toggleNumber(this, ' + n + ')">' + n + '</button>';
            }
            // 모두가 같은 첫 12장만 보고 고르지 않도록 묶음 고르기, 번호로 찾기, 섞어 보기를 함께 둔다.
            content.innerHTML =
                '<div class="pick-bar">' + (win ? '' :
                '<button class="btn" id="bundleToggle" aria-expanded="false" aria-controls="bundlePanel" onclick="togglePanel(this)">묶음 고르기</button>') +
                '<button class="btn" aria-expanded="false" aria-controls="pickPanel" onclick="togglePanel(this)">번호로 찾기</button>' +
                '<button class="btn" onclick="shuffleCards()">섞어 보기</button>' +
                '<span class="pick-count" id="pickCount" aria-live="polite">' + order.length.toLocaleString() + '장</span></div>' +
                '<div class="pick-panel" id="bundlePanel" hidden><p>살 장수를 누르면 하나라도 5등 이상일 확률이 높아지게 서로 최대한 덜 겹치는 조합을 골라 줍니다. 겹침이 같으면 사람들이 덜 사는 쪽을 씁니다. 누를 때마다 새로 고르고, 번호로 찾기에서 누른 번호는 모두 넣습니다.</p>' +
                '<div class="pick-row">' + [5, 10, 20].map(n => '<button class="btn" onclick="pickBundle(' + n + ')">' + n + '장</button>').join('') + '</div>' +
                '<div id="bundleNote" aria-live="polite"></div></div>' +
                '<div class="pick-panel" id="pickPanel" hidden><p>번호를 누르면 그 번호가 모두 든 조합만 남습니다.</p>' +
                '<div class="num-grid">' + numbers + '</div></div>' +
                '<div class="pred-grid" id="cardGrid">' + cardsHtml(order.slice(0, CARD_PAGE)) + '</div>' +
                '<div class="card-more" id="cardMore">' + moreHtml(order.length) + '</div>' +
                '<p class="type-note">' + (order.some(p => p.crowding)
                    ? '<b>몰림</b>은 그 번호가 1등일 때 함께 당첨되는 게임이 평균의 몇 %일지 지난 당첨 기록으로 추정한 값입니다. 낮을수록 당첨금을 덜 나눠 갖습니다. ' : '') +
                '<b>전형성</b>은 드문 모습에서 얼마나 먼지를 후보끼리 견줘 0~100으로 나타낸 값이며 미제공은 계산하지 않았다는 뜻입니다. ' +
                '<b>당첨 확률을 나타내는 값이 아닙니다.</b></p>' + prizeHtml(data.previous_statistics);

            // 전체 로그 표는 수백 줄이라 펼칠 때 그린다.
            logPending = [preds, win];
            renderLogWhenOpen();

            // 공식 통계 비교 + hero mini + 성과 보관
            renderInsights(data, win ? preds.filter(p => p.performance_eligible !== false) : preds);
        }

        const CARD_PAGE = 12;
        let cardView = { order: [], picked: new Set(), shown: CARD_PAGE, win: null, bundle: null, sorted: '' };
        let bundleAsked = 0;
        const BUNDLE_MOST = 50;
        let logPending = null;
        function renderLogWhenOpen() {
            const details = document.getElementById('logDetails');
            if (!logPending || !details || !details.open) return;
            renderLogTable(logPending[0], logPending[1]);
            logPending = null;
        }

        // 저장값은 0.5 + 0.45 x 백분위라 화면에는 백분위(0~100)로 되돌려 보여준다.
        function typicality(raw) {
            return typeof raw === 'number' && Number.isFinite(raw)
                ? Math.max(0, Math.min(100, Math.round((raw - 0.5) / 0.45 * 100))) : '미제공';
        }

        function cardsHtml(preds) {
            const win = cardView.win;
            return preds.map((pred, i) => {
                const numbers = pred.numbers || [];
                const src = pred.source || '';
                const balls = numbers.map(n => ballHtml(n, {
                    hit: win && win.numbers && win.numbers.includes(n), bonus: win && n === win.bonus
                })).join('');
                let head;
                if (win) {
                    const m = pred.matches || 0;
                    head = '<span class="match-badge ' + (m >= 3 ? 'hi' : '') + '">' + m + '개 일치</span>' +
                        (pred.rank ? '<span class="rank-badge rk-' + pred.rank + '">' + pred.rank + '등</span>' : '');
                } else {
                    head = '<span class="pc-set">' + (i + 1) + '</span>' +
                        '<span class="pc-meta">' + escapeHtml(String(pred.datetime || '').slice(5, 16).replace('-', '/')) + '</span>';
                }
                // 늘 같은 방식과 '통과' 표시는 모든 카드에 반복돼 뺐다. 다른 방식이거나 문제가 있을 때만 붙인다.
                if (!src.startsWith('ExtremePool')) {
                    const kind = src.startsWith('ML') ? 's-ml' : /monte/i.test(src) ? 's-monte' : '';
                    const label = src.startsWith('HistoricalFilter') ? '역사 패턴 필터' : src.startsWith('ML') ? 'ML 예측' :
                        /monte/i.test(src) ? '몬테카를로' : src.split('/')[0] || 'AI';
                    head += '<span class="pc-src ' + kind + '" title="' + escapeHtml(src) + '">' + escapeHtml(label) + '</span>';
                }
                const chip = filterChip(numbers, src);
                if (!chip.includes('chip-ok')) head += chip;
                return '<div class="pred-card"><div class="pc-top">' + head +
                    '<span class="pc-meta" title="몰림은 1등일 때 함께 당첨되는 게임의 추정치, 전형성은 드문 모습에서 먼 정도이며 둘 다 당첨 확률이 아닙니다.">' +
                    (pred.crowding ? '몰림 ' + Math.round(pred.crowding * 100) + '% · ' : '') + '전형성 ' + typicality(pred.confidence) + '</span></div>' +
                    '<div class="pc-balls">' + balls + '<button class="btn pc-copy" data-numbers="' + escapeHtml(numbers.join(', ')) + '" onclick="copyNumbers(this)" aria-label="' +
                    escapeHtml(numbers.join(', ')) + ' 복사">복사</button></div></div>';
            }).join('');
        }
        function moreHtml(total) {
            const left = total - cardView.shown;
            return left > 0 ? '<button class="btn" onclick="showMoreCards()">더 보기 (남은 ' + left.toLocaleString() + '장)</button>' : '';
        }
        // 두 장이 번호 0~6개를 공유할 때 둘 다 3개 이상 맞는 추첨의 수. diversity_selector.py 의 SHARED_PRIZE_DRAWS 와 같다.
        const SHARED_PRIZE_DRAWS = [400, 3700, 13900, 31470, 60486, 109770, 194130];
        // 첫 장 뒤에, 이미 놓은 표들과 함께 맞는 추첨이 가장 적은 표를 하나씩 놓는다. 같으면 앞의 것이다.
        // 앞 20장에 하나라도 5등 이상이 있을 확률이 아무렇게나 섞을 때 38.5%, 이렇게 세우면 42.4%다.
        function spreadCards(cards) {
            const has = cards.map(p => { const own = new Uint8Array(46); (p.numbers || []).forEach(n => { own[n] = 1; }); return own; });
            const cost = new Float64Array(cards.length), placed = new Uint8Array(cards.length), out = [];
            for (let at = cards.length ? 0 : -1; at >= 0;) {
                placed[at] = 1;
                out.push(cards[at]);
                const numbers = cards[at].numbers || [];
                let best = -1;
                for (let i = 0; i < cards.length; i++) {
                    if (placed[i]) continue;
                    let shared = 0;
                    for (const n of numbers) shared += has[i][n];
                    cost[i] += SHARED_PRIZE_DRAWS[shared];
                    if (best < 0 || cost[i] < cost[best]) best = i;
                }
                at = best;
            }
            return out;
        }
        function matchingCards() {
            const picked = [...cardView.picked];
            const found = cardView.order.filter(p => picked.every(n => (p.numbers || []).includes(n)));
            return picked.length && !cardView.win ? spreadCards(found) : found;  // 찾은 것끼리 다시 세워야 덜 겹친다.
        }
        function renderCards() {
            const picked = [...cardView.picked];
            const found = cardView.bundle || matchingCards();
            document.getElementById('predictionsSummary').textContent = cardView.bundle ? '고른 묶음' : cardView.sorted;
            document.getElementById('cardGrid').innerHTML = found.length
                ? cardsHtml(found.slice(0, cardView.shown))
                : '<div class="state">고른 번호가 모두 든 조합이 없습니다. 번호를 하나 빼 보세요.</div>';
            document.getElementById('cardMore').innerHTML = moreHtml(found.length);
            document.getElementById('pickCount').textContent = cardView.bundle ? found.length + '장' : picked.length
                ? picked.sort((a, b) => a - b).join(', ') + ' 포함 ' + found.length.toLocaleString() + '장'
                : cardView.order.length.toLocaleString() + '장';
        }
        function showMoreCards() { cardView.shown += CARD_PAGE; renderCards(); }
        function togglePanel(btn) {
            const panel = document.getElementById(btn.getAttribute('aria-controls'));
            panel.hidden = !panel.hidden;
            btn.setAttribute('aria-expanded', String(!panel.hidden));
        }
        function toggleNumber(btn, n) {
            const on = !cardView.picked.has(n);
            if (on) cardView.picked.add(n); else cardView.picked.delete(n);
            btn.setAttribute('aria-pressed', String(on));
            showAllCards();
        }

        const ONE_TICKET = 194130 / 8145060;  // 한 장이 5등 이상일 확률
        // 한 장이라도 5등 이상일 확률. 당첨번호가 될 수 있는 8,145,060가지를 모두 센다.
        function chanceOfAny(tickets) {
            const holders = Array.from({ length: 46 }, (_, v) => tickets.flatMap((t, i) => t.includes(v) ? [i] : []));
            const matched = new Uint8Array(tickets.length);
            const ways = (n, k) => { let r = 1; for (let i = 0; i < k; i++) r = r * (n - i) / (i + 1); return r; };
            let wins = 0;
            (function draw(from, left) {
                for (let v = from; v <= 46 - left; v++) {
                    let won = false;
                    for (const i of holders[v]) if (++matched[i] === 3) won = true;
                    if (won) wins += ways(45 - v, left - 1);  // 이미 당첨이면 나머지 번호는 무엇이든 된다.
                    else if (left > 1) draw(v + 1, left - 1);
                    for (const i of holders[v]) matched[i]--;
                }
            })(1, 6);
            return wins / 8145060;
        }
        async function pickBundle(n, more) {
            const asked = ++bundleAsked, note = document.getElementById('bundleNote');
            const held = more && cardView.bundle || [];  // 이어 고를 때는 앞에 고른 표를 서버에 알려 그 표와도 덜 겹치게 한다.
            // 그사이 다른 단추를 눌렀거나, 회차를 바꾸거나 새 예측을 만드느라 이 칸이 사라졌다.
            const late = () => asked !== bundleAsked || !note.isConnected;
            note.innerHTML = '<p>고르는 중...</p>';
            const r = await fetchJson('/api/bundle?count=' + n + '&include=' + [...cardView.picked].join(',') +
                (held.length ? '&have=' + held.map(p => p.numbers.join('-')).join(',') : ''), { timeout: 90000 });
            if (late()) return;
            // 화면을 켜 둔 사이 서버가 다음 회차로 넘어갔으면 그 번호를 이 회차 것처럼 보이지 않는다.
            const moved = r.ok && r.data.round !== Number(currentRound);
            if (moved || !r.ok && !held.length) {
                showAllCards();
                note.innerHTML = '<p>' + escapeHtml(moved ? '새 회차가 시작됐습니다. 화면을 새로고침해 주세요.' : r.error) + '</p>';
                return;
            }
            // 후보 전체에서 바로 고른 조합이라 카드에 다른 방식이라는 표시를 붙이지 않는다.
            // 이어 고르지 못했으면 앞에 고른 표를 그대로 두고 까닭만 알린다. 저장되지 않는 표라 지우면 되찾지 못한다.
            const fresh = r.ok ? r.data.tickets.map(t => Object.assign({ source: 'ExtremePool' }, t)) : [];
            const bundle = held.concat(fresh), total = bundle.length;
            if (r.ok) cardView.uneven = r.data.uneven;
            cardView.bundle = bundle;
            cardView.shown = total;
            renderCards();
            const copy = (tickets, label) => '<button class="btn" data-numbers="' + escapeHtml(tickets.map(p => p.numbers.join(', ')).join('\\n')) +
                '" data-label="' + label + '" onclick="copyNumbers(this)">' + label + ' 복사</button>';
            const crowd = Math.round(bundle.reduce((sum, p) => sum + p.crowding, 0) / total * 100);
            note.innerHTML = (r.ok ? '' : '<p>' + escapeHtml(r.error) + '</p>') + '<p id="bundleChance">확률을 세는 중...</p>' +
                '<p><b>1등일 때 함께 당첨되는 게임은 평균의 ' + crowd + '%로 추정</b>합니다. 낮을수록 당첨금을 덜 나눠 갖습니다. 이 묶음은 저장되지 않으니 복사해 두세요.</p>' +
                '<div class="pick-row">' + (total + 5 > BUNDLE_MOST ? '' : '<button class="btn" id="bundleMore" onclick="pickBundle(5, true)">5장 더 고르기</button>') +
                copy(bundle, total + '장 모두') + (held.length && fresh.length ? copy(fresh, '더한 ' + n + '장만') : '') +
                '<button class="btn" onclick="closeBundle()">발행 목록 보기</button></div>';
            if (more) (document.getElementById('bundleMore') || document.getElementById('bundleToggle')).focus({ preventScroll: true });  // 누른 단추를 새로 그렸다.
            // 세는 데 잠깐 걸리므로 고른 번호를 먼저 그린다.
            setTimeout(() => {
                if (late()) return;
                const chance = chanceOfAny(bundle.map(p => p.numbers)), any = 1 - Math.pow(1 - ONE_TICKET, total);
                document.getElementById('bundleChance').innerHTML = '<b>한 장이라도 5등 이상일 확률은 ' + (chance * 100).toFixed(1) + '%</b>입니다(아무렇게나 고른 ' + total + '장은 ' +
                    (any * 100).toFixed(1) + '%). ' + (chance > any
                    ? '번호가 덜 겹쳐, 한꺼번에 맞는 대신 맞는 회차가 늘어납니다. 평균 당첨 장수는 같습니다.'
                    : cardView.uneven ? '공이 한쪽으로 치우쳐 보여 많이 나오는 번호 위주로 골랐기 때문에 서로 겹칩니다. 이 확률은 고르게 뽑힐 때의 값입니다.'
                    : '누른 번호를 모든 장에 넣어 서로 겹치기 때문에 낮아집니다.');
            }, 50);
        }
        function showAllCards() {
            bundleAsked++;
            cardView.bundle = null;
            cardView.shown = CARD_PAGE;
            document.getElementById('bundleNote').innerHTML = '';
            renderCards();
        }
        function closeBundle() {
            showAllCards();
            document.getElementById('bundleToggle').focus();  // 누른 단추가 사라지므로 키보드 위치를 옮긴다.
        }
        // 1등 총액은 함께 당첨된 게임끼리 나눈다. 세금은 구입비 1,000원을 뺀 금액에서 3억 원까지 22%, 넘는 부분 33%이고 200만 원까지는 없다.
        function afterTax(prize) {
            const income = prize - 1000;
            return income <= 2e6 ? prize : prize - 0.22 * Math.min(income, 3e8) - 0.33 * Math.max(income - 3e8, 0);
        }
        function prizeHtml(last) {
            const s = (last && last.statistics) || {}, winners = Number(s.first_winners), total = winners * Number(s.first_prize);
            if (!(total > 0)) return '';
            const eok = won => (won / 1e8).toFixed(1) + '억 원';
            const rows = [...new Set([5, 10, winners, 20, 30])].sort((a, b) => a - b).map(n =>
                '<tr' + (n === winners ? ' class="now"' : '') + '><td>' + n + '게임' + (n === winners ? ' (지난 회차)' : '') + '</td><td>' +
                eok(total / n) + '</td><td>' + eok(afterTax(total / n)) + '</td></tr>').join('');
            return '<details class="disc" style="margin-top:14px;"><summary>1등이면 얼마를 받나</summary><div class="disc-body">' +
                '<p class="policy-note">1등 당첨금은 함께 당첨된 게임 수로 나눕니다. 지난 ' + escapeHtml(last.round) + '회 1등 총액 ' + eok(total) + '을 기준으로 계산했습니다.</p>' +
                '<table class="data-table compact prize-table"><thead><tr><th>1등 게임 수</th><th>한 게임이 받는 돈</th><th>세금 뗀 뒤</th></tr></thead><tbody>' + rows + '</tbody></table></div></details>';
        }
        function shuffleCards() {
            const a = cardView.order;
            for (let i = a.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [a[i], a[j]] = [a[j], a[i]];
            }
            if (!cardView.win) cardView.order = spreadCards(a);  // 첫 장만 무작위이고, 그 뒤는 서로 덜 겹친다.
            cardView.sorted = '섞은 순서';
            showAllCards();
        }
        async function copyNumbers(btn) {
            const text = btn.dataset.numbers;
            let done = false;
            try { await navigator.clipboard.writeText(text); done = true; } catch (e) {
                // 다른 사이트 안에 끼워진 화면에서는 위 방법이 막힌다.
                const box = document.createElement('textarea');
                box.value = text; document.body.appendChild(box); box.select();
                done = document.execCommand('copy');
                box.remove();
            }
            toast(done ? '번호를 복사했습니다' : '복사하지 못했습니다', btn.dataset.label || text, done ? 'ok' : 'warn');
        }

        const LOG_PAGE = 100;  // 950줄을 한꺼번에 그리면 휴대폰이 3초 넘게 멈춘다.
        function renderLogTable(preds, win, shown) {
            const body = document.getElementById('logBody'), upto = shown || LOG_PAGE, left = preds.length - upto;
            let rows = '';
            preds.slice(0, upto).forEach(p => {
                let balls = '';
                (p.numbers || []).forEach(n => {
                    const hit = win && win.numbers && win.numbers.includes(n);
                    balls += ballHtml(n, { sm: true, hit: hit });
                });
                const conf = typicality(p.confidence);
                // data-label: 모바일에서 표가 카드로 바뀔 때 각 줄 앞에 붙는 이름표.
                // 추첨 전 회차는 '일치/등수'가 전부 '-'라 줄만 차지하므로 아예 그리지 않는다.
                const cMatch = win
                    ? '<td data-label="일치">' + (p.matches || 0) + '개</td>' +
                      '<td data-label="등수">' + (p.performance_eligible === false ? '성과 제외' :
                      (p.rank ? '<span class="rank-badge rk-' + p.rank + '">' + p.rank + '등</span>' : '미당첨')) + '</td>'
                    : '<td data-label="일치" class="pre-draw">-</td><td data-label="등수" class="pre-draw">-</td>';
                rows +=
                    '<tr><td data-label="날짜" style="white-space:nowrap;">' + escapeHtml(p.date || '') + '</td>' +
                    '<td data-label="회차" style="text-align:center;">' + escapeHtml(p.round) + '</td>' +
                    '<td data-label="예측 번호" class="c-nums"><div style="display:flex;gap:4px;flex-wrap:wrap;">' + balls + '</div></td>' +
                    '<td data-label="전형성" style="font-family:var(--font-mono);" title="드문 모습에서 먼 정도. 당첨확률이 아니며 계산하지 않은 값은 미제공으로 표시합니다.">' + conf + '</td>' +
                    '<td data-label="방식" class="c-src" style="max-width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="' + escapeHtml(p.source) + '"><span>' + escapeHtml(prettySource(p.source)) + '</span></td>' +
                    cMatch +
                    '<td data-label="필터">' + filterChip(p.numbers, p.source || '') + '</td></tr>';
            });
            body.innerHTML =
                '<div class="table-scroll"><table class="data-table rwd"><thead><tr>' +
                '<th>날짜</th><th>회차</th><th>예측 번호</th><th>전형성</th><th>방식</th><th>일치</th><th>등수</th><th>필터</th>' +
                '</tr></thead><tbody>' + rows + '</tbody></table></div>' +
                (left > 0 ? '<div class="card-more"><button class="btn">더 보기 (남은 ' + left.toLocaleString() + '장)</button></div>' : '');
            const more = left > 0 && body.querySelector('.card-more button');
            if (more) more.onclick = () => renderLogTable(preds, win, upto + LOG_PAGE);
        }

        // 성과/공식통계 비교 + hero mini
        function renderInsights(data, preds) {
            const win = data.winning_numbers;
            const total = preds.length;
            if (win && !total) {
                const heroMini = document.getElementById('heroMini');
                if (heroMini) heroMini.textContent = '판매 마감 전 발행시각을 확인할 수 있는 예측이 없습니다.';
                const details = document.getElementById('officialDetails');
                if (details) details.style.display = 'none';
                return;
            }
            let totalMatches = 0, maxMatches = 0;
            const rankCounts = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 };
            preds.forEach(p => {
                const m = p.matches || 0;
                totalMatches += m; maxMatches = Math.max(maxMatches, m);
                if (p.rank) rankCounts[p.rank]++;
            });

            if (win) {
                const avg = (totalMatches / total).toFixed(2);
                const threePlus = preds.filter(p => (p.matches || 0) >= 3).length;
                const heroMini = document.getElementById('heroMini');
                if (heroMini) {
                    // [2026-06-28 코드리뷰 P3] 분모(=해당 회차 누적 예측 세트수)를 라벨에 명시.
                    //   avg/최고/3+ 는 5세트가 아니라 'total'세트 누적 집계라 '5세트 성과'로 오인 소지 -> 세트수 표기.
                    // [재설계 2026-07-04] 성적 요약 강화: 최고일치를 크게 앞세우고, 등수 적중(5등+)을
                    //   초록으로 강조 추가. 로또의 실질 성과는 '등수 당첨'이라 이걸 눈에 띄게 배치.
                    const _rankHits = [1, 2, 3, 4, 5]
                        .filter(r => rankCounts[r] > 0)
                        .map(r => r + '등 ' + rankCounts[r] + '건').join(' · ');
                    heroMini.innerHTML =
                        '<div><div class="mv" style="color:var(--accent)">' + maxMatches + '<small style="font-size:12px;color:var(--muted)">개</small></div><div class="ml">최고 일치</div></div>' +
                        '<div><div class="mv" style="color:' + (_rankHits ? 'var(--good)' : 'var(--muted)') + '">' + (_rankHits || '미당첨') + '</div><div class="ml">등수 적중</div></div>' +
                        '<div><div class="mv">' + threePlus + '</div><div class="ml">3개+ 적중 세트</div></div>' +
                        '<div><div class="mv">' + avg + '</div><div class="ml">평균 일치 (' + total + '세트)</div></div>';
                }

                // 공식 통계 비교 (collapsible)
                const ws = data.winning_statistics;
                const det = document.getElementById('officialDetails');
                if (ws && ws.statistics && ws.total_games) {
                    det.style.display = '';
                    const s = ws.statistics, g = ws.total_games;
                    const off = {
                        1: (s.first_winners / g * 100).toFixed(6), 2: (s.second_winners / g * 100).toFixed(6),
                        3: (s.third_winners / g * 100).toFixed(4), 4: (s.fourth_winners / g * 100).toFixed(4),
                        5: (s.fifth_winners / g * 100).toFixed(2)
                    };
                    const mine = {};
                    for (let r = 1; r <= 5; r++) mine[r] = (rankCounts[r] / total * 100).toFixed(4);
                    const labels = { 1: '1등', 2: '2등', 3: '3등', 4: '4등', 5: '5등' };
                    let rrows = '';
                    const kinds = ws.first_types;
                    if (kinds) labels[1] += ' (자동 ' + Number(kinds.auto) + ' · 수동 ' + Number(kinds.manual) + (kinds.semi ? ' · 반자동 ' + Number(kinds.semi) : '') + ')';
                    [1, 2, 3, 4, 5].forEach(r => {
                        rrows += '<tr><td>' + labels[r] + '</td><td style="text-align:right;font-family:var(--font-mono);">' +
                            (s[['first', 'second', 'third', 'fourth', 'fifth'][r - 1] + '_winners'] || 0).toLocaleString() + '</td>' +
                            '<td style="text-align:right;font-family:var(--font-mono);">' + off[r] + '%</td>' +
                            '<td style="text-align:right;font-family:var(--font-mono);color:var(--good);">' + mine[r] + '%</td></tr>';
                    });
                    document.getElementById('officialBody').innerHTML =
                        '<div class="table-scroll" style="max-height:none;"><table class="data-table"><thead><tr>' +
                        '<th>등수</th><th style="text-align:right;">당첨 게임 수</th><th style="text-align:right;">판매 게임 중 비율</th><th style="text-align:right;">내 예측 중 비율</th>' +
                        '</tr></thead><tbody>' + rrows + '</tbody></table></div>' +
                        '<div style="margin-top:10px;font-size:12px;color:var(--muted);">총 판매 ' + g.toLocaleString() + '게임 기준 · 내 예측 ' + total + '세트의 등수 분포 비교</div>';
                } else {
                    det.style.display = 'none';
                }
            } else {
                const det = document.getElementById('officialDetails');
                if (det) det.style.display = 'none';
            }
        }

        let __historicalStatus = null, __historicalStatusAt = 0, __historicalRequest = null;
        async function loadHistoricalFilterStatus() {
            if (__historicalStatus && Date.now() - __historicalStatusAt < 30000) return __historicalStatus;
            if (__historicalRequest) return __historicalRequest;
            __historicalRequest = (async () => {
                const response = await fetchJson('/api/historical-filter-policy');
                // 다시 물었을 때 실패하면 보여주던 내용을 그대로 둔다.
                const data = response.ok && response.data ? response.data : __historicalStatus || {available: false};
                // 내용이 같으면 다시 그리지 않는다. 1분마다 그리면 펼쳐 둔 표가 접힌다.
                const changed = JSON.stringify(data) !== JSON.stringify(__historicalStatus);
                __historicalStatus = data;
                __historicalStatusAt = Date.now();
                if (changed) renderHistoricalFilterStatus(data);
                return data;
            })();
            try { return await __historicalRequest; }
            finally { __historicalRequest = null; }
        }
        function renderHistoricalFilterStatus(data) {
            const body = document.getElementById('historicalPolicyBody');
            const subtitle = document.getElementById('historicalPolicySub');
            if (!body || !subtitle) return;
            const count = n => n == null ? '—' : Number(n).toLocaleString();
            const percent = n => n == null ? '—' : (Number(n) * 100).toFixed(2) + '%';
            const cutoff = n => n == null ? '—' : Number(n).toFixed(3) + '%';
            const strategyName = name => ({occurrence_exclusion: '미출현·희귀 출현 제외',
                joint_occurrence: '공동 임계값 검증', screened_rarity: '손실 한도 검증'})[name] || name || '확인 대기';
            const historical = data.mode === 'historical_filters';
            const empirical = data.policy_strategy === 'occurrence_exclusion';
            subtitle.textContent = historical ? '역사 패턴별 필터' : '';
            if (!historical && data.mode === 'score') {
                renderRemovedPatterns(data.removed, body, subtitle);
                return;
            }
            if (!data.available) {
                body.innerHTML = '<p class="policy-note">현재 설정: ' + escapeHtml(strategyName(data.configured_strategy)) +
                    (data.configured_strategy === 'occurrence_exclusion' ? ' · 발생률 기준 ' + cutoff(data.configured_cutoff_percent) : '') +
                    '</p><p class="policy-note">아직 적용 현황이 없습니다. 다음 예측 생성 시 최신 회차로 필터를 갱신합니다.</p>';
                return;
            }
            subtitle.textContent += ' · ' + count(data.train_until) + '회까지 학습' +
                (data.configuration_changed ? ' · 설정 변경 후 갱신 대기' : data.stale === true ? ' · 새 회차 갱신 대기' :
                    data.stale === false ? ' · 저장된 회차·설정 일치' : ' · 최신 회차 확인 대기');
            const validation = data.validation_rejected == null ? '검증 기록 대기' :
                count(data.validation_rejected) + ' / ' + count(data.validation_count) + '회 (' + percent(data.validation_loss) + ')';
            let html = '<p class="policy-note">현재 설정: <b>' + escapeHtml(strategyName(data.configured_strategy)) + '</b>' +
                (data.configured_strategy === 'occurrence_exclusion' ? ' · 발생률 기준 ' + cutoff(data.configured_cutoff_percent) +
                    ' · 조건군별 별도 기준 ' + count(Object.keys(data.configured_family_overrides || {}).length) + '개' : '') + '</p>';
            html += '<p class="policy-note">저장된 적용 정책: <b>' + escapeHtml(strategyName(data.policy_strategy)) + '</b>' +
                (empirical ? ' · 발생률 기준 ' + cutoff(data.policy_cutoff_percent) : '') + '</p>';
            if (data.configuration_error) html += '<p class="policy-note">현재 설정 확인 필요: ' + escapeHtml(data.configuration_error) + '</p>';
            html += '<div class="policy-summary"><span>학습 항목 <b>' + count(data.learned_feature_count) +
                '개</b></span><span>선택 조건 <b>' + count(data.selected_rule_count) +
                '개</b></span><span>이번 회차 적용 <b>' + count(data.active_rule_count) +
                '개</b></span><span>' + (empirical ? '집계 방식 <b>전체 과거 출현 집계 (별도 검증 아님)' :
                    '검증에서 제외된 당첨조합 <b>' + validation) + '</b></span></div>';
            const pool = data.pool_current ? data.pool : null;
            if (pool) {
                html += '<p class="policy-note">전체 ' + count(pool.total_combinations ?? pool.input_combinations) +
                    '개 → 후보 <b>' + count(pool.retained_combinations) + '</b>개 · 규칙으로 ' +
                    count(pool.rejected_combinations ?? pool.pattern_rejected) + '개 제외 <b>(전체 조합 실측)</b></p>';
            } else {
                html += '<p class="policy-note">현재 정책의 전체 조합 실측 집계는 예측 생성 후 표시됩니다.</p>';
            }
            if (data.reference_removal_estimate != null) {
                html += '<p class="policy-note">참고 표본 ' + count(data.reference_sample_size) +
                    '개에서 추정한 제거율 ' + percent(data.reference_removal_estimate) + ' · 전체 조합 실측과 구분합니다.</p>';
            }
            const discovery = data.discovery || {};
            if (!empirical) {
                html += '<p class="policy-note">새 복합 패턴 탐색: ' + count(discovery.generated_pairs) +
                    '개 후보 → ' + count(discovery.training_shortlist) + '개 추가 검증 → <b>' +
                    count(discovery.accepted) + '개 실제 적용</b></p>';
            }
            if (data.joint_search) {
                html += '<p class="policy-note">공동 임계값 탐색: ' + count(data.joint_search.conditions) +
                    '개 조건 (연속 회차 조건 ' + count(data.joint_search.repeat_conditions) + '개 포함)</p>';
                for (const result of data.joint_validation || []) {
                    const label = result.name === 'common' ? '공통 임계값' : '조건군별 임계값';
                    html += '<p class="policy-note">' + label + ': 당첨조합 ' + count(result.draws_retained) +
                        '/' + count(result.draws) + '회 보존 · 후보 보존 추정 ' +
                        percent(1 - result.reference_removal_estimate) + ' · ' +
                        (result.passed ? '검증 통과' : '검증 미통과') + '</p>';
                }
            }
            const descriptions = data.active_rule_descriptions || [];
            html += '<details class="disc"><summary>적용 규칙과 미채택 사유</summary><div class="disc-body">' +
                (descriptions.length ? '<ul>' + descriptions.map(description => '<li>' + escapeHtml(description) +
                    '인 조합 제외</li>').join('') + '</ul>' : '<p class="policy-note">' +
                    (empirical ? '이번 회차 문맥에 해당하는 제외 조건이 없습니다.' : '현재 검증을 통과한 제외 규칙이 없습니다.') + '</p>');
            const inactive = data.inactive_rule_descriptions || [];
            if (inactive.length) {
                html += '<p class="policy-note">이번 회차 문맥 미충족으로 비활성: ' + count(data.inactive_rule_count) + '개</p>' +
                    '<details class="disc"><summary>비활성 조건 보기</summary><ul>' + inactive.map(description =>
                        '<li>' + escapeHtml(description) + '</li>').join('') + '</ul></details>';
            }
            const reasons = data.not_selected_reasons || [];
            html += '<p class="policy-note">미채택: ' + (reasons.length ? reasons.map(reason =>
                escapeHtml(reason.label) + ' ' + count(reason.count) + '개').join(' · ') : '해당 없음') + '</p>' +
                '<p class="policy-note">' + (empirical ?
                    '새 회차가 입력되면 다음 예측 전에 출현 집계를 갱신합니다. 과거 미출현은 앞으로의 발생 가능성이 0이라는 뜻이 아닙니다.' :
                    '새 회차가 입력되면 다음 예측 전에 자동 재검증합니다. 검증 손실은 나중 구간의 실제 당첨조합 중 제외된 비율입니다.') +
                '</p></div></details>';
            body.innerHTML = html;
        }

        // 파일 기반 지표도 새로운 회차와 풀 생성 결과를 반영한다.
        // 값마다 역대 1등 횟수와 전체 조합 수, 후보에 남긴 수를 나란히 보여준다.
        function renderRemovedPatterns(pool, body, subtitle) {
            if (!pool) {
                body.innerHTML = '<p class="policy-note">이번 회차 후보를 준비하는 중입니다. 끝나면 걸러낸 내역이 표시됩니다.</p>';
                return;
            }
            const count = n => Number(n).toLocaleString();
            const removed = pool.total - pool.kept;
            const wide = !window.matchMedia('(max-width: 720px)').matches;
            const rare = pool.lines;
            subtitle.textContent = count(pool.round) + '회까지의 1등 기록 기준';
            body.innerHTML = '<p class="policy-note">전체 ' + count(pool.total) + '개 조합에서 <b>' + count(removed) + '개(' +
                (100 * removed / pool.total).toFixed(1) + '%)를 빼고</b> ' + count(pool.kept) + '개를 후보로 남겼습니다. ' +
                (rare ? '모습 124가지 가운데 1등에서 ' + (pool.never ? '한 번도' : '거의') + ' 안 나온 값이 있는 ' + rare + '가지에 저마다 다른 선을 긋고, 그 값이 하나라도 있는 조합을 지웁니다. ' +
                    '이미 1등이었던 조합도 같은 번호가 다시 나온 적이 없어 뺍니다. 새 회차가 들어오면 모습마다 다시 셉니다. ' :
                    '여러 특징을 합친 점수로 고른 뒤, 1등에서 한 번도 안 나온 모습과 이미 1등이었던 조합 ' + count(pool.never_seen_removed) + '개를 더 뺐습니다. ') +
                '붉은 줄은 1등에서 한 번도 안 나온 모습입니다.</p>' +
                (pool.uneven.length ? '<p class="policy-note"><b>요즘 당첨 기록이나 방송에서 센 공이 한쪽으로 치우쳐 보여, 많이 나오는 번호가 든 표를 먼저 고릅니다.</b> 그래서 추천 번호끼리 겹치는 번호가 많습니다. 크게 다른 번호: ' +
                    pool.uneven.map(([number, ratio]) => number + '번 ' + ratio.toFixed(2) + '배').join(' · ') + '</p>' : '') +
                '<div class="pat-grid">' + pool.patterns.map((p, i) =>
                    '<details class="disc"' + (wide || i === 0 ? ' open' : '') + '><summary>' + escapeHtml(p.label) + '</summary>' +
                    '<div class="disc-body"><table class="data-table compact"><thead><tr><th>값</th><th>역대 1등</th><th>전체 조합</th>' +
                    '<th>남긴 조합</th><th>뺀 비율</th></tr></thead><tbody>' + p.rows.map(r =>
                        '<tr' + (r.wins ? '' : ' class="never"') + '><td>' + escapeHtml(r.value) + '</td><td>' + count(r.wins) + '회</td><td>' +
                        count(r.total) + '</td><td>' + count(r.kept) + '</td><td>' +
                        (r.kept ? Math.min(99.9, 100 * (1 - r.kept / r.total)).toFixed(1) + '%' : '전부') + '</td></tr>').join('') +
                    '</tbody></table></div></details>').join('') + '</div>' +
                (rare ? '<form class="pick-panel why" onsubmit="checkWhy(event)"><label for="whyNumbers">내 번호는 후보에 있나</label>' +
                    '<div class="pick-row"><input id="whyNumbers" autocomplete="off" placeholder="예: 3 11 19 28 36 44">' +
                    '<button class="btn">확인</button></div><div id="whyResult" aria-live="polite"></div></form>' +
                    '<details class="disc" id="patternLines" ontoggle="if (this.open) showPatternLines()"><summary>모습마다 지우는 선</summary><div class="disc-body"></div></details>' : '') +
                '<details class="disc" id="amountTests" ontoggle="if (this.open) showStageTests()"><summary>얼마나 지우면 좋은가</summary><div class="disc-body"></div></details>' +
                '<details class="disc" id="stageTests" ontoggle="if (this.open) showStageTests()"><summary>단계별 시험 (매주 자동)</summary><div class="disc-body"></div></details>';
            __stageTests = null;  // 새 회차로 다시 그렸으면 시험 결과도 새로 받는다.
        }

        // 모습마다 지우는 선. 고른 모습은 값마다 1등이 몇 번이었는지까지 보여준다.
        async function showPatternLines() {
            const body = document.querySelector('#patternLines .disc-body');
            if (!body || body.dataset.ready) return;
            body.innerHTML = '<p class="policy-note">불러오는 중입니다.</p>';
            const response = await fetchJson('/api/pattern-lines');
            if (!response.ok) {
                body.innerHTML = '<p class="policy-note">' + escapeHtml(response.error) + '</p>';
                return;
            }
            const { round, limit, never, lines } = response.data;
            const count = n => Number(n).toLocaleString();
            const share = (n, all) => (100 * n / all).toFixed(n && n < all / 100 ? 2 : 1) + '%';
            const cuts = texts => escapeHtml(texts.join(', ') || '없음');
            const moved = lines.filter(line => line.before);
            const first = line => line.name.startsWith('match_') ? 0 : 1;
            const names = [...lines].sort((a, b) => first(a) - first(b) || a.label.localeCompare(b.label, 'ko', { numeric: true }));
            const table = (heads, rows) => '<div class="pat-grid stage-wide"><table class="data-table compact"><thead><tr>' +
                heads.map(head => '<th' + (head.includes('wide-only') ? ' class="wide-only"' : '') + '>' + head + '</th>').join('') +
                '</tr></thead><tbody>' + rows.join('') + '</tbody></table></div>';
            body.innerHTML = '<p class="policy-note">선은 모습마다 다릅니다. ' + (never ?
                    '그 모습에서 1등이 한 번이라도 나온 값은 모두 남기고, 한 번도 나오지 않은 바깥쪽 값만 지웁니다. 선 밖에서 1등이 나오면 다음 회차부터 선이 물러납니다.' :
                    '그 모습에서 가장 흔한 값의 ' + 2 * limit + '분의 1도 안 나온 값은 늘 지우고, ' + limit +
                    '분의 1보다 흔한 값은 남깁니다. 그 사이는 그 모습의 지난 기록이 정합니다. 거기까지 지웠을 때 놓친 1등이 같은 양을 고르게 지웠을 때보다 많으면 선을 물립니다.') + '</p>' +
                '<p class="policy-note"><b>' + count(round) + '회 추첨으로 바뀐 선' + (moved.length ? ' ' + moved.length + '가지</b> · ' + moved.map(line =>
                    escapeHtml(line.label) + ' ' + cuts(line.before) + ' → ' + cuts(line.cuts.map(cut => cut.text))).join(' · ') : ' 없음</b>') + '</p>' +
                '<label class="stage-pick">모습 고르기 <select id="linePattern">' + names.map(line =>
                    '<option value="' + escapeHtml(line.name) + '">' + escapeHtml(line.label) + '</option>').join('') + '</select></label><div id="lineRows"></div>' +
                '<details class="disc"><summary>모든 선 (' + count(lines.reduce((all, line) => all + line.cuts.length, 0)) + '개)</summary><div class="disc-body">' +
                table(['모습', '지우는 값', '<span class="wide-only">놓친 1등 / 고르게</span>', '지운 조합'], lines.flatMap(line => line.cuts.map(cut =>
                    '<tr' + (cut.wins ? '' : ' class="never"') + '><td>' + escapeHtml(line.label) + '</td><td>' + escapeHtml(cut.text) + '</td><td class="wide-only">' +
                    count(cut.wins) + ' / ' + cut.fair.toFixed(1) + '</td><td>' + count(cut.total) + '</td></tr>'))) +
                '<p class="policy-note">고르게는 같은 양을 고르게 지웠다면 놓쳤을 1등의 수입니다. 한 조합이 여러 선에 걸리기도 하므로 모두 더하면 지운 수보다 많습니다.</p></div></details>';
            const pick = document.getElementById('linePattern');
            const show = () => {
                const line = lines.find(found => found.name === pick.value);
                document.getElementById('lineRows').innerHTML = table(['값', '역대 1등', '비율', '그런 조합', '판정'], line.rows.map(row =>
                    '<tr' + (row.wins ? '' : ' class="never"') + '><td>' + escapeHtml(row.value) + '</td><td>' + count(row.wins) + '회</td><td>' + share(row.wins, line.rounds) +
                    '</td><td>' + count(row.total) + '</td><td>' + (row.gone ? '<b>지움</b>' : '남김') + '</td></tr>')) +
                    '<p class="policy-note">1등 ' + count(line.rounds) + '번을 센 것입니다.</p>';
            };
            pick.addEventListener('change', show);
            show();
            body.dataset.ready = '1';
        }

        // 조합 하나가 후보에 남았는지, 빠졌다면 어떤 모습이 드물어서인지 보여준다.
        async function checkWhy(event) {
            event.preventDefault();
            const out = document.getElementById('whyResult');
            const response = await fetchJson('/api/why?numbers=' + encodeURIComponent(document.getElementById('whyNumbers').value));
            if (!response.ok) {
                out.innerHTML = '<p class="policy-note">' + escapeHtml(response.error) + '</p>';
                return;
            }
            const data = response.data, rare = data.reasons.filter(r => r.gone), count = n => Number(n).toLocaleString();
            const line = r => '<li>' + escapeHtml(r.label) + ' <b>' + escapeHtml(r.value) + '</b> · 1등 ' + count(r.rounds) + '번 가운데 ' + count(r.wins) + '번</li>';
            out.innerHTML = '<div class="pc-balls">' + data.numbers.map(n => ballHtml(n, { sm: true })).join('') + '</div><p class="policy-note"><b>' +
                (data.kept ? '후보에 남아 있습니다.' : '후보에서 빠졌습니다.') + '</b> ' + escapeHtml(data.note) + '</p>' +
                '<p class="policy-note">' + (rare.length ? '드문 모습 ' + rare.length + '가지' : '이 번호에서 가장 드문 모습') + '</p><ul>' +
                (rare.length ? rare : data.reasons.slice(0, 3)).map(line).join('') + '</ul>';
        }

        // 단계 = 값이 k 이상(이하)인 조합을 지우는 규칙. 회차마다 그 앞 회차만 보고 지웠을 때의 성적을 보여준다.
        let __stageTests = null;
        async function showStageTests() {
            const amount = document.querySelector('#amountTests .disc-body');
            const stage = document.querySelector('#stageTests .disc-body');
            if (!amount || !stage || (__stageTests && stage.innerHTML)) return;
            if (!__stageTests) {
                amount.innerHTML = stage.innerHTML = '<p class="policy-note">불러오는 중입니다.</p>';
                const response = await fetchJson('/api/stage-rules');
                if (!response.ok || !response.data) {
                    amount.innerHTML = stage.innerHTML = '<p class="policy-note">불러오지 못했습니다. 접었다가 다시 열어 주세요.</p>';
                    return;
                }
                __stageTests = response.data;
                if (!stage.isConnected) return;  // 받는 사이 제외 내역이 다시 그려졌다. 다시 열면 받아 둔 자료로 그린다.
            }
            const data = __stageTests, result = data.result;
            const count = n => Number(n).toLocaleString();
            const share = n => (100 * n).toFixed(n < 0.01 ? 2 : 1) + '%';
            const ratio = (got, fair) => fair > 0 ? (got / fair).toFixed(2) + '배' : '—';
            const all = data.amount_rounds, lost = n => count(Math.round(all - n)) + '번<br><small>' + share((all - n) / all) + '</small>';
            amount.innerHTML = data.amounts.length ?
                '<p class="policy-note">최근 ' + count(all) + '회에 되돌려 시험한 값입니다. ' + count(data.amount_window) + '회씩 나눠 그 앞 기록만으로 지운 뒤, 그 회차의 실제 1등이 지워졌는지 셌습니다. ' +
                '고르게는 아무 조합이나 같은 양을 지웠을 때입니다.</p>' +
                '<p class="policy-note">' + (data.amounts[0].limit ? '모습마다 다른 선을 한꺼번에 조이거나 풀어 본 것입니다. 1/10은 그 모습에서 가장 흔한 값의 10분의 1까지를 드문 값으로 본다는 뜻입니다. ' +
                    '지워진 1등이 ' + share(data.loss) + '를 넉넉히 밑도는 세기 가운데 가장 많이 지우는 것을 새 회차마다 다시 고릅니다. 지우는 비율은 ' + count(all) + '회 동안의 평균이고, 기록이 쌓일수록 안 나온 값이 줄어 지금은 이보다 적게 지웁니다. ' :
                    '새 회차마다 다시 재고, 뚜렷이 나은 양이 나오면 자동으로 바꿉니다. ') + '진한 줄이 지금 쓰는 것입니다.</p>' +
                '<div class="pat-grid stage-wide"><table class="data-table compact"><thead><tr>' + (data.amounts[0].limit ? '<th>선의 세기</th>' : '') +
                '<th>지우는 비율</th><th class="wide-only">남는 후보</th><th>지워진 1등</th>' +
                '<th>고르게</th></tr></thead><tbody>' + data.amounts.map(r =>
                    '<tr' + (r.current ? ' class="now"' : '') + '>' + (r.limit ? '<td>' + (r.never ? '안 나온 값만' : '1/' + r.limit) + '</td>' : '') + '<td>' + share(r.removed) +
                    '</td><td class="wide-only">' + (r.limit ? '약 ' + Math.round(r.kept / 10000) + '만' : count(r.kept)) + '</td><td>' + lost(r.hits) +
                    '</td><td>' + lost(r.expected) + '</td></tr>').join('') + '</tbody></table></div>' :
                '<p class="policy-note">다음 주간 작업이 끝나면 표시됩니다.</p>';
            if (!result) {
                stage.innerHTML = '<p class="policy-note">다음 주간 작업이 끝나면 표시됩니다.</p>';
                return;
            }
            const name = r => escapeHtml(result.labels[r.name] || r.name) + ' ' + r.k + ' ' + r.side;
            const table = (rows, title) => '<div class="pat-grid stage-wide"><table class="data-table compact"><thead><tr><th>' + title +
                '</th><th>지우는 조합</th><th>걸린 1등 / 고르게</th><th class="wide-only">배율</th><th class="wide-only">최근 ' + data.recent + '회</th></tr></thead><tbody>' +
                rows.map(r => '<tr' + (r.passed ? ' class="now"' : '') + '><td>' + name(r) + '</td><td><span class="wide-only">' + count(r.removed) + '개 · </span>' +
                    share(r.removed / data.total) + '</td><td>' + count(r.caught) + ' / ' + r.expected.toFixed(1) + '</td><td class="wide-only">' + ratio(r.caught, r.expected) +
                    '</td><td class="wide-only">' + r.recent[0] + ' / ' + r.recent[1].toFixed(1) + '</td></tr>').join('') +
                '</tbody></table></div>';
            const passed = result.rows.filter(r => r.passed);
            const moved = [['새로 통과', result.changes.in], ['빠짐', result.changes.out]].filter(([, list]) => list.length)
                .map(([word, list]) => word + ': ' + list.map(escapeHtml).join(', ')).join(' · ');
            // 한 패턴에서는 가장 앞선 단계 하나만 보여준다.
            const best = [...result.rows].sort((a, b) => a.luck - b.luck).filter((r, i, all) => all.findIndex(o => o.name === r.name) === i).slice(0, 10);
            const names = Object.keys(result.labels).filter(n => result.rows.some(r => r.name === n))
                .sort((a, b) => b.startsWith('match_') - a.startsWith('match_') || result.labels[a].localeCompare(result.labels[b], 'ko', {numeric: true}));
            stage.innerHTML = '<p class="policy-note">패턴 ' + count(names.length) + '개의 단계 ' + count(result.rows.length) + '개를 ' + count(result.round) +
                '회까지의 기록으로 다시 쟀습니다. 이 단계로 지웠다면 1등이 몇 번 걸렸을지와, 같은 양을 고르게 지울 때의 횟수입니다. 적게 걸릴수록 좋은 단계입니다.</p>' +
                '<p class="policy-note"><b>' + (passed.length ? '통과한 단계 ' + passed.length + '개를 후보에서 뺍니다.' : '아직 통과한 단계가 없습니다.') + '</b> ' +
                '단계를 수만 개 견주면 우연히 좋아 보이는 것이 늘 나오므로, 우연으로 보기 어려울 때만 통과시키고 자동으로 제외 기준에 넣습니다.</p>' +
                (moved ? '<p class="policy-note">' + count(result.round) + '회 추첨으로 바뀐 것 · ' + moved + '</p>' : '') +
                (passed.length ? table(passed, '통과한 단계') : '') +
                '<label class="stage-pick">패턴 고르기 <select id="stagePattern">' + names.map(n =>
                    '<option value="' + escapeHtml(n) + '">' + escapeHtml(result.labels[n]) + '</option>').join('') + '</select></label>' +
                '<div id="stageRows"></div>' + table(best, '지금 가장 앞선 단계');
            const pick = document.getElementById('stagePattern');
            const show = () => {
                document.getElementById('stageRows').innerHTML = table(result.rows.filter(r => r.name === pick.value).sort((a, b) =>
                    a.side === b.side ? (a.side === '이상' ? b.k - a.k : a.k - b.k) : a.side < b.side ? -1 : 1), '단계');
            };
            pick.addEventListener('change', show);
            show();
        }

        let __sysMetrics = null;
        let __sysMetricsAt = 0;
        async function loadSystemMetrics() {
            if (__sysMetrics && Date.now() - __sysMetricsAt < 30000) return __sysMetrics;
            const [inc, ext] = await Promise.all([
                fetchJson('/api/inclusion-rate'),
                fetchJson('/api/extremeness-pool'),
                loadHistoricalFilterStatus()
            ]);
            const incData = (inc.ok && inc.data && inc.data.data) ? inc.data.data : null;
            __sysMetrics = {
                inclusion: incData && incData.overall ? incData.overall : null,
                pool: (ext.ok && ext.data && !ext.data.error) ? ext.data : null
            };
            __sysMetricsAt = Date.now();
            return __sysMetrics;
        }
        function fmtK(n) {
            if (n == null) return '—';
            return n >= 1e6 ? (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + 'M' : Math.round(n / 1e3) + 'K';
        }

        // KPI 미니카드 (Row1) - 이 시스템의 진짜 핵심 지표 (당첨 예측 정확도가 아님)
        async function displayKpis(data) {
            const grid = document.getElementById('kpiGrid');
            document.getElementById('kpiSub').textContent = currentRound ? currentRound + '회차' : '';
            const asked = weekRequest;
            const m = await loadSystemMetrics();
            if (asked !== weekRequest) return;  // 기다리는 사이 다른 회차를 골랐다.
            const storedPreds = data.all_predictions || [];
            const preds = data.winning_numbers ? storedPreds.filter(p => p.performance_eligible !== false) : storedPreds;
            const win = data.winning_numbers;

            // 1) 필터 통과율(참고): (구)16필터가 역사적 당첨번호를 보존하는 비율.
            //    실제 예측에 쓰는 극단성 풀과는 별개 지표라 '참고'로 명시(2026-05-31 사용자 결정: 통과율은 강제목표 아닌 참고지표).
            const inc = m.inclusion;
            const inclPct = inc ? (inc.inclusion_rate * 100).toFixed(1) : null;
            const inclSub = inc ? (inc.passed + '/' + (inc.passed + inc.failed) + '회 · 16필터 기준') : '측정 데이터 없음';
            // [2026-08-06] '필터 통과율'은 지금 예측에 쓰지 않는 옛 필터의 참고값이라
            // 첫 화면 큰 숫자 자리를 차지할 이유가 없다. 아래 '시스템 분석' 서랍으로 내린다.
            const c1 = '<div class="kpi"><div class="v">' + (inclPct != null ? inclPct + '<small>%</small>' : '—') + '</div>' +
                '<div class="l">옛 필터 보존율 <span style="color:var(--muted);font-weight:600;">(참고)</span></div>' +
                '<div class="trk"><i style="width:' + (inclPct || 0) + '%"></i></div>' +
                '<div style="font-size:12px;color:var(--muted);margin-top:6px;">' + inclSub + '</div></div>';

            // 2) 후보 수: 815만 가운데 드문 모습을 지우고 실제 예측에 쓰는 조합
            const pool = m.pool;
            const K = pool ? pool.target_K : null;
            const ratio = pool && pool.pool_ratio != null ? (pool.pool_ratio * 100).toFixed(1) : null;
            const Kman = K != null ? Math.round(K / 10000) : null;
            const c2 = '<div class="kpi accent"><div class="v">' + (Kman != null ? Kman + '<small>만</small>' : '—') + '</div>' +
                '<div class="l">' + (win ? '지금 추천 후보 조합' : '추천 후보 조합') + '</div>' +
                '<div class="trk"><i style="width:' + (ratio || 0) + '%"></i></div>' +
                '<div style="font-size:12px;color:var(--muted);margin-top:6px;">전체 815만 중 ' +
                (ratio != null ? ratio + '%' : '—') + '</div></div>';

            // 3) 무작위 대비 적합도(lift): 이 풀이 무작위보다 당첨번호를 얼마나 더 담는가
            const lift = pool && pool.lift != null ? pool.lift.toFixed(2) : null;
            const cov = pool && pool.coverage != null ? (pool.coverage * 100).toFixed(1) : null;
            const liftGood = lift != null && parseFloat(lift) >= 1;
            // [2026-08-06] 기존 표기 '×1.09 무작위 대비 적합도 / 당첨 포함률 20.1%'는 두 가지 문제가 있었다.
            //  (1) 일반인은 '당첨 포함률 20.1%'를 '당첨 확률 20%'로 읽는다. 실제 뜻은 정반대에 가깝다
            //      — 역대 당첨번호의 20.1%만 이 후보 안에 있고 79.9%는 없다는 뜻이다.
            //  (2) lift 1.09는 신뢰 하한(lift_lcb)이 1.0 미만이라 통계적으로 무작위와 구분되지 않는데
            //      초록색 성과처럼 표시됐다.
            // 그래서 주 수치를 '들어있던 비율'로 바꾸고, 유의하지 않으면 초록을 쓰지 않는다.
            const lcb = pool && pool.lift_lcb != null ? pool.lift_lcb : null;
            const liftSolid = (lcb != null && lcb > 1);
            // [2026-12-24] 드문 모습 방식은 '되돌려 시험에서 실제 1등이 몇 번 지워졌나'를 앞세운다. 사용자가 정한 기준이고,
            // 남은 비율(96%)을 크게 적으면 맞힐 확률처럼 읽힌다.
            const lost = pool && pool.tested_rounds && pool.limit ? pool.tested_rounds - pool.observed_hits : null;
            const c3 = lost != null ? '<div class="kpi"><div class="v">' + lost + '<small>번</small></div>' +
                '<div class="l">되돌려 시험에서 지워진 실제 1등</div>' +
                '<div style="font-size:12px;color:var(--muted);margin-top:9px;line-height:1.5;">최근 ' + pool.tested_rounds + '회 가운데 ' +
                (100 * lost / pool.tested_rounds).toFixed(1) + '%. ' + Math.round(100 * pool.loss) + '%를 넘지 않게 고릅니다. 아무 조합이나 같은 양을 지우면 ' +
                Math.round(pool.tested_rounds - pool.expected_random_hits) + '번입니다.</div></div>' :
                '<div class="kpi"><div class="v" style="color:' + (liftSolid ? 'var(--good)' : 'var(--text)') + ';">' +
                (cov != null ? cov + '<small>%</small>' : '—') + '</div>' +
                '<div class="l">역대 당첨번호가 후보에 들어있던 비율</div>' +
                '<div style="font-size:12px;color:var(--muted);margin-top:9px;line-height:1.5;">' +
                (lift != null
                    ? '같은 크기를 무작위로 뽑을 때보다 ' + lift + '배' +
                      (liftSolid ? '' : ' · <b>아직 무작위와 구분 안 됨</b>')
                    : '측정 데이터 없음') +
                (pool && pool.scorer === 'unweighted' ? '<br>최적화 가중치를 뺀 같은 방식으로 잰 값' : '') +
                '</div></div>';

            // 4) 이번 회차: 추첨됐으면 평균 일치, 아니면 예측 세트 수
            let c4;
            if (win && preds.length) {
                let tm = 0; preds.forEach(p => { tm += (p.matches || 0); });
                const avg = (tm / preds.length).toFixed(2);
                c4 = '<div class="kpi"><div class="v">' + avg + '</div><div class="l">이번 회차 평균 일치</div>' +
                    '<div class="trk"><i style="width:' + Math.min(100, avg / 2 * 100) + '%"></i></div>' +
                    '<div style="font-size:12px;color:var(--muted);margin-top:6px;">' + preds.length + '세트 기준</div></div>';
            } else {
                c4 = '<div class="kpi"><div class="v">' + (data.total_predictions || preds.length) + '</div><div class="l">이번 회차 예측 세트</div>' +
                    '<div style="font-size:12px;color:var(--muted);margin-top:9px;">추첨 대기</div></div>';
            }
            // [HF 배포 2026-07-04] 데이터 없는 KPI 칸(무작위 대비 적합도/필터 통과율)은 숨긴다.
            // HF Space엔 백테/inclusion DB가 없어 lift/inclPct가 null -> 빈 '—' 칸 대신 제외.
            // 로컬은 데이터가 있어 4칸 그대로 표시(환경 무관, 순전히 데이터 유무 기반).
            const _kpis = [c2];                       // 극단성 풀 크기(항상 있음)
            if (lift != null) _kpis.push(c3);         // 무작위 대비 적합도(데이터 있을 때만)
            if (inclPct != null) _kpis.push(c1);      // 필터 통과율(데이터 있을 때만)
            _kpis.push(c4);                           // 이번 회차(항상 있음)
            grid.innerHTML = _kpis.join('');
        }

        // ===== 통계 영역 =====
        async function showStatistics() {
            document.getElementById('statsSection').style.display = 'grid';
            loadOptimizerStatus();

            const [s, b, w, t, vr, inc] = await Promise.all([
                fetchJson('/api/stats'),
                fetchJson('/api/backtest-performance'),
                fetchJson('/api/winning-statistics'),
                fetchJson('/api/performance-trend'),
                fetchJson('/api/vs-real-buyers'),
                fetchJson('/api/pool-inclusion')
            ]);
            displayBacktestPerformance(b.ok ? b.data : (b.data || {}));
            displayBasicStats(s.ok ? s.data : {});
            displayDistribution(s.ok ? s.data : {}, b.ok ? b.data : null);
            displayTrend(t.ok ? t.data : {});
            // 성적표는 '실제 구매자 대비' 하나로 통합됐다(무작위 기대 대비와 사실상 같은 값이라
            // 배수가 여러 개 뜨면 헷갈린다는 사용자 피드백 반영).
            displayScorecard(vr.ok ? vr.data : {}, inc.ok ? inc.data : null);
        }

        // [2026-09-27] 전략의 1차 성적: 1등 조합이 당시 추천 풀에 들어 있었나.
        // '3개 이상 맞은 장수'는 어떤 번호를 사도 평균이 같아 전략 효과를 재지 못하므로 맨 위에 따로 보여준다.
        function inclusionBlock(inc) {
            if (!inc || !inc.available || !inc.rounds || !inc.rounds.length) return '';
            const latest = inc.rounds[0];
            const sm = inc.summary || {};
            // 지우는 방식이 바뀌면 후보의 크기가 몇 배씩 다르므로 방식마다 한 줄로 적는다.
            const names = { rare: '1등이 안 나온 모습만 지움', hybrid: '평균에서 먼 조합을 지움' };
            const methods = (sm.methods || []).map(g => '<div style="margin-top:6px;">' + escapeHtml(names[g.method] || g.method) +
                ' (후보 약 ' + Math.round((g.pool_size || 0) / 10000) + '만 개): <b>' + g.weeks + '주 가운데 ' + g.in_pool + '주</b>, 같은 수를 아무렇게나 고르면 평균 ' +
                g.expected_if_random.toFixed(1) + '주</div>').join('');
            return '' +
            '<div style="border:1px solid var(--border); border-radius:12px; padding:14px 16px;">' +
              '<div style="font-size:12px; color:var(--muted); margin-bottom:10px;">1등 조합이 우리 추천 풀에 들었나 ' +
                '<span>· 이 시스템이 노리는 목표</span></div>' +
              '<div style="display:flex; align-items:baseline; justify-content:space-between; margin-bottom:6px;">' +
                '<span style="font-size:13.5px;">최근 추첨 (' + latest.round + '회)</span>' +
                '<b style="font-size:15px; color:' + (latest.in_pool ? 'var(--good)' : 'var(--text)') + ';">' +
                  (latest.in_pool ? '들어 있었음' : '없었음') + '</b>' +
              '</div>' +
              '<div style="display:flex; align-items:baseline; justify-content:space-between;">' +
                '<span style="font-size:13.5px;">누적 (' + (inc.start_round || '') + '회부터)</span>' +
                '<span><b style="font-family:var(--font-mono); font-size:17px;">' + (sm.in_pool || 0) + '</b>' +
                  '<span style="font-size:12px; color:var(--muted);"> / ' + (sm.weeks || 0) + '주</span></span>' +
              '</div>' +
              '<div style="margin-top:10px; padding-top:10px; border-top:1px dashed var(--border); ' +
                'font-size:12.5px; color:var(--text-2); line-height:1.7;">' +
                '아무렇게나 고를 때보다 꾸준히 많아야 지운 효과가 있다는 뜻입니다.' + methods +
              '</div>' +
            '</div>';
        }

        // [성적표 통합 2026-08-06]
        // 기존에는 '무작위 기대 대비 배수'(성적표 카드)와 '실제 구매자 대비 배수'(비교 카드)가
        // 따로 있어 비슷한 배수가 여러 개 떠 헷갈렸다. 실측상 그 둘은 사실상 같은 값이다
        // (실제 구매자 100장당 2.38개 vs 이론 무작위 2.38개). 그래서 어려운 '무작위 기대'라는
        // 말을 없애고 '실제로 산 사람들' 하나로 통일하고, 카드도 하나로 합쳤다.
        // 단위도 '배' 대신 '100장에 몇 개'를 앞세운다(사용자 피드백: "말이 너무 어렵다").
        function displayScorecard(vr, inc) {
            vr = vr || {};
            const wrap = document.getElementById('scoreBody');
            if (!vr.available || !vr.rounds || !vr.rounds.length) {
                setState('scoreBody', 'empty', '아직 결과를 맞춰본 회차가 없습니다. 새 회차 발표 후 자동으로 채워집니다.');
                return;
            }
            const s = vr.summary || {};
            const v = vr.verdict || {};
            const last = vr.rounds[0];
            // 항상 '마지막 회차 기준'임을 부제에 못박는다(어느 회차까지 반영됐는지가 첫 궁금증이다).
            document.getElementById('scoreSub').textContent =
                (vr.latest_round ? vr.latest_round + '회까지 · ' : '') +
                (s.rounds || 0) + '개 회차 · 우리 예측 ' + (s.our_tickets || 0).toLocaleString() + '장' +
                ' · 판매 마감 전 발행분' +
                (vr.excluded_predictions ? ' · 마감 후/시각 불명 ' + vr.excluded_predictions + '장 제외' : '');

            // 두 줄 비교 블록 (이번 회차 / 전체 공통 모양)
            function block(title, note, realV, ourV, ratio) {
                const win = ourV > realV;
                let verdictLine;
                if (ratio == null) {
                    verdictLine = '비교 불가';
                } else if (win) {
                    verdictLine = '우리가 ' + ratio + '배 더 맞았습니다';
                } else if (ourV === realV) {
                    verdictLine = '똑같았습니다';
                } else {
                    verdictLine = '우리가 더 적게 맞았습니다 (' + ratio + '배)';
                }
                return '' +
                '<div style="border:1px solid var(--border); border-radius:12px; padding:14px 16px;">' +
                  '<div style="font-size:12px; color:var(--muted); margin-bottom:10px;">' + title +
                    (note ? ' <span>· ' + note + '</span>' : '') + '</div>' +
                  '<div style="display:flex; align-items:baseline; justify-content:space-between; margin-bottom:6px;">' +
                    '<span style="font-size:13.5px;">실제로 산 사람들</span>' +
                    '<span><b style="font-family:var(--font-mono); font-size:19px;">' + realV + '</b>' +
                      '<span style="font-size:12px; color:var(--muted);">개 / 100장</span></span>' +
                  '</div>' +
                  '<div style="display:flex; align-items:baseline; justify-content:space-between;">' +
                    '<span style="font-size:13.5px;">우리 예측</span>' +
                    '<span><b style="font-family:var(--font-mono); font-size:19px; color:' +
                      (win ? 'var(--good)' : 'var(--text)') + ';">' + ourV + '</b>' +
                      '<span style="font-size:12px; color:var(--muted);">개 / 100장</span></span>' +
                  '</div>' +
                  '<div style="margin-top:10px; padding-top:10px; border-top:1px dashed var(--border); ' +
                    'font-size:13px; color:' + (win ? 'var(--good)' : 'var(--text-2)') + ';">' +
                    verdictLine +
                  '</div>' +
                '</div>';
            }

            // [2026-08-08] 방금 추첨된 회차는 우리 대조가 먼저 끝나고 전국 공식 집계가 뒤따른다.
            // 그 회차를 숨기면 성적표가 지난 회차에 멈춘 것처럼 보이므로, 비교 없이 우리 성적만 먼저 띄운다.
            function pendingBlock(r) {
                return '' +
                '<div style="border:1px dashed var(--border); border-radius:12px; padding:14px 16px;">' +
                  '<div style="font-size:12px; color:var(--muted); margin-bottom:10px;">최근 추첨 (' + r.round + '회) ' +
                    '<span>· 우리 ' + r.our_tickets.toLocaleString() + '장</span></div>' +
                  '<div style="display:flex; align-items:baseline; justify-content:space-between; margin-bottom:6px;">' +
                    '<span style="font-size:13.5px;">우리 예측</span>' +
                    '<span><b style="font-family:var(--font-mono); font-size:19px;">' + r.our_per100 + '</b>' +
                      '<span style="font-size:12px; color:var(--muted);">개 / 100장</span></span>' +
                  '</div>' +
                  '<div style="margin-top:10px; padding-top:10px; border-top:1px dashed var(--border); ' +
                    'font-size:13px; color:var(--text-2);">3개 이상 맞은 것 ' + r.our_hits + '건. ' +
                    '전국 판매량·당첨자 수 공식 집계가 들어오면 비교가 표시됩니다.</div>' +
                '</div>';
            }

            let html = '<div class="score-grid">' + inclusionBlock(inc);
            if (last.pending) {
                html += pendingBlock(last);
            } else {
                html += block('최근 추첨 (' + last.round + '회)', '우리 ' + last.our_tickets.toLocaleString() + '장',
                              last.real_per100, last.our_per100, last.ratio);
            }
            html += block('전체 합계', (s.rounds || 0) + '개 회차 · 우리 ' + (s.our_tickets || 0).toLocaleString() + '장',
                          s.real_per100, s.our_per100, s.ratio) + '</div>';

            const verdictHtml = '<b>실제 구매자와 비교한 과거 기록입니다.</b> ' +
                '구매자가 고른 번호의 분포는 균등 무작위와 다를 수 있습니다. ' +
                '이 비교만으로 미래 예측력이 높아졌다고 판단할 수 없습니다.';
            html += '<div style="padding:12px 14px; border-radius:10px; background:rgba(127,127,127,.10); ' +
                'font-size:13px; line-height:1.75; margin-bottom:14px;">' + verdictHtml + '</div>';

            // 회차별 표
            let rows = '';
            vr.rounds.forEach(r => {
                const win = !r.pending && r.our_per100 > r.real_per100;
                rows += '<tr>' +
                    '<td style="white-space:nowrap;">' + r.round + '</td>' +
                    '<td style="text-align:right; font-family:var(--font-mono); white-space:nowrap;' +
                      (r.pending ? ' color:var(--muted);">집계 중' : '">' + r.real_per100) + '</td>' +
                    '<td style="text-align:right; font-family:var(--font-mono); white-space:nowrap; color:' +
                      (win ? 'var(--good)' : 'var(--text)') + ';">' + r.our_per100 + '</td>' +
                    '<td style="text-align:right; font-family:var(--font-mono); white-space:nowrap; color:var(--muted);">' +
                      r.our_tickets.toLocaleString() + '</td></tr>';
            });
            html += '<details class="disc"><summary>회차별 기록 ' + vr.rounds.length + '개 보기</summary>' +
                '<table class="data-table compact"><thead><tr>' +
                '<th style="white-space:nowrap;">회차</th>' +
                '<th style="text-align:right; white-space:nowrap;">산 사람들</th>' +
                '<th style="text-align:right; white-space:nowrap;">우리</th>' +
                '<th style="text-align:right; white-space:nowrap;">우리 장수</th>' +
                '</tr></thead><tbody>' + rows + '</tbody></table></details>' +
                '<div style="margin-top:10px; font-size:12px; color:var(--muted); line-height:1.6;">' +
                '숫자는 모두 "100장 샀을 때 3개 이상 맞은 개수"입니다. ' +
                '이 숫자는 어떤 번호를 사도 평균 2.38개라 회차마다 운에 따라 크게 출렁입니다. ' +
                '이 시스템의 목표는 위의 "1등 조합이 우리 추천 풀에 들었나"입니다.</div>';

            // 자세한 설명은 접어둔다 (기본 화면은 간결하게)
            // 예시로 드는 회차는 '비교가 가능한 가장 최근 회차'다(집계 대기 회차는 상대 숫자가 없다).
            const ex = vr.rounds.find(r => !r.pending) || last;
            html += '<details style="margin-top:14px;"><summary style="cursor:pointer; font-size:12.5px; color:var(--text-2);">' +
                '이 숫자가 어떻게 나왔나</summary>' +
                '<div style="font-size:12.5px; color:var(--text-2); line-height:1.8; padding-top:10px;">' +
                (ex.pending ? '' :
                '<b>실제로 산 사람들</b>: ' + ex.round + '회에 전국에서 <b>' + ex.real_games.toLocaleString() + '장</b>이 ' +
                '팔렸고, 그중 3개 이상 맞은 게 <b>' + ex.real_wins.toLocaleString() + '건</b>이었습니다(동행복권 공식 발표). ' +
                '100장으로 환산하면 <b>' + ex.real_per100 + '개</b>입니다.<br>') +
                '<b>우리 예측</b>: ' + ex.round + '회에 <b>' + ex.our_tickets.toLocaleString() + '장</b>을 냈고 ' +
                '3개 이상이 <b>' + ex.our_hits + '건</b>이었습니다. 100장으로 환산하면 <b>' + ex.our_per100 + '개</b>입니다.<br><br>' +
                '방금 추첨된 회차는 우리 대조가 먼저 끝나고, 전국 판매량·당첨자 수 공식 집계가 조금 뒤에 들어옵니다. ' +
                '그동안은 그 회차를 "집계 중"으로 표시합니다.<br><br>' +
                '수백만 명이 제각기 다른 번호를 사기 때문에, 실제 구매자들의 성적은 ' +
                '아무 번호나 찍었을 때와 거의 같습니다. 그래서 이 비교는 곧 ' +
                '"아무 번호나 사는 것보다 나은가"를 뜻합니다.<br><br>' +
                '집계는 <b>1232회(2026-07-04) 서버 자동 발행 시작</b> 이후만 합니다. ' +
                '그 이전 기록은 지금과 다른 방식으로 만들어져 제외했습니다.<br>' +
                '이 시스템은 역대 1등에서 드물었던 모습을 뺀 후보에서 조합을 고릅니다. ' +
                '위 숫자는 실제 기록이며, 앞으로의 당첨을 보장하거나 예측하지 않습니다.' +
                '</div></details>';

            wrap.innerHTML = html;
        }

        // [지속학습 가시화 2026-07-04] 회차별 실측 best-match 추이 패널.
        // weekly_performance 실측 기록(성능 주장 아님) + 무작위 기대(초기하 정확값) 병기.
        function displayTrend(tr) {
            tr = tr || {};
            const wrap = document.getElementById('trendChart');
            const rows = tr.per_round || [];
            if (!tr.rounds_checked || !rows.length) {
                setState('trendChart', 'empty', '대조 완료된 회차가 아직 없습니다. 새 회차 발표 후 자동 누적됩니다.');
                return;
            }
            document.getElementById('trendSub').textContent =
                '최근 ' + tr.rounds_checked + '회 실측 · 막대는 최고 일치 개수, 초록은 5등 이상';
            let bars = '';
            // 회차 글자가 겹치지 않게 최신 회차부터 몇 칸씩 건너 적는다.
            const step = Math.ceil(rows.length * 38 / (wrap.clientWidth || 320));
            rows.forEach((r, i) => {
                const h = Math.max((r.best_match / 6) * 100, 4);
                const hit = r.best_rank >= 1 && r.best_rank <= 5;
                bars += '<div class="bar-col"><div class="bar ' + (hit ? 'hi' : '') + '" style="height:' + h + '%">' +
                    '<span class="bar-v">' + r.best_match + '</span></div>' +
                    '<span class="bar-l">' + ((rows.length - 1 - i) % step ? '' : r.round) + '</span></div>';
            });
            // [2026-08-06] 기존에는 우리 값만 초록 굵게 칠했는데, 바로 옆 '무작위 기대'도 같은
            // 100.0%인 경우가 있어(회차당 400장 이상 내면 5등 1건은 거의 확실) 우위가 0인데도
            // 성과처럼 보였다. 두 값을 비교해 실제로 앞설 때만 초록으로 칠한다.
            const _ours = tr.rank_hit_rate * 100, _rand = tr.random_expect * 100;
            const _oursColor = (_ours > _rand + 0.05) ? 'var(--good)' : 'var(--text)';
            wrap.innerHTML = '<div class="bar-chart">' + bars + '</div>' +
                '<div style="display:flex; gap:16px; margin-top:8px; font-size:12px; color:var(--text-2); flex-wrap:wrap;">' +
                '<span>등수적중(5등+) <b style="font-family:var(--font-mono);color:' + _oursColor + ';">' +
                tr.rank_hit_rounds + '/' + tr.rounds_checked + '회 (' + _ours.toFixed(1) + '%)</b></span>' +
                '<span>무작위 기대 <b style="font-family:var(--font-mono);color:var(--text);">' + _rand.toFixed(1) + '%</b></span>' +
                '<span>회차별 최고 일치 평균 <b style="font-family:var(--font-mono);color:var(--text);">' + tr.avg_best_match.toFixed(2) + '개</b></span>' +
                '</div>' +
                '<div style="margin-top:8px; font-size:12px; color:var(--muted); line-height:1.6;">' +
                '한 회차에 400장 이상 내면 5등 1건 정도는 거의 확실히 나옵니다. ' +
                '위 비율은 성과 지표가 아니라 실측 기록이며, 옆의 무작위 기대와 비교해서 보셔야 합니다.</div>';
        }

        function displayBacktestPerformance(bt) {
            const grid = document.getElementById('backtestGrid');
            bt = bt || {};
            const models = Object.values(bt.model_performance || {});
            if (!bt.total_predictions && !models.length) {
                // [HF 배포 2026-07-04] 데이터 없으면 안내문 대신 카드 자체를 숨긴다.
                const _c = document.getElementById('backtestCard');
                if (_c) _c.style.display = 'none';
                return;
            }
            const avgMatches = models.map(m => m.avg_matches || 0);
            const bestAvg = avgMatches.length ? Math.max.apply(null, avgMatches) : (bt.average_matches || 0);
            const totalPred = bt.total_predictions || models.reduce((a, m) => a + (m.total_predictions || 0), 0);
            const acc3 = models.length ? models.reduce((a, m) => a + (m.accuracy_3plus || 0), 0) / models.length : 0;
            const cells = [
                { v: bt.test_period || 'N/A', l: '테스트 기간' },
                { v: (bt.average_matches != null ? bt.average_matches : bestAvg).toFixed(3), l: '평균 일치' },
                { v: totalPred.toLocaleString(), l: '총 예측 수' },
                { v: acc3.toFixed(1) + '%', l: '3+ 정확도' }
            ];
            grid.innerHTML = '<div class="stat-row">' +
                cells.map(c => '<div class="stat-cell"><div class="v">' + c.v + '</div><div class="l">' + c.l + '</div></div>').join('') +
                '</div>';
            // 주의: 과거 여기서 보여주던 "풀 8.14M->304K 감소율(filter_performance)"은
            // 실제 예측에 미사용인 구(舊) 16필터 추정값이라 제거함. 실제 사용 풀(극단성 풀)
            // 지표는 상단 KPI(/api/extremeness-pool)에서 정직하게 표시한다.
        }

        function displayBasicStats(stats) {
            stats = stats || {};
            const grid = document.getElementById('basicStatsGrid');
            const cells = [
                { v: stats.total_predictions || 0, l: '총 예측' },
                { v: stats.total_rounds || 0, l: '분석 회차' },
                { v: stats.avg_predictions_per_round ? stats.avg_predictions_per_round.toFixed(1) : '0', l: '회차당 평균' },
                { v: stats.total_wins || 0, l: '총 당첨' }
            ];
            grid.innerHTML = '<div class="stat-row">' +
                cells.map(c => '<div class="stat-cell"><div class="v">' + c.v + '</div><div class="l">' + c.l + '</div></div>').join('') +
                '</div>';
        }

        // 맞춘 개수 분포 차트 (백테스트 우선, 없으면 stats)
        function displayDistribution(stats, backtest) {
            const wrap = document.getElementById('distChart');
            let dist = {};
            // [2026-08-06 라벨 반전 수정] 기존에는 백테스트 시뮬레이션을 '실측 데이터'로,
            // 실제 발행분을 당첨번호와 대조한 라이브 기록을 '추정'으로 표기했다(정확히 반대).
            // 우선순위도 바로잡는다: 라이브 대조 기록이 있으면 그것을 먼저 보여준다.
            let srcLabel = '';
            if (stats && stats.match_distribution &&
                Object.values(stats.match_distribution).some(v => v > 0)) {
                dist = stats.match_distribution;
                srcLabel = '라이브 실측 (발행분 x 실제 당첨번호 대조)';
            } else if (backtest && backtest.model_performance) {
                for (const k in backtest.model_performance) {
                    const md = backtest.model_performance[k].match_distribution;
                    if (md) { for (let i = 0; i <= 6; i++) dist[i] = (dist[i] || 0) + (md['match_' + i] || 0); }
                }
                srcLabel = '백테스트 시뮬레이션 (과거 회차 재현)';
            }
            const total = Object.values(dist).reduce((a, b) => a + b, 0);
            if (!total) {
                // [HF 배포 2026-07-04] 분포 데이터(백테) 없으면 카드 숨김.
                const _c = document.getElementById('distCard');
                if (_c) _c.style.display = 'none';
                return;
            }

            const counts = [];
            for (let i = 0; i <= 6; i++) counts.push(dist[i] || 0);
            const maxC = Math.max.apply(null, counts) || 1;
            const avg = (counts.reduce((s, c, i) => s + c * i, 0) / total).toFixed(2);
            const threePlus = counts.slice(3).reduce((a, b) => a + b, 0);

            let bars = '';
            counts.forEach((c, i) => {
                const h = (c / maxC) * 100;
                bars += '<div class="bar-col"><div class="bar ' + (i >= 3 ? 'hi' : '') + '" style="height:' + h + '%">' +
                    '<span class="bar-v">' + c + '</span></div><span class="bar-l">' + i + '개</span></div>';
            });
            wrap.innerHTML = '<div class="bar-chart">' + bars + '</div>' +
                '<div style="display:flex; gap:16px; margin-top:8px; font-size:12px; color:var(--text-2); flex-wrap:wrap;">' +
                '<span>평균 <b style="font-family:var(--font-mono);color:var(--text);">' + avg + '</b></span>' +
                '<span>3개+ <b style="font-family:var(--font-mono);color:var(--good);">' + threePlus + '</b></span>' +
                '<span style="color:var(--muted);">' + srcLabel + '</span></div>';
        }

        // Optuna 최적화 상태/이력
        async function loadOptimizerStatus() {
            const [st, hi] = await Promise.all([
                fetchJson('/api/optimizer-status'),
                fetchJson('/api/optimizer-history')
            ]);
            const stData = st.ok ? st.data : { running: false };
            const hiData = hi.ok && Array.isArray(hi.data) ? hi.data : [];
            // [HF 배포 2026-07-04] 최적화가 한 번도 안 돈 환경(HF 배치)에선 자동튜닝 카드를 숨긴다.
            // 근거: 이 백그라운드 최적화는 walk-forward no-op으로 확인됐고 상주(--24h) 전용이라
            // HF에선 원래 안 돈다 -> 빈 0/0/N-A 카드 대신 숨겨 정직하게 처리.
            if (!stData.running && !(stData.total_trials > 0) && hiData.length === 0) {
                const _c = document.getElementById('optimizerCard');
                if (_c) _c.style.display = 'none';
                return;
            }
            displayOptimizerStatus(stData);
            displayOptimizerHistory(hiData);
        }

        function displayOptimizerStatus(status) {
            status = status || {};
            const grid = document.getElementById('optimizerStatusGrid');
            const running = !!status.running;
            let remain = 'N/A';
            if (status.remaining_minutes > 0) {
                const h = Math.floor(status.remaining_minutes / 60), m = Math.floor(status.remaining_minutes % 60);
                remain = h > 0 ? (h + '시간 ' + m + '분') : (m + '분');
            }
            grid.innerHTML =
                '<div style="display:flex; align-items:center; gap:8px; margin-bottom:12px;">' +
                '<span class="status-dot" style="background:' + (running ? 'var(--good)' : 'var(--muted)') + '"></span>' +
                '<b style="color:' + (running ? 'var(--good)' : 'var(--muted)') + ';font-size:14px;">' + (running ? '최적화 작동 중' : '대기 중') + '</b></div>' +
                '<div style="display:grid; grid-template-columns:1fr 1fr; gap:10px;">' +
                kpiMini(status.total_trials || 0, '누적 시도(회)') +
                kpiMini(status.total_runs || 0, '완료(회)') +
                kpiMini((status.best_score != null ? status.best_score.toFixed(3) : 'N/A'), '최고 점수(0~1)') +
                kpiMini(remain, '다음 실행까지') +
                '</div>' +
                (status.best_params ? '<div style="margin-top:11px; font-size:12px; color:var(--text-2);">필터 기준값 ' +
                    (status.best_params.threshold != null ? status.best_params.threshold.toFixed(2) + '%' : 'N/A') + ' · ML우회 ' +
                    (status.best_params.ml_bypass || 'N/A') + '개</div>' : '');
        }
        function kpiMini(v, l) {
            return '<div style="background:var(--elev-2);border:1px solid var(--border);border-radius:var(--r-sm);padding:11px;text-align:center;">' +
                '<div style="font:700 18px/1 var(--font-mono);color:var(--text);">' + v + '</div>' +
                '<div style="font-size:12px;color:var(--muted);margin-top:5px;">' + l + '</div></div>';
        }

        function displayOptimizerHistory(history) {
            const t = document.getElementById('optimizerHistoryTable');
            if (!history || !history.length) {
                // [HF 배포 2026-07-04] 이력 없으면 안내문 대신 비운다(이 백그라운드 최적화는
                // walk-forward no-op으로 확인됐고 상주(--24h) 전용이라 HF 배치엔 원래 없음).
                t.innerHTML = '';
                return;
            }
            let rows = '';
            history.forEach(it => {
                rows += '<tr><td>' + escapeHtml(new Date(it.date).toLocaleString('ko-KR')) + '</td>' +
                    '<td style="text-align:center;">' + (it.trials != null ? it.trials : '-') + '</td>' +
                    '<td style="text-align:center;font-family:var(--font-mono);">' + (it.threshold != null ? it.threshold.toFixed(2) : '-') + '</td>' +
                    '<td style="text-align:center;font-family:var(--font-mono);">' + (it.score != null ? it.score.toFixed(3) : '-') + '</td>' +
                    '<td style="text-align:center;font-family:var(--font-mono);">' + (it.avg_matches != null ? it.avg_matches.toFixed(3) : '-') + '</td></tr>';
            });
            t.innerHTML = '<table class="data-table"><thead><tr><th>날짜</th><th style="text-align:center;">시도(회)</th>' +
                '<th style="text-align:center;">필터기준값</th><th style="text-align:center;">점수</th><th style="text-align:center;">평균맞은개수</th>' +
                '</tr></thead><tbody>' + rows + '</tbody></table>';
        }

        // ===== 새 예측 생성 (AI-네이티브 로딩) =====
        // [2026-08-06] 실제 실행 경로와 맞췄다. 기존 문구는 '8.14M → ~304K'라고 했는데
        // 같은 화면의 지표는 '150만'을 표시해 서로 모순이었고(304K는 지금 쓰지 않는 옛 필터 값),
        // 이 버튼 경로에서는 ML/몬테카를로 단계도 실행되지 않는다.
        const GEN_STEPS = [
            '전체 조합 8,145,060개 확인',
            '역대 1등에서 드물었던 모습 제외',
            '남은 조합으로 후보 구성',
            '이미 발행한 번호와 겹치지 않게 선별',
            '최종 세트 정리 중'
        ];
        function startGenSkeleton() {
            const content = document.getElementById('predictionsContent');
            let cards = '';
            for (let i = 0; i < 5; i++) cards += '<div class="skel"></div>';
            content.innerHTML = '<div class="gen-status" id="genStatus"></div><div class="skel-grid">' + cards + '</div>';
            let idx = 0;
            const el = document.getElementById('genStatus');
            const tick = () => {
                if (!el) return;
                el.innerHTML = '<span class="seq">[' + (idx + 1) + '/' + GEN_STEPS.length + ']</span> ' + GEN_STEPS[idx % GEN_STEPS.length];
                idx++;
            };
            tick();
            genStatusTimer = setInterval(tick, 1400);
        }
        function stopGenSkeleton() { if (genStatusTimer) { clearInterval(genStatusTimer); genStatusTimer = null; } }

        async function generateNewPredictions(btn) {
            btn = btn || document.getElementById('genBtn');
            const original = btn.textContent;
            btn.disabled = true; btn.textContent = '생성 중...';
            setStatus('load', '새 예측 생성 중');
            startGenSkeleton();
            const asked = weekRequest;
            const fail = (title, msg) => {
                stopGenSkeleton();
                toast(title, msg, 'err');
                if (asked !== weekRequest) return;  // 만드는 사이 다른 회차를 열었으면 그 화면은 두고 알리기만 한다.
                setStatus('error', '생성 실패');
                setState('predictionsContent', 'error', msg);
            };
            try {
                const res = await fetch('/api/generate-predictions', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' }
                });
                let result = null;
                try { result = await res.json(); } catch (e) {}
                if (res.status === 409) {
                    // [2026-09-27] 판매 마감 뒤(당첨번호 반영 전)에는 만들지 않는다. 보던 화면은 그대로 둔다.
                    const why = (result && result.error) || '판매가 마감됐습니다.';
                    stopGenSkeleton();
                    toast('지금은 새 예측을 만들지 않습니다', why, 'warn');
                    if (document.getElementById('roundSelect').value) await loadWeekData();
                    else {  // 회차 목록을 받지 못한 화면에서 눌렀다.
                        setStatus('error', '회차 데이터 없음');
                        setState('predictionsContent', 'empty', why);
                    }
                    return;
                }
                if (!res.ok) {
                    let msg = '서버 오류가 발생했습니다.';
                    if (result && result.error) msg = result.error;
                    else if (res.status === 429) msg = '요청 한도 초과. 잠시 후 다시 시도해주세요.';
                    else if (res.status === 500) msg = '서버 내부 오류가 발생했습니다.';
                    fail('예측 생성 실패', msg);
                    return;
                }
                if (result && result.success) {
                    stopGenSkeleton();
                    toast(result.round + '회차 예측 생성 완료', '5세트가 새로 생성되었습니다.', 'ok');
                    if (!allRounds.includes(result.round)) setRounds([result.round, ...allRounds]);  // 그 회차의 첫 예측
                    document.getElementById('roundSelect').value = result.round;
                    if (await loadWeekData()) highlightNewPredictions();
                } else {
                    fail('예측 생성 실패', (result && result.error) || '알 수 없는 오류가 발생했습니다.');
                }
            } catch (e) {
                fail('오류 발생', e.message || '네트워크 오류');
            } finally {
                btn.disabled = false; btn.textContent = original;
            }
        }

        function highlightNewPredictions() {
            [...document.querySelectorAll('.pred-card')].slice(0, 5).forEach((card, idx) => {
                setTimeout(() => {
                    card.style.transition = 'all .5s';
                    card.style.boxShadow = '0 0 0 2px var(--good), var(--shadow-2)';
                    setTimeout(() => { card.style.boxShadow = ''; }, 1800);
                }, idx * 90);
            });
        }
    </script>
</body>
</html>
"""

# Flask 라우트 - 항상 새로운 인스턴스 생성
def get_dashboard():
    """매번 새로운 대시보드 인스턴스 반환"""
    return EnhancedLottoDashboard()

# dashboard = get_dashboard()  # 초기 인스턴스 - 캐싱 방지를 위해 비활성화 (각 API 호출마다 새 인스턴스 생성)

@app.route('/')
def index():
    """메인 페이지"""
    return render_template_string(HTML_TEMPLATE_V2)

@app.route('/api/rounds')
def get_rounds():
    """회차 목록 API"""
    # 최신 데이터를 위해 새 인스턴스 생성
    fresh_dashboard = EnhancedLottoDashboard()
    try:
        return jsonify(fresh_dashboard.get_all_rounds())
    except sqlite3.Error:
        logging.exception("[API] 회차 목록 조회 실패")
        return jsonify({'error': '회차 목록을 읽지 못했습니다. 잠시 뒤 다시 시도해 주세요.'}), 500

@app.route('/api/predictions/<int:round_num>')
def get_predictions(round_num):
    """특정 회차 예측 API"""
    # 최신 데이터를 위해 새 인스턴스 생성
    fresh_dashboard = EnhancedLottoDashboard()
    data = fresh_dashboard.get_predictions_by_round(round_num)
    return jsonify(data)

@app.route('/api/week-predictions/<int:round_num>')
def get_week_predictions(round_num):
    """특정 회차 전 일주일간 예측 API"""
    # 최신 데이터를 위해 새 인스턴스 생성
    fresh_dashboard = EnhancedLottoDashboard()
    data = fresh_dashboard.get_week_predictions(round_num)
    return jsonify(data)

@app.route('/api/stats')
def get_stats():
    """전체 통계 API"""
    # 최신 데이터를 위해 새 인스턴스 생성
    fresh_dashboard = EnhancedLottoDashboard()
    stats = fresh_dashboard.get_statistics()
    return jsonify(stats)

@app.route('/api/honest-scorecard')
def get_honest_scorecard():
    """정직 성적표 API: 실제 발행분 x 실제 당첨번호 대조 결과 + 무작위 기대치.

    NOTE (2026-08-06): 화면 성적표는 /api/vs-real-buyers 하나로 통합됐다(같은 값을 두 기준으로
    보여주니 헷갈린다는 피드백). 이 엔드포인트는 4개 이상 일치 건수·신뢰구간 등 화면에 없는
    수치를 그대로 확인할 수 있어 점검용으로 남긴다. 화면 렌더는 이 API를 호출하지 않는다.
    """
    fresh_dashboard = EnhancedLottoDashboard()
    return jsonify(fresh_dashboard.get_honest_scorecard())

@app.route('/api/vs-real-buyers')
def get_vs_real_buyers():
    """실제 구매자 비교 API: 동행복권 공식 통계(총 판매 게임 수 + 등수별 당첨자 수) 대비 우리 성적.

    '100장당 3개 이상 몇 건'이라는 같은 단위로 환산해 직접 비교한다.
    """
    fresh_dashboard = EnhancedLottoDashboard()
    return jsonify(fresh_dashboard.get_real_buyer_comparison())

@app.route('/api/pool-inclusion')
@limiter.limit("300 per hour")
def get_pool_inclusion():
    """[2026-09-27] 전략의 1차 성적: 회차마다 1등 조합이 당시 추천 풀에 들어 있었는지.

    '3개 이상 맞은 장수'는 어떤 번호를 사도 평균이 한 장당 2.383%로 같아 전략 효과를 재지 못한다.
    이 시스템이 노리는 것은 1등 조합이 풀 안에 남는 것이므로 이것을 따로 보여준다.
    기록은 이번 주 결과 보고(src/automation/weekly_report.py)가 회차마다 남긴다.
    """
    from src.automation.weekly_report import INCLUSION_START_ROUND, inclusion_summary, load_inclusion
    data = load_inclusion()
    rows = []
    for key, value in data.get('rounds', {}).items():
        if isinstance(value, dict) and 'in_pool' in value:
            rows.append({'round': int(key), 'in_pool': bool(value['in_pool']),
                         'pool_size': value.get('pool_size'), 'pool_fraction': value.get('pool_fraction')})
    rows.sort(key=lambda r: r['round'], reverse=True)
    return jsonify({'available': bool(rows), 'rounds': rows, 'summary': inclusion_summary(data),
                    'start_round': INCLUSION_START_ROUND})

@app.route('/api/draw-watch-status')
@limiter.exempt  # 화면이 1분마다 묻는 가벼운 상태(메모리 값)라 요청 제한에서 뺀다
def get_draw_watch_status():
    """[2026-09-27] 추첨 감시 상태: 다음 추첨 시각, 확인 중 여부, 마지막 반영 결과. 토큰 값은 내보내지 않는다."""
    from src.automation.draw_clock import draw_at, latest_round_info
    from src.automation.draw_watcher import watcher_status
    status = watcher_status()
    last = status.pop('last_result', None) or {}
    if last:
        status['last_result'] = {
            'round': last.get('round'),
            'dispatch': (last.get('dispatch') or {}).get('status'),
            'stats': last.get('stats'),
            'in_pool': (last.get('inclusion') or {}).get('in_pool'),
            'error': last.get('error'),
        }
    if 'target_round' not in status:
        try:
            last_round, last_date = latest_round_info()
            if last_round:
                status['last_round'] = last_round
                status['target_round'] = last_round + 1
                status['draw_at'] = draw_at(last_round + 1, last_round, last_date).isoformat(timespec='minutes')
        except (OSError, ValueError, sqlite3.Error):
            pass
    return jsonify(status)

@app.route('/api/filter-criteria')
def get_filter_criteria():
    """구 16필터 참고 배지용 기준값. 현재 역사패턴 정책과 구분한다.

    하드코딩 드리프트 방지: 서버가 로드한 sum_range/consecutive 값을 그대로 내려준다.
    """
    try:
        fresh_dashboard = EnhancedLottoDashboard()
        fc = fresh_dashboard.filter_criteria or {}
        sr = fc.get('sum_range', {}) or {}
        cons = fc.get('consecutive', {}) or {}
        return jsonify({
            'scope': 'legacy_16_filters',
            'sum_min': sr.get('min_sum', 45),
            'sum_max': sr.get('max_sum', 235),
            'max_consecutive': cons.get('max_consecutive', 5),
        })
    except Exception as e:
        logging.warning(f"[Dashboard] 필터 기준값 조회 실패: {e}")
        return jsonify({'error': True})


def _historical_rule_description(rule, strategy=None):
    names = {
        'sum': '번호 합계', 'std_x10': '표준편차 × 10', 'max_gap': '최대 번호 간격',
        'range': '최대·최소 번호 차이', 'odd_count': '홀수 개수', 'low_count': '1~22 번호 개수',
        'ac_value': 'AC 값', 'prime_count': '소수 개수', 'distinct_last_digits': '끝자리 종류 수',
        'max_consecutive': '조합 안의 연속번호 길이', 'max_same_last_digit': '같은 끝자리 최대 개수',
        'max_section_occupancy': '한 구간에 몰린 번호 개수', 'digit_sum': '전체 자릿수 합',
        'max_multiple_count': '동일 배수 최대 개수', 'max_arithmetic_length': '등차수열 길이',
        'geometric_triples': '등비수열 세 번호 묶음 수', 'previous_overlap': '직전 회차와 겹치는 번호 수',
        'max_streak_extension': '번호의 연속 회차 출현 길이',
        'legacy_match_max': '과거 당첨번호와 최대 일치 개수',
        'legacy_odd_count': '홀수 개수', 'legacy_even_count': '짝수 개수',
        'legacy_consecutive_max': '조합 안의 연속번호 길이', 'legacy_min_gap': '최소 번호 간격',
        'legacy_sum': '번호 합계', 'legacy_same_last_digit_max': '같은 끝자리 최대 개수',
        'legacy_max_gap': '최대 번호 간격', 'legacy_section_max': '3개 구간 중 최대 번호 개수',
        'legacy_average': '번호 평균', 'legacy_arithmetic_max': '등차수열 길이',
        'legacy_geometric_max': '정수비 등비수열 길이', 'legacy_prime_count': '소수 개수',
        'legacy_digit_sum': '전체 자릿수 합', 'legacy_digit_sum_range': '번호별 자릿수 합의 범위',
        'legacy_std_dev': '번호 표준편차', 'legacy_variance': '번호 분산',
        'legacy_dispersion_min_gap': '최소 번호 간격', 'legacy_dispersion_max_gap': '최대 번호 간격',
        'legacy_avg_gap': '평균 번호 간격', 'legacy_outlier_count': '사분위 범위 밖 번호 개수',
        'legacy_quadrant_max': '4개 구간 중 최대 번호 개수', 'legacy_ac_value': 'AC 값',
    }
    names.update({f'legacy_fixed_step_{step}': f'간격 {step}인 등차수열 길이' for step in range(2, 45)})
    names.update({f'legacy_multiple_{base}': f'{base}의 배수 개수' for base in (2, 3, 4, 5)})
    names.update({
        f'legacy_ten_section_{section}': f'{1 + 10 * (section - 1)}~{min(10 * section, 45)} 번호 개수'
        for section in range(1, 6)
    })
    if rule.get('kind') in {'single', 'interaction', 'repeat'} and rule.get('clauses'):
        from src.core.occurrence_patterns import DESCRIPTIONS

        clauses = []
        for clause in rule['clauses']:
            feature = clause.get('feature', '패턴값')
            name = names.get(feature, DESCRIPTIONS.get(feature, feature))
            value = clause.get('threshold', '—')
            op = clause.get('op')
            if op == 'not_in':
                values = ', '.join(str(item) for item in clause.get('values', []))
                clauses.append(f"{name} 값이 과거 관측값 {{{values}}}에 없음")
            elif op == 'eq':
                clauses.append(f"{name} = {value}")
            else:
                relation = {'lt': '미만', 'gt': '초과', 'le': '이하', 'ge': '이상'}.get(op, f"조건 {op}")
                clauses.append(f"{name} {value} {relation}")
        description = ' 그리고 '.join(clauses)
        if rule['kind'] == 'repeat':
            length = int(rule.get('length', 1))
            if strategy == 'occurrence_exclusion':
                description += f" 상태가 직전 {length}회 연속이며 이번 회차에도 이어짐 ({length + 1}회째)"
            else:
                description += f" 상태가 {length}회 연속"
                if length > 1:
                    description += f" (직전 {length - 1}회가 같은 상태일 때)"
        occurrences = rule.get('training_occurrences')
        opportunities = rule.get('training_opportunities')
        if occurrences is not None and opportunities is not None:
            if opportunities:
                rate = 100.0 * occurrences / opportunities
                description += f" · 과거 해당 기회 {occurrences}/{opportunities}회 ({rate:.3f}%)"
            else:
                description += f" · 과거 해당 기회 {occurrences}/0회 (관측 기회 없음 · 발생률 미상)"
        if strategy == 'occurrence_exclusion' and rule.get('cutoff_percent') is not None:
            description += f" · 제외 기준 {rule['cutoff_percent']:g}%"
        return description
    if rule.get('feature') == 'interaction':
        return ' + '.join(_historical_rule_description(clause) for clause in rule.get('clauses', []))
    if rule.get('feature') == 'number_streak':
        numbers = ', '.join(str(number) for number in rule.get('forbidden_numbers', []))
        return f"연속 회차 출현 패턴 · 해당 번호 {numbers or '없음'}"
    relation = '이하' if rule.get('side') == 'low' else '이상'
    return f"{names.get(rule.get('feature'), '패턴값')} {rule.get('threshold', '—')} {relation}"


_pool_summary = (None, None)  # (풀 캐시 파일과 수정 시각, 집계)


def _read_pool_summary(root):
    """가장 최근 회차의 후보 풀이 무엇을 걸러냈는지. 풀을 만들 때 캐시에 적어 둔 집계만 읽는다(풀 재계산 없음)."""
    global _pool_summary
    import zipfile
    import numpy as np
    from src.core import rare_patterns
    from src.core.pool_prediction_factory import removes_rare_patterns

    def newest(path):
        # 추첨 직후에는 지난 회차 풀도 다시 만들므로 수정 시각보다 학습 회차를 먼저 본다.
        # 같은 회차를 다른 세기로 만든 것이 남아 있으면 지금 쓰는 세기의 것을 고른다.
        found = re.search(r'_(\d+)_(\d+)_w', path.name)
        round_number, limit = map(int, found.groups()) if found else (-1, -1)
        return round_number, rare and limit == rare_patterns.limit_at(round_number), path.stat().st_mtime
    try:
        rare = removes_rare_patterns()  # 되돌린 방식으로 돌 때 드문 모습 방식의 후보가 더 새것이어도 섞지 않는다.
        path = max((p for p in (root / 'cache').glob('extremeness_pool_*.npz') if ('_rare_' in p.name) == rare), key=newest)
        key = (str(path), path.stat().st_mtime_ns)
        if _pool_summary[0] != key:
            with np.load(path) as data:
                found = json.loads(str(data['diagnostics']))
            _pool_summary = (key, {
                'round': found['train_until'], 'total': found['total'], 'kept': found['keep'],
                'never_seen_removed': found['never_seen_removed'], 'patterns': found['patterns'],
                'uneven': found.get('uneven') or [], 'limit': found.get('limit'), 'lines': found.get('lines'),
            })
        return _pool_summary[1]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None  # 풀이 아직 없거나 집계를 적기 전의 캐시다.


def _read_historical_filter_status():
    """Read published policy/counts and the local latest round; never learn or write."""
    from collections import Counter
    from src.core import rare_patterns
    from src.core.pool_prediction_factory import get_pool_mode
    from src.core.historical_filter_policy import HistoricalFilterPolicy

    root = Path(app.config.get('HISTORICAL_STATUS_ROOT', Path(__file__).resolve().parents[2]))
    status = {'available': False, 'mode': get_pool_mode(), 'latest_round': None, 'stale': None}
    if status['mode'] == 'score':
        pool = _read_pool_summary(root)  # 모습마다의 선은 표를 열 때 따로 준다. 여기서는 선이 있는 모습의 수만 알린다.
        status['removed'] = pool and {**pool, 'lines': pool['lines'] and sum(bool(line['cuts']) for line in pool['lines']),
                                      'never': pool['limit'] == rare_patterns.NEVER}
    configured = None
    try:
        configured = HistoricalFilterPolicy(
            None, config_path=root / 'configs' / 'historical_filter_policy.yaml',
            cache_dir=root / 'cache' / 'historical_filters',
        )._config()  # Read and validate settings only; never learn or build a pool.
        status.update({
            'configured_strategy': configured['strategy'],
            'configured_cutoff_percent': configured['occurrence-cutoff-percent'],
            'configured_family_overrides': configured['occurrence-family-overrides'],
        })
    except (OSError, ValueError, TypeError, KeyError) as exc:
        status['configuration_error'] = str(exc)
    db_path = root / 'data' / 'lotto_numbers.db'
    if db_path.is_file():
        try:
            conn = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True)
            try:
                status['latest_round'] = conn.execute('SELECT MAX(round) FROM lotto_numbers').fetchone()[0]
            finally:
                conn.close()
        except sqlite3.Error:
            pass
    policy_path = root / 'cache' / 'historical_filters' / 'latest.json'
    if not policy_path.is_file():
        return {**status, 'reason': 'not_built'}
    try:
        policy = json.loads(policy_path.read_text(encoding='utf-8'))
        cutoff = int(policy['train_until'])
        fingerprint = str(policy['fingerprint'])
        rules = policy.get('rules', [])
        strategy = policy.get('strategy', 'screened_rarity')
        empirical = strategy == 'occurrence_exclusion'
        active_rules = [rule for rule in rules if not empirical or rule.get('active_for_prediction', False)]
        inactive_rules = [rule for rule in rules if empirical and not rule.get('active_for_prediction', False)]
        candidates = policy.get('candidates', [])
        reasons = Counter(
            item.get('reason', 'not_selected') for item in candidates
            if item.get('status') not in {'active', 'selected'}
        )
        labels = {
            'insufficient_observed_context': '관측 회차 부족',
            'no_useful_rare_training_tail': '유용한 희귀 범위 없음',
            'insufficient_conditional_evidence': '연속 출현 근거 부족',
            'per_filter_loss_budget': '개별 필터 손실 한도 초과',
            'validation_loss_budget': '검증 손실 한도 초과',
            'validation_removal_not_useful': '검증 대비 제거 효과 부족',
            'redundant_or_too_small': '기존 규칙과 중복 또는 제거량 부족',
            'marginal_loss_not_useful': '추가 제거 효과 부족',
            'combined_loss_budget': '전체 필터 손실 한도 초과',
            'holm_validation_failed': '다중 비교 검증 미통과',
            'training_loss_budget': '학습 손실 한도 초과',
            'too_little_reference_removal': '참고 표본 제거량 부족',
            'training_removal_not_useful': '학습 대비 제거 효과 부족',
            'duplicate_observed_masks': '같은 결과의 중복 패턴',
            'not_in_training_shortlist': '추가 검증 후보 한도',
        }
        combined = policy.get('combined', {})
        discovery = policy.get('discovery', {})
        search = policy.get('search', {}) if policy.get('strategy') == 'joint_occurrence' else None
        if search is not None:
            discovery = {
                'generated_pairs': search.get('interaction_pairs_examined', 0),
                'training_shortlist': search.get('interaction_shortlist', 0),
            }
            if policy.get('status') == 'no_validated_advantage':
                labels['not_selected'] = '공동 설정의 검증 기준 미통과'
        reasons.update(discovery.get('training_rejection_counts', {}))
        configuration_changed = bool(status.get('configuration_error'))
        if configured is not None:
            configuration_changed = (
                strategy != configured['strategy']
                or bool(policy.get('configuration') and policy['configuration'] != configured)
            )
        round_stale = cutoff != status['latest_round'] if status['latest_round'] is not None else None
        status.update({
            'available': True,
            'train_until': cutoff,
            'stale': True if configuration_changed else round_stale,
            'configuration_changed': configuration_changed,
            'policy_status': policy.get('status'),
            'policy_strategy': strategy,
            'policy_cutoff_percent': policy.get('search', {}).get('cutoff_percent') if empirical else None,
            'policy_family_overrides': policy.get('search', {}).get('family_overrides', {}) if empirical else {},
            'joint_search': search,
            'joint_validation': policy.get('validation', []) if search is not None else [],
            'learned_feature_count': len(policy.get('feature_statistics', {})),
            'selected_rule_count': len(rules),
            'active_rule_count': len(active_rules),
            'inactive_rule_count': len(inactive_rules),
            'active_rule_descriptions': [_historical_rule_description(rule, strategy) for rule in active_rules],
            'inactive_rule_descriptions': [_historical_rule_description(rule, strategy) for rule in inactive_rules],
            'validation_rejected': combined.get('validation_rejected'),
            'validation_count': policy.get('validation_count'),
            'validation_loss': combined.get('validation_loss'),
            'reference_removal_estimate': combined.get('reference_removal_estimate'),
            'reference_sample_size': combined.get('reference_sample_size'),
            'discovery': {
                'generated_pairs': discovery.get('generated_pairs', 0),
                'training_shortlist': discovery.get('training_shortlist', 0),
                'accepted': sum(rule.get('feature') == 'interaction' for rule in rules),
            },
            'not_selected_reasons': [
                {'reason': reason, 'label': labels.get(reason, '추가 검증 기준 미충족'), 'count': count}
                for reason, count in sorted(reasons.items())
            ],
            'pool': None,
            'pool_current': False,
        })
        pool_path = policy_path.with_name('latest_pool.json')
        if pool_path.is_file():
            try:
                pool = json.loads(pool_path.read_text(encoding='utf-8'))
                if pool.get('policy_fingerprint') == fingerprint and pool.get('train_until') == cutoff:
                    status['pool'] = pool
                    status['pool_current'] = status['stale'] is False
            except (OSError, ValueError, TypeError):
                pass
        return status
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {**status, 'available': False, 'reason': 'unreadable'}


@app.route('/api/historical-filter-policy')
def get_historical_filter_policy():
    """Published automatic-filter status; no model construction or database writes."""
    try:
        return jsonify(_read_historical_filter_status())
    except ValueError:
        return jsonify({'available': False, 'mode': None, 'reason': 'invalid_mode'})

@app.route('/api/performance')
def get_performance():
    """최근 성능 API"""
    # 최신 데이터를 위해 새 인스턴스 생성
    fresh_dashboard = EnhancedLottoDashboard()
    performance = fresh_dashboard.get_recent_performance()
    return jsonify(performance)

@app.route('/api/performance-trend')
def get_performance_trend():
    """[지속학습 가시화 2026-07-04] 회차별 실측 성적 추이 API.

    weekly_performance의 대조 완료 회차별 best_match/best_rank를 시간순으로 반환해
    '회차가 쌓일수록 좋아지는가'를 사용자가 직접 확인하게 한다(실측 기록, 성능 주장 아님).
    """
    try:
        from src.core.prediction_tracker import PredictionTracker
        trend = PredictionTracker().get_recent_trend(20)
        return jsonify(trend)
    except Exception as e:
        return jsonify({'rounds_checked': 0, 'error': str(e)})

@app.route('/api/backtest-performance')
def get_backtest_performance():
    """백테스팅 성능 API"""
    # 새로운 대시보드 인스턴스 사용하여 최신 데이터 보장
    fresh_dashboard = EnhancedLottoDashboard()

    # 디버깅을 위한 로그
    import logging
    logger = logging.getLogger(__name__)
    logger.info(f"Flask API - 프로젝트 루트: {fresh_dashboard.project_root}")

    performance_db_path = os.path.join(fresh_dashboard.project_root, "data/performance_stats.db")
    logger.info(f"Flask API - DB 경로: {performance_db_path}")
    logger.info(f"Flask API - DB 존재: {os.path.exists(performance_db_path)}")

    backtest_data = fresh_dashboard.get_backtest_performance()
    logger.info(f"Flask API - 데이터 로드: {'성공' if not backtest_data.get('error', False) else '실패 - ' + backtest_data.get('error_message', '알 수 없는 에러')}")

    return jsonify(backtest_data)

@app.route('/api/inclusion-rate')
def get_inclusion_rate():
    """필터 Inclusion Rate 데이터 API

    results/inclusion_rate_report.json 파일이 있으면 반환,
    없으면 안내 메시지 반환
    """
    fresh_dashboard = EnhancedLottoDashboard()
    report_path = os.path.join(fresh_dashboard.project_root, 'results', 'inclusion_rate_report.json')

    if os.path.exists(report_path):
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return jsonify({'error': False, 'data': data})
        except Exception as e:
            return jsonify({'error': True, 'message': str(e)})
    else:
        return jsonify({
            'error': True,
            'message': 'Inclusion Rate 데이터 없음. python src/scripts/measure_inclusion_rate.py 실행 필요'
        })

@app.route('/api/extremeness-pool')
def get_extremeness_pool():
    """극단성 풀(실제 최종 예측에 사용되는 풀) 지표 API.

    구(舊) 16필터 추정값이 아니라, 실제 예측 경로(ExtremenessPoolPredictor)가
    사용하는 풀의 크기(target_K)와 walk-forward 검증 적합도(coverage/lift)를
    정책 JSON + curve 파일에서 읽어 반환한다. 파일만 읽으므로 가볍다(풀 재구성 없음).
    데이터가 없으면 가짜값 대신 error=True 반환(데이터 무결성 정책).
    """
    from src.core.pool_prediction_factory import get_pool_mode, removes_rare_patterns
    if get_pool_mode() == 'historical_filters':
        status = _read_historical_filter_status()
        pool = status.get('pool')
        if not pool or not status.get('pool_current'):
            return jsonify({'error': True, 'mode': 'historical_filters', 'message': '현재 역사필터 풀 실측 집계 대기'})
        total = pool.get('total_combinations', pool.get('input_combinations', 0))
        retained = pool.get('retained_combinations', 0)
        return jsonify({
            'error': False, 'mode': 'historical_filters', 'target_K': retained,
            'total_combinations': total, 'pool_ratio': retained / total if total else None,
            'round': status['train_until'], 'count_method': 'exact',
        })
    fresh_dashboard = EnhancedLottoDashboard()
    root = fresh_dashboard.project_root
    TOTAL = 8145060  # C(45,6) 전체 조합 수(수학적 상수)
    policy_path = os.path.join(root, 'configs', 'extremeness_pool_policy.json')
    if removes_rare_patterns():
        return jsonify(_rare_pool_metrics(Path(root), TOTAL))

    try:
        if not os.path.exists(policy_path):
            return jsonify({'error': True, 'message': '극단성 풀 정책 파일(configs/extremeness_pool_policy.json) 없음'})
        from src.core.extremeness_threshold_selector import load_policy
        policy = load_policy(policy_path)
        if not policy:
            return jsonify({'error': True, 'message': '극단성 풀 정책 또는 곡선 무결성 확인 실패'})

        target_K = int(policy.get('effective_target_K') or policy.get('raw_target_K') or 0)
        if target_K <= 0:
            return jsonify({'error': True, 'message': '극단성 풀 target_K 미설정'})

        resp = {
            'error': False,
            'target_K': target_K,
            'total_combinations': TOTAL,
            'pool_ratio': target_K / TOTAL,
            'round': policy.get('round'),
            'evidence': policy.get('evidence'),
        }

        # Only the curve embedded in the verified policy belongs to this K.
        curve = policy.get('curve_snapshot', {}).get('curve', [])
        for entry in curve:
            if int(entry['target_K']) == target_K:
                resp.update({
                    'coverage': entry.get('coverage'),
                    'lift': entry.get('lift'),
                    'coverage_lcb': entry.get('coverage_lcb'),
                    'lift_lcb': entry.get('lift_lcb'),
                    'reliable': entry.get('reliable'),
                    'observed_hits': entry.get('observed_hits'),
                    'expected_random_hits': entry.get('expected_random_hits'),
                    'curve_round': policy['round'],
                    'scorer': policy['curve_snapshot'].get('scorer'),
                })
                if entry.get('pool_ratio') is not None:
                    resp['pool_ratio'] = entry.get('pool_ratio')
                break
        return jsonify(resp)
    except Exception as e:
        logging.error(f"[API] 극단성 풀 지표 조회 실패: {e}")
        return jsonify({'error': True, 'message': str(e)})

def _rare_pool_metrics(root, total):
    """드문 모습만 지우는 방식의 후보 수와 최근 성적. 만들어 둔 후보와 주간 작업이 저장한 파일만 읽는다."""
    from src.core import rare_patterns
    from src.core.extremeness_threshold_selector import wilson_lower

    pool, tested = _read_pool_summary(root), rare_patterns.load()
    limit = pool['limit'] if pool and pool['limit'] else rare_patterns.limit_at(tested['round'] if tested else 0)
    row = next((r for r in tested['rows'] if r['limit'] == limit), None) if tested else None
    if not pool and not row:
        return {'error': True, 'message': '이번 회차 후보를 준비하는 중입니다'}
    kept = pool['kept'] if pool else round(row['ratio'] * total)
    metrics = {'error': False, 'target_K': kept, 'total_combinations': total, 'pool_ratio': kept / total,
               'round': pool['round'] if pool else tested['round'], 'limit': limit}
    if row:
        rounds = tested['rounds']
        metrics.update({
            'coverage': row['hits'] / rounds, 'lift': row['hits'] / row['expected'], 'observed_hits': row['hits'],
            'tested_rounds': rounds, 'loss': rare_patterns.LOSS,
            'lift_lcb': wilson_lower(row['hits'], rounds) / row['ratio'], 'expected_random_hits': row['expected'],
        })
    return metrics


@app.route('/api/why')
@limiter.limit("60 per minute")
def get_why():
    """조합 하나가 후보에 남았는지, 빠졌다면 어떤 모습이 드물어서인지."""
    from src.core import rare_patterns, stage_rules
    from src.core.db_manager import DatabaseManager

    typed = re.findall(r'[0-9]+', request.args.get('numbers', '')[:200])
    if len(typed) == 1 and len(typed[0]) == 12:  # 두 자리씩 붙여 쓴 것
        typed = [typed[0][i:i + 2] for i in range(0, 12, 2)]
    numbers = sorted({int(n) for n in typed if len(n) < 3}) if len(typed) == 6 else []
    if len(numbers) != 6 or numbers[0] < 1 or numbers[-1] > 45:
        return jsonify({'error': '1부터 45까지에서 서로 다른 번호 6개를 넣어 주세요.'}), 400
    rounds, history, bonus = zip(*stage_rules.records(DatabaseManager()))
    latest = rounds[-1]
    rules = stage_rules.in_force(latest)
    rows = rare_patterns.reasons(numbers, rare_patterns.Lines(history, bonus, rare_patterns.limit_at(latest)))
    won = next((r for r, drawn in zip(rounds, history) if drawn == numbers), None)
    staged = bool(rules) and bool(stage_rules.blocked([numbers], rules, history, bonus)[0])
    note = (f'{won}회 1등 번호입니다.' if won else '단계 시험을 통과한 기준에 걸립니다.' if staged
            else f"역대 1등에서 {'거의' if rows[0]['wins'] else '한 번도'} 안 나온 모습이 있습니다." if rows[0]['gone']
            else '이 번호의 모습은 모두 역대 1등에서 나온 적이 있습니다.' if min(row['wins'] for row in rows) else '')
    return jsonify({'numbers': numbers, 'round': latest, 'reasons': rows, 'note': note,
                    'kept': not (won or staged or rows[0]['gone'])})


@app.route('/api/pattern-lines')
def get_pattern_lines():
    """모습마다 그은 선과, 값마다 1등이 몇 번이었는지. 후보를 만들 때 적어 둔 것만 읽는다."""
    from src.core.rare_patterns import NEVER

    pool = _read_pool_summary(Path(app.config.get('HISTORICAL_STATUS_ROOT', Path(__file__).resolve().parents[2])))
    if not pool or not pool['lines']:
        return jsonify({'error': '이번 회차 후보를 준비하는 중입니다. 잠시 뒤 접었다가 다시 열어 주세요.'}), 503
    return jsonify({'round': pool['round'], 'limit': pool['limit'], 'never': pool['limit'] == NEVER, 'lines': pool['lines']})


@app.route('/api/stage-rules')
def get_stage_rules():
    """제외 기준의 단계별 시험 결과와 지우는 양별 성적. 주간 작업이 저장한 파일만 읽는다."""
    from src.core import rare_patterns, stage_rules
    from src.core.extremeness_threshold_selector import load_policy
    from src.core.pool_prediction_factory import removes_rare_patterns

    if removes_rare_patterns():
        tested = rare_patterns.load() or {'rows': [], 'round': 0}
        now = rare_patterns.limit_at(tested['round'])
        amounts = [{'limit': r['limit'], 'kept': round(r['ratio'] * stage_rules.TOTAL), 'removed': 1 - r['ratio'], 'hits': r['hits'],
                    'expected': r['expected'], 'current': r['limit'] == now, 'never': r['limit'] == rare_patterns.NEVER} for r in tested['rows']]
        return jsonify({
            'result': stage_rules.load(), 'total': stage_rules.TOTAL, 'recent': stage_rules.RECENT, 'amounts': amounts,
            'amount_rounds': tested.get('rounds'), 'amount_window': tested.get('window'), 'loss': rare_patterns.LOSS,
        })
    policy = load_policy() or {}
    amounts = [
        {
            'kept': row['target_K'], 'removed': 1 - row['pool_ratio'], 'hits': row['observed_hits'],
            'expected': row['expected_random_hits'], 'current': row['target_K'] == policy['effective_target_K'],
        }
        for row in (policy.get('curve_snapshot') or {}).get('curve', [])
    ]
    return jsonify({
        'result': stage_rules.load(), 'total': stage_rules.TOTAL, 'recent': stage_rules.RECENT,
        'amounts': amounts, 'amount_rounds': policy.get('holdout_n'), 'amount_window': policy.get('window'),
    })

@app.route('/api/winning-statistics')
@app.route('/api/winning-statistics/<int:round_num>')
def get_winning_statistics(round_num=None):
    """당첨 통계 API (1~5등 당첨자 수, 당첨금액, 확률)"""
    fresh_dashboard = EnhancedLottoDashboard()
    stats = fresh_dashboard.get_winning_statistics(round_num)
    return jsonify(stats)

_bundle_predictor = None
_bundle_lock = threading.Lock()
BUNDLE_MOST = 50  # 이어 고르는 한 묶음의 한도. 화면의 같은 이름과 맞춘다.


@app.route('/api/bundle')
@limiter.limit("60 per minute")  # 공개 서버에서는 방문자가 모두 같은 주소로 보여 한도를 함께 쓴다. 막혀도 1분이면 풀린다.
def get_bundle():
    """묶음 고르기: 후보에서 서로 가장 덜 겹치고, 같은 조건이면 덜 몰리는 조합을 부를 때마다 다르게 골라 준다. 저장하지 않는다.

    have(1-2-3-4-5-6,7-8-...)에 앞에 고른 표를 적으면 그 표와도 덜 겹치게 이어 고른다.
    """
    global _bundle_predictor
    from src.core.db_manager import DatabaseManager
    from src.core.pool_prediction_factory import get_pool_predictor
    from src.core.prediction_guard import SalesClosedError, check_sales_window

    count = request.args.get('count', type=int)
    include = {int(n) for n in request.args.get('include', '').split(',') if n.isdecimal()}
    if count not in (5, 10, 20) or not all(1 <= n <= 45 for n in include):
        return jsonify({'error': '장수나 번호가 올바르지 않습니다.'}), 400
    if len(include) > 5:  # 6개를 정하면 조합이 하나뿐이다. 후보를 훑기 전에 끝낸다.
        return jsonify({'error': '번호는 5개까지 넣을 수 있습니다. 몇 개 빼 보세요.'}), 400
    held = [[int(n) if n.isdecimal() and len(n) < 3 else 0 for n in ticket.split('-')] for ticket in request.args.get('have', '').split(',') if ticket]
    if not all(len(ticket) == len(set(ticket)) == 6 and 1 <= min(ticket) and max(ticket) <= 45 for ticket in held):
        return jsonify({'error': '앞에 고른 번호를 읽지 못했습니다.'}), 400
    if len(held) + count > BUNDLE_MOST:
        return jsonify({'error': f'한 묶음은 {BUNDLE_MOST}장까지 고를 수 있습니다.'}), 400
    db = DatabaseManager()
    latest = db.get_last_round()
    try:
        check_sales_window(db, latest)
    except SalesClosedError:
        return jsonify({'error': f'{latest + 1}회 판매가 마감됐습니다. 당첨번호가 반영되면 다음 회차 묶음을 고를 수 있습니다.'}), 409
    except RuntimeError as exc:
        return jsonify({'error': str(exc)}), 409
    if _is_public_server() and not _pool_warmer.ensure(latest):
        return jsonify({'error': '묶음을 준비하고 있습니다. 1~3분 뒤 다시 눌러 주세요.', 'preparing': True}), 409
    try:
        with _bundle_lock:  # 회차마다 한 번 준비할 때만 줄을 세우고, 고르는 일은 동시에 한다.
            if _bundle_predictor is None or _bundle_predictor.outdated(latest):
                predictor = get_pool_predictor(db)
                predictor.build_pool()
                predictor.bundle(count)
                _bundle_predictor = predictor
            predictor = _bundle_predictor
        tickets = predictor.bundle(count, sorted(include), held=held)
    except Exception as exc:
        logging.exception("[API] 묶음 고르기 실패")
        return jsonify({'error': f'묶음을 고르지 못했습니다: {exc}'}), 500
    if not tickets:
        return jsonify({'error': f'고른 번호가 모두 든 후보가 {count}장보다 적게 남았습니다. 번호를 하나 빼 보세요.'}), 404
    # 준비하는 사이 새 회차가 들어올 수 있으므로, 후보를 만든 회차를 기준으로 알린다.
    return jsonify({'round': predictor._train_until + 1, 'tickets': tickets, 'uneven': predictor._tilt == 1})


@app.route('/api/generate-predictions', methods=['POST'])
@csrf.exempt  # API 엔드포인트는 CSRF 검증 제외 (Rate Limiting으로 보호)
@limiter.limit("30 per hour")  # Rate limit: 1시간에 30번
@require_auth  # SEC-002: 외부 접근 시 토큰 인증 필요
@one_generation_at_a_time
def generate_new_predictions():
    """캐시된 모델을 활용한 예측 생성 API

    SECURITY: Rate limited to 30 requests per hour to prevent abuse.
    """
    import sys as _sys

    try:
        # 프로젝트 루트 경로 설정
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _sys.path.insert(0, project_root)

        # [dashboard-monitoring-6] os.chdir는 프로세스 전역 cwd를 바꿔 동시 요청 간 race를 유발한다.
        # 서버 시작(run_enhanced_dashboard_v2)이 이미 cwd를 project_root로 고정하므로, 여기서는
        # 불변식(cwd==project_root)을 멱등적으로 보장만 하고 '원래 cwd로 복원'은 하지 않는다.
        # (잘못된 값으로 복원해 다른 동시 요청의 상대경로를 깨뜨리던 race를 제거.)
        if os.path.abspath(os.getcwd()) != os.path.abspath(project_root):
            os.chdir(project_root)

        # 필요한 모듈 import
        from src.core.db_manager import DatabaseManager
        from src.core.prediction_tracker import PredictionTracker, analyze_number_characteristics

        logging.info("[API] 예측 생성 시작...")

        # 기존 인스턴스 생성
        db_manager = DatabaseManager()

        # 다음 회차 계산
        from datetime import datetime
        latest_round = db_manager.get_last_round()
        next_round = latest_round + 1
        prediction_tracker = PredictionTracker()

        # [2026-09-27] 판매가 마감된 회차 번호로는 만들지 않는다(토 20:00 이후 새 당첨번호 반영 전).
        # 저장 직전 검증과 같은 규칙을 먼저 적용해, 풀 계산을 기다린 뒤에야 거절당하지 않게 한다.
        from src.core.prediction_guard import SalesClosedError, check_sales_window
        try:
            check_sales_window(db_manager, latest_round)
        except SalesClosedError:
            return jsonify({
                'success': False,
                'error': f'{next_round}회 판매가 마감됐습니다. '
                         f'당첨번호가 반영되면 다음 회차 예측을 만들 수 있습니다.',
                'round': int(next_round)
            }), 409
        except RuntimeError as exc:
            return jsonify({'success': False, 'error': str(exc), 'round': int(next_round)}), 409

        # 공개 서버는 재빌드 직후와 새 회차 직후에 풀 계산이 몇 분 걸린다. 요청을 붙잡아 두지 않고 알린다.
        if _is_public_server():
            _warm_error = _pool_warmer.last_error
            if not _pool_warmer.ensure(latest_round):
                _message = f'{next_round}회 예측을 준비하고 있습니다. 3~5분 뒤 다시 눌러 주세요.'
                if _warm_error:
                    logging.error(f"[API] 직전 풀 준비 실패, 다시 시도: {_warm_error}")
                    _message = f'{next_round}회 예측 준비가 실패해 다시 시도하고 있습니다. 몇 분 뒤 다시 눌러 주세요.'
                return jsonify({'success': False, 'preparing': True, 'error': _message,
                                'round': int(next_round)}), 409

        final_predictions = []
        _calibrated_selection = False
        from src.core.pool_prediction_factory import get_pool_predictor, get_pool_mode
        from src.core.weekly_signal import load_weekly_signal
        _pool_mode = get_pool_mode()

        # ============================================================
        # [신 아키텍처 2026-05-31] 0단계: 극단성 풀 + 5장 다양성 경로 (production 1차 경로와 동일)
        # - main.py, 매시 발행과 같은 풀, 같은 주간 ML 신호를 쓴다(누를 때마다 seed만 다르다).
        # - 디스크 캐시(0.2s 재사용)로 웹 버튼 응답 속도 확보. 실패하면 실패로 응답한다.
        # - 비활성화: 환경변수 LOTTO_USE_EXTREMENESS_POOL=0
        # ============================================================
        if os.environ.get('LOTTO_USE_EXTREMENESS_POOL', '1') != '0':
            try:
                import random as _random
                # K는 main.py, 매시 발행과 같은 순서로 정한다(정책 json -> 환경변수 -> 기본값).
                _epp = get_pool_predictor(db_manager)
                _epp.build_pool()  # 학습회차+K+가중치 동일 시 디스크 캐시 재사용
                # [2026-06-05] '새 예측 생성' 버튼을 누를 때마다 다른 5세트가 나오도록 seed 를 매번
                # 무작위로 바꾼다. (기존 seed=42 고정 -> 매번 동일 5세트 -> 누적 불가 문제 해결)
                # 풀은 동일(캐시 재사용)하므로 비용 없이 풀 안에서 다른 다양성 조합을 탐색해 누적된다.
                _calibrated_selection = (
                    _pool_mode == 'historical_filters'
                    and _epp._historical_policy.get('effective_configuration', {}).get('candidate-selection') == 'calibrated'
                )
                # Calibrated selection reuses its verified seed; issued tickets
                # advance through that same ranking without changing the model.
                _seed = None if _calibrated_selection else _random.randint(1, 2_000_000)
                _epp_preds = _epp.predict(
                    num_sets=5, seed=_seed,
                    ml_signal=None if _calibrated_selection else load_weekly_signal(next_round),
                    prior_tickets=prediction_tracker.get_issued_combos(next_round),
                )
                if not _epp_preds or len(_epp_preds) != 5:
                    raise RuntimeError("풀에서 신규 조합 5개를 확보하지 못했습니다.")
                final_predictions.extend(_epp_preds)
                logging.info(f"[API] {_pool_mode} 풀에서 {len(final_predictions)}개 예측 생성 ({_epp.target_K:,}조합)")
            except Exception as e:
                # 풀 계산이 실패했을 때 다른 방식의 번호로 채우면 드문 모습 지우기가 빠진 번호가 나간다.
                logging.error(f"[API] {_pool_mode} 풀 예측 실패: {e}")
                raise RuntimeError(f"예측 풀 갱신/적용 실패: {e}") from e
        else:
            # LOTTO_USE_EXTREMENESS_POOL=0 으로 풀을 직접 끈 경우에만 쓰는 구 경로
            from src.core.quick_prediction_engine import QuickPredictionEngine
            for pred in QuickPredictionEngine().generate_quick_predictions(
                    num_sets=5, db_manager=db_manager, use_ml_cache=True):
                final_predictions.append(pred if isinstance(pred, dict) else {
                    'numbers': list(pred), 'confidence': None, 'source': 'QuickEngine'})

        logging.info(f"[API] 최종 {len(final_predictions)}개 예측 생성 완료 (회차: {next_round})")

        # 예측이 비어있으면 실패 반환
        if not final_predictions:
            logging.error(f"[API] {next_round}회차 예측 생성 실패: 모든 ML 모델과 백업 방법이 실패했습니다.")
            return jsonify({
                'success': False,
                'error': '예측 생성 실패: ML 모델 및 백업 방법이 모두 실패했습니다. 서버 로그를 확인하세요.',
                'round': int(next_round)
            }), 500

        # 예측 형식 변환 (main.py와 동일) - JSON 직렬화를 위해 numpy 타입을 Python 타입으로 변환
        # [2026-07-02] ExtremenessPoolPredictor.predict()는 characteristics를 반환하지 않아
        # 이 경로로 저장된 세트는 특성이 전부 빈 {}였다. main.py 사이클 저장과 동일하게
        # 저장 직전에 특성을 계산해 채운다.
        predictions_to_save = []
        for idx, pred in enumerate(final_predictions, 1):
            # 숫자 리스트를 Python int로 변환 (numpy int32 등을 처리)
            numbers = pred['numbers'] if isinstance(pred, dict) else pred
            if hasattr(numbers, 'tolist'):  # numpy array인 경우
                numbers = numbers.tolist()
            elif isinstance(numbers, list):  # 리스트인 경우 각 요소를 int로 변환
                numbers = [int(num) for num in numbers]

            stored_characteristics = pred.get('characteristics', {}) if isinstance(pred, dict) else {}
            characteristics = {} if _calibrated_selection else analyze_number_characteristics(numbers)
            # Persist both numerical descriptions and the applied policy/seed provenance.
            characteristics.update(stored_characteristics or {})
            confidence = pred.get('confidence') if isinstance(pred, dict) else None

            predictions_to_save.append({
                'numbers': numbers,
                'confidence': float(confidence) if confidence is not None else None,
                'source': pred.get('source', 'Dashboard') if isinstance(pred, dict) else 'Dashboard',
                'characteristics': characteristics
            })

        # 저장 (누적 저장)
        from src.core.prediction_guard import verify_prediction_round
        try:
            next_round = verify_prediction_round(
                db_manager, latest_round, predictions_to_save,
                _epp._historical_policy if _pool_mode == 'historical_filters'
                and os.environ.get('LOTTO_USE_EXTREMENESS_POOL', '1') != '0' else None,
            )
        except RuntimeError as exc:
            return jsonify({'success': False, 'error': str(exc)}), 409
        success = prediction_tracker.save_predictions(
            round_num=next_round,
            predictions=predictions_to_save,
            replace=False, require_new=True
        )

        if success:
            logging.info(f"[API] {next_round}회차 예측 {len(predictions_to_save)}세트 생성 및 저장 완료")
        else:
            logging.error(f"[API] {next_round}회차 예측 저장 실패")
            return jsonify({
                'success': False,
                'error': '예측 저장 실패: 데이터베이스 오류가 발생했습니다.',
                'round': int(next_round)
            }), 500

        return jsonify({
            'success': success,
            'round': int(next_round),  # numpy int를 Python int로 변환
            'predictions': [
                {
                    'numbers': [int(num) for num in pred['numbers']],  # 각 숫자를 Python int로 변환
                    'confidence': pred.get('confidence'),
                    'source': pred.get('source', 'Dashboard')
                }
                for pred in predictions_to_save
            ],
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        import traceback
        logging.error(f"[API] 예측 생성 중 오류: {str(e)}")
        logging.error(traceback.format_exc())
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

def _latest_pool_study(cursor):
    """Pick the pool study with the newest trial, including older v6 databases."""
    return cursor.execute("""
        SELECT s.study_id, s.study_name
        FROM trials t JOIN studies s ON s.study_id = t.study_id
        WHERE s.study_name = 'pool_optimization_v6' OR s.study_name GLOB 'pool_optimization_v6_validation_v2_*'
        ORDER BY t.trial_id DESC LIMIT 1
    """).fetchone()


@app.route('/api/optimizer-status')
@limiter.limit("300 per hour")  # [2026-06-01] read-only 상태 폴링: 기본 limit 초과 방지(로컬 전용)
def get_optimizer_status():
    """백그라운드 최적화 상태 API"""
    from src.core.pool_prediction_factory import removes_rare_patterns

    if removes_rare_patterns():  # 맞출 가중치가 없는 방식이라 최적화를 돌리지 않는다. 화면은 이 칸을 숨긴다.
        return jsonify({'running': False, 'total_trials': 0, 'total_runs': 0})
    try:
        status_file = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "data/optimizer_status.json"
        )

        if os.path.exists(status_file):
            with open(status_file, 'r', encoding='utf-8') as f:
                status = json.load(f)

            # 다음 실행까지 남은 시간 계산
            if status.get('next_run'):
                from datetime import datetime
                try:
                    next_run = datetime.fromisoformat(status['next_run'])
                    now = datetime.now()
                    remaining_seconds = (next_run - now).total_seconds()
                    status['remaining_seconds'] = max(0, remaining_seconds)
                    status['remaining_minutes'] = max(0, remaining_seconds / 60)
                except Exception as e:
                    logging.debug(f"대시보드 실행 실패 (무시): {e}")
                    status['remaining_seconds'] = 0
                    status['remaining_minutes'] = 0

            return jsonify(status)
        else:
            # [2026-06-05] 상주(--24h) 최적화 스레드가 없을 때도 디스크에 누적된 v6 PoolOptimizer
            # 진행(data/pool_optimization.db)을 읽어 '누적 trials/최적 점수'를 표시한다.
            # (기존엔 무조건 0/N/A -> 사용자가 '왜 값이 없냐' 오해. 실제론 상주모드에서만 trial 증가.)
            _resp = {
                'running': False, 'last_run': None, 'next_run': None,
                'total_runs': 0, 'current_trial': 0, 'total_trials': 0,
                'best_params': None, 'best_score': None,
                'message': '백그라운드 최적화는 상주 모드(--24h)에서 동작합니다.'
            }
            try:
                _pool_db = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    'data/pool_optimization.db')
                if os.path.exists(_pool_db):
                    with sqlite3.connect(_pool_db) as _c:
                        _cur = _c.cursor()
                        study = _latest_pool_study(_cur)
                        if not study:
                            return jsonify(_resp)
                        _resp['study_name'] = study[1]
                        total, done, running, started, completed = _cur.execute("""
                            SELECT COUNT(*), SUM(state='COMPLETE'), SUM(state='RUNNING'),
                                   MAX(CASE WHEN state='RUNNING' THEN datetime_start END),
                                   MAX(CASE WHEN state='COMPLETE' THEN datetime_complete END)
                            FROM trials WHERE study_id=?
                        """, (study[0],)).fetchone()
                        best = _cur.execute("""
                            SELECT MAX(tv.value) FROM trial_values tv JOIN trials t ON t.trial_id = tv.trial_id
                            WHERE t.state='COMPLETE' AND t.study_id=?
                        """, (study[0],)).fetchone()[0]
                    _resp['total_trials'] = total
                    _resp['total_runs'] = done
                    _running_now = bool(started and (completed is None or started > completed))
                    if _running_now:
                        _resp['running'] = True
                        _resp['current_trial'] = running
                    if best is not None:
                        _resp['best_score'] = float(best)
                    _resp['message'] = (
                        '백그라운드 최적화 진행 중 (상주 모드에서 자동 누적).' if _running_now
                        else '백그라운드 최적화 누적 기록 (orphan 제외, 상주 모드 실행 시 계속 증가).')
            except Exception as _oe:
                logging.debug(f"pool_optimization.db 읽기 실패(무시): {_oe}")
            return jsonify(_resp)
    except Exception as e:
        logging.error(f"최적화 상태 조회 실패: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/optimizer-history')
@limiter.limit("300 per hour")  # [2026-06-01] read-only 히스토리 폴링: 기본 limit 초과 방지(로컬 전용)
def get_optimizer_history():
    """최적화 히스토리 API.

    [2026-06-14 honesty] 과거: 죽은 옛 threshold 옵티마이저 DB(data/threshold_optimization.db,
    optimization_sessions 테이블)를 읽어 stale/빈 데이터를 반환했다. 현재 활성 최적화기는
    PoolOptimizer(Optuna study=pool_optimization_v6 @ data/pool_optimization.db)이므로 그 실제
    trial 누적/점수를 조회하도록 교정한다(최종예측 가중치 최적화의 실제 진행을 표시).
    """
    from src.core.pool_prediction_factory import removes_rare_patterns

    if removes_rare_patterns():
        return jsonify([])
    try:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        db_path = os.path.join(root, "data/pool_optimization.db")

        if not os.path.exists(db_path):
            return jsonify([])

        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            # Optuna 표준 스키마: trials(number,state,datetime_complete) + trial_values(value)
            study = _latest_pool_study(cursor)
            if not study:
                return jsonify([])
            cursor.execute("""
                SELECT t.number, tv.value, t.datetime_complete
                FROM trials t JOIN trial_values tv ON t.trial_id = tv.trial_id
                WHERE t.state = 'COMPLETE' AND t.study_id = ?
                ORDER BY t.trial_id DESC
                LIMIT 20
            """, (study[0],))
            history = []
            for number, value, dt in cursor.fetchall():
                history.append({
                    'date': dt,
                    'trials': number,          # Optuna trial 번호(누적)
                    'score': value,            # PoolOptimizer 목적함수 점수(AUC분리+lift)
                    # 아래 필드는 극단성 풀 가중치 최적화에는 해당 없음(옛 threshold 전용) -> null
                    'threshold': None, 'ml_bypass': None, 'ml_weight': None,
                    'avg_matches': None, 'ml_inclusion_rate': None, 'combinations': None,
                })
            return jsonify(history)
    except Exception as e:
        logging.error(f"최적화 히스토리 조회 실패: {e}")
        return jsonify({'error': str(e)}), 500

def run_enhanced_dashboard_v2(host='127.0.0.1', port=5001):
    """향상된 대시보드 v2 실행

    SECURITY: debug parameter removed to prevent RCE vulnerability.
    Debug mode enables Werkzeug debugger with arbitrary code execution.
    """
    # [NEW] 중요: 프로젝트 루트로 작업 디렉토리 변경 (DatabaseManager가 상대 경로 사용)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(project_root)
    print(f"[INFO] Working directory: {os.getcwd()}")

    print("\n" + "="*60)
    print("Enhanced Lotto Prediction Dashboard v2")
    print("="*60)
    print(f"\n[INFO] Starting web server...")
    print(f"[INFO] Open browser: http://{host}:{port}")
    print(f"[INFO] Press Ctrl+C to stop.\n")
    print("\nNew Features:")
    print("  - [NEW] Prediction generation button (5 sets)")
    print("  - Winning numbers at top")
    print("  - Compact table layout")
    print("  - Enhanced UI/UX")
    print("  - Match distribution chart")
    print("="*60 + "\n")

    # [2026-09-27] 추첨 감시: HF 서버(SPACE_ID)에서 토요일 추첨 직후 당첨번호를 직접 확인해 즉시 반영한다.
    # GitHub 예약 실행이 3~5시간씩 늦게 켜지는 문제를 피한다. 실패해도 대시보드는 그대로 뜬다.
    try:
        from src.automation.draw_watcher import start_draw_watcher_if_enabled
        _watcher = start_draw_watcher_if_enabled()
        print(f"[INFO] Draw watcher: {'on' if _watcher else 'off'}")
    except Exception as _we:
        print(f"[WARN] Draw watcher start failed: {type(_we).__name__}: {_we}")

    # 공개 서버는 켜지자마자 예측 풀을 미리 계산해 첫 사용자가 기다리지 않게 한다.
    if _is_public_server():
        try:
            from src.core.db_manager import DatabaseManager
            _pool_warmer.ensure(DatabaseManager().get_last_round())
            print("[INFO] Pool warm-up: started")
        except Exception as _pe:
            print(f"[WARN] Pool warm-up start failed: {type(_pe).__name__}: {_pe}")

    # SECURITY: debug=False hardcoded to prevent RCE attacks
    # Flask reloader 비활성화 (재시작 방지)
    app.run(host=host, port=port, debug=False, use_reloader=False)

if __name__ == '__main__':
    run_enhanced_dashboard_v2(port=5001)
