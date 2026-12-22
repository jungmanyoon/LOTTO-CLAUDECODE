"""
로또 당첨 결과 확인 및 비교 시스템

실제 당첨번호와 예측번호를 비교하고 성과를 분석합니다.
"""

import sqlite3
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from src.core.prediction_eligibility import load_eligible_predictions

class ResultChecker:
    """당첨 결과 확인 클래스"""
    
    def __init__(self, db_manager, prediction_tracker):
        """
        초기화
        
        Args:
            db_manager: 데이터베이스 매니저 (당첨번호 조회용)
            prediction_tracker: 예측 관리자
        """
        self.db_manager = db_manager
        self.prediction_tracker = prediction_tracker
        self.logger = logging.getLogger(__name__)
    
    def check_all_predictions_for_round(self, round_num: int) -> Dict:
        """
        특정 회차의 모든 누적된 예측을 당첨번호와 대조
        
        Args:
            round_num: 확인할 회차 번호

        Returns:
            전체 대조 결과
        """
        try:
            # 해당 회차의 모든 예측 조회 (누적된 것 포함)
            predictions = self.prediction_tracker.get_predictions(round_num)
            if not predictions:
                self.logger.info(f"{round_num}회차 예측이 없습니다.")
                return {'status': 'no_predictions', 'round': round_num}
            
            # 실제 당첨번호 조회
            actual_data = self.db_manager.get_numbers_by_round(round_num)
            if not actual_data:
                self.logger.info(f"{round_num}회차 당첨번호가 아직 발표되지 않았습니다.")
                return {'status': 'waiting', 'round': round_num, 'prediction_count': len(predictions)}

            eligibility = load_eligible_predictions(
                self.prediction_tracker.db_path, {round_num: actual_data[2]}, round_num=round_num
            )
            predictions = eligibility['eligible']
            excluded_count = len(eligibility['excluded']) + len(eligibility['pending'])
            if excluded_count:
                self.logger.info(f"{round_num}회차 판매 마감 후 또는 발행시각 불명 예측 {excluded_count}개 성과 제외")
            if not predictions:
                if not eligibility['pending']:
                    # Final exclusions are not losing tickets. Unknown draw dates
                    # stay pending so a later correction can still be evaluated.
                    with sqlite3.connect(self.prediction_tracker.db_path) as conn:
                        conn.execute(
                            "UPDATE weekly_performance SET checked=1, updated_at=CURRENT_TIMESTAMP WHERE round=?",
                            (round_num,),
                        )
                return {
                    'status': 'no_eligible_predictions', 'round': round_num,
                    'total_predictions': 0, 'excluded_predictions': excluded_count,
                }
            
            # 당첨번호 파싱
            numbers_str = actual_data[1]
            all_numbers = [int(n) for n in numbers_str.split(',')]
            actual_numbers = all_numbers[:6]
            # [F22 수정] get_numbers_by_round의 SQL은 bonus_number 컬럼을 select하지 않아
            # actual_data에는 보너스가 없다(6개뿐). 과거엔 0으로 폴백해 prediction_results에
            # 가짜 보너스 0이 저장되고, 2등(5+보너스) 판정이 구조적으로 불가능했다.
            # DB에는 실제 보너스가 존재하므로 get_numbers_with_bonus()(7번째 원소)로 보강 조회한다.
            bonus_number = 0
            try:
                _with_bonus = {r: t for r, t in self.db_manager.get_numbers_with_bonus()}
                _t = _with_bonus.get(round_num)
                if _t and len(_t) > 6:
                    bonus_number = _t[6]
                elif len(all_numbers) > 6:
                    bonus_number = all_numbers[6]
            except Exception as _e:
                # 조회 실패 시에만 기존 폴백 유지(가짜 생성 아님, 데이터 부재 시 0)
                self.logger.debug(f"[F22] 보너스 보강 조회 실패, 폴백 사용: {_e}")
                bonus_number = all_numbers[6] if len(all_numbers) > 6 else 0
            if not bonus_number or not 1 <= bonus_number <= 45 or bonus_number in actual_numbers:
                self.logger.warning("%s회차 보너스 미확정, 대조 보류", round_num)
                return {'status': 'waiting', 'round': round_num, 'prediction_count': len(predictions)}
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"[STAT] {round_num}회차 전체 예측 대조 시작")
            self.logger.info(f"당첨번호: {sorted(actual_numbers)} + 보너스 [{bonus_number}]")
            self.logger.info(f"대조할 예측 수: {len(predictions)}세트")
            self.logger.info(f"{'='*60}")
            
            # 모든 예측과 비교
            results = []
            rank_distribution = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
            total_prize = 0
            match_distribution = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
            official_prizes = self.official_prizes(round_num)
            
            for i, pred in enumerate(predictions, 1):
                # 일치 개수 계산
                match_count = len(set(pred['numbers']) & set(actual_numbers))
                bonus_match = bonus_number in pred['numbers']
                
                # 등수 계산
                rank = self.calculate_rank(match_count, bonus_match)
                
                prize = official_prizes.get(rank, 0)
                if rank and not prize:
                    self.logger.warning("%s회 %s등 공식 당첨금이 아직 없어 금액을 0으로 기록합니다", round_num, rank)
                
                # 결과 저장
                result = {
                    'prediction_id': pred['id'],
                    'set_number': pred['set_number'],
                    'predicted_numbers': pred['numbers'],
                    'match_count': match_count,
                    'bonus_match': bonus_match,
                    'rank': rank,
                    'prize': prize,
                    'source': pred.get('source', 'Unknown'),
                    'confidence': pred.get('confidence', 0.5)
                }
                results.append(result)
                
                # 통계 업데이트
                match_distribution[match_count] += 1
                if rank > 0:
                    rank_distribution[rank] += 1
                    total_prize += prize
                    
                # 당첨 시 로그 출력
                if rank > 0:
                    rank_emoji = {1: "[BEST]", 2: "[2nd]", 3: "[3rd]", 4: "[STAR]", 5: "[O]"}
                    self.logger.info(f"  {rank_emoji.get(rank, '')} 세트 {pred['set_number']}: "
                                   f"{sorted(pred['numbers'])} → {match_count}개 일치, {rank}등 당첨!")
                
            
            # 통계 요약
            total_wins = sum(rank_distribution.values())
            win_rate = (total_wins / len(predictions)) * 100 if predictions else 0
            avg_matches = sum(r['match_count'] for r in results) / len(results)
            
            # 최종 결과 로그
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"[UP] 대조 결과 요약")
            self.logger.info(f"{'='*60}")
            self.logger.info(f"총 예측: {len(predictions)}세트")
            self.logger.info(f"당첨: {total_wins}세트 ({win_rate:.1f}%)")
            
            if total_wins > 0:
                self.logger.info(f"\n등수별 분포:")
                for rank in range(1, 6):
                    if rank_distribution[rank] > 0:
                        self.logger.info(f"  {rank}등: {rank_distribution[rank]}세트")
                self.logger.info(f"\n총 당첨금(세전, 공식 금액): {total_prize:,}원")
            
            self.logger.info(f"\n일치 개수 분포:")
            for match in range(7):
                if match_distribution[match] > 0:
                    self.logger.info(f"  {match}개 일치: {match_distribution[match]}세트")
            
            self.logger.info(f"\n평균 일치 개수: {avg_matches:.2f}개")
            self.logger.info(f"{'='*60}\n")
            
            # 주간 성과 업데이트
            best_rank = min([r for r in rank_distribution if rank_distribution[r] > 0], default=0)
            best_match = max([m for m in match_distribution if match_distribution[m] > 0], default=0)
            self._commit_results(round_num, actual_numbers, bonus_number, results, len(predictions) + excluded_count,
                                 best_rank, rank_distribution, avg_matches, best_match)

            # [지속학습 감사 2026-07-04 P2] JSON 백업(week_*.json)에도 대조 결과 반영.
            # 과거 _update_json_result는 호출처 0인 죽은 메서드라 백업 파일의 result.checked가
            # 영구 false로 남아 '미대조'로 거짓 표시됐다 -> 대조 완료 지점에 배선(실패해도 대조는 유효).
            try:
                self._update_json_result(round_num, actual_numbers, bonus_number, results)
            except Exception as _je:
                self.logger.debug(f"JSON 백업 결과 업데이트 생략: {_je}")

            # 상세 보고서 생성
            detailed_report = self.generate_detailed_report(
                round_num, actual_numbers, bonus_number, results, 
                rank_distribution, match_distribution, total_prize
            )
            
            return {
                'status': 'checked',
                'round': round_num,
                'actual_numbers': actual_numbers,
                'bonus_number': bonus_number,
                'total_predictions': len(predictions),
                'excluded_predictions': excluded_count,
                'total_wins': total_wins,
                'win_rate': win_rate,
                'rank_distribution': rank_distribution,
                'match_distribution': match_distribution,
                'total_prize': total_prize,
                'avg_matches': avg_matches,
                'results': results,
                'report': detailed_report
            }
            
        except Exception as e:
            self.logger.error(f"{round_num}회차 예측 대조 실패: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return {'status': 'error', 'round': round_num, 'message': str(e)}
    
    def check_new_results(self) -> Dict:
        """
        새 당첨번호 확인 및 비교
        
        Returns:
            확인 결과
        """
        try:
            self.fill_missing_prizes()
        except Exception as e:  # 금액 채우기 실패가 새 회차 대조를 막지 않게 한다
            self.logger.warning(f"비어 있는 당첨금 채우기 실패(다음 실행에서 다시 시도): {e}")
        try:
            # 미확인 회차 전체 조회 (최신 1개만 보던 기존 방식은 최신 회차가
            # 미추첨이면 이전 회차 대조가 영구 스킵되는 결함이 있었음)
            unchecked_rounds = self.prediction_tracker.get_unchecked_rounds()
            if not unchecked_rounds:
                self.logger.info("확인할 예측이 없습니다.")
                return {'status': 'no_predictions'}

            last_result = {'status': 'no_predictions'}
            first_error = None
            for round_num in unchecked_rounds:
                result = self.check_all_predictions_for_round(round_num)
                if result.get("status") == "error":
                    first_error = first_error or result
                    continue
                # 당첨번호 미발표(waiting) 회차는 다음 실행 때 재시도
                if result.get('status') != 'waiting':
                    last_result = result
                elif last_result.get('status') == 'no_predictions':
                    last_result = result
            return first_error or last_result

        except Exception as e:
            self.logger.error(f"결과 확인 실패: {e}")
            return {'status': 'error', 'message': str(e)}
    
    def calculate_rank(self, match_count: int, bonus_match: bool = False) -> int:
        """
        등수 계산
        
        Args:
            match_count: 일치 개수
            bonus_match: 보너스 번호 일치 여부
        
        Returns:
            등수 (1-5, 0=미당첨)
        """
        if match_count == 6:
            return 1  # 1등
        elif match_count == 5 and bonus_match:
            return 2  # 2등
        elif match_count == 5:
            return 3  # 3등
        elif match_count == 4:
            return 4  # 4등
        elif match_count == 3:
            return 5  # 5등
        else:
            return 0  # 미당첨
    
    def official_prizes(self, round_num: int) -> Dict[int, int]:
        """그 회차의 등수별 공식 1인당 당첨금(세전). 게시되지 않은 1~3등은 넣지 않는다.

        4등과 5등은 회차와 관계없이 5만원과 5천원으로 정해져 있다.
        """
        prizes = {4: 50000, 5: 5000}
        statistics = self.db_manager.lotto_db.get_statistics(round_num)
        if isinstance(statistics, dict):
            for rank, key in enumerate(('first', 'second', 'third', 'fourth', 'fifth'), 1):
                amount = statistics.get(f'{key}_prize')
                if amount:
                    prizes[rank] = int(amount)
        return prizes

    def fill_missing_prizes(self) -> int:
        """대조할 때 공식 금액이 없어 0으로 남긴 1~3등 당첨금을, 게시된 뒤에 채운다. 고친 줄 수를 돌려준다."""
        changed = 0
        with sqlite3.connect(self.prediction_tracker.db_path) as conn:
            pending = conn.execute(
                "SELECT DISTINCT round, rank FROM prediction_results "
                "WHERE rank BETWEEN 1 AND 3 AND COALESCE(prize_amount, 0) = 0"
            ).fetchall()
            for round_num, rank in pending:
                amount = self.official_prizes(round_num).get(rank)
                if not amount:
                    continue
                changed += conn.execute(
                    "UPDATE prediction_results SET prize_amount=? "
                    "WHERE round=? AND rank=? AND COALESCE(prize_amount, 0) = 0", (amount, round_num, rank),
                ).rowcount
                # 당첨번호가 정정된 회차는 예측마다 줄이 여러 개다. 마지막 줄만 더한다.
                conn.execute(
                    """UPDATE weekly_performance SET total_prize = (
                           SELECT COALESCE(SUM(prize_amount), 0) FROM prediction_results WHERE id IN (
                               SELECT MAX(id) FROM prediction_results WHERE round=? GROUP BY prediction_id))
                       WHERE round=?""", (round_num, round_num),
                )
        if changed:
            self.logger.info("[결과 확인] 공식 당첨금이 게시되어 비어 있던 %s장의 금액을 채웠습니다", changed)
        return changed

    def _commit_results(self, round_num, numbers, bonus, results, expected_count,
                        best_rank, ranks, average, best_match):
        """Persist all eligible grades and the completion flag in one transaction."""
        with sqlite3.connect(self.prediction_tracker.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            count = conn.execute("SELECT COUNT(*) FROM predictions WHERE round=?", (round_num,)).fetchone()[0]
            if count != expected_count:
                raise RuntimeError("대조 중 예측 목록이 변경되어 다시 확인해야 합니다")
            actual = ",".join(map(str, numbers))
            total_prize = 0  # 저장된 금액으로 합한다. 다른 실행이 먼저 채운 금액을 덮어쓰지 않는다.
            for item in results:
                key = (round_num, item["prediction_id"])
                existing = conn.execute(
                    "SELECT actual_numbers, bonus_number, prize_amount, id FROM prediction_results "
                    "WHERE round=? AND prediction_id=? ORDER BY id DESC LIMIT 1", key,
                ).fetchone()
                if existing and existing[:2] == (actual, bonus):
                    if item["prize"] and not existing[2]:
                        conn.execute("UPDATE prediction_results SET prize_amount=? WHERE id=?", (item["prize"], existing[3]))
                    total_prize += existing[2] or item["prize"]
                    continue
                total_prize += item["prize"]
                conn.execute(
                    """INSERT INTO prediction_results
                    (round,prediction_id,actual_numbers,bonus_number,match_count,bonus_match,rank,prize_amount)
                    VALUES (?,?,?,?,?,?,?,?)""",
                    (*key, actual, bonus, item["match_count"], int(item["bonus_match"]), item["rank"], item["prize"]),
                )
            conn.execute(
                "INSERT OR IGNORE INTO weekly_performance (round, prediction_count) VALUES (?,?)", (round_num, count)
            )
            updated = conn.execute(
                """UPDATE weekly_performance SET checked=1, best_match=?, best_rank=?,
                   rank_1_count=?, rank_2_count=?, rank_3_count=?, rank_4_count=?, rank_5_count=?,
                   total_prize=?, accuracy_rate=?, updated_at=CURRENT_TIMESTAMP WHERE round=?""",
                (best_match, best_rank, *(ranks[i] for i in range(1, 6)), total_prize, average, round_num),
            )
            if updated.rowcount != 1:
                raise RuntimeError("대조 완료 상태 저장 실패")

    def _update_json_result(self, round_num: int, actual_numbers: List[int],
                           bonus_number: int, results: List[Dict]):
        """JSON 파일 결과 업데이트"""
        try:
            paths = list(self.prediction_tracker.db_path.parent.glob(f"[0-9][0-9][0-9][0-9]/week_{round_num}.json"))
            if len(paths) != 1:
                if paths:
                    self.logger.warning("같은 회차의 연도별 백업이 여러 개입니다. JSON 대조 기록 보류")
                return
            json_path = paths[0]
            
            if json_path.exists():
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 결과 업데이트
                data['result'] = {
                    'checked': True,
                    'check_date': datetime.now().isoformat(),
                    'actual_numbers': actual_numbers,
                    'bonus_number': bonus_number,
                    'matches': [],
                    'best_rank': 0,
                    'total_prize': 0
                }
                
                for result in results:
                    data['result']['matches'].append({
                        'set': result['set_number'],
                        'match_count': result['match_count'],
                        'bonus_match': result['bonus_match'],
                        'rank': result['rank'],
                        'prize': result['prize']
                    })
                    
                    if result['rank'] > 0:
                        if result['rank'] < data['result']['best_rank'] or data['result']['best_rank'] == 0:
                            data['result']['best_rank'] = result['rank']
                        data['result']['total_prize'] += result['prize']
                
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                    
        except Exception as e:
            self.logger.error(f"JSON 결과 업데이트 실패: {e}")
    
    def generate_detailed_report(self, round_num: int, actual_numbers: List[int],
                                bonus_number: int, results: List[Dict],
                                rank_distribution: Dict, match_distribution: Dict,
                                total_prize: int) -> str:
        """
        상세한 대조 결과 보고서 생성
        
        Returns:
            포맷된 상세 보고서 문자열
        """
        report = []
        report.append("=" * 60)
        report.append(f"[STAT] {round_num}회차 전체 예측 대조 결과")
        report.append("=" * 60)
        report.append(f"당첨번호: {sorted(actual_numbers)} + 보너스 [{bonus_number}]")
        report.append(f"총 예측 수: {len(results)}세트")
        report.append("")
        
        # 당첨 예측 먼저 표시
        winning_predictions = [r for r in results if r['rank'] > 0]
        if winning_predictions:
            report.append("[BEST] 당첨 예측")
            report.append("-" * 60)
            for result in sorted(winning_predictions, key=lambda x: x['rank']):
                set_num = result['set_number']
                numbers = sorted(result['predicted_numbers'])
                match_count = result['match_count']
                rank = result['rank']
                prize = result['prize']
                source = result['source']
                confidence = result['confidence']
                confidence_text = f'{confidence:.1%}' if confidence is not None else '미제공'
                
                rank_emoji = {1: "[BEST]", 2: "[2nd]", 3: "[3rd]", 4: "[STAR]", 5: "[O]"}
                report.append(f"{rank_emoji.get(rank, '')} [{set_num}세트] {numbers}")
                report.append(f"   -> {match_count}개 일치, {rank}등 당첨! [PRIZE] {prize:,}원")
                report.append(f"   → 출처: {source} (신뢰도: {confidence_text})")
                report.append("")
        
        # 통계 요약
        report.append("-" * 60)
        report.append("[UP] 통계 요약")
        report.append("-" * 60)
        
        total_wins = sum(rank_distribution.values())
        win_rate = (total_wins / len(results)) * 100 if results else 0
        avg_matches = sum(r['match_count'] for r in results) / len(results)
        
        report.append(f"• 당첨률: {total_wins}/{len(results)}세트 ({win_rate:.1f}%)")
        report.append(f"• 평균 일치 개수: {avg_matches:.2f}개")
        
        if total_wins > 0:
            report.append(f"• 총 당첨금(세전, 공식 금액): {total_prize:,}원")
            report.append("")
            report.append("• 등수별 분포:")
            for rank in range(1, 6):
                if rank_distribution[rank] > 0:
                    report.append(f"  {rank}등: {rank_distribution[rank]}세트")
        
        report.append("")
        report.append("• 일치 개수 분포:")
        for match in range(7):
            if match_distribution[match] > 0:
                percentage = (match_distribution[match] / len(results)) * 100
                bar = "█" * int(percentage / 2)  # 막대 그래프
                report.append(f"  {match}개: {match_distribution[match]:3d}세트 ({percentage:5.1f}%) {bar}")
        
        # 소스별 성과
        source_stats = {}
        for result in results:
            source = result['source']
            if source not in source_stats:
                source_stats[source] = {'total': 0, 'wins': 0, 'matches': 0}
            source_stats[source]['total'] += 1
            source_stats[source]['matches'] += result['match_count']
            if result['rank'] > 0:
                source_stats[source]['wins'] += 1
        
        if len(source_stats) > 1:
            report.append("")
            report.append("• 예측 소스별 성과:")
            for source, stats in sorted(source_stats.items(), 
                                       key=lambda x: x[1]['matches']/x[1]['total'], 
                                       reverse=True):
                avg_match = stats['matches'] / stats['total']
                win_rate = (stats['wins'] / stats['total']) * 100
                report.append(f"  {source}: 평균 {avg_match:.2f}개 일치, "
                            f"{stats['wins']}/{stats['total']}세트 당첨 ({win_rate:.1f}%)")
        
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def generate_report(self, round_num: int, actual_numbers: List[int],
                        bonus_number: int, results: List[Dict],
                        rank_counts: Dict, total_prize: int) -> str:
        """
        결과 보고서 생성
        
        Returns:
            포맷된 보고서 문자열
        """
        report = []
        report.append("=" * 52)
        report.append(f"[STAT] 예측 결과 확인 - {round_num}회차")
        report.append("=" * 52)
        report.append(f"실제 당첨번호: {sorted(actual_numbers)} + 보너스 [{bonus_number}]")
        report.append("")
        
        # 각 세트별 결과
        for result in results:
            set_num = result['set_number']
            numbers = sorted(result['predicted_numbers'])
            match_count = result['match_count']
            rank = result['rank']
            prize = result['prize']
            
            report.append(f"[예측 {set_num}세트] {numbers}")
            
            if rank > 0:
                rank_emoji = {1: "[BEST]", 2: "[2nd]", 3: "[3rd]", 4: "[STAR]", 5: "[O]"}
                report.append(f"  {rank_emoji.get(rank, '')} {match_count}개 일치 -> {rank}등 당첨! [PRIZE] {prize:,}원")
            else:
                report.append(f"  [X] {match_count}개 일치 -> 미당첨")
            report.append("")
        
        # 전체 성과
        report.append("-" * 52)
        report.append("[UP] 이번 회차 성과")
        
        total_wins = sum(rank_counts.values())
        win_rate = (total_wins / 5) * 100 if total_wins > 0 else 0
        
        report.append(f"- 총 5세트 중 {total_wins}세트 당첨 ({win_rate:.0f}% 적중률)")
        
        if total_wins > 0:
            best_rank = min([r for r, c in rank_counts.items() if c > 0])
            report.append(f"- 최고 등수: {best_rank}등")
            report.append(f"- 총 당첨금: {total_prize:,}원")
        
        # 평균 일치 개수
        avg_matches = sum(r['match_count'] for r in results) / len(results)
        report.append(f"- 평균 일치 개수: {avg_matches:.1f}개")
        
        # 누적 성과
        performance = self.prediction_tracker.get_performance_summary()
        if performance['total_rounds'] > 0:
            report.append("")
            report.append(f"[STAT] 누적 성과 (최근 {performance['total_rounds']}회)")
            report.append(f"- 총 {performance['total_predictions']}세트 중 {performance['total_wins']}세트 당첨")
            report.append(f"- 누적 당첨금: {performance['total_prize']:,}원")
            report.append(f"- 평균 정확도: {performance['avg_accuracy']:.2f}개")
        
        report.append("=" * 52)
        
        return "\n".join(report)
