#!/usr/bin/env python3
"""
필터링된 풀 기반 앙상블 예측기
필터링된 조합 풀 내에서만 학습하고 예측하는 개선된 앙상블 모델
"""
import numpy as np
import pandas as pd
import logging
from typing import List, Dict, Tuple, Optional, Any
import json
import os
import pickle
if __package__:
    from .ensemble_snapshot import publish_snapshot
else:
    from ensemble_snapshot import publish_snapshot
from collections import defaultdict

# ML 라이브러리 imports
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.utils.validation import check_is_fitted
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn not available. Filtered pool ensemble predictor will work in limited mode.")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost not available. Will use alternative models.")


class FilteredPoolEnsemblePredictor:
    """필터링된 풀 기반 앙상블 예측기"""

    def __init__(self, model_dir: str = 'models/filtered_ensemble'):
        """
        Args:
            model_dir: 모델 저장 디렉토리
        """
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)

        self.models = {}
        self.scalers = {}
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.trained_round = None

        # 필터링된 풀 관련
        self.combination_to_label = {}  # 조합 -> 레이블 매핑
        self.label_to_combination = {}  # 레이블 -> 조합 매핑
        self.filtered_pool = []         # 필터링된 조합 풀
        self.pool_size = 0
        # [P2-1 2026-06-03] 학습에 사용한 feature 컬럼 순서. 예측 시 단일 조합 특징(예 81차원)을
        # 학습 차원(예 131차원)으로 reindex하는 데 필요. train에서 채워지고 save/load로 영속화한다.
        self.feature_columns = None

        # 앙상블 가중치
        self.ensemble_weights = {
            'rf': 0.4,     # Random Forest
            'xgb': 0.4,    # XGBoost
            'nn': 0.2      # Neural Network
        }

        # 특징 엔지니어링 설정 (필터링된 풀에 특화)
        self.feature_config = {
            'use_combination_features': True,    # 조합 자체의 특징
            'use_pattern_features': True,        # 패턴 특징
            'use_sequence_features': True,       # 시퀀스 특징
            'window_sizes': [5, 10, 15]         # 다양한 윈도우 크기
        }

        self.min_train_samples = 20

        if SKLEARN_AVAILABLE:
            self._initialize_models()

    def _initialize_models(self):
        """모델 초기화"""
        # Random Forest
        self.models['rf'] = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )

        # XGBoost
        if XGBOOST_AVAILABLE:
            self.models['xgb'] = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                objective='multi:softprob'
            )

        # Neural Network
        self.models['nn'] = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.01,
            learning_rate='adaptive',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.2
        )

        # Scalers
        self.scalers['features'] = StandardScaler()

        logging.info("필터링된 풀 앙상블 모델 초기화 완료")

    def set_filtered_pool(self, filtered_combinations: List[List[int]]):
        """필터링된 조합 풀 설정"""
        pool = []
        for combo in filtered_combinations:
            if isinstance(combo, str):
                # "1,2,3,4,5,6" 형식 문자열 파싱
                try:
                    nums = tuple(sorted(int(n.strip()) for n in combo.split(',')))
                    pool.append(nums)
                except (ValueError, AttributeError):
                    continue
            else:
                try:
                    pool.append(tuple(sorted(int(n) for n in combo)))
                except (ValueError, TypeError):
                    continue
        self.filtered_pool = pool
        self.pool_size = len(self.filtered_pool)

        # 조합을 정수 레이블로 매핑
        unique_combinations = list(set(self.filtered_pool))
        self.combination_to_label = {combo: idx for idx, combo in enumerate(unique_combinations)}
        self.label_to_combination = {idx: combo for idx, combo in enumerate(unique_combinations)}

        # 유사도 레이블 탐색용 샘플 (무작위 폴백 대신 최대 교집합 근사에 사용; 고정 시드로 재현성).
        # 풀이 수백만 개일 수 있어 전수 탐색은 비현실적 -> 고정 샘플(<=100K)에서 numpy 벡터화로 탐색.
        self._prepare_similarity_sample(unique_combinations)
        logging.info(f"필터링된 풀 설정 완료: {self.pool_size}개 조합, {len(unique_combinations)}개 고유 조합")

    def _prepare_similarity_sample(self, unique_combinations):
        if unique_combinations:
            n_sample = min(100_000, len(unique_combinations))
            rng = np.random.RandomState(42)
            sample_idx = rng.choice(len(unique_combinations), size=n_sample, replace=False)
            self._similar_sample_labels = sample_idx.astype(np.int64)
            self._similar_sample_pool = np.array(
                [unique_combinations[i] for i in sample_idx], dtype=np.int8)
        else:
            self._similar_sample_labels = np.array([], dtype=np.int64)
            self._similar_sample_pool = np.empty((0, 6), dtype=np.int8)


    def extract_combination_features(self, combination: List[int]) -> Dict[str, float]:
        """조합의 특징 추출"""
        features = {}

        # 기본 통계
        features['sum'] = sum(combination)
        features['mean'] = np.mean(combination)
        features['std'] = np.std(combination)
        features['min'] = min(combination)
        features['max'] = max(combination)
        features['range'] = features['max'] - features['min']

        # 홀짝 분포
        odd_count = sum(1 for n in combination if n % 2 == 1)
        features['odd_ratio'] = odd_count / 6

        # 구간별 분포 (1-9, 10-18, 19-27, 28-36, 37-45)
        for i in range(5):
            section_start = i * 9 + 1
            section_end = (i + 1) * 9
            section_count = sum(1 for n in combination if section_start <= n <= section_end)
            features[f'section_{i}_count'] = section_count / 6

        # 연속 번호
        consecutive_count = sum(1 for i in range(len(combination)-1)
                              if combination[i+1] - combination[i] == 1)
        features['consecutive_ratio'] = consecutive_count / 5

        # 간격 분석
        gaps = [combination[i+1] - combination[i] for i in range(len(combination)-1)]
        features['avg_gap'] = np.mean(gaps)
        features['max_gap'] = max(gaps)
        features['gap_std'] = np.std(gaps)

        # 소수 개수
        primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43}
        prime_count = sum(1 for n in combination if n in primes)
        features['prime_ratio'] = prime_count / 6

        # 끝자리 분포
        last_digits = [n % 10 for n in combination]
        for digit in range(10):
            features[f'last_digit_{digit}'] = last_digits.count(digit) / 6

        return features

    def extract_sequence_features(self, historical_combinations: List[List[int]],
                                target_index: int) -> Dict[str, float]:
        """시퀀스 특징 추출"""
        features = {}

        if target_index < 5:  # 최소 5개의 이전 데이터 필요
            return {f'seq_{k}': 0.0 for k in range(50)}  # 기본값

        # 최근 조합들 분석
        recent_combos = historical_combinations[max(0, target_index-15):target_index]

        # 번호별 출현 빈도
        all_numbers = []
        for combo in recent_combos:
            all_numbers.extend(combo)

        for num in range(1, 46):
            features[f'freq_{num}'] = all_numbers.count(num) / (len(recent_combos) * 6)

        # 최근 패턴 분석
        for window in self.feature_config['window_sizes']:
            if target_index >= window:
                window_combos = historical_combinations[target_index-window:target_index]
                window_numbers = []
                for combo in window_combos:
                    window_numbers.extend(combo)

                # 윈도우별 통계
                features[f'window_{window}_unique'] = len(set(window_numbers)) / 45
                features[f'window_{window}_avg_sum'] = np.mean([sum(combo) for combo in window_combos])

                # 연속성 패턴
                consecutive_patterns = 0
                for combo in window_combos:
                    consecutive_patterns += sum(1 for i in range(len(combo)-1)
                                              if combo[i+1] - combo[i] == 1)
                features[f'window_{window}_consecutive'] = consecutive_patterns / (window * 5)

        return features

    def prepare_training_data(self, historical_combinations: List[List[int]]) -> Tuple[np.ndarray, np.ndarray]:
        """학습 데이터 준비"""
        if self.pool_size == 0:
            raise ValueError("필터링된 풀이 설정되지 않았습니다.")

        features_list = []
        labels = []

        # 디버깅: 풀 매칭 통계
        exact_matches = 0
        similar_matches = 0

        for i in range(len(historical_combinations) - 1):
            # 현재 회차의 특징 추출
            current_combo = historical_combinations[i]
            combo_features = self.extract_combination_features(current_combo)
            seq_features = self.extract_sequence_features(historical_combinations, i)

            # 특징 결합
            combined_features = {**combo_features, **seq_features}
            features_list.append(combined_features)

            # 다음 회차의 조합을 레이블로 설정
            next_combo = tuple(sorted(historical_combinations[i + 1]))

            # 필터링된 풀에 있는 조합인지 확인
            if next_combo in self.combination_to_label:
                labels.append(self.combination_to_label[next_combo])
                exact_matches += 1
            else:
                # 필터링된 풀에 없는 조합은 가장 유사한 조합으로 대체
                similar_label = self._find_similar_combination_label(list(next_combo))
                labels.append(similar_label)
                similar_matches += 1

        # 디버깅 정보 로깅
        total_samples = len(historical_combinations) - 1
        logging.debug(f"학습 데이터 매칭 통계: 정확 매칭 {exact_matches}/{total_samples} ({exact_matches/total_samples*100:.1f}%), "
                     f"유사 매칭 {similar_matches}/{total_samples} ({similar_matches/total_samples*100:.1f}%)")

        # DataFrame으로 변환
        features_df = pd.DataFrame(features_list)
        features_df = features_df.fillna(0)  # NaN 값 처리

        # 학습에 사용한 feature 컬럼 순서를 보존 -> 예측 시 동일 순서로 reindex (차원/순서 불일치 방지)
        # extract_sequence_features는 분기(target_index<5 등)마다 키 집합이 달라질 수 있어 필수.
        self.feature_columns = list(features_df.columns)

        return features_df.values, np.array(labels)

    def _find_similar_combination_label(self, combo: List[int]) -> int:
        """입력 조합과 교집합이 가장 큰 풀 조합의 레이블 반환 (벡터화 최대 교집합).

        과거 당첨번호가 필터링 풀에 정확히 없을 때(대부분) 사용한다. 과거에는 무작위 인덱스를
        반환했으나, 이는 (특징 X, 레이블 y) 쌍에서 y를 노이즈로 만들어 학습 신호를 약화시켰다.
        풀 전체 선형 탐색은 비현실적이므로 set_filtered_pool에서 만든 고정 샘플(<=100K)에서
        numpy 벡터 연산으로 최대 교집합 조합을 찾는다(무작위보다 학습 신호가 의미 있음).
        """
        sample = getattr(self, '_similar_sample_pool', None)
        if sample is None or len(sample) == 0:
            all_labels = list(self.combination_to_label.values())
            return int(all_labels[0]) if all_labels else 0
        target = np.array(sorted({int(x) for x in combo}), dtype=np.int8)
        overlap = np.isin(sample, target).sum(axis=1)  # 각 샘플 조합과의 교집합 크기
        best = int(np.argmax(overlap))
        return int(self._similar_sample_labels[best])

    def train_with_filtered_pool(self, historical_combinations: List[List[int]],
                                filtered_combinations: List[List[int]],
                                test_size: float = 0.2):
        """필터링된 풀을 사용한 앙상블 모델 학습"""
        if not SKLEARN_AVAILABLE:
            logging.error("scikit-learn이 설치되지 않아 학습할 수 없습니다.")
            return

        logging.info("필터링된 풀 기반 앙상블 모델 학습 시작...")

        # 필터링된 풀 설정
        self.set_filtered_pool(filtered_combinations)

        # 데이터 부족 체크
        if len(historical_combinations) < self.min_train_samples:
            logging.error(f"학습 데이터 부족: {len(historical_combinations)}개")
            return {}

        # 특징 추출
        X, y = self.prepare_training_data(historical_combinations)

        if len(X) == 0:
            logging.error("추출된 특징이 없습니다.")
            return {}

        unique_labels = len(np.unique(y))
        logging.info(f"특징 데이터 shape: {X.shape}, 레이블 수: {unique_labels}")

        # 레이블이 2개 미만이면 학습 불가 (XGBoost num_class 에러 방지)
        if unique_labels < 2:
            logging.error(f"레이블 수가 부족합니다 ({unique_labels}개). 최소 2개 필요. 학습을 건너뜁니다.")
            logging.error("→ 필터링된 풀이 너무 작거나 모든 조합이 동일한 레이블로 매핑됨")
            return {}

        # 레이블 인코딩 - XGBoost 'Invalid classes' 에러 방지
        # y가 0부터 시작하는 연속적인 정수가 아닐 수 있으므로 LabelEncoder로 변환
        self.scalers['label_encoder'] = LabelEncoder()
        y = self.scalers['label_encoder'].fit_transform(y)
        logging.debug(f"레이블 인코딩 완료: {len(self.scalers['label_encoder'].classes_)}개 클래스 (0~{max(y)})")

        # 스케일링
        X_scaled = self.scalers['features'].fit_transform(X)

        # 학습/테스트 분할 (시계열 순서 유지)
        # 시계열 데이터이므로 shuffle=False 필수 (미래 데이터 누수 방지)
        # stratify는 shuffle=False와 호환되지 않으므로 제거
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, shuffle=False
        )
        logging.debug(f"시계열 순서 유지 분할 (shuffle=False): 학습 {len(X_train)}개, 테스트 {len(X_test)}개")

        # 각 모델 학습
        results = {}
        self._eval_reliable = True  # 정상 평가 가정 (아래 더미 폴백 시 False)

        # 테스트 세트에서 학습 세트에 없는 클래스 필터링 (Invalid classes 에러 방지)
        train_classes = set(y_train)
        test_mask = np.isin(y_test, list(train_classes))
        X_test_filtered = X_test[test_mask]
        y_test_filtered = y_test[test_mask]

        if len(y_test_filtered) == 0:
            # 모든 테스트 클래스가 학습에 없음 - 전체 데이터로 학습만 진행(검증 불가).
            # 아래의 임시 평가셋은 학습 데이터 일부를 재사용하므로 accuracy는 신뢰할 수 없다 -> eval_reliable=False.
            logging.warning("테스트 세트에 학습 클래스가 없어 평가를 건너뜀(검증 불가). 전체 데이터로 학습합니다. "
                            "(이 경우 accuracy는 신뢰 불가로 표시됨)")
            X_train, y_train = X_scaled, y
            X_test_filtered, y_test_filtered = X_scaled[:10], y[:10]  # 평가 코드 동작용 임시(신뢰 불가)
            self._eval_reliable = False
        elif len(y_test_filtered) < len(y_test):
            skipped = len(y_test) - len(y_test_filtered)
            logging.debug(f"테스트 세트에서 {skipped}개 샘플 제외 (학습에 없는 클래스)")

        # ★ 핵심 수정: XGBoost multi:softprob용 연속적 레이블 재인코딩
        # train_test_split 후 y_train에 갭이 있을 수 있음 (예: [0,2,5,7])
        # XGBoost는 연속적인 레이블 [0,1,2,3...]을 요구함
        train_label_encoder = LabelEncoder()
        y_train_continuous = train_label_encoder.fit_transform(y_train)
        # 모델이 실제 학습되는 레이블 공간(E2). 예측 시 model.classes_(E2) -> E1 -> pool index
        # 순으로 정확히 역변환하기 위해 보존한다. (과거: 예측 시 E1로 잘못 역변환 -> 확률 오배치)
        self.scalers['train_label_encoder'] = train_label_encoder

        # y_test_filtered도 같은 인코더로 변환 (학습에 있는 클래스만 포함됨이 보장됨)
        try:
            y_test_continuous = train_label_encoder.transform(y_test_filtered)
        except ValueError as e:
            # 예외 발생 시 (테스트에 학습에 없는 클래스 있음) - 해당 샘플 제외
            logging.warning(f"테스트 레이블 변환 실패, 추가 필터링: {e}")
            valid_mask = np.isin(y_test_filtered, train_label_encoder.classes_)
            X_test_filtered = X_test_filtered[valid_mask]
            y_test_filtered = y_test_filtered[valid_mask]
            if len(y_test_filtered) == 0:
                logging.warning("필터링 후 테스트 데이터 없음 - 더미 데이터 사용")
                X_test_filtered = X_train[:10]
                y_test_continuous = y_train_continuous[:10]
            else:
                y_test_continuous = train_label_encoder.transform(y_test_filtered)

        num_classes = len(train_label_encoder.classes_)
        logging.debug(f"연속 레이블 재인코딩 완료: {num_classes}개 클래스 (0~{num_classes-1})")

        # Random Forest
        logging.info("Random Forest 학습 중...")
        self.models['rf'].fit(X_train, y_train_continuous)
        rf_pred = self.models['rf'].predict(X_test_filtered)
        results['rf'] = {
            'accuracy': accuracy_score(y_test_continuous, rf_pred),
            'feature_importance': self.models['rf'].feature_importances_
        }

        # XGBoost
        if XGBOOST_AVAILABLE and 'xgb' in self.models:
            logging.info("XGBoost 학습 중...")
            self.models['xgb'].fit(X_train, y_train_continuous)
            xgb_pred = self.models['xgb'].predict(X_test_filtered)
            results['xgb'] = {
                'accuracy': accuracy_score(y_test_continuous, xgb_pred)
            }

        # Neural Network
        logging.info("Neural Network 학습 중...")
        try:
            # NN 모델이 None인지 먼저 확인
            if self.models.get('nn') is None:
                logging.warning("NN 모델이 None입니다. RF와 XGBoost만 사용합니다.")
                results['nn'] = {'accuracy': 0.0}
            else:
                self.models['nn'].fit(X_train, y_train_continuous)
                nn_pred = self.models['nn'].predict(X_test_filtered)
                results['nn'] = {
                    'accuracy': accuracy_score(y_test_continuous, nn_pred)
                }
        except Exception as e:
            logging.warning(f"Neural Network 학습 실패: {e}")
            results['nn'] = {'accuracy': 0.0}
            # 실패 시 None으로 설정하여 다음 예측에서 스킵
            self.models['nn'] = None

        # 평가가 신뢰 불가(더미 평가셋)였으면 accuracy를 None으로 표시하여 오해를 방지
        if not getattr(self, '_eval_reliable', True):
            for _m in results.values():
                if isinstance(_m, dict) and 'accuracy' in _m:
                    _m['accuracy'] = None
            results['eval_reliable'] = False
        else:
            results['eval_reliable'] = True

        self.is_trained = True

        # 모델 저장
        self.save_models()

        logging.info("필터링된 풀 기반 앙상블 모델 학습 완료")
        return results

    def predict_from_filtered_pool(self, historical_combinations: List[List[int]],
                                  filtered_combinations: List[List[int]],
                                  num_predictions: int = 10) -> List[Dict[str, Any]]:
        """필터링된 풀에서 예측"""
        if not SKLEARN_AVAILABLE or not self.is_trained:
            logging.warning("모델이 준비되지 않았습니다.")
            return self._random_predictions_from_pool(filtered_combinations, num_predictions)

        # 필터링된 풀 설정 (기존과 다르면 업데이트)
        if len(filtered_combinations) != self.pool_size:
            logging.warning("필터링된 풀이 변경되었습니다. 재학습이 필요할 수 있습니다.")
            return self._random_predictions_from_pool(filtered_combinations, num_predictions)

        # 최신 특징 추출
        latest_combo = historical_combinations[-1]
        combo_features = self.extract_combination_features(latest_combo)
        seq_features = self.extract_sequence_features(historical_combinations, len(historical_combinations)-1)

        # 특징 결합 후, 학습 시 컬럼 순서로 reindex하여 차원/순서 불일치 방지
        # (extract_sequence_features의 분기에 따라 키 집합이 달라질 수 있으므로 필수)
        combined_features = {**combo_features, **seq_features}
        if getattr(self, 'feature_columns', None):
            row = pd.DataFrame([combined_features]).reindex(columns=self.feature_columns, fill_value=0)
            feature_vector = row.fillna(0).values
        else:
            feature_vector = np.array([list(combined_features.values())])

        # 스케일링
        if hasattr(self.scalers['features'], 'mean_'):
            feature_vector = self.scalers['features'].transform(feature_vector)

        # 앙상블 예측
        predictions_prob = self._ensemble_predict_proba(feature_vector)

        # 상위 예측 결과 생성
        predictions = []
        top_labels = np.argsort(predictions_prob)[::-1]  # 내림차순 정렬

        # [log-analysis-1] 과거: 상위 num_predictions개 레이블만 검토 -> 그 레이블들이 현재 풀
        # 매핑(label_to_combination)과 불일치하면 매핑 가능한 하위 레이블이 있어도 0개로 폴백.
        # 개선: 전체 랭킹을 순회하며 매핑 가능한 레이블을 num_predictions개 모을 때까지 수집해
        # 불필요한 랜덤 폴백을 줄이고, 0개일 때는 '왜 0인지'(풀 매핑 전부 불일치)를 진단 로깅한다.
        considered = 0
        unmapped = 0
        for label in top_labels:
            if len(predictions) >= num_predictions:
                break
            considered += 1
            if label in self.label_to_combination:
                combination = list(self.label_to_combination[label])
                confidence = float(predictions_prob[label])

                predictions.append({
                    'numbers': combination,
                    'confidence': confidence,
                    'pool_label': label,
                    'source': 'filtered_pool_ensemble'
                })
            else:
                unmapped += 1

        # 앙상블 확률 기반 선택 결과가 0개인 경우: 어느 경로에서 0이 났는지 진단 후
        # 필터링된 풀에서 랜덤 선택으로 대체 (실제 ML 풀, 더미 아님)
        if len(predictions) == 0:
            logging.warning(
                f"앙상블 확률 기반 선택 결과가 0개 - 모델 출력 레이블이 현재 풀 매핑과 전혀 일치하지 않음 "
                f"(검토 {considered}개 전부 미매핑, label_to_combination 크기={len(self.label_to_combination)}). "
                f"필터링된 풀에서 랜덤 선택으로 대체합니다."
            )
            return self._random_predictions_from_pool(
                [list(combo) for combo in self.filtered_pool],
                num_predictions
            )

        return predictions

    def _ensemble_predict_proba(self, X: np.ndarray) -> np.ndarray:
        """앙상블 확률 예측"""
        ensemble_proba = np.zeros(len(self.label_to_combination))

        # 레이블 역변환: 모델 출력은 E2(train_label_encoder) 공간 -> E1(label_encoder, 풀 인코딩)
        # -> 원본 pool index(label_to_combination 키) 순으로 정확히 역변환해야 한다.
        pool_encoder = self.scalers.get('label_encoder')          # E1
        train_encoder = self.scalers.get('train_label_encoder')   # E2 (모델이 실제 학습된 공간)

        total_weight = 0
        for model_name, model in self.models.items():
            try:
                check_is_fitted(model)
                proba = model.predict_proba(X)[0]

                # 모든 클래스에 대한 확률 확보 (일부 모델은 모든 클래스를 보지 못할 수 있음)
                full_proba = np.zeros(len(self.label_to_combination))
                classes = model.classes_

                for i, encoded_label in enumerate(classes):
                    lbl = encoded_label
                    # 1) 모델 출력(E2 연속 레이블) -> E1 공간(전체 풀 인코딩 레이블)
                    if train_encoder is not None:
                        try:
                            lbl = train_encoder.inverse_transform([int(lbl)])[0]
                        except (ValueError, IndexError):
                            pass
                    # 2) E1 공간 -> 원본 pool index (label_to_combination 키)
                    if pool_encoder is not None:
                        try:
                            lbl = pool_encoder.inverse_transform([int(lbl)])[0]
                        except (ValueError, IndexError):
                            pass
                    original_label = int(lbl)

                    if 0 <= original_label < len(full_proba):
                        full_proba[original_label] = proba[i]

                weight = self.ensemble_weights.get(model_name, 0)
                ensemble_proba += full_proba * weight
                total_weight += weight

            except Exception as e:
                logging.debug(f"{model_name} 예측 실패: {e}")
                continue

        if total_weight > 0:
            ensemble_proba /= total_weight

        return ensemble_proba

    def _random_predictions_from_pool(self, filtered_combinations: List[List[int]],
                                    num_predictions: int) -> List[Dict[str, Any]]:
        """필터링된 풀에서 랜덤 예측 (폴백 메서드)"""
        predictions = []
        selected_indices = np.random.choice(
            len(filtered_combinations),
            min(num_predictions, len(filtered_combinations)),
            replace=False
        )

        for i, idx in enumerate(selected_indices):
            predictions.append({
                'numbers': filtered_combinations[idx],
                'confidence': 1.0 / len(filtered_combinations),
                'pool_label': idx,
                'source': 'random_from_pool'
            })

        return predictions

    def save_models(self):
        """Publish models, transforms, pool mappings and training metadata together."""
        snapshot = {
            'version': 1,
            'models': self.models,
            'scalers': self.scalers,
            'combination_to_label': self.combination_to_label,
            'label_to_combination': self.label_to_combination,
            'filtered_pool': self.filtered_pool,
            'ensemble_weights': self.ensemble_weights,
            'feature_config': self.feature_config,
            'is_trained': self.is_trained,
            'pool_size': self.pool_size,
            'trained_round': self.trained_round,
            'feature_columns': self.feature_columns,
        }
        publish_snapshot(os.path.join(self.model_dir, 'filtered_ensemble_snapshot.pkl'), snapshot)

    def _read_legacy_models(self):
        # Read every required part before accepting a legacy training stamp.
        with open(os.path.join(self.model_dir, 'ensemble_config_filtered.json'), encoding='utf8') as stream:
            snapshot = json.load(stream)
        with open(os.path.join(self.model_dir, 'pool_mapping.pkl'), 'rb') as stream:
            snapshot.update(pickle.load(stream))
        with open(os.path.join(self.model_dir, 'scalers_filtered.pkl'), 'rb') as stream:
            snapshot['scalers'] = pickle.load(stream)
        snapshot['models'] = {}
        for name in ('rf', 'nn', 'xgb') if XGBOOST_AVAILABLE else ('rf', 'nn'):
            with open(os.path.join(self.model_dir, f'{name}_filtered.pkl'), 'rb') as stream:
                snapshot['models'][name] = pickle.load(stream)
        return snapshot

    def load_models(self):
        """Reject partial or incompatible generations and leave fresh trainable models."""
        self.is_trained = False
        self.trained_round = None
        path = os.path.join(self.model_dir, 'filtered_ensemble_snapshot.pkl')
        try:
            if os.path.isfile(path):
                with open(path, 'rb') as stream:
                    snapshot = pickle.load(stream)
                if snapshot['version'] != 1:
                    raise ValueError('Unsupported filtered ensemble snapshot')
            else:
                snapshot = self._read_legacy_models()
            models = snapshot['models']
            if models.get('rf') is None or (XGBOOST_AVAILABLE and models.get('xgb') is None):
                raise ValueError('Missing required model')
            # The training path can explicitly disable the optional NN after a fit error.
            if 'nn' not in models or 'features' not in snapshot['scalers']:
                raise ValueError('Missing model or scaler')
            if snapshot['is_trained'] and not snapshot.get('feature_columns'):
                raise ValueError('Missing feature columns')
            if len(snapshot['filtered_pool']) != snapshot['pool_size']:
                raise ValueError('Pool size mismatch')
            self.models = models
            self.scalers = snapshot['scalers']
            self.combination_to_label = snapshot['combination_to_label']
            self.label_to_combination = snapshot['label_to_combination']
            self._prepare_similarity_sample(self.label_to_combination)
            self.filtered_pool = snapshot['filtered_pool']
            self.pool_size = snapshot['pool_size']
            self.feature_columns = snapshot.get('feature_columns')
            self.ensemble_weights = snapshot.get('ensemble_weights', self.ensemble_weights)
            self.feature_config = snapshot.get('feature_config', self.feature_config)
            self.is_trained = bool(snapshot['is_trained'])
            self.trained_round = snapshot.get('trained_round') if self.is_trained else None
        except Exception as exc:
            logging.warning("필터 풀 앙상블 모델 로드 실패, 재학습 필요: %s", exc)
            self.models = {}
            self.scalers = {}
            self.feature_columns = None
            self.set_filtered_pool([])
            self._initialize_models()

    def update_hyperparameters(self, params=None, xgb_params_legacy=None, nn_params_legacy=None):
        """하이퍼파라미터 업데이트 (두 호출 형식 모두 지원 - 호출부 호환).

        [2026-06-13 수정] 과거 이 메서드는 접두사 단일 dict 1개만 받았는데(인터페이스 IMLPredictor 규약),
        레거시 튜너(auto_ml_optimizer.py / hyperparameter_tuner.py)는 옛 ensemble_predictor.EnsemblePredictor
        용으로 `update_hyperparameters(rf_params, xgb_params, nn_params)`(접두사 없는 3개 위치인자)로 호출했다.
        main.py가 production 예측기로 이 FilteredPool 클래스를 넘기면서 매 Optuna trial이
        'takes 2 positional arguments but 4 were given'으로 실패했다(앙상블 하이퍼파라미터 튜닝 전체 no-op).
        -> 두 형식을 모두 수용해 호출부/옛 클래스를 건드리지 않고 호환성 복원.

        형식:
          (1) 권장/인터페이스: update_hyperparameters({'rf_n_estimators':.., 'xgb_max_depth':.., 'nn_alpha':..})
          (2) 레거시 3-dict:   update_hyperparameters(rf_params, xgb_params, nn_params)  # 접두사 없는 dict
        """
        # (2) 레거시 3-dict 위치인자 -> 접두사 단일 dict로 병합해 (1)과 동일 경로로 처리
        if xgb_params_legacy is not None or nn_params_legacy is not None:
            merged = {}
            for k, v in (params or {}).items():
                merged[f'rf_{k}'] = v
            for k, v in (xgb_params_legacy or {}).items():
                merged[f'xgb_{k}'] = v
            for k, v in (nn_params_legacy or {}).items():
                merged[f'nn_{k}'] = v
            params = merged
        params = params or {}

        # Random Forest 파라미터 업데이트
        rf_params = {k.replace('rf_', ''): v for k, v in params.items() if k.startswith('rf_')}
        if rf_params:
            self.models['rf'].set_params(**rf_params)

        # XGBoost 파라미터 업데이트
        xgb_params = {k.replace('xgb_', ''): v for k, v in params.items() if k.startswith('xgb_')}
        if xgb_params and XGBOOST_AVAILABLE and 'xgb' in self.models:
            self.models['xgb'].set_params(**xgb_params)

        # Neural Network 파라미터 업데이트
        nn_params = {k.replace('nn_', ''): v for k, v in params.items() if k.startswith('nn_')}
        if nn_params:
            self.models['nn'].set_params(**nn_params)

        # 앙상블 가중치 업데이트
        if 'ensemble_weights' in params:
            self.ensemble_weights.update(params['ensemble_weights'])

        self.is_trained = False  # 재학습 필요
        logging.info(f"필터링된 풀 앙상블 하이퍼파라미터 업데이트: {params}")

    def apply_best_params(self, best_params: Dict[str, Any]):
        """Optuna 최적 파라미터 적용 (접두사 rf_/xgb_/nn_ 키 단일 dict).

        [2026-06-13 수정] AutoMLOptimizer(auto_ml_optimizer.py:181)가 study.best_params(접두사 키)를
        그대로 넘긴다. 과거 이 메서드 부재로 update_hyperparameters 시그니처 수정 직후
        "'FilteredPoolEnsemblePredictor' object has no attribute 'apply_best_params'"가 발생했다.
        update_hyperparameters가 접두사 단일 dict를 수용하므로 그대로 위임한다(옛 ensemble_predictor와 동일 의미).
        """
        self.update_hyperparameters(best_params)
        logging.info(f"[FilteredPool] 최적 파라미터 적용 완료: {list(best_params.keys())}")

    # ============================================================================
    # Backward Compatibility Wrappers for main.py
    # ============================================================================

    def train(self, winning_numbers: List[str], test_size: float = 0.2) -> Optional[Dict[str, Any]]:
        """
        Backward compatibility wrapper for main.py
        Converts winning_numbers (string format) to historical combinations and trains the model

        Args:
            winning_numbers: List of winning number strings (e.g., ["1,2,3,4,5,6"])
            test_size: Test set ratio (not used in filtered pool approach)

        Returns:
            Optional[Dict[str, Any]]: Evaluation metrics (always returns None for compatibility)
        """
        try:
            # Convert string format to list of integers
            historical_combinations = []
            for wn_str in winning_numbers:
                if isinstance(wn_str, str):
                    numbers = [int(n.strip()) for n in wn_str.split(',')]
                    historical_combinations.append(numbers[:6])  # Only first 6 numbers (exclude bonus)
                elif isinstance(wn_str, (list, tuple)):
                    historical_combinations.append(list(wn_str[:6]))

            # For backward compatibility, we need a filtered pool
            # Use a default filter strategy or load from cache
            # In real usage, the filtered pool should be provided by FilterManager
            from src.core.integrated_filter_manager import IntegratedFilterManager
            from src.core.db_manager import DatabaseManager

            logging.info("필터링된 풀 생성 중 (backward compatibility mode)...")
            db_manager = DatabaseManager()
            filter_manager = IntegratedFilterManager(db_manager)

            # Get filtered combinations (this might take time on first run)
            filtered_combinations = filter_manager.get_filtered_combinations()

            if not filtered_combinations:
                logging.warning("필터링된 조합 풀이 비어있습니다. 학습을 건너뜁니다.")
                return None

            # Train with filtered pool
            self.train_with_filtered_pool(historical_combinations, filtered_combinations, test_size)

            # Return None for compatibility (original returns evaluation metrics)
            return None

        except Exception as e:
            # 스택 트레이스 포함 기록 (조용한 은폐 방지)
            logging.exception(f"Backward compatibility train() 실패: {e}")
            return None

    def predict_next_numbers(self, winning_numbers: List[str],
                            num_predictions: int = 10) -> List[Dict[str, Any]]:
        """
        Backward compatibility wrapper for main.py
        Converts winning_numbers (string format) and calls predict_from_filtered_pool

        Args:
            winning_numbers: List of winning number strings (e.g., ["1,2,3,4,5,6"])
            num_predictions: Number of predictions to generate

        Returns:
            List[Dict[str, Any]]: Predictions with numbers, confidence, etc.
        """
        try:
            # Convert string format to list of integers
            historical_combinations = []
            for wn_str in winning_numbers:
                if isinstance(wn_str, str):
                    numbers = [int(n.strip()) for n in wn_str.split(',')]
                    historical_combinations.append(numbers[:6])  # Only first 6 numbers
                elif isinstance(wn_str, (list, tuple)):
                    historical_combinations.append(list(wn_str[:6]))

            # Check if we have a filtered pool set
            if not self.filtered_pool:
                # filtered_pool이 없으면 DB에서 필터링된 조합을 가져와 설정 시도
                logging.warning("filtered_pool이 비어 있습니다. IntegratedFilterManager에서 조합 로드 시도...")
                try:
                    from src.core.integrated_filter_manager import IntegratedFilterManager
                    from src.core.db_manager import DatabaseManager
                    db_manager = DatabaseManager()
                    filter_manager = IntegratedFilterManager(db_manager)
                    loaded_pool = filter_manager.get_filtered_combinations()
                    if loaded_pool:
                        self.set_filtered_pool(loaded_pool)
                        logging.info(f"filtered_pool 로드 완료: {self.pool_size}개 조합")
                    else:
                        logging.error("필터링된 조합을 가져올 수 없습니다. 앙상블 예측 불가")
                        return []
                except Exception as load_e:
                    logging.error(f"filtered_pool 로드 실패: {load_e}. 앙상블 예측 불가")
                    return []

            # Use the advanced scoring-based prediction
            return self.predict_from_filtered_pool(
                historical_combinations,
                self.filtered_pool,
                num_predictions
            )

        except Exception as e:
            # 스택 트레이스 포함 기록 (조용한 은폐 방지). 빈 리스트 반환은 NO FAKE DATA 정책 유지.
            logging.exception(f"Backward compatibility predict_next_numbers() 실패: {e}")
            return []  # 빈 리스트 반환 (NO FAKE DATA 정책, caller가 처리)


def main():
    """테스트 및 시연"""
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    from src.core.db_manager import DatabaseManager
    from src.core.filter_manager import FilterManager

    # 데이터베이스에서 당첨번호 로드
    db_manager = DatabaseManager()
    historical_data = db_manager.get_all_winning_numbers()

    if len(historical_data) < 50:
        print(f"데이터 부족: {len(historical_data)}개 (최소 50개 필요)")
        return

    # 과거 당첨번호를 리스트로 변환
    historical_combinations = []
    for combo_str in historical_data:
        numbers = [int(n) for n in combo_str.split(',')]
        historical_combinations.append(numbers)

    # 필터링된 조합 생성 (예시)
    print("필터링된 조합 생성 중...")
    filtered_combinations = []
    try:
        filter_manager = FilterManager(db_manager)
        all_combinations = filter_manager.generate_all_combinations()
        filtered_results = filter_manager.apply_all_filters(all_combinations[:50000])  # 테스트용
        filtered_combinations = [[int(n) for n in combo.split(',')] for combo in filtered_results]
    except Exception as e:
        logging.error(f"예측 생성 실패: {e}")
        # 폴백: 랜덤 조합 생성
        import random
        for _ in range(5000):
            combo = sorted(random.sample(range(1, 46), 6))
            filtered_combinations.append(combo)

    print(f"필터링된 조합 수: {len(filtered_combinations)}개")

    # 필터링된 풀 앙상블 예측기 생성
    predictor = FilteredPoolEnsemblePredictor()

    # 데이터 분할
    train_size = int(len(historical_combinations) * 0.8)
    train_data = historical_combinations[:train_size]
    test_data = historical_combinations[train_size:]

    print(f"학습 데이터: {len(train_data)}개")
    print(f"테스트 데이터: {len(test_data)}개")

    # 모델 학습
    print("\n필터링된 풀 기반 앙상블 학습 시작...")
    results = predictor.train_with_filtered_pool(
        train_data,
        filtered_combinations,
        test_size=0.2
    )

    if results:
        print("\n학습 결과:")
        for model_name, metrics in results.items():
            print(f"{model_name}: 정확도 {metrics['accuracy']:.4f}")

    # 예측 수행
    print("\n다음 회차 예측...")
    predictions = predictor.predict_from_filtered_pool(
        historical_combinations,
        filtered_combinations,
        num_predictions=5
    )

    print("\n예측 결과 (신뢰도 순):")
    for i, pred in enumerate(predictions, 1):
        numbers = pred['numbers']
        confidence = pred['confidence']
        source = pred['source']
        print(f"{i}. {numbers} (신뢰도: {confidence:.4f}, 출처: {source})")


if __name__ == "__main__":
    main()
