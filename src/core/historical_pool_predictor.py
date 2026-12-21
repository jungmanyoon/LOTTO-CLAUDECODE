"""Retain every historically allowed combination; use extremeness only to rank tickets."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
import zlib

import numpy as np

from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor
from src.core.extremeness_scorer import ExtremenessScorer
from src.core.historical_filter_policy import HistoricalFilterPolicy


class HistoricalPoolPredictor(ExtremenessPoolPredictor):
    """Historical rare-pattern rules define the pool, with no fixed-K score pruning.

    Base predictor arguments remain accepted for compatibility. ``target_K`` is
    replaced by the actual retained pool size after construction. Historical
    extremeness scores are soft ticket-quality preferences within that pool.
    """

    def __init__(
        self,
        db_manager,
        *args,
        policy_config_path="configs/historical_filter_policy.yaml",
        policy_cache_dir="cache/historical_filters",
        **kwargs,
    ):
        super().__init__(db_manager, *args, **kwargs)
        root = Path(self._project_root())
        config = Path(policy_config_path)
        self.policy_config_path = config if config.is_absolute() else root / config
        policy_cache = Path(policy_cache_dir)
        policy_cache = policy_cache if policy_cache.is_absolute() else root / policy_cache
        self.policy_cache_dir = policy_cache
        self.policy_engine = HistoricalFilterPolicy(
            db_manager, config_path=str(self.policy_config_path), cache_dir=str(policy_cache)
        )
        self._historical_policy = None
        self._pool_filter_diagnostics = None
        self._loaded_pool_fingerprint = None
        self._requested_train_until = None

    def _pool_fingerprint(self, policy: dict) -> str:
        """Hash policy identity and full code/config contents, avoiding mtime collisions."""
        core = Path(__file__).resolve().parent
        weights = Path(self.weights_path)
        if not weights.is_absolute():
            weights = Path(self._project_root()) / weights
        files = {
            "predictor": Path(__file__),
            "base_predictor": core / "extremeness_pool_predictor.py",
            "scorer": core / "extremeness_scorer.py",
            "tail_scorer": core / "tail_probability_scorer.py",
            "policy_engine": core / "historical_filter_policy.py",
            "policy_config": self.policy_config_path,
            "weights": weights,
        }
        payload = {
            "policy_fingerprint": str(policy["fingerprint"]),
            "train_until": int(policy["train_until"]),
            "scoring_method": self.scoring_method,
            "contents": {
                name: hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                for name, path in files.items()
            },
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _log_historical_pool(self):
        metrics = self._pool_filter_diagnostics
        policy = self._historical_policy or {}
        if policy.get("strategy") == "joint_occurrence":
            logging_status = policy.get("combined", {}).get("selected_strategy", "off")
            self.logger.info("[공동 정책] 적용=%s, 상태=%s; 발생률과 누적 탈락률은 별도 측정", logging_status, policy.get("status"))
            for report in policy.get("validation", []):
                self.logger.info(
                    "[공동 검증] %s: 실제 당첨조합 %s/%s 보존; 후보 보존 추정 %.3f%%; 채택=%s",
                    report["name"],
                    report["draws_retained"],
                    report["draws"],
                    100 * (1 - report["reference_removal_estimate"]),
                    report["passed"],
                )
            if not policy["rules"]:
                self.logger.info("[공동 정책] 검증을 통과한 제외 조건 없음. 후보 제거를 강제하지 않습니다.")
        occurrence = policy.get("strategy") == "occurrence_exclusion"
        # 발생률 제외 전략은 규칙 820개 목록 대신 아래 [패턴 장부]로 값별 제외 내역을 보여준다.
        log_rule = self.logger.debug if occurrence else self.logger.info
        remaining = metrics["total_combinations"]
        for rule in metrics.get("rules", []):
            remaining -= rule["marginal_removed_count"]
            log_rule(
                "[필터별 제거] %s: 단독 %s, 중복 제외 후 추가 %s, 남은 후보 %s",
                rule.get("family", rule.get("feature")),
                f"{rule['raw_removed_count']:,}",
                f"{rule['marginal_removed_count']:,}",
                f"{remaining:,}",
            )
        self.logger.info(
            "[역사패턴 풀] %s회까지 학습: 희귀 패턴 %s개 제거, %s개 전체 유지 (점수에 의한 추가 제거 없음)",
            self._train_until,
            f"{metrics['rejected_combinations']:,}",
            f"{metrics['retained_combinations']:,}",
        )
        if occurrence and self._requested_train_until is None:
            # 운영 예측에서만 표시한다. 백테스트가 과거 회차마다 풀을 만들 때는 생략한다.
            from src.core.pattern_ledger import log_pattern_ledger

            log_pattern_ledger(self.logger, policy, metrics, self.policy_cache_dir / "pattern_ledger")

    def _publish_pool_status(self):
        """Publish exact current-production counts without overwriting them in backtests."""
        if self._requested_train_until is not None:
            return
        from src.core.historical_filter_policy import _write_json

        try:
            _write_json(self.policy_cache_dir / "latest_pool.json", self._pool_filter_diagnostics)
        except (OSError, TypeError, ValueError) as exc:
            self.logger.warning("[역사패턴 풀] 상태 요약 저장 생략: %s", exc)

    def build_pool(self, train_until=None, force=False) -> int:
        """Refresh learned rules before any cache hit, then retain all rule survivors."""
        self._requested_train_until = train_until
        policy = self.policy_engine.ensure(train_until=train_until, force=force)
        cutoff = int(policy["train_until"])
        if train_until is not None and cutoff > int(train_until):
            raise ValueError("Historical policy training cutoff exceeds the requested round")
        fingerprint = self._pool_fingerprint(policy)
        self._historical_policy = policy
        self._train_until = cutoff
        if not force and self._loaded_pool_fingerprint == fingerprint and self._pool_combos is not None:
            self._publish_pool_status()
            return len(self._pool_combos)

        cache_dir = Path(self.cache_dir)
        if not cache_dir.is_absolute():
            cache_dir = Path(self._project_root()) / cache_dir
        cache_path = cache_dir / f"historical_pool_{cutoff}_{fingerprint}.npz"
        if not force and cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as archive:
                    combos, quality = archive["combos"], archive["quality"]
                    if (
                        str(archive["fingerprint"]) != fingerprint
                        or combos.ndim != 2
                        or combos.shape[1] != 6
                        or len(combos) == 0
                        or quality.shape != (len(combos),)
                        or not np.isfinite(quality).all()
                    ):
                        raise ValueError("Historical pool cache has inconsistent contents")
                    diagnostics = json.loads(str(archive["diagnostics"]))
                self._pool_combos, self._pool_quality = combos, quality
                self._pool_filter_diagnostics = diagnostics
                self._loaded_pool_fingerprint = fingerprint
                self.target_K = len(combos)
                self._log_historical_pool()
                self._publish_pool_status()
                return self.target_K
            except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, EOFError, zlib.error) as exc:
                self.logger.warning("[역사패턴 풀] 캐시 재계산: %s", exc)

        all_combos = ExtremenessScorer.all_combinations()
        eligible_idx, diagnostics = self.policy_engine.filter_pool(all_combos, policy, batch_size=100000)
        eligible_idx = np.asarray(eligible_idx)
        if eligible_idx.ndim != 1 or not np.issubdtype(eligible_idx.dtype, np.integer):
            raise ValueError("Historical policy must return one-dimensional integer pool indices")
        if len(eligible_idx) == 0:
            raise RuntimeError("Historical pattern rules excluded every combination; no prediction can be issued")
        if np.any(eligible_idx < 0) or np.any(eligible_idx >= len(all_combos)):
            raise ValueError("Historical policy returned out-of-range pool indices")

        history = sorted((int(rnd), numbers) for rnd, numbers, _ in self.db.get_all_numbers() if int(rnd) <= cutoff)
        if not history:
            raise RuntimeError("Historical pool scoring requires draw data at or before the training cutoff")
        combos = all_combos[eligible_idx]
        if policy.get("candidate_selection", {}).get("method") == "calibrated":
            # The shared calibrated selector scores its fixed reservoir after
            # literal exclusion. Legacy quality weights are not part of it.
            quality = np.zeros(len(combos), dtype=np.float32)
        else:
            quality = self._legacy_pool_quality(combos, history)
        if not np.isfinite(quality).all():
            raise RuntimeError("Historical pool quality scorer produced non-finite scores")

        self._pool_combos, self._pool_quality = combos, quality
        self.target_K = len(combos)
        self._loaded_pool_fingerprint = fingerprint
        self._pool_filter_diagnostics = {
            **diagnostics,
            "mode": "historical_filters",
            "policy_fingerprint": str(policy["fingerprint"]),
            "train_until": cutoff,
            "total_combinations": len(all_combos),
            "retained_combinations": len(combos),
            "rejected_combinations": len(all_combos) - len(combos),
            "score_exclusions": 0,
        }
        self._log_historical_pool()
        self._publish_pool_status()
        self._save_pool_cache(cache_path, fingerprint, combos, quality)
        return self.target_K

    def _legacy_pool_quality(self, combos, history):
        training = np.array([sorted(int(number) for number in numbers.split(",")) for _, numbers in history])
        if self.scoring_method == "tail_group_max":
            from src.core.tail_probability_scorer import TailProbabilityScorer

            scorer = TailProbabilityScorer(self.db, mode="group_max")
            scorer.fit(training)
        else:
            scorer, weighted = self._build_scorer(self._load_weight_params())
            scorer.fit(training)
            if weighted and getattr(scorer, "_feature_scale", None) is not None:
                scale = np.diag(scorer._feature_scale).astype(np.float32)
                scorer.cov_inv = (scale @ scorer.cov_inv @ scale).astype(np.float32)

        quality = np.empty(len(combos), dtype=np.float32)
        for start in range(0, len(combos), 100000):
            end = min(start + 100000, len(combos))
            quality[start:end] = -np.asarray(scorer.score(combos[start:end]), dtype=np.float32)
        return quality

    def _save_pool_cache(self, cache_path, fingerprint, combos, quality):
        temporary_path = None
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=cache_path.stem + ".", suffix=".tmp", dir=cache_path.parent, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                np.savez_compressed(
                    temporary,
                    combos=combos,
                    quality=quality,
                    fingerprint=np.array(fingerprint),
                    diagnostics=np.array(json.dumps(self._pool_filter_diagnostics, ensure_ascii=True)),
                )
            os.replace(temporary_path, cache_path)
        except (OSError, TypeError, ValueError) as exc:
            self.logger.warning("[역사패턴 풀] 캐시 저장 생략: %s", exc)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def _predict_calibrated(self, num_sets, seed, prior_tickets):
        from src.core.automatic_thresholds import rank_candidates, sample_candidates

        selection = self._historical_policy["candidate_selection"]
        history = sorted(
            (int(r), numbers, date) for r, numbers, date in self.db.get_all_numbers() if int(r) <= self._train_until
        )
        candidates = sample_candidates(int(seed), self._train_until + 1, selection["candidate_count"])
        indices, _ = self.policy_engine.filter_pool(candidates, self._historical_policy)
        candidates = candidates[indices]
        previous = {tuple(sorted(int(n) for n in ticket)) for ticket in (prior_tickets or [])}
        if previous:
            candidates = candidates[[tuple(row) not in previous for row in candidates]]
        refilled = 0
        if len(candidates) < num_sets and self._requested_train_until is None:
            # Only refill from the exact same policy's survivors. Keep frozen
            # historical trials on their original reservoir and budget.
            seen = previous.union(map(tuple, candidates))
            target = max(num_sets, selection["candidate_count"]) - len(candidates)
            extra = []
            rng = np.random.default_rng([int(seed), int(self._train_until)])
            for start in rng.permutation(np.arange(0, len(self._pool_combos), 4096)):
                block = self._pool_combos[start:start + 4096]
                for row in block[rng.permutation(len(block))]:
                    key = tuple(row)
                    if key not in seen:
                        extra.append(row)
                        seen.add(key)
                        if len(extra) == target:
                            break
                if len(extra) == target:
                    break
            if extra:
                candidates = np.vstack((candidates, extra))
                refilled = len(extra)
        diversify = num_sets == 5 and self._historical_policy["effective_configuration"].get("five-ticket-diversity", False)
        tickets, diagnostics = rank_candidates(
            candidates, history, selection["mode"], seed, num_sets=num_sets, diversify=diversify, prior=previous
        )
        diagnostics["refilled_from_pool"] = refilled
        diagnostics["reservoir_count"] = selection["candidate_count"]
        diagnostics["prior_tickets_excluded"] = len(prior_tickets or [])
        self.logger.info(
            "[보정된 후보 선택] %s회 예측 / 학습 %s회까지 / %s / 표본 %s 중 통과 %s / 선택 %s세트",
            self._train_until + 1,
            self._train_until,
            selection["mode"],
            selection["candidate_count"],
            len(candidates),
            len(tickets),
        )
        return [
            {
                "numbers": ticket.astype(int).tolist(),
                "confidence": None,
                "source": "HistoricalFilter-Calibrated-" + selection["mode"],
                "portfolio_probability": diagnostics.get("portfolio_probability"),
                "in_pool": True,
                "characteristics": {"calibrated_selection": diagnostics},
            }
            for ticket in tickets
        ]

    def predict(self, num_sets=5, ml_predictions=None, ml_beta=0.4, seed=None, ml_signal=None, prior_tickets=None):
        """Recheck new data and preserve explicit historical cutoffs used by backtests."""
        if isinstance(num_sets, bool) or not isinstance(num_sets, (int, np.integer)) or num_sets < 0:
            raise ValueError("num_sets must be a nonnegative integer")
        if num_sets == 0:
            return []
        self.build_pool(train_until=self._requested_train_until)
        if seed is None:
            seed = (
                self._historical_policy.get("effective_configuration", {}).get("auto-seed", 20260905)
                if self._historical_policy.get("candidate_selection", {}).get("method") == "calibrated"
                else 42
            )
        if self._historical_policy.get("candidate_selection", {}).get("method") == "calibrated":
            predictions = self._predict_calibrated(num_sets, seed, prior_tickets)
        else:
            predictions = super().predict(
                num_sets=num_sets,
                ml_predictions=ml_predictions,
                ml_beta=ml_beta,
                seed=seed,
                ml_signal=ml_signal,
                prior_tickets=prior_tickets,
            )
        for prediction in predictions:
            prediction["source"] = prediction["source"].replace(
                "ExtremePool-Diversity", "HistoricalFilter-Diversity", 1
            )
            prediction["pool_filtering"] = self._pool_filter_diagnostics
            characteristics = dict(prediction.get("characteristics") or {})
            characteristics.update(
                {
                    "historical_filter_policy": {
                        "fingerprint": str(self._historical_policy["fingerprint"]),
                        "train_until": self._train_until,
                        "retained_combinations": len(self._pool_combos),
                    },
                    "portfolio_probability": prediction.get("portfolio_probability"),
                    "prediction_seed": int(seed),
                }
            )
            prediction["characteristics"] = characteristics
        return predictions
