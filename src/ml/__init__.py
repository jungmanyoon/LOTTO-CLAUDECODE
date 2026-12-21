"""
ML 예측 모듈
LSTM 및 앙상블 모델을 사용한 로또 번호 예측

Phase 3.1: ML 아키텍처 재설계
- IMLPredictor: ML 예측기 인터페이스
- BaseMLPredictor: 공통 기능 기본 클래스
- IFilterAwarePredictor: 필터 인식 예측기 인터페이스
"""
from importlib import import_module

__all__ = [
    # Interfaces
    "IMLPredictor",
    "IHyperparameterOptimizable",
    "IFilterAwarePredictor",
    "BaseMLPredictor",
    # Predictors
    "LSTMPredictor",
    "EnsemblePredictor",
]


_EXPORT_MODULES = {
    "IMLPredictor": ".ml_interfaces",
    "IHyperparameterOptimizable": ".ml_interfaces",
    "IFilterAwarePredictor": ".ml_interfaces",
    "BaseMLPredictor": ".ml_interfaces",
    "LSTMPredictor": ".lstm_predictor",
    "EnsemblePredictor": ".ensemble_predictor",
}


def __getattr__(name):
    """Load existing public predictors only when they are explicitly requested."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
