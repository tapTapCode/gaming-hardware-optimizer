"""Gaming Hardware Optimizer - AI inference optimization for consumer GPUs."""

from .core import HardwareOptimizer, ModelProfile, OptimizationRecommendation, QuantizationType
from .hardware_detector import HardwareDetector

__all__ = [
    "HardwareOptimizer",
    "ModelProfile",
    "OptimizationRecommendation",
    "QuantizationType",
    "HardwareDetector",
]
