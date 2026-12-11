"""Selective personalization of LLM response ranking via L2-regularized
residual logistic regression, LoRA text adapters, and Split Conformal
Risk Control.
"""

from __future__ import annotations

from .config import (
    ARMORM_ATTRIBUTES,
    ExperimentConfig,
    FeatureConfig,
    GateConfig,
    LoRAConfig,
    ModelRegistry,
    PathsConfig,
    PersonalizerConfig,
    STYLE_FEATURE_NAMES,
)

__all__ = [
    "ARMORM_ATTRIBUTES",
    "STYLE_FEATURE_NAMES",
    "ModelRegistry",
    "PathsConfig",
    "FeatureConfig",
    "PersonalizerConfig",
    "LoRAConfig",
    "GateConfig",
    "ExperimentConfig",
]

__version__ = "1.0.0"
