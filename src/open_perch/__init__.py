"""Faithful PyTorch reimplementation of Perch v1 / v2 encoders.

Original Perch authors:
  v1: Hamer et al. 2023 (Sci Rep)
  v2: van Merrienboer et al. 2025 (arXiv:2508.04665)

Source: https://github.com/google-research/perch (Apache-2.0).
This package only ports the encoder + mel-spec frontend so the model can be
fine-tuned in PyTorch training pipelines.  Classification heads are not
included.
"""

from open_perch.config import (
    PERCH_SURFPERCH_CONFIG,
    PERCH_V1_CONFIG,
    PERCH_V2_CONFIG,
    FrontendConfig,
    PerchConfig,
    perch_config,
)
from open_perch.frontend import MelSpectrogramFrontend
from open_perch.backbone import EfficientNetBackbone
from open_perch.model import PerchModel, PerchOutputs, PerchOutputsFull
from open_perch.checkpoints import load_perch

__all__ = [
    "FrontendConfig",
    "PerchConfig",
    "PERCH_V1_CONFIG",
    "PERCH_V2_CONFIG",
    "PERCH_SURFPERCH_CONFIG",
    "perch_config",
    "MelSpectrogramFrontend",
    "EfficientNetBackbone",
    "PerchModel",
    "PerchOutputs",
    "PerchOutputsFull",
    "load_perch",
]
