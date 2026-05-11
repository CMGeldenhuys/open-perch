"""Checkpoint loading helpers for the PyTorch port.

The conversion from TF SavedModel -> PyTorch state_dict happens offline via
``scripts/convert_checkpoint.py``.  This module just instantiates a
``PerchModel`` and loads a previously-converted ``.pt`` state_dict.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from perch_torch.config import PerchConfig, PerchVersion, perch_config
from perch_torch.model import PerchModel


def load_perch(
    version: PerchVersion | PerchConfig,
    weights_path: str | Path | None = None,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> PerchModel:
    """Build a ``PerchModel`` and optionally load converted weights.

    Args:
      version: "v1" / "v2" or an explicit ``PerchConfig``.
      weights_path: Path to a ``.pt`` file written by
        ``scripts/convert_checkpoint.py``.  If ``None``, the model is left
        with random initialisation (useful for testing the architecture).
      map_location: passed through to ``torch.load``.
      strict: passed through to ``load_state_dict``.
    """
    cfg = version if isinstance(version, PerchConfig) else perch_config(version)
    model = PerchModel(cfg)

    if weights_path is not None:
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(path)
        payload: Any = torch.load(path, map_location=map_location, weights_only=True)
        state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        missing, unexpected = model.load_state_dict(state_dict, strict=strict)
        if (missing or unexpected) and strict:
            raise RuntimeError(
                f"state_dict mismatch: missing={missing}, unexpected={unexpected}"
            )

    return model


__all__ = ["load_perch"]
