"""Build a :class:`~open_perch.PerchModel` and load converted weights.

Weights come either from the published release (``weights="DEFAULT"``, see
:mod:`open_perch.weights`) or from a local ``.pt`` file written by
``open-perch convert`` (:mod:`open_perch.convert`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from open_perch.config import PerchConfig, PerchVersion, perch_config
from open_perch.model import PerchModel
from open_perch.weights import PerchWeights, Weights


def load_perch(
    version: PerchVersion | PerchConfig,
    weights_path: str | Path | None = None,
    *,
    weights: PerchWeights | Weights | str | None = None,
    progress: bool = True,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> PerchModel:
    """Build a ``PerchModel`` and optionally load converted weights.

    Args:
      version: ``"v1"``, ``"v2"``, ``"surfperch"`` or an explicit
        :class:`~open_perch.PerchConfig`.
      weights_path: a local ``.pt`` file written by ``open-perch convert``.
      weights: published weights to download and cache: ``"DEFAULT"`` (the
        weights for ``version``), a :class:`~open_perch.PerchWeights` member
        or its name.  Mutually exclusive with ``weights_path``.  With
        neither, the model keeps its random initialisation.
      progress: show a progress bar while downloading ``weights``.
      map_location: device to load the tensors onto (``torch.load``).
      strict: passed through to ``load_state_dict``.

    Returns:
      The model, in training mode like any freshly built ``nn.Module``.
      :meth:`~open_perch.PerchModel.embed` and
      :meth:`~open_perch.PerchModel.embed_audio` switch to eval mode
      themselves; call ``.eval()`` before calling the model directly for
      inference.

    Example::

        model = load_perch("v2", weights="DEFAULT")
        model = load_perch("v1", weights_path="perch_v1.pt")
    """
    cfg = version if isinstance(version, PerchConfig) else perch_config(version)
    if weights is not None and weights_path is not None:
        raise ValueError("Pass weights= or weights_path=, not both")
    model = PerchModel(cfg)

    if weights is not None:
        resolved = PerchWeights.resolve(weights, cfg.version)
        state_dict = resolved.get_state_dict(progress=progress, map_location=map_location)
        model.load_state_dict(state_dict, strict=strict)
    elif weights_path is not None:
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(path)
        payload: Any = torch.load(path, map_location=map_location, weights_only=True)
        state_dict = (
            payload["state_dict"]
            if isinstance(payload, dict) and "state_dict" in payload
            else payload
        )
        model.load_state_dict(state_dict, strict=strict)

    return model

__all__ = ["load_perch"]
