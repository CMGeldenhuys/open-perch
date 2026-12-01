"""``torch.hub`` entry points (re-exported by the repository's ``hubconf.py``).

Example::

    import torch

    model = torch.hub.load("CMGeldenhuys/open-perch", "perch_v2", weights="DEFAULT")
"""

from __future__ import annotations

from typing import Any

from open_perch.checkpoints import load_perch
from open_perch.model import PerchModel
from open_perch.weights import PerchWeights, Weights


def perch_v1(
    weights: PerchWeights | Weights | str | None = None, progress: bool = True, **kwargs: Any
) -> PerchModel:
    """Perch v1 (EfficientNet-B1, PCEN mel frontend, 1280-d embeddings).

    Args:
      weights: ``"DEFAULT"`` downloads the converted Perch v1 weights;
        ``None`` (default) keeps the random initialisation.
      progress: show a download progress bar.
      **kwargs: passed to :func:`open_perch.load_perch`.
    """
    return load_perch("v1", weights=weights, progress=progress, **kwargs)


def perch_v2(
    weights: PerchWeights | Weights | str | None = None, progress: bool = True, **kwargs: Any
) -> PerchModel:
    """Perch v2 (EfficientNet-B3, log mel frontend, 1536-d embeddings).

    Args:
      weights: ``"DEFAULT"`` downloads the converted Perch v2 weights;
        ``None`` (default) keeps the random initialisation.
      progress: show a download progress bar.
      **kwargs: passed to :func:`open_perch.load_perch`.
    """
    return load_perch("v2", weights=weights, progress=progress, **kwargs)


def surfperch(
    weights: PerchWeights | Weights | str | None = None, progress: bool = True, **kwargs: Any
) -> PerchModel:
    """SurfPerch (EfficientNet-B1, PCEN mel frontend, 1280-d embeddings).

    Args:
      weights: ``"DEFAULT"`` downloads the converted SurfPerch weights;
        ``None`` (default) keeps the random initialisation.
      progress: show a download progress bar.
      **kwargs: passed to :func:`open_perch.load_perch`.
    """
    return load_perch("surfperch", weights=weights, progress=progress, **kwargs)


__all__ = ["perch_v1", "perch_v2", "surfperch"]
