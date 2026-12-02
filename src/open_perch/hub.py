"""Model builders, one per Perch version, in the torchvision style.

They are exported from :mod:`open_perch` and are also the ``torch.hub`` entry
points (re-exported by the repository's ``hubconf.py``).

Example::

    from open_perch import perch_v2

    model = perch_v2(weights="DEFAULT")          # published weights
    model = perch_v2(weights="perch_v2.pt")      # a file from `open-perch convert`

    import torch

    model = torch.hub.load(
        "CMGeldenhuys/open-perch", "perch_v2", weights="DEFAULT", trust_repo=True
    )

``trust_repo=True`` skips torch.hub's ``(y/N)`` prompt, which fails with
``EOFError`` in scripts and CI.  torch.hub loads the repository's ``master``
branch by default; pin a release tag, e.g. ``"CMGeldenhuys/open-perch:v0.1.0"``.
If ``open_perch`` is already imported in the process (e.g. a pip install),
torch.hub uses that copy and warns.
"""

from __future__ import annotations

import os
from typing import Any

from open_perch.checkpoints import load_perch
from open_perch.model import PerchModel
from open_perch.weights import PerchWeights, Weights


def perch_v1(
    weights: PerchWeights | Weights | str | os.PathLike[str] | None = None,
    progress: bool = True,
    **kwargs: Any,
) -> PerchModel:
    """Perch v1 (EfficientNet-B1, PCEN mel frontend, 1280-d embeddings).

    Args:
      weights: ``"DEFAULT"`` (or ``"V1"``, ``PerchWeights.V1``; names
        ignore case) downloads the converted Perch v1 weights; a path loads a local
        ``.pt`` file from ``open-perch convert``, which must hold Perch v1
        weights; ``None`` (default) keeps the random initialisation.
      progress: show a download progress bar.
      **kwargs: ``map_location`` and ``strict``, passed to
        :func:`open_perch.load_perch`.

    Example::

        model = perch_v1(weights="DEFAULT")
    """
    return load_perch("v1", weights=weights, progress=progress, **kwargs)


def perch_v2(
    weights: PerchWeights | Weights | str | os.PathLike[str] | None = None,
    progress: bool = True,
    **kwargs: Any,
) -> PerchModel:
    """Perch v2 (EfficientNet-B3, log mel frontend, 1536-d embeddings).

    Args:
      weights: ``"DEFAULT"`` (or ``"V2"``, ``PerchWeights.V2``; names
        ignore case) downloads the converted Perch v2 weights; a path loads a local
        ``.pt`` file from ``open-perch convert``, which must hold Perch v2
        weights; ``None`` (default) keeps the random initialisation.
      progress: show a download progress bar.
      **kwargs: ``map_location`` and ``strict``, passed to
        :func:`open_perch.load_perch`.

    Example::

        model = perch_v2(weights="DEFAULT")
    """
    return load_perch("v2", weights=weights, progress=progress, **kwargs)


def surfperch(
    weights: PerchWeights | Weights | str | os.PathLike[str] | None = None,
    progress: bool = True,
    **kwargs: Any,
) -> PerchModel:
    """SurfPerch (EfficientNet-B1, PCEN mel frontend, 1280-d embeddings).

    Args:
      weights: ``"DEFAULT"`` (or ``"SURFPERCH"``,
        ``PerchWeights.SURFPERCH``; names ignore case) downloads the converted SurfPerch weights; a path loads a local
        ``.pt`` file from ``open-perch convert``, which must hold SurfPerch
        weights; ``None`` (default) keeps the random initialisation.
      progress: show a download progress bar.
      **kwargs: ``map_location`` and ``strict``, passed to
        :func:`open_perch.load_perch`.

    Example::

        model = surfperch(weights="DEFAULT")
    """
    return load_perch("surfperch", weights=weights, progress=progress, **kwargs)


__all__ = ["perch_v1", "perch_v2", "surfperch"]
