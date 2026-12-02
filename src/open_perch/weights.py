"""Pretrained weights: converted Perch checkpoints published as GitHub release assets.

Each :class:`PerchWeights` member points at one ``.pt`` file of the
``weights-v1`` release of https://github.com/CMGeldenhuys/open-perch, produced
by ``scripts/prepare_weights_release.py`` (``open-perch convert`` on the
official Kaggle SavedModels).  Files download once into torch.hub's cache
(``~/.cache/torch/hub/checkpoints`` by default; see ``torch.hub.get_dir``) and
are checked against the SHA-256 prefix in their file name.

The weights are the work of the Perch / SurfPerch authors; see the README's
attribution section.

Example::

    from open_perch import load_perch, perch_v2, PerchWeights

    model = perch_v2(weights="DEFAULT")                  # = PerchWeights.V2
    model = load_perch("v2", weights="DEFAULT")          # the same
    model = load_perch(weights=PerchWeights.V1)          # version from the weights
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
from torch import Tensor

from open_perch.config import PerchVersion

_RELEASE = "https://github.com/CMGeldenhuys/open-perch/releases/download/weights-v1"


@dataclass(frozen=True)
class Weights:
    """One downloadable converted checkpoint.

    Attributes:
      url: download URL.  The file name must end in ``-<first 8 hex digits
        of its SHA-256>.pt``; the download is rejected if the hash differs.
      version: the Perch version the weights belong to.
      sha256: full SHA-256 of the file (documentation; the check uses the
        prefix in the file name, as ``torch.hub`` does).
      meta: provenance, e.g. the Kaggle model the weights were converted from.
    """

    url: str
    version: PerchVersion
    sha256: str
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def file_name(self) -> str:
        """Name of the file in the torch.hub cache."""
        return self.url.rsplit("/", 1)[-1]

    def get_state_dict(
        self, *, progress: bool = True, map_location: str | torch.device = "cpu"
    ) -> dict[str, Tensor]:
        """Download (or reuse the cached copy), verify and load the state_dict."""
        payload: Any = torch.hub.load_state_dict_from_url(
            self.url,
            map_location=map_location,
            progress=progress,
            check_hash=True,
            weights_only=True,
        )
        if isinstance(payload, dict) and "state_dict" in payload:
            return payload["state_dict"]
        return payload


class PerchWeights(Enum):
    """Converted weights for each Perch version.

    Pass a member, its name (``"V2"``) or ``"DEFAULT"`` (the member for the
    requested version) as ``weights=`` to :func:`~open_perch.load_perch` or a
    builder such as :func:`~open_perch.perch_v2`; names ignore case
    (``"default"``, ``"v2"``).  ``load_perch`` also takes a local ``.pt``
    path there.
    """

    V1 = Weights(
        url=f"{_RELEASE}/perch_v1-5fa34f84.pt",
        version="v1",
        sha256="5fa34f84c3d8199ea57216bccccc0493c840a13db338674103724250a99e8abe",
        meta={
            "source": "kaggle:google/bird-vocalization-classifier/tensorFlow2/"
            "bird-vocalization-classifier/8",
            "embedding_dim": 1280,
        },
    )
    V2 = Weights(
        url=f"{_RELEASE}/perch_v2-93dbeb7c.pt",
        version="v2",
        sha256="93dbeb7c89112856044550595164a9abb6da377221252c4d6e08ce88fe33fdf7",
        meta={
            "source": "kaggle:google/bird-vocalization-classifier/tensorFlow2/perch_v2/2",
            "embedding_dim": 1536,
        },
    )
    SURFPERCH = Weights(
        url=f"{_RELEASE}/surfperch-275a6263.pt",
        version="surfperch",
        sha256="275a62633b3eb6006b563a6e08e6242f972da85b4d0755cf5bc74408b85625dc",
        meta={
            "source": "kaggle:google/surfperch/tensorFlow2/1/1",
            "embedding_dim": 1280,
        },
    )

    @property
    def url(self) -> str:
        """Download URL of the checkpoint."""
        return self.value.url

    @property
    def version(self) -> PerchVersion:
        """The Perch version these weights belong to."""
        return self.value.version

    @property
    def meta(self) -> Mapping[str, Any]:
        """Provenance of the weights."""
        return self.value.meta

    def get_state_dict(
        self, *, progress: bool = True, map_location: str | torch.device = "cpu"
    ) -> dict[str, Tensor]:
        """Download (or reuse the cached copy), verify and load the state_dict."""
        return self.value.get_state_dict(progress=progress, map_location=map_location)

    @classmethod
    def default(cls, version: PerchVersion) -> PerchWeights:
        """The recommended weights for ``version``."""
        for member in cls:
            if member.value.version == version:
                return member
        raise ValueError(f"No pretrained weights for version {version!r}")

    @classmethod
    def resolve(
        cls, weights: PerchWeights | Weights | str, version: PerchVersion
    ) -> PerchWeights | Weights:
        """Turn ``weights`` (a member, its name, ``"DEFAULT"`` or a custom
        :class:`Weights`) into downloadable weights for ``version``.  Names
        ignore case: ``"default"`` and ``"v2"`` work.

        Raises:
          ValueError: unknown name, or weights of a different version.
        """
        if isinstance(weights, str):
            name = _registry_name(weights)
            if name == "DEFAULT":
                weights = cls.default(version)
            elif name is not None:
                weights = cls[name]
            else:
                raise ValueError(
                    f"Unknown weights {weights!r}; expected 'DEFAULT' or one of "
                    f"{sorted(cls.__members__)}"
                )
        if weights.version != version:
            raise ValueError(f"Cannot load {weights.version} weights into a {version} model")
        return weights



def _registry_name(name: str) -> str | None:
    """The registry name ``name`` means, ignoring case: ``"DEFAULT"`` or a
    :class:`PerchWeights` member name (``"V2"``); ``None`` if it is neither."""
    upper = name.upper()
    if upper == "DEFAULT" or upper in PerchWeights.__members__:
        return upper
    return None


__all__ = ["PerchWeights", "Weights"]
