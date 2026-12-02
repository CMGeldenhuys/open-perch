"""Build a :class:`~open_perch.PerchModel` and load converted weights.

``weights=`` takes either published weights (``"DEFAULT"`` or a
:class:`~open_perch.PerchWeights` member, see :mod:`open_perch.weights`) or a
local ``.pt`` file written by ``open-perch convert`` (:mod:`open_perch.convert`),
whose metadata names the Perch version.  For a bare state_dict without that
metadata the version is inferred from the tensor shapes where they are
unambiguous (v2); v1 and SurfPerch share one architecture and need it passed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, get_args

import torch
from torch import Tensor

from open_perch.config import PerchConfig, PerchVersion, perch_config
from open_perch.model import PerchModel
from open_perch.weights import PerchWeights, Weights, _registry_name

_REGISTRY_NAMES = ", ".join(repr(name) for name in ("DEFAULT", *PerchWeights.__members__))


def _resolve_weights(
    weights: PerchWeights | Weights | str | os.PathLike[str], version: PerchVersion | None
) -> PerchWeights | Weights | Path:
    """Map ``weights`` to published weights or to an existing local file.

    A ``str`` that matches a registry name, ignoring case, always means the
    registry; only a non-matching ``str`` or an ``os.PathLike`` is a path."""
    if isinstance(weights, (PerchWeights, Weights)):
        return weights
    name = _registry_name(weights) if isinstance(weights, str) else None
    if name == "DEFAULT":
        if version is None:
            raise ValueError(
                f"weights={weights!r} needs a version: use "
                'load_perch("v2", weights="DEFAULT") or perch_v2(weights="DEFAULT")'
            )
        return PerchWeights.default(version)
    if name is not None:
        return PerchWeights[name]
    path = Path(weights)
    if not path.is_file():
        raise FileNotFoundError(
            f"No checkpoint file {str(path)!r}; weights= takes a local .pt file "
            f"or a registry name ({_REGISTRY_NAMES})"
        )
    return path


def _read_checkpoint(
    path: Path, map_location: str | torch.device
) -> tuple[dict[str, Tensor], PerchVersion | None]:
    """Load a ``.pt`` file: the state_dict and the version its metadata names
    (``None`` for a bare state_dict)."""
    payload: Any = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        meta = payload.get("meta") or {}
        return payload["state_dict"], meta.get("version")
    return payload, None


# The encoder's last conv: its output width is the embedding size, which
# tells the backbones apart (EfficientNet-B1: 1280, B3: 1536).
_WIDTH_KEY = "backbone.encoder.conv_head.weight"


def _versions_of_shape(state_dict: dict[str, Tensor]) -> tuple[PerchVersion, ...]:
    """The versions whose architecture has the embedding width of
    ``state_dict``: one for v2, both v1 and SurfPerch for a B1 state_dict,
    none if the width is missing or unknown."""
    weight = state_dict.get(_WIDTH_KEY)
    if not isinstance(weight, Tensor) or weight.ndim == 0:
        return ()
    return tuple(
        v for v in get_args(PerchVersion) if perch_config(v).embedding_dim == weight.shape[0]
    )


def _unknown_version_message(path: Path, candidates: tuple[PerchVersion, ...]) -> str:
    """Why the version of the bare state_dict at ``path`` cannot be inferred,
    and how to pass it."""
    calls = " or ".join(f'load_perch("{v}", weights={str(path)!r})' for v in candidates)
    if len(candidates) > 1:
        return (
            f"{str(path)!r} does not record its Perch version (a bare state_dict), and "
            f"its tensors fit {' and '.join(candidates)}, which share one architecture; "
            f"pass the version: {calls}"
        )
    return (
        f"{str(path)!r} does not record its Perch version (a bare state_dict), and its "
        "tensors do not match the shape of any Perch version; pass the version, e.g. "
        f'load_perch("v1", weights={str(path)!r})'
    )


def _check_version(found: PerchVersion | None, wanted: PerchVersion | None) -> PerchVersion:
    """The model version: ``wanted`` if given, else the version the weights
    record.  Raises if the two disagree."""
    if wanted is not None and found is not None and found != wanted:
        raise ValueError(f"Cannot load {found} weights into a {wanted} model")
    version = wanted or found
    assert version is not None  # load_perch raises before this when neither is known
    return version


def load_perch(
    version: PerchVersion | PerchConfig | None = None,
    *,
    weights: PerchWeights | Weights | str | os.PathLike[str] | None = None,
    progress: bool = True,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> PerchModel:
    """Build a ``PerchModel`` and optionally load converted weights.

    Args:
      version: ``"v1"``, ``"v2"``, ``"surfperch"`` or an explicit
        :class:`~open_perch.PerchConfig`.  Optional when ``weights`` names its
        own version (a :class:`~open_perch.PerchWeights` member, a
        :class:`~open_perch.Weights`, or a file written by
        ``open-perch convert``); if given as well, it must match.
      weights: what to load:

        * ``None`` (default): keep the random initialisation (needs
          ``version``);
        * ``"DEFAULT"``: download the published weights for ``version``;
        * a :class:`~open_perch.PerchWeights` member, its name (``"V1"``,
          ``"V2"``, ``"SURFPERCH"``) or a :class:`~open_perch.Weights`:
          download those weights;
        * any other ``str`` or an ``os.PathLike``: a local ``.pt`` file
          written by ``open-perch convert``.  The version is read from its
          metadata.  A bare state_dict has none: v2 is inferred from its
          tensor shapes, but v1 and SurfPerch share one architecture, so
          for those pass ``version``.

        Registry names (``"DEFAULT"``, ``"V1"``, ``"V2"``, ``"SURFPERCH"``)
        ignore case, so ``"default"`` and ``"v2"`` work.  A string that
        matches one, ignoring case, always means the registry, even if a
        file of that name exists; pass ``Path("v2")`` to load such a file.

        Downloads are cached by ``torch.hub``.
      progress: show a progress bar while downloading.
      map_location: device to load the checkpoint's tensors onto
        (``torch.load``).  It does not move the model, which is built on the
        CPU: call ``.to("cuda")`` on the result.
        :meth:`~open_perch.PerchModel.embed_audio` moves its input to the
        model's device.
      strict: passed through to ``load_state_dict``.

    Returns:
      The model, in training mode like any freshly built ``nn.Module``.
      :meth:`~open_perch.PerchModel.embed` and
      :meth:`~open_perch.PerchModel.embed_audio` switch to eval mode
      themselves; call ``.eval()`` before calling the model directly for
      inference.

    Raises:
      ValueError: no version given, recorded or inferable (e.g. a bare v1
        or SurfPerch state_dict), or ``weights`` of a different version
        than ``version``.
      FileNotFoundError: ``weights`` is neither a registry name nor an
        existing file.

    Example::

        model = load_perch("v2", weights="DEFAULT")    # published weights
        model = load_perch(weights="perch_v2.pt")      # local file; version from its meta
        model = load_perch("v2", weights="DEFAULT").to("cuda")   # on the GPU
        model = load_perch("v1")                       # random initialisation
    """
    wanted = version.version if isinstance(version, PerchConfig) else version

    state_dict: dict[str, Tensor] | None = None
    if weights is None:
        if wanted is None:
            raise ValueError(
                "load_perch needs a version for a randomly initialised model, e.g. "
                'load_perch("v2"); or pass weights=, e.g. load_perch("v2", weights="DEFAULT")'
            )
    else:
        source = _resolve_weights(weights, wanted)
        if isinstance(source, Path):
            state_dict, found = _read_checkpoint(source, map_location)
            if found is None:
                candidates = _versions_of_shape(state_dict)
                if len(candidates) == 1:
                    found = candidates[0]
                elif wanted is None:
                    raise ValueError(_unknown_version_message(source, candidates))
                elif candidates and wanted not in candidates:
                    raise ValueError(
                        f"Cannot load {' or '.join(candidates)} weights into a {wanted} model"
                    )
            wanted = _check_version(found, wanted)
        else:
            wanted = _check_version(source.version, wanted)
            state_dict = source.get_state_dict(progress=progress, map_location=map_location)

    model = PerchModel(version if isinstance(version, PerchConfig) else perch_config(wanted))
    if state_dict is not None:
        model.load_state_dict(state_dict, strict=strict)
    return model


__all__ = ["load_perch"]
