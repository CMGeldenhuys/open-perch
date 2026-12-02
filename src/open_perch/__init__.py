"""Faithful PyTorch reimplementation of the Perch v1 / v2 / SurfPerch encoders.

An independent, unofficial, best-effort port: not affiliated with or endorsed
by Google, and provided "as is" without warranty (Apache License 2.0, §7-8).

Quickstart::

    from open_perch import load_audio, perch_v2

    model = perch_v2(weights="DEFAULT")             # downloads converted weights
    audio = load_audio("recording.wav")             # needs the [audio] extra
    emb = model.embed_audio(audio, 32_000)          # (n_windows, 1536)

``load_perch("v2", weights="DEFAULT")`` is the same; ``load_perch(weights=
"perch_v2.pt")`` loads a file from ``open-perch convert`` and reads the
version from it.

Main entry points: :func:`perch_v1` / :func:`perch_v2` / :func:`surfperch`,
:func:`load_perch` and :class:`PerchWeights` (models and weights), :meth:`PerchModel.embed_audio` / :meth:`PerchModel.preprocess`
(Perch-equivalent preprocessing), :meth:`PerchModel.forward` (raw 5 s windows
at 32 kHz, for training) and :mod:`open_perch.audio`.

Original Perch authors:
  v1: Ghani et al. 2023 (Sci Rep 13, 22876; doi:10.1038/s41598-023-49989-z)
  v2: van Merrienboer et al. 2025 (arXiv:2508.04665)
  SurfPerch: Williams et al. 2025 (Phil Trans R Soc B 380, 20240280;
    doi:10.1098/rstb.2024.0280)

Source: https://github.com/google-research/perch (Apache-2.0).
This package ports the encoder + mel-spec frontend so the model can be
fine-tuned in PyTorch training pipelines, plus the audio preprocessing that
Perch's Python wrapper applies before the model (``open_perch.audio``).
Classification heads are not included.
"""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

from open_perch.audio import (
    PERCH_TARGET_PEAK,
    ResampleMethod,
    frame_audio,
    load_audio,
    normalize_audio,
    resample,
)
from open_perch.backbone import EfficientNetBackbone
from open_perch.checkpoints import load_perch
from open_perch.config import (
    PERCH_SURFPERCH_CONFIG,
    PERCH_V1_CONFIG,
    PERCH_V2_CONFIG,
    FrontendConfig,
    PerchConfig,
    perch_config,
)
from open_perch.frontend import MelSpectrogramFrontend
from open_perch.hub import perch_v1, perch_v2, surfperch
from open_perch.model import PerchModel, PerchOutputs, PerchOutputsFull
from open_perch.weights import PerchWeights, Weights

try:
    __version__ = _version("open-perch")
except _PackageNotFoundError:  # not installed (e.g. running from a bare source tree)
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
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
    "perch_v1",
    "perch_v2",
    "surfperch",
    "PerchWeights",
    "Weights",
    "PERCH_TARGET_PEAK",
    "ResampleMethod",
    "load_audio",
    "resample",
    "frame_audio",
    "normalize_audio",
]
