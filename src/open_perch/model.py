"""Composite Perch model: mel-spectrogram frontend + EfficientNet encoder."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypedDict

import numpy as np
import torch
from torch import Tensor, nn

from open_perch.audio import (
    PERCH_TARGET_PEAK,
    ResampleMethod,
    frame_audio,
    normalize_audio,
    resample,
)
from open_perch.backbone import BackboneOutputs, EfficientNetBackbone
from open_perch.config import (
    PERCH_V1_CONFIG,
    PERCH_V2_CONFIG,
    PerchConfig,
    PerchVersion,
    perch_config,
)
from open_perch.frontend import MelSpectrogramFrontend


class PerchOutputs(TypedDict, total=True):
    """What :meth:`PerchModel.forward` always returns.

    Keys:
      embedding: ``(B, D)`` encoder output, global-average pooled (Perch's
        embedding; D = 1280 for v1 / SurfPerch, 1536 for v2).
      spatial: ``(B, D, H, W)`` encoder output before pooling.
    """

    embedding: Tensor    # (B, D) GAP-pooled encoder output
    spatial: Tensor      # (B, D, H, W) encoder output before GAP


class PerchOutputsFull(PerchOutputs, total=False):
    """:class:`PerchOutputs` plus the optional outputs of :meth:`PerchModel.forward`.

    Keys:
      stages: the 7 per-stage EfficientNet feature maps (only with
        ``want_stages=True``).
      spectrogram: ``(B, 1, T, F)`` frontend output, i.e. the scaled mel
        spectrogram the encoder sees (only with ``want_spectrogram=True``).
    """

    stages: list[Tensor]  # per-stage spatial maps (only if want_stages=True)
    spectrogram: Tensor   # (B, 1, T, F) log-mel (only if want_spectrogram=True)


def _input_dtype_on(device: torch.device, dtype: torch.dtype) -> torch.dtype:
    """The dtype to move ``dtype`` audio to ``device`` with: float32 for
    float64 on MPS, which has no float64; otherwise unchanged."""
    if device.type == "mps" and dtype == torch.float64:
        return torch.float32
    return dtype


# Most channels a (samples, channels) array is assumed to have; see _audio_input.
_MAX_CHANNELS = 8


def _audio_input(audio: Tensor | np.ndarray) -> Tensor:
    """Check audio entering :meth:`PerchModel.preprocess` or
    :meth:`PerchModel.embed_audio` and return it as a tensor.

    A NumPy array becomes a tensor with ``torch.as_tensor``, keeping its dtype
    and, where it can, sharing its memory (the audio is never modified in
    place).  Lists and other sequences are rejected rather than converted:
    ``torch.as_tensor`` would silently pick a dtype for them (int64 for a list
    of ints).

    Raises:
      TypeError: ``audio`` is neither a ``torch.Tensor`` nor a
        ``numpy.ndarray``.
      ValueError: ``audio`` looks like ``(samples, channels)`` audio, the
        layout ``soundfile.read`` returns: its last dimension is at most
        ``_MAX_CHANNELS`` and smaller than the one before it.  Read as
        ``(B, samples)`` it would be many clips of a few samples each.
    """
    if isinstance(audio, np.ndarray):
        if any(stride < 0 for stride in audio.strides):  # e.g. x[::-1]; torch needs >= 0
            audio = np.ascontiguousarray(audio)
        audio = torch.as_tensor(audio)
    elif not isinstance(audio, Tensor):
        raise TypeError(
            f"audio must be a torch.Tensor or a numpy.ndarray, got {type(audio).__name__}; "
            "convert it first, e.g. torch.as_tensor(audio, dtype=torch.float32)"
        )
    if audio.ndim >= 2 and audio.shape[-1] <= _MAX_CHANNELS and audio.shape[-1] < audio.shape[-2]:
        raise ValueError(
            f"audio of shape {tuple(audio.shape)} looks like (samples, channels) "
            "audio, e.g. from soundfile.read; the model takes mono (samples,) or "
            "(B, samples). Take one channel with audio[:, 0] (Perch uses the first "
            "channel), or load the file with open_perch.load_audio."
        )
    return audio


@contextmanager
def _eval_mode(module: nn.Module) -> Iterator[None]:
    """Put ``module`` in eval mode, then restore every submodule's own flag.

    ``module.train(flag)`` would set all submodules to ``flag``, undoing any
    per-module choice the caller made (e.g. a BatchNorm frozen with
    ``.eval()`` while fine-tuning).
    """
    flags = [(m, m.training) for m in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for m, flag in flags:
            m.training = flag


class PerchModel(nn.Module):
    """Perch v1 / v2 / SurfPerch encoder.

    ``forward`` takes raw audio ``(B, num_samples)`` at 32 kHz (5 s windows)
    and returns the backbone outputs, exactly like the SavedModel.  It does
    *not* do what Perch's Python wrapper does to audio first (resampling,
    framing, per-window peak normalisation); use :meth:`preprocess` or
    :meth:`embed_audio` for Perch-equivalent embeddings of real recordings.

    No classification head -- this module is intended for fine-tuning the
    encoder inside an external training pipeline.  Build it with
    :func:`open_perch.load_perch` to get pretrained weights.

    Args:
      version: ``"v1"``, ``"v2"``, ``"surfperch"`` or a :class:`PerchConfig`.
      drop_path_rate: stochastic-depth rate for fine-tuning; defaults to the
        version's training value.

    Example::

        from open_perch import load_audio, load_perch

        model = load_perch("v2", weights="DEFAULT")
        audio = load_audio("recording.wav")          # 32 kHz, first channel
        emb = model.embed_audio(audio, 32_000)       # (n_windows, 1536)
    """

    def __init__(
        self,
        version: PerchVersion | PerchConfig = "v2",
        *,
        drop_path_rate: float | None = None,
    ):
        super().__init__()
        cfg = version if isinstance(version, PerchConfig) else perch_config(version)
        self.cfg = cfg

        self.frontend: MelSpectrogramFrontend = MelSpectrogramFrontend(cfg.frontend)
        self.backbone: EfficientNetBackbone = EfficientNetBackbone(
            cfg, in_chans=1, drop_path_rate=drop_path_rate
        )

    @property
    def embedding_dim(self) -> int:
        """Size D of the embedding (1280 for v1 / SurfPerch, 1536 for v2)."""
        return self.backbone.embedding_dim

    def forward(
        self,
        audio: Tensor,
        *,
        want_stages: bool = False,
        want_spectrogram: bool = False,
    ) -> PerchOutputsFull:
        """Run the frontend + encoder on raw 32 kHz windows.

        ``audio`` is used as-is (no normalisation), matching the SavedModel's
        ``serving_default``.  For Perch-equivalent inputs from arbitrary audio
        see :meth:`preprocess` and :meth:`embed_audio`.

        Args:
          audio: ``(B, num_samples)`` mono float audio at 32 kHz
            (``num_samples`` = 160 000, 5 s).
          want_stages: also return the per-stage feature maps.
          want_spectrogram: also return the frontend's spectrogram.

        Returns:
          A :class:`PerchOutputsFull` dict; ``out["embedding"]`` is ``(B, D)``.
        """
        spectrogram = self.frontend(audio)        # (B, 1, T, F)
        out: BackboneOutputs = self.backbone(spectrogram, want_stages=want_stages)
        result: PerchOutputsFull = {
            "embedding": out.embedding,
            "spatial": out.spatial,
        }
        if want_stages:
            result["stages"] = out.stages
        if want_spectrogram:
            result["spectrogram"] = spectrogram
        return result

    @torch.no_grad()
    def embed(self, audio: Tensor) -> Tensor:
        """The ``(B, D)`` embedding of raw 32 kHz windows, in eval mode, no grad.

        Same input as :meth:`forward`.  Every submodule's train/eval flag is
        restored afterwards.
        """
        with _eval_mode(self):
            return self.forward(audio)["embedding"]

    def preprocess(
        self,
        audio: Tensor | np.ndarray,
        sample_rate: int,
        *,
        resample_method: ResampleMethod = "polyphase",
        hop_seconds: float | None = None,
        target_peak: float | None = PERCH_TARGET_PEAK,
    ) -> Tensor:
        """Turn mono audio into model-ready windows, as Perch's wrapper does.

        Reproduces perch-hoplite's ``TaxonomyModelTF.batch_embed`` input
        pipeline: resample to 32 kHz (``scipy.signal.resample_poly``
        equivalent by default), frame into ``num_samples`` windows
        (centre-padding clips shorter than one window, dropping a trailing
        partial window), then per-window mean removal and peak normalisation
        to ``target_peak``.

        Args:
          audio: ``(samples,)`` or ``(B, samples)`` mono audio, a
            ``torch.Tensor`` or a ``numpy.ndarray`` (converted with
            ``torch.as_tensor``, keeping its dtype; lists are not accepted).
            Not ``(samples, channels)``, the layout ``soundfile.read``
            returns: take one channel first, e.g. ``audio[:, 0]``.
          sample_rate: sample rate of ``audio`` in Hz.
          resample_method: see :func:`open_perch.audio.resample`.
          hop_seconds: hop between windows; defaults to the window length
            (5 s), the hoplite preset.
          target_peak: peak normalisation target; ``None`` disables it.

        Returns:
          ``(..., n_windows, num_samples)`` on ``audio``'s device (the CPU for
          an ndarray), as a tensor.

        Raises:
          TypeError: ``audio`` is neither a tensor nor an ndarray.
          ValueError: ``audio`` is not 1-D or 2-D, or looks like
            ``(samples, channels)`` (a last dimension of at most 8 that is
            smaller than the one before it).
        """
        audio = _audio_input(audio)
        frames = self._frames(audio, sample_rate, resample_method, hop_seconds)
        return normalize_audio(frames, target_peak)

    def _frames(
        self,
        audio: Tensor,
        sample_rate: int,
        resample_method: ResampleMethod,
        hop_seconds: float | None,
    ) -> Tensor:
        """Resample and frame, without normalising.  Usually a strided view,
        so overlapping windows cost no extra memory until they are copied."""
        if audio.ndim not in (1, 2):
            raise ValueError(
                f"audio must be (samples,) or (B, samples) mono audio, got shape "
                f"{tuple(audio.shape)}"
            )
        fe = self.cfg.frontend
        window = fe.num_samples
        # hoplite: hop_length = int(hop_size_s * sample_rate) (truncates).
        hop = window if hop_seconds is None else int(hop_seconds * fe.sample_rate)
        audio = resample(audio, sample_rate, fe.sample_rate, method=resample_method)
        return frame_audio(audio, window, hop)

    @torch.no_grad()
    def embed_audio(
        self,
        audio: Tensor | np.ndarray,
        sample_rate: int,
        *,
        resample_method: ResampleMethod = "polyphase",
        hop_seconds: float | None = None,
        target_peak: float | None = PERCH_TARGET_PEAK,
        batch_size: int | None = 64,
    ) -> Tensor:
        """Perch-equivalent embeddings of arbitrary mono audio.

        :meth:`preprocess` followed by :meth:`embed`, in eval mode and without
        gradients.  ``audio`` is moved to the model's device first.  Windows
        are normalised and go through the encoder ``batch_size`` at a time,
        so memory beyond the resampled recording stays bounded even with
        overlapping hops.

        Args:
          audio: ``(samples,)`` or ``(B, samples)`` mono audio, a
            ``torch.Tensor`` or a ``numpy.ndarray`` (converted with
            ``torch.as_tensor``, keeping its dtype; lists are not accepted).
            Not ``(samples, channels)``, the layout ``soundfile.read``
            returns: take one channel first, e.g. ``audio[:, 0]``.
          sample_rate: sample rate of ``audio`` in Hz.
          resample_method: see :func:`open_perch.audio.resample`.
          hop_seconds: hop between windows; defaults to the window length
            (5 s), the hoplite preset.
          target_peak: peak normalisation target; ``None`` disables it.
          batch_size: windows per encoder call; ``None`` runs all at once.

        Returns:
          ``(n_windows, D)`` or ``(B, n_windows, D)`` embeddings.

        Raises:
          TypeError: ``audio`` is neither a tensor nor an ndarray.
          ValueError: ``audio`` is not 1-D or 2-D, or looks like
            ``(samples, channels)`` (see :meth:`preprocess`), or
            ``batch_size`` is not positive.
        """
        audio = _audio_input(audio)
        device = self.frontend.window.device
        # Unnormalised windows, usually a view: with overlapping hops a copy of
        # every window can be many times the recording, so windows are only
        # gathered, normalised and embedded one batch at a time.
        audio = audio.to(device=device, dtype=_input_dtype_on(device, audio.dtype))
        frames = self._frames(audio, sample_rate, resample_method, hop_seconds)
        lead = frames.shape[:-1]
        total = lead.numel()
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be positive or None, got {batch_size}")
        if total == 0:  # e.g. an empty batch: nothing to embed (and nothing to cat)
            return torch.zeros(
                (*lead, self.embedding_dim), dtype=self.frontend.window.dtype, device=device
            )
        step = total if batch_size is None else batch_size
        with _eval_mode(self):
            embs = []
            for start in range(0, total, step):
                idx = torch.arange(start, min(start + step, total), device=device)
                batch = frames[torch.unravel_index(idx, lead)]       # (n, num_samples)
                embs.append(self.forward(normalize_audio(batch, target_peak))["embedding"])
        return torch.cat(embs).reshape(*lead, -1)


__all__ = [
    "PerchModel",
    "PerchOutputs",
    "PerchOutputsFull",
    "PERCH_V1_CONFIG",
    "PERCH_V2_CONFIG",
]
