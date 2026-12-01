"""Composite Perch model: mel-spec frontend + EfficientNet backbone."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypedDict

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
    embedding: Tensor    # (B, D) GAP-pooled encoder output
    spatial: Tensor      # (B, D, H, W) encoder output before GAP


class PerchOutputsFull(PerchOutputs, total=False):
    stages: list[Tensor]  # per-stage spatial maps (only if want_stages=True)
    spectrogram: Tensor   # (B, 1, T, F) log-mel (only if want_spectrogram=True)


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
    encoder inside an external training pipeline.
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

        self.frontend = MelSpectrogramFrontend(cfg.frontend)
        self.backbone = EfficientNetBackbone(
            cfg, in_chans=1, drop_path_rate=drop_path_rate
        )

    @property
    def embedding_dim(self) -> int:
        return self.backbone.embedding_dim

    def forward(
        self,
        audio: Tensor,
        *,
        want_stages: bool = False,
        want_spectrogram: bool = False,
    ) -> PerchOutputsFull:
        """Run the frontend + encoder on raw 32 kHz windows.

        ``audio`` is ``(B, num_samples)`` and is used as-is (no
        normalisation), matching the SavedModel's ``serving_default``.  For
        Perch-equivalent inputs from arbitrary audio see :meth:`preprocess`
        and :meth:`embed_audio`.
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
        """Convenience: returns the (B, D) embedding only, eval-mode safe."""
        with _eval_mode(self):
            return self.forward(audio)["embedding"]

    def preprocess(
        self,
        audio: Tensor,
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
          audio: ``(samples,)`` or ``(B, samples)`` mono audio.
          sample_rate: sample rate of ``audio`` in Hz.
          resample_method: see :func:`open_perch.audio.resample`.
          hop_seconds: hop between windows; defaults to the window length
            (5 s), the hoplite preset.
          target_peak: peak normalisation target; ``None`` disables it.

        Returns:
          ``(..., n_windows, num_samples)`` on ``audio``'s device.
        """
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
        audio: Tensor,
        sample_rate: int,
        *,
        batch_size: int | None = 64,
        **preprocess_kwargs,
    ) -> Tensor:
        """Perch-equivalent embeddings of arbitrary mono audio.

        :meth:`preprocess` followed by :meth:`embed`, in eval mode and without
        gradients.  ``audio`` is moved to the model's device first.  Windows go
        through the encoder ``batch_size`` at a time (``None``: all at once).

        Returns ``(..., n_windows, D)``.
        """
        target_peak = preprocess_kwargs.pop("target_peak", PERCH_TARGET_PEAK)
        device = self.frontend.window.device
        # Unnormalised windows, usually a view: with overlapping hops a copy of
        # every window can be many times the recording, so windows are only
        # gathered, normalised and embedded one batch at a time.
        frames = self._frames(
            audio.to(device),
            sample_rate,
            preprocess_kwargs.pop("resample_method", "polyphase"),
            preprocess_kwargs.pop("hop_seconds", None),
        )
        if preprocess_kwargs:
            raise TypeError(f"unexpected keyword arguments: {sorted(preprocess_kwargs)}")
        lead = frames.shape[:-1]
        total = lead.numel()
        step = total if batch_size is None else batch_size
        if step <= 0:
            raise ValueError(f"batch_size must be positive or None, got {batch_size}")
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
