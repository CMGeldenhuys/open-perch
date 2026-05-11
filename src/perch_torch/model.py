"""Composite Perch model: mel-spec frontend + EfficientNet backbone."""

from __future__ import annotations

from typing import TypedDict

import torch
from torch import Tensor, nn

from perch_torch.backbone import BackboneOutputs, EfficientNetBackbone
from perch_torch.config import (
    PERCH_V1_CONFIG,
    PERCH_V2_CONFIG,
    PerchConfig,
    PerchVersion,
    perch_config,
)
from perch_torch.frontend import MelSpectrogramFrontend


class PerchOutputs(TypedDict, total=True):
    embedding: Tensor    # (B, D) GAP-pooled encoder output
    spatial: Tensor      # (B, D, H, W) encoder output before GAP


class PerchOutputsFull(PerchOutputs, total=False):
    stages: list[Tensor]  # per-stage spatial maps (only if want_stages=True)
    spectrogram: Tensor   # (B, 1, T, F) log-mel (only if want_spectrogram=True)


class PerchModel(nn.Module):
    """Perch v1 / v2 encoder.

    Forward takes raw audio ``(B, num_samples)`` at 32 kHz and returns the
    backbone outputs.  No classification head -- this module is intended for
    fine-tuning the encoder inside an external training pipeline.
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
        was_training = self.training
        self.eval()
        try:
            return self.forward(audio)["embedding"]
        finally:
            self.train(was_training)


__all__ = ["PerchModel", "PerchOutputs", "PERCH_V1_CONFIG", "PERCH_V2_CONFIG"]
