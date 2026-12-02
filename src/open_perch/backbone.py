"""EfficientNet backbone wrapper.

Uses timm's ``tf_efficientnet_b{1,3}`` variants, which match the
TensorFlow EfficientNet numerics that Perch was trained with:
  * ``pad_type='same'`` -> Conv2dSame, emulating TF's asymmetric SAME padding
    (except the stem, which Perch runs with VALID padding; patched below).
  * SiLU/Swish activation in stem, MBConv blocks and head, plus drop_path
    stochastic depth.
  * ``bn_eps=1e-5``: Flax's ``nn.BatchNorm`` default, overriding timm's
    tf_efficientnet default of 1e-3 (the TF Keras value).

We instantiate with ``in_chans=1`` and ``num_classes=0`` so the model takes a
single-channel (mel-spec) input and outputs the bare backbone -- no Perch
classification head is included (deferred).

A single timm model is used; intermediate stage outputs are captured via
forward hooks on each ``model.blocks[i]`` stage.  This keeps weight sharing
between the pooled embedding and the per-stage feature maps automatic during
training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import timm
import torch
from torch import Tensor, nn

from open_perch.config import PerchConfig


@dataclass
class BackboneOutputs:
    """Outputs of one :meth:`EfficientNetBackbone.forward` pass.

    Attributes:
      embedding: ``(B, D)`` global-average-pooled feature map.
      spatial: ``(B, D, H, W)`` final feature map (after ``conv_head``).
      stages: per-stage ``(B, C_i, H_i, W_i)`` maps (before ``conv_head``);
        empty unless ``want_stages=True``.
    """

    embedding: Tensor              # (B, D) global-avg-pooled
    spatial: Tensor                # (B, D, H, W) final feature map (post-conv_head)
    stages: list[Tensor]           # (B, C_i, H_i, W_i) per stage (pre-conv_head)


def _patch_stem_to_valid_padding(encoder: nn.Module) -> None:
    """Replace timm's Conv2dSame stem with a plain Conv2d(padding=0).

    chirp uses ``padding='VALID'`` for the stem conv, which produces an
    output 1 pixel smaller per spatial dim than timm's SAME-padded stem on
    the (500, 128) Perch mel-spec input.
    """
    old = encoder.conv_stem
    new = nn.Conv2d(
        old.in_channels,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=0,
        bias=old.bias is not None,
    )
    if old.weight.shape != new.weight.shape:
        raise RuntimeError(
            f"stem weight shape changed: {old.weight.shape} -> {new.weight.shape}"
        )
    new.weight = old.weight
    if old.bias is not None:
        new.bias = old.bias
    encoder.conv_stem = new


class EfficientNetBackbone(nn.Module):
    """timm ``tf_efficientnet_b{1,3}`` exposing pooled, spatial and per-stage outputs.

    Takes the frontend's ``(B, 1, T, F)`` spectrogram.  Usually built for you
    by :class:`~open_perch.PerchModel`.

    Args:
      cfg: model configuration (selects B1 or B3 via ``cfg.timm_model``).
      in_chans: input channels (1 for a mel spectrogram).
      drop_path_rate: stochastic-depth rate; defaults to ``cfg.drop_path_rate``.
    """

    def __init__(
        self,
        cfg: PerchConfig,
        in_chans: int = 1,
        drop_path_rate: float | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.in_chans = in_chans
        self.drop_path_rate: float = (
            drop_path_rate if drop_path_rate is not None else cfg.drop_path_rate
        )

        # forward_features() returns the unpooled spatial map AFTER conv_head
        # + bn2 -- this is the 1536-channel (B3) / 1280-channel (B1) feature
        # map that Perch GAP-pools into the embedding.
        self.encoder: nn.Module = timm.create_model(
            cfg.timm_model,
            pretrained=False,
            in_chans=in_chans,
            num_classes=0,
            global_pool="",
            drop_path_rate=self.drop_path_rate,
            # Flax nn.BatchNorm default epsilon is 1e-5; timm tf_efficientnet
            # variants default to 1e-3 (TF Keras default).
            bn_eps=1e-5,
        )

        # chirp/models/efficientnet.py's OpSet.activation defaults to nn.relu
        # in the open-source code, but the released checkpoints use SiLU in
        # the MBConv blocks (verified by SavedModel parity), so timm's
        # default activation is kept as-is.

        # Perch's stem uses padding='VALID' (no padding) -- see
        # chirp/models/efficientnet.py::Stem line ~176.  timm's tf_efficientnet
        # uses Conv2dSame for the stem (SAME padding).  Swap the stem to a
        # plain Conv2d(padding=0) so spatial alignment matches Perch.  Weight
        # shape (Cout, 1, 3, 3) is unchanged so the converted weights drop
        # straight in.
        _patch_stem_to_valid_padding(self.encoder)

        if cfg.embedding_dim != self.encoder.num_features:
            raise ValueError(
                f"Configured embedding_dim={cfg.embedding_dim} disagrees with "
                f"timm backbone num_features={self.encoder.num_features} for "
                f"model={cfg.timm_model!r}"
            )

        # Per-stage outputs are captured by hooks on each model.blocks[i].
        # timm stores EfficientNet stages as model.blocks: a Sequential of
        # Sequentials, one per stage (7 stages for EfficientNet).
        self._stage_cache: list[Tensor] = []
        self._stage_hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._stages_enabled = False
        # The hooks stay registered between calls; they only record while
        # this is set (inside a want_stages=True forward).
        self._capturing_stages = False

        self.feature_info: list[dict[str, Any]] = cast(
            list[dict[str, Any]], self.encoder.feature_info
        )

    @property
    def embedding_dim(self) -> int:
        """Size D of the pooled embedding."""
        return int(self.encoder.num_features)

    def _enable_stage_hooks(self) -> None:
        if self._stages_enabled:
            return
        for stage in self.encoder.blocks:
            handle = stage.register_forward_hook(self._stage_hook)
            self._stage_hooks.append(handle)
        self._stages_enabled = True

    def _stage_hook(self, _module: nn.Module, _inp, output: Tensor) -> None:
        if self._capturing_stages:
            self._stage_cache.append(output)

    def remove_stage_hooks(self) -> None:
        """Detach the per-stage forward hooks installed by ``want_stages=True``."""
        for h in self._stage_hooks:
            h.remove()
        self._stage_hooks.clear()
        self._stages_enabled = False

    def forward_spatial(self, x: Tensor) -> Tensor:
        """(B, 1, T, F) -> (B, D, H, W) post-conv_head."""
        return self.encoder.forward_features(x)

    def forward_pooled(self, spatial: Tensor) -> Tensor:
        """Global average pool: ``(B, D, H, W)`` -> ``(B, D)``."""
        return spatial.mean(dim=(-2, -1))

    def forward(self, x: Tensor, *, want_stages: bool = False) -> BackboneOutputs:
        """Encode a ``(B, 1, T, F)`` spectrogram.

        Args:
          x: frontend output.
          want_stages: also capture each EfficientNet stage's output.
        """
        stages: list[Tensor]
        if want_stages:
            self._enable_stage_hooks()
            self._stage_cache = []
            self._capturing_stages = True
            try:
                spatial = self.encoder.forward_features(x)
                stages = self._stage_cache
            finally:
                self._capturing_stages = False
                self._stage_cache = []
        else:
            spatial = self.encoder.forward_features(x)
            stages = []
        embedding = spatial.mean(dim=(-2, -1))
        return BackboneOutputs(embedding=embedding, spatial=spatial, stages=stages)


__all__ = ["EfficientNetBackbone", "BackboneOutputs"]
