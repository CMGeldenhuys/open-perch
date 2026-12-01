"""Backbone forward-pass shape checks (random init, no checkpoint)."""

from __future__ import annotations

import pytest
import torch

from open_perch.backbone import EfficientNetBackbone
from open_perch.config import PERCH_V1_CONFIG, PERCH_V2_CONFIG


def test_b3_spatial_and_pool_shapes() -> None:
    cfg = PERCH_V2_CONFIG
    bb = EfficientNetBackbone(cfg)
    bb.eval()
    # Perch input shape: (B, 1, T=500, F=128)
    x = torch.zeros(2, 1, cfg.frontend.num_frames, cfg.frontend.n_mels)
    with torch.no_grad():
        out = bb(x)
    assert out.embedding.shape == (2, cfg.embedding_dim)
    assert out.spatial.shape[0] == 2
    assert out.spatial.shape[1] == cfg.embedding_dim
    # 5 stride-2 reductions: H ~= ceil(500/32)=16, W = 128/32 = 4 (B3 same).
    assert out.spatial.shape[2] >= 1 and out.spatial.shape[3] >= 1


def test_b1_spatial_and_pool_shapes() -> None:
    cfg = PERCH_V1_CONFIG
    bb = EfficientNetBackbone(cfg)
    bb.eval()
    x = torch.zeros(1, 1, cfg.frontend.num_frames, cfg.frontend.n_mels)
    with torch.no_grad():
        out = bb(x)
    assert out.embedding.shape == (1, cfg.embedding_dim)
    assert out.spatial.shape[1] == cfg.embedding_dim


@pytest.mark.parametrize("cfg", [PERCH_V1_CONFIG, PERCH_V2_CONFIG], ids=["v1", "v2"])
def test_stages_returned_when_requested(cfg) -> None:
    bb = EfficientNetBackbone(cfg)
    bb.eval()
    x = torch.zeros(1, 1, cfg.frontend.num_frames, cfg.frontend.n_mels)
    with torch.no_grad():
        out = bb(x, want_stages=True)
    # EfficientNet has 7 internal stages in timm.  At minimum we expect >= 5.
    assert len(out.stages) >= 5
    for s in out.stages:
        assert s.shape[0] == 1


def test_backward_pass_runs() -> None:
    """Smoke check: the encoder is trainable."""
    cfg = PERCH_V2_CONFIG
    bb = EfficientNetBackbone(cfg)
    bb.train()
    x = torch.zeros(1, 1, cfg.frontend.num_frames, cfg.frontend.n_mels)
    out = bb(x)
    loss = out.embedding.sum()
    loss.backward()
    # Verify at least one stem-level conv received gradient.
    stem = bb.encoder.conv_stem
    assert stem.weight.grad is not None
    assert torch.isfinite(stem.weight.grad).all()


def test_stage_hooks_capture_nothing_after_want_stages_call() -> None:
    """After one ``want_stages=True`` call the hooks must not keep capturing:
    otherwise every later forward leaks 7 stage maps (and their graphs)."""
    cfg = PERCH_V1_CONFIG
    bb = EfficientNetBackbone(cfg).eval()
    x = torch.zeros(1, 1, cfg.frontend.num_frames, cfg.frontend.n_mels)
    with torch.no_grad():
        with_stages = bb(x, want_stages=True)
        assert len(with_stages.stages) == len(bb.encoder.blocks)
        plain = bb(x)
        bb(x)
    assert plain.stages == []
    assert len(bb._stage_cache) == 0
