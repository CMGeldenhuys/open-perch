"""End-to-end smoke tests on PerchModel (random init)."""

from __future__ import annotations

import torch

from perch_torch.config import perch_config
from perch_torch.model import PerchModel


def test_perch_v2_forward_shapes() -> None:
    cfg = perch_config("v2")
    model = PerchModel(cfg)
    model.eval()
    audio = torch.zeros(2, cfg.frontend.num_samples)
    with torch.no_grad():
        out = model(audio, want_spectrogram=True)
    assert out["embedding"].shape == (2, cfg.embedding_dim)
    assert out["spatial"].shape[1] == cfg.embedding_dim
    assert out["spectrogram"].shape == (
        2, 1, cfg.frontend.num_frames, cfg.frontend.n_mels
    )


def test_perch_v1_forward_shapes() -> None:
    cfg = perch_config("v1")
    model = PerchModel(cfg)
    model.eval()
    audio = torch.zeros(1, cfg.frontend.num_samples)
    with torch.no_grad():
        out = model(audio)
    assert out["embedding"].shape == (1, cfg.embedding_dim)


def test_perch_train_step_runs() -> None:
    cfg = perch_config("v2")
    model = PerchModel(cfg)
    model.train()
    audio = torch.zeros(1, cfg.frontend.num_samples)
    out = model(audio)
    target = torch.zeros_like(out["embedding"])
    loss = (out["embedding"] - target).pow(2).mean()
    loss.backward()
    # First trainable param in the encoder (the stem conv) should have a grad.
    stem = model.backbone.encoder.conv_stem
    assert stem.weight.grad is not None
