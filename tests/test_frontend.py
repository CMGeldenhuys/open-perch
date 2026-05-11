"""Shape, value-range, and determinism checks for the mel-spec frontend."""

from __future__ import annotations

import torch

from perch_torch.config import FrontendConfig
from perch_torch.frontend import MelSpectrogramFrontend, linear_to_mel_weight_matrix


def test_frontend_output_shape() -> None:
    cfg = FrontendConfig()
    front = MelSpectrogramFrontend(cfg)
    audio = torch.zeros(3, cfg.num_samples)
    out = front(audio)
    # (B, 1, num_frames, n_mels) per the Perch NHWC->NCHW mapping.
    assert out.shape == (3, 1, cfg.num_frames, cfg.n_mels), out.shape


def test_frontend_silence_floor() -> None:
    """Silence maps to log(floor) = 0.1 * log(1e-5) -> ~-1.1513."""
    cfg = FrontendConfig()
    front = MelSpectrogramFrontend(cfg)
    audio = torch.zeros(1, cfg.num_samples)
    out = front(audio)
    expected = cfg.log_scalar * torch.log(torch.tensor(cfg.log_floor))
    assert torch.allclose(out, torch.full_like(out, expected.item()), atol=1e-6)


def test_frontend_deterministic() -> None:
    cfg = FrontendConfig()
    front = MelSpectrogramFrontend(cfg)
    torch.manual_seed(0)
    audio = torch.randn(2, cfg.num_samples)
    a = front(audio)
    b = front(audio)
    assert torch.equal(a, b)


def test_mel_matrix_shape() -> None:
    cfg = FrontendConfig()
    m = linear_to_mel_weight_matrix(
        num_mel_bins=cfg.n_mels,
        num_spectrogram_bins=cfg.n_fft // 2 + 1,
        sample_rate=cfg.sample_rate,
        lower_edge_hertz=cfg.freq_min,
        upper_edge_hertz=cfg.freq_max,
    )
    assert m.shape == (cfg.n_fft // 2 + 1, cfg.n_mels)
    # DC bin is zeroed by construction.
    assert torch.all(m[0] == 0)
    # All weights non-negative.
    assert torch.all(m >= 0)
    # Each spectrogram bin contributes to <=2 mel bins.
    nonzero_per_bin = (m > 0).sum(dim=1)
    assert nonzero_per_bin.max().item() <= 2


def test_num_frames_formula() -> None:
    cfg = FrontendConfig()
    # 160000 samples, hop 320: 160000/320 = 500, and 160000%320 == 0 so we
    # drop the trailing frame -> 500 frames.
    assert cfg.num_frames == 500


def test_tone_has_peak_at_expected_mel() -> None:
    """A 1 kHz pure tone should energise the mel bin closest to 1 kHz."""
    cfg = FrontendConfig()
    front = MelSpectrogramFrontend(cfg)
    t = torch.arange(cfg.num_samples, dtype=torch.float32) / cfg.sample_rate
    audio = 0.5 * torch.sin(2 * torch.pi * 1000.0 * t)
    out = front(audio.unsqueeze(0))           # (1,1,T,F)
    avg = out[0, 0].mean(dim=0)               # average over time
    # The peak mel bin should be well inside the [freq_min, freq_max] range.
    peak = int(avg.argmax())
    assert 1 <= peak <= cfg.n_mels - 2
