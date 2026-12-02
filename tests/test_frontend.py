"""Shape, value-range, and determinism checks for the mel-spec frontend."""

from __future__ import annotations

import math

import pytest
import torch

from open_perch.config import (
    PERCH_V1_CONFIG,
    FrontendConfig,
    LogScalingConfig,
    perch_config,
)
from open_perch.frontend import (
    MelSpectrogramFrontend,
    _pcen_ema_kernel,
    linear_to_mel_weight_matrix,
)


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
    assert isinstance(cfg.scaling, LogScalingConfig)
    front = MelSpectrogramFrontend(cfg)
    audio = torch.zeros(1, cfg.num_samples)
    out = front(audio)
    expected = cfg.scaling.scalar * torch.log(torch.tensor(cfg.scaling.floor))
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


def test_pcen_kernel_matches_v1_binary() -> None:
    """v1's depthwise EMA kernel (read from SavedModel ``Const_17``) is
    ``[(1-γ)^0, (1-γ)^1, ..., (1-γ)^(W-2), γ]`` with γ=0.1, W=256.

    Last value MUST be γ, not (1-γ)^(W-1) — chirp's `ema_filter_weights`
    concatenates the geometric decay with a special γ tail tap rather
    than completing the geometric sequence.
    """
    k = _pcen_ema_kernel(256, 0.1, torch.float32)
    assert k.shape == (256,)
    # Head matches geometric decay 0.9^k.
    assert math.isclose(k[0].item(), 1.0, abs_tol=1e-7)
    assert math.isclose(k[1].item(), 0.9, abs_tol=1e-7)
    assert math.isclose(k[2].item(), 0.81, abs_tol=1e-6)
    # Tail tap = γ, not (1-γ)^(W-1).
    assert math.isclose(k[-1].item(), 0.1, abs_tol=1e-7)
    # Sum is 1/γ + γ (truncated): ≈ 10.1 for γ=0.1, W=256.
    assert math.isclose(k.sum().item(), 10.1, abs_tol=1e-3)


def test_pcen_silence_is_zero() -> None:
    """Silence -> post-PCEN frontend output is exactly 0.

    With smoothed=0 and bias^(1/root) cancelling, the PCEN formula
    ``(x/(eps+smoothed)^gain + bias)^(1/root) - bias^(1/root)``
    collapses to 0 regardless of (gain, bias, root).  Matches the
    v1 SavedModel: feeding silence yields all zeros at the ``frontend``
    output.
    """
    cfg = PERCH_V1_CONFIG.frontend
    front = MelSpectrogramFrontend(cfg)
    audio = torch.zeros(1, cfg.num_samples)
    out = front(audio)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-7)


def _tone_peak_bin(cfg: FrontendConfig, freq_hz: float = 1000.0) -> int:
    front = MelSpectrogramFrontend(cfg)
    t = torch.arange(cfg.num_samples, dtype=torch.float32) / cfg.sample_rate
    audio = 0.5 * torch.sin(2 * torch.pi * freq_hz * t)
    out = front(audio.unsqueeze(0))           # (1,1,T,F)
    return int(out[0, 0].mean(dim=0).argmax())  # average over time


@pytest.mark.parametrize("version", ["v2", "surfperch"])
def test_tone_peaks_at_mel_bin_of_its_fft_bin(version: str) -> None:
    """A 1 kHz tone sits exactly on FFT bin 32 (32 kHz / 1024 = 31.25 Hz);
    its mel peak must be the mel band that weights that FFT bin most."""
    cfg = perch_config(version).frontend
    fft_bin = round(1000.0 * cfg.n_fft / cfg.sample_rate)
    expected = int(MelSpectrogramFrontend(cfg).mel_matrix[fft_bin].argmax())
    assert _tone_peak_bin(cfg) == expected


def test_v1_tone_peaks_at_bin_48() -> None:
    """The v1 TF SavedModel puts a 1 kHz tone's peak at mel bin 48, which is
    what pins v1's (60, 10000) Hz mel range (see the config comment)."""
    assert _tone_peak_bin(PERCH_V1_CONFIG.frontend) == 48


@pytest.mark.parametrize(
    "version,periodic,window_sum",
    [("v1", True, 320.0), ("v2", False, 319.5), ("surfperch", False, 319.5)],
)
def test_hann_window_convention(version: str, periodic: bool, window_sum: float) -> None:
    """v1's SavedModel stores its Hann window as ``Const_1`` with sum 320.0
    (periodic); v2 and SurfPerch use the symmetric window (sum 319.5).
    Swapping either convention measurably breaks SavedModel parity."""
    cfg = perch_config(version).frontend
    assert cfg.window_periodic is periodic
    front = MelSpectrogramFrontend(cfg)
    assert math.isclose(front.window.sum().item(), window_sum, abs_tol=1e-3)
