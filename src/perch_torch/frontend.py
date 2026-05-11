"""PyTorch port of Perch's mel-spectrogram frontend.

Matches the v2 SavedModel's StableHLO graph: conv-based framing with
(kernel_size - stride)/2 padding each side, symmetric Hann window
(`torch.hann_window(N, periodic=False)`, divisor N-1), zero-pad each
frame to n_fft, rfft.  This reproduces the SavedModel's spectrogram to
mean abs ~6e-6 / max abs ~3e-4 / cosine 1.0.

Pipeline (raw audio -> log-mel):
  1. Pad audio with (kernel_size - stride)//2 zeros each side (160 for
     Perch's k=640/s=320).  This gives exactly num_frames frames out.
  2. Unfold into (B, T, kernel_size) frames at hop=stride.
  3. Multiply by symmetric Hann (divisor N-1).
  4. Zero-pad each frame to n_fft on the right.
  5. rfft -> (B, T, n_fft//2 + 1) complex.
  6. magnitude = |stft| ** power (power=1.0 for Perch).
  7. Multiply by 1/sum(window) (scipy 'spectrum' scaling).
  8. mel = mags @ HTK mel matrix (port of
     tf.signal.linear_to_mel_weight_matrix).
  9. log_scale: scalar * log(max(x, floor) + offset).

Output shape: (B, 1, num_frames, n_mels) -- NCHW for the EfficientNet,
matching Perch's `jnp.expand_dims(spectrogram, axis=-1)` then a NHWC->NCHW
permutation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from perch_torch.config import FrontendConfig


def linear_to_mel_weight_matrix(
    num_mel_bins: int,
    num_spectrogram_bins: int,
    sample_rate: int,
    lower_edge_hertz: float,
    upper_edge_hertz: float,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Port of tf.signal.linear_to_mel_weight_matrix / chirp.signal.

    Reproduces chirp/signal.py::linear_to_mel_weight_matrix exactly:
      - HTK mel scale via the same break-frequency and high-frequency-Q
        constants as TensorFlow.
      - DC bin is excluded then re-padded with zeros, keeping output
        shape (num_spectrogram_bins, num_mel_bins).
    """
    # Constants from chirp/signal.py / TF signal ops.
    mel_break_freq_hz = 700.0
    mel_high_freq_q = 1127.0

    def hz_to_mel(f: Tensor) -> Tensor:
        return mel_high_freq_q * torch.log1p(f / mel_break_freq_hz)

    nyquist = sample_rate / 2.0
    # Drop DC bin (bands_to_zero=1 in chirp/signal.py).
    bands_to_zero = 1
    linear_freqs = torch.linspace(
        0.0, nyquist, num_spectrogram_bins, dtype=dtype
    )[bands_to_zero:]
    spectrogram_bins_mel = hz_to_mel(linear_freqs).unsqueeze(1)  # (S-1, 1)

    band_edges_mel = torch.linspace(
        hz_to_mel(torch.tensor(lower_edge_hertz, dtype=dtype)).item(),
        hz_to_mel(torch.tensor(upper_edge_hertz, dtype=dtype)).item(),
        num_mel_bins + 2,
        dtype=dtype,
    )
    lower_edge_mel = band_edges_mel[:-2].unsqueeze(0)
    center_mel = band_edges_mel[1:-1].unsqueeze(0)
    upper_edge_mel = band_edges_mel[2:].unsqueeze(0)

    lower_slopes = (spectrogram_bins_mel - lower_edge_mel) / (
        center_mel - lower_edge_mel
    )
    upper_slopes = (upper_edge_mel - spectrogram_bins_mel) / (
        upper_edge_mel - center_mel
    )
    mel_weights = torch.clamp(torch.minimum(lower_slopes, upper_slopes), min=0.0)
    # Re-pad DC bin with zeros so the matrix multiplies cleanly against the
    # full STFT (which includes the DC bin).
    return nn.functional.pad(mel_weights, (0, 0, bands_to_zero, 0))


class MelSpectrogramFrontend(nn.Module):
    """Raw audio -> (B, 1, num_frames, n_mels) log-mel spectrogram."""

    def __init__(self, cfg: FrontendConfig | None = None):
        super().__init__()
        self.cfg = cfg or FrontendConfig()

        # Symmetric Hann (divisor N-1) -- matches the SavedModel's StableHLO
        # which uses 0.5*(1 - cos(2*pi*i / (N-1))).  PyTorch's periodic=False
        # produces exactly that.
        window = torch.hann_window(self.cfg.kernel_size, periodic=False)
        # scipy.signal.stft default scaling='spectrum' divides by sum(window).
        win_sum = window.sum().clamp_min(torch.finfo(window.dtype).eps)
        self.register_buffer("window", window, persistent=False)
        self.register_buffer(
            "window_scale", (1.0 / win_sum).clone(), persistent=False
        )

        mel_matrix = linear_to_mel_weight_matrix(
            num_mel_bins=self.cfg.n_mels,
            num_spectrogram_bins=self.cfg.n_fft // 2 + 1,
            sample_rate=self.cfg.sample_rate,
            lower_edge_hertz=self.cfg.freq_min,
            upper_edge_hertz=self.cfg.freq_max,
        )
        self.register_buffer("mel_matrix", mel_matrix, persistent=False)

    @property
    def out_shape(self) -> tuple[int, int, int]:
        """(channels=1, num_frames, n_mels) for a single example."""
        return 1, self.cfg.num_frames, self.cfg.n_mels

    def forward(self, audio: Tensor) -> Tensor:
        """audio: (..., samples) float tensor.  Returns (..., 1, T, F)."""
        if audio.ndim < 1:
            raise ValueError(f"audio must have >=1 dim, got shape {audio.shape}")
        lead_shape = audio.shape[:-1]
        flat = audio.reshape(-1, audio.shape[-1]).to(self.window.dtype)

        # (kernel_size - stride)/2 each side -- gives exactly num_frames out
        # under conv-style framing (output = (N + 2P - K)/S + 1).
        pad = (self.cfg.kernel_size - self.cfg.stride) // 2
        padded = nn.functional.pad(flat, (pad, pad))
        frames = padded.unsqueeze(1).unfold(-1, self.cfg.kernel_size, self.cfg.stride).squeeze(1)
        frames = frames * self.window
        if self.cfg.n_fft > self.cfg.kernel_size:
            frames = nn.functional.pad(frames, (0, self.cfg.n_fft - self.cfg.kernel_size))
        stft = torch.fft.rfft(frames, n=self.cfg.n_fft)  # (B, T, F_bins)

        if self.cfg.power == 1.0:
            mags = stft.abs()
        elif self.cfg.power == 2.0:
            mags = stft.real.pow(2) + stft.imag.pow(2)
        else:
            mags = stft.abs().pow(self.cfg.power)

        mags = mags * self.window_scale            # scipy 'spectrum' scaling
        mel = mags @ self.mel_matrix               # (B, T, n_mels)

        mel = mel.clamp_min(self.cfg.log_floor) + self.cfg.log_offset
        mel = self.cfg.log_scalar * torch.log(mel)

        # NCHW: (B, 1, T, F) -- matches Perch's
        # `jnp.expand_dims(spectrogram, axis=-1)` (NHWC) under the
        # NHWC->NCHW transpose that PyTorch wants.
        mel = mel.unsqueeze(-3)
        return mel.reshape(*lead_shape, *mel.shape[-3:])

    def extra_repr(self) -> str:
        c = self.cfg
        return (
            f"sr={c.sample_rate}, win={c.kernel_size}, hop={c.stride}, "
            f"n_fft={c.n_fft}, n_mels={c.n_mels}, "
            f"f=({c.freq_min},{c.freq_max}), power={c.power}, "
            f"log=(floor={c.log_floor}, offset={c.log_offset}, "
            f"scalar={c.log_scalar})"
        )


__all__ = ["MelSpectrogramFrontend", "linear_to_mel_weight_matrix"]


def _check_math() -> None:
    """Sanity check the num_frames formula at import time only when run as main."""
    cfg = FrontendConfig()
    expected = cfg.num_samples // cfg.stride
    if cfg.num_samples % cfg.stride != 0:
        expected += 1
    assert cfg.num_frames == expected, (cfg.num_frames, expected)
    assert math.log2(cfg.n_fft).is_integer()


if __name__ == "__main__":
    _check_math()
    print("FrontendConfig OK")
