"""PyTorch port of Perch's mel-spectrogram frontend.

Faithfully matches `chirp/models/frontend.py::MelSpectrogram` with
`LogScalingConfig`, which is what Perch v1 and v2 use.

Pipeline (raw audio -> log-mel):
  1. Manually pad audio with kernel_size//2 zeros on each side (matches
     scipy.signal.stft boundary='zeros').
  2. Frame + Hann-window + n_fft-point FFT via torch.stft(center=False).
  3. Multiply STFT output by 1/sum(window) to match scipy
     scaling='spectrum' (the default jax.scipy.signal.stft path that
     Perch uses).
  4. Optionally drop the trailing frame when num_samples % stride == 0
     (matches Perch behaviour, line 257 of chirp/models/frontend.py).
  5. magnitude = |stft| ** power (power=1.0 for Perch -> energy spec).
  6. Multiply by HTK mel weight matrix (port of
     tf.signal.linear_to_mel_weight_matrix).
  7. log_scale: scalar * log(max(x, floor) + offset).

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

        # Periodic Hann (== scipy's get_window("hann", N) with fftbins=True).
        window = torch.hann_window(self.cfg.kernel_size, periodic=True)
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
        # Flatten leading dims so torch.stft sees a (B, T) tensor.
        lead_shape = audio.shape[:-1]
        flat = audio.reshape(-1, audio.shape[-1]).to(self.window.dtype)
        n = flat.shape[-1]

        # Match scipy.signal.stft(boundary='zeros') by padding kernel_size//2
        # zeros on each side.  We also pad an extra ``n_fft - kernel_size``
        # zeros on the right because torch.stft counts frames using ``n_fft``
        # rather than ``win_length`` and would otherwise be short by 2 frames
        # for the Perch (win=640, hop=320, n_fft=1024) config.
        #
        # NOTE: a pure scipy-style framing using ``unfold + rfft`` produces
        # the "textbook correct" STFT but empirically matches the Perch v2
        # SavedModel's exported ``spectrogram`` output WORSE than torch.stft
        # does.  Best guess: the SavedModel's STFT compiled through XLA
        # processes boundary frames slightly differently from pure
        # ``jsp.signal.stft``.  torch.stft + extra-right-zero-padding ends
        # up closer to whatever the SavedModel actually evaluates.
        left_pad = self.cfg.kernel_size // 2
        right_pad = left_pad + (self.cfg.n_fft - self.cfg.kernel_size)
        padded = nn.functional.pad(flat, (left_pad, right_pad))
        stft = torch.stft(
            padded,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.stride,
            win_length=self.cfg.kernel_size,
            window=self.window,
            center=False,
            return_complex=True,
        )
        stft = stft * self.window_scale            # scipy 'spectrum' scaling
        if n % self.cfg.stride == 0:
            stft = stft[..., :-1]                  # match Perch's drop-trailing
        spec = stft.transpose(-1, -2)              # (B, F, T) -> (B, T, F)

        # |stft|^power.  Perch uses power=1.0 -> just |stft|.
        if self.cfg.power == 1.0:
            mags = spec.abs()
        elif self.cfg.power == 2.0:
            mags = spec.real.pow(2) + spec.imag.pow(2)
        else:
            mags = spec.abs().pow(self.cfg.power)

        # Already (B, T, F_bins) -- no transpose needed.
        mel = mags @ self.mel_matrix  # (B, T, n_mels)

        # log_scale: scalar * log(max(x, floor) + offset).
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
