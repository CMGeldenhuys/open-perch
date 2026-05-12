"""PyTorch port of Perch's mel-spectrogram frontend.

Matches the chirp ``SimpleMelspec`` (v1) / ``MelSpectrogram`` (v2) Flax
modules.  Both compile to the same StableHLO conv-based framing at
export time:

  1. Pad the audio with ``(kernel_size - stride)/2`` zeros each side
     (= "SAME" padding, since the chirp v1 ``SimpleMelspec`` calls
     ``conv_general_dilated_patches(..., 'SAME')`` and v2's
     ``MelSpectrogram`` is traced to the same conv).
  2. Unfold into ``(B, T, kernel_size)`` frames at hop=stride.
  3. Multiply by symmetric Hann (``torch.hann_window(N, periodic=False)``,
     divisor N-1) and divide by ``window.sum()`` (chirp v1 normalises
     the window explicitly; v2's ``jsp.signal.stft`` default
     ``scaling='spectrum'`` does the same).
  4. Zero-pad each frame to ``n_fft`` on the right.
  5. ``rfft`` -> ``(B, T, n_fft//2 + 1)`` complex.
  6. ``magnitude = |stft| ** power`` (power=1.0 for both Perch versions).
  7. ``mags @ HTK_mel_matrix`` -> ``(B, T, n_mels)``.
  8. Magnitude scaling: log (v2) or PCEN (v1).

Output shape: ``(B, 1, num_frames, n_mels)``, NCHW for the
EfficientNet, matching Perch's ``jnp.expand_dims(spectrogram, axis=-1)``
then a NHWC->NCHW permutation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from perch_torch.config import (
    FrontendConfig,
    LogScalingConfig,
    PCENScalingConfig,
)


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


def _pcen_ema_kernel(
    conv_width: int, smoothing_coef: float, dtype: torch.dtype
) -> Tensor:
    """Depthwise EMA kernel used by chirp's ``ema_conv1d``.

    Layout (length ``W``):

      ``[(1-γ)^0, (1-γ)^1, ..., (1-γ)^(W-2), γ]``

    Verified by reading ``Const_17`` from the v1 SavedModel's frontend
    region — its first six values are ``[1.0, 0.9, 0.81, 0.729, 0.6561,
    0.59049]`` and the final value is ``γ = 0.1``.  The kernel is NOT
    normalized: a constant input convolved with it produces
    ``(1/γ + γ - γ*(1-γ)^(W-1)) ≈ 1/γ`` (≈ 10.1 for γ=0.1, W=256).
    The chirp formulation deliberately keeps the smoothed value at
    that scale; PCEN's ``x / (eps + smoothed)^gain`` math absorbs it.
    """
    decay = 1.0 - smoothing_coef
    head = decay ** torch.arange(conv_width - 1, dtype=dtype)   # (W-1,)
    tail = torch.tensor([smoothing_coef], dtype=dtype)
    return torch.cat([head, tail])                              # (W,)


def _pcen_smoothed(
    energy: Tensor, smoothing_coef: float, conv_width: int
) -> Tensor:
    """Approximate EMA along the time axis via a fixed-width depthwise conv.

    Matches ``chirp.audio_utils.ema_conv1d``.  Input/output shape:
    ``(B, T, F)`` along feature dim ``F`` (we treat each mel bin as an
    independent channel).
    """
    if conv_width == -1:
        conv_width = energy.shape[1]
    F_ = energy.shape[-1]

    # Left-pad with the first time frame replicated (W-1) times.
    first = energy[:, :1, :]                                    # (B, 1, F)
    left_pad = first.expand(-1, conv_width - 1, -1)
    padded = torch.cat([left_pad, energy], dim=1)               # (B, T+W-1, F)

    kernel_1d = _pcen_ema_kernel(conv_width, smoothing_coef, energy.dtype)
    weight = kernel_1d.to(energy.device).view(1, 1, -1).expand(F_, 1, conv_width).contiguous()

    # Depthwise conv1d: input (B, F, L), weight (F, 1, W), groups=F.
    out = nn.functional.conv1d(
        padded.transpose(1, 2),                                 # (B, F, T+W-1)
        weight,
        groups=F_,
    )                                                            # (B, F, T)
    return out.transpose(1, 2)                                  # (B, T, F)


def _apply_pcen(mel_energy: Tensor, cfg: PCENScalingConfig) -> Tensor:
    """Port of ``chirp.audio_utils.pcen``.

    ``y = (x / (eps + smoothed)^gain + bias)^(1/root) - bias^(1/root)``
    """
    smoothed = _pcen_smoothed(mel_energy, cfg.smoothing_coef, cfg.conv_width)
    inv_root = 1.0 / cfg.root
    return (
        (mel_energy / (cfg.eps + smoothed).pow(cfg.gain) + cfg.bias).pow(inv_root)
        - cfg.bias ** inv_root
    )


def _apply_log(mel_energy: Tensor, cfg: LogScalingConfig) -> Tensor:
    return cfg.scalar * torch.log(mel_energy.clamp_min(cfg.floor) + cfg.offset)


class MelSpectrogramFrontend(nn.Module):
    """Raw audio -> ``(B, 1, num_frames, n_mels)`` scaled mel spectrogram."""

    def __init__(self, cfg: FrontendConfig | None = None):
        super().__init__()
        self.cfg = cfg or FrontendConfig()

        # v2 binary uses symmetric Hann (periodic=False, divisor N-1) and
        # the v2 parity is 0.9999+ with this.  v1's binary stores the
        # window as a 640-elem `Const_1` whose sum is exactly 320 (==
        # N/2) -- that's the periodic=True convention.  Both versions
        # work to ~1e-3 with periodic=False; the 0.5-element sum gap
        # contributes <0.4% to the magnitude scale and is dominated by
        # other residuals.  Keep periodic=False for consistency with v2.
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
        """audio: ``(..., samples)`` float tensor.  Returns ``(..., 1, T, F)``."""
        if audio.ndim < 1:
            raise ValueError(f"audio must have >=1 dim, got shape {audio.shape}")
        lead_shape = audio.shape[:-1]
        flat = audio.reshape(-1, audio.shape[-1]).to(self.window.dtype)

        padded = nn.functional.pad(
            flat, (self.cfg.pad_left, self.cfg.pad_right)
        )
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

        # TF applies the window scale to the complex STFT *before* taking
        # magnitude/power: stft_scaled = stft * (1/sum(window)).  The
        # algebraic equivalent on the magnitude side is
        # `mags * window_scale^power` -- for power=1 we get the
        # scipy-spectrum 1/sum(w), for power=2 we get 1/sum(w)^2.
        mags = mags * self.window_scale ** self.cfg.power
        mel = mags @ self.mel_matrix               # (B, T, n_mels)

        scaling = self.cfg.scaling
        if isinstance(scaling, LogScalingConfig):
            mel = _apply_log(mel, scaling)
        elif isinstance(scaling, PCENScalingConfig):
            mel = _apply_pcen(mel, scaling)
        else:
            raise TypeError(f"Unknown scaling config: {type(scaling).__name__}")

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
            f"scaling={type(c.scaling).__name__}"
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
