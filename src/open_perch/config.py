"""Configuration dataclasses for Perch v1, v2 and SurfPerch.

Use :func:`perch_config` (or the ``PERCH_*_CONFIG`` constants) to get the
configuration of a released model; build a custom :class:`PerchConfig` only
to experiment with the architecture.

Frontend parameters come from ``chirp/configs/baseline.py`` (v1, B1) and
``chirp/configs/perch_2.py`` (v2, B3), both via
``chirp/models/frontend.py``, and were then checked against the released
SavedModels (which win where they disagree).  The versions share the STFT
parameters but differ in mel bins, frequency range and -- most
significantly -- magnitude scaling (PCEN for v1 and SurfPerch; log for v2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

PerchVersion = Literal["v1", "v2", "surfperch"]


@dataclass(frozen=True)
class LogScalingConfig:
    """Log-domain magnitude scaling: ``y = scalar * log(max(x, floor) + offset)``.

    Chirp's ``LogScalingConfig`` defaults to ``floor=1e-2``, but the
    released Perch v2 checkpoint was trained with ``floor=1e-5`` (the
    silence value of the SavedModel's ``spectrogram`` output is
    ``0.1 * log(1e-5) ≈ -1.1513``, confirming this).
    """

    floor: float = 1e-5
    offset: float = 0.0
    scalar: float = 0.1


@dataclass(frozen=True)
class PCENScalingConfig:
    """Per-Channel Energy Normalization (Wang et al., 2017).

    Approximates the EMA smoothing with a fixed-width depthwise
    convolution (``conv_width``) for JIT/export compatibility.  This is
    the variant used by Perch v1 via chirp's ``get_new_pcen_melspec_config``.
    """

    smoothing_coef: float = 0.01
    gain: float = 0.8
    bias: float = 0.01
    root: float = 4.0
    eps: float = 1e-6
    conv_width: int = 256


ScalingConfig = LogScalingConfig | PCENScalingConfig


FramePadMode = Literal["centered", "left"]


@dataclass(frozen=True)
class FrontendConfig:
    """Mel-spectrogram frontend parameters (see :class:`~open_perch.MelSpectrogramFrontend`).

    Attributes:
      sample_rate: input sample rate in Hz (32 kHz for every released model).
      duration_seconds: window length the model takes, in seconds.
      kernel_size: STFT window length in samples.
      stride: STFT hop length in samples.
      n_fft: FFT size (the window is zero-padded up to it).
      n_mels: number of mel bins.
      freq_min: lower edge of the mel filterbank in Hz.
      freq_max: upper edge of the mel filterbank in Hz.
      power: exponent applied to the STFT magnitude (1: magnitude, 2: power).
      scaling: magnitude scaling, :class:`LogScalingConfig` or
        :class:`PCENScalingConfig`.
      pad_mode: STFT framing; ``"centered"`` or ``"left"`` (see the comment
        on the field).
      window_periodic: periodic (``True``) or symmetric Hann window.
    """

    sample_rate: int = 32_000
    duration_seconds: float = 5.0
    kernel_size: int = 640        # window length in samples
    stride: int = 320             # hop length in samples
    n_fft: int = 1024
    n_mels: int = 128
    freq_min: float = 60.0
    freq_max: float = 16_000.0
    power: float = 1.0            # energy spec; sqrt of power
    scaling: ScalingConfig = field(default_factory=LogScalingConfig)
    # ``"centered"``: pad ``(K-S)/2`` zeros on each side (v2 default).
    # ``"left"``: pad ``K-S`` zeros on the LEFT only.  Matches chirp v1's
    # ``conv_general_dilated_patches('SAME')`` lowering, which JAX
    # computes with ``pad_total = K`` and then ``StridedSlice`` drops the
    # last frame — equivalent to left-only pad ``K-S`` with no right pad.
    pad_mode: FramePadMode = "centered"
    # Hann window convention.  ``False``: symmetric (divisor N-1, sum 319.5
    # for N=640), used by v2 and SurfPerch.  ``True``: periodic (divisor N,
    # sum 320), used by v1 -- its SavedModel stores the window as ``Const_1``
    # with sum exactly 320.  Each choice was confirmed against SavedModel
    # parity (scripts/compare_outputs.py); swapping it costs v1 ~100x in
    # frontend max-abs and drops SurfPerch's frontend cosine to ~0.993.
    window_periodic: bool = False

    @property
    def num_samples(self) -> int:
        """Samples per model window (160 000 for 5 s at 32 kHz)."""
        return int(round(self.sample_rate * self.duration_seconds))

    @property
    def pad_left(self) -> int:
        """Zeros padded before the first STFT frame."""
        if self.pad_mode == "left":
            return self.kernel_size - self.stride
        return (self.kernel_size - self.stride) // 2

    @property
    def pad_right(self) -> int:
        """Zeros padded after the last STFT frame."""
        if self.pad_mode == "left":
            return 0
        return (self.kernel_size - self.stride) // 2

    @property
    def num_frames(self) -> int:
        """Spectrogram frames per window (500 for every released model)."""
        return (
            (self.num_samples + self.pad_left + self.pad_right - self.kernel_size)
            // self.stride
            + 1
        )


@dataclass(frozen=True)
class PerchConfig:
    """Full model configuration: which backbone, embedding size and frontend.

    Attributes:
      version: ``"v1"``, ``"v2"`` or ``"surfperch"``; selects the weights
        layout and the published weights.
      timm_model: timm architecture name, e.g. ``"tf_efficientnet_b3"``.
      embedding_dim: size of the pooled embedding (1280 for B1, 1536 for B3).
      drop_path_rate: stochastic-depth rate used when training.
      frontend: the mel-spectrogram frontend parameters.
    """

    version: PerchVersion
    timm_model: str               # e.g. "tf_efficientnet_b3"
    embedding_dim: int            # 1280 (v1), 1536 (v2)
    drop_path_rate: float
    frontend: FrontendConfig = field(default_factory=FrontendConfig)


# v1's frontend uses PCEN scaling, 160 mel bins and a 60 Hz - 10 kHz mel
# range.  Chirp's ``presets.get_new_pcen_melspec_config`` suggests 50 Hz -
# 16 kHz, but the released SavedModel disagrees (see ``freq_min`` below).
# STFT params (kernel=640, stride=320, n_fft=1024) match v2 because both
# presets call ``get_melspec_defaults`` with ``sample_rate_hz=32000`` and
# ``frame_rate_hz=100``.
PERCH_V1_CONFIG = PerchConfig(
    version="v1",
    timm_model="tf_efficientnet_b1",
    embedding_dim=1280,
    drop_path_rate=0.2,
    # Frontend hyperparameters were recovered from the v1 Kaggle
    # SavedModel's graph_def, NOT from chirp's source.  Chirp's
    # `get_bio_pcen_melspec_config` (the closest public preset)
    # disagrees on every PCEN parameter.  Extraction notes:
    #   - smoothing_coef: kernel `Const_17` = [1, 0.9, 0.81, ...] -> γ=0.1
    #   - gain:   `_magnitude_scale/.../Pow` exponent = 0.5
    #   - bias:   `_magnitude_scale/.../AddV2` constant = 2.0
    #   - root:   `_magnitude_scale/.../Pow_1` exponent = 0.5  (so root=2)
    #   - eps:    `_magnitude_scale/.../AddV2` constant = 1e-6
    #   - bias^(1/root): `_magnitude_scale/.../Sub` constant = √2 ✓
    # power=2 (power spectrum) recovered from the binary: the einsum
    # before the mel matrix consumes `Pow(ComplexAbs(stft), 2.0)`, not
    # the magnitude.  v2 uses magnitude (power=1) so the global default
    # in ``FrontendConfig`` stays at 1.0.
    frontend=FrontendConfig(
        power=2.0,
        n_mels=160,
        # chirp's ``SimpleMelspec`` frames with ``conv_general_dilated_patches('SAME')``,
        # which on (audio=160000, K=640, S=320) yields 501 windowed frames with
        # ``pad_total=640`` (320 each side); a ``StridedSlice`` then drops the
        # last frame.  Equivalent to left-only pad of K-S=320 — see Bugs §10.
        pad_mode="left",
        # `Const_1` (the Hann window) sums to exactly 320 = N/2: periodic.
        window_periodic=True,
        # Recovered from the binary's `linear_to_mel_weight_matrix`
        # Const chain: the Cast inputs to the band-edge `log1p(f/700)`
        # are 60 (int32) and 10000 (int32).  Chirp's public
        # `get_bio_pcen_melspec_config` says (50, 16000) -- another
        # source-vs-binary disagreement.  A 1 kHz tone peaks at mel bin
        # 48 in the TF SavedModel, which matches (60, 10000) and
        # disagrees with (50, 16000) (would peak at bin 41).
        freq_min=60.0,
        freq_max=10_000.0,
        scaling=PCENScalingConfig(
            smoothing_coef=0.1,
            gain=0.5,
            bias=2.0,
            root=2.0,
            eps=1e-6,
            conv_width=256,
        ),
    ),
)


PERCH_V2_CONFIG = PerchConfig(
    version="v2",
    timm_model="tf_efficientnet_b3",
    embedding_dim=1536,
    drop_path_rate=0.2,
)


# SurfPerch (Williams et al. 2024, arxiv.org/abs/2404.16436) shares the B1
# encoder topology with v1 but uses a different frontend recovered from the
# Kaggle SavedModel `google/surfperch/tensorFlow2/1` graph_def:
#   - n_mels=128 (mel linspace = 129 edge points), freq=(50, 16000) Hz
#   - power=1.0 (einsum input is `Sqrt(real² + imag²)`, the magnitude)
#   - pad_mode="centered" (Conv2D op with padding='SAME' lowers to TF's
#     symmetric (K-S)/2 split — different from v1's `SimpleMelspec`, which
#     uses `lax.conv_general_dilated_patches('SAME')` plus a StridedSlice
#     drop-last, equivalent to left-only K-S pad).  So SurfPerch's framing
#     matches chirp's v2-class `MelSpectrogram`, not v1's.
#   - PCEN with chirp's public defaults: smoothing_coef=0.01, gain=0.8,
#     bias=0.01, root=4, eps=1e-6, conv_width=256 (matches `PCENScalingConfig`
#     defaults; cross-checked: EMA kernel Const_12 is [1, 0.99, 0.99², …, 0.01]
#     → 1-γ=0.99; pow exponents 0.8 and 0.25 = 1/root for root=4; AddV2 consts
#     1e-6 and 0.01; Sub const 0.316228 = 0.01^0.25 = bias^(1/root)).
PERCH_SURFPERCH_CONFIG = PerchConfig(
    version="surfperch",
    timm_model="tf_efficientnet_b1",
    embedding_dim=1280,
    drop_path_rate=0.2,
    frontend=FrontendConfig(
        freq_min=50.0,
        scaling=PCENScalingConfig(),
    ),
)


def perch_config(version: PerchVersion) -> PerchConfig:
    """The configuration of a released model.

    Args:
      version: ``"v1"``, ``"v2"`` or ``"surfperch"``.

    Raises:
      ValueError: unknown version.
    """
    if version == "v1":
        return PERCH_V1_CONFIG
    if version == "v2":
        return PERCH_V2_CONFIG
    if version == "surfperch":
        return PERCH_SURFPERCH_CONFIG
    raise ValueError(f"Unknown Perch version: {version!r}")
