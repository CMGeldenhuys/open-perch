"""Configuration dataclasses for Perch v1 and v2.

The frontend parameters come straight from
`chirp/models/perch_2.py::EmbeddingModel` and Hamer et al. 2023:

    MelSpectrogram(features=128, kernel_size=640, stride=320,
                   sample_rate=32_000, freq_range=(60, 16_000),
                   power=1.0, nfft=1024,
                   scaling_config=LogScalingConfig(floor=1e-2, offset=0.0,
                                                  scalar=0.1))

v1 and v2 share the frontend; only the EfficientNet variant and embedding
dimension differ.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


PerchVersion = Literal["v1", "v2"]


@dataclass(frozen=True)
class FrontendConfig:
    sample_rate: int = 32_000
    duration_seconds: float = 5.0
    kernel_size: int = 640        # window length in samples
    stride: int = 320             # hop length in samples
    n_fft: int = 1024
    n_mels: int = 128
    freq_min: float = 60.0
    freq_max: float = 16_000.0
    power: float = 1.0            # energy spec; sqrt of power
    # The chirp LogScalingConfig dataclass defaults to floor=1e-2, but the
    # actual Perch v2 training config used floor=1e-5 (see
    # chirp/train_tests/pipeline_test.py:332).  Empirically the released TF
    # checkpoint's spectrogram output bottoms out at 0.1*log(1e-5)=-1.151,
    # confirming this.
    log_floor: float = 1e-5
    log_offset: float = 0.0
    log_scalar: float = 0.1

    @property
    def num_samples(self) -> int:
        return int(round(self.sample_rate * self.duration_seconds))

    @property
    def num_frames(self) -> int:
        # scipy stft with boundary='zeros' + truncate-last when len%hop==0
        # Pads by kernel_size//2 each side, framed at hop=stride, then drops
        # final frame when input_length % stride == 0.
        t = self.num_samples
        frames = t // self.stride + 1
        if t % self.stride == 0:
            frames -= 1
        return frames


@dataclass(frozen=True)
class PerchConfig:
    version: PerchVersion
    timm_model: str               # e.g. "tf_efficientnet_b3"
    embedding_dim: int            # 1280 (v1), 1536 (v2)
    drop_path_rate: float
    frontend: FrontendConfig = field(default_factory=FrontendConfig)


PERCH_V1_CONFIG = PerchConfig(
    version="v1",
    timm_model="tf_efficientnet_b1",
    embedding_dim=1280,
    drop_path_rate=0.2,
)


PERCH_V2_CONFIG = PerchConfig(
    version="v2",
    timm_model="tf_efficientnet_b3",
    embedding_dim=1536,
    drop_path_rate=0.2,
)


def perch_config(version: PerchVersion) -> PerchConfig:
    if version == "v1":
        return PERCH_V1_CONFIG
    if version == "v2":
        return PERCH_V2_CONFIG
    raise ValueError(f"Unknown Perch version: {version!r}")
