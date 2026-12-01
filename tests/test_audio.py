"""Perch-faithful preprocessing: ``open_perch.audio`` vs the reference code.

The references are scipy's ``resample_poly`` and perch-hoplite's own wrapper
code, reproduced verbatim below so the tests need neither TensorFlow nor
perch-hoplite (librosa, scipy and soundfile come from the ``[test]`` extra).
"""

from __future__ import annotations

import math
from pathlib import Path

import librosa
import numpy as np
import pytest
import scipy.signal
import soundfile
import torch

from open_perch.audio import (
    PERCH_TARGET_PEAK,
    frame_audio,
    load_audio,
    normalize_audio,
    resample,
)

TARGET_SR = 32_000
SOURCE_RATES = [16_000, 22_050, 44_100, 48_000, 8_000, 96_000]
# Odd, very short, exact-output (n * up % down == 0) and longer lengths.
LENGTHS = [1, 2, 3, 7, 101, 441, 4_410, 16_001, 44_100, 48_000]


# ---------------------------------------------------------------------------
# Reference: perch-hoplite (https://github.com/google-research/perch-hoplite,
# Apache-2.0), reproduced verbatim apart from turning methods into functions.
#   * load_audio_window_soundfile: perch_hoplite/audio_io.py
#   * frame_audio / normalize_audio: perch_hoplite/zoo/zoo_interface.py
#     (EmbeddingModel methods, used by TaxonomyModelTF.batch_embed)
# ---------------------------------------------------------------------------


def hoplite_load_audio_window_soundfile(
    filepath, offset_s, sample_rate, window_size_s, dtype="float32"
):
    with open(filepath, "rb") as f:
        sf = soundfile.SoundFile(f)
        if offset_s > 0:
            offset = int(np.float32(offset_s) * sf.samplerate)
            sf.seek(offset)
        if window_size_s < 0:
            a = sf.read()
        else:
            window_size = int(window_size_s * sf.samplerate)
            a = sf.read(window_size)
    if len(a.shape) == 2:
        # Downstream ops expect mono audio, so reduce to mono.
        a = a[:, 0]
    if sample_rate > 0:
        a = librosa.resample(
            y=a, orig_sr=sf.samplerate, target_sr=sample_rate, res_type="polyphase"
        )
    return a.astype(dtype)


def hoplite_frame_audio(audio_array, window_size_s, hop_size_s, sample_rate):
    if window_size_s is None or window_size_s < 0:
        return np.expand_dims(audio_array, axis=-2)
    frame_length = int(window_size_s * sample_rate)
    hop_length = int(hop_size_s * sample_rate)
    if audio_array.shape[-1] < frame_length:
        audio_array = librosa.util.pad_center(audio_array, size=frame_length, axis=-1)
    # Librosa frames as [..., frame_length, frames], so we need a transpose.
    framed_audio = librosa.util.frame(
        audio_array,
        frame_length=frame_length,
        hop_length=hop_length,
        axis=-1,
    ).swapaxes(-1, -2)
    return framed_audio


def hoplite_normalize_audio(framed_audio, target_peak):
    if target_peak is None:
        return framed_audio
    framed_audio = framed_audio.copy()
    framed_audio -= np.mean(framed_audio, axis=-1, keepdims=True)
    peak_norm = np.max(np.abs(framed_audio), axis=-1, keepdims=True)
    # NOTE: hoplite passes no ``out=``, so silent windows are left
    # uninitialised.  open-perch returns zeros there; we do the same here so
    # the comparison is defined.
    framed_audio = np.divide(
        framed_audio, peak_norm, where=(peak_norm > 0.0), out=np.zeros_like(framed_audio)
    )
    framed_audio = framed_audio * target_peak
    return framed_audio


def scipy_resample(x: np.ndarray, src: int, tgt: int) -> np.ndarray:
    if src == tgt:
        return x
    g = math.gcd(src, tgt)
    return scipy.signal.resample_poly(x, tgt // g, src // g, axis=-1)


def _rng_audio(n: int, *lead: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((*lead, n))


# ---------------------------------------------------------------------------
# resample
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("src", SOURCE_RATES)
@pytest.mark.parametrize("n", LENGTHS)
def test_polyphase_matches_scipy_float64(src: int, n: int) -> None:
    x = _rng_audio(n)
    ref = scipy_resample(x, src, TARGET_SR)
    out = resample(torch.from_numpy(x), src, TARGET_SR)
    assert out.dtype == torch.float64
    assert out.shape == ref.shape
    np.testing.assert_allclose(out.numpy(), ref, rtol=0, atol=1e-10)


@pytest.mark.parametrize("src", SOURCE_RATES)
def test_polyphase_matches_scipy_float32(src: int) -> None:
    x = _rng_audio(16_001).astype(np.float32)
    ref = scipy_resample(x.astype(np.float64), src, TARGET_SR)
    out = resample(torch.from_numpy(x), src, TARGET_SR)
    assert out.dtype == torch.float32
    np.testing.assert_allclose(out.numpy(), ref, rtol=0, atol=1e-6)


@pytest.mark.parametrize("src", SOURCE_RATES)
@pytest.mark.parametrize("n", [3, 441, 16_001, 48_000])
def test_polyphase_and_scipy_method_match_librosa(src: int, n: int) -> None:
    """The exact call hoplite makes: ``librosa.resample(res_type='polyphase')``."""
    x = _rng_audio(n)
    ref = librosa.resample(x, orig_sr=src, target_sr=TARGET_SR, res_type="polyphase")
    for method in ("polyphase", "scipy"):
        out = resample(torch.from_numpy(x), src, TARGET_SR, method=method)
        assert out.shape == ref.shape, method
        np.testing.assert_allclose(out.numpy(), ref, rtol=0, atol=1e-10, err_msg=method)


def test_resample_identity_returns_input_values() -> None:
    x = torch.randn(3, 1000, dtype=torch.float64)
    for method in ("polyphase", "scipy", "torchaudio"):
        out = resample(x, TARGET_SR, TARGET_SR, method=method)
        assert torch.equal(out, x)


def test_resample_batch_dims() -> None:
    x = _rng_audio(12_345, 2, 3)
    out = resample(torch.from_numpy(x), 44_100, TARGET_SR)
    ref = scipy_resample(x, 44_100, TARGET_SR)
    assert out.shape == ref.shape == (2, 3, ref.shape[-1])
    np.testing.assert_allclose(out.numpy(), ref, rtol=0, atol=1e-10)


def test_resample_gcd_reduction() -> None:
    """Rates are reduced by their gcd, so (64k -> 32k) == (2 -> 1)."""
    x = torch.randn(999, dtype=torch.float64)
    ref = scipy.signal.resample_poly(x.numpy(), 1, 2)
    np.testing.assert_allclose(resample(x, 64_000, 32_000).numpy(), ref, rtol=0, atol=1e-10)


def test_resample_awkward_ratio_matches_scipy() -> None:
    """A coprime rate pair (up=320, down=441 after reduction is the common
    worst case; 44_101 has gcd 1 with 32k) still matches scipy."""
    x = _rng_audio(44_101 // 4)
    ref = scipy_resample(x, 44_101, TARGET_SR)
    out = resample(torch.from_numpy(x), 44_101, TARGET_SR)
    np.testing.assert_allclose(out.numpy(), ref, rtol=0, atol=1e-10)


def test_scipy_method_output_dtype_and_device() -> None:
    x = torch.randn(4_410, dtype=torch.float32)
    out = resample(x, 44_100, TARGET_SR, method="scipy")
    assert out.dtype == torch.float32 and out.device == x.device


def test_torchaudio_method_runs_and_differs_from_perch() -> None:
    x = torch.from_numpy(_rng_audio(44_100))
    ta = resample(x, 44_100, TARGET_SR, method="torchaudio")
    ref = torch.from_numpy(scipy_resample(x.numpy(), 44_100, TARGET_SR))
    assert ta.shape == ref.shape
    # Different filter: not Perch-equivalent (documented).
    assert (ta - ref).abs().max() > 1e-3


def test_resample_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="method"):
        resample(torch.zeros(10), 16_000, TARGET_SR, method="sinc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resample(torch.zeros(10, dtype=torch.int16), 16_000, TARGET_SR)
    with pytest.raises(ValueError):
        resample(torch.zeros(10), 0, TARGET_SR)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-10), (torch.float32, 1e-6)])
def test_polyphase_cuda_matches_scipy(dtype: torch.dtype, atol: float) -> None:
    x = _rng_audio(48_001, 2)
    ref = scipy_resample(x, 44_100, TARGET_SR)
    out = resample(torch.from_numpy(x).to("cuda", dtype), 44_100, TARGET_SR)
    assert out.device.type == "cuda" and out.dtype == dtype
    np.testing.assert_allclose(out.cpu().double().numpy(), ref, rtol=0, atol=atol)


# ---------------------------------------------------------------------------
# frame_audio + normalize_audio
# ---------------------------------------------------------------------------


# Small sample rate keeps the windows short; the logic is rate-independent.
FRAME_SR = 1_000
WINDOW_S = 5.0


@pytest.mark.parametrize("n", [1, 1_234, 4_999, 5_000, 5_001, 12_345, 15_000])
@pytest.mark.parametrize("hop_s", [1.0, 5.0])
def test_frame_and_normalize_match_hoplite(n: int, hop_s: float) -> None:
    x = _rng_audio(n, 2).astype(np.float32)
    ref_frames = hoplite_frame_audio(x, WINDOW_S, hop_s, FRAME_SR)
    ref = hoplite_normalize_audio(ref_frames, PERCH_TARGET_PEAK)

    window, hop = int(WINDOW_S * FRAME_SR), int(hop_s * FRAME_SR)
    frames = frame_audio(torch.from_numpy(x), window, hop)
    assert frames.shape == ref_frames.shape
    np.testing.assert_array_equal(frames.numpy(), ref_frames)

    out = normalize_audio(frames, PERCH_TARGET_PEAK)
    assert out.shape == ref.shape and out.dtype == torch.float32
    np.testing.assert_allclose(out.numpy(), ref, rtol=0, atol=1e-6)


def test_frame_audio_centre_pads_short_clips() -> None:
    x = torch.arange(1, 4, dtype=torch.float32)  # 3 samples into a 6-sample window
    frames = frame_audio(x, 6, 6)
    # librosa pad_center: lpad = (6 - 3) // 2 = 1.
    assert frames.tolist() == [[0.0, 1.0, 2.0, 3.0, 0.0, 0.0]]


def test_frame_audio_drops_trailing_partial_window() -> None:
    frames = frame_audio(torch.arange(14.0), 5, 5)
    assert frames.shape == (2, 5)
    assert frames[-1, -1].item() == 9.0


def test_normalize_peak_and_zero_mean() -> None:
    x = torch.randn(3, 4, 8_000) * 7.0 + 2.0
    out = normalize_audio(x)
    torch.testing.assert_close(
        out.abs().amax(-1), torch.full((3, 4), PERCH_TARGET_PEAK), rtol=0, atol=1e-6
    )
    torch.testing.assert_close(out.mean(-1), torch.zeros(3, 4), rtol=0, atol=1e-6)


def test_normalize_silence_is_zero() -> None:
    out = normalize_audio(torch.zeros(2, 1_000))
    assert torch.equal(out, torch.zeros(2, 1_000))


def test_normalize_none_is_passthrough() -> None:
    x = torch.randn(2, 100)
    assert normalize_audio(x, None) is x


# ---------------------------------------------------------------------------
# load_audio and the full chain
# ---------------------------------------------------------------------------


def _write_wav(path: Path, sr: int, n: int, channels: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    left = 0.3 * np.sin(2 * np.pi * 1_000.0 * t) + 0.05 * rng.standard_normal(n)
    data = left[:, None] if channels == 1 else np.stack([left, 0.9 * rng.standard_normal(n)], 1)
    soundfile.write(path, data * 0.5, sr, subtype="PCM_16")
    return data


def test_load_audio_takes_first_channel(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    _write_wav(path, TARGET_SR, 8_000, channels=2, seed=1)
    raw, _ = soundfile.read(path, dtype="float64", always_2d=True)
    audio = load_audio(path, TARGET_SR)
    assert audio.dtype == torch.float32 and audio.ndim == 1
    np.testing.assert_array_equal(audio.numpy(), raw[:, 0].astype(np.float32))


def test_load_audio_resamples_to_target(tmp_path: Path) -> None:
    path = tmp_path / "mono16k.wav"
    _write_wav(path, 16_000, 16_000, channels=1, seed=2)
    audio = load_audio(path, TARGET_SR)
    assert audio.shape == (32_000,)


@pytest.mark.parametrize(
    "sr,seconds,channels",
    [(48_000, 7.3, 2), (16_000, 3.0, 1), (16_000, 12.3, 1), (44_100, 10.0, 1)],
    ids=["48k-stereo-7.3s", "16k-mono-3s", "16k-mono-12.3s", "44k1-mono-10s"],
)
@pytest.mark.parametrize("hop_s", [1.0, 5.0])
def test_full_chain_matches_hoplite(
    tmp_path: Path, sr: int, seconds: float, channels: int, hop_s: float
) -> None:
    path = tmp_path / "clip.wav"
    _write_wav(path, sr, int(seconds * sr), channels=channels, seed=3)

    ref_audio = hoplite_load_audio_window_soundfile(path, 0.0, TARGET_SR, -1.0)
    ref = hoplite_normalize_audio(
        hoplite_frame_audio(ref_audio[np.newaxis], WINDOW_S, hop_s, TARGET_SR),
        PERCH_TARGET_PEAK,
    )[0]

    audio = load_audio(path, TARGET_SR)
    np.testing.assert_allclose(audio.numpy(), ref_audio, rtol=0, atol=1e-6)
    out = normalize_audio(
        frame_audio(audio, int(WINDOW_S * TARGET_SR), int(hop_s * TARGET_SR))
    )
    assert out.shape == ref.shape
    np.testing.assert_allclose(out.numpy(), ref, rtol=0, atol=1e-6)


@pytest.mark.parametrize("src", [16_000, 44_100, 96_000])
def test_resample_empty_input(src: int) -> None:
    """Empty input gives empty output, as scipy does (not a conv1d error)."""
    out = resample(torch.zeros(3, 0, dtype=torch.float64), src, TARGET_SR)
    assert out.shape == (3, 0)
    assert scipy_resample(np.zeros((3, 0)), src, TARGET_SR).shape == (3, 0)



@pytest.mark.parametrize("method", ["polyphase", "scipy", "torchaudio"])
def test_resample_empty_batch(method: str) -> None:
    """A ``(0, n)`` batch resamples to ``(0, n_out)``, as scipy does, so an
    empty batch reaches ``embed_audio`` instead of failing in a reshape."""
    out = resample(torch.zeros(0, 1_000), 16_000, TARGET_SR, method=method)
    assert out.shape == (0, 2_000)
    assert scipy_resample(np.zeros((0, 1_000)), 16_000, TARGET_SR).shape == (0, 2_000)

def test_polyphase_cache_built_in_inference_mode_supports_autograd() -> None:
    # The polyphase filters are cached per (up, down).  If the first call for
    # a ratio happens under torch.inference_mode(), the cached tensors must
    # not be inference tensors, or later autograd calls on CPU would fail.
    from open_perch.audio import _polyphase_plan

    _polyphase_plan.cache_clear()
    with torch.inference_mode():
        resample(torch.randn(1000, dtype=torch.float64), 16_000, 32_000)
    x = torch.randn(1000, dtype=torch.float64, requires_grad=True)
    resample(x, 16_000, 32_000).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
