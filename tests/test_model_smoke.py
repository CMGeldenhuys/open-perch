"""End-to-end smoke tests on PerchModel (random init)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch

from open_perch.config import perch_config
from open_perch.model import PerchModel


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


# ---------------------------------------------------------------------------
# preprocess / embed_audio
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def v1_model() -> PerchModel:
    # v1 (B1) is the cheapest backbone; preprocessing is version-independent.
    torch.manual_seed(0)
    return PerchModel("v1").eval()


@pytest.mark.parametrize("seconds,n_windows", [(3.0, 1), (5.0, 1), (12.3, 2)])
def test_preprocess_and_embed_audio_shapes(
    v1_model: PerchModel, seconds: float, n_windows: int
) -> None:
    window = v1_model.cfg.frontend.num_samples
    audio = torch.randn(int(seconds * 16_000))
    frames = v1_model.preprocess(audio, 16_000)
    assert frames.shape == (n_windows, window)

    batch = torch.randn(2, int(seconds * 16_000))
    assert v1_model.preprocess(batch, 16_000).shape == (2, n_windows, window)

    emb = v1_model.embed_audio(batch, 16_000)
    assert emb.shape == (2, n_windows, v1_model.embedding_dim)


def test_preprocess_hop(v1_model: PerchModel) -> None:
    audio = torch.randn(12 * 32_000)
    # (12 s - 5 s) / 1 s + 1 = 8 windows; hoplite drops the partial tail.
    assert v1_model.preprocess(audio, 32_000, hop_seconds=1.0).shape[0] == 8


def test_preprocess_target_peak_none_is_raw_frames(v1_model: PerchModel) -> None:
    audio = torch.randn(10 * 32_000)
    frames = v1_model.preprocess(audio, 32_000, target_peak=None)
    torch.testing.assert_close(frames, audio.view(2, -1))


def test_preprocess_rejects_bad_shapes(v1_model: PerchModel) -> None:
    with pytest.raises(ValueError):
        v1_model.preprocess(torch.zeros(2, 2, 100), 32_000)


@pytest.mark.parametrize("method", ["preprocess", "embed_audio"])
def test_samples_channels_layout_is_rejected(v1_model: PerchModel, method: str) -> None:
    """``soundfile.read`` gives stereo as ``(samples, channels)``; read as a
    batch that is thousands of 2-sample clips (and an out-of-memory error).
    Kept short so that, if the check breaks, the test fails fast instead of
    trying to allocate gigabytes."""
    stereo = torch.randn(100, 2)
    with pytest.raises(ValueError, match=r"\(samples, channels\)") as info:
        getattr(v1_model, method)(stereo, 16_000)
    message = str(info.value)
    assert "soundfile.read" in message
    assert "audio[:, 0]" in message
    assert "load_audio" in message


def test_short_batch_of_clips_is_not_mistaken_for_channels(v1_model: PerchModel) -> None:
    """A ``(B, samples)`` batch with few clips is still a batch."""
    batch = torch.randn(2, 16_000)
    assert v1_model.preprocess(batch, 16_000).shape == (2, 1, v1_model.cfg.frontend.num_samples)
    assert v1_model.embed_audio(batch, 16_000).shape == (2, 1, v1_model.embedding_dim)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_numpy_audio_matches_the_equivalent_tensor(
    v1_model: PerchModel, dtype: type[np.floating]
) -> None:
    """NumPy input, e.g. ``soundfile.read(...)[:, 0]``: a non-contiguous view."""
    stereo = np.random.default_rng(0).standard_normal((int(6.5 * 16_000), 2)).astype(dtype)
    audio = stereo[:, 0]
    before = audio.copy()
    tensor = torch.from_numpy(audio.copy())

    frames = v1_model.preprocess(audio, 16_000)
    assert isinstance(frames, torch.Tensor)
    assert frames.dtype == tensor.dtype                          # dtype is kept
    torch.testing.assert_close(frames, v1_model.preprocess(tensor, 16_000), rtol=0, atol=0)
    torch.testing.assert_close(
        v1_model.embed_audio(audio, 16_000), v1_model.embed_audio(tensor, 16_000), rtol=0, atol=0
    )
    # torch.as_tensor shares memory with the array; the caller's audio is untouched.
    v1_model.preprocess(audio, 32_000)
    v1_model.embed_audio(audio, 32_000)
    np.testing.assert_array_equal(audio, before)
    # Negative strides, which torch.as_tensor cannot take directly.
    torch.testing.assert_close(
        v1_model.preprocess(audio[::-1], 16_000),
        v1_model.preprocess(tensor.flip(0), 16_000),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("method", ["preprocess", "embed_audio"])
@pytest.mark.parametrize("audio", [[0.0] * 16_000, 0.5, "recording.wav"], ids=["list", "float", "str"])
def test_audio_that_is_neither_tensor_nor_ndarray_is_rejected(
    v1_model: PerchModel, method: str, audio: object
) -> None:
    with pytest.raises(TypeError, match="torch.Tensor or a numpy.ndarray"):
        getattr(v1_model, method)(audio, 16_000)


def test_numpy_samples_channels_layout_is_rejected(v1_model: PerchModel) -> None:
    with pytest.raises(ValueError, match=r"\(samples, channels\)"):
        v1_model.embed_audio(np.zeros((100, 2)), 16_000)


# NOTE: a randomly initialised backbone maps every input to a near-constant
# ~1e-7 embedding, so invariance checks on embeddings would pass vacuously.
# They are made on the preprocessed windows and the frontend spectrogram
# instead, and `embed_audio`'s wiring is checked exactly against `embed`.


def _spectrogram(model: PerchModel, frames: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model.frontend(frames.reshape(-1, frames.shape[-1]).float())


def test_embed_audio_is_embed_of_preprocess(v1_model: PerchModel) -> None:
    audio = torch.randn(2, int(12.3 * 16_000))
    frames = v1_model.preprocess(audio, 16_000, hop_seconds=2.0)
    expected = v1_model.embed(frames.reshape(-1, frames.shape[-1])).view(2, -1, 1280)
    torch.testing.assert_close(
        v1_model.embed_audio(audio, 16_000, hop_seconds=2.0), expected, rtol=0, atol=0
    )


def test_preprocess_is_scale_invariant(v1_model: PerchModel) -> None:
    """Peak normalisation is wired in: positive gain changes nothing."""
    audio = torch.randn(int(12.3 * 16_000))
    a = v1_model.preprocess(audio, 16_000)
    b = v1_model.preprocess(3.7 * audio, 16_000)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    torch.testing.assert_close(
        _spectrogram(v1_model, a), _spectrogram(v1_model, b), rtol=0, atol=1e-5
    )


def test_preprocess_is_offset_invariant(v1_model: PerchModel) -> None:
    """Mean removal is wired in.  Exact only without resampling or centre
    padding (both put zeros into a window's mean), hence 32 kHz, 10 s."""
    audio = torch.randn(10 * 32_000)
    a = v1_model.preprocess(audio, 32_000)
    b = v1_model.preprocess(2.0 * audio + 0.3, 32_000)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    torch.testing.assert_close(
        _spectrogram(v1_model, a), _spectrogram(v1_model, b), rtol=0, atol=1e-5
    )


def test_embed_audio_batch_size_does_not_change_result(v1_model: PerchModel) -> None:
    audio = torch.randn(3, 11 * 32_000)
    a = v1_model.embed_audio(audio, 32_000, hop_seconds=2.0)
    b = v1_model.embed_audio(audio, 32_000, hop_seconds=2.0, batch_size=2)
    torch.testing.assert_close(a, b)


def test_embed_audio_normalises_one_batch_at_a_time(
    v1_model: PerchModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows are normalised per batch, never all at once, so overlapping
    hops on a long recording don't materialise every window in memory."""
    import open_perch.model as model_mod

    seen: list[int] = []
    real = model_mod.normalize_audio

    def spy(frames: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        seen.append(frames.reshape(-1, frames.shape[-1]).shape[0])
        return real(frames, *args, **kwargs)

    monkeypatch.setattr(model_mod, "normalize_audio", spy)
    v1_model.embed_audio(torch.randn(2, 11 * 32_000), 32_000, hop_seconds=1.0, batch_size=3)
    assert seen and max(seen) <= 3
    assert sum(seen) == 2 * 7  # every window normalised exactly once


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_embed_audio_peak_memory_does_not_grow_with_windows() -> None:
    model = PerchModel("v1").cuda()

    def peak_extra(seconds: int) -> int:
        audio = torch.randn(seconds * 32_000, device="cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        model.embed_audio(audio, 32_000, hop_seconds=1.0, batch_size=4)
        return torch.cuda.max_memory_allocated() - base

    short, long = peak_extra(60), peak_extra(600)   # 56 vs 596 windows
    assert long < 2 * short, (short, long)


def test_forward_stays_raw(v1_model: PerchModel) -> None:
    """``forward`` applies no normalisation: input gain changes the spectrogram."""
    audio = 0.1 * torch.randn(1, v1_model.cfg.frontend.num_samples)
    with torch.no_grad():
        a = v1_model(audio, want_spectrogram=True)["spectrogram"]
        b = v1_model(3.0 * audio, want_spectrogram=True)["spectrogram"]
    assert (a - b).abs().max() > 1e-2


def test_embed_audio_restores_training_mode() -> None:
    model = PerchModel("v1").train()
    model.embed_audio(torch.randn(32_000), 32_000)
    assert model.training


@pytest.mark.parametrize("method", ["embed", "embed_audio"])
def test_embed_restores_per_module_training_flags(method: str) -> None:
    """A module the caller froze with ``.eval()`` (e.g. BatchNorm while
    fine-tuning) must stay in eval after ``embed`` / ``embed_audio``."""
    model = PerchModel("v1").train()
    frozen = model.backbone.encoder.bn1
    frozen.eval()
    before = {name: m.training for name, m in model.named_modules()}
    audio = torch.randn(1, model.cfg.frontend.num_samples)
    if method == "embed":
        model.embed(audio)
    else:
        model.embed_audio(audio, model.cfg.frontend.sample_rate)
    assert {name: m.training for name, m in model.named_modules()} == before
    assert not frozen.training


def test_preprocess_does_not_import_optional_deps() -> None:
    """librosa is test-only; scipy/soundfile are optional extras.  The default
    path (import + preprocess) must not pull any of them in.  Runs in a
    subprocess because this test session itself imports them."""
    code = (
        "import sys, torch, open_perch\n"
        "m = open_perch.PerchModel('v1')\n"
        "m.preprocess(torch.randn(3 * 44_100), 44_100)\n"
        "bad = [k for k in ('librosa', 'scipy', 'soundfile') if k in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("batch_size", [64, None])
def test_embed_audio_empty_batch(v1_model: PerchModel, batch_size: int | None) -> None:
    """A ``(0, samples)`` batch gives an empty ``(0, n_windows, D)`` result."""
    sr = v1_model.cfg.frontend.sample_rate      # no resampling: exercises the batching
    audio = torch.zeros(0, 12 * sr)
    emb = v1_model.embed_audio(audio, sr, batch_size=batch_size)
    assert emb.shape == (0, 2, v1_model.embedding_dim)
    assert emb.dtype == torch.float32


@pytest.mark.parametrize(
    "device,dtype,expected",
    [
        ("mps", torch.float64, torch.float32),   # MPS has no float64
        ("mps", torch.float32, torch.float32),
        ("mps", torch.float16, torch.float16),
        ("cpu", torch.float64, torch.float64),   # CPU/CUDA keep float64 input
        ("cuda", torch.float64, torch.float64),
        ("cpu", torch.float32, torch.float32),
    ],
)
def test_embed_audio_input_dtype(device: str, dtype: torch.dtype, expected: torch.dtype) -> None:
    """``embed_audio`` moves audio to the model before resampling; on MPS a
    float64 input must become float32 in that same ``.to()``.  A pure
    decision, so it is testable without an MPS device."""
    from open_perch.model import _input_dtype_on

    assert _input_dtype_on(torch.device(device), dtype) == expected
