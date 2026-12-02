"""Perch-faithful audio preprocessing.

The Perch SavedModels take fixed 5 s windows of 32 kHz audio, but what Perch
does to a recording *before* the SavedModel lives in perch-hoplite's Python
wrapper (``TaxonomyModelTF.batch_embed``), used for Perch v1, v2 and
SurfPerch alike:

1. ``audio_io.load_audio_window_soundfile``: read with soundfile (float64),
   keep the **first channel**, resample with
   ``librosa.resample(res_type='polyphase')`` (= ``scipy.signal.resample_poly``),
   cast to float32.
2. ``EmbeddingModel.frame_audio``: clips shorter than one window are
   **centre-padded**; then frame with ``librosa.util.frame``, which **drops
   the trailing partial window**.
3. ``EmbeddingModel.normalize_audio``: per window, subtract the mean (pad
   zeros included), divide by the absolute peak and multiply by
   ``target_peak=0.25``.

This module reproduces those steps in PyTorch: :func:`load_audio`,
:func:`resample`, :func:`frame_audio` and :func:`normalize_audio`.
:meth:`open_perch.PerchModel.preprocess` chains the last three.

Only torch is needed on the default path; soundfile (``[audio]`` extra) and
scipy (``[scipy]`` extra) are imported lazily, and librosa never.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

ResampleMethod = Literal["polyphase", "scipy", "torchaudio"]

# Peak normalisation target of perch-hoplite's ``TaxonomyModelTF``
# (perch_hoplite/zoo/taxonomy_model_tf.py): the dataclass default
# ``target_peak = 0.25``, also set by every preset loader (``load_version``,
# ``load_v2_version``, ``load_surfperch_version``).
PERCH_TARGET_PEAK = 0.25

# scipy.signal.resample_poly defaults: window=('kaiser', 5.0), and a
# half-length of 10 * max(up, down) taps.
_KAISER_BETA = 5.0
_HALF_LEN_FACTOR = 10


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------


def _check_rate(name: str, rate: int) -> int:
    if int(rate) != rate or rate <= 0:
        raise ValueError(f"{name} must be a positive integer, got {rate!r}")
    return int(rate)


def _compute_dtype(device: torch.device) -> torch.dtype:
    # hoplite resamples in float64; MPS has no float64 support.
    return torch.float32 if device.type == "mps" else torch.float64


@lru_cache(maxsize=16)
# The plan is cached across calls, so it must never be built from inference
# tensors: a first call under ``torch.inference_mode()`` would otherwise break
# every later autograd call on CPU, where ``.to()`` returns the cached tensor.
@torch.inference_mode(False)
def _polyphase_plan(up: int, down: int) -> tuple[int, int, tuple[tuple[int, Tensor], ...]]:
    """Polyphase decomposition of scipy's ``resample_poly`` filter.

    ``resample_poly`` computes ``upfirdn(h, x, up, down)`` and keeps
    ``n_pre_remove .. n_pre_remove + n_out``.  Folding its ``n_pre_pad`` /
    ``n_pre_remove`` bookkeeping in (``n_pre_remove * down - n_pre_pad ==
    half_len``), output sample ``n`` is the centred sum

        y[n] = sum_i x[i] * h[n * down - i * up + half_len].

    Splitting ``n = up * k + j`` turns each output phase ``j`` into a
    stride-``down`` correlation of ``x`` with its own sub-filter, so the
    whole resampler is a ``conv1d`` with ``up`` output channels whose outputs
    are interleaved.  Phase ``j`` reads input around ``k * down + d_j`` with
    ``d_j = (j * down) // up``; to avoid a kernel ``~down`` taps wide for
    every phase (mostly zeros when ``up`` is large, e.g. 44.1 -> 32 kHz has
    up=320, down=441), consecutive phases are grouped into a few narrower
    convolutions, each applied to the input shifted by its own offset.

    Returns ``(pad_left, kernel_width_max, groups)``; ``groups`` holds
    ``(offset, weight)`` pairs with ``weight`` of shape ``(n_phases, 1, K)``
    (CPU, float64), in phase order.
    """
    max_rate = max(up, down)
    half_len = _HALF_LEN_FACTOR * max_rate
    num_taps = 2 * half_len + 1

    # scipy.signal.firwin(num_taps, 1 / max_rate, window=('kaiser', 5.0)):
    # windowed sinc normalised to unit DC gain; resample_poly then scales by up.
    m = torch.arange(num_taps, dtype=torch.float64) - half_len
    h = torch.sinc(m / max_rate) / max_rate
    h = h * torch.kaiser_window(num_taps, periodic=False, beta=_KAISER_BETA, dtype=torch.float64)
    h = h / h.sum() * up

    phase = torch.arange(up)
    phi = (phase * down) % up          # position of the output within the up-grid
    d = (phase * down) // up           # input offset of phase j
    # Sub-filter taps h[phi + half_len + m * up] exist for m in [m_lo, m_hi].
    m_lo = -torch.div(half_len + phi, up, rounding_mode="floor")
    m_hi = torch.div(half_len - phi, up, rounding_mode="floor")
    pad_left = half_len // up          # = max(m_hi - d), reached at j = 0
    col_lo = d + pad_left - m_hi       # first/last kernel column of phase j
    col_hi = d + pad_left - m_lo

    # Group size: let the spread of d within a group roughly equal the
    # per-phase tap count, so each group's kernel is at most ~half zeros.
    taps = int((m_hi - m_lo).max()) + 1
    group = max(1, min(up, math.ceil(taps * up / down)))

    groups = []
    kernel_width_max = 0
    for start in range(0, up, group):
        sl = slice(start, min(start + group, up))
        offset = int(col_lo[sl].min())
        width = int(col_hi[sl].max()) - offset + 1
        t = torch.arange(width) + offset                              # absolute column
        idx = phi[sl, None] + half_len + (d[sl, None] + pad_left - t[None, :]) * up
        valid = (idx >= 0) & (idx < num_taps)
        weight = torch.where(valid, h[idx.clamp(0, num_taps - 1)], torch.zeros(()))
        groups.append((offset, weight.unsqueeze(1).contiguous()))
        kernel_width_max = max(kernel_width_max, offset + width)
    return pad_left, kernel_width_max, tuple(groups)


def _resample_polyphase(x: Tensor, up: int, down: int) -> Tensor:
    """``scipy.signal.resample_poly(x, up, down, axis=-1)`` in torch.

    ``x``: ``(N, n)`` in the compute dtype.  ``up``/``down`` coprime.
    """
    n = x.shape[-1]
    n_out = -(-n * up // down)                 # ceil(n * up / down)
    n_per_phase = -(-n_out // up)
    pad_left, kernel_end, groups = _polyphase_plan(up, down)

    # Zero padding ("constant" padtype): enough on the right for every group
    # to produce n_per_phase outputs.
    pad_right = max(0, (n_per_phase - 1) * down + kernel_end - (n + pad_left))
    xp = F.pad(x.unsqueeze(1), (pad_left, pad_right))              # (N, 1, L)

    outs = []
    for offset, weight in groups:
        w = weight.to(device=x.device, dtype=x.dtype)
        y = F.conv1d(xp[..., offset:], w, stride=down)             # (N, phases, >=k)
        outs.append(y[..., :n_per_phase])
    y = torch.cat(outs, dim=1)                                      # (N, up, k)
    return y.transpose(1, 2).reshape(x.shape[0], -1)[:, :n_out]    # interleave phases


def resample(
    audio: Tensor,
    orig_sr: int,
    target_sr: int,
    method: ResampleMethod = "polyphase",
) -> Tensor:
    """Resample ``audio`` along its last axis from ``orig_sr`` to ``target_sr``.

    Args:
      audio: ``(..., samples)`` floating-point tensor.
      orig_sr, target_sr: integer sample rates.
      method:
        * ``"polyphase"`` (default): pure-torch port of
          ``scipy.signal.resample_poly`` (Kaiser window, beta 5, constant
          padding), which is what Perch's wrapper uses via
          ``librosa.resample(res_type='polyphase')``.  Matches scipy to
          float64 rounding (~1e-15 measured; the tests assert <= 1e-10),
          runs on ``audio``'s device and is differentiable.
        * ``"scipy"``: ``scipy.signal.resample_poly`` itself, on CPU numpy
          (needs the ``[scipy]`` extra).  The exact reference.  Detaches:
          no gradient flows back through it.
        * ``"torchaudio"``: ``torchaudio.functional.resample``.  A different
          filter: **not** Perch-equivalent, offered for speed/compatibility.

    Returns:
      ``(..., ceil(samples * target_sr / orig_sr))`` tensor with ``audio``'s
      dtype and device.  Computation happens in float64 (float32 on MPS),
      as in hoplite.  If the rates are equal the input is returned unchanged.
    """
    orig_sr = _check_rate("orig_sr", orig_sr)
    target_sr = _check_rate("target_sr", target_sr)
    if method not in ("polyphase", "scipy", "torchaudio"):
        raise ValueError(
            f"Unknown resample method {method!r}; expected 'polyphase', 'scipy' or 'torchaudio'"
        )
    if not audio.is_floating_point():
        raise TypeError(f"audio must be a floating-point tensor, got {audio.dtype}")
    if audio.ndim < 1:
        raise ValueError("audio must have at least one dimension (samples)")
    if orig_sr == target_sr:
        return audio

    g = math.gcd(orig_sr, target_sr)
    up, down = target_sr // g, orig_sr // g
    lead, n = audio.shape[:-1], audio.shape[-1]
    if n == 0:  # as scipy: empty in, empty out
        return audio.new_zeros((*lead, 0))
    if lead.numel() == 0:  # empty batch: as scipy, (*lead, ceil(n * up / down))
        return audio.new_zeros((*lead, -(-n * up // down)))
    work = audio.reshape(-1, n).to(_compute_dtype(audio.device))

    if method == "polyphase":
        out = _resample_polyphase(work, up, down)
    elif method == "scipy":
        try:
            from scipy.signal import resample_poly
        except ImportError as e:
            raise ImportError(
                "resample(method='scipy') needs scipy: pip install 'open-perch[scipy]'"
            ) from e
        y = resample_poly(work.detach().cpu().double().numpy(), up, down, axis=-1)
        # Cast before moving: MPS has no float64.
        out = torch.from_numpy(y).to(device=work.device, dtype=work.dtype)
    else:
        import torchaudio.functional as TAF

        out = TAF.resample(work, orig_sr, target_sr)

    return out.to(audio.dtype).reshape(*lead, out.shape[-1])


# ---------------------------------------------------------------------------
# Framing and normalisation
# ---------------------------------------------------------------------------


def frame_audio(audio: Tensor, window_samples: int, hop_samples: int) -> Tensor:
    """Cut ``(..., samples)`` into ``(..., n_windows, window_samples)``.

    Mirrors hoplite's ``EmbeddingModel.frame_audio``: a clip shorter than one
    window is centre-padded with zeros (``librosa.util.pad_center``: left pad
    ``(window - samples) // 2``, the rest on the right); otherwise windows
    start every ``hop_samples`` and a trailing partial window is dropped
    (``librosa.util.frame``).  The result may be a view of ``audio``.
    """
    if window_samples <= 0 or hop_samples <= 0:
        raise ValueError(
            f"window_samples and hop_samples must be positive, got {window_samples}, {hop_samples}"
        )
    n = audio.shape[-1]
    if n < window_samples:
        left = (window_samples - n) // 2
        audio = F.pad(audio, (left, window_samples - n - left))
    return audio.unfold(-1, window_samples, hop_samples)


def normalize_audio(frames: Tensor, target_peak: float | None = PERCH_TARGET_PEAK) -> Tensor:
    """Per-window mean removal and peak normalisation, as Perch's wrapper.

    Mirrors hoplite's ``EmbeddingModel.normalize_audio``: subtract each
    window's mean (over all of its samples, centre-padding zeros included),
    divide by its absolute peak and multiply by ``target_peak``.  Silent
    windows come back as zeros (hoplite leaves them uninitialised).
    ``target_peak=None`` returns ``frames`` unchanged.
    """
    if target_peak is None:
        return frames
    centred = frames - frames.mean(dim=-1, keepdim=True)
    peak = centred.abs().amax(dim=-1, keepdim=True)
    # Where peak == 0 every centred sample is 0, so dividing by 1 yields 0.
    return centred / torch.where(peak > 0, peak, torch.ones_like(peak)) * target_peak


# ---------------------------------------------------------------------------
# File loading
# ---------------------------------------------------------------------------


def load_audio(
    path: str | Path,
    sample_rate: int = 32_000,
    *,
    resample_method: ResampleMethod = "polyphase",
) -> Tensor:
    """Load an audio file as Perch's wrapper does.

    Mirrors hoplite's ``audio_io.load_audio_window_soundfile``: read with
    soundfile as float64, keep the **first** channel (not the channel mean),
    resample to ``sample_rate`` with :func:`resample` and cast to float32.
    Needs the ``[audio]`` extra (soundfile).

    Returns a 1-D float32 tensor of samples at ``sample_rate``.
    """
    try:
        import soundfile
    except ImportError as e:
        raise ImportError("load_audio needs soundfile: pip install 'open-perch[audio]'") from e
    data, sr = soundfile.read(str(path), dtype="float64", always_2d=True)
    audio = torch.from_numpy(data[:, 0].copy())
    return resample(audio, sr, sample_rate, method=resample_method).to(torch.float32)


__all__ = [
    "PERCH_TARGET_PEAK",
    "ResampleMethod",
    "frame_audio",
    "load_audio",
    "normalize_audio",
    "resample",
]
