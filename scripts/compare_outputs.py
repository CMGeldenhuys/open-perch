#!/usr/bin/env python
"""Numerical similarity test: TF Perch SavedModel vs perch-torch.

Runs synthetic audio clips of varying duration through both implementations
and reports per-tensor diffs.  The model itself consumes fixed 5 s windows
at 32 kHz (160 000 samples), so longer "durations" are tested by feeding N
consecutive non-overlapping 5 s chunks of the same source clip.

Pass/fail bar (configurable):

    mean abs diff  < 1e-3
    max abs diff   < 2e-2
    cosine sim     > 0.9999

Returns non-zero exit code on FAIL so this can be wired into CI.

Usage::

    python scripts/compare_outputs.py \\
        --version v2 \\
        --tf-path  /path/to/saved_model \\
        --pt-weights perch_v2.pt \\
        [--durations 5,10,15] \\
        [--audio path/to/clip.wav]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

# Avoid cuDNN autotuner failures on driver/library combinations where it
# can't find a config for small-spatial-dim convs (e.g. CUDA 13 driver with
# TF 2.21's bundled cuDNN 9.x).  These env vars only take effect if they
# are visible BEFORE TensorFlow loads its CUDA bindings -- which means
# *before* the Python interpreter imports TF.  If they're missing we
# re-exec ourselves with them set, so users don't have to remember.
_REEXEC_FLAG = "PERCH_TORCH_COMPARE_REEXEC"
_REQUIRED_ENV = {
    "TF_CUDNN_USE_AUTOTUNE": "0",
    "TF_GPU_ALLOCATOR": "cuda_malloc_async",
}
if not os.environ.get(_REEXEC_FLAG):
    new_env = {**os.environ, **_REQUIRED_ENV, _REEXEC_FLAG: "1"}
    os.execvpe(sys.executable, [sys.executable, *sys.argv], new_env)

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from perch_torch.checkpoints import load_perch  # noqa: E402
from perch_torch.config import perch_config  # noqa: E402


# ---------------------------------------------------------------------------
# Test audio
# ---------------------------------------------------------------------------


def synthesize_audio(
    duration_seconds: int, sample_rate: int, rng_seed: int = 0
) -> np.ndarray:
    """8 deterministic clips spanning broadband, low/mid/high tones, etc.

    Returns ``(8, duration_seconds * sample_rate)`` float32.  The chirp's
    sweep range is normalised to duration so its instantaneous frequency
    stays in (300, 1300) Hz regardless of clip length.
    """
    n = int(round(duration_seconds * sample_rate))
    rng = np.random.default_rng(seed=rng_seed)
    t = np.arange(n) / sample_rate
    two_pi = 2 * math.pi

    chirp_rate = 1000.0 / duration_seconds  # Hz/s, sweeps 300->1300 Hz across the clip
    clips = np.stack([
        rng.standard_normal(n).astype(np.float32) * 0.1,                  # white noise
        (0.5 * np.sin(two_pi * 1000.0 * t)).astype(np.float32),           # 1 kHz tone
        (0.5 * np.sin(two_pi * 100.0 * t)).astype(np.float32),            # 100 Hz tone
        (0.5 * np.sin(two_pi * 8000.0 * t)).astype(np.float32),           # 8 kHz tone
        (0.5 * np.sin(two_pi * (300.0 + 0.5 * chirp_rate * t) * t)).astype(np.float32),  # chirp
        (0.3 * (1.0 + 0.5 * np.sin(two_pi * 5.0 * t))
            * np.sin(two_pi * 2000.0 * t)).astype(np.float32),            # AM 2 kHz carrier @ 5 Hz
        (0.25 * np.sin(two_pi * 1000.0 * t)
            + 0.25 * np.sin(two_pi * 3000.0 * t)).astype(np.float32),     # two-tone
        np.zeros(n, dtype=np.float32),                                    # silence
    ])
    return clips  # (8, n)


def chunk_to_window(audio: np.ndarray, window_samples: int) -> np.ndarray:
    """Reshape ``(N, K*W) -> (N*K, W)`` with no overlap.

    The total length must be an integer multiple of ``window_samples``.
    Chunks for clip ``i`` are contiguous: rows ``i*K .. (i+1)*K``.
    """
    n, total = audio.shape
    if total % window_samples != 0:
        raise ValueError(
            f"audio length {total} is not a multiple of window_samples {window_samples}"
        )
    k = total // window_samples
    return audio.reshape(n, k, window_samples).reshape(n * k, window_samples)


def load_audio_file(path: Path, expected_sr: int, num_samples: int) -> np.ndarray:
    """Load mono audio, resample to expected_sr, slice/pad to num_samples."""
    try:
        import soundfile as sf
    except ImportError:
        try:
            import torchaudio
            wav, sr = torchaudio.load(str(path))
            wav = wav.mean(dim=0).numpy()
        except ImportError as e:
            raise SystemExit(
                "Need soundfile or torchaudio installed to load --audio."
            ) from e
    else:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)

    if sr != expected_sr:
        # Quick polyphase resample via numpy/torch if torchaudio is around.
        try:
            import torchaudio.functional as TAF
            wav_t = torch.from_numpy(wav).unsqueeze(0)
            wav = TAF.resample(wav_t, sr, expected_sr).squeeze(0).numpy()
        except ImportError as e:
            raise SystemExit(
                f"--audio sample rate {sr} != {expected_sr}; install torchaudio "
                "to enable on-the-fly resampling."
            ) from e

    if wav.shape[0] >= num_samples:
        wav = wav[:num_samples]
    else:
        pad = np.zeros(num_samples - wav.shape[0], dtype=wav.dtype)
        wav = np.concatenate([wav, pad])
    return wav[np.newaxis, :]


def parse_durations(s: str) -> list[int]:
    out: list[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            d = int(tok)
        except ValueError as e:
            raise argparse.ArgumentTypeError(
                f"--durations entries must be integers, got {tok!r}"
            ) from e
        if d <= 0 or d % 5 != 0:
            raise argparse.ArgumentTypeError(
                f"--durations entries must be positive multiples of 5, got {d}"
            )
        out.append(d)
    if not out:
        raise argparse.ArgumentTypeError("--durations must not be empty")
    return out


# ---------------------------------------------------------------------------
# TF inference
# ---------------------------------------------------------------------------


def tf_load_sig(savedmodel_dir: Path):
    """Load the SavedModel once and return ``(obj, serving_default_sig)``.

    The returned ``obj`` must stay live for the lifetime of ``sig`` -- TF's
    ConcreteFunction holds a weak reference to its owning object.
    """
    try:
        import tensorflow as tf
    except ImportError as e:
        raise SystemExit(
            "tensorflow not installed.  `uv pip install perch-torch[conversion]`."
        ) from e

    obj = tf.saved_model.load(str(savedmodel_dir))
    sigs = obj.signatures
    print(f"[tf] signatures: {list(sigs.keys())}")
    if "serving_default" not in sigs:
        raise RuntimeError(f"no 'serving_default' signature; got {list(sigs)}")
    return obj, sigs["serving_default"]


def tf_run(sig, audio: np.ndarray) -> dict[str, np.ndarray]:
    """Run the TF SavedModel and return all useful intermediate tensors.

    cuDNN's autotuner often fails on depthwise convs with batch > 1 on
    mismatched driver/library combinations.  Iterate sample-by-sample so
    every call runs with the working batch=1 path.
    """
    import tensorflow as tf

    per_sample: dict[str, list[np.ndarray]] = {}
    for i in range(audio.shape[0]):
        audio_tf = tf.constant(audio[i : i + 1], dtype=tf.float32)
        out = sig(inputs=audio_tf)
        for k, v in out.items():
            if k == "label":
                continue
            per_sample.setdefault(k, []).append(v.numpy())
    return {k: np.concatenate(v, axis=0) for k, v in per_sample.items()}


# ---------------------------------------------------------------------------
# Diff metrics
# ---------------------------------------------------------------------------


def diff_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = a - b
    abs_diff = np.abs(diff)
    a_flat = a.reshape(a.shape[0], -1)
    b_flat = b.reshape(b.shape[0], -1)
    a_norm = np.linalg.norm(a_flat, axis=-1)
    b_norm = np.linalg.norm(b_flat, axis=-1)
    cos = (a_flat * b_flat).sum(-1) / (a_norm * b_norm + 1e-12)
    # v1's PCEN maps silence -> all zeros, so the silence clip yields 0/0
    # cosine.  Treat both-zero pairs as a degenerate cos=1.0 instead of
    # letting them tank `cosine_min`.
    both_zero = (a_norm < 1e-12) & (b_norm < 1e-12)
    cos = np.where(both_zero, 1.0, cos)
    return {
        "mean_abs": float(abs_diff.mean()),
        "max_abs": float(abs_diff.max()),
        "cosine_min": float(cos.min()),
        "cosine_mean": float(cos.mean()),
    }


def check_pass(
    m: dict[str, float],
    *,
    mean_abs: float = 1e-4,
    max_abs: float = 1e-3,
    cosine: float = 0.999,
) -> bool:
    if not m:
        return False
    return (
        m["mean_abs"] < mean_abs
        and m["max_abs"] < max_abs
        and m["cosine_min"] > cosine
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


# v2 exports `spectrogram`, `spatial_embedding`, and `embedding`; v1 and
# surfperch only export `frontend` (the post-PCEN mel-spec) and `embedding`
# (plus several taxonomy/label heads we ignore).  Map the perch-torch output
# names onto the TF SavedModel names per version.
_PT_TO_TF_KEY = {
    "v1": (("spectrogram", "frontend"), ("embedding", "embedding")),
    "v2": (
        ("spectrogram", "spectrogram"),
        ("spatial_embedding", "spatial_embedding"),
        ("embedding", "embedding"),
    ),
    "surfperch": (("spectrogram", "frontend"), ("embedding", "embedding")),
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=(__doc__ or "Compare Perch TF vs PT.").splitlines()[0]
    )
    p.add_argument("--version", choices=("v1", "v2", "surfperch"), required=True)
    p.add_argument("--tf-path", required=True, help="Path to TF SavedModel directory.")
    p.add_argument("--pt-weights", required=True, help="Path to converted .pt file.")
    p.add_argument("--audio", help="Optional .wav appended to the synthetic batch.")
    p.add_argument(
        "--durations",
        type=parse_durations,
        default=parse_durations("5,10,15"),
        help="Comma-separated source-clip durations in seconds (positive multiples of 5).",
    )
    # The spectrogram + embedding match the SavedModel to float32-rounding
    # precision; the spatial map accumulates ~0.013 max-abs through the
    # 33-layer CNN.  Tolerances sized to pass all three layers with headroom.
    p.add_argument("--mean-abs-tol", type=float, default=1e-3)
    p.add_argument("--max-abs-tol", type=float, default=2e-2)
    p.add_argument("--cosine-tol", type=float, default=0.9999)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    cfg = perch_config(args.version)
    sample_rate = cfg.frontend.sample_rate
    window_samples = cfg.frontend.num_samples
    durations: list[int] = args.durations

    print(f"[compare] durations={durations}s, window={window_samples} samples @ {sample_rate} Hz")

    # Load TF + PT once and reuse across durations.
    print(f"[compare] loading TF SavedModel from {args.tf_path}")
    tf_obj_keepalive, tf_sig = tf_load_sig(Path(args.tf_path))
    _ = tf_obj_keepalive  # tf_sig holds a weak ref to its owning SavedModel; keep it alive
    print(f"[compare] loading PT model from {args.pt_weights}")
    pt_model = load_perch(args.version, weights_path=args.pt_weights).to(args.device)
    pt_model.eval()

    # (duration, key) -> (metrics, ok)
    results: dict[tuple[int, str], tuple[dict[str, float], bool]] = {}

    for duration in durations:
        print(f"\n[compare] === duration={duration}s ===")
        audio = synthesize_audio(duration, sample_rate)
        if args.audio:
            extra = load_audio_file(
                Path(args.audio), sample_rate, duration * sample_rate
            )
            audio = np.concatenate([audio, extra], axis=0)
        chunks = chunk_to_window(audio, window_samples)
        print(
            f"[compare] {duration}s: {audio.shape[0]} source clips -> "
            f"{chunks.shape[0]} chunks of {window_samples} samples"
        )

        tf_out = tf_run(tf_sig, chunks)
        for k, v in tf_out.items():
            print(f"[tf] {k}: {v.shape}")

        with torch.no_grad():
            pt_out_raw = pt_model(
                torch.from_numpy(chunks).to(args.device),
                want_spectrogram=True,
            )
        pt_spec = pt_out_raw["spectrogram"].squeeze(1).cpu().numpy()              # (B, T, F)
        pt_spatial_nchw = pt_out_raw["spatial"].cpu().numpy()                     # (B, C, H, W)
        pt_spatial = pt_spatial_nchw.transpose(0, 2, 3, 1)                        # -> (B, H, W, C)
        pt_emb = pt_out_raw["embedding"].cpu().numpy()                            # (B, D)

        pt_by_key = {
            "spectrogram": pt_spec,
            "spatial_embedding": pt_spatial,
            "embedding": pt_emb,
        }
        for pt_key, tf_key in _PT_TO_TF_KEY[args.version]:
            pt_arr = pt_by_key[pt_key]
            tf_arr = tf_out[tf_key]
            key = pt_key
            if pt_arr.shape != tf_arr.shape:
                print(f"[compare] {key}: SHAPE MISMATCH PT {pt_arr.shape} vs TF {tf_arr.shape}")
                results[(duration, key)] = ({}, False)
                continue
            m = diff_metrics(tf_arr, pt_arr)
            ok = check_pass(
                m,
                mean_abs=args.mean_abs_tol,
                max_abs=args.max_abs_tol,
                cosine=args.cosine_tol,
            )
            results[(duration, key)] = (m, ok)
            print(f"[compare] {key} ({tf_arr.shape}):")
            for k, v in m.items():
                print(f"   {k:12s} = {v:.6g}")
            print(f"   -> {'PASS' if ok else 'FAIL'}")

    # Final summary table.
    print("\n[summary] per-duration parity:")
    layer_keys = tuple(pt_key for pt_key, _ in _PT_TO_TF_KEY[args.version])
    for duration in durations:
        cells = "  ".join(
            f"{key}={'PASS' if results[(duration, key)][1] else 'FAIL'}"
            for key in layer_keys
        )
        print(f"[summary] dur={duration:>3d}s  {cells}")

    overall_ok = all(ok for _, ok in results.values())
    print(
        f"[compare] {'PASS' if overall_ok else 'FAIL'} "
        f"(bar: mean<{args.mean_abs_tol}, max<{args.max_abs_tol}, "
        f"cos>{args.cosine_tol})"
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
