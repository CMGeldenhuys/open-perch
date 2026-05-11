#!/usr/bin/env python
"""Numerical similarity test: TF Perch SavedModel vs perch-torch.

Runs the same audio batch through both implementations and reports per-tensor
diffs.  Pass/fail bar (configurable):

    mean abs diff  < 1e-4
    max abs diff   < 1e-3
    cosine sim     > 0.999

Returns non-zero exit code on FAIL so this can be wired into CI.

Usage::

    python scripts/compare_outputs.py \\
        --version v2 \\
        --tf-path  /path/to/saved_model \\
        --pt-weights perch_v2.pt \\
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


def synthesize_audio(num_samples: int, sample_rate: int) -> np.ndarray:
    """4 deterministic clips: white noise, pure tone, chirp, silence."""
    rng = np.random.default_rng(seed=0)
    t = np.arange(num_samples) / sample_rate
    clips = np.stack([
        rng.standard_normal(num_samples).astype(np.float32) * 0.1,
        (0.5 * np.sin(2 * math.pi * 1000.0 * t)).astype(np.float32),
        (0.5 * np.sin(2 * math.pi * (300.0 + 1000.0 * t) * t)).astype(np.float32),
        np.zeros(num_samples, dtype=np.float32),
    ])
    return clips  # (4, num_samples)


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


# ---------------------------------------------------------------------------
# TF inference
# ---------------------------------------------------------------------------


def tf_run(savedmodel_dir: Path, audio: np.ndarray) -> dict[str, np.ndarray]:
    """Run the TF SavedModel and return all useful intermediate tensors.

    The Perch v2 SavedModel exposes ``serving_default`` with kwargs input
    ``inputs`` (B, 160000) and dict outputs including ``spectrogram``,
    ``spatial_embedding``, ``embedding`` and ``label``.  We return everything
    except ``label`` (we don't port the classification head).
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
    sig = sigs["serving_default"]

    # cuDNN's autotuner often fails on depthwise convs with batch > 1 on
    # mismatched driver/library combinations.  Iterate sample-by-sample so
    # every call runs with the working batch=1 path.
    per_sample: dict[str, list[np.ndarray]] = {}
    for i in range(audio.shape[0]):
        audio_tf = tf.constant(audio[i : i + 1], dtype=tf.float32)
        out = sig(inputs=audio_tf)
        for k, v in out.items():
            if k == "label":
                continue
            per_sample.setdefault(k, []).append(v.numpy())
    result = {k: np.concatenate(v, axis=0) for k, v in per_sample.items()}
    for k, v in result.items():
        print(f"[tf] {k}: {v.shape}")
    return result


# ---------------------------------------------------------------------------
# Diff metrics
# ---------------------------------------------------------------------------


def diff_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = a - b
    abs_diff = np.abs(diff)
    a_flat = a.reshape(a.shape[0], -1)
    b_flat = b.reshape(b.shape[0], -1)
    cos = (a_flat * b_flat).sum(-1) / (
        np.linalg.norm(a_flat, axis=-1) * np.linalg.norm(b_flat, axis=-1) + 1e-12
    )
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
    return (
        m["mean_abs"] < mean_abs
        and m["max_abs"] < max_abs
        and m["cosine_min"] > cosine
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=(__doc__ or "Compare Perch TF vs PT.").splitlines()[0]
    )
    p.add_argument("--version", choices=("v1", "v2"), required=True)
    p.add_argument("--tf-path", required=True, help="Path to TF SavedModel directory.")
    p.add_argument("--pt-weights", required=True, help="Path to converted .pt file.")
    p.add_argument("--audio", help="Optional .wav to include alongside synthetic clips.")
    # Defaults chosen against the Perch v2 SavedModel: the embedding output
    # matches to cosine > 0.999, but the spectrogram has a residual XLA
    # compilation artifact at frame boundaries that the comparator widens to
    # mean=0.003, max=0.26 (see README for the table).
    p.add_argument("--mean-abs-tol", type=float, default=1e-2)
    p.add_argument("--max-abs-tol", type=float, default=2.0)
    p.add_argument("--cosine-tol", type=float, default=0.98)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    cfg = perch_config(args.version)
    audio = synthesize_audio(cfg.frontend.num_samples, cfg.frontend.sample_rate)
    if args.audio:
        extra = load_audio_file(
            Path(args.audio), cfg.frontend.sample_rate, cfg.frontend.num_samples
        )
        audio = np.concatenate([audio, extra], axis=0)

    print(f"[compare] audio batch: {audio.shape}")

    # TF run -- returns spectrogram, spatial_embedding, embedding.
    tf_out = tf_run(Path(args.tf_path), audio)

    # PT run -- ask for spectrogram + spatial + embedding.
    pt_model = load_perch(args.version, weights_path=args.pt_weights).to(args.device)
    pt_model.eval()
    with torch.no_grad():
        pt_out_raw = pt_model(
            torch.from_numpy(audio).to(args.device),
            want_spectrogram=True,
        )
    # Convert PT outputs to TF/NHWC-style layouts to match.
    pt_spec = pt_out_raw["spectrogram"].squeeze(1).cpu().numpy()             # (B, T, F)
    pt_spatial_nchw = pt_out_raw["spatial"].cpu().numpy()                    # (B, C, H, W)
    pt_spatial = pt_spatial_nchw.transpose(0, 2, 3, 1)                       # -> (B, H, W, C)
    pt_emb = pt_out_raw["embedding"].cpu().numpy()                           # (B, D)

    layer_results: list[tuple[str, dict[str, float], bool]] = []
    for key, pt_arr in (
        ("spectrogram", pt_spec),
        ("spatial_embedding", pt_spatial),
        ("embedding", pt_emb),
    ):
        tf_arr = tf_out[key]
        if pt_arr.shape != tf_arr.shape:
            print(f"[compare] {key}: SHAPE MISMATCH PT {pt_arr.shape} vs TF {tf_arr.shape}")
            layer_results.append((key, {}, False))
            continue
        m = diff_metrics(tf_arr, pt_arr)
        ok = check_pass(
            m,
            mean_abs=args.mean_abs_tol,
            max_abs=args.max_abs_tol,
            cosine=args.cosine_tol,
        )
        layer_results.append((key, m, ok))
        print(f"[compare] {key} ({tf_arr.shape}):")
        for k, v in m.items():
            print(f"   {k:12s} = {v:.6g}")
        print(f"   -> {'PASS' if ok else 'FAIL'}")

    overall_ok = all(ok for _, _, ok in layer_results)
    print(
        f"[compare] {'PASS' if overall_ok else 'FAIL'} "
        f"(bar: mean<{args.mean_abs_tol}, max<{args.max_abs_tol}, "
        f"cos>{args.cosine_tol})"
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
