#!/usr/bin/env python
"""End-to-end parity: perch-hoplite's TF pipeline vs open-perch, from a wav file.

``compare_outputs.py`` feeds *identical* 32 kHz windows to the SavedModel and
the port, so it never covers what Perch's Python wrapper does to a recording
first (load, first channel, polyphase resample, centre-pad / frame, per-window
peak normalisation).  This script does, in two stages, because the
perch-hoplite environment (TensorFlow) and the open-perch one (timm) are
usually separate:

1. ``--dump`` (run with the *perch-hoplite* interpreter): synthesise a few wavs
   into ``--wav-dir``, run ``audio_io.load_audio_window_soundfile`` +
   ``TaxonomyModelTF.batch_embed`` (which frames and normalises) for each
   model version, and save hoplite's framed + normalised windows and its
   embeddings to ``--npz``::

       /path/to/hoplite-venv/bin/python scripts/compare_hoplite.py --dump \\
           --npz hoplite.npz --wav-dir wavs/ \\
           --tf-path v1=/path/to/perch_8 --tf-path v2=/path/to/perch_v2 \\
           --tf-path surfperch=/path/to/surfperch

2. compare (run with the *open-perch* interpreter): ``open_perch.load_audio`` +
   ``model.preprocess`` / ``model.embed_audio`` on the same wavs, for every
   ``resample_method``, plus the old README recipe ("legacy": channel mean,
   torchaudio resample, right-pad, no normalisation) for reference::

       python scripts/compare_hoplite.py --npz hoplite.npz --wav-dir wavs/ \\
           --pt-weights v1=open_perch_v1.pt --pt-weights v2=open_perch_v2.pt \\
           --pt-weights surfperch=open_surfperch.pt

Exit status is non-zero if a Perch-equivalent method (``polyphase``,
``scipy``) misses the bar (waveform max-abs < ``--wave-tol``, embedding
cosine > ``--cosine-tol``).  ``torchaudio`` and ``legacy`` are reported only.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_RATE = 32_000
WINDOW_S = 5.0
HOP_S = 5.0
TARGET_PEAK = 0.25
VERSIONS = ("v1", "v2", "surfperch")


# ---------------------------------------------------------------------------
# Test clips (both stages)
# ---------------------------------------------------------------------------


def _birdish(sr: int, seconds: float, seed: int) -> np.ndarray:
    """Deterministic bird-ish test signal: chirps, a tone, noise, low level."""
    n = int(round(seconds * sr))
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    x = 0.004 * rng.standard_normal(n)
    # Repeating 0.3 s down-chirps 6 -> 3 kHz (capped below Nyquist).
    phase_t = t % 0.8
    f0, f1 = min(6_000.0, 0.45 * sr), 3_000.0
    inst = f0 + (f1 - f0) * phase_t / 0.3
    chirp = np.sin(2 * np.pi * np.cumsum(inst) / sr) * (phase_t < 0.3)
    x += 0.03 * chirp
    x += 0.01 * np.sin(2 * np.pi * 1_200.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    return x


# name -> (sample rate, seconds, channels, silent)
CLIPS: dict[str, tuple[int, float, int, bool]] = {
    "mono16k_3s": (16_000, 3.0, 1, False),       # shorter than a window: centre pad
    "mono16k_12.3s": (16_000, 12.3, 1, False),   # trailing partial window dropped
    "mono16k_30s": (16_000, 30.0, 1, False),
    "stereo48k_7.3s": (48_000, 7.3, 2, False),   # first channel, not the mean
    "mono44k1_10s": (44_100, 10.0, 1, False),    # up=320 / down=441
    "silence16k_6s": (16_000, 6.0, 1, True),
}


def write_clips(wav_dir: Path) -> dict[str, Path]:
    import soundfile

    wav_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for i, (name, (sr, seconds, channels, silent)) in enumerate(CLIPS.items()):
        n = int(round(seconds * sr))
        if silent:
            data = np.zeros((n, channels))
        else:
            left = _birdish(sr, seconds, seed=i)
            if channels == 1:
                data = left[:, None]
            else:
                # Second channel: different, louder content, so the channel
                # mean and the first channel give clearly different windows.
                right = 0.2 * np.random.default_rng(100 + i).standard_normal(n)
                data = np.stack([left, right], axis=1)
        path = wav_dir / f"{name}.wav"
        soundfile.write(path, data, sr, subtype="PCM_16")
        paths[name] = path
    return paths


# ---------------------------------------------------------------------------
# Stage 1: hoplite dump
# ---------------------------------------------------------------------------


def dump(npz: Path, wav_dir: Path, tf_paths: dict[str, str]) -> int:
    from ml_collections import config_dict
    from perch_hoplite import audio_io
    from perch_hoplite.zoo import taxonomy_model_tf

    paths = write_clips(wav_dir)
    arrays: dict[str, np.ndarray] = {}
    for version, tf_path in tf_paths.items():
        print(f"[dump] loading {version} from {tf_path}")
        model = taxonomy_model_tf.TaxonomyModelTF.from_config(
            config_dict.ConfigDict(
                {
                    "model_path": tf_path,
                    "sample_rate": SAMPLE_RATE,
                    "window_size_s": WINDOW_S,
                    "hop_size_s": HOP_S,
                    "target_peak": TARGET_PEAK,
                }
            )
        )
        for name, path in paths.items():
            # The loader hoplite's embedding pipeline uses (audio_io.load_audio
            # does not reduce stereo to one channel).
            audio = audio_io.load_audio_window_soundfile(str(path), 0.0, SAMPLE_RATE, -1.0)
            frames = model.normalize_audio(
                model.frame_audio(audio[np.newaxis], WINDOW_S, HOP_S), TARGET_PEAK
            )[0]
            out = model.embed(audio)
            emb = out.embeddings[:, 0, :]          # (n_windows, D)
            print(f"[dump] {version} {name}: audio {audio.shape} frames {frames.shape} emb {emb.shape}")
            arrays[f"{version}/{name}/audio"] = audio
            arrays[f"{version}/{name}/frames"] = frames
            arrays[f"{version}/{name}/embedding"] = emb
    np.savez_compressed(npz, **arrays)
    print(f"[dump] wrote {npz}")
    return 0


# ---------------------------------------------------------------------------
# Stage 2: compare
# ---------------------------------------------------------------------------


def _legacy_frames(path: Path, window: int):
    """The pre-0.1 README recipe: channel mean, torchaudio resample, consecutive
    windows with the tail right-padded into an extra window, no normalisation."""
    import soundfile
    import torch
    import torchaudio.functional as TAF

    data, sr = soundfile.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1))
    if sr != SAMPLE_RATE:
        wav = TAF.resample(wav, sr, SAMPLE_RATE)
    n_windows = max(1, math.ceil(wav.shape[0] / window))
    wav = torch.nn.functional.pad(wav, (0, n_windows * window - wav.shape[0]))
    return wav.view(n_windows, window)


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return (a * b).sum(-1) / (na * nb + 1e-12)


def compare(npz: Path, wav_dir: Path, pt_weights: dict[str, str], wave_tol: float, cos_tol: float, device: str) -> int:
    import torch

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from open_perch import load_audio, load_perch

    ref = np.load(npz)
    methods = ("polyphase", "scipy", "torchaudio", "legacy")
    rows = []
    ok = True
    for version, weights in pt_weights.items():
        model = load_perch(version, weights_path=weights).to(device).eval()  # type: ignore[arg-type]
        window = model.cfg.frontend.num_samples
        for name in CLIPS:
            key = f"{version}/{name}"
            if f"{key}/frames" not in ref:
                print(f"[compare] {key}: missing from {npz}, skipped")
                continue
            ref_frames, ref_emb = ref[f"{key}/frames"], ref[f"{key}/embedding"]
            path = wav_dir / f"{name}.wav"
            for method in methods:
                with torch.no_grad():
                    if method == "legacy":
                        frames = _legacy_frames(path, window).to(device)
                        emb = model.embed(frames)
                    else:
                        audio = load_audio(path, SAMPLE_RATE, resample_method=method).to(device)
                        frames = model.preprocess(audio, SAMPLE_RATE, hop_seconds=HOP_S)
                        emb = model.embed_audio(audio, SAMPLE_RATE, hop_seconds=HOP_S)
                frames, emb = frames.cpu().numpy(), emb.cpu().numpy()
                n = min(len(frames), len(ref_frames))
                same_shape = frames.shape == ref_frames.shape
                # hoplite's normalize_audio calls np.divide(where=peak > 0)
                # without out=, so a silent window is *uninitialised memory*
                # there (and its TF embedding garbage).  open-perch returns
                # zeros.  Such windows have no defined reference: skip them.
                defined = np.abs(frames[:n]).max(-1) > 0
                if not defined.any():
                    rows.append((version, name, method, len(frames), len(ref_frames),
                                 float("nan"), float("nan"), float("nan"), "UNDEF"))
                    continue
                wave_max = float(np.abs(frames[:n][defined] - ref_frames[:n][defined]).max())
                emb_max = float(np.abs(emb[:n][defined] - ref_emb[:n][defined]).max())
                cos_min = float(_cosine(emb[:n][defined], ref_emb[:n][defined]).min())
                passed = same_shape and wave_max < wave_tol and cos_min > cos_tol
                if method in ("polyphase", "scipy") and not passed:
                    ok = False
                rows.append((version, name, method, len(frames), len(ref_frames),
                             wave_max, emb_max, 1.0 - cos_min, "PASS" if passed else "FAIL"))

    print(
        f"\n{'version':10s} {'clip':16s} {'method':11s} {'windows':>8s} "
        f"{'wave max-abs':>13s} {'emb max-abs':>12s} {'1-cos (max)':>12s}  bar"
    )
    for version, name, method, nw, nr, wave_max, emb_max, one_minus_cos, status in rows:
        print(
            f"{version:10s} {name:16s} {method:11s} {f'{nw}/{nr}':>8s} "
            f"{wave_max:13.2e} {emb_max:12.2e} {one_minus_cos:12.2e}  {status}"
        )
    print("\n(windows: open-perch/hoplite; UNDEF: silent, hoplite output uninitialised)")
    if not any(r[2] in ("polyphase", "scipy") and r[-1] != "UNDEF" for r in rows):
        print("[compare] FAIL: nothing compared (no --pt-weights, or no matching keys in the npz)")
        return 1
    print(
        f"\n[compare] {'PASS' if ok else 'FAIL'} for Perch-equivalent methods "
        f"(bar: wave max-abs < {wave_tol}, embedding cosine > {cos_tol})"
    )
    return 0 if ok else 1


def _version_map(items: list[str], flag: str) -> dict[str, str]:
    out = {}
    for item in items:
        version, sep, path = item.partition("=")
        if not sep or version not in VERSIONS:
            raise SystemExit(f"{flag} expects VERSION=PATH with VERSION in {VERSIONS}, got {item!r}")
        out[version] = path
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--dump", action="store_true", help="Stage 1 (perch-hoplite interpreter).")
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--wav-dir", type=Path, required=True)
    p.add_argument("--tf-path", action="append", default=[], help="VERSION=SavedModel dir (--dump).")
    p.add_argument("--pt-weights", action="append", default=[], help="VERSION=converted .pt (compare).")
    p.add_argument("--wave-tol", type=float, default=1e-5)
    p.add_argument("--cosine-tol", type=float, default=0.9999)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    if args.dump:
        return dump(args.npz, args.wav_dir, _version_map(args.tf_path, "--tf-path"))
    return compare(
        args.npz,
        args.wav_dir,
        _version_map(args.pt_weights, "--pt-weights"),
        args.wave_tol,
        args.cosine_tol,
        args.device,
    )


if __name__ == "__main__":
    raise SystemExit(main())
