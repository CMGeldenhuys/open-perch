# Changelog

## 0.1.0 — unreleased

First PyPI release.

### Added

- PyTorch ports of the Perch v1, Perch v2 and SurfPerch encoders and their
  mel-spectrogram frontends (`PerchModel`, `load_perch`), plus a converter
  from the official TF SavedModels (`open-perch convert`, behind the `[conversion]` extra) and a
  SavedModel parity check (`scripts/compare_outputs.py`).
- `open_perch.audio`: the preprocessing Perch's Python wrapper
  (perch-hoplite's `TaxonomyModelTF`) applies before the model:
  `load_audio` (first channel, polyphase resample), `resample` (a pure-torch
  port of `scipy.signal.resample_poly`, plus `"scipy"` and `"torchaudio"`
  backends), `frame_audio` (centre-pad short clips, drop the trailing partial
  window) and `normalize_audio` (per-window mean removal, peak 0.25).
- `PerchModel.preprocess` and `PerchModel.embed_audio` for Perch-equivalent
  windows and embeddings from audio at any sample rate. `forward()` is
  unchanged and still takes raw 32 kHz windows, like the SavedModel.
- `scripts/compare_hoplite.py`: end-to-end parity against perch-hoplite's TF
  pipeline, starting from wav files.
- Extras: `[audio]` (soundfile), `[scipy]` (reference resampler).
- CI: ruff + pytest on Python 3.10 and 3.13; releases are gated on it.

### Fixed

- The README, the getting-started notebook and `compare_outputs.py --audio`
  no longer suggest the channel mean, torchaudio resampling, right-padding and
  no normalisation. That recipe gives embeddings that differ from Perch's
  (cosine as low as 0.24 on stereo input; see `docs/reverse-engineering.md`).
- Perch v1 uses a periodic Hann window (`FrontendConfig.window_periodic`),
  which brings its frontend to float32-rounding parity with the SavedModel
  (max abs 3.7e-4 → 4.1e-6).
