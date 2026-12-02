# Changelog

## Unreleased

### Documentation

- README: separate CPU-only and CUDA (`cu132`) install instructions, a `uv add`
  setup with the PyTorch index in `pyproject.toml` (replacing the
  `uv pip install` note), and notes from a second blind test: where the
  weights are cached (`TORCH_HOME`), `torchaudio.load`'s `(channels, samples)`
  layout, the dropped trailing window, and that GPU use needs a CUDA build of
  torch.

## 0.1.1 — 2026-12-02

Usability fixes from a blind test of the 0.1.0 README.

### Fixed

- `preprocess` and `embed_audio` raise a `ValueError` for `(samples,
  channels)` audio, the layout `soundfile.read` returns (a last dimension of
  at most 8 that is smaller than the one before it). It used to be read as
  thousands of 2-sample clips and fail with an out-of-memory error. The
  message suggests `audio[:, 0]` or `open_perch.load_audio`.
- `PackageNotFoundError` and `version` no longer appear in the `open_perch`
  namespace.

### Changed

- `preprocess` and `embed_audio` accept NumPy arrays, converted with
  `torch.as_tensor` and keeping their dtype. Anything that is neither a
  tensor nor an ndarray, lists included, raises a `TypeError` instead of an
  `AttributeError`.
- `load_perch` infers `"v2"` from a bare state_dict (no `meta["version"]`)
  by its embedding width. A bare v1 / SurfPerch state_dict still needs the
  version, and the error now names both; a bare B1 file loaded into a v2
  model raises the version mismatch instead of a size-mismatch error.
- Registry names in `weights=` ignore case: `"default"` and `"v2"` work,
  in `load_perch`, the builders and `PerchWeights.resolve`. A string that
  matches one always means the registry; `Path("v2")` loads a file of that
  name.
- README: `trust_repo=True` and release pinning for torch.hub, a CPU-only
  install recipe (torchvision from the same index as torch), a soundfile
  example, and GPU use (`map_location` does not move the model).

## 0.1.0 — 2026-12-02

First PyPI release.

### Added

- PyTorch ports of the Perch v1, Perch v2 and SurfPerch encoders and their
  mel-spectrogram frontends (`PerchModel`), plus a SavedModel parity check
  (`scripts/compare_outputs.py`).
- torchvision-style model builders `perch_v1`, `perch_v2` and `surfperch`
  (`perch_v2(weights="DEFAULT")`) and
  `load_perch(version=None, *, weights=None, progress=True,
  map_location="cpu", strict=True)`.
- Pretrained weights: `weights="DEFAULT"` downloads the converted weights
  from the `weights-v1` GitHub release into torch.hub's cache and checks them
  against the SHA-256 prefix in the file name. `PerchWeights.V1` / `.V2` /
  `.SURFPERCH` (or their names) select weights explicitly, and a path loads a
  local `.pt` file from `open-perch convert`: `load_perch(weights="perch_v2.pt")`.
  `load_perch` takes the version from the weights (`meta["version"]` for a
  file) and raises if an explicit `version` disagrees; a bare state_dict
  needs `version`. `scripts/prepare_weights_release.py` builds the release
  assets.
- torch.hub entry points: the same builders, through `hubconf.py`:
  `torch.hub.load("CMGeldenhuys/open-perch", "perch_v2", weights="DEFAULT")`.
- `open-perch convert` (also `python -m open_perch convert`): the converter
  from the official TF SavedModels, formerly `scripts/convert_checkpoint.py`,
  now ships in the package as `open_perch.convert`, so it works from a pip
  install. `--source` is `kaggle` (default), `hf` (v2 only) or `local`;
  `--strict-load` became `--check-load` and loads strictly. TensorFlow,
  kagglehub and huggingface-hub are imported lazily and stay behind the
  `[conversion]` extra; they are not runtime dependencies.
- `open_perch.audio`: the preprocessing Perch's Python wrapper
  (perch-hoplite's `TaxonomyModelTF`) applies before the model:
  `load_audio` (first channel, polyphase resample), `resample` (a pure-torch
  port of `scipy.signal.resample_poly`, plus `"scipy"` and `"torchaudio"`
  backends), `frame_audio` (centre-pad short clips, drop the trailing partial
  window) and `normalize_audio` (per-window mean removal, peak 0.25).
- `PerchModel.preprocess` and `PerchModel.embed_audio` for Perch-equivalent
  windows and embeddings from audio at any sample rate. `forward()` is
  unchanged and still takes raw 32 kHz windows, like the SavedModel.
  `embed_audio` gathers, normalises and embeds `batch_size` windows at a time
  (default 64), so memory stays bounded with overlapping hops (10 min of
  audio, 1 s hop, `batch_size=4`, v1 on CUDA: 1092 MB → 90 MB peak extra
  memory).
- Typing and API docs: the package ships `py.typed`, the public API has
  docstrings, `ResampleMethod` is exported, and `embed_audio` takes
  `resample_method`, `hop_seconds` and `target_peak` as explicit keyword
  parameters instead of `**kwargs`.
- `scripts/compare_hoplite.py`: end-to-end parity against perch-hoplite's TF
  pipeline, starting from wav files.
- Extras: `[audio]` (soundfile), `[scipy]` (reference resampler),
  `[conversion]` (TensorFlow, kagglehub, huggingface-hub; converter only).
- CI: ruff + pytest on Python 3.10 and 3.13; releases are gated on it.

### Fixed

- The README, the getting-started notebook and `compare_outputs.py --audio`
  no longer suggest the channel mean, torchaudio resampling, right-padding and
  no normalisation. That recipe gives embeddings that differ from Perch's
  (cosine as low as 0.24 on stereo input; see `docs/reverse-engineering.md`).
- Perch v1 uses a periodic Hann window (`FrontendConfig.window_periodic`),
  which brings its frontend to float32-rounding parity with the SavedModel
  (max abs 3.7e-4 → 4.1e-6).
- `embed` and `embed_audio` restore every submodule's train/eval flag
  afterwards. They used to reset the whole model to one mode, so a BatchNorm
  frozen with `.eval()` during fine-tuning came back in training mode.
- The polyphase resampler's filter cache is built outside
  `torch.inference_mode()`. A first `resample()` call under inference mode
  used to cache inference tensors, and later autograd calls on CPU failed
  with "Inference tensors cannot be saved for backward".
- After one `forward(..., want_stages=True)` the backbone's stage hooks kept
  capturing on every later forward, so training loops and `embed_audio`
  accumulated seven feature maps (and their autograd graphs) per call. Stage
  maps are now captured only during a `want_stages=True` forward.
- `resample` and `embed_audio` accept an empty batch, and `embed_audio`
  casts float64 input to float32 when the model is on MPS (which has no
  float64).
- `open-perch convert` pins the Kaggle model versions named in `NOTICE`
  (v1 version 8, v2 version 2, SurfPerch version 1) instead of taking the
  latest, and reports the real cause of a failed import or conversion
  (`OPEN_PERCH_DEBUG=1` re-raises with the full traceback).
- `hubconf.py` restores `sys.path` after importing, and warns if a different
  copy of `open_perch` is already imported.
- The package version comes from `v*` tags only, so the `weights-v1` release
  tag is not read as version 1.
