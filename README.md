# open-perch

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/CMGeldenhuys/open-perch/blob/master/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

A faithful PyTorch port of the **encoder** of Google's Perch v1 / v2 and
SurfPerch bioacoustic models — built so you can fine-tune the encoder inside an
existing PyTorch training pipeline. Weights convert from the upstream
TensorFlow checkpoints to within float32-rounding parity (cosine > 0.9999 on the
embedding for every version).

```python
import torch
from open_perch import load_perch

model = load_perch("v2", weights_path="perch_v2.pt").eval()
audio = torch.randn(4, 32_000 * 5)        # 4 clips of 5 s at 32 kHz
emb = model.embed(audio)                  # (4, 1536) embeddings
```

> **Attribution.** This is a *reimplementation*. The model architecture and
> all released weights are the work of the Perch / SurfPerch authors and are
> distributed under the Apache 2.0 licence.
>
> * **Perch v1** — Hamer et al. 2023, [*Global birdsong embeddings enable
>   superior transfer learning for bioacoustic classification*](https://www.nature.com/articles/s41598-023-49989-z),
>   Scientific Reports.
> * **Perch v2** — van Merriënboer et al. 2025,
>   [*Perch 2.0: The Bittern Lesson for Bioacoustics*](https://arxiv.org/abs/2508.04665).
> * **SurfPerch** — Williams et al. 2024,
>   [*Leveraging tropical reef, bird and unrelated sounds for superior
>   transfer learning in marine bioacoustics*](https://arxiv.org/abs/2404.16436).
> * Original code: <https://github.com/google-research/perch> (Apache-2.0).
> * Inference tooling: <https://github.com/google-research/perch-hoplite>.
> * HF mirror used by the converter: <https://huggingface.co/cgeorgiaw/Perch>.
>
> This repository ports the mel-spectrogram frontend and the EfficientNet
> encoder. **Classification heads are not included** — the goal is to make the
> encoder trainable in PyTorch, not to reproduce inference end-to-end.

## Install

```sh
# Runtime only (torch + torchaudio + timm + numpy).
pip install open-perch

# Editable install for development.
pip install -e .

# Loading audio files with `open_perch.load_audio` (adds soundfile).
pip install "open-perch[audio]"

# scipy's resample_poly as an exact reference resampler (optional; the default
# resampler is a pure-torch port of it).
pip install "open-perch[scipy]"

# Add the test suite.
pip install -e ".[test]"

# Add the optional conversion + comparison stack (needed once, to convert the
# official TF checkpoints into PyTorch weights).  Running the v2 SavedModel
# (scripts/compare_outputs.py) on CPU needs Kaggle's `perch_v2_cpu` export: the
# HF mirror and Kaggle `perch_v2` are JAX-exported with `platforms=["cuda"]`.
pip install "open-perch[conversion]"
```

`uv pip install ...` works in place of `pip install` if you use [uv](https://docs.astral.sh/uv/).

## Quickstart

A runnable, end-to-end walkthrough lives in
[`docs/getting-started.ipynb`](https://github.com/CMGeldenhuys/open-perch/blob/master/docs/getting-started.ipynb). The essentials:

**Embeddings of a recording** — Perch-equivalent, from any sample rate:

```python
from open_perch import load_audio, load_perch

model = load_perch("v2", weights_path="perch_v2.pt").eval()
audio = load_audio("recording.wav")        # (samples,) float32 @ 32 kHz, first channel
emb = model.embed_audio(audio, 32_000)     # (n_windows, 1536), one per 5 s window
```

See [Preprocessing real audio](#preprocessing-real-audio) for what this does
and why it matters.

**Raw model input.** `model(audio)` itself takes mono `float32` at 32 kHz,
shaped `(B, 160_000)` (5-second windows), exactly like the SavedModel, and
applies no normalisation.

```python
import torch
from open_perch import load_perch

model = load_perch("v2", weights_path="perch_v2.pt").eval()
audio = torch.randn(4, 32_000 * 5)   # 4 clips of 5 s at 32 kHz

out = model(audio)
out["embedding"].shape   # (4, 1536) — GAP-pooled embedding (Perch's default)
out["spatial"].shape     # (4, 1536, 16, 4) — pre-pool spatial features

# Convenience: embedding only, eval-mode + no_grad handled for you.
emb = model.embed(audio)             # (4, 1536)
```

### Preprocessing real audio

`forward()` is the SavedModel: it embeds whatever 5 s, 32 kHz windows you give
it. Perch's own Python wrapper (perch-hoplite's `TaxonomyModelTF`, used for v1,
v2 and SurfPerch alike) does more to a recording first, and the published
models were evaluated through it:

1. **Load**: soundfile, keep the **first channel** (not the channel mean),
   resample to 32 kHz with `librosa.resample(res_type="polyphase")`, which is
   `scipy.signal.resample_poly`.
2. **Frame** into 5 s windows with a 5 s hop. A clip shorter than one window is
   **centre-padded**; a trailing partial window is **dropped**.
3. **Normalise** each window: subtract its mean, divide by its absolute peak,
   multiply by **0.25**.

`model.preprocess` (steps 2–3, plus resampling) and `open_perch.load_audio`
(step 1) reproduce this. Against perch-hoplite's TF pipeline the windows agree to
<1e-9 and the embeddings to cosine > 0.9999998 for all three models
(`scripts/compare_hoplite.py`). Skipping these steps (channel mean, a different
resampler, right-padding, no normalisation) costs real accuracy: one downstream
few-shot benchmark lost 0.037 mAP.

```python
audio = load_audio("recording.wav")                    # (samples,) @ 32 kHz
frames = model.preprocess(audio, 32_000)               # (n_windows, 160_000), normalised
frames = model.preprocess(audio, 32_000, hop_seconds=1.0)   # overlapping windows

# Already-loaded audio at any rate, batched (B, samples):
emb = model.embed_audio(batch_16k, 16_000)             # (B, n_windows, D)

# Training on Perch-equivalent inputs: preprocess in the data pipeline, then
# call the model on the (N, 160_000) windows.
out = model(frames)
```

`resample_method` selects the resampler: `"polyphase"` (default, a pure-torch
port of `scipy.signal.resample_poly` that matches it to float64 rounding
(~1e-15 measured, ≤1e-10 asserted in the tests) and runs on the
GPU), `"scipy"` (scipy itself; `[scipy]` extra) or `"torchaudio"` (a different
filter; *not* Perch-equivalent: embedding cosine vs Perch as low as 0.96).
`target_peak=None` disables normalisation.

**Fine-tuning** the encoder inside your own loop:

```python
model = load_perch("v2", weights_path="perch_v2.pt").train()
optim = torch.optim.AdamW(model.parameters(), lr=1e-4)

for audio, target in dataloader:        # audio: (B, 160_000) float32, 32 kHz,
                                        # e.g. windows from model.preprocess
    out = model(audio)
    loss = my_loss(out["embedding"], target)
    optim.zero_grad(); loss.backward(); optim.step()
```

**Intermediate stage feature maps** (e.g. for an FPN head):

```python
out = model(audio, want_stages=True)
out["stages"]   # 7 spatial maps, one per EfficientNet stage
```

**Frontend-only** (e.g. caching log-mels / PCEN offline):

```python
from open_perch import MelSpectrogramFrontend, perch_config

frontend = MelSpectrogramFrontend(perch_config("v2").frontend).eval()
mel = frontend(audio)   # (B, 1, 500, 128) — NCHW, ready for the backbone
```

## Models

All three load through the same `load_perch(...)` API and take identical input
`(B, 160_000)` at 32 kHz; they differ in backbone size and frontend parameters.

| Version     | Backbone | Embedding | Mel bins | Freq range (Hz) | Magnitude scaling |
|-------------|----------|-----------|----------|-----------------|-------------------|
| `v1`        | B1       | 1280      | 160      | 60 – 10 000     | PCEN              |
| `v2`        | B3       | 1536      | 128      | 60 – 16 000     | log               |
| `surfperch` | B1       | 1280      | 128      | 50 – 16 000     | PCEN              |

```python
model = load_perch("v1",        weights_path="perch_v1.pt")
model = load_perch("v2",        weights_path="perch_v2.pt")
model = load_perch("surfperch", weights_path="surfperch.pt")
```

Frontend STFT parameters are shared across all three versions (32 kHz, 5 s
windows, win=640, hop=320, n_fft=1024). The `FrontendConfig` carries a typed
`scaling` field that is either a `LogScalingConfig` or a `PCENScalingConfig`;
see `open_perch.config`.

| Component            | Source-of-truth in Perch                                          | Here                                                                                  |
|----------------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| Mel-spec frontend    | `chirp/models/frontend.py::MelSpectrogram` + `LogScalingConfig`   | `open_perch.frontend.MelSpectrogramFrontend`                                          |
| EfficientNet encoder | `chirp/models/efficientnet.py` (B1 for v1, B3 for v2)             | `timm.create_model("tf_efficientnet_b{1,3}", in_chans=1)` wrapped in `EfficientNetBackbone` |
| Classification head  | `chirp/models/heads.py`                                           | *not ported*                                                                          |
| Source separation    | `chirp/models/separation_model.py`                                | *not ported*                                                                          |

## Converting the official checkpoints

Weights are *not* redistributed; convert them once from the upstream
SavedModel (requires the `[conversion]` extra):

```sh
# Pull from the HuggingFace mirror (no auth) and convert v2.
python scripts/convert_checkpoint.py --version v2 --source hf --out perch_v2.pt

# Or from Kaggle.  kagglehub works anonymously for public models on
# kaggle.com; pass --source kaggle.  Same path is REQUIRED for v1 and
# SurfPerch since no HF mirror exists.
python scripts/convert_checkpoint.py --version v2        --source kaggle --out perch_v2.pt
python scripts/convert_checkpoint.py --version v1        --source kaggle --out perch_v1.pt
python scripts/convert_checkpoint.py --version surfperch --source kaggle --out surfperch.pt

# Or from a local unpacked SavedModel.
python scripts/convert_checkpoint.py \
    --version v1 --source local \
    --path /path/to/perch_v1_savedmodel --out perch_v1.pt
```

Verify the converted weights against the original TF model:

```sh
python scripts/compare_outputs.py \
    --version v2 \
    --tf-path  /path/to/perch_v2_savedmodel \
    --pt-weights perch_v2.pt \
    [--durations 5,10,15] \
    [--audio sample.wav]
```

The converted encoders reach **cosine > 0.9999** against the original TF
SavedModel on the `embedding` (and on the frontend for v1/v2; SurfPerch's
frontend reaches mean cosine 0.99998 with a single trailing-frame outlier the
embedding absorbs). The full parity tables, the weight-mapping details, the
eleven bugs uncovered while matching the frontend and backbone, and the
JAX/TensorFlow infrastructure quirks are documented in
[`docs/reverse-engineering.md`](https://github.com/CMGeldenhuys/open-perch/blob/master/docs/reverse-engineering.md).

## Project layout

```
src/open_perch/
  config.py        # PerchConfig, FrontendConfig
  frontend.py      # MelSpectrogramFrontend (port of chirp MelSpectrogram)
  backbone.py      # EfficientNetBackbone (timm tf_efficientnet_b{1,3})
  model.py         # PerchModel = frontend + backbone (+ preprocess / embed_audio)
  audio.py         # Perch-faithful load / resample / frame / normalise
  checkpoints.py   # load_perch(...)
scripts/
  convert_checkpoint.py   # TF SavedModel -> PyTorch state_dict
  compare_outputs.py      # TF vs PT numerical similarity test (same input windows)
  compare_hoplite.py      # perch-hoplite vs open-perch end to end, from wav files
docs/
  getting-started.ipynb   # runnable usage walkthrough
  reverse-engineering.md  # parity results + porting log
tests/
  test_frontend.py        # mel-spec shape, silence floor, mel-bin parity
  test_backbone_shapes.py # B1 / B3 forward + backward, intermediate stages
  test_model_smoke.py     # end-to-end forward + train_step, preprocess / embed_audio
  test_audio.py           # preprocessing vs scipy, librosa and hoplite's code
```

## Status / known limitations

* Only the encoder + frontend are ported. The 14 795-class taxonomy
  classifier (and the source-separation model) are out of scope. The
  classifier head exists in the v2 SavedModel but is not converted.
* The frontend implements **log-scaled mel** (v2) and **PCEN-scaled mel**
  (v1 / SurfPerch). Every v1 / SurfPerch PCEN / freq-range / power constant is
  taken straight from the SavedModel's `graph_def`, not from chirp's source —
  see [`docs/reverse-engineering.md`](https://github.com/CMGeldenhuys/open-perch/blob/master/docs/reverse-engineering.md).
* TensorFlow is an **optional** dependency, used only by the scripts in
  `scripts/`. Training and inference at runtime need only `torch`,
  `torchaudio`, and `timm` (plus `soundfile` for `load_audio`).
* v1, v2, and SurfPerch backbone weights are validated against the released
  Kaggle / HF checkpoints — all 437 (B1) or 494 (B3) backbone variables
  convert cleanly per version.

## Licence

Apache-2.0, matching upstream Perch. See [LICENSE](https://github.com/CMGeldenhuys/open-perch/blob/master/LICENSE).
