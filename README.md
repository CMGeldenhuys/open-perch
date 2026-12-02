<p align="center">
  <img src="https://raw.githubusercontent.com/CMGeldenhuys/open-perch/master/docs/assets/open-perch-banner.svg" alt="open-perch" width="100%">
</p>

# open-perch

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/CMGeldenhuys/open-perch/blob/master/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

A faithful PyTorch port of the **encoder** of Google's Perch v1 / v2 and
SurfPerch bioacoustic models, built so you can fine-tune the encoder inside an
existing PyTorch training pipeline. With the converted weights, the port
matches the upstream TensorFlow SavedModels to float32-rounding precision
(cosine > 0.9999 on the embedding for every version), and it reproduces the
preprocessing that Perch's own Python wrapper applies to a recording. Classification heads are not
included. The architecture and weights are the work of the Perch / SurfPerch
authors; see [Attribution](#attribution).

> **Disclaimer.** open-perch is an independent, unofficial reimplementation.
> It is not affiliated with, endorsed by or supported by Google LLC or the
> authors of Perch and SurfPerch, and it is not an official Google product.
> The names "Perch" and "SurfPerch" are used only to identify the original
> models from which this port and its converted weights derive. The port is a
> best-effort reproduction, provided "as is", without warranties or conditions
> of any kind, express or implied, including any warranty that it reproduces
> the behaviour of the original models. You are responsible for validating it
> for your use; see [Use in research](#use-in-research) and sections 7 and 8
> of the
> [Apache License 2.0](https://github.com/CMGeldenhuys/open-perch/blob/master/LICENSE).

## Install

Install the PyTorch build for your hardware first, then open-perch. The
`[audio]` extra adds `soundfile` for `open_perch.load_audio`.

**CPU only** (laptops, CI; about 1 GB):

```sh
pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "open-perch[audio]"
```

**NVIDIA GPU (CUDA)** (about 5.5 GB):

```sh
pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu132
pip install "open-perch[audio]"
```

`cu132` matches the CUDA build PyPI ships for Linux. For an older NVIDIA
driver, pick the matching index (e.g. `cu130`, `cu126`) at
[pytorch.org](https://pytorch.org/get-started/locally/). On Linux, a plain
`pip install "open-perch[audio]"` also installs the CUDA build; on macOS it
installs the CPU build, which can use Apple-silicon GPUs through `"mps"`.

Install all three of torch, torchaudio and torchvision from the same index:
`timm` depends on torchvision, and a torchvision built for a different torch
fails with `operator torchvision::nms does not exist`. A CPU-only torch cannot
use a GPU: `.to("cuda")` raises `Torch not compiled with CUDA enabled`, so
reinstall from a CUDA index to switch.

**With [uv](https://docs.astral.sh/uv/).** In a uv project, declare the
PyTorch index in `pyproject.toml`, so that `uv add`, `uv lock` and `uv sync`
keep using it:

```toml
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"   # or .../whl/cu132 for CUDA
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cpu" }]
torchaudio = [{ index = "pytorch-cpu" }]
torchvision = [{ index = "pytorch-cpu" }]
```

```sh
uv add "open-perch[audio]" torch torchaudio torchvision
```

**Dependencies and extras.** The base package (`open-perch`) needs only
`torch`, `torchaudio`, `timm` and `numpy` (plus `torchvision`, which `timm`
depends on); that is all training and inference need. The extras are
optional:

| Extra          | Adds                                    | Needed for                                                                                   |
|----------------|-----------------------------------------|----------------------------------------------------------------------------------------------|
| `[audio]`      | `soundfile`                             | `open_perch.load_audio` (reading audio files)                                                |
| `[scipy]`      | `scipy`                                 | `resample_method="scipy"`, scipy's own `resample_poly` as a reference resampler              |
| `[conversion]` | TensorFlow, `kagglehub`, `huggingface-hub` | converting the official checkpoints yourself with `open-perch convert` (see [Getting the weights yourself](#getting-the-weights-yourself)) |

**TensorFlow is not a runtime dependency.** It is only used by the converter
and the parity scripts, and only installed with `[conversion]`.

For development, clone the repository and run `uv sync --extra test` (or
`pip install -e ".[test]"`).

## Quickstart

Embeddings of a recording, in the same way Perch computes them:

```python
from open_perch import load_audio, perch_v2

model = perch_v2(weights="DEFAULT")       # downloads the converted weights once
audio = load_audio("recording.wav")       # (samples,) float32 at 32 kHz, first channel
# 32_000 because load_audio already resampled to 32 kHz. If you load audio
# yourself, pass its native sample rate; embed_audio resamples it.
emb = model.embed_audio(audio, 32_000)    # (n_windows, 1536), one per full 5 s window;
                                          # a trailing partial window is dropped
```

`weights="DEFAULT"` downloads the converted checkpoint for that model from
this repository's `weights-v1` GitHub release into torch.hub's cache
(`~/.cache/torch/hub/checkpoints` by default; set `TORCH_HOME` or call
`torch.hub.set_dir` to keep it elsewhere) and checks it against the
SHA-256 prefix in its file name. `perch_v1` and `surfperch` work the same way
(see [Models](#models)), and `load_perch("v2", weights="DEFAULT")` is
equivalent to `perch_v2(weights="DEFAULT")`. Without `weights` the model is
randomly initialised.

To load a file you converted yourself (see
[Getting the weights yourself](#getting-the-weights-yourself)), pass its path
as `weights`:

```python
from open_perch import load_perch

model = load_perch(weights="perch_v2.pt")   # the version is read from the file
```

To use your own loader, pass a mono NumPy array or tensor and its sample rate.
`soundfile.read` returns `(samples, channels)`, so take one channel (Perch
uses the first):

```python
import soundfile

x, sr = soundfile.read("recording.wav", always_2d=True)   # (samples, channels)
emb = model.embed_audio(x[:, 0], sr)
```

`torchaudio.load` returns `(channels, samples)` instead: take `wav[0]`. Passed
whole, each channel is embedded as a separate clip.

**GPU.** This needs a CUDA build of torch (see [Install](#install)).
`map_location` only decides where the weights are loaded; it does not move the
model. Move the model yourself:

```python
model = perch_v2(weights="DEFAULT").to("cuda")
emb = model.embed_audio(audio, 32_000)    # input is moved to the model's device
```

`embed_audio` moves its input to the model's device; `model(audio)` and
`model.embed(audio)` expect it there already.

The builders and `load_perch` return the model in training mode, like any
freshly built `nn.Module`. `embed_audio` (and `embed`) switch to eval mode and disable
gradients for the call, then restore the previous mode; call `model.eval()`
before calling `model(audio)` directly for inference.

**torch.hub.** Without installing the package (torch.hub needs `torch`,
`torchaudio`, `timm`, with the `torchvision` it depends on, and `numpy`):

```python
import torch

model = torch.hub.load(
    "CMGeldenhuys/open-perch", "perch_v2", weights="DEFAULT", trust_repo=True
)
```

`trust_repo=True` skips torch.hub's `(y/N)` prompt for an untrusted
repository, which otherwise fails with `EOFError` in scripts and CI. torch.hub
loads the repository's `master` branch by default; to pin a release tag, use
e.g. `"CMGeldenhuys/open-perch:v0.1.1"`. If `open_perch` is already imported
in the same Python process (for example a pip-installed copy), torch.hub uses
that copy, not the one it downloaded, and warns.

The entry points are the builders `perch_v1`, `perch_v2` and `surfperch`;
their `weights` argument takes the same values as in the package.

A longer walkthrough is in
[`docs/getting-started.ipynb`](https://github.com/CMGeldenhuys/open-perch/blob/master/docs/getting-started.ipynb).

## Preprocessing real audio

`model(audio)` is the SavedModel: it takes mono `float32` at 32 kHz in 5 s
windows, shaped `(B, 160_000)`, and applies no normalisation. Perch's own
Python wrapper (perch-hoplite's `TaxonomyModelTF`, used for v1, v2 and
SurfPerch alike) does more to a recording first, and the published models were
evaluated through it:

1. **Load**: soundfile, keep the **first channel** (not the channel mean),
   resample to 32 kHz with `librosa.resample(res_type="polyphase")`, which is
   `scipy.signal.resample_poly`.
2. **Frame** into 5 s windows with a 5 s hop. A clip shorter than one window is
   **centre-padded**; a trailing partial window is **dropped**.
3. **Normalise** each window: subtract its mean, divide by its absolute peak,
   multiply by **0.25**.

`open_perch.load_audio` does step 1; `model.preprocess` resamples, frames and
normalises audio already in memory (steps 2 and 3); `model.embed_audio` does
`preprocess` and then embeds. Against perch-hoplite's TF pipeline the windows
agree to <1e-9 and the embeddings to cosine > 0.9999998 for all three models
(`scripts/compare_hoplite.py`). Skipping these steps (channel mean, a different
resampler, right-padding, no normalisation) costs real accuracy: one downstream
few-shot benchmark lost 0.037 mAP.

```python
audio = load_audio("recording.wav")                          # (samples,) at 32 kHz
frames = model.preprocess(audio, 32_000)                     # (n_windows, 160_000), normalised
frames = model.preprocess(audio, 32_000, hop_seconds=1.0)    # overlapping windows

# Audio already in memory, at any rate, batched (B, samples):
emb = model.embed_audio(batch_16k, 16_000)                   # (B, n_windows, D)
```

Both methods take `resample_method`, `hop_seconds` (default: 5 s, no overlap)
and `target_peak` (default 0.25; `None` disables normalisation) as keywords.
`embed_audio` also takes `batch_size` (default 64): windows are normalised and
embedded that many at a time, so memory stays bounded even with overlapping
hops. Input must be mono, `(samples,)` or `(B, samples)`, as a tensor or a
NumPy array (converted with its dtype kept; lists are rejected). A
`(channels, samples)` array would be treated as a batch of clips. A
`(samples, channels)` array, the layout `soundfile.read` returns, raises a
`ValueError`: take one channel with `audio[:, 0]`.

`resample_method` selects the resampler:

* `"polyphase"` (default): a pure-torch port of `scipy.signal.resample_poly`
  that matches it to float64 rounding (~1e-15 measured, ≤1e-10 asserted in the
  tests) and runs on the GPU;
* `"scipy"`: scipy itself (`[scipy]` extra);
* `"torchaudio"`: a different filter, *not* Perch-equivalent (embedding cosine
  against Perch as low as 0.96).

## Fine-tuning

The builders and `load_perch` return an ordinary `nn.Module`. Preprocess in
the data pipeline, then call the model on `(B, 160_000)` windows:

```python
import torch

from open_perch import perch_v2

model = perch_v2(weights="DEFAULT").train()
optim = torch.optim.AdamW(model.parameters(), lr=1e-4)

for audio, target in dataloader:        # audio: (B, 160_000) float32 at 32 kHz,
                                        # e.g. windows from model.preprocess
    out = model(audio)
    loss = my_loss(out["embedding"], target)
    optim.zero_grad(); loss.backward(); optim.step()
```

`model(audio)` returns a dict:

```python
out["embedding"]   # (B, 1536): GAP-pooled embedding (Perch's default)
out["spatial"]     # (B, 1536, 16, 4): encoder output before pooling
```

`model.embed(audio)` returns only the `(B, D)` embedding of raw windows, in
eval mode and without gradients. `embed` and `embed_audio` restore every
submodule's train/eval flag afterwards, so a BatchNorm you froze with `.eval()`
stays frozen.

### Intermediate stages

For example for an FPN head:

```python
out = model(audio, want_stages=True)
out["stages"]   # list of 7 spatial maps, one per EfficientNet stage
```

`want_spectrogram=True` also returns the frontend output as
`out["spectrogram"]`.

### Frontend only

For example to cache log-mels / PCEN offline:

```python
from open_perch import MelSpectrogramFrontend, perch_config

frontend = MelSpectrogramFrontend(perch_config("v2").frontend).eval()
mel = frontend(audio)   # (B, 1, 500, 128): NCHW, ready for the backbone
```

## Models

Each has a builder (`perch_v1`, `perch_v2`, `surfperch`) and also loads
through `load_perch(version, ...)`. All three take the same input,
`(B, 160_000)` at 32 kHz; they differ in backbone size and frontend parameters.

| Version     | Backbone | Embedding | Mel bins | Freq range (Hz) | Magnitude scaling | Pretrained weights       |
|-------------|----------|-----------|----------|-----------------|-------------------|--------------------------|
| `v1`        | B1       | 1280      | 160      | 60 – 10 000     | PCEN              | `PerchWeights.V1`        |
| `v2`        | B3       | 1536      | 128      | 60 – 16 000     | log               | `PerchWeights.V2`        |
| `surfperch` | B1       | 1280      | 128      | 50 – 16 000     | PCEN              | `PerchWeights.SURFPERCH` |

`weights=` accepts `"DEFAULT"` (the weights for the requested version), a
`PerchWeights` member or its name (`"V2"`), or the path of a `.pt` file
written by `open-perch convert`. Registry names ignore case (`"default"`,
`"v2"`); a string that matches one always means the registry, so pass
`Path("v2")` for a file of that name. Each member's `.meta` records the Kaggle
model it was converted from. `load_perch` takes the version from the weights,
so `load_perch(weights=PerchWeights.V2)` and `load_perch(weights="perch_v2.pt")`
need no version; if you pass one as well, it must match. The version of a
local file comes from the metadata `open-perch convert` stores in it
(`meta["version"]`). For a bare state_dict without that metadata, v2 is
inferred from the tensor shapes, but v1 and SurfPerch share an architecture,
so they need the version: `load_perch("v1", weights="state_dict.pt")` or
`load_perch("surfperch", weights="state_dict.pt")`.

Frontend STFT parameters are shared across all three versions (32 kHz, 5 s
windows, win=640, hop=320, n_fft=1024). The `FrontendConfig` carries a typed
`scaling` field that is either a `LogScalingConfig` or a `PCENScalingConfig`;
see `open_perch.config`.

| Component            | Source of truth in Perch                                          | Here                                                                                        |
|----------------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| Mel-spec frontend    | `chirp/models/frontend.py::MelSpectrogram` + `LogScalingConfig`   | `open_perch.frontend.MelSpectrogramFrontend`                                                |
| EfficientNet encoder | `chirp/models/efficientnet.py` (B1 for v1, B3 for v2)             | `timm.create_model("tf_efficientnet_b{1,3}", in_chans=1)` wrapped in `EfficientNetBackbone` |
| Classification head  | `chirp/models/heads.py`                                           | *not ported*                                                                                |
| Source separation    | `chirp/models/separation_model.py`                                | *not ported*                                                                                |

## Getting the weights yourself

`weights="DEFAULT"` downloads weights converted with the command below. To
convert them yourself from the official TF SavedModels, install the
`[conversion]` extra and run `open-perch convert` (or
`python -m open_perch convert`):

```sh
pip install "open-perch[conversion]"

# From Kaggle (the default source; kagglehub works anonymously for public models).
open-perch convert --version v2        --out perch_v2.pt
open-perch convert --version v1        --out perch_v1.pt
open-perch convert --version surfperch --out surfperch.pt

# v2 only: from the HuggingFace mirror.
open-perch convert --version v2 --source hf --out perch_v2.pt

# From an unpacked SavedModel on disk.
open-perch convert --version v1 --source local \
    --path /path/to/perch_v1_savedmodel --out perch_v1.pt
```

`--check-load` also loads the result into a `PerchModel` as a check. Then
load it with `load_perch(weights="perch_v2.pt")`, which reads the version from
the file, or with the builder, `perch_v2(weights="perch_v2.pt")`, which also
checks that the file holds v2 weights.

To check converted weights against the original TF model, run
`scripts/compare_outputs.py` from a clone of the repository (the scripts are
not part of the installed package):

```sh
python scripts/compare_outputs.py \
    --version v2 \
    --tf-path  /path/to/perch_v2_savedmodel \
    --pt-weights perch_v2.pt \
    [--durations 5,10,15] \
    [--audio sample.wav]
```

Running the v2 SavedModel on CPU needs Kaggle's `perch_v2_cpu` export as
`--tf-path`: the HF mirror and Kaggle's `perch_v2` are JAX-exported with
`platforms=["cuda"]`.

The converted encoders reach **cosine > 0.9999** against the original TF
SavedModel on the `embedding` (and on the frontend for v1/v2; SurfPerch's
frontend reaches mean cosine 0.99998 with a single trailing-frame outlier the
embedding absorbs). The full parity tables, the weight-mapping details, the
eleven bugs uncovered while matching the frontend and backbone, and the
JAX/TensorFlow infrastructure quirks are documented in
[`docs/reverse-engineering.md`](https://github.com/CMGeldenhuys/open-perch/blob/master/docs/reverse-engineering.md).

## Project layout

```
hubconf.py                # torch.hub entry points (re-exports open_perch.hub)
src/open_perch/
  config.py               # PerchConfig, FrontendConfig
  frontend.py             # MelSpectrogramFrontend (port of chirp MelSpectrogram)
  backbone.py             # EfficientNetBackbone (timm tf_efficientnet_b{1,3})
  model.py                # PerchModel = frontend + backbone (+ preprocess / embed_audio)
  audio.py                # Perch-faithful load / resample / frame / normalise
  checkpoints.py          # load_perch(version, weights=...)
  weights.py              # PerchWeights: published converted weights (download + hash check)
  hub.py                  # perch_v1 / perch_v2 / surfperch builders (also torch.hub's entry points)
  convert.py              # TF SavedModel -> PyTorch state_dict (`open-perch convert`)
  cli.py                  # the `open-perch` command
  __main__.py             # `python -m open_perch`
scripts/
  compare_outputs.py      # TF vs PT numerical similarity test (same input windows)
  compare_hoplite.py      # perch-hoplite vs open-perch end to end, from wav files
  prepare_weights_release.py  # builds the weights-vN release assets
docs/
  getting-started.ipynb   # usage walkthrough
  reverse-engineering.md  # parity results + porting log
tests/
  test_frontend.py        # mel-spec shape, silence floor, mel-bin parity
  test_backbone_shapes.py # B1 / B3 forward + backward, intermediate stages
  test_model_smoke.py     # end-to-end forward + train_step, preprocess / embed_audio
  test_audio.py           # preprocessing vs scipy, librosa and hoplite's code
  test_convert.py         # converter and CLI, without TensorFlow or real weights
  test_weights.py         # weights registry, download and torch.hub entry points
```

## Status and limitations

* Only the encoder and frontend are ported. The 14 795-class taxonomy
  classifier (and the source-separation model) are out of scope. The
  classifier head exists in the v2 SavedModel but is not converted.
* The frontend implements **log-scaled mel** (v2) and **PCEN-scaled mel**
  (v1 / SurfPerch). Every v1 / SurfPerch PCEN / freq-range / power constant is
  taken straight from the SavedModel's `graph_def`, not from chirp's source;
  see [`docs/reverse-engineering.md`](https://github.com/CMGeldenhuys/open-perch/blob/master/docs/reverse-engineering.md).
* v1, v2 and SurfPerch backbone weights are validated against the released
  Kaggle / HF checkpoints: all 437 (B1) or 494 (B3) backbone variables convert
  cleanly per version.

## Use in research

open-perch is provided "as is", without warranties or conditions of any kind,
and without any guarantee that it exactly reproduces the official Perch or
SurfPerch models. The port, the converted weights and the audio preprocessing
follow the official models as faithfully as we have been able to make them,
and the agreement reported in this repository was measured on particular
inputs with particular software versions. Embeddings, and the performance of
models built on them, can be sensitive to small differences in audio
preprocessing, numerical precision, hardware and software versions. Results
obtained with open-perch may therefore differ from those obtained with the
official models.

If you use open-perch in research or in any other work, you are solely
responsible for validating its outputs for your purpose and for the
conclusions you draw from them. Where the results matter, check them against
the official models. To the extent permitted by law, the authors and
contributors of open-perch accept no responsibility or liability for any
consequence of its use, including errors in published work and the correction
or retraction of a publication; see sections 7 and 8 of the
[Apache License 2.0](https://github.com/CMGeldenhuys/open-perch/blob/master/LICENSE).

When you publish results obtained with open-perch, please cite the original
Perch / SurfPerch papers (see [Attribution](#attribution)), state that you used
this unofficial port and give its version (`open_perch.__version__`). Please
report suspected discrepancies with the official models as
[issues](https://github.com/CMGeldenhuys/open-perch/issues).

## Attribution

This is a *reimplementation*. The model architecture and the original weights
are the work of the Perch / SurfPerch authors and are released by Google under
the Apache License 2.0. The converted weights published with open-perch are
derived from those weights and are distributed under the same licence.

* **Perch v1**: Ghani et al. 2023, [*Global birdsong embeddings enable
  superior transfer learning for bioacoustic classification*](https://doi.org/10.1038/s41598-023-49989-z),
  Scientific Reports 13, 22876.
* **Perch v2**: van Merriënboer et al. 2025,
  [*Perch 2.0: The Bittern Lesson for Bioacoustics*](https://arxiv.org/abs/2508.04665).
* **SurfPerch**: Williams et al. 2025,
  [*Using tropical reef, bird and unrelated sounds for superior transfer
  learning in marine bioacoustics*](https://doi.org/10.1098/rstb.2024.0280),
  Philosophical Transactions of the Royal Society B 380, 20240280
  (preprint: [arXiv:2404.16436](https://arxiv.org/abs/2404.16436)).
* Original code: <https://github.com/google-research/perch> (Apache-2.0).
* Inference tooling: <https://github.com/google-research/perch-hoplite>.
* HF mirror used by the converter: <https://huggingface.co/cgeorgiaw/Perch>.

The converted weights (release `weights-v1`) are derived from Google's
Apache-2.0 SavedModels on Kaggle. The exact sources, their copyright notices and
the changes made are listed in
[NOTICE](https://github.com/CMGeldenhuys/open-perch/blob/master/NOTICE).

## Licence

Apache-2.0, matching upstream Perch. See [LICENSE](https://github.com/CMGeldenhuys/open-perch/blob/master/LICENSE).

## Citation

If you use open-perch in your work, please cite the original paper for the
model you use; the papers are listed under [Attribution](#attribution).

If you would also like to acknowledge this project, please cite it as follows,
with the version you used:

> Geldenhuys, C. M. (2026). *open-perch: a faithful PyTorch reimplementation of
> the Perch and SurfPerch bioacoustic encoders* (Version 0.1.1) [Computer
> software]. https://github.com/CMGeldenhuys/open-perch

```bibtex
@software{geldenhuys2026openperch,
  author  = {Geldenhuys, Christiaan},
  title   = {open-perch: a faithful PyTorch reimplementation of the Perch and
             SurfPerch bioacoustic encoders},
  year    = {2026},
  version = {0.1.1},
  url     = {https://github.com/CMGeldenhuys/open-perch}
}
```
