# perch-torch

Faithful PyTorch reimplementation of the **encoder** of Google's Perch v1 / v2
bioacoustic models, intended for fine-tuning inside an existing PyTorch
training pipeline.

> **Attribution.** This is a *reimplementation*. The model architecture and
> all released weights are the work of the Perch authors and are distributed
> under the Apache 2.0 licence.
>
> * **Perch v1** — Hamer et al. 2023, [*Global birdsong embeddings enable
>   superior transfer learning for bioacoustic classification*](https://www.nature.com/articles/s41598-023-49989-z),
>   Scientific Reports.
> * **Perch v2** — van Merriënboer et al. 2025,
>   [*Perch 2.0: The Bittern Lesson for Bioacoustics*](https://arxiv.org/abs/2508.04665).
> * Original code: <https://github.com/google-research/perch> (Apache-2.0).
> * Inference tooling: <https://github.com/google-research/perch-hoplite>.
> * HF mirror used by the converter: <https://huggingface.co/cgeorgiaw/Perch>.
>
> This repository ports the mel-spectrogram frontend and the EfficientNet
> encoder. **Classification heads are not included** — the goal is to make the
> encoder trainable in PyTorch, not to reproduce inference end-to-end.

## What's in the box

| Component              | Source-of-truth in Perch                                          | Here                                                                                  |
|------------------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| Mel-spec frontend      | `chirp/models/frontend.py::MelSpectrogram` + `LogScalingConfig`   | `perch_torch.frontend.MelSpectrogramFrontend`                                         |
| EfficientNet encoder   | `chirp/models/efficientnet.py` (B1 for v1, B3 for v2)             | `timm.create_model("tf_efficientnet_b{1,3}", in_chans=1)` wrapped in `EfficientNetBackbone` |
| Classification head    | `chirp/models/heads.py`                                           | *not ported*                                                                          |
| Source separation      | `chirp/models/separation_model.py`                                | *not ported*                                                                          |

Frontend parameters (32 kHz, 5 s windows, 128 mel bins between 60 Hz and
16 kHz, win=640, hop=320, n_fft=1024, log scaling `0.1·log(max(x, 1e-5))`)
match Perch v2 identically — see `perch_torch.config.FrontendConfig`.

## Install

```sh
# Runtime only (torch + torchaudio + timm + numpy).
uv pip install -e .

# Add the test suite.
uv pip install -e ".[test]"

# Add the optional conversion + comparison stack.  Picks `tensorflow` (with
# CUDA) on Linux because the SavedModel is JAX-exported with `platforms=["cuda"]`
# baked in -- `tensorflow-cpu` cannot run it.
uv pip install -e ".[conversion]"
```

## Usage

```python
import torch
from perch_torch import load_perch

model = load_perch("v2", weights_path="perch_v2.pt").eval()
audio = torch.randn(4, 32_000 * 5)   # 4 clips of 5 s at 32 kHz
out = model(audio)
out["embedding"].shape   # (4, 1536) — GAP-pooled embedding (Perch's default)
out["spatial"].shape     # (4, 1536, 16, 4) — post-conv_head spatial features
```

Fine-tuning:

```python
model = load_perch("v2", weights_path="perch_v2.pt").train()
optim = torch.optim.AdamW(model.parameters(), lr=1e-4)

for audio, target in dataloader:        # audio: (B, 160_000) float32, 32 kHz
    out = model(audio)
    loss = my_loss(out["embedding"], target)
    optim.zero_grad(); loss.backward(); optim.step()
```

If you also want intermediate stage feature maps (e.g. for an FPN head):

```python
out = model(audio, want_stages=True)
out["stages"]   # 7 spatial maps, one per EfficientNet stage
```

Frontend-only (e.g. caching log-mels offline):

```python
from perch_torch import MelSpectrogramFrontend, perch_config
frontend = MelSpectrogramFrontend(perch_config("v2").frontend).eval()
mel = frontend(audio)   # (B, 1, 500, 128) — NCHW, ready for the backbone
```

## Converting the official checkpoints

Weights are *not* redistributed; convert them once from the upstream
SavedModel:

```sh
# Pull from HuggingFace mirror (no auth) and convert.
python scripts/convert_checkpoint.py --version v2 --source hf --out perch_v2.pt

# Or from Kaggle (requires Kaggle API creds).
python scripts/convert_checkpoint.py --version v2 --source kaggle --out perch_v2.pt

# Or from a local unpacked SavedModel.
python scripts/convert_checkpoint.py \
    --version v1 --source local \
    --path /path/to/perch_v1_savedmodel --out perch_v1.pt
```

The converter walks the SavedModel variables by name (they're fully semantic,
e.g. `params.embedding_model.backbone.MBConv_14.SqueezeAndExcitation_0.Reduce.kernel`)
and maps them into a `PerchModel` `state_dict`. All 494 backbone variables
(v2, B3) get consumed; conv kernels are permuted and SE Dense kernels are
reshaped into 1×1 Conv2d weights.

Then verify against the original TF model:

```sh
python scripts/compare_outputs.py \
    --version v2 \
    --tf-path  /path/to/perch_v2_savedmodel \
    --pt-weights perch_v2.pt \
    [--durations 5,10,15] \
    [--audio sample.wav]
```

Achieved numerical similarity against the Perch v2 SavedModel
(`cgeorgiaw/Perch`, 8 deterministic synthetic clips per duration: broadband
noise, 100 Hz / 1 kHz / 8 kHz pure tones, time-varying chirp, AM-modulated
2 kHz carrier, 1+3 kHz two-tone, silence). The model consumes fixed 5 s
windows; 10 s and 15 s source clips are fed as consecutive non-overlapping
5 s chunks. Worst case across `--durations 5,10,15`:

| Output              | mean abs | max abs | cosine (min / mean) |
|---------------------|---------:|--------:|--------------------:|
| `spectrogram`       |  5.5e-6  | 1.4e-4  | 1.000000 / 1.000000 |
| `spatial_embedding` |  1.3e-4  | 9.5e-3  | 0.999999 / 1.000000 |
| `embedding`         |  3.0e-5  | 3.6e-4  | 1.000000 / 1.000000 |

The default tolerances (`--mean-abs-tol 1e-3 --max-abs-tol 2e-2
--cosine-tol 0.9999`) PASS on all three tensors. The frontend reproduces
the SavedModel's `spectrogram` op to float32-rounding precision; the
spatial map's max-abs of ~0.010 is accumulated rounding through the
33-layer CNN. Cosine similarities round to 1.0 at six decimals on every
tensor except spatial — effectively identical to running the original
TF SavedModel, and stable across temporal position within longer clips.

## What `convert_checkpoint.py` actually does

The chirp release notes warn that JAX-exported variable names are
flattened and "uninformative", but for the v2 release this isn't actually
true — variables are named `params.embedding_model.backbone.<module>.<leaf>`,
so the converter does direct name-based mapping. Each Perch module maps to
the equivalent timm module:

```
Stem_0.Conv_0.kernel           -> conv_stem.weight
Stem_0.BatchNorm_0.{scale,bias,mean,var}  -> bn1.{weight,bias,running_mean,running_var}

MBConv_n.ExpandConv.kernel     -> blocks[s][b].conv_pw.weight       (InvertedResidual)
MBConv_n.ExpandBatchNorm.*     -> blocks[s][b].bn1.*
MBConv_n.DepthwiseConv.kernel  -> blocks[s][b].conv_dw.weight
MBConv_n.DepthwiseBatchNorm.*  -> blocks[s][b].bn2.*
MBConv_n.SqueezeAndExcitation_0.Reduce.{kernel,bias}  -> blocks[s][b].se.conv_reduce.{weight,bias}
MBConv_n.SqueezeAndExcitation_0.Expand.{kernel,bias}  -> blocks[s][b].se.conv_expand.{weight,bias}
MBConv_n.ProjectConv.kernel    -> blocks[s][b].conv_pwl.weight
MBConv_n.ProjectBatchNorm.*    -> blocks[s][b].bn3.*

(stage 0 -- DepthwiseSeparableConv -- has no expand layer, no bn3;
 ProjectConv goes into conv_pw, ProjectBatchNorm into bn2.)

Head_0.Conv_0.kernel           -> conv_head.weight
Head_0.BatchNorm_0.*           -> bn2.*
```

Tensor layout fixes applied during the copy:

* **Regular conv kernel** — TF `(H, W, Cin, Cout)` → PT `(Cout, Cin, H, W)` via `permute(3, 2, 0, 1)`.
* **Depthwise conv kernel** — Perch's Flax stores it as `(H, W, 1, Cin)`
  (because `feature_group_count = Cin`), *not* TF Keras's `(H, W, Cin, 1)`.
  Same permute: `(3, 2, 0, 1)` → PT `(Cin, 1, H, W)`.
* **SE Dense kernel** — TF `(Cin, Cout)` (Flax `nn.Dense`) → PT `(Cout, Cin, 1, 1)`
  (timm uses 1×1 `Conv2d`) via transpose + double `unsqueeze(-1)`.
* **BN scale/bias/mean/var** — straight copy. (Flax stores `scale, bias` in
  `params` and `mean, var` in `batch_stats`; PT uses `weight, bias` parameters
  and `running_mean, running_var` buffers — same semantics.)

The `MBConv_n → (stage, block_in_stage)` index is derived from the standard
EfficientNet stage repeats `[1, 2, 2, 3, 3, 4, 1]` multiplied by the depth
coefficient (1.1 for B1, 1.4 for B3) and rounded up — 23 blocks for v1,
26 for v2. Stage-0 blocks (no expand layer) use timm's
`DepthwiseSeparableConv`; all others use `InvertedResidual`.

## Bugs uncovered during conversion

In the order they were caught:

1. **Stem padding**. chirp's `Stem` uses `padding='VALID'`; timm's
   `tf_efficientnet` uses `Conv2dSame` (SAME). The output spatial dimensions
   happen to converge later, but the intermediate values are shifted by a
   pixel, propagating through every later layer. Fixed by replacing
   `encoder.conv_stem` with a plain `Conv2d(padding=0)` in `backbone.py`.
2. **BatchNorm epsilon**. Flax `nn.BatchNorm` defaults to `epsilon=1e-5`;
   timm's `tf_efficientnet` to `1e-3`. Fixed by passing `bn_eps=1e-5` to
   `timm.create_model`.
3. **Log-mel floor**. `chirp/models/frontend.py::LogScalingConfig` defaults
   to `floor=1e-2`, but the released v2 checkpoint was trained with
   `floor=1e-5` (the silence value of TF's exported `spectrogram` confirms
   `0.1·log(1e-5) ≈ -1.1513`). The training-time value is documented in
   `chirp/train_tests/pipeline_test.py:332` but not on the dataclass default.
4. **Depthwise kernel layout** in the converter — Flax convention rather than
   TF Keras's (see above).
5. **STFT framing — three things wrong at once**. Reading chirp's Python
   source (`jsp.signal.stft(..., boundary='zeros')`) and porting it
   naively lands you on the wrong framing. The compiled SavedModel
   doesn't bit-match what the source code says: `jax_export` traces the
   JAX into a `stablehlo.convolution(audio, identity_640x1x640)
   stride=320 pad=[[160,160]]` that frames the audio differently from
   any standard STFT formulation. Found by disassembling the
   `XlaCallModule` payload to StableHLO MLIR. Three differences from
   the obvious port, all needed together:
   - **Padding `[160, 160]`** each side (= `(kernel_size − stride) / 2`),
     not `kernel_size // 2 = 320`. This is by far the biggest single
     source of error — it offsets every frame by ~160 samples.
   - **Symmetric Hann** (divisor `N−1`), not periodic Hann (divisor `N`).
     PyTorch: `torch.hann_window(N, periodic=False)`.
   - **Conv-style framing** (`unfold` + per-frame `rfft`), not
     `torch.stft`. Even with matching padding and window, `torch.stft`
     rounds slightly differently from the unfold+rfft path the
     XLA-compiled graph uses.

   Any two of the three leave residual max-abs around 0.02–0.3; all
   three together hit 2.6e-4 (float32 rounding).
6. **Block activation function**. The open-source chirp code's default
   `OpSet.activation = nn.relu` for MBConv blocks, but switching the timm
   model from SiLU to ReLU made the embedding cosine drop from ~0.7 to ~0.08,
   so the production v2 checkpoint clearly uses SiLU/Swish in the blocks
   (matching stock EfficientNet). We leave timm's default in place and note
   the discrepancy.

## Infrastructure quirks

* The SavedModel is JAX-exported through `jax_export.export` with
  `platforms=["cuda"]` baked in. `tensorflow-cpu` errors out with
  *"The current platform CPU is not among the platforms required by the
  module: [CUDA]"* — install `tensorflow[and-cuda]` instead. The conversion
  extra in `pyproject.toml` already picks the right wheel per platform.
* On CUDA 13 drivers with the cuDNN 9.x bundled in TF 2.21, cuDNN's
  autotuner fails on a few depthwise / 1×1 conv shapes
  (*"Autotuner could not find any supported configs for HLO..."*) or hits
  cuDNN status 1008. Setting
  `TF_CUDNN_USE_AUTOTUNE=0` and `TF_GPU_ALLOCATOR=cuda_malloc_async` clears
  both. `compare_outputs.py` self-re-execs with these env vars set so the
  user doesn't have to remember.

## Project layout

```
src/perch_torch/
  config.py        # PerchConfig, FrontendConfig
  frontend.py      # MelSpectrogramFrontend (port of chirp MelSpectrogram)
  backbone.py      # EfficientNetBackbone (timm tf_efficientnet_b{1,3})
  model.py         # PerchModel = frontend + backbone
  checkpoints.py   # load_perch(...)
scripts/
  convert_checkpoint.py   # TF SavedModel -> PyTorch state_dict
  compare_outputs.py      # TF vs PT numerical similarity test
tests/
  test_frontend.py        # mel-spec shape, silence floor, mel-bin parity
  test_backbone_shapes.py # B1 / B3 forward + backward, intermediate stages
  test_model_smoke.py     # end-to-end forward + train_step
```

## Status / known limitations

* Only the encoder + frontend are ported. The 14 795-class taxonomy
  classifier (and the source-separation model) are out of scope. The
  classifier head exists in the v2 SavedModel but is not converted.
* The frontend implements **log-scaled mel** only. The PCEN variant from
  `chirp.frontend.PCENScalingConfig` is not implemented; Perch v2's
  released checkpoint uses log scaling.
* `tensorflow[and-cuda]` is an **optional** dependency, used only by the
  two scripts in `scripts/`. Training and inference at runtime need only
  `torch`, `torchaudio`, and `timm`.
* v1 path is wired (B1, 1280-dim) but has not been validated against an
  actual v1 checkpoint download yet.

## Licence

Apache-2.0, matching upstream Perch.
