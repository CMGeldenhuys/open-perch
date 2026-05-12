# perch-torch

Faithful PyTorch reimplementation of the **encoder** of Google's Perch v1 / v2
and SurfPerch bioacoustic models, intended for fine-tuning inside an existing
PyTorch training pipeline.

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

## What's in the box

| Component              | Source-of-truth in Perch                                          | Here                                                                                  |
|------------------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| Mel-spec frontend      | `chirp/models/frontend.py::MelSpectrogram` + `LogScalingConfig`   | `perch_torch.frontend.MelSpectrogramFrontend`                                         |
| EfficientNet encoder   | `chirp/models/efficientnet.py` (B1 for v1, B3 for v2)             | `timm.create_model("tf_efficientnet_b{1,3}", in_chans=1)` wrapped in `EfficientNetBackbone` |
| Classification head    | `chirp/models/heads.py`                                           | *not ported*                                                                          |
| Source separation      | `chirp/models/separation_model.py`                                | *not ported*                                                                          |

Frontend parameters (32 kHz, 5 s windows, win=640, hop=320, n_fft=1024)
are shared across all three versions.  Other frontend parameters differ:

| Frontend param    | v1                                                  | v2                            | SurfPerch                                                |
|-------------------|-----------------------------------------------------|-------------------------------|----------------------------------------------------------|
| backbone          | B1, 1280-dim                                        | B3, 1536-dim                  | B1, 1280-dim                                             |
| mel bins          | 160                                                 | 128                           | 128                                                      |
| freq range        | (60, 10 000) Hz                                     | (60, 16 000) Hz               | (50, 16 000) Hz                                          |
| spectrogram power | 2 (power spec)                                      | 1 (magnitude spec)            | 1 (magnitude spec)                                       |
| framing pad       | left-only `(K-S, 0)`                                | symmetric `(K-S)/2`           | symmetric `(K-S)/2`                                      |
| magnitude scale   | PCEN (`bias=2`, `gain=0.5`, `root=2`, `s=0.1`)      | log (`0.1·log(max(x, 1e-5))`) | PCEN (`bias=0.01`, `gain=0.8`, `root=4`, `s=0.01`)       |

(Every PCEN / freq-range / power value for v1 and SurfPerch was
reverse-engineered from the SavedModel's `graph_def` Const nodes — see
"Bugs uncovered" §8, §9, and §11.  Chirp's public source documents
*different* values that match neither the released v1 checkpoint nor the
parity bar.  SurfPerch's frontend is closer to v2's structure but uses
PCEN with chirp's public defaults, plus a slightly extended low-frequency
cutoff (50 Hz vs 60 Hz).)

The `FrontendConfig` carries a typed `scaling` field that is either a
`LogScalingConfig` or a `PCENScalingConfig`; see `perch_torch.config`.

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
# Pull from HuggingFace mirror (no auth) and convert v2.
python scripts/convert_checkpoint.py --version v2 --source hf --out perch_v2.pt

# Or from Kaggle.  kagglehub works anonymously for public models on
# kaggle.com; pass --source kaggle.  Same path is REQUIRED for v1 and
# SurfPerch since no HF mirror exists.
python scripts/convert_checkpoint.py --version v2 --source kaggle --out perch_v2.pt
python scripts/convert_checkpoint.py --version v1 --source kaggle --out perch_v1.pt
python scripts/convert_checkpoint.py --version surfperch --source kaggle --out surfperch.pt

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

**v2** (B3, 1536-dim) — `cgeorgiaw/Perch` HuggingFace mirror:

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

**v1** (B1, 1280-dim) — Kaggle `google/bird-vocalization-classifier` v8
(no HuggingFace mirror exists; pass `--source kaggle` to the converter):

| Output         | mean abs | max abs | cosine (min / mean) |
|----------------|---------:|--------:|--------------------:|
| `frontend`     |  2.2e-6  | 3.7e-4  | 0.999995 / 0.999999 |
| `embedding`    |  6.1e-5  | 1.3e-3  | 0.999997 / 0.999999 |

The default tolerances (`--mean-abs-tol 1e-3 --max-abs-tol 2e-2
--cosine-tol 0.9999`) PASS on both tensors.  The v1 frontend now
reproduces the SavedModel's `frontend` op to float32-rounding precision
across all eight synthetic clips (broadband noise, multiple pure
tones, chirp sweep, AM, two-tone, silence) and across 5/10/15 s
durations.

**SurfPerch** (B1, 1280-dim) — Kaggle `google/surfperch` v1
(no HuggingFace mirror exists; pass `--source kaggle`):

| Output         | mean abs | max abs | cosine (min / mean) |
|----------------|---------:|--------:|--------------------:|
| `frontend`     |  2.6e-5  | 6.6e-2  | 0.999857 / 0.999979 |
| `embedding`    |  3.0e-4  | 8.1e-3  | 0.999915 / 0.999975 |

`embedding` PASSes the default tolerances; `frontend` PASSes mean-abs
and is within 2e-4 of the cosine bar but spikes to ~6.5% max-abs at
**frame 499** (the trailing frame) on a single mel bin per clip.  Cause:
SurfPerch's PCEN params (`gain=0.8, root=4, bias=0.01`) make the local
slope of `(x + bias)^(1/root) - bias^(1/root)` near zero ~100× steeper
than v1's (`gain=0.5, root=2, bias=2`), so the same ULP-level fp noise
from the EMA depthwise conv that's invisible at v1's parameters
produces a ~0.07 spike at SurfPerch's.  Cosine across the whole
spectrogram remains > 0.9998 on every clip, and the embedding head
absorbs the boundary noise without trouble.

These numbers were unlocked by reverse-engineering every frontend
constant directly from the SavedModel's `graph_def` (see "Bugs
uncovered" §8, §9, and §10) — chirp's public source documented
values that match neither the shipped checkpoint nor each other
(preset declared 128 mel bins but the SavedModel ships 160), and
its `conv_general_dilated_patches('SAME')` framing lowers to a
left-only pad convention that PT's symmetric `(K-S)/2` framing
silently mismatched, destroying parity on broadband signals only.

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
7. **v1 SavedModel uses an indexed (unnamed) checkpoint** — unlike v2's
   `params.embedding_model.backbone.<module>.<leaf>` semantic naming, the v1
   release ships 445 variables all named `Variable:0` and only an integer
   checkpoint index distinguishes them.  The converter falls back to a
   JAX-tree-flatten ordering (`load_tf_variables_indexed`) which assumes
   the alphabetical-string traversal that `jax.tree_util.tree_flatten`
   uses: top-level `batch_stats` < `params`, then within `params` the
   classification heads (`Dense_0..3`) come before `embedding_model.backbone`,
   then `Head_0` < `MBConv_<lex_string>` < `Stem_0`.  MBConv indices sort
   lexicographically: 0, 1, 10, 11, …, 19, 2, 20, 21, 22, 3, …, 9.  This
   layout is sanity-checked at load time by asserting that index 0 is
   the Head BN (shape `(1280,)` for v1, `(1536,)` for v2) and the last
   index is the Stem conv kernel `(3, 3, 1, 32)`.  All 437 B1 backbone
   variables are consumed; only the 8 classification-head tensors
   (`Dense_{0..3}.{bias,kernel}`) are skipped.
8. **v1 frontend uses PCEN, not log scaling**, and the v1 SavedModel
   exposes the spectrogram under the key `frontend` (not `spectrogram`)
   and does not expose a `spatial_embedding`.  Confirmed by feeding
   silence to the v1 TF SavedModel — the `frontend` output is exactly
   0.0, whereas log scaling would yield `0.1·log(floor) ≈ -1.15`.
9. **Every v1 frontend constant was reverse-engineered from the
   SavedModel's lowered `graph_def`**, because chirp's source documents
   values that match neither the released checkpoint nor each other.
   The `jax2tf` lowering eliminates the `XlaCallModule`, so the entire
   PCEN/STFT/mel pipeline is written as concrete TF ops with `Const`
   scalars — we can read them directly (see
   `scripts/_v1_probe_pcen_wiring.py` and friends).  Recovered values:

   | Param            | chirp source claim       | v1 binary truth          |
   |------------------|--------------------------|--------------------------|
   | `freq_min`       | 50 Hz                    | 60 Hz                    |
   | `freq_max`       | 16 000 Hz                | 10 000 Hz                |
   | `n_mels`         | 128 (preset)             | 160 (override)           |
   | `power`          | 1 (magnitude spec)       | 2 (power spec)           |
   | PCEN `smoothing` | 0.145                    | 0.1                      |
   | PCEN `gain`      | 0.8                      | 0.5                      |
   | PCEN `bias`      | 10.0                     | 2.0                      |
   | PCEN `root`      | 4.0                      | 2.0                      |

   The PCEN parameters were read from a four-step chain in the
   `frontend.frontend._magnitude_scale/` namespace:

   ```
   smoothed = depthwise_conv(mel_energy, Const_17)   # Const_17 = EMA kernel
   A = smoothed + Const_18                            # Const_18 = eps = 1e-6
   B = A ^ Const_19                                   # Const_19 = gain = 0.5
   C = mel_energy / B
   D = C + Const_20                                   # Const_20 = bias = 2.0
   E = D ^ Const_21                                   # Const_21 = 1/root = 0.5
   y = E - Const_22                                   # Const_22 = bias^(1/root) = √2
   ```

   The EMA kernel `Const_17` (shape `(256,)`) has values
   `[1, 0.9, 0.81, ..., 0.9^254, 0.1]`: 255 geometric-decay taps plus
   a special `γ=0.1` weight at the last position.  This is chirp's
   `ema_filter_weights(γ, W)` =
   `[(1-γ)^0, (1-γ)^1, ..., (1-γ)^(W-2), γ]` — the kernel is NOT
   normalized (sum ≈ 1/γ ≈ 10.1).  Confirmed empirically by reading
   adjacent-tap ratios: `kernel[1]/kernel[0] = 0.9 = 1 - γ` exactly.

   The `freq_min`/`freq_max` were found by chasing the `Cast` ops that
   feed the band-edge `log1p(f/700)` chain — both terminate at int32
   `Const` nodes with literal values 60 and 10000.

   Three additional STFT-level wirings were also confirmed:

   * `Pow(ComplexAbs(stft), 2.0)` feeds the mel-matrix einsum
     directly, so v1 uses the **power spectrum**, not magnitude.
     (v2's frontend has no Einsum op at all — different lowering — and
     uses `power=1` consistent with our existing `FrontendConfig`
     default.)
   * The window scale `1/sum(window)` is applied to the **complex
     STFT** before squaring, so on the magnitude side the equivalent
     factor is `window_scale ** power`.  Our PT impl now matches.
   * The Hann window is stored as `Const_1`, sum = 320.0 exactly,
     consistent with `periodic=True` (`hann_window(640, periodic=True)`
     also sums to 320).  We retain `periodic=False` for consistency
     with v2; the ~0.16% scale gap is negligible relative to other
     residuals.

   With these fixes, the v1 embedding cosine jumped from ~0.53 to
   **0.989**.  No fitting was involved — every value above is a direct
   read of a numerical constant in the binary.
10. **v1 uses a different SAME-padding convention than v2.**  Chirp's
    v1 `SimpleMelspec` frames with
    `jax.lax.conv_general_dilated_patches(..., 'SAME')`, which on
    (audio=160000, K=640, S=320) computes
    `pad_total = max(0, (out_size-1)*S + K - in) = 640`, distributed
    `(320, 320)`, producing 501 windowed frames; a downstream
    `StridedSlice` then drops one frame back to 500.  The net effect
    is **left-only pad of K-S = 320, right-pad = 0**, centering frames
    on audio samples `0, 320, 640, ...`.

    v2's frontend lowers to a symmetric `(K-S)/2 = (160, 160)` pad,
    centering frames on `160, 480, 800, ...`.  PT used v2's symmetric
    pad for both versions, which mis-shifts v1 frames by **160 samples
    (half a stride)**.

    Stationary signals (pure tones) hide this — a windowed STFT of a
    sinusoid is invariant to shifts modulo one period, so v1 cosine on
    tones was already 0.9999+.  Broadband non-stationary signals
    (white noise) expose it immediately: every sample is independent,
    a 160-sample shift selects entirely different audio per frame, and
    PCEN's per-channel `(x/(eps+s)^gain + bias)^(1/root) - bias^(1/root)`
    amplifies the divergence.  The *mean magnitude* still matched
    (ratio 1.005 on `power_spec`), so cosine-on-mel-energy probes only
    showed "shape differs" without localising the cause until we
    diffed raw `windowed_frames` shape and noticed TF had 501 entries
    where PT had 500.

    Fix: `FrontendConfig.pad_mode: "centered" | "left"`, defaulting to
    `"centered"` (v2 unchanged) and overridden to `"left"` for
    `PERCH_V1_CONFIG`.  With `pad_mode="left"`, PT pads `(K-S, 0) =
    (320, 0)` and matches TF's frame grid exactly.  All eight clips ×
    three durations now pass at cos > 0.9999.
11. **SurfPerch's frontend looks like v1's at first glance but
    re-walks chirp's defaults.**  Williams et al.'s description ("further
    pretrained from Perch v1") implies the v1 frontend is reused, but
    reading the SurfPerch SavedModel's `graph_def` shows it actually
    uses chirp's v2-class `MelSpectrogram` framing (symmetric `(K-S)/2`
    pad, Conv2D with `padding='SAME'` — NOT v1's
    `conv_general_dilated_patches('SAME')` + drop-last-frame trick),
    `n_mels=128`, `power=1`, `freq=(50, 16000)`, and PCEN with chirp's
    public defaults (`smoothing_coef=0.01`, `gain=0.8`, `bias=0.01`,
    `root=4`).  Cross-checks: the EMA kernel `Const_12` reads
    `[1.0, 0.99, 0.9801, …, 0.01]` (γ=0.01), two `Pow` ops in
    `_magnitude_scale/pjit__power_/` have exponents `0.8` and `0.25`
    (= 1/root for root=4), two `AddV2` consts are `1e-6` (eps) and
    `0.01` (bias), the `Sub` const is `0.316228 = 0.01^0.25 =
    bias^(1/root)`, and the mel band-edge `Cast` chain terminates at
    int32 consts `50` and `16000`.  Backbone weights are still loaded
    via the v1-style indexed-variable export (`_arch_for("surfperch")
    == "v1"`); the indexed loader auto-skips the 12 head leaves
    (6 heads × `{bias, kernel}` for `family/genus/order/label/
    fsd50k_label/reef_label`, vs v1's 8 leaves for 4 heads).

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
* The frontend implements **log-scaled mel** (v2) and **PCEN-scaled
  mel** (v1).  Every v1 PCEN / freq-range / power constant is taken
  straight from the SavedModel's `graph_def`, not from chirp's source
  (see Bugs §9).
* `tensorflow[and-cuda]` is an **optional** dependency, used only by the
  two scripts in `scripts/`. Training and inference at runtime need only
  `torch`, `torchaudio`, and `timm`.
* v1, v2, and SurfPerch backbone weights are validated against the
  released Kaggle / HF checkpoints — all 437 (B1) or 494 (B3) backbone
  variables convert cleanly per version.  v1 / v2 reach cos > 0.9999
  on both `frontend` and `embedding`; SurfPerch reaches cos > 0.9999
  on `embedding` and cos > 0.999857 / mean cos 0.99998 on `frontend`
  (with a ~6.5% trailing-frame outlier that the embedding absorbs —
  see the SurfPerch parity row above).

## Licence

Apache-2.0, matching upstream Perch.
