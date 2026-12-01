# Reverse-engineering log

This is the porting and verification log for **open-perch** — the record of how
the original Perch / SurfPerch TensorFlow `SavedModel`s were reverse-engineered
to byte-for-byte (well, float32-rounding) parity in PyTorch. It documents the
numerical parity results, what the checkpoint converter does, the bugs uncovered
while matching the frontend and backbone, and the infrastructure quirks of the
JAX-exported SavedModels.

None of this is needed to *use* the library — see the [README](../README.md) for
installation and usage. This document exists for anyone who wants to understand
*why* each constant has the value it does, or who needs to re-derive parity
against a new Perch release.

> **Where do the frontend constants come from?** Every PCEN / freq-range / power
> value for v1 and SurfPerch was reverse-engineered from the SavedModel's
> `graph_def` Const nodes — see "Bugs uncovered" §8, §9, and §11. Chirp's public
> source documents *different* values that match neither the released v1
> checkpoint nor the parity bar. SurfPerch's frontend is closer to v2's structure
> but uses PCEN with chirp's public defaults, plus a slightly extended
> low-frequency cutoff (50 Hz vs 60 Hz).

## Parity results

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

Re-measured on CPU against Kaggle's `perch_v2_cpu` v1 export (same weights;
the HF mirror and Kaggle `perch_v2` only run on CUDA, see "Infrastructure
quirks"): `spectrogram` 5.6e-7 / 1.0e-4, `spatial_embedding` 3.2e-6 / 2.7e-4,
`embedding` 1.2e-6 / 2.0e-5 (mean / max abs), cosine 1.000000 on all three.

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
| `frontend`     |  1.0e-8  | 4.1e-6  | 1.000000 / 1.000000 |
| `embedding`    |  9.4e-6  | 2.2e-4  | 1.000000 / 1.000000 |

The default tolerances (`--mean-abs-tol 1e-3 --max-abs-tol 2e-2
--cosine-tol 0.9999`) PASS on both tensors.  The v1 frontend
reproduces the SavedModel's `frontend` op to float32-rounding precision
across all eight synthetic clips (broadband noise, multiple pure
tones, chirp sweep, AM, two-tone, silence) and across 5/10/15 s
durations.  These numbers use the **periodic** Hann window
(`FrontendConfig.window_periodic=True`, see "Bugs uncovered" §9); with
the symmetric window v2 uses, v1 sat at `frontend` 2.5e-6 / 3.7e-4 and
`embedding` 6.3e-5 / 1.3e-3 (mean / max abs, cosine 0.999995).

**SurfPerch** (B1, 1280-dim) — Kaggle `google/surfperch` v1
(no HuggingFace mirror exists; pass `--source kaggle`):

| Output         | mean abs | max abs | cosine (min / mean) |
|----------------|---------:|--------:|--------------------:|
| `frontend`     |  2.6e-5  | 6.6e-2  | 0.999857 / 0.999979 |
| `embedding`    |  3.2e-4  | 8.1e-3  | 0.999915 / 0.999973 |

`embedding` PASSes the default tolerances; `frontend` PASSes mean-abs
and is within 2e-4 of the cosine bar but spikes to ~6.5% max-abs at
**frame 499** (the trailing frame) on a single mel bin per clip.  Cause:
SurfPerch's PCEN params (`gain=0.8, root=4, bias=0.01`) make the local
slope of `(x + bias)^(1/root) - bias^(1/root)` near zero ~100× steeper
than v1's (`gain=0.5, root=2, bias=2`), so the same ULP-level fp noise
from the EMA depthwise conv that's invisible at v1's parameters
produces a ~0.07 spike at SurfPerch's.  Cosine across the whole
spectrogram remains > 0.9998 on every clip, and the embedding head
absorbs the boundary noise without trouble.  (SurfPerch keeps the
symmetric Hann window: the periodic one makes things much worse, with
`frontend` max abs 1.03 and cosine 0.9925.)

These numbers were unlocked by reverse-engineering every frontend
constant directly from the SavedModel's `graph_def` (see "Bugs
uncovered" §8, §9, and §10) — chirp's public source documented
values that match neither the shipped checkpoint nor each other
(preset declared 128 mel bins but the SavedModel ships 160), and
its `conv_general_dilated_patches('SAME')` framing lowers to a
left-only pad convention that PT's symmetric `(K-S)/2` framing
silently mismatched, destroying parity on broadband signals only.

## What the converter (`open_perch.convert`) actually does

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
     PyTorch: `torch.hann_window(N, periodic=False)`.  (True for v2 and
     SurfPerch; v1 turned out to be periodic, see §9.)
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
     also sums to 320).  This was first kept at `periodic=False` for
     consistency with v2, on the theory that the ~0.16% scale gap was
     negligible.  Once the other residuals were gone it no longer was:
     the periodic window cuts the v1 `frontend` error from 2.5e-6 / 3.7e-4
     to 1.0e-8 / 4.1e-6 (mean / max abs) and the `embedding` max abs
     from 1.3e-3 to 2.2e-4, so v1 now sets
     `FrontendConfig.window_periodic=True`.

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

## Perch's wrapper preprocessing (perch-hoplite)

All of the parity results above feed *identical* 32 kHz windows to the
SavedModel and to the port, so they say nothing about what happens to a
recording *before* the SavedModel.  That lives in perch-hoplite's Python
wrapper, `TaxonomyModelTF.batch_embed`, which is how v1 (`perch_8`), v2
and SurfPerch are all run (every preset: 5 s window, 5 s hop, 32 kHz,
`target_peak=0.25`):

1. `audio_io.load_audio_window_soundfile`: soundfile read (float64),
   keep the **first channel** (`a[:, 0]`, not the channel mean),
   `librosa.resample(res_type="polyphase")`, which is
   `scipy.signal.resample_poly(y, tgt // g, src // g)` with a Kaiser
   (β = 5) windowed-sinc FIR; cast to float32.
2. `EmbeddingModel.frame_audio`: a clip shorter than one window is
   **centre-padded** (`librosa.util.pad_center`); then
   `librosa.util.frame`, which **drops the trailing partial window**.
3. `EmbeddingModel.normalize_audio`: per window, subtract the mean (pad
   zeros included), divide by the absolute peak, multiply by 0.25.

**The bug.** open-perch's own README / notebook (`load_clip`) and
`compare_outputs.py --audio` originally did none of this: channel mean,
`torchaudio.functional.resample` (a different filter), right-padding into an
extra window, and no normalisation.  A few-shot detection benchmark built on
open-perch measured the cost at **~0.037 mAP** (0.401 vs 0.439 at k = 10).
Replacing its chunker with a hoplite-faithful one (first channel,
`resample_poly`, centre pad / drop tail, peak norm) closed the gap to
1e-5 mAP of the TF pipeline.

**The fix.** `open_perch.audio` (`load_audio`, `resample`, `frame_audio`,
`normalize_audio`) and `PerchModel.preprocess` / `embed_audio` reproduce
the three steps.  The default resampler is a pure-torch port of
`resample_poly`: the FIR filter is the same `firwin(2·10·max(up, down) + 1,
1 / max(up, down), ("kaiser", 5.0))` × up, and with scipy's
`n_pre_pad` / `n_pre_remove` bookkeeping folded in, output `n` is the
centred sum `y[n] = Σᵢ x[i]·h[n·down − i·up + half_len]`.  Splitting
`n = up·k + j` makes each output phase `j` a stride-`down` correlation with
its own sub-filter, so the resampler is a few `conv1d` calls with one output
channel per phase, interleaved, and never zero-stuffs the input (44.1 → 32 kHz
has up = 320).  It matches scipy to ~1e-15 in float64 (measured;
`tests/test_audio.py` asserts ≤ 1e-10 in float64 and ≤ 1e-6 in float32).

**End-to-end parity** (`scripts/compare_hoplite.py`): hoplite's
`load_audio_window_soundfile` + `TaxonomyModelTF` (TF SavedModels, CPU) vs
`open_perch.load_audio` + `model.preprocess` / `model.embed_audio`, on
synthetic wavs (16 kHz mono 3 s / 12.3 s / 30 s, 48 kHz stereo 7.3 s,
44.1 kHz mono 10 s).  Worst case over clips; "windows" counts the clips
where the number of windows differed from hoplite's.  v2 is the
`perch_v2_cpu` export.

| Model     | `resample_method` | window max abs | embedding max abs | 1 − cosine (max) | windows |
|-----------|-------------------|---------------:|------------------:|-----------------:|--------:|
| v1        | `polyphase`       | 4.7e-10 | 6.8e-5 | 6.0e-8 | 0 |
| v1        | `scipy`           | 4.7e-10 | 6.8e-5 | 6.0e-8 | 0 |
| v1        | `torchaudio`      | 1.4e-2  | 1.2e-1 | 5.3e-3 | 0 |
| v1        | old README recipe | 4.4e-1  | 6.0e-1 | 7.4e-1 | 2 |
| v2        | `polyphase`       | 4.7e-10 | 1.7e-6 | 1.8e-7 | 0 |
| v2        | `scipy`           | 4.7e-10 | 1.7e-6 | 1.8e-7 | 0 |
| v2        | `torchaudio`      | 1.4e-2  | 9.4e-2 | 7.9e-3 | 0 |
| v2        | old README recipe | 4.4e-1  | 5.8e-1 | 6.7e-1 | 2 |
| SurfPerch | `polyphase`       | 4.7e-10 | 6.2e-6 | 1.2e-7 | 0 |
| SurfPerch | `scipy`           | 4.7e-10 | 6.2e-6 | 1.2e-7 | 0 |
| SurfPerch | `torchaudio`      | 1.4e-2  | 8.1e-2 | 3.6e-2 | 0 |
| SurfPerch | old README recipe | 4.4e-1  | 3.4e-1 | 7.6e-1 | 2 |

The Perch-equivalent methods agree with hoplite's windows below float32
resolution and with its embeddings to cosine > 0.9999998 (the embedding
max abs is the port's own SavedModel residual, as in the tables above).
`torchaudio` misses the 0.9999 bar on every model, worst on SurfPerch,
whose PCEN frontend is the most sensitive.  The old recipe is worst on the
stereo clip, where the channel mean differs from the first channel
(cosine 0.24–0.33), and also adds a spurious padded window on the 12.3 s
and 7.3 s clips.

**Silent windows are undefined in hoplite.** `normalize_audio` calls
`np.divide(x, peak, where=peak > 0)` without `out=`, so an all-zero window
comes back as *uninitialised memory*: values up to 1e35 in the silence clip
above, and non-finite TF embeddings.  open-perch returns zeros for such
windows, and `compare_hoplite.py` reports them as `UNDEF`.

## Infrastructure quirks

* The SavedModel is JAX-exported through `jax_export.export` with
  `platforms=["cuda"]` baked in. `tensorflow-cpu` errors out with
  *"The current platform CPU is not among the platforms required by the
  module: [CUDA]"* — run it on a CUDA-enabled TensorFlow, or use Kaggle's
  `bird-vocalization-classifier/tensorFlow2/perch_v2_cpu` export, which
  carries the same weights and runs on CPU (that is what the CPU
  re-measurement in "Parity results" used).
* On CUDA 13 drivers with the cuDNN 9.x bundled in TF 2.21, cuDNN's
  autotuner fails on a few depthwise / 1×1 conv shapes
  (*"Autotuner could not find any supported configs for HLO..."*) or hits
  cuDNN status 1008. Setting
  `TF_CUDNN_USE_AUTOTUNE=0` and `TF_GPU_ALLOCATOR=cuda_malloc_async` clears
  both. `compare_outputs.py` self-re-execs with these env vars set so the
  user doesn't have to remember.
