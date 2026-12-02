"""Convert a Perch TF SavedModel to an open-perch PyTorch state_dict.

Needs the ``[conversion]`` extra (TensorFlow, kagglehub, huggingface-hub),
imported lazily: importing this module does not import TensorFlow.

The Perch v2 export ships with fully semantic variable names of the form
``params.embedding_model.backbone.{Module}.{Submodule}.{leaf}``, so we map
Perch -> timm by name rather than by topological order.

Perch backbone modules
----------------------

* ``Stem_0.Conv_0.kernel``        -> ``conv_stem.weight``
* ``Stem_0.BatchNorm_0.{scale,bias,mean,var}`` -> ``bn1.{weight,bias,mean,var}``
* ``Head_0.Conv_0.kernel``        -> ``conv_head.weight``
* ``Head_0.BatchNorm_0.{...}``    -> ``bn2.{...}``
* ``MBConv_n.{...}``              -> ``blocks.<stage>.<idx>.{...}``

The mapping between flat ``MBConv_n`` indices and ``(stage, idx)`` is derived
from the per-stage block count list, which depends on the EfficientNet depth
multiplier:

  * B1 (depth 1.1): [2, 3, 3, 4, 4, 5, 2] = 23 blocks
  * B3 (depth 1.4): [2, 3, 3, 5, 5, 6, 2] = 26 blocks

The first stage uses timm's ``DepthwiseSeparableConv``, which has no expand
layer and uses ``conv_pw`` as the project conv with ``bn2`` after it.  All
later stages use ``InvertedResidual`` (expand + depthwise + project + bn3).

Tensor layouts
--------------

* 4-D conv kernel:  TF (H,W,Cin,Cout) -> PT (Cout,Cin,H,W) via permute(3,2,0,1)
* Depthwise conv:   TF (H,W,Cin,1)    -> PT (Cin,1,H,W)    via permute(2,3,0,1)
* SE Dense kernel:  TF (Cin,Cout)     -> PT (Cout,Cin,1,1) via .T + unsqueeze x2
* BN scale/bias/mean/var:  identity copy
* SE bias:                 identity copy

Usage::

    open-perch convert --version v2 --source kaggle --out perch_v2.pt

or from Python, :func:`convert_checkpoint` then :func:`save_checkpoint`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Literal

import torch

from open_perch.config import PerchConfig, PerchVersion, perch_config
from open_perch.model import PerchModel

logger: logging.Logger = logging.getLogger(__name__)

_EXTRA_HINT = "pip install 'open-perch[conversion]'"

# ---------------------------------------------------------------------------
# Source resolution
# ---------------------------------------------------------------------------


def resolve_source(source: str, path: str | None, version: PerchVersion) -> Path:
    """Locate (downloading if needed) the SavedModel directory for ``version``.

    Args:
      source: ``"kaggle"``, ``"hf"`` or ``"local"`` (see :func:`convert_checkpoint`).
      path: SavedModel directory for ``"local"``; for ``"kaggle"`` / ``"hf"``,
        an optional override of the default model slug / repo id.
      version: ``"v1"``, ``"v2"`` or ``"surfperch"``.

    Returns:
      Path of the unpacked SavedModel directory.

    Raises:
      ImportError: kagglehub / huggingface_hub could not be imported.
      ValueError: unknown ``source``, ``"local"`` without ``path``, or v1
        requested from ``"hf"`` without ``path``.
    """
    if source == "local":
        if path is None:
            raise ValueError("source='local' requires path=<SavedModel dir>")
        return Path(path)

    if source == "hf":
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise ImportError(f"could not import huggingface_hub ({e}): {_EXTRA_HINT}") from e
        if path is None and version == "v1":
            # `cgeorgiaw/Perch` hosts the v2 SavedModel only.  There is no
            # canonical HF mirror of v1 -- use Kaggle, or pass an explicit
            # `--path` to a custom HF repo.
            raise ValueError(
                "No HuggingFace mirror exists for Perch v1.  Use "
                "`--source kaggle` (the canonical upload at "
                "google/bird-vocalization-classifier) or pass an explicit "
                "`--path <hf-repo-id>`."
            )
        repo_id = path or "cgeorgiaw/Perch"
        return Path(snapshot_download(repo_id=repo_id))

    if source == "kaggle":
        try:
            import kagglehub
        except ImportError as e:
            raise ImportError(f"could not import kagglehub ({e}): {_EXTRA_HINT}") from e
        # The Kaggle "variation" slug differs from the open-perch version
        # string: v1 was published under the model's own slug
        # (`bird-vocalization-classifier`) before the v2 release introduced
        # a separate `perch_v2` variation; surfperch lives at its own model.
        # The trailing version is pinned (kagglehub otherwise downloads the
        # latest) to the one the released weights came from (see NOTICE).
        if path is not None:
            slug = path
        elif version == "v2":
            slug = "google/bird-vocalization-classifier/tensorFlow2/perch_v2/2"
        elif version == "surfperch":
            slug = "google/surfperch/tensorFlow2/1/1"
        else:
            slug = "google/bird-vocalization-classifier/tensorFlow2/bird-vocalization-classifier/8"
        return Path(kagglehub.model_download(slug))

    raise ValueError(f"Unknown source {source!r}; expected 'kaggle', 'hf' or 'local'")


# ---------------------------------------------------------------------------
# TF variable loading & parsing
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ParsedVar:
    """One backbone variable read from a Perch SavedModel.

    Attributes:
      collection: Flax collection, ``"params"`` or ``"batch_stats"``.
      module: Flax module path, e.g. ``"Stem_0.Conv_0"`` or
        ``"MBConv_3.DepthwiseConv"``.
      leaf: variable name within the module (``"kernel"``, ``"scale"``,
        ``"bias"``, ``"mean"`` or ``"var"``).
      shape: shape of ``value``.
      value: the variable as a ``numpy.ndarray`` in TF/Flax layout.
    """

    collection: str          # "params" | "batch_stats"
    module: str              # e.g. "Stem_0.Conv_0" | "MBConv_3.DepthwiseConv" | "Head_0.BatchNorm_0"
    leaf: str                # "kernel" | "scale" | "bias" | "mean" | "var"
    shape: tuple[int, ...]
    value: Any               # numpy.ndarray


_BACKBONE_RE = re.compile(
    r"^(?P<col>params|batch_stats)\.embedding_model\.backbone\."
    r"(?P<module>.+?)\."
    r"(?P<leaf>[A-Za-z_]+)$"
)


def load_tf_variables_named(savedmodel_dir: Path) -> list[ParsedVar]:
    """Load backbone variables from a v2-style SavedModel with semantic names.

    Used for Perch v2 where ``jax_export`` preserves Flax tree paths as
    ``params.embedding_model.backbone.<module>.<leaf>``.
    """
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError(f"could not import tensorflow ({e}): {_EXTRA_HINT}") from e

    logger.info(f"[tf] loading SavedModel from {savedmodel_dir}")
    obj = tf.saved_model.load(str(savedmodel_dir))
    if "serving_default" not in obj.signatures:
        raise RuntimeError(
            f"SavedModel has no 'serving_default' signature; got {list(obj.signatures)}"
        )
    sig = obj.signatures["serving_default"]
    raw_vars = list(sig.variables)
    logger.info(f"[tf] {len(raw_vars)} signature variables")

    parsed: list[ParsedVar] = []
    for v in raw_vars:
        name = v.name.split(":")[0]
        m = _BACKBONE_RE.match(name)
        if not m:
            # Classification head / prototypes / scalar step counters.
            continue
        shape = tuple(int(d) for d in v.shape)
        parsed.append(
            ParsedVar(
                collection=m["col"],
                module=m["module"],
                leaf=m["leaf"],
                shape=shape,
                value=v.numpy(),
            )
        )
    return parsed


def _backbone_leaves_flax_order(
    version: PerchVersion, collection: str
) -> list[tuple[str, str]]:
    """Canonical Flax tree-traversal order for backbone leaves.

    Perch v1 was JAX-exported through an older ``jax_export`` that flattened
    the param tree into a positional list with no name metadata (all
    variables in the SavedModel are named ``Variable:0``).  The leaf order
    is fully determined by ``jax.tree_util.tree_flatten`` which visits dict
    keys in *alphabetical string order* at every level.  That means MBConv
    indices are visited as 0, 1, 10, 11, ..., 19, 2, 20, 21, 22, 3, ..., 9
    (lexicographic on the integer string), and within each module the
    leaves come out in alphabetical order too (e.g., ``bias`` before
    ``scale``, ``mean`` before ``var``, ``Expand`` before ``Reduce``).
    """
    assert collection in ("batch_stats", "params")
    mb_index = build_mbconv_index(version)
    mb_perch_order = sorted(range(len(mb_index)), key=str)

    out: list[tuple[str, str]] = []

    # Head_0
    if collection == "batch_stats":
        out += [("Head_0.BatchNorm_0", "mean"), ("Head_0.BatchNorm_0", "var")]
    else:
        out += [
            ("Head_0.BatchNorm_0", "bias"),
            ("Head_0.BatchNorm_0", "scale"),
            ("Head_0.Conv_0", "kernel"),
        ]

    # MBConv_n in alphabetical string order
    for perch_idx in mb_perch_order:
        stage, _ = mb_index[perch_idx]
        is_dsc = stage == 0
        p = f"MBConv_{perch_idx}"
        if collection == "batch_stats":
            # DSC: Depthwise, Project.  IR: Depthwise, Expand, Project.
            out += [(f"{p}.DepthwiseBatchNorm", "mean"), (f"{p}.DepthwiseBatchNorm", "var")]
            if not is_dsc:
                out += [(f"{p}.ExpandBatchNorm", "mean"), (f"{p}.ExpandBatchNorm", "var")]
            out += [(f"{p}.ProjectBatchNorm", "mean"), (f"{p}.ProjectBatchNorm", "var")]
        else:
            out += [
                (f"{p}.DepthwiseBatchNorm", "bias"),
                (f"{p}.DepthwiseBatchNorm", "scale"),
                (f"{p}.DepthwiseConv", "kernel"),
            ]
            if not is_dsc:
                out += [
                    (f"{p}.ExpandBatchNorm", "bias"),
                    (f"{p}.ExpandBatchNorm", "scale"),
                    (f"{p}.ExpandConv", "kernel"),
                ]
            out += [
                (f"{p}.ProjectBatchNorm", "bias"),
                (f"{p}.ProjectBatchNorm", "scale"),
                (f"{p}.ProjectConv", "kernel"),
                (f"{p}.SqueezeAndExcitation_0.Expand", "bias"),
                (f"{p}.SqueezeAndExcitation_0.Expand", "kernel"),
                (f"{p}.SqueezeAndExcitation_0.Reduce", "bias"),
                (f"{p}.SqueezeAndExcitation_0.Reduce", "kernel"),
            ]

    # Stem_0
    if collection == "batch_stats":
        out += [("Stem_0.BatchNorm_0", "mean"), ("Stem_0.BatchNorm_0", "var")]
    else:
        out += [
            ("Stem_0.BatchNorm_0", "bias"),
            ("Stem_0.BatchNorm_0", "scale"),
            ("Stem_0.Conv_0", "kernel"),
        ]

    return out


def load_tf_variables_indexed(
    savedmodel_dir: Path, version: PerchVersion
) -> list[ParsedVar]:
    """Load backbone variables from a v1-style SavedModel (no variable names).

    The Perch v1 SavedModel ships 445 variables all named ``Variable:0``;
    only the *order* identifies them.  Order is the JAX tree-flatten of
    ``{batch_stats: ..., params: ...}`` with backbone leaves visited
    alphabetically, plus 8 classification-head leaves sitting in
    ``params`` between batch_stats and backbone-params.

    Backbone-only counts (B1, 23 MBConv blocks, 2 DSC + 21 IR):
      - batch_stats: 69 BNs * 2 = 138 (indices 0..137)
      - classification heads: 4 heads * (bias, kernel) = 8 (indices 138..145)
      - params:      299 (indices 146..444)

    We synthesize Flax-style ``(module, leaf)`` names so the leaf-mapping
    tables defined for v2 apply unchanged.
    """
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError(f"could not import tensorflow ({e}): {_EXTRA_HINT}") from e

    logger.info(f"[tf] loading SavedModel from {savedmodel_dir}")
    ckpt_path = str(savedmodel_dir / "variables" / "variables")
    reader = tf.train.load_checkpoint(ckpt_path)

    # Sort checkpoint keys by numeric index.
    raw_keys = [
        k for k in reader.get_variable_to_shape_map().keys()
        if k.startswith("_variables/")
    ]
    indexed: list[tuple[int, str, tuple[int, ...]]] = []
    for k in raw_keys:
        idx = int(k.split("/")[1])
        shape = tuple(reader.get_variable_to_shape_map()[k])
        indexed.append((idx, k, shape))
    indexed.sort()
    n_total = len(indexed)
    logger.info(f"[tf] {n_total} indexed variables")

    bs_leaves = _backbone_leaves_flax_order(version, "batch_stats")
    params_leaves = _backbone_leaves_flax_order(version, "params")
    n_bs = len(bs_leaves)
    n_params = len(params_leaves)
    n_skip = n_total - n_bs - n_params
    if n_skip < 0:
        raise RuntimeError(
            f"v1 layout: not enough variables ({n_total}) for "
            f"batch_stats({n_bs}) + params({n_params})"
        )

    # Sanity-check the boundary shapes: index 0 must be the Head BN
    # (matches embedding_dim for the version), and the last index must be
    # the Stem conv kernel (3, 3, 1, 32).
    expected_head_dim = 1280 if _arch_for(version) == "v1" else 1536
    if indexed[0][2] != (expected_head_dim,):
        raise RuntimeError(
            f"v1 layout sanity check failed: expected index 0 to be "
            f"({expected_head_dim},) (Head BN mean), got {indexed[0][2]}"
        )
    if indexed[-1][2] != (3, 3, 1, 32):
        raise RuntimeError(
            f"v1 layout sanity check failed: expected index {n_total - 1} to "
            f"be (3, 3, 1, 32) (Stem conv kernel), got {indexed[-1][2]}"
        )

    parsed: list[ParsedVar] = []
    # batch_stats: indices [0, n_bs)
    for i, (module, leaf) in enumerate(bs_leaves):
        _, key, shape = indexed[i]
        value = reader.get_tensor(key)
        parsed.append(
            ParsedVar(collection="batch_stats", module=module, leaf=leaf,
                      shape=shape, value=value)
        )
    # skip the n_skip classification-head leaves at [n_bs, n_bs + n_skip)
    # params: indices [n_bs + n_skip, n_total)
    for i, (module, leaf) in enumerate(params_leaves):
        idx = n_bs + n_skip + i
        _, key, shape = indexed[idx]
        value = reader.get_tensor(key)
        parsed.append(
            ParsedVar(collection="params", module=module, leaf=leaf,
                      shape=shape, value=value)
        )
    return parsed


def load_tf_variables(
    savedmodel_dir: Path, version: PerchVersion
) -> list[ParsedVar]:
    """Dispatch to the named (v2) or indexed (v1) loader based on the export."""
    if _arch_for(version) == "v1":
        return load_tf_variables_indexed(savedmodel_dir, version)
    return load_tf_variables_named(savedmodel_dir)


# ---------------------------------------------------------------------------
# MBConv index -> (stage, block_in_stage) layout
# ---------------------------------------------------------------------------


# Base EfficientNet repeats (without depth multiplier).  These are the same
# across all variants; the depth multiplier inflates each entry then rounds up.
_BASE_REPEATS = (1, 2, 2, 3, 3, 4, 1)


def _stage_repeats(depth_mult: float) -> list[int]:
    return [int(math.ceil(r * depth_mult)) for r in _BASE_REPEATS]


def _arch_for(version: PerchVersion) -> str:
    """Architecture-class dispatch.  SurfPerch shares v1's B1 backbone and
    indexed-variable SavedModel export, differing only in frontend params and
    learned weights — so route it through the v1 codepath everywhere except
    the user-facing PerchConfig identity.
    """
    if version in ("v1", "surfperch"):
        return "v1"
    if version == "v2":
        return "v2"
    raise ValueError(version)


def _depth_mult_for(version: PerchVersion) -> float:
    arch = _arch_for(version)
    if arch == "v1":
        return 1.1   # tf_efficientnet_b1
    if arch == "v2":
        return 1.4   # tf_efficientnet_b3
    raise ValueError(version)


def build_mbconv_index(version: PerchVersion) -> list[tuple[int, int]]:
    """Return a list mapping ``MBConv_n`` -> ``(stage, idx_in_stage)``."""
    out: list[tuple[int, int]] = []
    for stage_idx, r in enumerate(_stage_repeats(_depth_mult_for(version))):
        for j in range(r):
            out.append((stage_idx, j))
    return out


# ---------------------------------------------------------------------------
# Name mapping
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Mapping:
    """Where one Perch variable goes in the ``PerchModel`` state_dict.

    Attributes:
      pt_key: target ``state_dict`` key.
      layout: tensor layout conversion for :func:`apply_layout`:
        ``"conv"``, ``"depthwise"``, ``"se_dense"`` or ``"identity"``.
    """

    pt_key: str
    layout: str   # "conv" | "depthwise" | "se_dense" | "identity"


def stem_mappings() -> dict[tuple[str, str], Mapping]:
    """Mappings for the stem conv and BatchNorm, keyed by ``(module, leaf)``."""
    return {
        ("Stem_0.Conv_0",         "kernel"): Mapping("backbone.encoder.conv_stem.weight",            "conv"),
        ("Stem_0.BatchNorm_0",    "scale"):  Mapping("backbone.encoder.bn1.weight",                  "identity"),
        ("Stem_0.BatchNorm_0",    "bias"):   Mapping("backbone.encoder.bn1.bias",                    "identity"),
        ("Stem_0.BatchNorm_0",    "mean"):   Mapping("backbone.encoder.bn1.running_mean",            "identity"),
        ("Stem_0.BatchNorm_0",    "var"):    Mapping("backbone.encoder.bn1.running_var",             "identity"),
    }


def head_mappings() -> dict[tuple[str, str], Mapping]:
    """Mappings for the head conv and BatchNorm, keyed by ``(module, leaf)``."""
    return {
        ("Head_0.Conv_0",         "kernel"): Mapping("backbone.encoder.conv_head.weight",            "conv"),
        ("Head_0.BatchNorm_0",    "scale"):  Mapping("backbone.encoder.bn2.weight",                  "identity"),
        ("Head_0.BatchNorm_0",    "bias"):   Mapping("backbone.encoder.bn2.bias",                    "identity"),
        ("Head_0.BatchNorm_0",    "mean"):   Mapping("backbone.encoder.bn2.running_mean",            "identity"),
        ("Head_0.BatchNorm_0",    "var"):    Mapping("backbone.encoder.bn2.running_var",             "identity"),
    }


def mbconv_mappings_depthwise_separable(
    perch_idx: int, stage: int, block: int
) -> dict[tuple[str, str], Mapping]:
    """Stage-0 MBConvs (no expand) -> timm DepthwiseSeparableConv."""
    p = f"MBConv_{perch_idx}"
    b = f"backbone.encoder.blocks.{stage}.{block}"
    return {
        (f"{p}.DepthwiseConv",                              "kernel"): Mapping(f"{b}.conv_dw.weight",        "depthwise"),
        (f"{p}.DepthwiseBatchNorm",                         "scale"):  Mapping(f"{b}.bn1.weight",            "identity"),
        (f"{p}.DepthwiseBatchNorm",                         "bias"):   Mapping(f"{b}.bn1.bias",              "identity"),
        (f"{p}.DepthwiseBatchNorm",                         "mean"):   Mapping(f"{b}.bn1.running_mean",      "identity"),
        (f"{p}.DepthwiseBatchNorm",                         "var"):    Mapping(f"{b}.bn1.running_var",       "identity"),
        (f"{p}.SqueezeAndExcitation_0.Reduce",              "kernel"): Mapping(f"{b}.se.conv_reduce.weight", "se_dense"),
        (f"{p}.SqueezeAndExcitation_0.Reduce",              "bias"):   Mapping(f"{b}.se.conv_reduce.bias",   "identity"),
        (f"{p}.SqueezeAndExcitation_0.Expand",              "kernel"): Mapping(f"{b}.se.conv_expand.weight", "se_dense"),
        (f"{p}.SqueezeAndExcitation_0.Expand",              "bias"):   Mapping(f"{b}.se.conv_expand.bias",   "identity"),
        (f"{p}.ProjectConv",                                "kernel"): Mapping(f"{b}.conv_pw.weight",        "conv"),
        (f"{p}.ProjectBatchNorm",                           "scale"):  Mapping(f"{b}.bn2.weight",            "identity"),
        (f"{p}.ProjectBatchNorm",                           "bias"):   Mapping(f"{b}.bn2.bias",              "identity"),
        (f"{p}.ProjectBatchNorm",                           "mean"):   Mapping(f"{b}.bn2.running_mean",      "identity"),
        (f"{p}.ProjectBatchNorm",                           "var"):    Mapping(f"{b}.bn2.running_var",       "identity"),
    }


def mbconv_mappings_inverted_residual(
    perch_idx: int, stage: int, block: int
) -> dict[tuple[str, str], Mapping]:
    """Stages 1+ MBConvs (with expand) -> timm InvertedResidual."""
    p = f"MBConv_{perch_idx}"
    b = f"backbone.encoder.blocks.{stage}.{block}"
    return {
        (f"{p}.ExpandConv",                                 "kernel"): Mapping(f"{b}.conv_pw.weight",        "conv"),
        (f"{p}.ExpandBatchNorm",                            "scale"):  Mapping(f"{b}.bn1.weight",            "identity"),
        (f"{p}.ExpandBatchNorm",                            "bias"):   Mapping(f"{b}.bn1.bias",              "identity"),
        (f"{p}.ExpandBatchNorm",                            "mean"):   Mapping(f"{b}.bn1.running_mean",      "identity"),
        (f"{p}.ExpandBatchNorm",                            "var"):    Mapping(f"{b}.bn1.running_var",       "identity"),
        (f"{p}.DepthwiseConv",                              "kernel"): Mapping(f"{b}.conv_dw.weight",        "depthwise"),
        (f"{p}.DepthwiseBatchNorm",                         "scale"):  Mapping(f"{b}.bn2.weight",            "identity"),
        (f"{p}.DepthwiseBatchNorm",                         "bias"):   Mapping(f"{b}.bn2.bias",              "identity"),
        (f"{p}.DepthwiseBatchNorm",                         "mean"):   Mapping(f"{b}.bn2.running_mean",      "identity"),
        (f"{p}.DepthwiseBatchNorm",                         "var"):    Mapping(f"{b}.bn2.running_var",       "identity"),
        (f"{p}.SqueezeAndExcitation_0.Reduce",              "kernel"): Mapping(f"{b}.se.conv_reduce.weight", "se_dense"),
        (f"{p}.SqueezeAndExcitation_0.Reduce",              "bias"):   Mapping(f"{b}.se.conv_reduce.bias",   "identity"),
        (f"{p}.SqueezeAndExcitation_0.Expand",              "kernel"): Mapping(f"{b}.se.conv_expand.weight", "se_dense"),
        (f"{p}.SqueezeAndExcitation_0.Expand",              "bias"):   Mapping(f"{b}.se.conv_expand.bias",   "identity"),
        (f"{p}.ProjectConv",                                "kernel"): Mapping(f"{b}.conv_pwl.weight",       "conv"),
        (f"{p}.ProjectBatchNorm",                           "scale"):  Mapping(f"{b}.bn3.weight",            "identity"),
        (f"{p}.ProjectBatchNorm",                           "bias"):   Mapping(f"{b}.bn3.bias",              "identity"),
        (f"{p}.ProjectBatchNorm",                           "mean"):   Mapping(f"{b}.bn3.running_mean",      "identity"),
        (f"{p}.ProjectBatchNorm",                           "var"):    Mapping(f"{b}.bn3.running_var",       "identity"),
    }


def build_all_mappings(version: PerchVersion) -> dict[tuple[str, str], Mapping]:
    """All backbone mappings (stem, every MBConv block, head) for ``version``.

    Returns:
      ``{(perch_module, leaf): Mapping}`` covering every learned backbone
      tensor of ``PerchModel(version)``.
    """
    out: dict[tuple[str, str], Mapping] = {}
    out.update(stem_mappings())
    out.update(head_mappings())
    for perch_idx, (stage, block) in enumerate(build_mbconv_index(version)):
        if stage == 0:
            out.update(mbconv_mappings_depthwise_separable(perch_idx, stage, block))
        else:
            out.update(mbconv_mappings_inverted_residual(perch_idx, stage, block))
    return out


# ---------------------------------------------------------------------------
# Tensor layout conversions
# ---------------------------------------------------------------------------


def apply_layout(layout: str, value: Any) -> torch.Tensor:
    """Convert one TF/Flax array to the PyTorch tensor layout.

    Args:
      layout: ``"conv"``, ``"depthwise"``, ``"se_dense"`` or ``"identity"``
        (see the module docstring for the permutations).
      value: the ``numpy.ndarray`` read from the SavedModel.

    Returns:
      A contiguous tensor that owns its memory.

    Raises:
      RuntimeError: unknown ``layout`` or an array of unexpected rank/shape.
    """
    t = torch.from_numpy(value).contiguous().clone()
    if layout == "conv":
        # TF (H,W,Cin,Cout) -> PT (Cout,Cin,H,W)
        if t.ndim != 4:
            raise RuntimeError(f"conv layout expects rank-4, got {t.shape}")
        return t.permute(3, 2, 0, 1).contiguous()
    if layout == "depthwise":
        # Perch uses Flax's nn.Conv with feature_group_count=Cin, which stores
        # the kernel as (H, W, Cin_per_group=1, Cout=Cin) -- NOT TF Keras's
        # (H, W, Cin, 1).  Permute (3,2,0,1) gives PT (Cin, 1, H, W).
        if t.ndim != 4 or t.shape[2] != 1:
            raise RuntimeError(
                f"depthwise layout expects (H,W,1,Cin) Flax convention, got {t.shape}"
            )
        return t.permute(3, 2, 0, 1).contiguous()
    if layout == "se_dense":
        # TF Dense (Cin,Cout) -> PT 1x1 Conv2d (Cout,Cin,1,1)
        if t.ndim != 2:
            raise RuntimeError(f"se_dense layout expects rank-2, got {t.shape}")
        return t.t().unsqueeze(-1).unsqueeze(-1).contiguous()
    if layout == "identity":
        return t
    raise RuntimeError(f"unknown layout {layout!r}")


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------


def convert_state_dict(
    cfg: PerchConfig, tf_vars: list[ParsedVar]
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Map parsed SavedModel variables onto a ``PerchModel`` state_dict.

    Every mapped tensor is shape-checked against ``PerchModel(cfg)``; every
    learned backbone tensor must be covered exactly once.

    Args:
      cfg: configuration of the model the weights belong to.
      tf_vars: backbone variables from :func:`load_tf_variables`.

    Returns:
      ``(state_dict, meta)`` as described in :func:`convert_checkpoint`.

    Raises:
      RuntimeError: a shape mismatch, a duplicate or missing mapping, or a
        model parameter left without a source variable.
    """
    mapping = build_all_mappings(cfg.version)

    # Build a quick lookup of expected PT shapes for sanity-checking.
    pt_model = PerchModel(cfg)
    pt_model.eval()
    pt_shapes: dict[str, tuple[int, ...]] = {
        k: tuple(int(s) for s in v.shape) for k, v in pt_model.state_dict().items()
    }

    state_dict: dict[str, torch.Tensor] = {}
    seen: set[tuple[str, str]] = set()
    skipped: list[str] = []

    for tv in tf_vars:
        key = (tv.module, tv.leaf)
        if key not in mapping:
            skipped.append(f"{tv.collection}.{tv.module}.{tv.leaf} {tv.shape}")
            continue
        m = mapping[key]
        t = apply_layout(m.layout, tv.value)
        if m.pt_key not in pt_shapes:
            raise RuntimeError(
                f"mapping target {m.pt_key!r} not present in PT state_dict"
            )
        if tuple(t.shape) != pt_shapes[m.pt_key]:
            raise RuntimeError(
                f"shape mismatch for {m.pt_key}: PT expects {pt_shapes[m.pt_key]}, "
                f"got {tuple(t.shape)} from TF {tv.module}.{tv.leaf} {tv.shape}"
            )
        if m.pt_key in state_dict:
            raise RuntimeError(
                f"duplicate write to {m.pt_key} from {tv.module}.{tv.leaf}"
            )
        state_dict[m.pt_key] = t
        seen.add(key)

    # Verify every mapping target was satisfied (every backbone param has weights).
    expected_pt = {m.pt_key for m in mapping.values()}
    missing_pt = expected_pt - set(state_dict)
    missing_tf_pairs = set(mapping) - seen
    if missing_pt:
        raise RuntimeError(
            "Conversion missing PT keys:\n  - " + "\n  - ".join(sorted(missing_pt))
        )
    if missing_tf_pairs:
        raise RuntimeError(
            "Mappings have no source TF variable:\n  - "
            + "\n  - ".join(f"{mod}.{leaf}" for mod, leaf in sorted(missing_tf_pairs))
        )

    # Sanity: PT params/buffers that don't appear in our mapping are either
    # num_batches_tracked (default-init OK) or frontend buffers (no learned
    # state).  Flag anything else.
    accounted_for = set(state_dict)
    expected_random = {
        k
        for k in pt_shapes
        if k.startswith("frontend.")
        or k.endswith("num_batches_tracked")
    }
    truly_random = set(pt_shapes) - accounted_for - expected_random
    if truly_random:
        raise RuntimeError(
            "PT params left without TF source after mapping pass:\n  - "
            + "\n  - ".join(sorted(truly_random))
        )

    meta: dict[str, Any] = {
        "version": cfg.version,
        "timm_model": cfg.timm_model,
        "embedding_dim": cfg.embedding_dim,
        "num_tf_vars_used": len(state_dict),
        "num_tf_vars_skipped": len(skipped),
        "skipped_examples": skipped[:5],
    }
    return state_dict, meta


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

Source = Literal["kaggle", "hf", "local"]


def convert_checkpoint(
    version: PerchVersion,
    source: Source = "kaggle",
    path: str | Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Convert an official Perch SavedModel into a ``PerchModel`` state_dict.

    Args:
      version: ``"v1"``, ``"v2"`` or ``"surfperch"``.
      source: where the SavedModel comes from:

        * ``"kaggle"`` (default): downloaded with kagglehub (anonymous for
          public models).  The only public source of v1 and SurfPerch.
        * ``"hf"``: the ``cgeorgiaw/Perch`` HuggingFace mirror (v2 only).
        * ``"local"``: an unpacked SavedModel directory given by ``path``.
      path: SavedModel directory for ``source="local"``; for ``"kaggle"`` /
        ``"hf"``, an optional override of the default model slug / repo id.

    Returns:
      ``(state_dict, meta)``.  ``state_dict`` loads into
      ``PerchModel(version)`` with ``strict=True``; ``meta`` records the
      version, timm architecture and how many TF variables were used.

    Raises:
      ImportError: the ``[conversion]`` extra could not be imported.
      ValueError: bad ``source`` / ``path`` combination.
      RuntimeError: the SavedModel does not have the expected layout.
    """
    cfg = perch_config(version)
    savedmodel_dir = resolve_source(source, None if path is None else str(path), version)
    logger.info("[convert] SavedModel dir: %s", savedmodel_dir)
    tf_vars = load_tf_variables(savedmodel_dir, version)
    logger.info("[convert] %d backbone TF variables", len(tf_vars))
    return convert_state_dict(cfg, tf_vars)


def save_checkpoint(
    state_dict: dict[str, torch.Tensor], meta: dict[str, Any], out: str | Path
) -> Path:
    """Write ``{"state_dict": ..., "meta": ...}`` to ``out``, the format
    :func:`open_perch.load_perch` reads (``load_perch(weights=out)``), which
    takes the version from ``meta["version"]``."""
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state_dict, "meta": meta}, out_path)
    return out_path


# ---------------------------------------------------------------------------
# CLI (``open-perch convert``)
# ---------------------------------------------------------------------------


def add_arguments(p: argparse.ArgumentParser) -> None:
    """Add the ``open-perch convert`` options to ``p``."""
    p.add_argument("--version", choices=("v1", "v2", "surfperch"), required=True)
    p.add_argument(
        "--source",
        choices=("kaggle", "hf", "local"),
        default="kaggle",
        help="Where to get the SavedModel (default: kaggle; hf has v2 only).",
    )
    p.add_argument(
        "--path",
        help=(
            "For --source local: path to an unpacked SavedModel dir.  "
            "For --source hf/kaggle: optional override of the default repo/slug."
        ),
    )
    p.add_argument("--out", required=True, help="Output .pt file path.")
    p.add_argument(
        "--check-load",
        action="store_true",
        help="After conversion, load the weights into PerchModel (strict) as a sanity check.",
    )


def run(args: argparse.Namespace) -> int:
    """Run ``open-perch convert`` with parsed ``args``."""
    state_dict, meta = convert_checkpoint(args.version, args.source, args.path)
    out_path = save_checkpoint(state_dict, meta, args.out)
    print(f"[convert] wrote {out_path} ({len(state_dict)} tensors)")
    if args.check_load:
        from open_perch.checkpoints import load_perch

        model = load_perch(args.version, weights=out_path)
        print(f"[convert] load OK; embedding_dim={model.embedding_dim}")
    print(json.dumps(meta, indent=2))
    return 0
