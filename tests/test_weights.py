"""Pretrained-weights registry, download and torch.hub entry points.

Downloads go through ``file://`` URLs, so nothing here touches the network
unless ``OPEN_PERCH_NETWORK_TESTS=1`` (which checks the real release assets).
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import pytest
import torch

from open_perch import PerchModel, PerchWeights, Weights, load_perch

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def hub_dir(tmp_path: Path):
    old = torch.hub.get_dir()
    torch.hub.set_dir(str(tmp_path / "hub"))
    yield tmp_path / "hub"
    torch.hub.set_dir(old)


def _published(tmp_path: Path, version: str, *, corrupt_hash: bool = False) -> Weights:
    """Save random weights the way the release does and return a ``Weights``
    pointing at them through a ``file://`` URL."""
    model = PerchModel(version)
    src = tmp_path / "release" / "perch.pt"
    src.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": {"version": version}}, src)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    prefix = "00000000" if corrupt_hash else digest[:8]
    final = src.rename(src.with_name(f"perch_{version}-{prefix}.pt"))
    return Weights(url=final.as_uri(), version=version, sha256=digest)


def test_registry_is_consistent() -> None:
    assert {w.value.version for w in PerchWeights} == {"v1", "v2", "surfperch"}
    for w in PerchWeights:
        name = w.url.rsplit("/", 1)[-1]
        assert w.url.startswith(
            "https://github.com/CMGeldenhuys/open-perch/releases/download/weights-v"
        )
        # The hash prefix in the file name is what check_hash verifies.
        match = re.fullmatch(r"[a-z0-9_]+-([0-9a-f]{8})\.pt", name)
        assert match and w.value.sha256.startswith(match.group(1)), name
        assert len(w.value.sha256) == 64


def test_resolve() -> None:
    assert PerchWeights.resolve("DEFAULT", "v2") is PerchWeights.V2
    assert PerchWeights.resolve("SURFPERCH", "surfperch") is PerchWeights.SURFPERCH
    assert PerchWeights.resolve(PerchWeights.V1, "v1") is PerchWeights.V1
    with pytest.raises(ValueError, match="v2 weights"):
        PerchWeights.resolve(PerchWeights.V2, "v1")
    with pytest.raises(ValueError, match="Unknown weights"):
        PerchWeights.resolve("V3", "v2")


def test_weights_download_load_and_cache(tmp_path: Path, hub_dir: Path) -> None:
    weights = _published(tmp_path, "v1")
    expected = torch.load(Path(weights.url.removeprefix("file://")), weights_only=True)
    model = load_perch("v1", weights=weights)
    for k, v in expected["state_dict"].items():
        torch.testing.assert_close(model.state_dict()[k], v, rtol=0, atol=0)
    assert (hub_dir / "checkpoints" / weights.file_name).exists()


def test_weights_hash_mismatch_is_rejected(tmp_path: Path, hub_dir: Path) -> None:
    with pytest.raises(RuntimeError, match="hash"):
        load_perch("v1", weights=_published(tmp_path, "v1", corrupt_hash=True))


def test_load_perch_rejects_weights_and_weights_path() -> None:
    with pytest.raises(ValueError, match="not both"):
        load_perch("v1", "x.pt", weights="DEFAULT")


def test_load_perch_rejects_version_mismatch(tmp_path: Path, hub_dir: Path) -> None:
    with pytest.raises(ValueError, match="v2 weights"):
        load_perch("v1", weights=_published(tmp_path, "v2"))


@pytest.mark.parametrize("entry", ["perch_v1", "perch_v2", "surfperch"])
def test_torch_hub_entry_points(entry: str) -> None:
    model = torch.hub.load(str(REPO_ROOT), entry, source="local", weights=None)
    assert isinstance(model, PerchModel)
    assert model.cfg.version == entry.removeprefix("perch_")


def test_hub_entry_points_document_themselves() -> None:
    """``torch.hub.help`` shows the entry point's docstring."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("hubconf", REPO_ROOT / "hubconf.py")
    hubconf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hubconf)
    for entry in ("perch_v1", "perch_v2", "surfperch"):
        doc = getattr(hubconf, entry).__doc__
        assert "weights" in doc and "DEFAULT" in doc


def test_torch_hub_load_leaves_sys_path_unchanged() -> None:
    import sys

    before = list(sys.path)
    torch.hub.load(str(REPO_ROOT), "perch_v1", source="local", weights=None)
    assert sys.path == before


def _exec_hubconf() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("hubconf", REPO_ROOT / "hubconf.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_hubconf_warns_when_another_open_perch_is_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ``open_perch`` imported from elsewhere wins; say so, but don't fail."""
    import sys
    import types
    import warnings

    import open_perch.hub  # noqa: F401  (the entry points the fake parent resolves to)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _exec_hubconf()                  # this checkout's copy: no warning

    other = types.ModuleType("open_perch")
    other.__file__ = "/elsewhere/site-packages/open_perch/__init__.py"
    monkeypatch.setitem(sys.modules, "open_perch", other)
    with pytest.warns(UserWarning, match="/elsewhere/site-packages/open_perch"):
        _exec_hubconf()


@pytest.mark.skipif(
    os.environ.get("OPEN_PERCH_NETWORK_TESTS") != "1",
    reason="set OPEN_PERCH_NETWORK_TESTS=1 to download the released weights",
)
@pytest.mark.parametrize("weights", list(PerchWeights), ids=lambda w: w.name)
def test_released_weights_download_and_load(weights: PerchWeights) -> None:
    model = load_perch(weights.value.version, weights=weights)
    assert model.embed(torch.zeros(1, model.cfg.frontend.num_samples)).isfinite().all()
