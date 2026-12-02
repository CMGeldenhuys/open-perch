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

from open_perch import (
    PerchModel,
    PerchWeights,
    Weights,
    load_perch,
    perch_config,
    perch_v1,
    perch_v2,
)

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


@pytest.mark.parametrize("name", ["default", "Default", "DEFAULT"])
def test_resolve_default_ignores_case(name: str) -> None:
    assert PerchWeights.resolve(name, "v2") is PerchWeights.V2


@pytest.mark.parametrize(
    "name,member",
    [("v1", PerchWeights.V1), ("V2", PerchWeights.V2), ("SurfPerch", PerchWeights.SURFPERCH)],
)
def test_resolve_member_names_ignore_case(name: str, member: PerchWeights) -> None:
    assert PerchWeights.resolve(name, member.version) is member


def test_load_perch_registry_names_ignore_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``"default"`` and ``"v2"`` mean the registry, even if a file of that
    name exists; ``Path("v2")`` is still a file."""
    fetched: list[str] = []

    def fake_get_state_dict(self: Weights, **kwargs: object) -> dict:
        fetched.append(self.version)
        return PerchModel(self.version).state_dict()

    monkeypatch.setattr(Weights, "get_state_dict", fake_get_state_dict)
    monkeypatch.chdir(tmp_path)
    torch.save({"state_dict": PerchModel("v1").state_dict(), "meta": {"version": "v1"}}, "v2")

    assert perch_v2(weights="default").cfg.version == "v2"
    assert load_perch("v1", weights="Default").cfg.version == "v1"
    assert load_perch(weights="v2").cfg.version == "v2"
    assert load_perch(weights="surfperch").cfg.version == "surfperch"
    assert fetched == ["v2", "v1", "v2", "surfperch"]
    assert load_perch(weights=Path("v2")).cfg.version == "v1"     # the local file
    with pytest.raises(ValueError, match=re.escape('load_perch("v2", weights="DEFAULT")')):
        load_perch(weights="default")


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


def test_load_perch_rejects_version_mismatch(tmp_path: Path, hub_dir: Path) -> None:
    with pytest.raises(ValueError, match="v2 weights"):
        load_perch("v1", weights=_published(tmp_path, "v2"))


def test_load_perch_takes_the_version_from_published_weights(
    tmp_path: Path, hub_dir: Path
) -> None:
    model = load_perch(weights=_published(tmp_path, "surfperch"))
    assert model.cfg.version == "surfperch"


def _checkpoint(tmp_path: Path, version: str, *, meta: bool = True) -> tuple[Path, dict]:
    """Save random ``version`` weights as ``open-perch convert`` does (or as a
    bare state_dict) and return the file and the state_dict."""
    state_dict = PerchModel(version).state_dict()
    path = tmp_path / f"local_{version}.pt"
    payload = {"state_dict": state_dict, "meta": {"version": version}} if meta else state_dict
    torch.save(payload, path)
    return path, state_dict


def _assert_weights_equal(model: PerchModel, state_dict: dict) -> None:
    for k, v in state_dict.items():
        torch.testing.assert_close(model.state_dict()[k], v, rtol=0, atol=0)


@pytest.mark.parametrize("as_type", [str, Path], ids=["str", "Path"])
def test_load_perch_reads_the_version_from_a_local_file(tmp_path: Path, as_type: type) -> None:
    # SurfPerch has v1's architecture, so only the file's meta can tell them apart.
    path, state_dict = _checkpoint(tmp_path, "surfperch")
    model = load_perch(weights=as_type(path))
    assert model.cfg.version == "surfperch"
    _assert_weights_equal(model, state_dict)


def test_load_perch_accepts_a_matching_version_or_config(tmp_path: Path) -> None:
    path, state_dict = _checkpoint(tmp_path, "surfperch")
    assert load_perch("surfperch", weights=path).cfg.version == "surfperch"
    cfg = perch_config("surfperch")
    model = load_perch(cfg, weights=path)
    assert model.cfg is cfg
    _assert_weights_equal(model, state_dict)


def test_load_perch_rejects_a_file_of_another_version(tmp_path: Path) -> None:
    path, _ = _checkpoint(tmp_path, "surfperch")
    with pytest.raises(ValueError, match="Cannot load surfperch weights into a v1 model"):
        load_perch("v1", weights=path)
    with pytest.raises(ValueError, match="Cannot load surfperch weights into a v1 model"):
        load_perch(perch_config("v1"), weights=path)


def test_builder_rejects_a_file_of_another_version(tmp_path: Path) -> None:
    path, _ = _checkpoint(tmp_path, "v2")
    with pytest.raises(ValueError, match="Cannot load v2 weights into a v1 model"):
        perch_v1(weights=path)
    assert perch_v2(weights=path).cfg.version == "v2"


@pytest.mark.parametrize("version", ["v1", "surfperch"])
def test_load_perch_bare_b1_state_dict_needs_a_version(tmp_path: Path, version: str) -> None:
    """v1 and SurfPerch share one architecture: the tensors cannot tell them apart."""
    path, state_dict = _checkpoint(tmp_path, version, meta=False)
    with pytest.raises(ValueError, match="pass the version") as info:
        load_perch(weights=path)
    message = str(info.value)
    assert f'load_perch("v1", weights={str(path)!r})' in message
    assert f'load_perch("surfperch", weights={str(path)!r})' in message
    model = load_perch(version, weights=path)
    assert model.cfg.version == version
    _assert_weights_equal(model, state_dict)
    with pytest.raises(ValueError, match="Cannot load v1 or surfperch weights into a v2 model"):
        load_perch("v2", weights=path)


def test_load_perch_infers_v2_from_a_bare_state_dict(tmp_path: Path) -> None:
    """v2 (B3, 1536-d) is the only version of its shape."""
    path, state_dict = _checkpoint(tmp_path, "v2", meta=False)
    model = load_perch(weights=path)
    assert model.cfg.version == "v2"
    _assert_weights_equal(model, state_dict)
    assert load_perch("v2", weights=path).cfg.version == "v2"
    with pytest.raises(ValueError, match="Cannot load v2 weights into a v1 model"):
        load_perch("v1", weights=path)


def test_load_perch_infers_the_version_without_meta_version(tmp_path: Path) -> None:
    """A wrapped payload whose meta has no version is inferred the same way."""
    path = tmp_path / "no_version.pt"
    torch.save({"state_dict": PerchModel("v2").state_dict(), "meta": {}}, path)
    assert load_perch(weights=path).cfg.version == "v2"


def test_load_perch_unrecognised_bare_state_dict_needs_a_version(tmp_path: Path) -> None:
    path = tmp_path / "partial.pt"
    torch.save({"backbone.encoder.conv_stem.weight": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="pass the version"):
        load_perch(weights=path)


def test_load_perch_missing_file_lists_the_registry_names(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="'DEFAULT', 'V1', 'V2', 'SURFPERCH'"):
        load_perch(weights=str(tmp_path / "nope.pt"))
    with pytest.raises(FileNotFoundError, match="DEFAULT"):
        load_perch("v2", weights="DEFAUL")


def test_load_perch_default_needs_a_version() -> None:
    with pytest.raises(ValueError, match=re.escape('load_perch("v2", weights="DEFAULT")')):
        load_perch(weights="DEFAULT")


def test_load_perch_random_init_needs_a_version() -> None:
    with pytest.raises(ValueError, match="version"):
        load_perch()
    assert load_perch("v1").cfg.version == "v1"


def test_builders_are_exported_at_the_top_level() -> None:
    import open_perch
    from open_perch import perch_v1, perch_v2, surfperch

    for builder in (perch_v1, perch_v2, surfperch):
        assert builder.__name__ in open_perch.__all__
    assert surfperch().cfg.version == "surfperch"


def test_package_namespace_has_no_helper_imports() -> None:
    """``importlib.metadata`` helpers used for ``__version__`` stay private."""
    import open_perch

    assert isinstance(open_perch.__version__, str)
    for name in ("version", "PackageNotFoundError"):
        assert not hasattr(open_perch, name), name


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
    model = load_perch(weights=weights)
    assert model.embed(torch.zeros(1, model.cfg.frontend.num_samples)).isfinite().all()
