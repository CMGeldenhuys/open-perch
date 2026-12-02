"""Converter and CLI tests that need neither TensorFlow nor real weights."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from open_perch import PerchModel, perch_config
from open_perch.convert import ParsedVar, build_all_mappings, convert_state_dict


def _to_tf_layout(layout: str, t: torch.Tensor) -> torch.Tensor:
    """Inverse of ``apply_layout``: a PT tensor in the SavedModel's layout."""
    if layout in ("conv", "depthwise"):
        return t.permute(2, 3, 1, 0)        # (Cout, Cin, H, W) -> (H, W, Cin, Cout)
    if layout == "se_dense":
        return t[:, :, 0, 0].t()            # (Cout, Cin, 1, 1) -> (Cin, Cout)
    return t


@pytest.mark.parametrize("version", ["v1", "v2", "surfperch"])
def test_convert_state_dict_round_trips_every_backbone_tensor(version: str) -> None:
    """Every mapped TF variable lands, in the right layout, on its PT tensor,
    and the result loads strictly into ``PerchModel``."""
    torch.manual_seed(0)
    reference = {k: torch.randn_like(v.float()) for k, v in PerchModel(version).state_dict().items()}
    tf_vars = []
    for (module, leaf), m in build_all_mappings(version).items():
        value = _to_tf_layout(m.layout, reference[m.pt_key]).contiguous().numpy()
        tf_vars.append(ParsedVar("params", module, leaf, tuple(value.shape), value))

    state_dict, meta = convert_state_dict(perch_config(version), tf_vars)

    assert meta["num_tf_vars_skipped"] == 0
    for key, tensor in state_dict.items():
        torch.testing.assert_close(tensor, reference[key], rtol=0, atol=0)
    PerchModel(version).load_state_dict(state_dict, strict=True)


def test_cli_help_works_without_tensorflow() -> None:
    """``open-perch convert --help`` must work on a runtime-only install, and
    importing the converter must not import TensorFlow."""
    code = (
        "import sys, open_perch.convert\n"
        "assert 'tensorflow' not in sys.modules\n"
        "from open_perch.cli import main\n"
        "try:\n"
        "    main(['convert', '--help'])\n"
        "except SystemExit as e:\n"
        "    assert e.code == 0, e.code\n"
        "assert 'tensorflow' not in sys.modules\n"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert "--version {v1,v2,surfperch}" in out.stdout


def test_module_entry_point_prints_version() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "open_perch", "--version"],
        check=True, capture_output=True, text=True,
    )
    assert out.stdout.startswith("open-perch ")


def test_cli_reports_bad_source_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    from open_perch.cli import main

    assert main(["convert", "--version", "v1", "--source", "local", "--out", "x.pt"]) == 2
    assert "requires path" in capsys.readouterr().err


@pytest.mark.parametrize(
    "version,handle",
    [
        ("v1", "google/bird-vocalization-classifier/tensorFlow2/bird-vocalization-classifier/8"),
        ("v2", "google/bird-vocalization-classifier/tensorFlow2/perch_v2/2"),
        ("surfperch", "google/surfperch/tensorFlow2/1/1"),
    ],
)
def test_kaggle_default_handles_pin_the_released_versions(
    monkeypatch: pytest.MonkeyPatch, version: str, handle: str
) -> None:
    """Without a version, kagglehub downloads the latest one, which need not be
    the version the released weights (NOTICE, ``PerchWeights.meta``) came from."""
    import types

    from open_perch.convert import resolve_source

    seen: list[str] = []
    fake = types.ModuleType("kagglehub")
    fake.model_download = lambda h: seen.append(h) or "/fake/savedmodel"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kagglehub", fake)

    assert str(resolve_source("kaggle", None, version)) == "/fake/savedmodel"
    assert seen == [handle]


def test_cli_import_error_names_the_real_cause(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An installed-but-broken dependency must not be reported as missing."""
    from open_perch.cli import main

    monkeypatch.delenv("OPEN_PERCH_DEBUG", raising=False)
    monkeypatch.setitem(sys.modules, "kagglehub", None)  # import fails, installed or not
    assert main(["convert", "--version", "v1", "--out", "x.pt"]) == 2
    err = capsys.readouterr().err
    assert "is not installed" not in err
    assert "could not import kagglehub (" in err
    assert "pip install 'open-perch[conversion]'" in err
    assert "OPEN_PERCH_DEBUG=1" in err


def _raise_chained(_args: object) -> int:
    raise RuntimeError("conversion failed") from ValueError("the underlying reason")


def test_cli_reports_the_cause(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import open_perch.convert
    from open_perch.cli import main

    monkeypatch.delenv("OPEN_PERCH_DEBUG", raising=False)
    monkeypatch.setattr(open_perch.convert, "run", _raise_chained)
    assert main(["convert", "--version", "v1", "--out", "x.pt"]) == 2
    err = capsys.readouterr().err
    assert "conversion failed" in err
    assert "the underlying reason" in err


def test_cli_debug_env_reraises(monkeypatch: pytest.MonkeyPatch) -> None:
    import open_perch.convert
    from open_perch.cli import main

    monkeypatch.setenv("OPEN_PERCH_DEBUG", "1")
    monkeypatch.setattr(open_perch.convert, "run", _raise_chained)
    with pytest.raises(RuntimeError, match="conversion failed") as info:
        main(["convert", "--version", "v1", "--out", "x.pt"])
    assert isinstance(info.value.__cause__, ValueError)
