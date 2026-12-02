"""Packaging smoke test: run against an *installed* wheel or sdist, not ``src/``.

A plain script, not a pytest test (pytest only collects ``test_*.py``).  It
catches files missing from the distributions and runtime dependencies that
are not declared.  CI runs it in an isolated environment that holds only the
runtime dependencies, with CPU torch::

    uv venv /tmp/smoke
    uv pip install --python /tmp/smoke torch torchaudio torchvision \\
        --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python /tmp/smoke dist/*.whl
    /tmp/smoke/bin/python tests/smoke_test.py

It needs no network access: models keep their random initialisation.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch

import open_perch
import open_perch.cli
import open_perch.convert  # noqa: F401  (must import without TensorFlow)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGE_DIR = Path(open_perch.__file__).resolve().parent

print(f"python {sys.version.split()[0]}, torch {torch.__version__}")
print(f"open_perch {open_perch.__version__} from {PACKAGE_DIR}")

# The installed distribution, not the source tree.
assert not PACKAGE_DIR.is_relative_to(REPO_SRC), (
    f"open_perch was imported from the source tree ({PACKAGE_DIR}), not an installed distribution"
)

# Version metadata made it into the distribution.
assert open_perch.__version__ != "0.0.0+unknown", "open-perch has no installed metadata"
assert open_perch.__version__ == version("open-perch"), (
    f"__version__ {open_perch.__version__!r} != metadata {version('open-perch')!r}"
)

# PEP 561 marker.
assert (PACKAGE_DIR / "py.typed").is_file(), f"py.typed missing from {PACKAGE_DIR}"

# Every published architecture builds and embeds (random init: no download).
torch.manual_seed(0)
for builder in (open_perch.perch_v1, open_perch.perch_v2, open_perch.surfperch):
    v = builder.__name__
    model = builder()
    emb = model.embed_audio(torch.randn(3 * 16_000), 16_000)
    expected = (1, model.embedding_dim)
    assert tuple(emb.shape) == expected, f"{v}: embedding shape {tuple(emb.shape)} != {expected}"
    assert torch.isfinite(emb).all(), f"{v}: non-finite embedding"
    print(f"{v}().embed_audio -> {tuple(emb.shape)}")

# A local checkpoint in the `open-perch convert` format names its own version.
with tempfile.TemporaryDirectory() as tmp:
    ckpt = Path(tmp) / "surfperch.pt"
    torch.save({"state_dict": model.state_dict(), "meta": {"version": "surfperch"}}, ckpt)
    assert open_perch.load_perch(weights=ckpt).cfg.version == "surfperch"
    print("load_perch(weights=<surfperch .pt>) -> surfperch")

# The console script is installed next to the interpreter and works without TensorFlow.
exe = Path(sys.executable).parent / ("open-perch.exe" if sys.platform == "win32" else "open-perch")
assert exe.is_file(), f"console script not found at {exe}"
for args in (["--help"], ["convert", "--help"]):
    proc = subprocess.run([str(exe), *args], capture_output=True, text=True)
    assert proc.returncode == 0, f"open-perch {' '.join(args)} failed:\n{proc.stderr}"
    assert "usage: open-perch" in proc.stdout, proc.stdout
    print(f"open-perch {' '.join(args)}: ok")

# Optional and test-only dependencies stay out of the import graph.
leaked = sorted({"librosa", "scipy", "soundfile", "tensorflow"} & sys.modules.keys())
assert not leaked, f"heavy optional modules imported: {leaked}"

print("smoke test passed")
